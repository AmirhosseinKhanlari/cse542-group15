"""Exact feature-bin overlap search, independent of PSI and the replay policy.

Inputs are integer bin matrices; -1 is missing. The returned score is the
maximum agreement fraction over references sharing at least one valid feature.
"""
from dataclasses import dataclass

import numpy as np


def _matrix(x, width):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != width or x.dtype.kind not in 'iu' or (x < -1).any():
        raise ValueError('expected a fixed-width integer bin matrix (missing = -1)')
    return x


def _reference(reference, bin_counts):
    counts = np.asarray(bin_counts)
    if (counts.ndim != 1 or not 0 < len(counts) <= np.iinfo(np.uint16).max
            or counts.dtype.kind not in 'iu' or (counts <= 0).any()
            or int(counts.max()) > np.iinfo(np.int16).max):
        raise ValueError('invalid feature bin counts')
    ref = _matrix(reference, len(counts))
    if (ref >= counts).any() or ref.size >= np.iinfo(np.uint32).max:
        raise ValueError('reference bins or encoded posting offsets out of range')
    return np.ascontiguousarray(ref, dtype=np.int16), counts.astype(np.uint32)


def _best(matches, valid):
    scores = np.divide(matches, valid, out=np.full(matches.shape, -np.inf), where=valid > 0)
    return scores.max(axis=-1, initial=-np.inf)


_NIBBLES = np.uint64(0x1111111111111111)
_BYTES = np.uint64(0x0F0F0F0F0F0F0F0F)
_SUM_BYTES = np.uint64(0x0101010101010101)


def _pack(bins, counts):
    """Encode 16 dimensions per uint64. Code 15 never occurs in a complete packed reference."""
    encoded = np.where((bins >= 0) & (bins < counts), bins, 15).astype(np.uint64)
    width = (bins.shape[1] + 15) // 16 * 16
    padded = np.zeros((len(bins), width), dtype=np.uint64)
    padded[:, :bins.shape[1]] = encoded
    words = np.bitwise_or.reduce(padded.reshape(len(bins), width // 16, 16)
                                 << np.arange(0, 64, 4, dtype=np.uint64), axis=2)
    return np.ascontiguousarray(words.T)


class BruteForce:
    """Blocked, vectorized exhaustive search, with packed comparison for complete references."""
    def __init__(self, reference, bin_counts):
        ref, self.bin_counts = _reference(reference, bin_counts)
        self.rows = len(ref)
        self.packed = bool(self.bin_counts.max() <= 15 and (ref >= 0).all())
        self.data = _pack(ref, self.bin_counts) if self.packed else np.ascontiguousarray(ref.T)

    def arrays(self):
        return {'bin_counts': self.bin_counts, 'packed' if self.packed else 'bins_by_feature': self.data}

    def score(self, queries):
        q = _matrix(queries, len(self.bin_counts))
        out = np.full(len(q), np.nan)
        if not self.rows:
            return out
        packed = _pack(q, self.bin_counts) if self.packed else None
        for i in range(0, len(q), 32):
            block = q[i:i + 32]
            valid_count = (block >= 0).sum(axis=1)
            best = np.full(len(block), -np.inf)
            for j in range(0, self.rows, 2048):
                r = self.data[:, j:j + 2048]
                matches = np.zeros((len(block), r.shape[1]), dtype=np.uint16)
                if self.packed:
                    for f, rows in enumerate(r):
                        diff = packed[f, i:i + len(block), None] ^ rows
                        # Collapse each nonzero nibble to one bit, then sum the 16 bits.
                        bits = (diff | (diff >> 1))
                        bits = (bits | (bits >> 2)) & _NIBBLES
                        pairs = (bits + (bits >> 4)) & _BYTES
                        matches += ((pairs * _SUM_BYTES) >> 56).astype(np.uint16)
                    # Missing/unseen query nibbles differ from every reference. Padding matches.
                    count = len(self.bin_counts) - matches.min(axis=1)
                    score = np.divide(count, valid_count, out=np.full(len(block), -np.inf), where=valid_count > 0)
                else:
                    common = np.zeros_like(matches)
                    for f, rows in enumerate(r):
                        values = block[:, f, None]
                        valid = (values >= 0) & (rows >= 0)
                        common += valid
                        matches += valid & (values == rows)
                    score = _best(matches, common)
                np.maximum(best, score, out=best)
            out[i:i + len(block)] = np.where(np.isfinite(best), best, np.nan)
        return out


def _flatten(lists):
    offsets = np.empty(len(lists) + 1, dtype='<u4')
    offsets[0] = 0
    np.cumsum([len(p) for p in lists], out=offsets[1:])
    values = np.concatenate(lists) if lists else np.empty(0, dtype='<u4')
    return values, offsets


@dataclass
class Work:
    traversals: int = 0
    entries: int = 0
    missing_traversals: int = 0
    missing_entries: int = 0


class InvertedIndex:
    """Compact uint32 postings, with sparse missing-row postings shared by both layouts."""
    def __init__(self, reference, bin_counts, *, colors=False):
        ref, counts = _reference(reference, bin_counts)
        self.rows = len(ref)
        self.feature_offsets = np.r_[np.uint32(0), np.cumsum(counts, dtype=np.uint32)]
        self.token_to_color = None
        lists = [np.flatnonzero(col == b).astype('<u4') for col, n in zip(ref.T, counts) for b in range(n)]
        if colors:
            keys, unique = {}, []
            self.token_to_color = np.full(len(lists), np.iinfo(np.uint32).max, dtype='<u4')
            for i, posting in enumerate(lists):
                if len(posting):
                    # Canonical bytes are the actual keys; equality is not digest-only.
                    color = keys.setdefault(posting.tobytes(), len(unique))
                    self.token_to_color[i] = color
                    if color == len(unique):
                        unique.append(posting)
            lists = unique
        self.values, self.offsets = _flatten(lists)
        self.missing, self.missing_offsets = _flatten(
            [np.flatnonzero(col == -1).astype('<u4') for col in ref.T] if (ref == -1).any() else [])

    def arrays(self):
        result = {'row_count': np.asarray(self.rows, dtype='<u4'), 'feature_offsets': self.feature_offsets,
                  'postings': self.values, 'posting_offsets': self.offsets}
        if self.token_to_color is not None:
            result['token_to_color'] = self.token_to_color
        if self.missing.size:
            result.update(missing=self.missing, missing_offsets=self.missing_offsets)
        return result

    def score(self, queries, work=None):
        q = _matrix(queries, len(self.feature_offsets) - 1)
        widths = np.diff(self.feature_offsets)
        out = np.full(len(q), np.nan)
        if not self.rows:
            return out
        accumulator = np.empty(self.rows, np.uint16)
        for i, query in enumerate(q):
            nvalid = int(np.count_nonzero(query >= 0))
            if not nvalid:
                continue
            keep = (query >= 0) & (query < widths)
            tokens = self.feature_offsets[:-1][keep] + query[keep].astype(np.uint32)
            if self.token_to_color is None:
                ids = tokens[self.offsets[tokens] != self.offsets[tokens + 1]]
                weights = [1] * len(ids)
            else:
                ids = self.token_to_color[tokens]
                ids = ids[ids != np.iinfo(np.uint32).max]
                multiplicities = np.bincount(ids, minlength=len(self.offsets) - 1)
                ids = np.flatnonzero(multiplicities)
                weights = multiplicities[ids].tolist()
            lo, hi = self.offsets[ids], self.offsets[ids + 1]
            accumulator.fill(0)
            for a, b, weight in zip(lo, hi, weights):
                accumulator[self.values[a:b]] += weight
            if work is not None:
                work.traversals += len(ids)
                work.entries += int((hi - lo).sum())
            if not self.missing.size:
                out[i] = accumulator.max() / nvalid
            else:
                denom = np.full(self.rows, nvalid, dtype=np.uint16)
                for f in np.flatnonzero(query >= 0):
                    a, b = self.missing_offsets[f:f + 2]
                    if a != b:
                        denom[self.missing[a:b]] -= 1
                        if work is not None:
                            work.missing_traversals += 1
                            work.missing_entries += int(b - a)
                score = _best(accumulator, denom)
                out[i] = score if np.isfinite(score) else np.nan
        return out
