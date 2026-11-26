"""Exact feature-bin overlap search, independent of PSI and the replay policy.

Inputs are integer bin matrices; -1 is missing. The returned score is the
maximum agreement fraction over references sharing at least one valid feature.
"""
from dataclasses import dataclass

import numpy as np


def _matrix(x, width):
    x = np.asarray(x)
    if (x.ndim != 2 or x.shape[1] != width or x.dtype.kind not in 'iu'
            or (x.dtype.kind == 'i' and x.min(initial=0) < -1)):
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


_U64 = np.uint64


class BoundedBruteForce:
    """Memory-bounded variant of BruteForce with the same layout and bit-identical scores.

    BruteForce packs the whole reference in one step, which briefly holds about three full
    (rows x 64-bit-per-dimension) uint64 temporaries, and packs a whole query batch at once.
    This variant packs `build_chunk` rows at a time straight into the final array, packs one
    `query_block` of queries at a time, reuses two preallocated (query_block x ref_chunk) uint64
    buffers for the XOR/popcount steps (ufunc `out=`), and keeps a running minimum mismatch count
    per query instead of a float score per chunk. Scratch memory therefore depends only on the
    three sizes, not on the reference size or the query batch. The search stays exhaustive and exact.
    """
    def __init__(self, reference, bin_counts, *, query_block=32, ref_chunk=2048, build_chunk=4096,
                 packed_only=False):
        if min(query_block, ref_chunk, build_chunk) < 1:
            raise ValueError('block and chunk sizes must be positive')
        self.query_block, self.ref_chunk, self.build_chunk = int(query_block), int(ref_chunk), int(build_chunk)
        counts = np.asarray(bin_counts)
        if (counts.ndim != 1 or not 0 < len(counts) <= np.iinfo(np.uint16).max
                or counts.dtype.kind not in 'iu' or (counts <= 0).any()
                or int(counts.max()) > np.iinfo(np.int16).max):
            raise ValueError('invalid feature bin counts')
        self.bin_counts = counts.astype(np.uint32)
        ref = np.asarray(reference)
        if ref.ndim != 2 or ref.shape[1] != len(counts) or ref.dtype.kind not in 'iu':
            raise ValueError('expected a fixed-width integer bin matrix (missing = -1)')
        if ref.size >= np.iinfo(np.uint32).max:
            raise ValueError('reference bins or encoded posting offsets out of range')
        # Same checks as _reference/_matrix, one row chunk at a time (no full boolean temporaries).
        complete = True
        for s in range(0, len(ref), self.build_chunk):
            part = ref[s:s + self.build_chunk]
            if (part < -1).any():
                raise ValueError('expected a fixed-width integer bin matrix (missing = -1)')
            if (part >= counts).any():
                raise ValueError('reference bins or encoded posting offsets out of range')
            complete = complete and bool((part >= 0).all())
        self.rows = len(ref)
        self.packed = bool(self.bin_counts.max() <= 15 and complete)
        if packed_only and not self.packed:
            raise ValueError('packed comparison requires complete references and at most 15 bins per feature')
        if self.packed:
            words = (len(counts) + 15) // 16
            self.data = np.empty((words, self.rows), dtype=np.uint64)
            for s in range(0, self.rows, self.build_chunk):
                part = ref[s:s + self.build_chunk].astype(np.int16, copy=False)
                self.data[:, s:s + len(part)] = _pack(part, self.bin_counts)
        else:
            self.data = np.empty((len(counts), self.rows), dtype=np.int16)
            for s in range(0, self.rows, self.build_chunk):
                self.data[:, s:s + self.build_chunk] = ref[s:s + self.build_chunk].T
        self._buffers = None

    def arrays(self):
        return {'bin_counts': self.bin_counts, 'packed' if self.packed else 'bins_by_feature': self.data}

    def scratch_bytes(self):
        """Bytes of the preallocated query buffers (allocated on the first query)."""
        return sum(b.nbytes for b in self._buffers) if self._buffers else 0

    def _scratch(self):
        if self._buffers is None:
            shape = (self.query_block, min(self.ref_chunk, max(self.rows, 1)))
            if self.packed:
                acc = np.uint8 if len(self.bin_counts) <= np.iinfo(np.uint8).max else np.uint16
                self._buffers = (np.empty(shape, _U64), np.empty(shape, _U64), np.empty(shape, acc))
            else:
                self._buffers = (np.empty(shape, np.uint16), np.empty(shape, np.uint16),
                                 np.empty(shape, bool), np.empty(shape, bool))
        return self._buffers

    def score(self, queries):
        q = _matrix(queries, len(self.bin_counts))
        out = np.full(len(q), np.nan)
        if not self.rows:
            return out
        buffers = self._scratch()
        for i in range(0, len(q), self.query_block):
            block = q[i:i + self.query_block]
            if self.packed:
                fewest = self._packed_block(block, buffers)
                valid_count = (block >= 0).sum(axis=1)
                # Same integers and the same float division as BruteForce. The denominator is fixed per
                # query, so the fewest mismatches over all chunks gives the maximum score exactly.
                best = np.divide(len(self.bin_counts) - fewest, valid_count,
                                 out=np.full(len(block), -np.inf), where=valid_count > 0)
            else:
                best = self._unpacked_block(block, buffers)
            out[i:i + len(block)] = np.where(np.isfinite(best), best, np.nan)
        return out

    def _packed_block(self, block, buffers):
        best = np.full(len(block), np.iinfo(np.int64).max, dtype=np.int64)
        for _, mismatches in self._packed_mismatch_tiles(block, buffers):
            np.minimum(best, mismatches.min(axis=1), out=best)
        return best

    def _packed_mismatch_tiles(self, block, buffers):
        """Raw nibble mismatch counts. Each yielded view expires on advancing the iterator."""
        diff_buf, tmp_buf, acc_buf = buffers
        b = len(block)
        packed = _pack(block, self.bin_counts)            # (words, b): one query block, not the batch
        for j in range(0, self.rows, self.ref_chunk):
            r = self.data[:, j:j + self.ref_chunk]
            m = r.shape[1]
            diff, tmp, mismatches = diff_buf[:b, :m], tmp_buf[:b, :m], acc_buf[:b, :m]
            mismatches.fill(0)
            for f, rows in enumerate(r):
                np.bitwise_xor(packed[f, :, None], rows, out=diff)
                # Collapse each nonzero nibble to one bit, then sum the 16 bits (as in BruteForce).
                np.right_shift(diff, _U64(1), out=tmp)
                np.bitwise_or(diff, tmp, out=diff)
                np.right_shift(diff, _U64(2), out=tmp)
                np.bitwise_or(diff, tmp, out=diff)
                np.bitwise_and(diff, _NIBBLES, out=diff)
                np.right_shift(diff, _U64(4), out=tmp)
                np.add(diff, tmp, out=diff)
                np.bitwise_and(diff, _BYTES, out=diff)
                np.multiply(diff, _SUM_BYTES, out=diff)
                np.right_shift(diff, _U64(56), out=diff)
                np.add(mismatches, diff, out=mismatches, casting='unsafe')   # each term <= 16
            yield j, mismatches

    def _unpacked_block(self, block, buffers):
        matches_buf, common_buf, valid_buf, equal_buf = buffers
        b = len(block)
        best = np.full(b, -np.inf)
        for j in range(0, self.rows, self.ref_chunk):
            r = self.data[:, j:j + self.ref_chunk]
            m = r.shape[1]
            matches, common = matches_buf[:b, :m], common_buf[:b, :m]
            valid, equal = valid_buf[:b, :m], equal_buf[:b, :m]
            matches.fill(0)
            common.fill(0)
            for f, rows in enumerate(r):
                values = block[:, f, None]
                np.greater_equal(rows, 0, out=valid)
                valid &= values >= 0
                np.add(common, valid, out=common, casting='unsafe')
                np.equal(values, rows, out=equal)
                equal &= valid
                np.add(matches, equal, out=matches, casting='unsafe')
            np.maximum(best, _best(matches, common), out=best)
        return best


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
