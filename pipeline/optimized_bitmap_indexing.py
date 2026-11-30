"""Experimental exact bitmap scorer; retains the original index layout."""
import numpy as np

from pipeline.bitmap_indexing import BitmapIndex, ColorBitmapIndex, _UINT32_MAX


class OptimizedBitmapIndex(BitmapIndex):
    """Scratch-reusing bit-sliced maximum for complete references.

    Missing-reference inputs and Work instrumentation use the original exact
    scorer. Scratch is per call, so concurrent calls do not share buffers.
    """
    def score(self, queries, work=None):
        q = np.asarray(queries)
        if q.ndim != 2 or q.shape[1] != len(self.bin_counts) or q.dtype.kind not in 'iu':
            raise ValueError('expected a fixed-width integer bin matrix (missing = -1)')
        if self.missing_features.size or work is not None:
            return super().score(q, work)
        out = np.full(len(q), np.nan)
        width = min(self.query_word_chunk, self.words)
        if not width:
            if (q < -1).any():
                raise ValueError('expected a fixed-width integer bin matrix (missing = -1)')
            return out
        planes = np.empty((self._counter_planes, width), dtype=np.uint64)
        carry = np.empty(width, dtype=np.uint64)
        temp = np.empty(width, dtype=np.uint64)
        candidates = np.empty(width, dtype=np.uint64)
        mapping = self.token_to_color if self.colors else self.token_to_bitmap
        for i, query in enumerate(q):
            if (query < -1).any():
                raise ValueError('expected a fixed-width integer bin matrix (missing = -1)')
            valid = np.flatnonzero(query >= 0)
            if not len(valid):
                continue
            postings = []
            for f in valid:
                value = int(query[f])
                if value < int(self.bin_counts[f]):
                    posting = int(mapping[int(self.feature_offsets[f]) + value])
                    if posting != _UINT32_MAX:
                        postings.append(posting)
            if self.colors:
                weights = {}
                for posting in postings:
                    weights[posting] = weights.get(posting, 0) + 1
                contributions = weights.items()
            else:
                contributions = [(posting, 1) for posting in postings]
            best = 0
            for start in range(0, self.words, width):
                end = min(start + width, self.words)
                n = end - start
                p, c, t, active = planes[:, :n], carry[:n], temp[:n], candidates[:n]
                p.fill(0)
                for posting, weight in contributions:
                    bitmap = self.bitmaps[posting, start:end]
                    # Add each set bit of the multiplicity with ripple carry.
                    for bit in range(weight.bit_length()):
                        if not weight & (1 << bit):
                            continue
                        np.copyto(c, bitmap)
                        for plane in p[bit:]:
                            np.bitwise_and(plane, c, out=t)
                            np.bitwise_xor(plane, c, out=plane)
                            c, t = t, c
                active.fill(np.uint64(0xffffffffffffffff))
                if end == self.words and self.rows % 64:
                    active[-1] = np.uint64((1 << (self.rows % 64)) - 1)
                maximum = 0
                for bit in range(self._counter_planes - 1, -1, -1):
                    np.bitwise_and(active, p[bit], out=t)
                    if np.any(t):
                        maximum |= 1 << bit
                        np.copyto(active, t)
                best = max(best, maximum)
            out[i] = best / len(valid)
        return out


class OptimizedColorBitmapIndex(OptimizedBitmapIndex, ColorBitmapIndex):
    """Color-deduplicated layout with weighted bit-sliced additions."""
    def __init__(self, reference, bin_counts, *, build_chunk=4096, query_word_chunk=256,
                 strategy='word'):
        ColorBitmapIndex.__init__(self, reference, bin_counts, build_chunk=build_chunk,
                                  query_word_chunk=query_word_chunk, strategy=strategy)
