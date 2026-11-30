"""Exact bounded-construction bitmap indexes for flow-bin retrieval.

Each nonempty token posting is stored as one packed uint64 row bitmap. The color
variant uses exact partition refinement to share identical posting bitmaps.
Queries use bit-sliced counters (one bitplane per counter bit) to add bitmap
postings and missing-feature masks without unpacking a vocabulary-by-row matrix.
"""
import numpy as np

from pipeline.bounded_indexing import _counts, _validate
from pipeline.partition_refinement import summarize_partition


_UINT32_MAX = np.iinfo(np.uint32).max
_SENTINEL = np.uint32(_UINT32_MAX)


def _nplanes(max_count):
    return max(1, int(max_count).bit_length())


def _increment(planes, bitmap):
    """Add a 0/1 bitmap to the bit-sliced uint16 counters in place."""
    carry = bitmap.copy()
    for plane in planes:
        next_carry = np.bitwise_and(plane, carry)
        np.bitwise_xor(plane, carry, out=plane)
        carry = next_carry


def _decode(planes):
    """Decode bit-sliced counters to uint16 values for at most 64*chunk rows."""
    if planes.shape[1] == 0:
        return np.empty(0, dtype=np.uint16)
    little = planes.astype('<u8', copy=False)
    bits = np.unpackbits(little.view(np.uint8).reshape(len(planes), -1), axis=1, bitorder='little')
    values = np.zeros(bits.shape[1], dtype=np.uint16)
    for bit, plane in enumerate(bits):
        values += plane.astype(np.uint16) << bit
    return values


def _population(bitmap):
    return sum(int(word).bit_count() for word in bitmap)


class BitmapIndex:
    """Ordinary bitmap inverted index with bounded construction and query scratch.

    ``build_chunk`` limits row-wise validation and scatter scratch. ``query_word_chunk``
    limits the number of packed reference words decoded at a time; it does not affect
    persistent storage. Arrays retain the token metadata, bitmaps, missing masks and
    row/vocabulary metadata, so ``arrays()`` accounts for all persistent NumPy storage.
    """
    def __init__(self, reference, bin_counts, *, build_chunk=4096, query_word_chunk=256):
        self._initialize(reference, bin_counts, build_chunk, query_word_chunk, colors=False,
                         strategy='word')

    def _initialize(self, reference, bin_counts, build_chunk, query_word_chunk, *, colors, strategy):
        build_chunk, query_word_chunk = int(build_chunk), int(query_word_chunk)
        if build_chunk < 1 or query_word_chunk < 1:
            raise ValueError('build_chunk and query_word_chunk must be positive')
        counts = _counts(bin_counts)
        ref = _validate(reference, counts, build_chunk)
        self.rows = len(ref)
        self.bin_counts = counts
        self.feature_offsets = np.r_[np.uint32(0), np.cumsum(counts, dtype=np.uint32)]
        self.build_chunk = build_chunk
        self.query_word_chunk = query_word_chunk
        self.colors = bool(colors)
        self.strategy = strategy if colors else None
        self.words = (self.rows + 63) // 64
        n_tokens = int(self.feature_offsets[-1])

        if colors:
            summary = summarize_partition(ref, self.feature_offsets, strategy)
            self.token_to_color = np.asarray(summary.token_class, dtype='<u4')
            nonempty_colors = self.token_to_color[self.token_to_color != _SENTINEL]
            self.color_count = int(nonempty_colors.max()) + 1 if nonempty_colors.size else 0
            self.token_to_bitmap = None
            posting_ids = self.token_to_color
            n_postings = self.color_count
        else:
            self.token_to_color = None
            self.color_count = None
            token_counts = self._count_tokens(ref, self.feature_offsets, build_chunk)
            self.token_to_bitmap = np.full(n_tokens, _SENTINEL, dtype='<u4')
            nonempty = np.flatnonzero(token_counts)
            self.token_to_bitmap[nonempty] = np.arange(len(nonempty), dtype=np.uint32)
            posting_ids = self.token_to_bitmap
            n_postings = len(nonempty)

        self.bitmaps = np.zeros((n_postings, self.words), dtype='<u8')
        self._fill_present(self.bitmaps, posting_ids, ref, self.feature_offsets, build_chunk)

        missing_counts = self._count_missing(ref, build_chunk)
        self.missing_features = np.flatnonzero(missing_counts).astype('<u2')
        self.missing = np.zeros((len(self.missing_features), self.words), dtype='<u8')
        self._fill_missing(self.missing, self.missing_features, ref, build_chunk)
        self.missing_feature_to_bitmap = np.full(ref.shape[1], -1, dtype=np.int32)
        self.missing_feature_to_bitmap[self.missing_features] = np.arange(len(self.missing_features), dtype=np.int32)

        self._max_counter = max(ref.shape[1], 1)
        self._counter_planes = _nplanes(self._max_counter)
        effective_chunk = min(build_chunk, max(len(ref), 1))
        self._construction_scratch_bytes = self._construction_scratch(effective_chunk, ref.dtype.itemsize,
                                                                        ref.shape[1])

    @staticmethod
    def _count_tokens(ref, feature_offsets, build_chunk):
        result = np.zeros(int(feature_offsets[-1]), dtype=np.uint64)
        widths = np.diff(feature_offsets).astype(np.int64)
        for start in range(0, len(ref), build_chunk):
            part = ref[start:start + build_chunk]
            for f, width in enumerate(widths):
                values = part[:, f]
                valid = values >= 0
                if valid.any():
                    base = int(feature_offsets[f])
                    result[base:base + width] += np.bincount(values[valid], minlength=width).astype(
                        np.uint64, copy=False)
        return result

    @staticmethod
    def _count_missing(ref, build_chunk):
        result = np.zeros(ref.shape[1], dtype=np.uint64)
        for start in range(0, len(ref), build_chunk):
            part = ref[start:start + build_chunk]
            result += np.count_nonzero(part == -1, axis=0).astype(np.uint64, copy=False)
        return result

    @staticmethod
    def _fill_present(bitmaps, posting_ids, ref, feature_offsets, build_chunk):
        if not len(ref):
            return
        widths = np.diff(feature_offsets).astype(np.int64)
        for start in range(0, len(ref), build_chunk):
            part = ref[start:start + build_chunk]
            for f, _ in enumerate(widths):
                values = part[:, f]
                rows = np.flatnonzero(values >= 0)
                if not rows.size:
                    continue
                tokens = int(feature_offsets[f]) + values[rows].astype(np.int64, copy=False)
                posting = posting_ids[tokens]
                valid = posting != _SENTINEL
                if not valid.any():
                    continue
                absolute_rows = start + rows[valid]
                words = absolute_rows >> 6
                bits = np.left_shift(np.uint64(1), (absolute_rows & 63).astype(np.uint64))
                np.bitwise_or.at(bitmaps, (posting[valid], words), bits)

    @staticmethod
    def _fill_missing(bitmaps, missing_features, ref, build_chunk):
        if not len(ref):
            return
        for bitmap_row, feature in enumerate(missing_features):
            f = int(feature)
            for start in range(0, len(ref), build_chunk):
                rows = np.flatnonzero(ref[start:start + build_chunk, f] == -1)
                if not rows.size:
                    continue
                absolute_rows = start + rows
                words = absolute_rows >> 6
                bits = np.left_shift(np.uint64(1), (absolute_rows & 63).astype(np.uint64))
                np.bitwise_or.at(bitmaps, (np.full(len(rows), bitmap_row, dtype=np.intp), words), bits)

    @staticmethod
    def _construction_scratch(build_chunk, input_itemsize, features):
        # Includes chunk-wide validation/missing masks plus per-column selection and scatter operands.
        return int(build_chunk * (features * (input_itemsize + 2) + 4 * np.dtype(np.intp).itemsize + 24)
                   + features * 16)

    def arrays(self):
        result = {
            'row_count': np.asarray(self.rows, dtype='<u4'),
            'feature_offsets': self.feature_offsets,
            'bin_counts': self.bin_counts,
            'bitmaps': self.bitmaps,
            'missing_features': self.missing_features,
            'missing_feature_to_bitmap': self.missing_feature_to_bitmap,
            'missing_bitmaps': self.missing,
        }
        if self.colors:
            result['token_to_color'] = self.token_to_color
        else:
            result['token_to_bitmap'] = self.token_to_bitmap
        return result

    def vocabulary_size(self):
        return int(self.feature_offsets[-1])

    def actual_color_count(self):
        return self.color_count

    def construction_scratch_bytes(self):
        """Conservative construction temporary estimate; not a measured peak."""
        return self._construction_scratch_bytes

    def query_scratch_bytes(self):
        """Conservative counter/decode scratch bound for one query-word chunk."""
        words = min(self.query_word_chunk, max(self.words, 1))
        rows = words * 64
        counter_bytes = self._counter_planes * words * 8
        # Decode bytes include unpacked planes and the resulting uint16 row counters.
        decode_bytes = self._counter_planes * rows + rows * np.dtype(np.uint16).itemsize
        # Includes query feature indexes and short-lived Python posting/missing-ID lists.
        feature_scratch = len(self.bin_counts) * 96
        return int(2 * counter_bytes + 2 * decode_bytes + 4 * words * 8 + feature_scratch)

    def scratch_bytes(self):
        """Compatibility alias for bounded construction scratch."""
        return self.construction_scratch_bytes()

    def _score_one(self, query, work=None):
        valid_features = np.flatnonzero(query >= 0)
        nvalid = len(valid_features)
        if nvalid == 0 or self.rows == 0:
            return np.nan
        postings = []
        missing_rows = []
        for f in valid_features:
            value = int(query[f])
            posting = -1
            if value < int(self.bin_counts[f]):
                token = int(self.feature_offsets[f]) + value
                posting = (int(self.token_to_color[token]) if self.colors
                           else int(self.token_to_bitmap[token]))
                if posting == int(_UINT32_MAX):
                    posting = -1
            postings.append(posting)
            missing_row = int(self.missing_feature_to_bitmap[f])
            missing_rows.append(missing_row if missing_row >= 0 else -1)

        if work is not None:
            visited = set(posting for posting in postings if posting >= 0) if self.colors else None
            ids = sorted(visited) if visited is not None else [posting for posting in postings if posting >= 0]
            work.traversals += len(ids)
            work.entries += sum(_population(self.bitmaps[posting]) for posting in ids)
            present_missing = [row for row in missing_rows if row >= 0]
            work.missing_traversals += len(present_missing)
            work.missing_entries += sum(_population(self.missing[row]) for row in present_missing)

        best = -np.inf
        for word_start in range(0, self.words, self.query_word_chunk):
            word_end = min(word_start + self.query_word_chunk, self.words)
            bitmap_slice = slice(word_start, word_end)
            matches = np.zeros((self._counter_planes, word_end - word_start), dtype=np.uint64)
            missing = (np.zeros_like(matches) if len(self.missing_features) else None)
            for posting, missing_row in zip(postings, missing_rows):
                if posting >= 0:
                    _increment(matches, self.bitmaps[posting, bitmap_slice])
                if missing_row >= 0:
                    _increment(missing, self.missing[missing_row, bitmap_slice])
            numerator = _decode(matches)
            if missing is None:
                denominator = np.full(len(numerator), nvalid, dtype=np.uint16)
            else:
                denominator = nvalid - _decode(missing)
            row_start = word_start * 64
            take = min(len(numerator), self.rows - row_start)
            numerator = numerator[:take]
            denominator = denominator[:take]
            scores = np.divide(numerator, denominator, out=np.full(take, -np.inf), where=denominator > 0)
            if scores.size:
                best = max(best, float(np.max(scores)))
        return best if np.isfinite(best) else np.nan

    def score(self, queries, work=None):
        q = np.asarray(queries)
        if q.ndim != 2 or q.shape[1] != len(self.bin_counts) or q.dtype.kind not in 'iu':
            raise ValueError('expected a fixed-width integer bin matrix (missing = -1)')
        output = np.empty(len(q), dtype=float)
        for i, query in enumerate(q):
            if (query < -1).any():
                raise ValueError('expected a fixed-width integer bin matrix (missing = -1)')
            output[i] = self._score_one(query, work)
        return output


class ColorBitmapIndex(BitmapIndex):
    """Color-deduplicated bitmap index, preserving token classes and weighted scoring."""
    def __init__(self, reference, bin_counts, *, build_chunk=4096, query_word_chunk=256,
                 strategy='word'):
        if strategy not in ('word', 'direct'):
            raise ValueError('strategy must be word or direct')
        self._initialize(reference, bin_counts, build_chunk, query_word_chunk, colors=True,
                         strategy=strategy)
