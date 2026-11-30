"""Direct class-distance histograms from complete-reference bitmap indexes."""
from copy import copy

import numpy as np

from pipeline.bitmap_indexing import BitmapIndex, _UINT32_MAX, _increment
from pipeline.class_distance_knn import ClassDistanceHistogram, _labels
from pipeline.flow_retrieval import _matrix
from pipeline.optimized_bitmap_indexing import OptimizedColorBitmapIndex


class BitmapHistogramIndex:
    """Bitmap postings and separately stored class masks, aligned by reference position."""

    def __init__(self, reference, labels, bin_counts, *, classes=None, color=False,
                 query_block=32, build_chunk=4096, query_word_chunk=256):
        if query_block < 1:
            raise ValueError('query_block must be positive')
        cls = OptimizedColorBitmapIndex if color else BitmapIndex
        self.index = cls(reference, bin_counts, build_chunk=build_chunk,
                         query_word_chunk=query_word_chunk)
        if self.index.missing_features.size:
            raise ValueError('bitmap histogram requires complete references')
        labels, self.classes = _labels(labels, self.index.rows, classes)
        self.labels = labels.copy()
        self.rows = self.index.rows
        self.bin_counts = self.index.bin_counts
        self.query_block = int(query_block)
        self.class_masks = np.zeros((self.classes, self.index.words), dtype=np.uint64)
        positions = np.arange(self.rows, dtype=np.uint64)
        np.bitwise_or.at(self.class_masks, (labels.astype(np.intp), positions // 64),
                         np.left_shift(np.uint64(1), positions % 64))

    def arrays(self):
        return {**self.index.arrays(), 'class_masks': self.class_masks, 'labels': self.labels}

    def scratch_bytes(self):
        return self.index.query_scratch_bytes()

    def validate_labels(self, labels, classes):
        if classes != self.classes or not np.array_equal(labels, self.labels):
            raise ValueError('labels and class vocabulary must match the bitmap index')

    def restrict(self, rows):
        """Borrow postings; mask classes for a basic slice of the current row order."""
        if not isinstance(rows, slice):
            raise ValueError('a shard must be a basic row slice')
        shard = copy(self)
        selected = np.arange(self.rows, dtype=np.intp)[rows]
        # Global positions are retained separately after the first restriction.
        positions = getattr(self, '_positions', np.arange(self.rows, dtype=np.intp))[selected]
        shard._positions = positions
        shard.rows = len(positions)
        shard.labels = self.labels[rows]
        mask = np.zeros(self.index.words, np.uint64)
        np.bitwise_or.at(mask, positions // 64,
                         np.left_shift(np.uint64(1), (positions % 64).astype(np.uint64)))
        shard.class_masks = self.class_masks & mask
        return shard

    def histogram(self, queries, radius):
        q = _matrix(queries, len(self.bin_counts))
        hist = ClassDistanceHistogram.empty(len(q), self.classes, radius, len(self.bin_counts))
        index = self.index
        mapping = index.token_to_color if index.colors else index.token_to_bitmap
        chunk = index.query_word_chunk
        for qi, query in enumerate(q):
            valid = np.flatnonzero(query >= 0)
            if not len(valid):
                continue
            postings = []
            for f in valid:
                value = int(query[f])
                if value < int(self.bin_counts[f]):
                    posting = int(mapping[int(index.feature_offsets[f]) + value])
                    if posting != int(_UINT32_MAX):
                        postings.append(posting)
            if index.colors:
                weights = {}
                for posting in postings:
                    weights[posting] = weights.get(posting, 0) + 1
                contributions = weights.items()
            else:
                contributions = ((posting, 1) for posting in postings)
            contributions = tuple(contributions)
            for start in range(0, index.words, chunk):
                end = min(start + chunk, index.words)
                planes = np.zeros((index._counter_planes, end - start), np.uint64)
                for posting, weight in contributions:
                    bitmap = index.bitmaps[posting, start:end]
                    if not index.colors:
                        _increment(planes, bitmap)
                    else:
                        for bit in range(weight.bit_length()):
                            if weight & (1 << bit):
                                _increment(planes[bit:], bitmap)
                for distance in range(min(radius, len(valid)) + 1):
                    matches = len(valid) - distance
                    mask = np.full(end - start, np.uint64(0xffffffffffffffff))
                    for bit, plane in enumerate(planes):
                        mask &= plane if matches & (1 << bit) else ~plane
                    for c in range(self.classes):
                        intersection = mask & self.class_masks[c, start:end]
                        hist.counts[qi, c, distance] += sum(int(w).bit_count() for w in intersection)
        return hist
