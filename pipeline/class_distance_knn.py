"""Class-distance histogram kNN over the bounded packed brute-force layout.

Distances are integer mismatch counts over valid query bins. For each query a
class-distance histogram counts, per class and per distance, how many reference
rows sit at that distance. Histograms are additive, so sharded builds merge by
integer addition. The kNN answer is a per-class count vector: all neighbours
at or below the k-th smallest eligible distance are included, so ties at the
boundary are never split and no row identities are needed.
"""
from dataclasses import dataclass
import heapq

import numpy as np

from pipeline.flow_retrieval import BoundedBruteForce, _matrix, _pack, _NIBBLES, _BYTES, _SUM_BYTES, _U64


def _labels(labels, rows):
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != rows or labels.dtype.kind not in 'iu' or (labels < 0).any():
        raise ValueError('invalid class labels')
    labels = labels.astype(np.int64, copy=False)
    classes = int(labels.max()) + 1 if rows else 1
    return labels, classes


def contiguous_shards(rows, count):
    if count < 1:
        raise ValueError('shard count must be positive')
    return [np.asarray(part, dtype=np.intp) for part in np.array_split(np.arange(rows), count)]


def interleaved_shards(rows, count):
    if count < 1:
        raise ValueError('shard count must be positive')
    all_rows = np.arange(rows, dtype=np.intp)
    return [all_rows[s::count] for s in range(count)]


class PackedMismatchScanner(BoundedBruteForce):
    """Bounded per-row mismatch counts from the packed brute-force representation."""

    def __init__(self, reference, bin_counts, **kwargs):
        super().__init__(reference, bin_counts, **kwargs)
        if not self.packed:
            raise ValueError('class-distance kNN requires packed complete references')

    def restrict(self, rows):
        rows = np.asarray(rows, dtype=np.intp)
        if rows.ndim != 1 or (rows < 0).any() or (rows >= self.rows).any():
            raise ValueError('invalid reference rows')
        other = object.__new__(type(self))
        other.__dict__.update(self.__dict__)
        other.data = np.ascontiguousarray(self.data[:, rows])
        other.rows = int(len(rows))
        other._buffers = None
        return other

    def mismatch_chunks(self, queries):
        q = _matrix(queries, len(self.bin_counts))
        if not q.size:
            return
        buffers = self._scratch()
        width = len(self.bin_counts)
        for i in range(0, len(q), self.query_block):
            block = q[i:i + self.query_block]
            b = len(block)
            valid = (block >= 0).sum(axis=1).astype(np.int64)
            packed = _pack(block, self.bin_counts)
            for j in range(0, self.rows, self.ref_chunk):
                r = self.data[:, j:j + self.ref_chunk]
                m = r.shape[1]
                diff, tmp, acc = buffers[0][:b, :m], buffers[1][:b, :m], buffers[2][:b, :m]
                acc.fill(0)
                for f, ref_words in enumerate(r):
                    np.bitwise_xor(packed[f, :, None], ref_words, out=diff)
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
                    np.add(acc, diff, out=acc, casting='unsafe')
                distances = acc.astype(np.int64) - (width - valid)[:, None]
                yield i, j, b, m, distances, valid


@dataclass
class ClassDistanceHistogram:
    counts: np.ndarray
    max_distance: int

    @classmethod
    def empty(cls, queries, classes, max_distance):
        if max_distance < 0:
            raise ValueError('max_distance must be non-negative')
        return cls(np.zeros((queries, classes, max_distance + 1), dtype=np.int64), int(max_distance))

    def update(self, offset, distances, labels, valid):
        b, width = len(distances), self.max_distance + 1
        for qi in range(b):
            if valid[qi] <= 0:
                continue
            d = distances[qi]
            keep = d <= self.max_distance
            if not keep.any():
                continue
            keys = labels[keep] * width + d[keep]
            target = self.counts[offset + qi]
            target += np.bincount(keys, minlength=target.size).reshape(target.shape)

    def knn_counts(self, k, radius):
        if k < 1:
            raise ValueError('k must be positive')
        r = min(int(radius), self.max_distance)
        out = np.zeros(self.counts.shape[:2], dtype=np.int64)
        if r < 0 or not len(self.counts):
            return out
        per_distance = self.counts[:, :, :r + 1].sum(axis=1)
        totals = per_distance.sum(axis=1)
        active = np.flatnonzero(totals)
        if not len(active):
            return out
        cumulative = np.cumsum(per_distance[active], axis=1)
        for pos, q in enumerate(active):
            if totals[q] < k:
                end = per_distance.shape[1] - 1
            else:
                end = int(np.searchsorted(cumulative[pos], k, side='left'))
            out[q] = self.counts[q, :, :end + 1].sum(axis=1)
        return out


def merge_histograms(histograms):
    histograms = list(histograms)
    if not histograms:
        raise ValueError('no histograms to merge')
    shape, max_distance = histograms[0].counts.shape, histograms[0].max_distance
    for h in histograms[1:]:
        if h.counts.shape != shape or h.max_distance != max_distance:
            raise ValueError('histogram shapes differ')
    total = histograms[0].counts.copy()
    for h in histograms[1:]:
        total += h.counts
    return ClassDistanceHistogram(total, max_distance)


def build_histogram(index, labels, queries, *, max_distance=None, classes=None):
    labels, detected = _labels(labels, index.rows)
    if classes is None:
        classes = detected
    elif classes < detected:
        raise ValueError('classes smaller than observed labels')
    q = _matrix(queries, len(index.bin_counts))
    limit = len(index.bin_counts) if max_distance is None else min(int(max_distance), len(index.bin_counts))
    hist = ClassDistanceHistogram.empty(len(q), classes, limit)
    for i, j, _, m, distances, valid in index.mismatch_chunks(q):
        hist.update(i, distances, labels[j:j + m], valid)
    return hist


def build_shard_histograms(index, labels, queries, shards, *, max_distance=None):
    labels, classes = _labels(labels, index.rows)
    return [build_histogram(index.restrict(rows), labels[rows], queries,
                            max_distance=max_distance, classes=classes)
            for rows in shards]


def one_pass_knn_counts(index, labels, queries, k, radius):
    """One-pass bounded baseline: a k-heap plus class counts up to the current k-th distance."""
    if k < 1:
        raise ValueError('k must be positive')
    q = _matrix(queries, len(index.bin_counts))
    labels, classes = _labels(labels, index.rows)
    r = min(int(radius), len(index.bin_counts))
    out = np.zeros((len(q), classes), dtype=np.int64)
    if r < 0 or not len(q):
        return out
    for i in range(0, len(q), index.query_block):
        block = q[i:i + index.query_block]
        b = len(block)
        heaps = [[] for _ in range(b)]
        thresholds = [r] * b
        counts = np.zeros((b, classes, r + 1), dtype=np.int64)
        for _, j, _, m, distances, valid in index.mismatch_chunks(block):
            for qi in range(b):
                if valid[qi] <= 0:
                    continue
                heap, threshold = heaps[qi], thresholds[qi]
                for row in range(m):
                    d = int(distances[qi, row])
                    if d > threshold:
                        continue
                    counts[qi, labels[j + row], d] += 1
                    if len(heap) < k:
                        heapq.heappush(heap, -d)
                    elif -heap[0] > d:
                        heapq.heapreplace(heap, -d)
                    if len(heap) >= k:
                        new_threshold = -heap[0]
                        if new_threshold < threshold:
                            counts[qi, :, new_threshold + 1:] = 0
                            threshold = new_threshold
                            thresholds[qi] = threshold
        for qi, heap in enumerate(heaps):
            if heap:
                out[i + qi] = counts[qi, :, :-heap[0] + 1].sum(axis=1)
    return out


def two_pass_knn_counts(index, labels, queries, k, radius):
    """Independent two-pass oracle used by tests to validate the one-pass baseline."""
    if k < 1:
        raise ValueError('k must be positive')
    q = _matrix(queries, len(index.bin_counts))
    labels, classes = _labels(labels, index.rows)
    r = min(int(radius), len(index.bin_counts))
    out = np.zeros((len(q), classes), dtype=np.int64)
    if r < 0 or not len(q):
        return out
    for i in range(0, len(q), index.query_block):
        block = q[i:i + index.query_block]
        b = len(block)
        heaps = [[] for _ in range(b)]
        for _, _, _, m, distances, valid in index.mismatch_chunks(block):
            for qi in range(b):
                if valid[qi] <= 0:
                    continue
                heap = heaps[qi]
                for d in distances[qi][distances[qi] <= r]:
                    value = int(d)
                    if len(heap) < k:
                        heapq.heappush(heap, -value)
                    elif -heap[0] > value:
                        heapq.heapreplace(heap, -value)
        thresholds = [-heap[0] if heap else -1 for heap in heaps]
        answer = np.zeros((b, classes), dtype=np.int64)
        for _, j, _, m, distances, valid in index.mismatch_chunks(block):
            for qi in range(b):
                if valid[qi] <= 0 or thresholds[qi] < 0:
                    continue
                keep = distances[qi] <= thresholds[qi]
                for row in np.flatnonzero(keep):
                    answer[qi, labels[j + row]] += 1
        out[i:i + b] = answer
    return out
