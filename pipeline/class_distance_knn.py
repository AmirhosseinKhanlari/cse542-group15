"""Exact, tie-inclusive retrieval on streamed integer distance tiles. See docs/developer/class-distance-knn.md."""
from copy import copy
from dataclasses import dataclass
import heapq
from operator import index as integer
from time import perf_counter_ns

import numpy as np

from pipeline.flow_retrieval import BoundedBruteForce, _matrix
from pipeline.knn_wire import Frame


def _positive(n, name):
    n = integer(n)
    if not 0 < n <= 0xffffffff:
        raise ValueError(f'{name} must be a positive uint32')
    return n


def _labels(labels, rows, classes=None):
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != rows or y.dtype.kind not in 'iu' or (rows and int(y.min()) < 0):
        raise ValueError('expected one non-negative integer class per reference row')
    needed = int(y.max()) + 1 if rows else 1
    c = _positive(needed if classes is None else classes, 'classes')
    if needed > c:
        raise ValueError('label outside the shared class vocabulary')
    return y, c  # reductions, no N-row cast or Boolean validation mask


def contiguous_shards(rows, count):
    n, extra = divmod(rows, _positive(count, 'shards'))
    edges = [s * n + min(s, extra) for s in range(count + 1)]
    return [slice(a, b) for a, b in zip(edges, edges[1:])]


def interleaved_shards(rows, count):
    return [slice(s, rows, count) for s in range(_positive(count, 'shards'))]


def _partition(shards, rows):
    """Validate a once-only cover without an N-row membership map (one stride, arbitrary arrival order)."""
    parts = tuple(shards)
    if not parts or not all(isinstance(p, slice) for p in parts):
        raise ValueError('expected a partition of basic slices')
    spans, stride = [], None
    for p in parts:
        a, stop, step = p.indices(rows)
        n = len(range(a, stop, step))
        if not n:
            continue
        if step <= 0 or (stride is not None and step != stride):
            raise ValueError('shards must have a common positive stride')
        stride = step
        spans.append((a % step, a // step, n))
    next_pos, total = {}, 0
    for lane, start, n in sorted(spans):
        if start != next_pos.get(lane, 0):
            raise ValueError('overlapping or missing shard rows')
        next_pos[lane] = start + n
        total += n
    if total != rows:
        raise ValueError('incomplete shard coverage')
    return parts


class PackedMismatchScanner(BoundedBruteForce):
    def __init__(self, reference, bin_counts, **kwargs):
        super().__init__(reference, bin_counts, packed_only=True, **kwargs)

    def restrict(self, rows):
        """Serial simulator: basic slices borrow packed words and the same mutable scratch."""
        if not isinstance(rows, slice):
            raise ValueError('a shard must be a basic row slice')
        shard = copy(self)
        shard.data = self.data[:, rows]
        shard.rows = shard.data.shape[1]
        shard._buffers = self._scratch()
        return shard

    def mismatch_chunks(self, queries):
        """Yield (query start, row start, query count, row count, distances, valid counts); tiles are borrowed."""
        width = len(self.bin_counts)
        q = _matrix(queries, width)
        if not self.rows:
            return
        for i in range(0, len(q), self.query_block):
            block = q[i:i + self.query_block]
            valid = np.count_nonzero(block >= 0, axis=1)
            missing = (width - valid)[:, None]
            for j, dist in self._packed_mismatch_tiles(block, self._scratch()):
                # Missing query nibbles always differed. Padding nibbles never differed.
                np.subtract(dist, missing, out=dist, casting='unsafe')
                yield i, j, len(block), dist.shape[1], dist, valid


@dataclass
class ClassDistanceHistogram:
    counts: np.ndarray
    features: int

    @property
    def max_distance(self):
        return self.counts.shape[2] - 1

    @classmethod
    def empty(cls, queries, classes, max_distance, features=None):
        if max_distance < 0:
            raise ValueError('max_distance must be non-negative')
        return cls(np.zeros((queries, classes, max_distance + 1), np.int64),
                   max_distance if features is None else features)

    def update(self, offset, distances, labels, valid):
        """Accumulate a backend-independent tile: one contribution per eligible reference position."""
        width = self.max_distance + 1
        # intp before multiplication: e.g. uint8 class * 58 can wrap. Only widen this row chunk.
        base = labels.astype(np.intp, copy=False) * width
        for qi in np.flatnonzero(valid):
            d = distances[qi]
            if self.max_distance >= valid[qi]:
                keys = base + d.astype(np.intp, copy=False)
            else:
                keep = d <= self.max_distance
                if not keep.any():
                    continue
                keys = base[keep] + d[keep].astype(np.intp, copy=False)
            target = self.counts[offset + qi]
            target += np.bincount(keys, minlength=target.size).reshape(target.shape)

    def knn_counts(self, k, radius):
        k = _positive(k, 'k')
        r = min(integer(radius), self.features)
        if r > self.max_distance:
            raise ValueError('requested radius not covered by this histogram')
        out = np.zeros(self.counts.shape[:2], np.int64)
        if r >= 0:
            for i, counts in enumerate(self.counts):
                prefix = counts[:, :r + 1].sum(axis=0).cumsum()
                t = min(r, prefix.searchsorted(k))
                out[i] = counts[:, :t + 1].sum(axis=1)
        return out

    def add(self, other):
        if self.counts.shape != other.counts.shape or self.features != other.features:
            raise ValueError('histogram schemas differ')
        self.counts += other.counts

    def _write_grid(self, cfg, out):
        # All radii are already clamped to the scan's coverage. Only one C x bins prefix is live.
        if len(cfg) == 1:
            out[0] = self.knn_counts(*cfg[0])
            return
        for p, counts in enumerate(self.counts):
            votes = counts.cumsum(axis=1)
            ranks = votes.sum(axis=0)
            for a, (k, r) in enumerate(cfg):
                out[a, p] = votes[:, min(r, ranks.searchsorted(k))] if r >= 0 else 0


def merge_histograms(histograms):
    it = iter(histograms)
    first = next(it, None)
    if first is None:
        raise ValueError('no histograms to merge')
    out = ClassDistanceHistogram(first.counts.copy(), first.features)
    del first
    for local in it:
        out.add(local)
        del local
    return out


def _votes(labels, classes):
    return np.bincount(labels.astype(np.intp, copy=False), minlength=classes)


class TopK:
    """At most k labeled records, plus only the unretained votes at the full heap's boundary."""

    def __init__(self, k, radius, distances, labels, overflow):
        self.k, self.radius = k, radius
        self.d, self.y, self.overflow = distances, labels, overflow
        self.limit = int(distances.max()) if len(distances) == k else radius

    @classmethod
    def empty(cls, k, radius, classes, label_dtype):
        return cls(k, radius, np.empty(0, np.uint8 if radius < 256 else np.uint16),
                   np.empty(0, label_dtype), np.zeros(classes, np.int64))

    def update(self, distances, labels):
        """Chunk selection. Never concatenate the entire reference or enumerate boundary ties in Python."""
        if len(self.d) == self.k:
            ties = distances == self.limit
            if ties.any():
                self.overflow += _votes(labels[ties], len(self.overflow))
            keep = distances < self.limit
        else:
            keep = distances <= self.radius
        if not keep.any():
            return
        d = np.concatenate((self.d, distances[keep]))
        y = np.concatenate((self.y, labels[keep]))
        if len(d) > self.k:
            order = np.argpartition(d, self.k - 1)
            limit = int(d[order[self.k - 1]])
            if limit < self.limit:
                self.overflow.fill(0)
            rest = order[self.k:]
            lost = rest[d[rest] == limit]
            if len(lost):
                self.overflow += _votes(y[lost], len(self.overflow))
            d, y = d[order[:self.k]], y[order[:self.k]]
        if len(d) == self.k:
            self.limit = int(d.max())
        self.d, self.y = d, y

    def merge(self, other):
        if (self.k, self.radius, len(self.overflow)) != (other.k, other.radius, len(other.overflow)):
            raise ValueError('neighbor schemas differ')
        self.update(other.d, other.y)
        # A global k-th distance cannot exceed any full shard's k-th distance.
        if self.limit == other.limit:
            self.overflow += other.overflow

    def counts(self, k, radius):
        if not 0 < k <= self.k or radius > self.radius:
            raise ValueError('configuration not covered by this neighbor summary')
        if k == self.k and radius == self.radius:
            return _votes(self.y, len(self.overflow)) + self.overflow
        t = min(radius, self.limit)
        if k < len(self.d):
            t = min(t, int(np.partition(self.d, k - 1)[k - 1]))
        out = _votes(self.y[self.d <= t], len(self.overflow))
        if t == self.limit:
            out += self.overflow
        return out

    def _write_grid(self, cfg, out):
        if len(cfg) == 1:
            out[0] = self.counts(*cfg[0])
            return
        # Count each retained label once across the grid. No k x classes prefix array.
        order = np.argsort(self.d, kind='stable')
        d, y = self.d[order], self.y[order]
        cuts = []
        for a, (k, radius) in enumerate(cfg):
            t = min(radius, int(d[k - 1])) if k <= len(d) else radius
            cuts.append((int(d.searchsorted(t, side='right')), a))
        votes = np.zeros_like(self.overflow)
        prev = 0
        for stop, a in sorted(cuts):
            if stop > prev:
                votes += _votes(y[prev:stop], len(votes))
                if stop == len(d):  # includes the retained boundary and hence its extra votes
                    votes += self.overflow
                prev = stop
            out[a] = votes


class _LabeledHeap:
    def __init__(self, k, radius, classes):
        self.k, self.radius, self.classes = k, radius, classes
        self.heap = []
        self.overflow = {}  # clearing a falling boundary costs only its touched classes

    def update(self, distances, labels):
        heap, k = self.heap, self.k
        limit = -heap[0][0] if len(heap) == k else self.radius
        if len(distances) and int(distances.min()) > limit:
            return
        for value, label in zip(distances, labels):
            d = int(value)
            if d > limit:
                continue
            c = int(label)
            if len(heap) < k:
                heapq.heappush(heap, (-d, c))
                if len(heap) == k:
                    limit = -heap[0][0]
            elif d == limit:
                self.overflow[c] = self.overflow.get(c, 0) + 1
            elif d < limit:
                _, evicted = heapq.heapreplace(heap, (-d, c))
                if -heap[0][0] == limit:
                    self.overflow[evicted] = self.overflow.get(evicted, 0) + 1
                else:
                    limit = -heap[0][0]
                    self.overflow.clear()

    def summary(self, label_dtype):
        n = len(self.heap)
        d = np.fromiter((-d for d, _ in self.heap), np.uint16 if self.radius >= 256 else np.uint8, n)
        y = np.fromiter((y for _, y in self.heap), label_dtype, n)
        overflow = np.zeros(self.classes, np.int64)
        for c, n in self.overflow.items():
            overflow[c] = n
        return TopK(self.k, self.radius, d, y, overflow)


@dataclass
class RetrievalStats:
    distance_ns: int = 0
    aggregation_ns: int = 0
    extraction_ns: int = 0
    encode_ns: int = 0
    decode_ns: int = 0
    merge_ns: int = 0
    wire_bytes: int = 0
    messages: int = 0
    largest_message_bytes: int = 0

    def time(self, field, fn, *args):
        start = perf_counter_ns()
        value = fn(*args)
        setattr(self, field, getattr(self, field) + perf_counter_ns() - start)
        return value


def _scan(index, labels, q, classes, method, k, r, stats):
    start, prev = perf_counter_ns(), stats.distance_ns
    if hasattr(index, 'histogram'):
        if method != 'histogram':
            raise ValueError('bitmap indexes support histogram retrieval only')
        index.validate_labels(labels, classes)
        state = index.histogram(q, max(0, r))
        stats.aggregation_ns += perf_counter_ns() - start
        return state
    if method == 'histogram':
        state = ClassDistanceHistogram.empty(len(q), classes, max(0, r), len(index.bin_counts))
    elif method == 'heap':
        state = [_LabeledHeap(k, r, classes) for _ in q]
    else:
        state = [TopK.empty(k, r, classes, labels.dtype) for _ in q]
    tiles = iter(index.mismatch_chunks(q))
    while (tile := stats.time('distance_ns', next, tiles, None)) is not None:
        i, j, _, n, d, valid = tile
        y = labels[j:j + n]
        if method == 'histogram':
            state.update(i, d, y, valid)
        else:
            for p in np.flatnonzero(valid):
                state[i + p].update(d[p], y)
    if method == 'heap':
        state = [heap.summary(labels.dtype) for heap in state]
    stats.aggregation_ns += perf_counter_ns() - start - (stats.distance_ns - prev)
    return state


def build_histogram(index, labels, queries, *, max_distance=None, classes=None):
    """Explicit materialization API; the returned Q x C x bins array is output, not bounded scratch."""
    y, c = _labels(labels, index.rows, classes)
    q = _matrix(queries, len(index.bin_counts))
    limit = len(index.bin_counts) if max_distance is None else min(integer(max_distance), len(index.bin_counts))
    if limit < 0:
        raise ValueError('negative histogram limit')
    return _scan(index, y, q, c, 'histogram', 1, limit, RetrievalStats())


def build_shard_histograms(index, labels, queries, shards, *, max_distance=None):
    """Lazy local summaries. Shard descriptors must partition the reference exactly once."""
    y, c = _labels(labels, index.rows)
    for rows in _partition(shards, index.rows):
        yield build_histogram(index.restrict(rows), y[rows], queries, max_distance=max_distance, classes=c)


def _reduce_shards(index, labels, q, classes, method, k, r, shards, stats):
    total = None
    for rows in shards:
        part = index.restrict(rows)
        local = _scan(part, labels[rows], q, classes, method, k, r, stats)
        hist = method == 'histogram'
        frame = Frame(len(q), classes, part.rows, 0 if hist else k, max(0, r) if hist else r)
        if hist:
            packet = stats.time('encode_ns', frame.pack_hist, local.counts)
        else:
            packet = stats.time('encode_ns', frame.pack_top, local)
        del local
        if hist:
            incoming = ClassDistanceHistogram(stats.time('decode_ns', frame.unpack_hist, packet), len(index.bin_counts))
        else:
            incoming = stats.time('decode_ns', frame.unpack_top, packet, TopK)
        stats.wire_bytes += len(packet)
        stats.largest_message_bytes = max(stats.largest_message_bytes, len(packet))
        stats.messages += 1
        del packet
        start = perf_counter_ns()
        if total is None:
            total = incoming
        elif hist:
            total.add(incoming)
        else:
            for dest, src in zip(total, incoming):
                dest.merge(src)
        stats.merge_ns += perf_counter_ns() - start
        del incoming
    return total


METHODS = ('histogram', 'heap', 'partition')


def retrieve_many(index, labels, queries, configurations, *, method, shards=None, classes=None, stats=None, out=None):
    """One scan per query block, even for multiple (k, radius) pairs. Output: [configuration, query, class].

    None = direct; otherwise `shards` is a disjoint cover of basic slices, in arrival order.
    Each shard sees the same ordered query block and class vocabulary. The simulator serializes both arms.
    """
    width = len(index.bin_counts)
    cfg = [(_positive(k, 'k'), max(-1, min(integer(r), width))) for k, r in configurations]
    if method not in METHODS or not cfg:
        raise ValueError('expected a retrieval method and at least one configuration')
    if shards is not None:
        shards = _partition(shards, index.rows)
    y, c = _labels(labels, index.rows, classes)
    if hasattr(index, 'validate_labels'):
        index.validate_labels(y, c)
    q = _matrix(queries, width)
    k, r = map(max, zip(*cfg))
    stats = stats if stats is not None else RetrievalStats()
    shape = (len(cfg), len(q), c)
    if out is None:
        out = np.empty(shape, np.int64)
    elif out.shape != shape or out.dtype != np.int64 or not out.flags.writeable:
        raise ValueError('output must be a writable int64 array shaped (configurations, queries, classes)')
    if r < 0:
        out.fill(0)
        return out
    for i in range(0, len(q), index.query_block):
        block = q[i:i + index.query_block]
        if shards is None:
            summary = _scan(index, y, block, c, method, k, r, stats)
        else:
            summary = _reduce_shards(index, y, block, c, method, k, r, shards, stats)
        start = perf_counter_ns()
        if method == 'histogram':
            summary._write_grid(cfg, out[:, i:i + len(block)])
        else:
            for p, neighbors in enumerate(summary):
                neighbors._write_grid(cfg, out[:, i + p])
        stats.extraction_ns += perf_counter_ns() - start
        del summary
    return out


def one_pass_knn_counts(index, labels, queries, k, radius):
    return retrieve_many(index, labels, queries, [(k, radius)], method='heap')[0]


def partition_knn_counts(index, labels, queries, k, radius):
    return retrieve_many(index, labels, queries, [(k, radius)], method='partition')[0]


def two_pass_knn_counts(index, labels, queries, k, radius):
    """Legacy diagnostic: find the cutoff, then scan again for labels. Not the independent oracle or a timed arm."""
    k = _positive(k, 'k')
    y, c = _labels(labels, index.rows)
    q = _matrix(queries, len(index.bin_counts))
    radius = integer(radius)
    out = np.zeros((len(q), c), np.int64)
    for i in range(0, len(q), index.query_block):
        block = q[i:i + index.query_block]
        heaps = [[] for _ in block]
        for _, _, _, _, distances, valid in index.mismatch_chunks(block):
            for p in np.flatnonzero(valid):
                heap = heaps[p]
                for value in distances[p][distances[p] <= radius]:
                    d = int(value)
                    if len(heap) < k:
                        heapq.heappush(heap, -d)
                    elif d < -heap[0]:
                        heapq.heapreplace(heap, -d)
        for _, j, _, n, distances, valid in index.mismatch_chunks(block):
            for p in np.flatnonzero(valid):
                if heaps[p]:
                    out[i+p] += _votes(y[j:j+n][distances[p] <= -heaps[p][0]], c)
    return out
