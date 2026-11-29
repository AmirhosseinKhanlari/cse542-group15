"""Optional FAISS backend for exact, tie-inclusive kNN class votes.

This answers the same question as the native Rust arms (`rust/flow_index/src/knn.rs`,
`bitmap_knn.rs`) and the staged oracle (`experiments.rust_native_stage.knn_oracle`):

* Distance from a query to a reference row is the number of the query's *valid* (non-missing,
  `>= 0`) features whose bin differs. Missing query values (`-1`) are ignored; a valid
  out-of-vocabulary (OOV) value (`>= counts[f]`) never matches.
* For each `(k, radius)`: keep rows with distance `<= radius`, find the k-th smallest distance over
  all rows (all rows when fewer than `k` exist), and count **every** row at or below
  `min(radius, k-th distance)` per class, including all boundary ties.
* A query without valid features gets zero votes; a negative radius gives zero votes; radius is
  clamped to the feature width; `k` must be a positive uint32.
* The reference must be complete (every value in `0..counts[f]`); labels are row-aligned metadata,
  never features. Votes are `int64` `[configuration, query, class]` counts.

FAISS has no mismatch-count metric, so features are one-hot encoded and the distance is recovered
exactly from a FAISS metric with a per-query integer offset (see `docs/developer/faiss-knn.md`):

* ``binary``  -- `IndexBinaryFlat` (Hamming). Reference row: one bit per (feature, bin). Query: the
  bit of each valid in-vocabulary value; missing and OOV features set no bit. Per feature the Hamming
  contribution is 2 (in-vocabulary mismatch), 0 (match), 1 (missing) or 1 (OOV), so
  ``H = 2 * D + n_missing - n_oov``.
* ``flat-ip`` -- `IndexFlatIP` (float32 inner product of the same one-hot vectors). The inner
  product counts matching valid features, so ``D = V - IP`` with `V` valid features. All values are
  integers `<= features`, exact in float32 under any BLAS summation order.

FAISS `search(k)` breaks distance ties arbitrarily and `range_search` takes one scalar radius per
call, so neither alone gives the contract. Each block uses only distances, never neighbor identities:

* ``knn-range`` (default): `search(max k)` gives each query's k-th distances; the cutoff
  ``T = max over configurations of min(radius, k-th distance)`` is mapped to a strict FAISS radius
  per query; queries with equal FAISS radius share one `range_search`; returned rows are binned into
  a `(query, class, distance)` histogram and every configuration is extracted from prefix sums.
* ``range``: one `range_search` at the largest requested radius, then the same histogram.

FAISS is imported lazily; nothing else in the repository depends on it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np

ENCODINGS = ('binary', 'flat-ip')
STRATEGIES = ('knn-range', 'range')
_U32 = 2**32 - 1


def load_faiss():
    """Import FAISS or raise an ImportError naming the optional requirement."""
    try:
        import faiss  # noqa: PLC0415 - optional dependency
    except ImportError as exc:  # pragma: no cover - exercised only without FAISS
        raise ImportError('the FAISS backend needs the optional faiss-cpu package '
                          '(pip install -r experiments/requirements-faiss.txt)') from exc
    return faiss


def available():
    try:
        load_faiss()
    except ImportError:
        return False
    return True


@dataclass
class FaissStats:
    """Nanosecond timings and result counts accumulated over `retrieve_many` calls."""
    encode_ns: int = 0
    knn_ns: int = 0
    range_ns: int = 0
    aggregation_ns: int = 0
    extraction_ns: int = 0
    range_calls: int = 0
    range_results: int = 0
    extra: dict = field(default_factory=dict)


def _integer_matrix(x, name):
    x = np.asarray(x)
    if x.ndim != 2 or not (np.issubdtype(x.dtype, np.integer) or x.size == 0):
        raise ValueError(f'expected a fixed-width integer bin matrix for {name} (missing = -1)')
    return x.astype(np.int64, copy=False)


def _counts(counts):
    c = np.asarray(counts)
    if c.ndim != 1 or c.size == 0 or c.size > 65535 or not np.issubdtype(c.dtype, np.integer):
        raise ValueError('invalid feature bin counts')
    c = c.astype(np.int64)
    if (c <= 0).any() or (c > 32767).any():
        raise ValueError('invalid feature bin counts')
    return c


def _labels(labels, rows, classes):
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != rows or (y.size and not np.issubdtype(y.dtype, np.integer)):
        raise ValueError('expected one non-negative integer class per reference row')
    y = y.astype(np.int64)
    if (y < 0).any():
        raise ValueError('expected one non-negative integer class per reference row')
    needed = int(y.max()) + 1 if y.size else 1
    c = needed if classes is None else int(classes)
    if c <= 0 or c > _U32:
        raise ValueError('classes must be a positive uint32')
    if needed > c:
        raise ValueError('label outside the shared class vocabulary')
    dtype = np.uint8 if c <= 1 << 8 else np.uint16 if c <= 1 << 16 else np.uint32
    return y.astype(dtype), c


def _configs(configs, features):
    out = []
    for k, r in configs:
        k, r = int(k), int(r)
        if k <= 0 or k > _U32:
            raise ValueError('k must be a positive uint32')
        out.append((k, max(-1, min(r, features))))
    if not out:
        raise ValueError('expected at least one configuration')
    return out


class FaissKnnIndex:
    """Exact tie-inclusive class votes over an exact (flat) FAISS index of one-hot codes."""

    def __init__(self, reference, counts, labels, classes=None, encoding='binary', strategy='knn-range',
                 threads=1, range_block=64, max_results=2**18):
        if encoding not in ENCODINGS:
            raise ValueError(f'unknown FAISS encoding {encoding!r} ({", ".join(ENCODINGS)})')
        if strategy not in STRATEGIES:
            raise ValueError(f'unknown FAISS strategy {strategy!r} ({", ".join(STRATEGIES)})')
        if range_block < 1 or max_results < 1:
            raise ValueError('range_block and max_results must be positive')
        faiss = load_faiss()
        if threads is not None:
            faiss.omp_set_num_threads(int(threads))
        self.counts = _counts(counts)
        ref = _integer_matrix(reference, 'reference')
        if ref.shape[1] != len(self.counts):
            raise ValueError('expected a fixed-width integer bin matrix (missing = -1)')
        if (ref < -1).any():
            raise ValueError('expected a fixed-width integer bin matrix (missing = -1)')
        if (ref >= self.counts).any():
            raise ValueError('reference value outside its feature bin count')
        if (ref < 0).any():
            raise ValueError('the FAISS backend requires a complete reference (no missing cells)')
        self.rows, self.features = ref.shape
        self.labels, self.classes = _labels(labels, self.rows, classes)
        self.encoding, self.strategy = encoding, strategy
        self.range_block, self.max_results = int(range_block), int(max_results)
        self.offsets = np.concatenate([[0], np.cumsum(self.counts)]).astype(np.int64)
        self.bits = int(self.offsets[-1])
        if encoding == 'binary':
            self.dim = -(-self.bits // 8) * 8  # FAISS binary codes are whole bytes; padding bits are 0 on both sides
            self.index = faiss.IndexBinaryFlat(self.dim)
        else:
            self.dim = self.bits
            self.index = faiss.IndexFlatIP(self.dim)
        for start in range(0, self.rows, 8192):  # bounded one-hot temporaries
            self.index.add(self._encode_reference(ref[start:start + 8192]))

    # --------------------------------------------------------------------------------- encoding

    def _onehot(self, values, keep):
        """Rows x dim bool matrix with the bit of each kept (feature, value) set."""
        hot = np.zeros((len(values), self.dim), dtype=bool)
        rows, cols = np.nonzero(keep)
        hot[rows, self.offsets[cols] + values[rows, cols]] = True
        return hot

    def _pack(self, hot):
        if self.encoding == 'binary':
            return np.ascontiguousarray(np.packbits(hot, axis=1, bitorder='little'))
        return np.ascontiguousarray(hot, dtype=np.float32)

    def _encode_reference(self, ref):
        return self._pack(self._onehot(ref, np.ones(ref.shape, dtype=bool)))

    def _encode_queries(self, q):
        valid = q >= 0
        inv = valid & (q < self.counts)
        v = valid.sum(axis=1)
        if self.encoding == 'binary':
            offset = (~valid).sum(axis=1) - (valid & ~inv).sum(axis=1)  # H = 2 D + offset
        else:
            offset = v  # D = V - IP
        return self._pack(self._onehot(np.where(inv, q, 0), inv)), v, offset.astype(np.int64)

    def _to_distance(self, raw, offset):
        if self.encoding == 'binary':
            twice = raw.astype(np.int64) - offset
            if (twice & 1).any():
                raise AssertionError('Hamming parity violates the one-hot encoding')
            return twice >> 1
        return offset - np.rint(raw).astype(np.int64)

    def _faiss_radius(self, t, offset):
        """Strict FAISS radius selecting exactly distance <= t."""
        if self.encoding == 'binary':
            return np.maximum(2 * t + offset + 1, 0)  # IndexBinaryFlat keeps H < radius
        return offset - t - 0.5  # IndexFlatIP keeps IP > radius

    # -------------------------------------------------------------------------------- retrieval

    def persistent_bytes(self):
        """Logical bytes of the stored codes (as FAISS holds them) plus the packed labels."""
        per_row = self.dim // 8 if self.encoding == 'binary' else self.dim * 4
        return self.index.ntotal * per_row + self.labels.nbytes

    def histogram(self, q, cfg, stats):
        """Exact tie-inclusive `(query, class, distance)` histogram through each active query's cutoff.

        `q`: int64 queries, `cfg`: validated `_configs`. Returns `(active, hist, cutoff)`: the indices of queries with
        at least one valid feature, `int64 [len(active), classes, width]` row counts per distance (exact for every
        distance `<= cutoff`, zero above it) and the cutoff `T = max over configurations of min(radius, k-th
        distance)`. Queries without a valid feature are not in `active`. Shared by `retrieve_many` and the pipeline
        retrieval adapter (`pipeline.kernel.retrieval_backends`), which derives d1 and cells from it."""
        empty = (np.empty(0, np.int64), np.zeros((0, self.classes, 1), np.int64), np.empty(0, np.int64))
        radii = np.array([r for _, r in cfg])
        if len(q) == 0 or self.rows == 0 or radii.max() < 0:
            return empty
        started = time.perf_counter_ns()
        codes, v, offset = self._encode_queries(q)
        active = np.flatnonzero(v > 0)  # no valid feature -> zero votes
        stats.encode_ns += time.perf_counter_ns() - started
        if active.size == 0:
            return empty
        rmax = int(radii.max())
        if self.strategy == 'knn-range':
            started = time.perf_counter_ns()
            kmax = min(max(k for k, _ in cfg), self.rows)
            raw, _ = self.index.search(codes[active], kmax)
            stats.knn_ns += time.perf_counter_ns() - started
            dist = self._to_distance(raw, offset[active, None])  # ascending per query; ties irrelevant
            cutoff = np.full(len(active), -1, np.int64)
            for k, r in cfg:
                if r < 0:
                    continue
                kth = dist[:, k - 1] if k <= kmax else np.full(len(active), r, np.int64)
                cutoff = np.maximum(cutoff, np.minimum(r, kth))
        else:
            cutoff = np.full(len(active), rmax, np.int64)
        width = int(cutoff.max()) + 1
        hist = np.zeros((len(active), self.classes, width), np.int64)
        fr = self._faiss_radius(cutoff, offset[active])
        # Bound each call's worst-case result count (every row returned) as well as its query count.
        per_call = max(1, min(self.range_block, self.max_results // self.rows))
        for value in np.unique(fr):
            group = np.flatnonzero(fr == value)
            for s in range(0, len(group), per_call):
                part = group[s:s + per_call]
                started = time.perf_counter_ns()
                rad = int(value) if self.encoding == 'binary' else float(value)
                lims, raw, ids = self.index.range_search(codes[active[part]], rad)
                stats.range_ns += time.perf_counter_ns() - started
                stats.range_calls += 1
                stats.range_results += len(ids)
                started = time.perf_counter_ns()
                owner = np.repeat(np.arange(len(part)), np.diff(lims).astype(np.int64))
                d = self._to_distance(raw, offset[active[part]][owner])
                if len(d) and (d.min() < 0 or (d > cutoff[part][owner]).any()):
                    raise AssertionError('FAISS range result outside the requested distance')
                cell = (part[owner] * self.classes + self.labels[ids].astype(np.int64)) * width + d
                hist += np.bincount(cell, minlength=hist.size).reshape(hist.shape)
                stats.aggregation_ns += time.perf_counter_ns() - started
        return active, hist, cutoff

    def retrieve_many(self, queries, configs, stats=None):
        """`[configuration, query, class]` int64 votes for every configuration from one pass."""
        stats = FaissStats() if stats is None else stats
        cfg = _configs(configs, self.features)
        q = _integer_matrix(queries, 'queries')
        if q.shape[1] != self.features or (q < -1).any():
            raise ValueError('expected a fixed-width integer bin matrix (missing = -1)')
        out = np.zeros((len(cfg), len(q), self.classes), np.int64)
        active, hist, _ = self.histogram(q, cfg, stats)
        if active.size == 0:
            return out
        width = hist.shape[2]
        started = time.perf_counter_ns()
        prefix = np.cumsum(hist, axis=2)
        ranks = prefix.sum(axis=1)  # rows with distance <= d, all classes
        rows = np.arange(len(active))
        for a, (k, r) in enumerate(cfg):
            if r < 0:
                continue
            first = (ranks < k).sum(axis=1)  # first distance whose total reaches k (width when never)
            t = np.minimum(r, first)
            if (t >= width).any():
                raise AssertionError('configuration cutoff outside the retrieved histogram')
            out[a, active] = prefix[rows, :, t]
        stats.extraction_ns += time.perf_counter_ns() - started
        return out
