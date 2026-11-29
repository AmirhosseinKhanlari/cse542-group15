"""Retrieval backends behind the M2 contract (`pipeline.kernel.retrieval.RetrievalBackend`), selected by configuration.

Implemented here (M5/M6 engineering):
- `faiss`: exact FAISS (`pipeline/faiss_knn.py`, unchanged algorithm: `IndexBinaryFlat` over one-hot codes, the
  k-th distance from `search`, every row at or below the cutoff from `range_search`, distances recovered exactly with
  a per-query offset; never FAISS top-k identities, never an approximate index);
- `exact_scan`: the independent NumPy oracle (`experiments.cesnet_tls22_knn_bench.distance_histogram`) as a backend,
  for bounded runs and swap tests (too slow for full-rate online use).

Not implemented here (owned by the retrieval workstream, `../cse542-aws-mantis-bitmap-integration`): `ck`, `ck_stream`,
`packed`, `mantis_plain`, `mantis_rrr`. `make()` refuses them by name with their location; nothing is substituted.

Contract mapping (docs/developer/retrieval-integration.md; the oracle is authoritative):
- distance = number of the query's valid features (`>= 0`) whose bin differs; missing (`-1`) skipped; an unseen bin
  is a mismatch;
- cells `[n, classes, F + 1]`: rows per distance, exact through each query's cutoff (the max over configurations of
  `min(r, first level whose cumulative count reaches k)`); levels above it are zero;
- votes `[configs, n, classes]`: every row at or below the configuration's cutoff (tie-inclusive), the oracle's
  `oracle_votes` rule; `r < 0` gives zero;
- d1 = first occupied level (`-1` when the reference is empty);
- a query with **no valid feature** is at distance 0 from every row (the oracle's rule). `FaissKnnIndex` alone gives
  such a query zero votes (the Rust vote contract), so the adapter fills these queries explicitly.
"""
import time

import numpy as np

from pipeline.kernel.retrieval import CANDIDATES, RetrievalBackend, RetrievalResult, RetrievalUnavailable

CONTRACT_VERSION = '0.1-draft'
IMPLEMENTED = ('faiss', 'exact_scan')
ALIASES = {'bitmap_kstop': 'ck', 'rrr_classes': 'mantis_rrr', 'bitmap': 'ck'}     # names used by the R1-R4 arms
EXTERNAL = {'ck': CANDIDATES['bitmap'], 'ck_stream': 'BitmapKnnIndex::stream_neutral (retrieval workstream, eff8ea9)',
            'packed': CANDIDATES['packed'], 'mantis_plain': CANDIDATES['mantis_plain'],
            'mantis_rrr': CANDIDATES['mantis_rrr']}


def _resolve(configs, features):
    return [(int(k), features if r is None else int(r)) for k, r in configs]


def cells_to_outputs(cells, configs, features, want):
    """d1 and votes from exact cells (the oracle's `cutoffs` / `oracle_votes` rules, per class)."""
    total = cells.sum(axis=1)                                     # [n, F + 1] all classes
    out = {}
    if 'd1' in want:
        occupied = total > 0
        out['d1'] = np.where(occupied.any(axis=1), occupied.argmax(axis=1), -1).astype(np.int32)
    if 'votes' in want:
        width = cells.shape[2]
        prefix_all = np.cumsum(total, axis=1)
        prefix = np.cumsum(cells, axis=2)
        votes = np.zeros((len(configs), len(cells), cells.shape[1]), np.int64)
        rows = np.arange(len(cells))
        for c, (k, r) in enumerate(_resolve(configs, features)):
            if r < 0:
                continue
            reach = prefix_all >= k
            first = np.where(reach.any(axis=1), reach.argmax(axis=1), width - 1)
            t = np.minimum(first, min(r, width - 1))
            votes[c] = prefix[rows, :, t]
        out['votes'] = votes
    return out


class _Base(RetrievalBackend):
    name = None

    def __init__(self, reference, counts, labels=None, classes=None, exactness_queries=None, **options):
        self.reference = np.ascontiguousarray(reference, dtype=np.int8)
        self.counts = np.asarray(counts, dtype=np.int64)
        self.labels = np.zeros(len(self.reference), np.int64) if labels is None else np.asarray(labels, np.int64)
        self.classes = int(classes) if classes is not None else (int(self.labels.max()) + 1 if len(self.labels) else 1)
        self.options = options
        self.exactness_queries = exactness_queries
        self.stats = {'calls': 0, 'queries': 0, 'seconds': 0.0, 'convert_seconds': 0.0, 'kernel_seconds': 0.0,
                      'extract_seconds': 0.0}
        self.build_seconds = None
        self.exactness = None
        self.persistent = None

    @property
    def features(self):
        return self.reference.shape[1]

    def open(self):
        started = time.perf_counter()
        self._build()
        self.build_seconds = time.perf_counter() - started
        self.persistent = self.persistent_bytes()                     # before close() releases the index
        if self.exactness_queries is not None and len(self.exactness_queries):
            self.exactness = verify(self, self.exactness_queries)

    def close(self):
        self._release()

    def query(self, request):
        started = time.perf_counter()
        configs = list(request.configs)
        want = set(request.want)
        internal = configs + ([(1, None)] if 'd1' in want and (1, None) not in configs else [])
        cells, timing = self._cells(request.queries, internal)
        t0 = time.perf_counter()
        outputs = cells_to_outputs(cells, configs, self.features, want)
        extract = time.perf_counter() - t0
        seconds = time.perf_counter() - started
        self.stats['calls'] += 1
        self.stats['queries'] += len(request.queries)
        self.stats['seconds'] += seconds
        self.stats['convert_seconds'] += timing.get('convert', 0.0)
        self.stats['kernel_seconds'] += timing.get('kernel', 0.0)
        self.stats['extract_seconds'] += extract + timing.get('extract', 0.0)
        return RetrievalResult(d1=outputs.get('d1'), cells=cells if 'cells' in want else None,
                               votes=outputs.get('votes'),
                               meta={'seconds': seconds, **timing, 'transport': 'in_process', 'workers': 0})

    def describe(self):
        return {'backend': self.name, 'contract_version': CONTRACT_VERSION, 'reference_rows': int(len(self.reference)),
                'features': int(self.features), 'classes': self.classes, 'options': self.options,
                'build_seconds': self.build_seconds, 'persistent_bytes': self.persistent,
                'exactness_check': self.exactness, 'stats': dict(self.stats), 'transport': 'in_process',
                'approximate': False}


class ExactScanBackend(_Base):
    """The independent oracle as a backend (NumPy element comparisons). For swap tests and bounded runs."""
    name = 'exact_scan'

    def _build(self):
        pass

    def _release(self):
        pass

    def persistent_bytes(self):
        return int(self.reference.nbytes + self.labels.nbytes)

    def _cells(self, queries, configs):
        from experiments.cesnet_tls22_knn_bench import distance_histogram
        t0 = time.perf_counter()
        cells = np.zeros((len(queries), self.classes, self.features + 1), np.int64)
        for c in range(self.classes):
            rows = self.labels == c
            if rows.any():
                cells[:, c, :] = distance_histogram(self.reference[rows], queries)
        return cells, {'kernel': time.perf_counter() - t0}


class FaissBackend(_Base):
    """Exact FAISS through `pipeline.faiss_knn.FaissKnnIndex` (encoding `binary` or `flat-ip`; flat indexes only)."""
    name = 'faiss'

    def _build(self):
        from pipeline.faiss_knn import FaissKnnIndex
        opts = {k: v for k, v in self.options.items() if k in ('encoding', 'strategy', 'threads', 'range_block',
                                                                'max_results')}
        self.index = FaissKnnIndex(self.reference, self.counts, self.labels, classes=self.classes, **opts)

    def _release(self):
        self.index = None

    def persistent_bytes(self):
        return int(self.index.persistent_bytes()) if getattr(self, 'index', None) is not None else None

    def _cells(self, queries, configs):
        from pipeline.faiss_knn import FaissStats, _configs
        stats = FaissStats()
        q = np.asarray(queries).astype(np.int64)
        cfg = _configs([(k, self.features if r is None else r) for k, r in configs], self.features)
        t0 = time.perf_counter()
        active, hist, _ = self.index.histogram(q, cfg, stats)
        cells = np.zeros((len(q), self.classes, self.features + 1), np.int64)
        if len(active):
            cells[active, :, :hist.shape[2]] = hist
        empty = np.flatnonzero((q >= 0).sum(axis=1) == 0)                 # no valid feature: distance 0 to every row
        if len(empty) and len(self.reference):
            cells[empty, :, 0] = np.bincount(self.labels, minlength=self.classes)
        wall = time.perf_counter() - t0
        kernel = (stats.knn_ns + stats.range_ns) / 1e9
        return cells, {'convert': stats.encode_ns / 1e9, 'kernel': kernel,
                       'extract': (stats.aggregation_ns + stats.extraction_ns) / 1e9,
                       'python_overhead': wall - (stats.encode_ns + stats.knn_ns + stats.range_ns
                                                  + stats.aggregation_ns + stats.extraction_ns) / 1e9,
                       'range_calls': stats.range_calls, 'range_results': stats.range_results}


def make(name, reference, counts, labels=None, classes=None, exactness_queries=None, **options):
    if name == 'faiss':
        return FaissBackend(reference, counts, labels, classes, exactness_queries, **options)
    if name == 'exact_scan':
        return ExactScanBackend(reference, counts, labels, classes, exactness_queries, **options)
    where = EXTERNAL.get(name)
    raise RetrievalUnavailable(f'retrieval backend {name!r} is not integrated in this repository'
                               + (f' (owner: retrieval workstream; {where}); it must implement '
                                  f'pipeline.kernel.retrieval.RetrievalBackend and pass verify_against_oracle'
                                  if where else f'; implemented: {IMPLEMENTED}'))


def verify(backend, queries, configs=((1, None), (10, None), (1, 5))):
    """Fail-closed exactness gate (`verify_against_oracle`) on a pre-registered query subset, one neutral class."""
    from experiments.cesnet_tls22_knn_bench import distance_histogram
    from pipeline.kernel.retrieval import RetrievalRequest, verify_against_oracle
    q = np.ascontiguousarray(queries, dtype=np.int8)
    neutral = distance_histogram(backend.reference, q)
    result = backend.query(RetrievalRequest(q, tuple(configs), ('d1', 'cells', 'votes')))
    if backend.classes > 1:                                            # the oracle check is for one neutral class
        result = RetrievalResult(d1=result.d1, cells=result.cells.sum(axis=1, keepdims=True),
                                 votes=result.votes.sum(axis=2, keepdims=True))
    verify_against_oracle(result, neutral, [(k, r) for k, r in configs])
    return {'queries': int(len(q)), 'configs': [list(c) for c in configs], 'passed': True,
            'oracle': 'experiments.cesnet_tls22_knn_bench.distance_histogram'}
