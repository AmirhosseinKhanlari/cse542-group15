"""Retrieval backend integration boundary (no backend is implemented here).

The coordinator's `retrieval` slot holds a `RetrievalBackend`: the coordinator opens it before the first batch,
closes it after the last and records `describe()`; a monitor (the conditional kNN-familiarity signal, M6) queries
it. Backends are owned by the backend workstream; docs/developer/retrieval-integration.md is the contract.
`resolve()` therefore never substitutes anything: it names where each candidate lives and refuses.

`verify_against_oracle` is the fail-closed exactness gate every adapter must pass on a pre-registered query subset,
against the existing independent oracle `experiments.cesnet_tls22_knn_bench.distance_histogram` (cells per distance
for one neutral class).
"""
from dataclasses import dataclass, field

import numpy as np

CONTRACT_VERSION = '0.1-draft'
OUTPUTS = ('d1', 'cells', 'votes')

CANDIDATES = {
    'exact_scan': 'oracle only: experiments.cesnet_tls22_knn_bench.distance_histogram (NumPy; too slow online)',
    'packed': 'rust/flow_index backend B (main); streaming loader packed_stream.rs on experiment/e-a1-fixed-memory '
              '(b2bdc4a, unmerged)',
    'bitmap': 'rust/flow_index BitmapKnnIndex, flow_distributed backends C / Ck (main)',
    'mantis_plain': 'flow_distributed backend Mt on experiment/aws-mantis-bitmap-integration (unmerged)',
    'mantis_rrr': 'rust/flow_index mantis_bench rrr_classes (main; local only, not in TCP workers)',
}


class RetrievalUnavailable(NotImplementedError):
    pass


@dataclass(frozen=True)
class RetrievalRequest:
    queries: np.ndarray                      # int8 [n, F]; -1 = missing (skipped)
    configs: tuple = ((1, None),)            # (k, r); r None = all features (uncensored d1)
    want: tuple = ('d1',)

    def __post_init__(self):
        if self.queries.dtype != np.int8 or self.queries.ndim != 2:
            raise ValueError('queries must be an int8 [n, F] bin matrix')
        if set(self.want) - set(OUTPUTS):
            raise ValueError(f'want must be a subset of {OUTPUTS}')


@dataclass
class RetrievalResult:
    d1: np.ndarray | None = None             # int32 [n]; -1 when no row is eligible
    cells: np.ndarray | None = None          # int64 [n, classes, F + 1], exact through each query's cutoff
    votes: np.ndarray | None = None          # int64 [configs, n, classes], tie-inclusive
    meta: dict = field(default_factory=dict)


class RetrievalBackend:
    """Interface. Adapters for subprocess (CLI + .npy) or TCP (HST1) transports implement these four methods."""

    def describe(self):
        raise NotImplementedError

    def open(self):
        raise NotImplementedError

    def query(self, request):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError


def resolve(name, **_):
    """No backend is implemented in this repository's kernel; refuse with the candidate's location."""
    where = CANDIDATES.get(name)
    raise RetrievalUnavailable(f'retrieval backend {name!r} is not integrated'
                               + (f' (candidate: {where}); see docs/developer/retrieval-integration.md' if where else
                                  f'; candidates: {sorted(CANDIDATES)}'))


def verify_against_oracle(result, oracle_cells, configs):
    """Fail-closed exactness check for one neutral class, using the existing oracle helpers unchanged.

    `oracle_cells`: int [n, F + 1] distance histogram from `distance_histogram`; `configs`: [(k, r)], r None = F.
    Checks d1 (first occupied level, -1 if none), cells through each query's cutoff (`cutoffs`) and tie-inclusive
    votes (`oracle_votes`). Raises AssertionError on the first mismatch."""
    from experiments.cesnet_tls22_knn_bench import cutoffs, oracle_votes
    oracle = np.asarray(oracle_cells, dtype=np.int64)
    width = oracle.shape[1]
    occupied = oracle > 0
    if result.d1 is not None:
        expected = np.where(occupied.any(axis=1), occupied.argmax(axis=1), -1)
        np.testing.assert_array_equal(np.asarray(result.d1), expected, err_msg='d1 differs from the oracle')
    for c, (k, r) in enumerate(configs):
        r = width - 1 if r is None else r
        if result.cells is not None:
            prefix = np.arange(width) <= cutoffs(oracle, k, r)[:, None]
            np.testing.assert_array_equal(np.asarray(result.cells)[:, 0, :][prefix], oracle[prefix],
                                          err_msg=f'cells differ (config {k, r})')
        if result.votes is not None:
            np.testing.assert_array_equal(np.asarray(result.votes)[c, :, 0], oracle_votes(oracle, k, r),
                                          err_msg=f'votes differ (config {k, r})')
    return True
