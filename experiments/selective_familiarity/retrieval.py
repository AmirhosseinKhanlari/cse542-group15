"""Exact kNN distances for the selective-familiarity analysis.

The pipeline's familiarity recorder stores only ``d_1``.  This module reconstructs ``d_1`` (and, on the small
development workload, ``d_k``) with the same binning and the same mismatch distance as the pipeline:

* distance = number of the query's valid features whose bin differs from the reference row;
* missing query features (``-1``) are ignored;
* a reference row must be complete (the pipeline refuses a reference with missing cells);
* no approximation and no backend optimisation is used.

The CAL stream is the only new retrieval workload.  The recorded STREAM ``d_1`` is used for the final evaluation and
is checked against a recomputation on the development workload.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from drift_detection import drift_psi
from pipeline.class_distance_knn import PackedMismatchScanner


def edges_for(workload, columns):
    edges = workload.schema['binning']['edges']
    return {name: {'edges': list(edges[name])} for name in columns}


def bin_counts_for(workload, columns) -> np.ndarray:
    edges = workload.schema['binning']['edges']
    return np.asarray([len(edges[name]) + 1 for name in columns], dtype=np.int64)


def bin_matrix(workload, columns, X) -> np.ndarray:
    return drift_psi.bin_indices(edges_for(workload, columns), pd.DataFrame(X, columns=columns)).astype(np.int16)


def exact_k_distances(reference: np.ndarray, bin_counts: np.ndarray, queries: np.ndarray,
                      ks=(1,), *, query_block: int = 64, ref_chunk: int = 2048) -> dict[int, np.ndarray]:
    """Exact k-th smallest mismatch distance per query, for each ``k`` in ``ks``.

    ``reference`` must be a complete int matrix (no ``-1``).  ``queries`` may contain ``-1``.  A query with no
    valid feature gets ``-1`` for every k (the pipeline's "no eligible reference row" convention).
    """
    ks = sorted({int(k) for k in ks})
    if not ks or ks[0] < 1:
        raise ValueError('ks must contain positive integers')
    reference = np.asarray(reference)
    queries = np.asarray(queries)
    if reference.ndim != 2 or queries.ndim != 2 or reference.shape[1] != queries.shape[1]:
        raise ValueError('reference and queries must be aligned feature matrices')
    if (reference < 0).any():
        raise ValueError('the exact backend requires a complete reference')
    n = len(queries)
    maxk = ks[-1]
    best = np.full((n, maxk), np.iinfo(np.int16).max, dtype=np.int16)
    valid_counts = np.zeros(n, dtype=np.int32)
    if n == 0 or len(reference) == 0:
        return {k: np.full(n, -1, dtype=np.int32) for k in ks}
    scanner = PackedMismatchScanner(reference, bin_counts, query_block=query_block, ref_chunk=ref_chunk)
    for i, _j, nq, _nr, dist, valid in scanner.mismatch_chunks(queries):
        block = best[i:i + nq]
        comb = np.concatenate([block, np.asarray(dist, dtype=np.int16)], axis=1)
        block[:] = np.partition(comb, maxk - 1, axis=1)[:, :maxk]
        valid_counts[i:i + nq] = valid
    out = {k: best[:, k - 1].astype(np.int32) for k in ks}
    for k in ks:
        out[k][valid_counts == 0] = -1
    return out


def exact_d1(reference: np.ndarray, bin_counts: np.ndarray, queries: np.ndarray, **kwargs) -> np.ndarray:
    """Faster d1-only path (running minimum instead of a k-min merge)."""
    reference = np.asarray(reference)
    queries = np.asarray(queries)
    if reference.ndim != 2 or queries.ndim != 2 or reference.shape[1] != queries.shape[1]:
        raise ValueError('reference and queries must be aligned feature matrices')
    if (reference < 0).any():
        raise ValueError('the exact backend requires a complete reference')
    n = len(queries)
    out = np.full(n, np.iinfo(np.int16).max, dtype=np.int16)
    valid_counts = np.zeros(n, dtype=np.int32)
    if n == 0 or len(reference) == 0:
        return np.full(n, -1, dtype=np.int32)
    scanner = PackedMismatchScanner(reference, bin_counts, query_block=kwargs.get('query_block', 64),
                                    ref_chunk=kwargs.get('ref_chunk', 2048))
    for i, _j, nq, _nr, dist, valid in scanner.mismatch_chunks(queries):
        out[i:i + nq] = np.minimum(out[i:i + nq], np.asarray(dist, dtype=np.int16).min(axis=1))
        valid_counts[i:i + nq] = valid
    out = out.astype(np.int32)
    out[valid_counts == 0] = -1
    return out


def reference_matrix(workload, columns, rows: int) -> np.ndarray:
    """The workload's REF rows: TRAIN ranks below ``rows``, binned exactly as the retrieval recorder does."""
    from pipeline.kernel import monitor as psi_monitor
    X, _ = psi_monitor.features_only(workload, 'TRAIN', columns, max_rank=int(rows))
    bins = bin_matrix(workload, columns, X)
    if (bins < 0).any():
        raise ValueError('REF rows contain missing feature values; the pipeline would refuse this reference')
    if len(bins) != int(rows):
        raise ValueError(f'asked for {rows} REF rows, got {len(bins)}')
    return bins


def cal_matrix(workload, columns) -> tuple[np.ndarray, np.ndarray]:
    """All CAL rows, binned; returns (row_uid, bins)."""
    import pyarrow.parquet as pq
    from pipeline.kernel import monitor as psi_monitor
    X, _ = psi_monitor.features_only(workload, 'CAL', columns)
    uids = np.concatenate([
        pq.read_table(workload.path / 'labels' / 'CAL' / f'{day}.parquet', columns=['row_uid'])['row_uid'].to_numpy()
        for day in workload.days('CAL')
    ])
    if len(uids) != len(X):
        raise ValueError('CAL feature and label rows differ')
    return uids, bin_matrix(workload, columns, X)


def cache_path(root: Path, name: str) -> Path:
    return Path(root) / f'{name}.npz'
