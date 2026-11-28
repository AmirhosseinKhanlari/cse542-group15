"""Fold-local quantization, exact (app, vector) deduplication and the deterministic per-app cap (P5, P7)."""
import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import ROOT, SEED  # noqa: F401
from drift_detection.drift_psi import bin_indices, fit_reference
from pipeline.partitioning import FEATURE_COLUMNS


@dataclass
class Quantizer:
    """Decile edges fitted on reference flows only (`drift_psi.fit_reference`); constant features dropped."""
    edges: dict
    features: list = field(default_factory=list)

    @classmethod
    def fit(cls, X, columns=FEATURE_COLUMNS):
        ref = fit_reference(pd.DataFrame(X, columns=list(columns)), list(columns))
        return cls(ref, list(ref))

    @property
    def counts(self):
        return np.array([len(r['edges']) + 1 for r in self.edges.values()], dtype=np.int64)

    def transform(self, X, columns=FEATURE_COLUMNS):
        """int8 bins (rows x F'); -1 where a value is NaN/inf (missing)."""
        frame = pd.DataFrame(X, columns=list(columns))
        bins = bin_indices(self.edges, frame)
        if bins.size and bins.max() > 127:
            raise ValueError('more than 127 bins')
        return bins.astype(np.int8)


@dataclass
class Reference:
    """Reference rows grouped by app: rows bounds[a]:bounds[a+1] belong to app a (in `apps` order)."""
    bins: np.ndarray        # int8 (rows, F')
    bounds: np.ndarray      # int64 (apps + 1,)
    apps: np.ndarray        # app indices (into Flows.app_ids), sorted
    labels: np.ndarray      # int8 per app
    eligible: np.ndarray    # bool per app
    distinct: np.ndarray    # distinct-vector count per app (before the cap)
    cap: int                # 0 = uncapped

    @property
    def n_rows(self):
        return int(self.bounds[-1])


def distinct_vectors(bins, app):
    """Exact (app, vector) deduplication. Returns (sorted unique apps, per-app list of unique row arrays in
    lexicographic vector order). Order does not depend on the input row order."""
    order = np.lexsort(bins.T[::-1])
    order = order[np.argsort(app[order], kind='stable')]
    b, a = bins[order], app[order]
    if len(b):
        new = np.ones(len(b), dtype=bool)
        new[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1]).any(axis=1)
        b, a = b[new], a[new]
    apps, starts = np.unique(a, return_index=True)
    ends = np.append(starts[1:], len(a))
    return apps, [b[s:e] for s, e in zip(starts, ends)]


def cap_rule(distinct_counts, quantile=0.10):
    """C = floor(Q_quantile(d_a)), at least 1 (protocol P7)."""
    return max(1, int(np.floor(np.quantile(np.asarray(distinct_counts, dtype=float), quantile))))


def select_capped(vectors, app_id, cap, seed=SEED):
    """The `cap` vectors with the smallest sha256(seed|app_id|vector bytes); returned in that key order."""
    keys = [hashlib.sha256(f'{seed}|{app_id}|'.encode() + v.tobytes()).digest() for v in vectors]
    pick = sorted(range(len(vectors)), key=keys.__getitem__)[:cap]
    return vectors[pick]


def build_reference(bins, app, app_label, app_ids, *, capped=True, cap=None, quantile=0.10, seed=SEED):
    """Reference from binned flows of the fold's reference apps. With `capped`, apps with fewer than C
    distinct vectors are ineligible (no rows), every eligible app contributes exactly C rows."""
    apps, groups = distinct_vectors(bins, app)
    distinct = np.array([len(g) for g in groups], dtype=np.int64)
    width = bins.shape[1]
    if capped:
        cap = cap_rule(distinct, quantile) if cap is None else int(cap)
        eligible = distinct >= cap
        rows = [select_capped(g, app_ids[a], cap, seed) if e else np.empty((0, width), np.int8)
                for a, g, e in zip(apps, groups, eligible)]
    else:
        cap, eligible, rows = 0, np.ones(len(apps), dtype=bool), groups
    sizes = np.array([len(r) for r in rows], dtype=np.int64)
    bounds = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    stacked = np.concatenate(rows) if len(rows) else np.empty((0, width), np.int8)
    return Reference(np.ascontiguousarray(stacked, dtype=np.int8), bounds, apps.astype(np.int64),
                     np.asarray(app_label)[apps].astype(np.int8), eligible, distinct, cap)
