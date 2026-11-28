"""One cross-fitting fold: RF on the fold's training apps, retrieval over exactly those apps, queries only
from held-out apps (P4). Stores per-query RF probabilities and per-app maxima keyed by flow ID."""
import gc
import resource
import time
from dataclasses import dataclass

import numpy as np

from . import guard
from .folds import nested_folds, sample_queries
from .reference import Quantizer, build_reference
from .rf import fit_rf, proba, tree_bytes
from .similarity import per_app_max_numpy


@dataclass
class FoldSpec:
    name: str              # 'o2' (outer) or 'o2i1' (inner)
    outer: int
    inner: int             # -1 for outer folds
    train_apps: np.ndarray
    query_apps: np.ndarray
    query_rows: np.ndarray
    query_weight: np.ndarray


def fold_specs(flows, n_outer_q, n_inner_q, k_outer=5, k_inner=4, seed=None):
    from . import SEED
    seed = SEED if seed is None else seed
    outer, inner = nested_folds(flows.app_package, flows.app_label, k_outer, k_inner, seed)
    specs = []
    for o in range(k_outer):
        for i in range(k_inner):
            tr = np.flatnonzero((outer != o) & (inner[o] != i) & (inner[o] >= 0))
            qa = np.flatnonzero((outer != o) & (inner[o] == i))
            rows, w = sample_queries(flows.app, flows.y, flows.flow_id, flows.app_label, qa, n_inner_q, seed, f'o{o}i{i}')
            specs.append(FoldSpec(f'o{o}i{i}', o, i, tr, qa, rows, w))
        tr = np.flatnonzero(outer != o)
        qa = np.flatnonzero(outer == o)
        rows, w = sample_queries(flows.app, flows.y, flows.flow_id, flows.app_label, qa, n_outer_q, seed, f'o{o}')
        specs.append(FoldSpec(f'o{o}', o, -1, tr, qa, rows, w))
    return specs, outer, inner


def check_isolation(flows, spec, reference_apps):
    """P4: reference apps == RF training apps; no query app or package in the reference."""
    train = set(spec.train_apps.tolist())
    if set(np.asarray(reference_apps).tolist()) != train:
        raise AssertionError(f'{spec.name}: reference apps differ from RF training apps')
    q_apps = set(np.unique(flows.app[spec.query_rows]).tolist())
    if q_apps & train or not q_apps <= set(spec.query_apps.tolist()):
        raise AssertionError(f'{spec.name}: a query app is in the reference')
    if {flows.app_package[a] for a in q_apps} & {flows.app_package[a] for a in train}:
        raise AssertionError(f'{spec.name}: a query package is in the reference')


def _remove(built):
    from pathlib import Path
    for k in ('index', 'reference', 'bounds'):
        Path(built[k]).unlink(missing_ok=True)
    Path(built['reference'].replace('.ref.npy', '.counts.npy')).unlink(missing_ok=True)


def maxrss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS


def run_fold(flows, spec, backend=None, *, fit=True, weighted_control=False, n_jobs=4, rf_gib=1.5,
             compressed=None, oracle_check=0, keep_files=False):
    """Returns (arrays, info). `backend` is a RustBackend (None: NumPy oracle). `compressed` is an optional
    second RustBackend whose maxima must equal `backend`'s (P16)."""
    t0 = time.perf_counter()
    train_rows = np.flatnonzero(np.isin(flows.app, spec.train_apps))     # file order
    q = spec.query_rows
    info = {'fold': spec.name, 'train_apps': int(len(spec.train_apps)), 'train_flows': int(len(train_rows)),
            'train_adware_apps': int((flows.app_label[spec.train_apps] == 1).sum()),
            'query_apps': int(len(np.unique(flows.app[q]))), 'queries': int(len(q))}
    arrays = {'flow_id': flows.flow_id[q], 'app': flows.app[q], 'y': flows.y[q], 'weight': spec.query_weight}
    Xtr, ytr = flows.X[train_rows], flows.y[train_rows]
    if fit:
        for weighted in ((False, True) if weighted_control else (False,)):
            guard(rf_gib)
            model, rinfo = fit_rf(Xtr, ytr, app=flows.app[train_rows], weighted=weighted, n_jobs=n_jobs)
            arrays['p_rf_w' if weighted else 'p_rf'] = proba(model, flows.X[q])
            rinfo['tree_array_bytes'] = tree_bytes(model)
            info['rf_weighted' if weighted else 'rf'] = rinfo
            del model
            gc.collect()
    # Quantization and references from the RF training flows only.
    tq = time.perf_counter()
    quant = Quantizer.fit(Xtr)
    ref_bins = quant.transform(Xtr)
    q_bins = quant.transform(flows.X[q])
    del Xtr
    info['features_binned'] = len(quant.features)
    info['bin_counts'] = quant.counts.tolist()
    info['reference_missing_cells'] = int((ref_bins < 0).sum())
    info['query_missing_cells'] = int((q_bins < 0).sum())
    refs = {}
    for variant, capped in (('capped', True), ('uncapped', False)):
        ref = build_reference(ref_bins, flows.app[train_rows], flows.app_label, flows.app_ids, capped=capped)
        check_isolation(flows, spec, ref.apps)
        refs[variant] = ref
        lab = ref.labels
        info[variant] = {'cap': ref.cap, 'rows': ref.n_rows,
                         'eligible': {'adware': int((ref.eligible & (lab == 1)).sum()), 'benign': int((ref.eligible & (lab == 0)).sum())},
                         'excluded': {'adware': int((~ref.eligible & (lab == 1)).sum()), 'benign': int((~ref.eligible & (lab == 0)).sum())},
                         'distinct_quantiles': {str(p): float(np.quantile(ref.distinct, p)) for p in (0, .1, .25, .5, .75, .9, 1)},
                         'distinct_by_class_median': {c: float(np.median(ref.distinct[lab == k])) for c, k in (('adware', 1), ('benign', 0))}}
        arrays[f'{variant}_ref_apps'] = ref.apps
        arrays[f'{variant}_ref_labels'] = ref.labels
        arrays[f'{variant}_eligible'] = ref.eligible
        arrays[f'{variant}_distinct'] = ref.distinct
        arrays[f'{variant}_rows'] = np.diff(ref.bounds)
    info['quantize_reference_seconds'] = time.perf_counter() - tq
    del ref_bins
    gc.collect()
    for variant, ref in refs.items():
        tr = time.perf_counter()
        if backend is None:
            S = per_app_max_numpy(ref.bins, ref.bounds, q_bins)
            arrays[f'{variant}_S'] = S
        else:
            built = backend.build(ref, quant.counts, f'{spec.name}.{variant}')
            maxima, valid, m = backend.query(built, q_bins, f'{spec.name}.{variant}')
            arrays[f'{variant}_max'] = maxima.astype(np.uint8)
            arrays[f'{variant}_valid'] = valid.astype(np.uint8)
            info[variant]['rust_build'] = built['build']
            info[variant]['rust_query'] = m
            if oracle_check:
                n = min(oracle_check, len(q))
                S = per_app_max_numpy(ref.bins, ref.bounds, q_bins[:n])
                from .similarity import scores_from_counts
                Sr = scores_from_counts(maxima[:n], valid[:n], np.diff(ref.bounds))
                info[variant]['oracle_check'] = {'queries': n, 'equal': bool(np.array_equal(np.isnan(S), np.isnan(Sr)) and np.allclose(np.nan_to_num(S), np.nan_to_num(Sr), rtol=0, atol=1e-12))}
            if compressed is not None:
                cbuilt = compressed.build(ref, quant.counts, f'{spec.name}.{variant}.c')
                cmax, cvalid, cm = compressed.query(cbuilt, q_bins, f'{spec.name}.{variant}.c')
                info[variant]['compressed'] = {'build': cbuilt['build'], 'query': cm,
                                               'maxima_equal': bool(np.array_equal(cmax, maxima)),
                                               'valid_equal': bool(np.array_equal(cvalid, valid))}
                if not keep_files:
                    _remove(cbuilt)
            if not keep_files:
                _remove(built)
        info[variant]['retrieval_seconds'] = time.perf_counter() - tr
    info['seconds'] = time.perf_counter() - t0
    info['python_maxrss_bytes'] = maxrss()
    return arrays, info
