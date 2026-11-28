"""Training-only freeze helpers for the external exploratory check (EXTERNAL-CHECK-PROTOCOL.md P18-P30).

Everything here reuses the pilot library unchanged (Combiner, select_tau, lift, global_max, reference
functions). Nothing in this module reads detector-calibration data.
"""
import hashlib

import numpy as np

from . import SEED
from .analysis import scores
from .lift import TAUS, hits, lift_from_hits
from .reference import Reference, cap_rule, distinct_vectors, select_capped
from .sessions import mask_scores
from .similarity import global_max


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def sha256_array(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


# --- P21: cap = min(d_a, C), every RF training app represented ------------------------------------------------

def build_reference_min_cap(bins, app, app_label, app_ids, *, cap=None, quantile=0.10, seed=SEED):
    """Like reference.build_reference(capped=True) but apps with d_a < C keep all their distinct vectors
    instead of becoming ineligible; apps with d_a >= C keep the C vectors with the smallest
    sha256(seed|app_id|vector) key (the pilot's deterministic rule). Every app is eligible."""
    apps, groups = distinct_vectors(bins, app)
    distinct = np.array([len(g) for g in groups], dtype=np.int64)
    cap = cap_rule(distinct, quantile) if cap is None else int(cap)
    rows = [select_capped(g, app_ids[a], min(cap, len(g)), seed) for a, g in zip(apps, groups)]
    sizes = np.array([len(r) for r in rows], dtype=np.int64)
    bounds = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    return Reference(np.ascontiguousarray(np.concatenate(rows), dtype=np.int8), bounds, apps.astype(np.int64),
                     np.asarray(app_label)[apps].astype(np.int8), np.ones(len(apps), dtype=bool), distinct, cap)


def splice_min_cap(arr):
    """Per-app scores of the min(d_a, C) reference from a stored pilot fold: for apps eligible under the
    pilot cap the capped maxima are identical; for the others (d_a < C) their min(d_a, C) rows are all their
    distinct vectors, i.e. exactly the uncapped rows. Returns the arrays to inject as variant 'capped_ii'."""
    if not (np.array_equal(arr['capped_ref_apps'], arr['uncapped_ref_apps'])
            and np.array_equal(arr['capped_ref_labels'], arr['uncapped_ref_labels'])
            and np.array_equal(arr['capped_valid'], arr['uncapped_valid'])):
        raise ValueError('capped and uncapped fold arrays are not aligned')
    el = np.asarray(arr['capped_eligible'], dtype=bool)
    if not np.array_equal(np.asarray(arr['capped_rows']) > 0, el):
        raise ValueError('capped rows do not match eligibility')
    if not (np.asarray(arr['uncapped_rows'])[~el] == np.asarray(arr['uncapped_distinct'])[~el]).all():
        raise ValueError('uncapped rows of ineligible apps are not their distinct vectors')
    S = np.where(el[None, :], scores(arr, 'capped'), scores(arr, 'uncapped'))
    return {'capped_ii_S': S, 'capped_ii_ref_apps': arr['capped_ref_apps'],
            'capped_ii_ref_labels': arr['capped_ref_labels'], 'capped_ii_eligible': np.ones(len(el), dtype=bool)}


def inject_variants(folds, excluded=None):
    """Add 'capped_ii' to every fold dict, and 'capped_ii_w120' (session-masked) when an app x app exclusion
    matrix over the manifest app list is given. Existing keys are untouched."""
    for arr in folds.values():
        arr.update(splice_min_cap(arr))
        if excluded is not None:
            arr['capped_ii_w120_S'] = mask_scores(arr['capped_ii_S'], arr['app'], arr['capped_ii_ref_apps'], excluded)
            for k in ('ref_apps', 'ref_labels', 'eligible'):
                arr[f'capped_ii_w120_{k}'] = arr[f'capped_ii_{k}']
    return folds


# --- P22/P23: pooled cross-fitted outer rows ----------------------------------------------------------------

def pooled_outer(folds, variant, k_outer=5, labels_by_fold=None):
    """The pilot's 10,000 outer rows (each scored by its own outer RF and outer reference): p_rf, y, design
    weight, group (= outer fold), S_global, L for every tau (fold-level prior), plus the per-fold pieces
    needed to recompute L under permuted labels."""
    parts = {k: [] for k in ('p', 'y', 'w', 'g', 'Sg', 'app')}
    per_fold = []
    for o in range(k_outer):
        arr = folds[f'o{o}']
        S = scores(arr, variant)
        lab, el = arr[f'{variant}_ref_labels'], arr[f'{variant}_eligible']
        H = hits(S, el, TAUS)
        per_fold.append({'H': H, 'lab': lab, 'el': el, 'ref_apps': arr[f'{variant}_ref_apps']})
        for k, v in (('p', arr['p_rf']), ('y', arr['y']), ('w', arr['weight']), ('g', np.full(len(arr['y']), o)),
                     ('Sg', global_max(S, el)), ('app', arr['app'])):
            parts[k].append(np.asarray(v))
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out['per_fold'] = per_fold
    out['L'] = lift_by_tau(per_fold, labels_by_fold)
    return out


def lift_by_tau(per_fold, labels_by_fold=None):
    L = {}
    for t in TAUS:
        t = float(t)
        L[t] = np.concatenate([lift_from_hits(f['H'][t], f['lab'] if labels_by_fold is None else labels_by_fold[i], f['el'])
                               for i, f in enumerate(per_fold)])
    return L
