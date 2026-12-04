"""Independent recomputation of retraining and familiarity headlines (read-only, no fitting).

Labels are joined by row_uid from the pinned parquet files, not through the pipeline reader. Every paired macro-F1 row of
e5_paired_differences.csv is recomputed. Intervals use a different random stream (seed 20261204), plus a moving-block
variant (25 consecutive batches within a day) that tolerates correlation between neighbouring batches.
    python verify_quality.py COLLECTED WORKLOADS OUT.json     # run from the repository root
"""
import json, sys
from collections import Counter
from itertools import combinations_with_replacement
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

COL, WL, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
T, res = Path('docs/results/tables'), {}
B, L = 1000, 25
lab, cnt, art = {}, {}, {}


def labels(w):
    if w not in lab:
        d = pd.concat(pd.read_parquet(f, columns=['row_uid', 'CATEGORY', 'eligible']) for f in sorted((WL / w / 'labels/STREAM').glob('*.parquet')))
        assert d.row_uid.is_unique
        lab[w] = d.set_index('row_uid')
    return lab[w]


def find(job):
    if job not in art:
        art[job] = next(x for d in sorted(COL.iterdir()) for x in (d / 'attempts' / job).glob('*/results/*') if (x / 'predictions.npy').exists())
    return art[job]


def counts(job, w):
    if job not in cnt:
        c = find(job)
        p, u, b = np.load(c / 'predictions.npy'), np.load(c / 'row_uid.npy'), np.load(c / 'evaluation_batches.npz')
        d = labels(w).loc[u]
        ev = ~d.eligible.to_numpy(bool)
        bi = np.repeat(np.arange(len(b['t'])), b['rows'])[ev]
        y, q = d.CATEGORY.to_numpy()[ev], p[ev]
        k = int(max(y.max(), q.max())) + 1 if np.issubdtype(y.dtype, np.number) else None
        if k is None:
            names = np.unique(np.r_[y, q]); k = len(names); y, q = np.searchsorted(names, y), np.searchsorted(names, q)
        n = len(b['t'])
        f = lambda a, m=slice(None): np.bincount(bi[m] * k + a[m], minlength=n * k).reshape(n, k).astype(float)
        day = np.array([json.loads(x)['segment'] for x in (c / 'events.jsonl').read_text().splitlines()], dtype=str)
        cnt[job] = (f(y, y == q), f(y), f(q), day)
    return cnt[job]


def f1(c, w):
    """Macro-F1 for each row of the batch-weight matrix w."""
    tp, t, p = w @ c[0], w @ c[1], w @ c[2]
    s = np.where(t > 0, 2 * tp / np.maximum(t + p, 1), np.nan)
    return np.nanmean(s, axis=1)


def weights(day, block):
    rng = np.random.default_rng(20261204)
    w = np.zeros((B, len(day)))
    for d in np.unique(day):
        ix = np.flatnonzero(day == d); n = len(ix); m = min(block, n)
        for r in range(B):
            st = rng.integers(0, n, -(-n // m))
            pick = ((st[:, None] + np.arange(m)) % n).ravel()[:n]
            w[r, ix] += np.bincount(pick, minlength=n)
    return w


pairs = pd.read_csv(T / 'e5_paired_differences.csv')
W, rows = {}, []
for _, r in pairs.iterrows():
    a, b = counts(r.arm_job_id, r.workload_id), counts(r.baseline_job_id, r.workload_id)
    assert (a[3] == b[3]).all() and len(a[3]) == r.batches and a[1].sum() == r.eval_rows
    one = np.ones((1, len(a[3])))
    key = (r.workload_id, len(a[3]))
    if key not in W:
        W[key] = weights(a[3], 1), weights(a[3], L)
    iid, blk = (np.quantile(f1(a, w) - f1(b, w), [.025, .975]) for w in W[key])
    rows.append({'matrix': r.matrix, 'arm': r.arm, 'base': r.baseline_arm, 'workload': r.workload_id[:6], 'seed': int(r.model_seed),
                 'point': float((f1(a, one) - f1(b, one))[0]), 'table_point': r.d_macro_f1, 'table_ci': [r.d_macro_f1_ci95_lo, r.d_macro_f1_ci95_hi],
                 'ci_new_draws': iid.tolist(), 'ci_moving_blocks': blk.tolist()})
d = pd.DataFrame(rows)


def claim(lo, hi):
    return 'superior' if lo > 0 else 'inferior' if hi < 0 and lo < -.01 else 'non-inferior' if lo > -.01 else 'inconclusive'


for c in ('table_ci', 'ci_new_draws', 'ci_moving_blocks'):
    d['claim_' + c] = [claim(*x) for x in d[c]]
res['pairs'] = {'n': len(d), 'max_point_error': float((d.point - d.table_point).abs().max()),
    'max_ci_shift_new_draws': float(max(abs(np.subtract(x, y)).max() for x, y in zip(d.table_ci, d.ci_new_draws))),
    'claims_changed_new_draws': d[d.claim_table_ci != d.claim_ci_new_draws].drop(columns='table_point').to_dict('records'),
    'claims_changed_moving_blocks': d[d.claim_table_ci != d.claim_ci_moving_blocks].drop(columns='table_point').to_dict('records'),
    'median_width_ratio_moving_blocks': float(np.median([np.diff(y)[0] / np.diff(x)[0] for x, y in zip(d.table_ci, d.ci_moving_blocks)])),
    'rows': rows}

# Familiarity, S0: exact day-block bootstrap (all 1,716 multisets of 7 days, multinomial weights) from committed predictions.
ev = Path('docs/research/mse-evaluation/evidence')
o = pd.read_csv(ev / 'predictions.csv.gz')
s0 = o[(o.scenario == 'S0') & (o.estimator == 'ols')]
A, Bm = (s0[s0.feature_set == k].sort_values('batch_t').reset_index(drop=True) for k in ('full', 'psi_uncertainty'))
assert (A.batch_t == Bm.batch_t).all()
days, di = np.unique(A.held_out_day.astype(str), return_inverse=True)
vals, prob = [], []
for c in combinations_with_replacement(range(len(days)), len(days)):
    m = np.bincount(c, minlength=len(days)); w = m[di].astype(float); k = w > 0
    if A.target[k].nunique() < 2:
        continue
    vals.append(roc_auc_score(A.target[k], A.prediction_raw[k], sample_weight=w[k]) - roc_auc_score(A.target[k], Bm.prediction_raw[k], sample_weight=w[k]))
    prob.append(factorial(len(days)) / np.prod([factorial(int(x)) for x in m]))
vals, prob = np.array(vals), np.array(prob); s = np.argsort(vals); cdf = np.cumsum(prob[s]) / prob.sum()
auc = lambda q: roc_auc_score(q.target, q.prediction_raw)
res['s0_auroc'] = {'full': auc(A), 'psi_uncertainty': auc(Bm), 'delta': auc(A) - auc(Bm),
                   'exact_ci95': [float(vals[s][np.searchsorted(cdf, x)]) for x in (.025, .975)], 'days': len(days)}

# MSE decision: relative gain of the full set over PSI + uncertainty, every workload and estimator.
o['se'] = (o.observed_error - o.prediction_raw) ** 2
m = o.groupby(['scenario', 'workload_id', 'estimator', 'feature_set']).se.mean().unstack()
g = (1 - m.full / m.psi_uncertainty).dropna()   # drops the constant-only estimator
res['mse'] = {'rows': len(o), 'relative_gain': {f'{a}/{w[:6]}/{e}': v for (a, w, e), v in g.items()}, 'n_at_least_5pct_gain': int((g >= .05).sum()), 'n': len(g)}

# Flow-level AUROC for d1 and uncertainty, six passive workloads.
fl = pd.read_csv(T / 'psi_knn_flow.csv')
pr = pd.read_csv(sys.argv[4], low_memory=False)
out = []
for w in fl.workload_id.unique():
    cand = pr[pr.cell_id == o[o.workload_id == w].cell_id.iloc[0]]   # the cell the published analysis used
    for _, r in cand.iterrows():
        c = find(r.job_id)
        if not (c / 'familiarity_d1.npy').exists():
            continue
        l = labels(w).loc[np.load(c / 'row_uid.npy')]; e = ~l.eligible.to_numpy(bool)
        wrong = (np.load(c / 'predictions.npy') != l.CATEGORY.to_numpy())[e]
        out.append({'workload': w[:6], 'd1': roc_auc_score(wrong, np.load(c / 'familiarity_d1.npy')[e]),
                    'uncertainty': roc_auc_score(wrong, 1 - np.load(c / 'max_probability.npy')[e]),
                    'table': fl[fl.workload_id == w].set_index('score').filter(like='auroc').iloc[:, 0].to_dict()})
        break
res['flow_auroc'] = out
OUT.write_text(json.dumps(res, indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x)) + '\n')
