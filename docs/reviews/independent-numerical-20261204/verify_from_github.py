"""Check the report's headline numbers from committed files only (no S3, no AWS, no model fitting; about one minute).

Needs numpy, pandas and scipy. Run from the repository root:
    python docs/reviews/independent-numerical-20261204/verify_from_github.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

H = Path(__file__).parent / 'evidence'
P, R = (pd.read_csv(H / f, low_memory=False) for f in ('pipeline_per_run.csv', 'retrieval_per_run.csv'))
P1 = P[P.outcome.isin(['verified', 'envelope_verified']) & P.superseded_by.isna()]
bad = 0


def check(name, got, want, tol):
    global bad
    ok = bool(np.all(np.abs(np.asarray(got, float) - np.asarray(want, float)) <= tol)); bad += not ok
    print(('ok   ' if ok else 'FAIL ') + f'{name}: {np.round(got, 4).tolist()}  (report {want})')


def mean(d, by, col):
    return d.groupby(by)[col].mean()


for c in (1, 2, 3):
    r = R[(R.campaign == c) & R.arm.notna() & R.superseded_by.isna()]
    q = mean(r[r.experiment == 'R12'], ['reference_rows', 'feature_set', 'arm'], ['qps', 'peak_mib'])
    for fs, w in (('A', 3.2), ('B', 3.5)):
        g = q.loc[(5000000, fs)]
        check(f'run {c}: 5M FS-{fs} ck / ck-stream build peak', g.peak_mib['ck'] / g.peak_mib['ck-stream'], w, .05)
    if c == 1:
        check('5M FS-A qps ck, ck-stream, plain, packed, rrr', q.loc[(5000000, 'A')].qps[['ck', 'ck-stream', 'plain', 'packed', 'rrr']], [659.2, 677.0, 546.1, 115.6, 8.85], .06)
        check('5M FS-B qps ck, ck-stream, plain, packed, rrr', q.loc[(5000000, 'B')].qps[['ck', 'ck-stream', 'plain', 'packed', 'rrr']], [48.99, 49.06, 75.91, 44.59, 1.64], .01)
        m = mean(r[r.experiment == 'R4'], ['feature_set', 'arm'], 'qps').unstack()
        check('R4 fastest / rrr qps (FS-A, FS-B)', m.max(axis=1) / m.rrr, [84.0, 47.6], .05)
    e = P1[(P1.campaign == c) & (P1.matrix == 'e1-ingestion')]
    th, rd = mean(e, 'ingestion', 'throughput_flows_per_s'), e.pivot_table(index='repeat', columns='ingestion', values='ingestion_read_s')
    check(f'run {c}: materialized / raw streaming', th.materialized_stream / th.raw_stream, {1: 3.5, 2: 3.6, 3: 4.0}[c], .05)
    be = e.offline_workload_build_s.dropna().iloc[0] / (rd.raw_stream - rd.materialized_stream)
    check(f'run {c}: break-even replays (min, max)', [be.min(), be.max()], {1: [1.44, 1.61], 2: [1.56, 1.65], 3: [1.61, 1.62]}[c], .006)
    f = P1[(P1.campaign == c) & P1.matrix.isin(['e4-retrieval', 'e4-retrieval-baseline'])]
    t = mean(f, 'arm', 'throughput_flows_per_s')
    check(f'run {c}: pipeline slowdown from FAISS familiarity', t.R0 / t.Rk, {1: 30.1, 2: 31.6, 3: 31.1}[c], .05)
for leaves, w in ((2048, [.755, .746, .764]), (4096, [.807, .790, .825])):
    x = P1[(P1.campaign == 1) & (P1.matrix == 'e4b-fixed-memory') & (P1.n_estimators == 20) & (P1.max_leaf_nodes == leaves)].macro_f1_eval
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    check(f'20 trees x {leaves} leaves macro-F1 (mean, CI)', [x.mean(), x.mean() - h, x.mean() + h], w, .0006)
d = P[P.prediction_digest.notna() & P.superseded_by.isna()].groupby('cell_id').prediction_digest.agg(['nunique', 'size'])
d = d[d['size'] == 3]
check('cells with byte-identical predictions in all three campaigns, of total', [(d['nunique'] == 1).sum(), len(d)], [175, 175], 0)
t = pd.read_csv(H / 'tenures.csv').d_accuracy_vs_frozen.dropna()
check('matched tenures; below -0.01 accuracy', [len(t), (t < -.01).sum()], [608, 0], 0)

# Every paired macro-F1 difference and interval, from per-batch class counts (published resampling scheme, 1,000 draws, seed 0).
Z = np.load(H / 'e5_batch_class_counts.npz')
pairs = pd.read_csv('docs/results/tables/e5_paired_differences.csv')
err, cache = 0.0, {}
for _, r in pairs.iterrows():
    w = r.workload_id; day, true = Z[w + '.day'], Z[w + '.true'].astype(float)
    if w not in cache:
        rng = np.random.default_rng(0); st = [np.flatnonzero(day == x) for x in np.unique(day)]
        W = np.zeros((1001, len(day))); W[0] = 1
        for i in range(1, 1001):
            W[i] = np.bincount(np.concatenate([s[rng.integers(0, len(s), len(s))] for s in st]), minlength=len(day))
        cache[w] = W
    W = cache[w]; T = W @ true

    def f1(job):
        tp, p = W @ Z[job + '.tp'].astype(float), W @ Z[job + '.pred'].astype(float)
        return np.nanmean(np.where(T > 0, 2 * tp / np.maximum(T + p, 1), np.nan), axis=1)
    x = f1(r.arm_job_id) - f1(r.baseline_job_id)
    err = max(err, *np.abs(np.r_[x[0], np.quantile(x[1:], [.025, .975])] - r[['d_macro_f1', 'd_macro_f1_ci95_lo', 'd_macro_f1_ci95_hi']].to_numpy(float)))
check(f'largest difference from the published table over {len(pairs)} paired effects and intervals', err, 0, 1e-9)
print('all checks pass' if not bad else f'{bad} checks failed'); sys.exit(bool(bad))
