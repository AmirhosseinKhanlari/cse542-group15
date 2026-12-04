"""Extract compact, label-free evidence from the private packages and raw attempts (read-only inputs).

    python build_evidence.py COLLECTED WORKLOADS PACKAGES     # run from the repository root; writes evidence/ next to this file
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

COL, WL, PKG = map(Path, sys.argv[1:4])
HERE = Path(__file__).parent
E = HERE / 'evidence'; E.mkdir(exist_ok=True)
T = Path('docs/results/tables')
ROOT = {1: PKG / 'final-v2/tables/per-run', 2: PKG / 'comparison/tables/runs/run2/per-run', 3: PKG / 'comparison/tables/runs/run3/per-run'}


def stack(name, cols):
    out = []
    for i, r in ROOT.items():
        d = pd.read_csv(r / name, low_memory=False)
        out.append(d[[c for c in cols if c in d]].assign(campaign=i))
    return pd.concat(out)[['campaign'] + cols]


stack('pipeline_runs.csv', ['run_id', 'job_id', 'cell_id', 'matrix', 'arm', 'model_seed', 'repeat', 'workload_id', 'outcome', 'superseded_by', 'ingestion',
      'ingestion_read_s', 'offline_workload_build_s', 'n_estimators', 'max_leaf_nodes', 'stream_rows', 'instrumentation', 'nodes', 'job_memory_limit_mib',
      'job_peak_memory_mib', 'process_peak_rss_mib', 'oom_kills', 'throughput_flows_per_s', 'latency_ms_p50', 'latency_ms_p95', 'accuracy_eval', 'macro_f1_eval',
      'eval_rows', 'prediction_digest', 's3_attempt_prefix']).to_csv(E / 'pipeline_per_run.csv', index=False)
stack('retrieval_runs.csv', ['run_id', 'job_id', 'experiment', 'reference_rows', 'feature_set', 'cap_mib', 'arm', 'repeat', 'outcome', 'arm_status', 'superseded_by',
      'queries', 'exact', 'qps', 'peak_mib', 'persistent_mib', 'build_s', 's3_attempt_prefix']).to_csv(E / 'retrieval_per_run.csv', index=False)
d = pd.read_csv(ROOT[1] / 'e5_deployments.csv', low_memory=False)
keep = [c for c in d if c in ('run_id', 'job_id', 'cell_id', 'matrix', 'arm', 'workload_id', 'model_seed') or 'version' in c or 'batch' in c or c.startswith('d_accuracy')]
d[keep].to_csv(E / 'tenures.csv', index=False)

# Per-batch class counts (no row ids, features or per-flow labels): enough to recompute every paired macro-F1 interval.
pairs, arrays, jobs = pd.read_csv(T / 'e5_paired_differences.csv'), {}, []
for w, g in pairs.groupby('workload_id'):
    lab = pd.concat(pd.read_parquet(f, columns=['row_uid', 'CATEGORY', 'eligible']) for f in sorted((WL / w / 'labels/STREAM').glob('*.parquet'))).set_index('row_uid')
    for job in sorted(set(g.arm_job_id) | set(g.baseline_job_id)):
        c = next(x for r in sorted(COL.iterdir()) for x in (r / 'attempts' / job).glob('*/results/*') if (x / 'predictions.npy').exists())
        b, l = np.load(c / 'evaluation_batches.npz'), lab.loc[np.load(c / 'row_uid.npy')]
        ev = ~l.eligible.to_numpy(bool); n = len(b['t']); k = 64
        y, p = l.CATEGORY.to_numpy()[ev].astype(int), np.load(c / 'predictions.npy')[ev].astype(int)
        assert min(y.min(), p.min()) >= 0 and max(y.max(), p.max()) < k
        bi = np.repeat(np.arange(n), b['rows'])[ev]
        f = lambda a, m=slice(None): np.bincount(bi[m] * k + a[m], minlength=n * k).reshape(n, k).astype(np.uint16)
        arrays[job + '.tp'], arrays[job + '.pred'] = f(y, y == p), f(p)
        arrays.setdefault(w + '.true', f(y))
        arrays.setdefault(w + '.day', np.array([json.loads(x)['segment'] for x in (c / 'events.jsonl').read_text().splitlines()], dtype='U9'))
        jobs.append(job)
np.savez_compressed(E / 'e5_batch_class_counts.npz', **arrays)

# Exact values for the recommended report figures.
out = []
add = lambda fig, panel, series, x, y, lo, hi, unit, src, sel: out.append(dict(figure=fig, panel=panel, series=series, x=x, y=y, y_lo=lo, y_hi=hi, unit=unit, source=src, selector=sel))
FOLD = {'b516b5': 'S1 fold 0', 'cf9fa2': 'S1 fold 1', '288e84': 'S1 fold 2', '7422e8': 'S1 fold 3', 'be1e9c': 'S1 fold 4'}
src = 'docs/results/tables/e5_paired_differences.csv'
for _, r in pairs[pairs.matrix == 'e5-retraining-s1'].iterrows():
    sel = f'matrix={r.matrix},arm={r.arm},baseline_arm={r.baseline_arm},workload_id={r.workload_id}'
    if r.baseline_arm == 'B0':
        add('R1 retraining', 'S1', r.arm, FOLD[r.workload_id[:6]], r.d_macro_f1, r.d_macro_f1_ci95_lo, r.d_macro_f1_ci95_hi, 'delta macro-F1 vs B0', src, sel)
    elif r.arm == 'B0' and r.baseline_arm == 'B-orc':   # stored as B0 - B-orc: negate and swap the bounds
        add('R1 retraining', 'S1', 'B-orc', FOLD[r.workload_id[:6]], -r.d_macro_f1, -r.d_macro_f1_ci95_hi, -r.d_macro_f1_ci95_lo, 'delta macro-F1 vs B0', src, sel + ' (sign reversed)')
add('R1 retraining', 'S1', 'B3', 'S1 fold 2', None, None, None, 'refused at admission (no run)', 'docs/results/04-retraining.md', 'HOLD rate 9.0% > 7.5%')
r12 = pd.read_csv(T / 'retrieval_scaling.csv').query("experiment == 'R12'")
for _, r in r12.iterrows():
    for p, f, u in (('throughput', 'qps', 'queries/s'), ('peak memory', 'peak_mib', 'MiB (per-phase VmHWM)')):
        add('R2 retrieval', f'{p} FS-{r.feature_set}', r.arm, r.reference_rows, r[f + '_mean'], r[f + '_ci95_lo'], r[f + '_ci95_hi'], u, 'docs/results/tables/retrieval_scaling.csv',
            f'experiment=R12,arm={r.arm},reference_rows={r.reference_rows},feature_set={r.feature_set}')
m = pd.read_csv(T / 'memory_frontier_cells.csv')
for _, r in m[m.matrix.str.startswith('e2-memory-budget')].iterrows():
    ok = r.outcome != 'oom'
    add('R3 memory frontier', 'completed' if ok else 'OOM (marker at the cap)', r.arm, r.job_memory_limit_mib, r.job_peak_memory_mib if ok else r.job_memory_limit_mib, None, None, 'MiB (job peak)',
        'docs/results/tables/memory_frontier_cells.csv', f'job_id={r.job_id}')
k = pd.read_csv(T / 'psi_knn_contrast.csv').query('with_maxprob == True')
for _, r in k.iterrows():
    add('R4 familiarity', r.scenario, 'PSI+kNN - PSI (both with uncertainty)', FOLD.get(r.workload_id[:6], 'S0' if r.scenario == 'S0' else 'S1 mean of folds'), r.d_auroc, r.d_auroc_ci95_lo, r.d_auroc_ci95_hi,
        'delta AUROC', 'docs/results/tables/psi_knn_contrast.csv', f'with_maxprob=True,workload_id={r.workload_id}')
for job in sorted(set(pairs[(pairs.matrix == 'e5-retraining-s1') & pairs.arm.isin(['B2', 'B3'])].arm_job_id)):
    r = pairs[pairs.arm_job_id == job].iloc[0]
    c = next(x for d0 in sorted(COL.iterdir()) for x in (d0 / 'attempts' / job).glob('*/results/*/run.json'))
    a = json.loads(c.read_text())['adaptation']
    for q in a['published_models']:
        add('R5 refit timeline (optional)', FOLD[r.workload_id[:6]], r.arm, q['after_batch'], None, None, None, 'batch of refit', f'raw {job} run.json', 'adaptation.published_models[].after_batch')
    s = a['policy'].get('suspension') if isinstance(a.get('policy'), dict) else None
    if s and s.get('failed_check'):
        add('R5 refit timeline (optional)', FOLD[r.workload_id[:6]], r.arm + ' suspended', s['suspended_from_batch'], None, None, None, 'batch of suspension', f'raw {job} run.json', 'adaptation.policy.suspension')
pd.DataFrame(out).to_csv(HERE / 'figure_values.csv', index=False)
print('jobs', len(set(jobs)), 'figure rows', len(out))
