"""Independent recomputation of retrieval, systems, reproducibility and cost headlines (read-only, no fitting).

Reads raw attempt files, the two S3 packages and the committed tables. Written without reusing the earlier audit script.
    python verify_systems.py COLLECTED PACKAGES OUT.json     # run from the repository root
"""
import json, sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

COL, PKG, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
T = Path('docs/results/tables')
res = {}


def tci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return [x.mean(), x.mean() - h, x.mean() + h]


# 1. Retrieval: every arm record of the successful deployment -> group mean and t interval -> committed table.
recs = []
for s in sorted((COL / 'final-retrieval-202611300321/attempts').glob('*/*/results/out/summary.json')):
    job = s.parents[3].name
    for a in json.loads(s.read_text()):
        r = json.loads((s.parent / a['arm'] / 'record.json').read_text())
        recs.append({'job': job, 'experiment': job.split('-')[0], 'features': r['features'], 'queries_raw': r['queries'],
                     'exact_raw': (r.get('exactness') or {}).get('exact'), **a})
R = pd.DataFrame(recs)
R['good'] = [set(x.split('/')) == {'ok'} for x in R.status]   # multi-phase arms report ok/ok
res['retrieval_records'] = {'n': len(R), 'features': {k: sorted(set(map(int, g))) for k, g in R.groupby('fs').features},
                            'status': R.groupby('experiment').status.value_counts().to_dict().__repr__(),
                            'exact_flags': str(Counter(R.exact_raw.astype(str)))}
t = pd.read_csv(T / 'retrieval_scaling.csv')
worst, checked, missing = defaultdict(float), 0, []
for _, row in t.iterrows():
    g = R[(R.experiment == row.experiment) & (R.arm == row.arm) & (R.rows == row.reference_rows) & (R.fs == row.feature_set)]
    if len(g) == 0:
        missing.append([row.experiment, row.arm, int(row.reference_rows), row.feature_set]); continue
    for f in ('qps', 'peak_mib', 'persistent_mib'):
        if pd.isna(row[f + '_mean']):
            continue
        m, lo, hi = tci(g[f])
        for got, want in ((m, row[f + '_mean']), (lo, row[f + '_ci95_lo']), (hi, row[f + '_ci95_hi'])):
            if not pd.isna(want):
                worst[f] = max(worst[f], abs(got - want) / max(abs(want), 1e-9)); checked += 1
res['retrieval_table'] = {'rows': len(t), 'values_checked': checked, 'max_rel_error': dict(worst), 'unmatched_rows': missing}
m = R[R.good].groupby(['experiment', 'rows', 'fs', 'arm'])[['qps', 'peak_mib', 'persistent_mib', 'queries']].mean()
sl = {}
for (e, n, fs), g in m.groupby(level=[0, 1, 2]):
    q = g.droplevel([0, 1, 2]).qps
    if e in ('R12', 'R4') and 'rrr' in q:
        sl[f'{e}/{n}/{fs}'] = [q.drop('rrr').idxmax(), q.max() / q['rrr']]
res['fastest_over_rrr'] = sl
b = m.loc[('R12', 5000000)]
res['r12_5m'] = {f'{fs}/{a}': v for (fs, a), v in b.to_dict('index').items()}
res['ck_over_ckstream_peak_5m'] = {fs: b.loc[(fs, 'ck'), 'peak_mib'] / b.loc[(fs, 'ck-stream'), 'peak_mib'] for fs in 'AB'}
res['r12_queries_by_arm'] = {a: sorted(set(map(int, g))) for a, g in R[R.experiment == 'R12'].groupby('arm').queries_raw}
c = R[(R.experiment == 'R3') & (R.fs == 'B')]
res['r3_frontier'] = {f'{n}/{cap}': {'ok': sorted(g[g.good].arm), 'failed': sorted(g[~g.good].arm)}
                      for (n, cap), g in c.groupby(['rows', 'cap'])}

# 2. Ingestion: raw events -> throughput; break-even from matched stream/stream cells, three campaigns, each build measurement.
P = {1: pd.read_csv(PKG / 'final-v2/tables/per-run/pipeline_runs.csv', low_memory=False)}
for i in (2, 3):
    P[i] = pd.read_csv(PKG / f'comparison/tables/runs/run{i}/per-run/pipeline_runs.csv', low_memory=False)
res['ingestion'] = {}
for i, p in P.items():
    e = p[(p.matrix == 'e1-ingestion') & p.outcome.isin(['verified', 'envelope_verified'])]
    rd = e.pivot_table(index='repeat', columns='ingestion', values='ingestion_read_s')
    saved = rd.raw_stream - rd.materialized_stream
    own = e.offline_workload_build_s.dropna().tolist()
    allb = sorted(p[(p.workload_id == e.workload_id.iloc[0]) & p.offline_workload_build_s.notna()].offline_workload_build_s)
    th = e.groupby('ingestion').throughput_flows_per_s.mean()
    res['ingestion'][f'run{i}'] = {'e1_own_build_s': own, 'all_builds_same_workload_s': allb, 'saved_s': saved.tolist(),
        'break_even_e1_build': sorted((own[0] / saved).tolist()) if own else None,
        'break_even_extremes_all_builds': [allb[0] / saved.max(), allb[-1] / saved.min()] if allb else None,
        'stream_ratio': th.materialized_stream / th.raw_stream, 'means': th.to_dict()}


def events(run, job, cell):
    return [json.loads(x) for x in (next((COL / run / 'attempts' / job).glob(f'*/results/{cell}/events.jsonl'))).read_text().splitlines()]


def rate(ev):
    ev = [x for x in ev if x['phase'] == 'P7_online']
    return sum(x['rows'] for x in ev) / (ev[-1]['end_s'] - ev[0]['start_s'])


p = P[1]
ok = p[p.outcome.isin(['verified', 'envelope_verified']) & p.superseded_by.isna()]
err, n = 0, 0
sel = ok[ok.matrix.isin(['e1-ingestion', 'e4-retrieval', 'e4-retrieval-baseline', 'e6-scalability-b0-b1', 'e3-aggregation-spark-cluster'])]
for _, r in sel.iterrows():
    err = max(err, abs(rate(events(r.run_id, r.job_id, r.cell_id)) / r.throughput_flows_per_s - 1)); n += 1
res['throughput_from_events'] = {'cells': n, 'max_rel_error': err}
tab = pd.read_csv(T / 'e1_ingestion.csv')
ie = 0
for _, r in tab.iterrows():
    s = json.loads(r.axes_no_seed)['run.ingestion.strategy']
    v = tci(ok[(ok.matrix == 'e1-ingestion') & (ok.ingestion == s)].throughput_flows_per_s)
    ie = max(ie, *(abs(a / b - 1) for a, b in zip(v, r[['throughput_flows_per_s_mean', 'throughput_flows_per_s_ci95_lo', 'throughput_flows_per_s_ci95_hi']])))
res['e1_table_max_rel_error'] = ie

# 3. FAISS penalty, Spark (with per-batch percentiles), forest capacity and memory frontier.
g = ok[ok.matrix.isin(['e4-retrieval', 'e4-retrieval-baseline'])].groupby('arm')
res['faiss'] = {'means': g[['throughput_flows_per_s', 'job_peak_memory_mib']].mean().to_dict(), 'n': g.size().to_dict()}
res['faiss']['ratio'] = res['faiss']['means']['throughput_flows_per_s']['R0'] / res['faiss']['means']['throughput_flows_per_s']['Rk']
res['spark'] = []
for _, r in ok[(ok.matrix == 'e3-aggregation-spark-cluster')].iterrows():
    ev = [x for x in events(r.run_id, r.job_id, r.cell_id) if x['phase'] == 'P7_online']
    d = np.array([x['end_s'] - x['start_s'] for x in ev]) * 1000
    res['spark'].append({'nodes': str(r.get('nodes')), 'rate': rate(ev), 'batches': len(ev), 'rows_per_batch': Counter(x['rows'] for x in ev).most_common(2),
                         'p50_ms': np.percentile(d, 50), 'p95_ms': np.percentile(d, 95), 'recorded_p50': r.latency_ms_p50, 'recorded_p95': r.latency_ms_p95})
q = p[p.matrix == 'e4b-fixed-memory']
res['capacity'] = {f'{int(a)}x{int(b)}': {'outcomes': Counter(x.outcome).most_common(), 'f1': tci(x.macro_f1_eval.dropna()) if x.macro_f1_eval.notna().sum() > 1 else None,
                   'seeds': x.macro_f1_eval.tolist()} for (a, b), x in q.groupby(['n_estimators', 'max_leaf_nodes'])}
fr = []
for f in sorted(COL.glob('*/attempts/*/*/logs/job-outcome.json')):
    d = json.loads(f.read_text()); fr.append({'job_id': f.parents[2].name, 'run_id': f.parents[4].name, 'oom': d.get('oom_kills'), 'peak': (d.get('peak_memory_bytes') or 0) / 2**20})
fr = pd.DataFrame(fr)
mt = pd.read_csv(T / 'memory_frontier_cells.csv')
j = mt.merge(fr, on=['run_id', 'job_id'], how='left')
j = j.drop_duplicates(['run_id', 'job_id', 'cell_id'])
res['frontier'] = {'table_rows': len(mt), 'matched_envelopes': int(j.oom.notna().sum()),
    'max_peak_diff_mib': float((j.peak - j.job_peak_memory_mib).abs().max()),
    'oom_label_conflicts': int(((j.outcome == 'oom') != (j.oom.fillna(0) > 0))[j.oom.notna()].sum())}
e2 = mt[mt.matrix.str.startswith('e2-memory-budget')]
res['frontier']['outcomes_by_arm_cap'] = {a: {int(c): Counter(x.outcome).most_common() for c, x in g.groupby('job_memory_limit_mib')} for a, g in e2.groupby('arm')}

# 4. Reproducibility denominators and cost.
C = PKG / 'comparison/tables/comparison'
rp = {}
for f, col in (('tier_a_identity', 'equal'), ('tier_b_model', 'digest_equal_all'), ('tier_c_outcomes', 'same'), ('tier_e_claims', 'same_claim'), ('tier_d_performance', 'flag_gt_25pct')):
    d = pd.read_csv(C / f'{f}.csv', low_memory=False); rp[f] = [int((d[col].astype(str) == 'True').sum()), len(d)]
res['reproducibility'] = rp
cost = {}
for i in (1, 2, 3):
    root = PKG / ('final-v2/tables/summary' if i == 1 else f'comparison/tables/runs/run{i}/summary')
    d = pd.read_csv(root / 'aws_costs_instances.csv')
    h = (pd.to_datetime(d.terminated_utc, utc=True, format='ISO8601') - pd.to_datetime(d.launched_utc, utc=True, format='ISO8601')).dt.total_seconds() / 3600
    s3 = pd.read_csv(root / 'aws_costs_s3.csv')
    cost[f'run{i}'] = {'instances': len(d), 'hours': h.sum(), 'ec2_usd': (h * d.hourly_usd).sum(),
                       's3_usd': s3[[c for c in s3 if 'cost_usd' in c]].sum().sum()}
cost['sum_usd'] = sum(v['ec2_usd'] + v['s3_usd'] for v in cost.values())
res['cost'] = cost

# 5. S1 familiarity AUROC: exact enumeration of the five-fold bootstrap instead of 1,000 random draws.
k = pd.read_csv(T / 'psi_knn_contrast.csv')
v = k[(k.scenario == 'S1') & (k.workload_id != 'all folds') & (k.with_maxprob.astype(str) == 'True')].d_auroc.to_numpy()
means = np.array([np.mean(c) for c in product(v, repeat=len(v))])
mc = [np.quantile([np.random.default_rng(s).choice(v, (1000, len(v))).mean(1)], .025) for s in range(200)]
res['s1_auroc'] = {'folds': v.tolist(), 'mean': v.mean(), 'exact_bootstrap_ci95': np.quantile(means, [.025, .975]).tolist(),
                   'share_of_seeds_with_positive_lower_bound': float((np.array(mc) > 0).mean()), 't_ci95': tci(v)[1:]}
OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)) + '\n')
