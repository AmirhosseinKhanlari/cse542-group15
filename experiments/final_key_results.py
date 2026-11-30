"""Curated, small CSVs for docs/results/ from the verified final tables (identical to the published package (v2)).

Every row carries `source` (the v1 table it was taken from) and `s3` (that table's URI), so each number in the
results documentation traces to s3://cse542-g15/results/final-evaluation/v2/. Nothing is recomputed except group
counts and the per-arm memory frontier, both derived from the cited per-run tables.

    python -m experiments.final_key_results --tables results/final-evaluation/tables --out docs/results/tables
"""
import argparse
import json
from pathlib import Path

import pandas as pd

V1 = 's3://cse542-g15/results/final-evaluation/v2/'   # current published package (v1 superseded)
KEY = ['n', 'mean', 'ci95_lo', 'ci95_hi', 'sd', 'median']


def wide(summ, mask, keys, metrics):
    s = summ[mask & summ.metric.isin(metrics)].copy()
    s[keys] = s[keys].astype(object).where(s[keys].notna(), 'NA')     # pivot_table drops NaN index rows
    out = s.pivot_table(index=keys, columns='metric', values=['mean', 'ci95_lo', 'ci95_hi', 'n'], aggfunc='first')
    out.columns = [f'{m}_{stat}' for stat, m in out.columns]
    return out.reset_index()


def cite(df, table):
    df = df.copy()
    df['source'] = table
    df['s3'] = V1 + table
    return df


class _Layout:
    """Accepts the local build (summary/, per-run/, manifests/, outcomes/outcomes.csv) or a downloaded package
    (tables/summary/, tables/per-run/, manifests/, outcomes/<kind>.csv)."""

    def __init__(self, root):
        self.root = root

    def __truediv__(self, rel):
        for cand in (self.root / rel, self.root / 'tables' / rel):
            if cand.exists():
                return cand
        if rel == 'outcomes/outcomes.csv':                     # the package splits outcomes by kind
            parts = sorted((self.root / 'outcomes').glob('*.csv'))
            merged = self.root / '.outcomes-merged.csv'
            pd.concat([pd.read_csv(p).assign(outcome_file=p.name) for p in parts if p.name not in
                       ('deferred.csv', 'not_run.csv')], ignore_index=True).to_csv(merged, index=False)
            return merged
        return self.root / rel


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tables', default='results/final-evaluation/tables')
    ap.add_argument('--out', default='docs/results/tables')
    a = ap.parse_args(argv)
    t, out = _Layout(Path(a.tables)), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summ = pd.read_csv(t / 'summary/pipeline_summary.csv', na_values='NA')
    runs = pd.read_csv(t / 'per-run/pipeline_runs.csv', na_values='NA', low_memory=False)
    live = runs[runs.superseded_by.isna()]
    written = {}

    def save(name, df):
        df.to_csv(out / name, index=False, na_rep='NA')
        written[name] = len(df)

    sys_metrics = ['throughput_flows_per_s', 'latency_ms_p50', 'latency_ms_p95', 'latency_ms_p99', 'job_peak_memory_mib',
                   'process_peak_rss_mib', 'job_cpu_s_per_1k_flows', 'accuracy_eval', 'macro_f1_eval', 'ingestion_read_s']
    keys = ['matrix', 'arm', 'workload_spec', 'axes_no_seed']
    # systems families
    for name, prefix in (('e1_ingestion.csv', 'e1-'), ('e2_label_store.csv', 'e2-label'), ('e4_retrieval_overhead.csv', 'e4-retrieval'),
                         ('e6_scalability.csv', 'e6-'), ('e7_instrumentation_overhead.csv', 'e7-')):
        mask = summ.matrix.str.startswith(prefix) & summ.memory_budget_mib.isna()
        save(name, cite(wide(summ, mask, keys, sys_metrics), 'tables/summary/pipeline_summary.csv'))
    save('e1_break_even.csv', cite(pd.read_csv(t / 'summary/e1_break_even.csv'), 'tables/summary/e1_break_even.csv'))
    # memory frontier: every budget cell, every outcome (OOM is a result, never dropped)
    mem = live[live.memory_budget_mib.notna()].copy()
    mem['capacity'] = mem.n_estimators.astype('Int64').astype(str) + 'x' + mem.max_leaf_nodes.astype('Int64').astype(str)
    cols = ['matrix', 'arm', 'label', 'memory_budget_mib', 'job_memory_limit_mib', 'capacity', 'train_rows', 'model_seed',
            'retrieval_backend', 'outcome', 'job_peak_memory_mib', 'process_peak_rss_mib', 'oom_kills', 'macro_f1_eval',
            'throughput_flows_per_s', 'outcome_reason', 'job_id', 'cell_id', 'run_id', 's3_attempt_prefix']
    save('memory_frontier_cells.csv', cite(mem[cols].sort_values(['matrix', 'arm', 'memory_budget_mib', 'capacity', 'model_seed']),
                                           'tables/per-run/pipeline_runs.csv'))
    fr = mem.groupby(['matrix', 'arm', 'capacity', 'workload_spec'], dropna=False)
    rows = []
    for k, g in fr:
        ok = g[g.outcome.isin(['verified', 'envelope_verified'])]
        rows.append({'matrix': k[0], 'arm': k[1], 'capacity': k[2], 'workload_spec': k[3],
                     'caps_tested_mib': ' '.join(str(int(x)) for x in sorted(g.job_memory_limit_mib.unique())),   # enforced limits
                     'lowest_completing_cap_mib': int(ok.job_memory_limit_mib.min()) if len(ok) else None,
                     'highest_failing_cap_mib': int(g[~g.index.isin(ok.index)].job_memory_limit_mib.max())
                     if (~g.index.isin(ok.index)).any() else None,
                     'outcomes': json.dumps(g.outcome.value_counts().to_dict(), sort_keys=True),
                     'max_completed_peak_mib': round(ok.job_peak_memory_mib.max(), 1) if len(ok) else None})
    save('memory_frontier_summary.csv', cite(pd.DataFrame(rows), 'tables/per-run/pipeline_runs.csv'))
    # E4b capacity vs quality at the fixed 1,024 MiB budget
    e4b = summ.matrix.str.startswith('e4b')
    save('e4b_capacity_quality.csv', cite(wide(summ, e4b, ['matrix', 'arm', 'workload_spec', 'n_estimators', 'max_leaf_nodes',
                                                          'memory_budget_mib'], ['macro_f1_eval', 'accuracy_eval',
                                                                                 'job_peak_memory_mib', 'throughput_flows_per_s']),
                                          'tables/summary/pipeline_summary.csv'))
    # E5 effectiveness, timing and gate
    claims = pd.read_csv(t / 'summary/paired_claims.csv', na_values='NA')
    e5 = claims[claims.matrix.str.startswith(('e5', 'e7-diagnostics-retraining'))]
    save('e5_claims_vs_frozen.csv', cite(e5[e5.baseline_arm == 'B0'], 'tables/summary/paired_claims.csv'))
    pairs = {('B3', 'B2r'), ('B3', 'B2'), ('B4', 'B3'), ('B4u', 'B4'), ('B4u', 'B3'), ('B3', 'B-orc'), ('B2', 'B-orc'),
             ('B0', 'B-orc')}
    tg = e5[[(x, y) in pairs for x, y in zip(e5.arm, e5.baseline_arm)]].copy()
    tg.insert(0, 'difference', tg.arm + ' - ' + tg.baseline_arm)     # pairs are stored arm - baseline_arm (sorted ids)
    save('e5_claims_timing_gate.csv', cite(tg, 'tables/summary/paired_claims.csv'))
    diffs = pd.read_csv(t / 'summary/paired_differences.csv', na_values='NA')
    save('e5_paired_differences.csv', cite(diffs[diffs.matrix.str.startswith('e5')], 'tables/summary/paired_differences.csv'))
    rt = wide(summ, summ.matrix.str.startswith('e5') & summ.memory_budget_mib.isna(), keys,
              ['retrain_attempts', 'retrain_deployed', 'gate_rejected_insufficient', 'gate_rejected_judged', 'drift_alarms',
               'retrain_stall_s_total', 'throughput_flows_per_s', 'macro_f1_eval'])
    save('e5_retraining_activity.csv', cite(rt, 'tables/summary/pipeline_summary.csv'))
    dep = pd.read_csv(t / 'per-run/e5_deployments.csv', na_values='NA')
    dep = dep[~dep.run_id.isin(['final-spark-202611300428', 'final-retrieval-202611300247'])]
    g = dep.groupby(['matrix', 'arm'])
    save('e5_deployments_summary.csv', cite(pd.DataFrame({
        'deployed_versions': g.size(), 'harmful_vs_frozen': g.harmful_vs_frozen.apply(lambda s: int((s == True).sum())),  # noqa: E712
        'with_frozen_match': g.frozen_tenure_accuracy.apply(lambda s: int(s.notna().sum())),
        'mean_d_accuracy_vs_frozen': g.d_accuracy_vs_frozen.mean().round(5),
        'min_d_accuracy_vs_frozen': g.d_accuracy_vs_frozen.min().round(5)}).reset_index(), 'tables/per-run/e5_deployments.csv'))
    # retrieval
    rs = pd.read_csv(t / 'summary/retrieval_summary.csv', na_values='NA')
    rw = rs[rs.metric.isin(['qps', 'single_p50_ms', 'window_p50_ms', 'peak_mib', 'persistent_mib', 'build_s'])]
    rw = rw.pivot_table(index=['experiment', 'arm', 'reference_rows', 'feature_set', 'cap_mib', 'queries'], columns='metric',
                        values=['mean', 'ci95_lo', 'ci95_hi', 'n'], aggfunc='first', dropna=False)
    rw.columns = [f'{m}_{s}' for s, m in rw.columns]
    rw = rw.dropna(axis=0, how='all').reset_index()
    for c in [c for c in rw.columns if c.startswith(('single_p50_ms', 'window_p50_ms'))]:
        rw[c] = rw[c].where(rw[c] >= 0)      # -1 = mantis_bench "not measured" sentinel (R4); NA here, -1 in v1
    save('retrieval_scaling.csv', cite(rw[rw.experiment.isin(['R12', 'R4', 'R7'])], 'tables/summary/retrieval_summary.csv'))
    rr = pd.read_csv(t / 'per-run/retrieval_runs.csv', na_values='NA')
    caps = rr[(rr.experiment == 'R3') & rr.superseded_by.isna()][['job_id', 'reference_rows', 'feature_set', 'cap_mib', 'arm',
                                                                 'arm_status', 'exact', 'peak_mib', 'qps', 'nested_oom_kills',
                                                                 'outcome', 's3_attempt_prefix']]
    save('retrieval_memory_caps.csv', cite(caps.sort_values(['reference_rows', 'cap_mib', 'arm']), 'tables/per-run/retrieval_runs.csv'))
    # PSI + kNN, Spark, costs, audit
    for name in ('psi_knn_contrast.csv', 'psi_knn_batch.csv', 'psi_knn_flow.csv', 'psi_knn_cal_d1.csv', 'spark_scaling.csv',
                 'aws_costs.csv', 'aws_costs_s3.csv'):
        save(name, cite(pd.read_csv(t / 'summary' / name, na_values='NA'), f'tables/summary/{name}'))
    audit = pd.read_csv(t / 'manifests/matrix_audit.csv', na_values='NA')
    save('audit_status_counts.csv', cite(audit.groupby(['kind', 'matrix', 'status']).size().rename('jobs').reset_index(),
                                         'manifests/matrix_audit.csv'))
    save('audit_identity_checks.csv', cite(pd.read_csv(t / 'manifests/matrix_audit_checks.csv'), 'manifests/matrix_audit_checks.csv'))
    oc = pd.read_csv(t / 'outcomes/outcomes.csv', na_values='NA')
    save('non_verified_outcomes.csv', cite(oc, 'outcomes/ (oom, refused, recovered, failed, infrastructure CSVs)'))
    # artifact index: every scheduled job -> config, cell, outcome, raw S3 prefix, reproduction command
    inv = json.loads((Path(__file__).resolve().parents[1] / 'configs/bench/final/inventory.json').read_text())
    mfile = {c['cell_id']: c['matrix_file'] for c in inv['cells']}
    idx = []
    for _, r in runs.iterrows():
        cfgf = mfile.get(r.cell_id)
        idx.append({'kind': 'pipeline', 'family': r.family, 'matrix': r.matrix, 'arm': r.arm, 'label': r.label,
                    'axes': r.axes_json, 'cell_id': r.cell_id, 'job_id': r.job_id, 'run_id': r.run_id,
                    'superseded_by': r.superseded_by, 'outcome': r.outcome, 'config': cfgf,
                    'workload_spec': r.workload_spec, 'model_seed': r.model_seed, 'repeat': r.repeat,
                    'raw_s3': r.s3_attempt_prefix,
                    'reproduce_local': (f'python -m pipeline.bench matrix {cfgf} --only {r.cell_id} --results <dir>'
                                        if isinstance(cfgf, str) else None)})
    for _, r in rr.drop_duplicates('job_id').iterrows():
        idx.append({'kind': 'retrieval', 'family': 'retrieval_scalability', 'matrix': r.experiment, 'cell_id': r.job_id.split('.')[0],
                    'job_id': r.job_id, 'run_id': r.run_id, 'superseded_by': r.superseded_by, 'outcome': r.outcome,
                    'config': 'configs/final-experiments/submissions/p0-retrieval.yaml (group ' + r.job_id.split('.')[0] + ')',
                    'raw_s3': r.s3_attempt_prefix,
                    'reproduce_local': 'see the group command in the submission (experiments/cesnet-tls22/shared/scalability.py cell ...)'})
    save('artifact_index.csv', cite(pd.DataFrame(idx), 'manifests/inventory.csv + tables/per-run/*'))
    (out / 'MANIFEST.json').write_text(json.dumps({'tables': written, 'source_package': V1,
                                                    'generator': 'python -m experiments.final_key_results'}, indent=1))
    print(json.dumps(written, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
