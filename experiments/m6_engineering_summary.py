"""Summarize the FAISS (arm Rk) and Spark (B1d) engineering runs: correctness against the reference arm and the
measured costs. Reads run records and cell files only.

FAISS: the backend swap (exact_scan vs faiss: familiarity_d1.npy and signals byte-identical), the exactness gate, and
per workload x strategy: throughput, per-batch query / kernel / convert / extract / encode seconds, index build and
size, process peak, against R0 (retrieval removed) of the same workload.
Spark: B1d vs B1 of the same workload: PSI, drift events, signals and predictions byte-identical; throughput, monitor
time, map wall, worker compute, reduce, communication, start-up, teardown, container CPU, memory, Spark executor
metrics (tasks, run time, GC, JVM heap / RSS, Python worker RSS), stage totals.

    python -m experiments.m6_engineering_summary --faiss results/bench/m6-faiss --swap results/bench/m6-retrieval-swap \
        --spark results/bench/m6-spark --out SUMMARY.json
"""
import argparse
import hashlib
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else None


def runs(root):
    return {p.parent: json.loads(p.read_text()) for p in sorted(Path(root).glob('*/run.json'))}


def signals(d, drop=()):
    return [{k: v for k, v in json.loads(x)['signals'].items() if k not in drop}
            for x in (Path(d) / 'events.jsonl').read_text().splitlines()]


def spec(r):
    return Path(r['reproducibility']['config']['workload']['spec']).stem


def med(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return st.median(values) if values else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--faiss', required=True), p.add_argument('--swap', required=True)
    p.add_argument('--spark', required=True), p.add_argument('--out', required=True)
    a = p.parse_args()
    out = {'faiss': {}, 'spark': {}}
    # ---------------------------------------------------------------- FAISS
    swap = {r['retrieval']['backend']['backend']: d for d, r in runs(a.swap).items()}
    if {'faiss', 'exact_scan'} <= set(swap):
        out['faiss']['swap'] = {
            'familiarity_d1_identical': sha(swap['faiss'] / 'familiarity_d1.npy') == sha(swap['exact_scan'] / 'familiarity_d1.npy'),
            'signals_identical': signals(swap['faiss'], ('knn_seconds',)) == signals(swap['exact_scan'], ('knn_seconds',)),
            'exactness_gates': {k: runs(a.swap)[d]['retrieval']['backend']['exactness_check'] for k, d in swap.items()},
            'oracle_queries_per_second': {k: runs(a.swap)[d]['retrieval']['backend']['stats']['queries']
                                          / runs(a.swap)[d]['retrieval']['backend']['stats']['seconds']
                                          for k, d in swap.items()}}
    all_runs = runs(a.faiss)
    groups = defaultdict(list)
    r0 = defaultdict(list)
    for d, r in all_runs.items():
        if r['cell']['arm'] == 'R0':
            r0[spec(r)].append(r)
        else:
            groups[(spec(r), r['reproducibility']['config']['retrieval']['faiss']['strategy'])].append((d, r))
    rows = []
    for (workload, strategy), members in sorted(groups.items()):
        fam = [r['retrieval']['familiarity']['per_batch_seconds'] for _, r in members]
        back = [r['retrieval']['backend'] for _, r in members]
        base = r0.get(workload, [])
        rows.append({
            'workload': workload, 'strategy': strategy, 'repeats': len(members),
            'all_verified': all(r['status']['verified'] for _, r in members),
            'exactness_gates_passed': all(b['exactness_check']['passed'] for b in back),
            'predictions_equal_r0': bool(base) and all(r['correctness']['trace']['prediction_digest']
                                                       == base[0]['correctness']['trace']['prediction_digest']
                                                       for _, r in members),
            'throughput_flows_per_s': med([r['online']['throughput_flows_per_second'] for _, r in members]),
            'r0_throughput_flows_per_s': med([r['online']['throughput_flows_per_second'] for r in base]),
            'query_ms_per_batch': med([f['query']['mean'] * 1000 for f in fam]),
            'kernel_ms_per_batch': med([f['kernel']['mean'] * 1000 for f in fam]),
            'convert_ms_per_batch': med([f['convert']['mean'] * 1000 for f in fam]),
            'extract_ms_per_batch': med([f['extract']['mean'] * 1000 for f in fam]),
            'encode_ms_per_batch': med([f['encode']['mean'] * 1000 for f in fam]),
            'adapter_overhead_ms_per_batch': med([(f['query']['mean'] - f['kernel']['mean'] - f['convert']['mean']
                                                   - f['extract']['mean']) * 1000 for f in fam]),
            'queries_per_second': med([b['stats']['queries'] / b['stats']['seconds'] for b in back]),
            'build_seconds': med([b['build_seconds'] for b in back]),
            'index_bytes': med([b['persistent_bytes'] for b in back]),
            'reference_rows': back[0]['reference_rows'],
            'process_peak_mib': med([r['memory']['total_pipeline_peak_bytes'] / 2**20 for _, r in members]),
            'r0_process_peak_mib': med([r['memory']['total_pipeline_peak_bytes'] / 2**20 for r in base]),
            'cgroup_cpu_ms_per_1k_flows': med([r['online']['steady']['cgroup_cpu_seconds'] / r['online']['steady']['flows']
                                               * 1e6 for _, r in members if r['online']['steady'].get('cgroup_cpu_seconds')])})
    # PSI equality against R0 of the same workload, per cell
    for row in rows:
        base_dirs = [d for d, r in all_runs.items() if r['cell']['arm'] == 'R0' and spec(r) == row['workload']]
        cells = [d for d, r in all_runs.items() if r['cell']['arm'] == 'Rk' and spec(r) == row['workload']
                 and r['reproducibility']['config']['retrieval']['faiss']['strategy'] == row['strategy']]
        row['psi_and_alarms_equal_r0'] = bool(base_dirs) and all(
            sha(d / 'psi.npy') == sha(base_dirs[0] / 'psi.npy')
            and sha(d / 'drift_events.jsonl') == sha(base_dirs[0] / 'drift_events.jsonl') for d in cells)
        row['familiarity_identical_across_repeats_and_strategies'] = len({
            sha(d / 'familiarity_d1.npy') for d, r in all_runs.items()
            if r['cell']['arm'] == 'Rk' and spec(r) == row['workload']}) == 1
    out['faiss']['performance'] = rows
    # ---------------------------------------------------------------- Spark
    spark_runs = runs(a.spark)
    b1 = {spec(r): d for d, r in spark_runs.items() if r['cell']['arm'] == 'B1'}
    for d, r in spark_runs.items():
        if r['cell']['arm'] != 'B1d' or spec(r) not in b1:
            continue
        ref, refr = b1[spec(r)], spark_runs[b1[spec(r)]]
        agg = r['adaptation']['drift']['aggregation']
        sp = agg['spark']
        m = sp.get('metrics') or {}
        out['spark'][f"{spec(r)} cores={sp['config'].get('cores')}"] = {
            'cell': d.name, 'reference_b1_cell': ref.name, 'verified': r['status']['verified'],
            'psi_identical': sha(d / 'psi.npy') == sha(ref / 'psi.npy'),
            'drift_events_identical': sha(d / 'drift_events.jsonl') == sha(ref / 'drift_events.jsonl'),
            'signals_identical': signals(d) == signals(ref),
            'predictions_identical': r['correctness']['trace']['prediction_digest'] == refr['correctness']['trace']['prediction_digest'],
            'throughput_flows_per_s': r['online']['throughput_flows_per_second'],
            'b1_throughput_flows_per_s': refr['online']['throughput_flows_per_second'],
            'monitor_ms_per_batch': r['adaptation']['drift']['monitor_ms_per_batch'],
            'b1_monitor_ms_per_batch': refr['adaptation']['drift']['monitor_ms_per_batch'],
            'map_wall_ms_p50': agg['per_batch_seconds']['map_wall']['p50'] * 1000,
            'worker_compute_max_ms_p50': agg['per_batch_seconds']['worker_compute_max']['p50'] * 1000,
            'reduce_ms_p50': agg['per_batch_seconds']['reduce']['p50'] * 1000,
            'communication_and_sync_ms_mean': agg['communication_and_sync_seconds']['mean'] * 1000,
            'startup_seconds': agg['startup_seconds'], 'teardown_seconds': sp['teardown_seconds'],
            'container_cpu_seconds_steady': r['online']['steady'].get('cgroup_cpu_seconds'),
            'b1_container_cpu_seconds_steady': refr['online']['steady'].get('cgroup_cpu_seconds'),
            'process_tree_peak_mib': r['memory']['online']['sampled_peak_rss_bytes'] / 2**20,
            'container_peak_mib': (r['memory']['online']['cgroup_peak_bytes'] or 0) / 2**20,
            'b1_container_peak_mib': (refr['memory']['online']['cgroup_peak_bytes'] or 0) / 2**20,
            'spark_jobs': m.get('jobs'), 'stage_totals': m.get('stage_totals'), 'executors': m.get('executors'),
            'resolved_master': sp['resolved_conf'].get('spark.master'), 'event_log_kept': bool(sp.get('event_log_dir'))}
    Path(a.out).write_text(json.dumps(out, indent=1, default=str) + '\n')
    print(json.dumps({'swap': out['faiss'].get('swap', {}).get('familiarity_d1_identical'),
                      'faiss_rows': [(r['workload'], r['strategy'], r['all_verified'], r['psi_and_alarms_equal_r0'],
                                      r['predictions_equal_r0'], round(r['throughput_flows_per_s']),
                                      round(r['query_ms_per_batch'], 1)) for r in rows],
                      'spark': {k: (v['psi_identical'] and v['signals_identical'] and v['predictions_identical'],
                                    round(v['monitor_ms_per_batch'], 1)) for k, v in out['spark'].items()}},
                     indent=1, default=str))


if __name__ == '__main__':
    main()
