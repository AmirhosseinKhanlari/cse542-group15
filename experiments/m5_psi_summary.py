"""Summarize the M5 PSI-aggregation benchmark and the B0-B4 regression (reads run records and cell files only).

Checks:
- regression: each regression cell (M5 code, aggregation disabled) has the same prediction digest, PSI digest and
  update decisions as the M4 cell with the same cell id;
- equivalence: every B1m cell's psi.npy, drift_events.jsonl and per-batch signals equal the B1 cell's of the same
  workload (and its predictions equal B0's), whatever the worker count, row source or executor;
- provenance: every cell ran on a clean, pinned commit with a recorded configuration hash.
Performance (medians over repeats) per batch size x configuration: steady throughput, batch latency p50 / p95,
coordinator CPU + worker CPU, sampled peak RSS of the process tree (coordinator + workers), monitor span per batch,
map wall, slowest partition compute, reduce, communication/sync, payload bytes, worker start-up; speedup and
parallel efficiency against B1 (sequential) and against B1m with one worker.

    python -m experiments.m5_psi_summary --psi results/bench/m5-psi --regression results/bench/m5-regression \
        --m4 results/bench --out SUMMARY.json
"""
import argparse
import hashlib
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else None


def load(root):
    return {p.parent: json.loads(p.read_text()) for p in sorted(Path(root).glob('*/run.json'))}


def signals(d):
    return [json.loads(x)['signals'] for x in (Path(d) / 'events.jsonl').read_text().splitlines()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--psi', required=True), p.add_argument('--regression', required=True)
    p.add_argument('--m4', required=True), p.add_argument('--out', required=True)
    a = p.parse_args()
    out = {'regression': [], 'equivalence': [], 'provenance': {}, 'performance': []}
    # ---------------------------------------------------------------- regression against M4
    for matrix_dir in sorted(Path(a.regression).iterdir()):
        for d, r in load(matrix_dir).items():
            ref_dir = Path(a.m4) / matrix_dir.name / d.name
            ref = json.loads((ref_dir / 'run.json').read_text()) if (ref_dir / 'run.json').exists() else None
            entry = {'cell': f'{matrix_dir.name}/{d.name}', 'arm': r['cell']['arm'], 'reference_found': ref is not None}
            if ref:
                entry['prediction_digest_equal'] = (r['correctness']['trace']['prediction_digest']
                                                    == ref['correctness']['trace']['prediction_digest'])
                entry['psi_equal'] = sha(d / 'psi.npy') == sha(ref_dir / 'psi.npy')
                ra, rb = r['adaptation'], ref['adaptation']
                if isinstance(ra.get('update_log'), list):
                    key = lambda log: [(e['after_batch'], e['action'], e['training_rows'], bool(e.get('deployed')))
                                       for e in log]
                    entry['decisions_equal'] = key(ra['update_log']) == key(rb['update_log'])
                entry['config_sha256_equal'] = (r['reproducibility']['config_sha256']
                                                == ref['reproducibility']['config_sha256'])
            out['regression'].append(entry)
    # ---------------------------------------------------------------- equivalence and provenance
    runs = load(a.psi)
    out['provenance'] = {'cells': len(runs), 'verified': sum(r['status']['verified'] for r in runs.values()),
                         'commits': sorted({r['reproducibility']['git']['commit'] for r in runs.values()}),
                         'dirty': sorted({str(r['reproducibility']['git']['dirty']) for r in runs.values()}),
                         'config_sha256_recorded': all(r['reproducibility']['config_sha256'] for r in runs.values())}
    by_workload = defaultdict(dict)
    for d, r in runs.items():
        by_workload[r['reproducibility']['workload']['workload_id']].setdefault(r['cell']['arm'], []).append((d, r))
    for wid, arms in by_workload.items():
        b1_dir = arms['B1'][0][0]
        b0_digest = arms['B0'][0][1]['correctness']['trace']['prediction_digest']
        b1_signals = signals(b1_dir)
        for arm in ('B1', 'B1m'):
            for d, r in arms.get(arm, []):
                out['equivalence'].append({
                    'cell': d.name, 'workload': wid[:12], 'arm': arm,
                    'axes': {k: v for k, v in r['cell']['axes'].items() if k.startswith('psi_aggregation')},
                    'psi_equal_b1': sha(d / 'psi.npy') == sha(b1_dir / 'psi.npy'),
                    'drift_events_equal_b1': sha(d / 'drift_events.jsonl') == sha(b1_dir / 'drift_events.jsonl'),
                    'signals_equal_b1': signals(d) == b1_signals,
                    'predictions_equal_b0': r['correctness']['trace']['prediction_digest'] == b0_digest})
    # ---------------------------------------------------------------- performance
    groups = defaultdict(list)
    for d, r in runs.items():
        agg = r['adaptation'].get('drift') if isinstance(r['adaptation'].get('drift'), dict) else None
        a_ = (agg or {}).get('aggregation') or {}
        cfg = r['reproducibility']['config']
        batch = None
        spec = (cfg.get('workload') or {}).get('spec') or ''
        for size in ('b5000', 'b500'):
            if spec.endswith(f'{size}.yaml'):
                batch = int(size[1:])
                break
        key = (batch, r['cell']['arm'], a_.get('executor', '-') if r['cell']['arm'] == 'B1m' else '-',
               a_.get('source', '-') if r['cell']['arm'] == 'B1m' else '-',
               a_.get('workers', 0) if r['cell']['arm'] == 'B1m' else 0)
        groups[key].append((d, r, a_))
    rows = []
    for key, members in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        def med(f):
            values = [f(r, a_) for _, r, a_ in members]
            values = [v for v in values if isinstance(v, (int, float))]
            return st.median(values) if values else None
        steady = lambda r: r['online']['steady']
        row = {'batch_flows': key[0], 'arm': key[1], 'executor': key[2], 'source': key[3], 'workers': key[4],
               'repeats': len(members),
               'throughput_flows_per_s': med(lambda r, a_: r['online']['throughput_flows_per_second']),
               'latency_p50_ms': med(lambda r, a_: r['online']['latency_ms']['p50']),
               'latency_p95_ms': med(lambda r, a_: r['online']['latency_ms']['p95']),
               'steady_wall_s': med(lambda r, a_: steady(r)['wall_seconds']),
               'coordinator_cpu_s_steady': med(lambda r, a_: steady(r)['cpu_seconds']),
               'worker_cpu_s_whole_run': med(lambda r, a_: a_.get('worker_cpu_seconds')),
               'process_tree_sampled_peak_mib': med(lambda r, a_: r['memory']['online']['sampled_peak_rss_bytes'] / 2**20),
               'cgroup_peak_mib': med(lambda r, a_: (r['memory']['online']['cgroup_peak_bytes'] or 0) / 2**20),
               'monitor_ms_per_batch': med(lambda r, a_: (r['adaptation'].get('drift') or {}).get('monitor_ms_per_batch')),
               'map_wall_ms_p50': med(lambda r, a_: (a_.get('per_batch_seconds') or {}).get('map_wall', {}).get('p50', 0) * 1000
                                      if a_.get('per_batch_seconds') else None),
               'worker_compute_max_ms_p50': med(lambda r, a_: a_['per_batch_seconds']['worker_compute_max']['p50'] * 1000
                                                if a_.get('per_batch_seconds') else None),
               'reduce_ms_p50': med(lambda r, a_: a_['per_batch_seconds']['reduce']['p50'] * 1000
                                    if a_.get('per_batch_seconds') else None),
               'comm_sync_ms_mean': med(lambda r, a_: a_['communication_and_sync_seconds']['mean'] * 1000
                                        if (a_.get('communication_and_sync_seconds') or {}).get('mean') is not None
                                        else None),
               'cgroup_cpu_s_steady': med(lambda r, a_: r['online']['steady'].get('cgroup_cpu_seconds')),
               'cgroup_cpu_ms_per_1k_flows': med(lambda r, a_: r['online']['steady']['cgroup_cpu_seconds']
                                                 / r['online']['steady']['flows'] * 1e6
                                                 if r['online']['steady'].get('cgroup_cpu_seconds') else None),
               'task_payload_kib_mean': med(lambda r, a_: a_['task_payload_bytes']['mean'] / 1024
                                            if a_.get('task_payload_bytes') else None),
               'worker_startup_s': med(lambda r, a_: a_.get('startup_seconds')),
               'prepare_s': med(lambda r, a_: r['offline']['psi_preparation'].get('seconds')
                                if isinstance(r['offline'].get('psi_preparation'), dict)
                                and 'seconds' in r['offline']['psi_preparation'] else None)}
        rows.append(row)
    for row in rows:
        base = next((x for x in rows if x['batch_flows'] == row['batch_flows'] and x['arm'] == 'B1'), None)
        one = next((x for x in rows if x['batch_flows'] == row['batch_flows'] and x['arm'] == 'B1m'
                    and x['executor'] == row['executor'] and x['source'] == row['source'] and x['workers'] == 1), None)
        if base and row['monitor_ms_per_batch'] and base['monitor_ms_per_batch']:
            row['monitor_speedup_vs_b1'] = base['monitor_ms_per_batch'] / row['monitor_ms_per_batch']
        if base and row['throughput_flows_per_s'] and base['throughput_flows_per_s']:
            row['throughput_ratio_vs_b1'] = row['throughput_flows_per_s'] / base['throughput_flows_per_s']
        if one and row['arm'] == 'B1m' and row['executor'] == 'process' and row['monitor_ms_per_batch']:
            row['monitor_speedup_vs_1_worker'] = one['monitor_ms_per_batch'] / row['monitor_ms_per_batch']
            row['parallel_efficiency'] = row['monitor_speedup_vs_1_worker'] / row['workers']
    out['performance'] = rows
    Path(a.out).write_text(json.dumps(out, indent=1, default=str) + '\n')
    reg = out['regression']
    print('regression', len(reg), 'all equal:', all(e.get('prediction_digest_equal') and e.get('psi_equal', True) is not False
                                                    and e.get('decisions_equal', True) and e.get('config_sha256_equal')
                                                    for e in reg))
    eq = out['equivalence']
    print('equivalence', len(eq), 'all equal:', all(e['psi_equal_b1'] and e['drift_events_equal_b1'] and
                                                    e['signals_equal_b1'] and e['predictions_equal_b0'] for e in eq))
    print('provenance', out['provenance'])


if __name__ == '__main__':
    main()
