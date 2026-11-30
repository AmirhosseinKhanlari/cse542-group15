"""Offline derivation dry run: compute the analysis quantities from run artifacts only (no plotting).

For every verified cell under the given result roots it derives, from `run.json`, `events.jsonl`,
`evaluation_batches.npz`, `predictions.npy` / `row_uid.npy` and (for labels) the workload's evaluation sidecars:
- throughput (steady flows / steady wall) and batch service-latency percentiles recomputed from event offsets;
- a memory curve (per-batch RssAnon / VmRSS from events, when sampled) and its slope;
- classification: evaluation-only accuracy and macro-F1, with a batch-block bootstrap 95% interval;
- retraining: attempts, deployments, fit / stall seconds per attempt, stall share;
- offline cost and its amortization over the cells that reused the artifact;
- scaling efficiency against a named baseline arm in the same root (throughput ratio).
Writes one JSON and one CSV. Checks that flow counts reconcile (scheduled = processed + unfinished; events = trace).

    python -m experiments.derive_metrics --roots results/bench/m5-psi-r2 ... --baseline B1 --out DIR
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def macro_f1(y, p, labels):
    f1 = []
    for c in labels:
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))
        d = 2 * tp + fp + fn
        f1.append(2 * tp / d if d else 0.0)
    return float(np.mean(f1)) if f1 else float('nan')


def block_bootstrap(per_batch_correct, per_batch_rows, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    k = len(per_batch_rows)
    idx = rng.integers(0, k, size=(n, k))
    acc = per_batch_correct[idx].sum(axis=1) / np.maximum(per_batch_rows[idx].sum(axis=1), 1)
    return [float(np.quantile(acc, 0.025)), float(np.quantile(acc, 0.975))]


def derive(cell_dir, run, label_cache):
    out = {'cell': cell_dir.name, 'arm': run['cell']['arm'], 'matrix': run['cell']['matrix'],
           'axes': json.dumps({k: v for k, v in run['cell']['axes'].items() if k != 'arm'}, sort_keys=True),
           'state': run['status']['state'], 'verified': run['status']['verified'],
           'workload_id': run['reproducibility']['workload']['workload_id']}
    events = [json.loads(x) for x in (cell_dir / 'events.jsonl').read_text().splitlines()] \
        if (cell_dir / 'events.jsonl').exists() else []
    steady = [e for e in events if e['phase'] == 'P7_online']
    flows = run.get('flows') or {}
    if isinstance(flows, dict) and isinstance(flows.get('processed'), int):
        out['flows_reconcile'] = (flows['scheduled'] == flows['processed'] + flows['unfinished']
                                  and flows['processed'] == sum(e['rows'] for e in events))
    if steady:
        wall = (steady[-1].get('end_s', np.nan) - steady[0].get('start_s', np.nan)) if 'start_s' in steady[0] else \
            sum(e['batch_seconds'] for e in steady)
        lat = np.array([(e['end_s'] - e['start_s']) if 'start_s' in e else e['batch_seconds'] for e in steady]) * 1000
        out.update(steady_flows=sum(e['rows'] for e in steady), steady_wall_s=float(wall),
                   throughput_flows_per_s=sum(e['rows'] for e in steady) / wall if wall > 0 else None,
                   latency_ms_p50=float(np.percentile(lat, 50)), latency_ms_p95=float(np.percentile(lat, 95)),
                   latency_ms_p99=float(np.percentile(lat, 99)), latency_ms_max=float(lat.max()))
        mem = [(e['memory'] or {}).get('RssAnon', (e['memory'] or {}).get('VmRSS')) for e in steady if e.get('memory')]
        mem = [m for m in mem if m and m > 0]
        if len(mem) > 1:
            out['memory_curve_points'] = len(mem)
            out['memory_slope_bytes_per_batch'] = float(np.polyfit(np.arange(len(mem)), mem, 1)[0])
            out['memory_max_mib'] = max(mem) / 2**20
    batches = cell_dir / 'evaluation_batches.npz'
    if batches.exists():
        b = np.load(batches)
        rows, correct = b['evaluation_rows'], b['evaluation_correct']
        out['accuracy_evaluation_only'] = float(correct.sum() / max(rows.sum(), 1))
        out['accuracy_ci95_batch_bootstrap'] = block_bootstrap(correct, rows)
    wid = run['reproducibility']['workload']['workload_id']
    if wid in label_cache and (cell_dir / 'predictions.npy').exists():
        y, eligible = label_cache[wid]
        pred = np.load(cell_dir / 'predictions.npy')
        ev = ~eligible[:len(pred)]
        out['macro_f1_evaluation_only'] = macro_f1(y[:len(pred)][ev], pred[ev], np.unique(y[:len(pred)][ev]))
    ad = run.get('adaptation') or {}
    if isinstance(ad.get('update_log'), list):
        fits = [e for e in ad['update_log'] if e.get('training_rows')]
        out.update(retrain_attempts=sum(1 for e in ad['update_log'] if not str(e['action']).startswith('skipped')),
                   retrain_deployed=sum(1 for e in ad['update_log'] if e.get('deployed')),
                   retrain_fit_s_mean=float(np.mean([e['seconds'] for e in fits])) if fits else 0.0,
                   retrain_stall_s_total=float(sum((e.get('stall_end_s') or 0) - (e.get('stall_start_s') or 0)
                                                   for e in ad['update_log'] if e.get('stall_start_s') is not None)))
    off = run.get('offline') or {}
    out['offline_seconds'] = sum(v.get('wall_seconds') or v.get('seconds') or 0 for k, v in off.items()
                                 if isinstance(v, dict) and 'na' not in v and not v.get('reused'))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--roots', nargs='+', required=True), p.add_argument('--baseline', default='B1')
    p.add_argument('--artifacts', nargs='+', default=['results/bench/artifacts-linux', 'results/bench/artifacts'],
                   help='artifact roots holding the workloads (evaluation labels are read from there, post hoc)')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    from pipeline.workload.reader import EvaluationLabels, Workload
    cells, label_cache = [], {}
    for root in a.roots:
        for path in sorted(Path(root).glob('*/run.json')):
            run = json.loads(path.read_text())
            wid = run['reproducibility']['workload']['workload_id']
            if wid and wid not in label_cache:
                for base in (Path(root) / 'workloads' for root in a.artifacts):
                    if (base / wid).exists():
                        task = run['reproducibility']['config']['model']['task']
                        labels = EvaluationLabels(Workload(base / wid, verify=False), task)
                        label_cache[wid] = (labels.y, labels.eligible)
                        break
            cells.append(derive(path.parent, run, label_cache))
    by_group = defaultdict(list)
    for c in cells:
        by_group[(c['matrix'], c['axes'])].append(c)
    for c in cells:                                         # scaling efficiency vs the baseline arm, same axes
        base = [x for x in by_group[(c['matrix'], c['axes'])] if x['arm'] == a.baseline and x.get('throughput_flows_per_s')]
        if base and c.get('throughput_flows_per_s'):
            c['throughput_ratio_vs_baseline'] = c['throughput_flows_per_s'] / np.median(
                [x['throughput_flows_per_s'] for x in base])
    shared = defaultdict(list)                              # amortization of offline work over its consumers
    for c in cells:
        shared[c['workload_id']].append(c)
    for members in shared.values():
        total = sum(c['offline_seconds'] for c in members)
        for c in members:
            c['offline_seconds_amortized'] = total / len(members)
            c['cells_sharing_offline_artifacts'] = len(members)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'derived.json').write_text(json.dumps(cells, indent=1, default=str) + '\n')
    keys = sorted({k for c in cells for k in c})
    with open(out / 'derived.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for c in cells:
            w.writerow({k: c.get(k) for k in keys})
    checked = [c for c in cells if 'flows_reconcile' in c]
    print(json.dumps({'cells': len(cells), 'flows_reconciled': sum(c['flows_reconcile'] for c in checked),
                      'flows_checked': len(checked),
                      'with_accuracy_ci': sum('accuracy_ci95_batch_bootstrap' in c for c in cells),
                      'with_macro_f1': sum('macro_f1_evaluation_only' in c for c in cells),
                      'with_latency': sum('latency_ms_p95' in c for c in cells),
                      'with_memory_curve': sum('memory_curve_points' in c for c in cells), 'out': str(out)}, indent=1))


if __name__ == '__main__':
    main()
