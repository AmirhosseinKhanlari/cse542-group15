"""Coordinator overhead and equivalence: the M1 online implementation versus the M2 coordinator, same inputs.

The M1 implementation is the actual `pipeline/kernel/frozen.py` of commit f72cc59, extracted with
`git show f72cc59:pipeline/kernel/frozen.py > FILE` and passed as `--m1-source` (it imports only modules that still
exist with the same interfaces). Both implementations run alternately, each in a fresh process, on the same workload
and model artifact. Reports predictions equality (bitwise) and steady-state throughput, latency and memory.

    python -m experiments.coordinator_overhead --workload W --model MODEL_DIR --m1-source FILE --out DIR --repeats 5
"""
import argparse
import importlib.util
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

RUN = {'warmup_batches': 5, 'max_batches': None, 'ingestion': {'strategy': 'materialized_stream'}}


def _impl(name, m1_source):
    if name == 'm1':
        spec = importlib.util.spec_from_file_location('frozen_m1', m1_source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.online
    from pipeline.kernel import frozen
    return frozen.online


def run_one(a):
    out = Path(a.out_dir)
    out.mkdir()
    record = _impl(a.impl, a.m1_source)(a.workload, a.model, out, RUN)
    keep = {k: record[k] for k in ('trace', 'online', 'ingestion')}
    keep['phases'] = {k: {f: v[f] for f in ('wall_seconds', 'cpu_seconds', 'rss')} for k, v in record['phases'].items()}
    (out / 'record.json').write_text(json.dumps(keep, indent=1, default=str) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workload', required=True), p.add_argument('--model', required=True)
    p.add_argument('--m1-source', required=True), p.add_argument('--out', required=True)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--impl'), p.add_argument('--out-dir')
    a = p.parse_args()
    if a.impl:
        return run_one(a)
    root = Path(a.out)
    root.mkdir(parents=True)
    runs = []
    for rep in range(a.repeats):
        for impl in (('m1', 'm2') if rep % 2 == 0 else ('m2', 'm1')):            # alternate the order
            out_dir = root / f'{impl}-{rep}'
            argv = [sys.executable, '-m', 'experiments.coordinator_overhead', '--impl', impl, '--out-dir', str(out_dir),
                    '--workload', a.workload, '--model', a.model, '--m1-source', a.m1_source, '--out', a.out]
            proc = subprocess.Popen(argv, env={**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
            _, status, usage = os.wait4(proc.pid, 0)
            if os.waitstatus_to_exitcode(status) != 0:
                raise SystemExit(f'{impl} repeat {rep} failed')
            record = json.loads((out_dir / 'record.json').read_text())
            p7 = record['phases']['P7_online']
            runs.append({'impl': impl, 'repeat': rep, 'digest': record['trace']['prediction_digest'],
                         'throughput': record['online']['throughput_flows_per_second'],
                         'latency_p50_ms': record['online']['latency_ms']['p50'],
                         'latency_p95_ms': record['online']['latency_ms']['p95'],
                         'p7_wall_s': p7['wall_seconds'], 'p7_cpu_s': p7['cpu_seconds'],
                         'process_peak_bytes': usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
                         'p7_vmhwm_bytes': p7['rss']['vmhwm_bytes'],
                         'p7_peak_anon_bytes': p7['rss'].get('sampled_peak_anon_bytes'),
                         'predictions_sha256': __import__('hashlib').sha256(
                             np.load(out_dir / 'predictions.npy').tobytes()).hexdigest()})
    summary = {}
    for impl in ('m1', 'm2'):
        mine = [r for r in runs if r['impl'] == impl]
        summary[impl] = {k: {'mean': statistics.fmean(r[k] for r in mine), 'sd': statistics.stdev(r[k] for r in mine),
                             'min': min(r[k] for r in mine), 'max': max(r[k] for r in mine)}
                         for k in ('throughput', 'latency_p50_ms', 'latency_p95_ms', 'p7_wall_s', 'process_peak_bytes',
                                   'p7_vmhwm_bytes') if all(r[k] is not None for r in mine)}
    report = {'runs': runs, 'summary': summary,
              'predictions_identical': len({r['predictions_sha256'] for r in runs}) == 1,
              'trace_digests': sorted({r['digest'] for r in runs}),
              'throughput_ratio_m2_over_m1': summary['m2']['throughput']['mean'] / summary['m1']['throughput']['mean']}
    (root / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('predictions_identical', 'trace_digests', 'throughput_ratio_m2_over_m1')}
                     | {'summary': summary}, indent=1))


if __name__ == '__main__':
    main()
