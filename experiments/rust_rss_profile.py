"""External, phase-tagged RSS sampling of one native benchmark worker.

This is a profiling run, not a throughput run. Samples can miss short phases.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import selectors
import subprocess
import time

import numpy as np
import psutil

from experiments.benchmark_flow_retrieval import guard
from experiments.rust_native_stage import GRID


def profile(binary, stage, out, method, size, configs, interval, budget):
    guard()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env['FLOW_BENCH_PHASE_MARKERS'] = '1'
    env['FLOW_BENCH_BUDGET_BYTES'] = str(budget)
    cmd = [str(binary), 'worker', 'knn', method, str(stage), str(size),
           configs, '0', str(out / 'votes.npy')]
    samples, markers = [], []
    phase = 'startup'
    with (out / 'worker.txt').open('w') as stdout:
        child = subprocess.Popen(cmd, stdout=stdout, stderr=subprocess.PIPE, env=env)
        proc = psutil.Process(child.pid)
        selector = selectors.DefaultSelector()
        selector.register(child.stderr, selectors.EVENT_READ)
        while child.poll() is None:
            for key, _ in selector.select(timeout=interval):
                line = key.fileobj.readline()
                if line.startswith(b'PHASE '):
                    phase = line.decode().strip().split(' ', 1)[1]
                    markers.append({'monotonic_ns': time.monotonic_ns(), 'phase': phase})
            try:
                rss = proc.memory_info().rss
                samples.append((time.monotonic_ns(), phase, rss))
                if rss > budget:
                    child.terminate()
                    child.wait()
                    raise RuntimeError(f'worker exceeded sampled budget: {rss} > {budget}')
            except psutil.NoSuchProcess:
                break
        code = child.wait()
    with (out / 'rss.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['monotonic_ns', 'phase', 'rss_bytes'])
        writer.writerows(samples)
    if code == 0:
        requested = [tuple(map(int, c.split(':'))) for c in configs.split('/')]
        oracle = np.load(Path(stage) / f'{size}_knn_votes.npy')
        np.testing.assert_array_equal(np.load(out / 'votes.npy'), oracle[[GRID.index(c) for c in requested]])
    summary = {}
    for phase in sorted({s[1] for s in samples}):
        values = [s[2] for s in samples if s[1] == phase]
        summary[phase] = dict(samples=len(values), mean_bytes=float(np.mean(values)),
                              median_bytes=float(np.median(values)), p95_bytes=float(np.percentile(values, 95)),
                              sampled_max_bytes=max(values))
    record = {'command': cmd, 'exit_code': code, 'interval_seconds': interval,
              'budget_bytes': budget, 'markers': markers, 'sample_summary': summary,
              'note': 'Unweighted sampled RSS; sampled maxima are not OS high-water marks. '
                      'Worker os_peak_bytes is process-lifetime HWM, not a phase peak.'}
    (out / 'summary.json').write_text(json.dumps(record, indent=2) + '\n')
    if code:
        raise RuntimeError(f'worker exited {code}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('stage', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--method', required=True)
    p.add_argument('--size', type=int, required=True)
    p.add_argument('--configs', required=True, help='e.g. 1:5/1000:57')
    p.add_argument('--interval-ms', type=float, default=5)
    p.add_argument('--budget-mib', type=int, default=512)
    a = p.parse_args()
    if a.interval_ms <= 0 or a.budget_mib <= 0:
        p.error('interval and budget must be positive')
    profile(a.binary, a.stage, a.out, a.method, a.size, a.configs,
            a.interval_ms / 1000, a.budget_mib * 2**20)


if __name__ == '__main__':
    main()
