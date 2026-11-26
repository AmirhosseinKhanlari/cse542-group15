"""Run the native benchmark in isolated, watchdog-monitored processes.

    python -m experiments.rust_benchmark ROOT OUT --repeats 3

OUT must not exist. The only inputs are copies staged from the verified workload.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import threading

import numpy as np
import psutil

from experiments.benchmark_flow_retrieval import guard, load, percentiles, score_hash, sha
from experiments.brute_memory_benchmark import METHODS, THREADS

MIB = 2**20
BINARY = Path(__file__).resolve().parents[1] / 'rust/flow_index/target/release/rust_bench'


def run(root, out, sizes, repeats):
    guard()
    meta = json.loads((root / 'verified.json').read_text())
    if sha(root / 'workload.npz') != meta['workload_sha256']:
        raise ValueError('verified workload hash mismatch')
    out.mkdir(exist_ok=False)
    for size in sizes:
        guard()
        ref, queries, counts = load(root, size)
        for name, value in [('reference', ref), ('queries', queries), ('counts', counts)]:
            np.save(out / f'{size}_{name}.npy', value)
        del ref, queries, counts
    env = {**os.environ, **{key: '1' for key in THREADS}}
    results = []
    for rep in range(repeats):
        for size in sizes:
            for method in METHODS[rep % len(METHODS):] + METHODS[:rep % len(METHODS)]:
                available = guard()
                tag = f'{size}_{method}_{rep}'
                score_path, single_path = out / f'{tag}_scores.npy', out / f'{tag}_singles.npy'
                cmd = [str(BINARY), method, *(str(out / f'{size}_{n}.npy') for n in ('reference', 'counts', 'queries')),
                       str(score_path), str(single_path)]
                p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
                proc = psutil.Process(p.pid)
                state = {'phase': 'load', 'peaks': {}, 'exceeded': False}
                stop = threading.Event()

                def sample():
                    while not stop.is_set():
                        try:
                            rss = proc.memory_info().rss
                            phase = state['phase']
                            state['peaks'][phase] = max(state['peaks'].get(phase, 0), rss)
                            if rss > 512 * MIB:
                                state['exceeded'] = True
                                p.kill()
                                return
                        except psutil.Error:
                            return
                        stop.wait(.005)

                thread = threading.Thread(target=sample, daemon=True)
                thread.start()
                snapshots = {}
                try:
                    for marker in ('before_build', 'after_build', 'before_query', 'after_query'):
                        line = p.stdout.readline().strip()
                        if line != marker:
                            raise RuntimeError(f'{tag}: expected {marker}, got {line!r}')
                        snapshots[marker] = proc.memory_info().rss
                        if marker == 'before_build':
                            state['phase'] = 'build'
                        elif marker == 'before_query':
                            state['phase'] = 'query'
                        elif marker == 'after_query':
                            state['phase'] = 'post_query'
                        p.stdin.write('\n')
                        p.stdin.flush()
                    metrics = json.loads(p.stdout.readline())
                    if p.wait() != 0 or state['exceeded']:
                        raise RuntimeError(f'{tag}: worker failed or exceeded watchdog budget')
                finally:
                    if p.poll() is None:
                        p.kill()
                        p.wait()
                    stop.set()
                    thread.join()
                    p.stdin.close()
                    p.stdout.close()
                scores = np.load(score_path)
                singles = np.load(single_path)
                sample_rows = np.linspace(0, len(scores) - 1, min(256, len(scores)), dtype=int)
                np.testing.assert_array_equal(singles, scores[sample_rows])
                digest = score_hash(scores)
                if digest != meta['sizes'][str(size)]['score_sha256']:
                    raise AssertionError(f'{tag}: score certificate mismatch')
                batch_ns, single_ns = metrics.pop('batch_ns'), metrics.pop('single_ns')
                record = dict(tag=tag, method=method, reference_rows=size, repeat=rep,
                              available_bytes_at_admission=available, rss_snapshots=snapshots,
                              sampled_peak_bytes=state['peaks'], scores_equal_certificate=True,
                              score_sha256=digest, queries=len(scores), batch_rows=200,
                              queries_per_second=len(scores) * 1e9 / sum(batch_ns),
                              window_latency_ms=percentiles(batch_ns), single_query_latency_ms=percentiles(single_ns),
                              **metrics)
                with (out / f'{tag}.json').open('x') as f:
                    json.dump(record, f, indent=2)
                results.append(record)
                print(f'{tag}: certificate OK', flush=True)
    with (out / 'summary.json').open('x') as f:
        json.dump(dict(workload_sha256=meta['workload_sha256'], verified_sha256=sha(root / 'verified.json'),
                       repeats=repeats, sizes=sizes, trials=results), f, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--sizes', type=int, nargs='+', default=[4000, 16000, 30000])
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or any(str(n) not in ('4000', '16000', '30000') for n in args.sizes):
        parser.error('positive repeats and certified sizes 4000, 16000 or 30000 required')
    run(args.root, args.out, args.sizes, args.repeats)
