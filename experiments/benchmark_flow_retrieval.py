"""Frozen local retrieval benchmark: prepare, verify, then benchmark in fresh processes."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import threading
import time

import numpy as np
import psutil

from pipeline.flow_retrieval import BruteForce, InvertedIndex, Work

METHODS = ('brute', 'inverted', 'color')
SIZES = (250, 500, 1000, 4000, 16000, 30000)
WINDOW = 200
INDIVIDUAL_QUERIES = 256
GIB = 2**30
# Keep the four-GiB host reserve. No RF worker is started; admit a single
# 512-MiB retrieval process at a time, including workload staging/scratch.
REQUIRED = 4 * GIB + 512 * 2**20


def guard():
    if os.environ.get('CSE542_ALLOW_FINAL_TEST'):
        raise ValueError('reserve override is not allowed')
    available = psutil.virtual_memory().available
    if available < REQUIRED:
        raise RuntimeError(f'not admitted: {available/GIB:.2f} GiB available, need {REQUIRED/GIB:.2f} GiB')
    return available


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def score_hash(scores):
    return hashlib.sha256(np.ascontiguousarray(scores, dtype='<f8').tobytes()).hexdigest()


def save_json(path, report):
    with Path(path).open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)


def prepare(out):
    from experiments.color_class_feasibility import ARCHIVE_HASH, POPULATION, workload
    guard()
    start = time.perf_counter()
    (benign, adware), queries, counts = workload(max_rows=SIZES[-1])
    if queries.shape != (16000, 57) or len(counts) != 57:
        raise ValueError('unexpected frozen workload')
    out.mkdir(exist_ok=False)
    np.savez(out / 'workload.npz', benign=benign[0], adware=adware[0], queries=queries, counts=counts)
    save_json(out / 'workload.json', {'sha256': sha(out / 'workload.npz'), 'archive_sha256': ARCHIVE_HASH,
                                     'population_sha256': sha(POPULATION), 'preparation_seconds': time.perf_counter()-start,
                                     'process_peak_rss_bytes': peak_rss(),
                                     'distinct_source_rows_at_max': int(len(np.unique(np.r_[benign[1], adware[1]])))})


def load(root, n):
    with np.load(root / 'workload.npz', allow_pickle=False) as f:
        k = n // 10
        ref = np.concatenate([f['benign'][:n-k], f['adware'][:k]])
        if len(ref) != n:
            raise ValueError('not enough staged reference rows')
        return ref, f['queries'], f['counts']


def build(method, ref, counts):
    return BruteForce(ref, counts) if method == 'brute' else InvertedIndex(ref, counts, colors=(method == 'color'))


def verify(root):
    from experiments.feature_overlap_feasibility import flow_novelty
    guard()
    metadata = json.loads((root / 'workload.json').read_text())
    if sha(root / 'workload.npz') != metadata['sha256']:
        raise ValueError('staged workload hash mismatch')
    if (root / 'verified.json').exists():
        raise FileExistsError(root / 'verified.json')
    sizes = {}
    for n in SIZES:
        ref, q, counts = load(root, n)
        brute = BruteForce(ref, counts).score(q)
        if n == 1000:
            np.testing.assert_array_equal(1 - brute, flow_novelty(q, ref))
        sizes[str(n)] = {'score_sha256': score_hash(brute)}
        for method in ('inverted', 'color'):
            work = Work()
            scores = build(method, ref, counts).score(q, work)
            np.testing.assert_array_equal(scores, brute)
            sizes[str(n)][method] = asdict(work)
        print(f'verified {n} reference rows × {len(q)} archived queries', flush=True)
    save_json(root / 'verified.json', {'workload_sha256': metadata['sha256'], 'sizes': sizes,
                                      'queries': len(q), 'historical_oracle_reference_rows': 1000})


class RssSampler:
    """Whole-child process RSS; phases are observed, not allocation accounting."""
    def __init__(self):
        self.phase = 'build'
        self.process = psutil.Process()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.peak = {}

    def _run(self):
        while not self.done.is_set():
            phase = self.phase
            self.peak[phase] = max(self.peak.get(phase, 0), self.rss())
            self.done.wait(.01)

    def rss(self):
        return self.process.memory_info().rss

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()


def timed_score(index, queries, step):
    output = np.empty(len(queries), dtype=float)
    durations = []
    for i in range(0, len(queries), step):
        begin = time.perf_counter_ns()
        output[i:i+step] = index.score(queries[i:i+step])
        durations.append(time.perf_counter_ns() - begin)
    return output, durations


def percentiles(ns):
    return dict(zip(('p50', 'p95'), (np.percentile(ns, [50, 95]) / 1e6).tolist()))


def trial(root, out, n, method, repeat):
    available = guard()
    ref, q, counts = load(root, n)
    with RssSampler() as mem:
        before = mem.rss()
        begin = time.perf_counter_ns()
        index = build(method, ref, counts)
        build_s = (time.perf_counter_ns() - begin) / 1e9
        built = mem.rss()
        mem.phase = 'query'
        index.score(q[:WINDOW])  # fixed warm-up, measured workload starts again at row zero
        scores, batches = timed_score(index, q, WINDOW)
        sample = np.linspace(0, len(q)-1, INDIVIDUAL_QUERIES, dtype=int)
        single_scores, single = timed_score(index, q[sample], 1)
        np.testing.assert_array_equal(single_scores, scores[sample])
    verified = json.loads((root / 'verified.json').read_text())['sizes'][str(n)]
    if score_hash(scores) != verified['score_sha256']:
        raise AssertionError(f'scores changed after verification: {n}/{method}')
    arrays = index.arrays()
    file = out / f'{n}_{method}_{repeat}.npz'
    np.savez(file, **arrays)
    readout = {'reference_rows': n, 'method': method, 'trial': repeat, 'build_seconds': build_s,
               'artifact_bytes': file.stat().st_size, 'resident_array_bytes': sum(a.nbytes for a in arrays.values()),
               'rss_before_build_bytes': before, 'rss_after_build_bytes': built,
               'rss_sampled_by_phase_bytes': mem.peak, 'os_process_peak_rss_bytes': peak_rss(),
               'window_latency_ms': percentiles(batches), 'single_query_latency_ms': percentiles(single),
               'query_seconds': sum(batches) / 1e9, 'queries_per_second': len(q) * 1e9 / sum(batches),
               'score_sha256': score_hash(scores), 'work': verified.get(method), 'available_bytes_at_admission': available}
    save_json(out / f'{n}_{method}_{repeat}.json', readout)


def benchmark(root, out):
    guard()
    verified = json.loads((root / 'verified.json').read_text())
    if sha(root / 'workload.npz') != verified['workload_sha256']:
        raise ValueError('verified inputs changed')
    out.mkdir(exist_ok=False)
    env = {**os.environ, **{key: '1' for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                                'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}}
    trials = []
    for n in SIZES:
        # Rotate method order to spread filesystem warmth and machine drift.
        for repeat in range(3):
            for method in METHODS[repeat:] + METHODS[:repeat]:
                path = out / f'{n}_{method}_{repeat}.json'
                subprocess.run([sys.executable, '-m', __spec__.name, 'trial', str(root), str(out),
                                str(n), method, str(repeat)], env=env, check=True)
                trials.append(json.loads(path.read_text()))
            print(f'benchmarked {n}, trial {repeat + 1}/3', flush=True)
    save_json(out / 'summary.json', {'trials': trials, 'workload_sha256': verified['workload_sha256'],
                                     'verified_sha256': sha(root / 'verified.json'), 'archive_queries': verified['queries'],
                                     'window_rows': WINDOW, 'individual_queries': INDIVIDUAL_QUERIES,
                                     'environment': {'platform': platform.platform(), 'python': platform.python_version(),
                                                     'numpy': np.__version__, 'psutil': psutil.__version__,
                                                     'single_numeric_thread': True}})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for command in ('prepare', 'verify', 'benchmark', 'trial'):
        c = sub.add_parser(command)
        c.add_argument('root', type=Path)
        if command in ('benchmark', 'trial'):
            c.add_argument('out', type=Path)
        if command == 'trial':
            c.add_argument('n', type=int, choices=SIZES)
            c.add_argument('method', choices=METHODS)
            c.add_argument('repeat', type=int)
    args = vars(p.parse_args())
    command = args.pop('command')
    if command == 'prepare':
        prepare(args['root'])
    else:
        {'verify': verify, 'benchmark': benchmark, 'trial': trial}[command](**args)
