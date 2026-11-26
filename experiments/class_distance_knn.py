"""Prepared benchmark for class-distance histogram kNN against a bounded one-pass baseline.

This runner has not been executed yet. It requires a fresh output directory and a
verified Git-ignored retrieval workload; see docs/developer/class-distance-knn.md.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import psutil

from pipeline import snapshots
from pipeline.class_distance_knn import (
    PackedMismatchScanner, build_histogram, build_shard_histograms,
    contiguous_shards, merge_histograms, one_pass_knn_counts,
)
from pipeline.provenance import file_sha256

SIZES = (250, 1000, 4000, 16000, 30000)
KS = (1, 10, 128, 1000)
RADII = (0, 5, 17, 57)
QUERIES = 128
SHARDS = 4
GIB = 2 ** 30
REQUIRED = 4 * GIB + 512 * 2 ** 20
THREAD_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
               'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')


def guard():
    if os.environ.get('CSE542_ALLOW_FINAL_TEST'):
        raise ValueError('reserve override is not allowed')
    available = psutil.virtual_memory().available
    if available < REQUIRED:
        raise RuntimeError(f'not admitted: {available / GIB:.2f} GiB available, need {REQUIRED / GIB:.2f} GiB')
    return available


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype='<i8').tobytes()).hexdigest()


def load(root, rows, queries):
    with np.load(root / 'workload.npz', allow_pickle=False) as f:
        adware_rows = rows // 10
        benign = f['benign'][:rows - adware_rows]
        adware = f['adware'][:adware_rows]
        if len(benign) + len(adware) != rows:
            raise ValueError('not enough staged reference rows')
        reference = np.concatenate([benign, adware])
        labels = np.r_[np.zeros(len(benign), dtype=np.int64), np.ones(len(adware), dtype=np.int64)]
        return reference, labels, f['queries'][:queries], f['counts']


def timed(callback):
    begin = time.perf_counter_ns()
    value = callback()
    return value, (time.perf_counter_ns() - begin) / 1e9


def run(root, out, *, sizes, queries, shards, ks, radii, repeats):
    available = guard()
    root = Path(root)
    metadata = json.loads((root / 'workload.json').read_text())
    if file_sha256(root / 'workload.npz') != metadata['sha256']:
        raise ValueError('staged workload hash mismatch')
    work = snapshots.begin(out)
    trials = []
    for rows in sizes:
        reference, labels, sample, counts = load(root, rows, queries)
        scanner = PackedMismatchScanner(reference, counts, query_block=32, ref_chunk=2048, build_chunk=4096)
        histogram = build_histogram(scanner, labels, sample)
        local = build_shard_histograms(scanner, labels, sample, contiguous_shards(rows, shards))
        merged = merge_histograms(local)
        np.testing.assert_array_equal(merged.counts, histogram.counts)
        configurations = [(k, r) for k in ks for r in radii]
        for k, radius in configurations:
            expected = histogram.knn_counts(k, radius)
            np.testing.assert_array_equal(one_pass_knn_counts(scanner, labels, sample, k, radius), expected)
            np.testing.assert_array_equal(merged.knn_counts(k, radius), expected)
        for repeat in range(repeats):
            _, build_seconds = timed(lambda: build_histogram(scanner, labels, sample))
            _, shard_seconds = timed(
                lambda: merge_histograms(build_shard_histograms(
                    scanner, labels, sample, contiguous_shards(rows, shards))))
            timings = {}
            for k, radius in configurations:
                _, histogram_seconds = timed(lambda: histogram.knn_counts(k, radius))
                _, baseline_seconds = timed(
                    lambda: one_pass_knn_counts(scanner, labels, sample, k, radius))
                result = histogram.knn_counts(k, radius)
                timings[f'k{k}_r{radius}'] = {
                    'histogram_query_seconds': histogram_seconds,
                    'baseline_query_seconds': baseline_seconds,
                    'result_sha256': digest(result),
                    'neighbours': int(result.sum()),
                }
            trials.append({'reference_rows': rows, 'queries': len(sample), 'shards': shards,
                           'repeat': repeat, 'build_seconds': build_seconds,
                           'shard_build_and_merge_seconds': shard_seconds,
                           'histogram_bytes': int(histogram.counts.nbytes),
                           'baseline_state_bytes': int(len(sample) * len(np.unique(labels)) * (max(radii) + 1) * 8),
                           'configurations': timings})
        print(f'trialed {rows} reference rows x {len(sample)} queries', flush=True)
    summary = {'trials': trials, 'workload_sha256': metadata['sha256'],
               'verified_workload': str(root), 'shard_partition': 'contiguous',
               'environment': {'platform': platform.platform(), 'python': platform.python_version(),
                               'numpy': np.__version__, 'psutil': psutil.__version__,
                               'available_bytes_at_admission': available,
                               'thread_limits': {name: os.environ.get(name) for name in THREAD_VARS}}}
    (work / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    snapshots.finish(work, out, experiment='experiments.class_distance_knn', configs={},
                     resolved={'sizes': list(sizes), 'queries': queries, 'shards': shards,
                               'ks': list(ks), 'radii': list(radii), 'repeats': repeats},
                     seeds={}, inputs={'workload': {'path': str(root / 'workload.npz'),
                                                    'sha256': metadata['sha256']}})
    print(json.dumps({'reference_rows': list(sizes), 'queries': queries,
                      'ks': list(ks), 'radii': list(radii)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='verified read-only retrieval workload directory')
    parser.add_argument('out', type=Path, help='new output directory')
    parser.add_argument('--sizes', type=int, nargs='+', default=list(SIZES))
    parser.add_argument('--queries', type=int, default=QUERIES)
    parser.add_argument('--shards', type=int, default=SHARDS)
    parser.add_argument('--k', type=int, nargs='+', default=list(KS))
    parser.add_argument('--radius', type=int, nargs='+', default=list(RADII))
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.queries < 1 or args.shards < 1 or args.repeats < 1 or min(args.k) < 1:
        raise ValueError('queries, shards, repeats and k must be positive')
    run(**vars(args))


if __name__ == '__main__':
    main()
