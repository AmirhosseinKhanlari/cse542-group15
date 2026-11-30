"""Isolated exact-kNN trials on the frozen development retrieval workload (see the developer guide)."""
import argparse
from dataclasses import asdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns
import tracemalloc
from zipfile import ZipFile

import numpy as np
import psutil

from experiments.benchmark_flow_retrieval import guard, peak_rss, save_json, sha
from experiments.brute_memory_benchmark import DEFAULT_BOUNDED, MIB, Sampler, THREADS, rss
from pipeline.class_distance_knn import (
    METHODS, PackedMismatchScanner, RetrievalStats, contiguous_shards, interleaved_shards, retrieve_many,
)
from pipeline.provenance import REPO, code_version
from pipeline.bitmap_histogram_knn import BitmapHistogramIndex

MODULE = 'experiments.class_distance_knn'
WORKLOAD = '2f85c844d26aded451ca139aa51d6386b63e4114f04bb9e19012cf19d7b7b0fc'
CERTIFICATE = 'b028b41cac74757b758209392d71f3ff3886b532678e6aab224b8afe10f7c426'
BUDGET = 512 * MIB


def verify_inputs(root):
    # Only discretized development bins; no fallback to raw captures or mutable self-attestation.
    if sha(root / 'workload.npz') != WORKLOAD or sha(root / 'verified.json') != CERTIFICATE:
        raise ValueError('expected the frozen development workload and transfer certificate')


def _read_prefix(archive, name, dest):
    """Read directly into selected C-order rows, not np.load(member)[:n] retaining the entire member."""
    with archive.open(name + '.npy') as stream:
        fmt = np.lib.format
        version = fmt.read_magic(stream)
        if version not in ((1, 0), (2, 0)):
            raise ValueError('unexpected staged array version')
        header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
        shape, fortran, dtype = header(stream)
        if (len(shape) != 2 or shape[0] < len(dest) or shape[1] != dest.shape[1] or fortran or dtype != dest.dtype):
            raise ValueError(f'invalid {name} prefix or staged layout')
        if dest.size:
            view = memoryview(dest).cast('B')
            for start in range(0, len(view), 65536):
                part = view[start:start + 65536]
                if stream.readinto(part) != len(part):
                    raise ValueError(f'incomplete {name}')


def load(root, rows, queries):
    if not 1 <= rows <= 30000 or not 1 <= queries <= 16000:
        raise ValueError('prefix exceeds the frozen development workload')
    with ZipFile(root / 'workload.npz') as archive:
        with archive.open('counts.npy') as f:
            counts = np.lib.format.read_array(f, allow_pickle=False)
        ref = np.empty((rows, len(counts)), '<i2')
        q = np.empty((queries, len(counts)), '<i2')
        split = rows - rows // 10
        _read_prefix(archive, 'benign', ref[:split])
        _read_prefix(archive, 'adware', ref[split:])
        _read_prefix(archive, 'queries', q)
    y = np.zeros(rows, np.uint8)
    y[split:] = 1
    return ref, y, q, counts


def digests(configs, results):
    return {f'{k}:{r}': hashlib.sha256(np.ascontiguousarray(a, dtype='<i8')).hexdigest()
            for (k, r), a in zip(configs, results)}


def check_digests(configs, got, certificate):
    keys = [f'{k}:{r}' for k, r in configs]
    if set(got) != set(keys) or any(key not in certificate or got[key] != certificate[key] for key in keys):
        raise ValueError('exact kNN answers differ from the unpacked certificate')


def oracle(ref, labels, q, configs):
    """Untimed child, direct feature comparisons and integer votes, independent of all production arms."""
    out = np.zeros((len(configs), len(q), 2), np.int64)
    for i, query in enumerate(q):
        valid = query >= 0
        if not valid.any():
            continue
        freq = np.zeros((len(query) + 1, 2), np.int64)
        for j in range(0, len(ref), 256):
            chunk = ref[j:j + 256]
            d = np.count_nonzero((chunk != query) & valid, axis=1)
            np.add.at(freq, (d, labels[j:j + len(chunk)]), 1)
        for a, (k, r) in enumerate(configs):
            for votes in freq[:max(0, r + 1)]:
                out[a, i] += votes
                if out[a, i].sum() >= k:
                    break
    return digests(configs, out)


def trial(job):
    """Only invoked inside a fresh, serial, single-numeric-thread child."""
    try:
        available = guard()
    except RuntimeError as error:
        return {'outcome': 'not_admitted', 'reason': str(error)}
    if any(os.environ.get(t) != '1' for t in THREADS):
        raise ValueError('worker thread limits not set before NumPy import')

    def exceeded(value):
        print(json.dumps({'outcome': 'over_budget', 'rss_at_stop_bytes': value}), flush=True)
        os._exit(3)  # only this child; the parent preserves the failure and stops the suite

    mem = Sampler(BUDGET, exceeded)
    mem.phase = 'load'
    with mem:
        root, cfg = Path(job['root']), job['configs']
        verify_inputs(root)
        ref, y, q, counts = load(root, job['rows'], job['queries'])
        if job['method'] == 'oracle':
            exact = oracle(ref, y, q, cfg)
            if peak_rss() > BUDGET:
                exceeded(peak_rss())
            return {'outcome': 'completed', 'digests': exact}
        record = {'available_at_admission_bytes': available, 'rss_after_load_bytes': rss(),
                  'unpacked_reference_input_bytes': ref.nbytes, 'query_input_bytes': q.nbytes,
                  'bin_schema_input_bytes': counts.nbytes, 'label_bytes': y.nbytes}
        mem.phase = 'pack'
        if job['trace']:
            tracemalloc.start()
        start = perf_counter_ns()
        bitmap = job['method'] in ('bitmap', 'bitmap-color')
        if bitmap:
            index = BitmapHistogramIndex(ref, y, counts, classes=2, color=job['method'] == 'bitmap-color')
        else:
            index = PackedMismatchScanner(ref, counts, **DEFAULT_BOUNDED)
        record['pack_ns'] = perf_counter_ns() - start
        if job['trace']:
            record['traced_pack_live_bytes'], record['traced_pack_peak_bytes'] = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        record['packed_layout_bytes'] = sum(a.nbytes for a in index.arrays().values())
        record['rss_after_pack_bytes'] = rss()
        del ref, counts
        record['rss_before_retrieval_bytes'] = rss()
        mem.phase = 'retrieval'
        stats = RetrievalStats()
        out = None
        if job['trace']:
            # Only diagnostic trials preallocate the returned array. Everything new (including the
            # first distance scratch allocation, Python heaps and wire buffers) is traced thereafter.
            out = np.empty((len(cfg), len(q), 2), np.int64)
            tracemalloc.start()
        start = perf_counter_ns()
        layout = contiguous_shards if job['partition'] == 'contiguous' else interleaved_shards
        parts = layout(index.rows, job['shards']) if job['shards'] else None
        method = 'histogram' if bitmap else job['method']
        result = retrieve_many(index, y, q, cfg, method=method, shards=parts, classes=2, stats=stats, out=out)
        record['retrieval_ns'] = perf_counter_ns() - start
        if job['trace']:
            record['traced_auxiliary_peak_bytes'] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        record.update(stats=asdict(stats), output_bytes=result.nbytes, retained_tile_bytes=index.scratch_bytes(),
                      timings_valid=not job['trace'], rss_after_retrieval_bytes=rss())
        mem.phase = 'check'
        record['digests'] = digests(cfg, result)
        record['neighbors'] = result.sum(axis=(1, 2)).tolist()
        # A short phase may fall between samples. The inherited sampler alone is not a hard OS cap.
        if peak_rss() > BUDGET:
            exceeded(peak_rss())
    for phase, endpoint in (('load', 'rss_after_load_bytes'), ('pack', 'rss_after_pack_bytes'),
                            ('retrieval', 'rss_before_retrieval_bytes'), ('retrieval', 'rss_after_retrieval_bytes')):
        mem.peak[phase] = max(mem.peak.get(phase, 0), record[endpoint])
    record.update(outcome='completed', sampled_peak_rss_bytes=mem.peak, os_process_peak_bytes=peak_rss())
    return record


def isolated(job):
    env = {**os.environ, **dict.fromkeys(THREADS, '1')}
    p = subprocess.run([sys.executable, '-m', MODULE, '--worker'], env=env,
                       input=json.dumps(job), text=True, stdout=subprocess.PIPE)
    if p.returncode not in (0, 3):
        raise subprocess.CalledProcessError(p.returncode, p.args)
    return json.loads(p.stdout)


def new_output(root, out):
    out = out.absolute()
    if out.resolve().is_relative_to(root.resolve()) or any(p.is_symlink() for p in (out, *out.parents)):
        raise ValueError('output must be separate from input, with no symlinked components')
    out.mkdir(exist_ok=False)


def run(root, out, *, sizes, queries, ks, radii, shards, repeats, mode, partition, trace, comparison=False):
    guard()
    if (not 1 <= queries <= 16000 or any(not 1 <= n <= 30000 for n in sizes) or repeats < 1
            or min(shards) < 0 or any(not 1 <= k <= 0xffffffff for k in ks)):
        raise ValueError('out-of-range workload or trial configuration')
    for axis in (sizes, ks, radii, shards):
        if len(set(axis)) != len(axis):
            raise ValueError('duplicate trial parameter')
    verify_inputs(root)
    new_output(root, out)
    cfg = list(itertools.product(ks, radii))
    groups = [[pair] for pair in cfg] if mode == 'single' else [cfg]
    files = []
    sources = ['pipeline/class_distance_knn.py', 'pipeline/flow_retrieval.py', 'pipeline/knn_wire.py',
               'experiments/class_distance_knn.py', 'experiments/brute_memory_benchmark.py',
               'experiments/benchmark_flow_retrieval.py', 'pipeline/bitmap_histogram_knn.py',
               'pipeline/bitmap_indexing.py', 'pipeline/optimized_bitmap_indexing.py',
               'pipeline/partition_refinement.py']
    save_json(out / 'plan.json', dict(workload=WORKLOAD, transfer_certificate=CERTIFICATE,
              root=str(root), code=code_version(), sources={s: sha(REPO/s) for s in sources},
              sizes=sizes, queries=queries, configurations=cfg, mode=mode, shards=shards, partition=partition, repeats=repeats,
              blocks=DEFAULT_BOUNDED, trace=trace, watchdog_bytes=BUDGET, thread_limits=dict.fromkeys(THREADS, '1'),
              comparison=comparison, python=sys.version, numpy=np.__version__, psutil=psutil.__version__, platform=platform.platform()))
    for rows in sizes:
        base = dict(root=str(root), rows=rows, queries=queries)
        cert = isolated(dict(base, method='oracle', configs=cfg))
        save_json(out / f'certificate-{rows}.json', cert)
        if cert['outcome'] != 'completed':
            raise RuntimeError('oracle not admitted or over budget; no timings accepted')
        for rep in range(repeats):
            methods = ('partition', 'histogram', 'bitmap', 'bitmap-color') if comparison else METHODS
            arms = methods[rep % len(methods):] + methods[:rep % len(methods)]
            for gi, configs in enumerate(groups):
                for s in shards:
                    for method in arms:
                        job = dict(base, method=method, configs=configs, shards=s, partition=partition, repeat=rep, trace=trace)
                        record = isolated(job)
                        name = f'{rows}-{gi}-{s}-{method}-{rep}.json'
                        if record['outcome'] == 'completed':
                            try:
                                check_digests(configs, record['digests'], cert['digests'])
                            except ValueError:
                                record.update(outcome='incorrect', timings_valid=False)
                        save_json(out / name, {**job, **record})
                        if record['outcome'] != 'completed':
                            raise RuntimeError(f'{name}: {record["outcome"]}; stopping suite')
                        files.append(name)
    save_json(out / 'summary.json', dict(all_match_unpacked_oracle=True, trials=files))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ['--worker']:
        print(json.dumps(trial(json.load(sys.stdin)), allow_nan=False), flush=True)
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path, help='new directory (existing non-symlinked parent)')
    p.add_argument('--mode', choices=('single', 'reuse'), default='single')
    p.add_argument('--sizes', type=int, nargs='+', default=[1000])
    p.add_argument('--queries', type=int, default=128)
    p.add_argument('--shards', type=int, nargs='+', default=[0], help='0 = direct; positive = serialized shard simulation')
    p.add_argument('--partition', choices=('contiguous', 'interleaved'), default='contiguous')
    p.add_argument('--k', dest='ks', type=int, nargs='+', default=[1, 10, 128, 1000])
    p.add_argument('--radius', dest='radii', type=int, nargs='+', default=[0, 5, 17, 57])
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--trace', action='store_true', help='separate auxiliary allocation diagnostics; timings invalid')
    p.add_argument('--comparison', action='store_true', help='compare packed partition/histogram and two bitmap histograms')
    run(**vars(p.parse_args(argv)))


if __name__ == '__main__':
    main()
