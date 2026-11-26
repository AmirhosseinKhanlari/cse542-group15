"""Memory investigation of packed, postings and exact bitmap flow retrieval indexes.

The `index-*` plans retain the original seven brute-force/postings arms. The `bitmap-*` plans add
ordinary and color-deduplicated packed uint64 bitmaps. All plans reuse the verified workload loader,
admission guard and timing protocol
of experiments/benchmark_flow_retrieval.py (and, for synthetic scaling, the copies and certificate of
experiments/retrieval_scaling.py). Every trial runs in a fresh single-thread process and records:

* process RSS after imports, after loading the workload, before/after build and before query;
* the **exact** peak RSS of the build phase and of the query phase on Linux (the kernel high-water
  mark VmHWM is reset through /proc/self/clear_refs before each phase), plus a 5 ms RSS sampler and the
  process-lifetime ru_maxrss on every platform;
* build time, 200-row window and single-row latency (p50/p95), throughput, resident layout bytes, and
  the score digest, which must equal the verified certificate.

Diagnostic trials (`--trace`, `--trim`) answer *why*: `--trace` reports tracemalloc's live/peak bytes per
phase (NumPy reports its data buffers to tracemalloc), and `--trim` returns freed heap memory to the OS
after the build (glibc malloc_trim, macOS malloc_zone_pressure_relief) before the query phase starts.
Their timings are not used. A watchdog stops a trial whose RSS exceeds --budget-mib (default 512 MiB).

    python -m experiments.brute_memory_benchmark synthesize ROOT          # only without the real workload
    python -m experiments.benchmark_flow_retrieval verify ROOT
    python -m experiments.retrieval_scaling verify ROOT --factors 1 2 4 8 --queries 2000   # scale plan
    python -m experiments.brute_memory_benchmark run ROOT OUT --plan main|chunks|batch|scale|diagnose
    python -m experiments.brute_memory_benchmark run ROOT OUT --plan index-light|index-main|index-diagnose|index-chunks
    python -m experiments.brute_memory_benchmark run ROOT OUT --plan bitmap-smoke|bitmap-light|bitmap-main|bitmap-diagnose|bitmap-chunks
    python -m experiments.brute_memory_benchmark summarize OUT

Every output directory must be new; nothing is overwritten.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
import tracemalloc

import numpy as np
import psutil

from experiments.benchmark_flow_retrieval import (
    INDIVIDUAL_QUERIES, SIZES, WINDOW, guard, load, peak_rss, percentiles, save_json, score_hash, sha, timed_score)
from pipeline.bitmap_indexing import BitmapIndex, ColorBitmapIndex
from pipeline.optimized_bitmap_indexing import OptimizedBitmapIndex, OptimizedColorBitmapIndex
from pipeline.bounded_indexing import BoundedInvertedIndex
from pipeline.flow_retrieval import BoundedBruteForce, BruteForce, InvertedIndex

MIB = 2**20
METHODS = ('brute', 'bounded', 'inverted', 'color', 'bounded-inverted', 'bounded-color-word',
           'bounded-color-direct', 'bitmap', 'bitmap-color', 'bitmap-opt', 'bitmap-color-opt')
BOUNDED_METHODS = ('bounded', 'bounded-inverted', 'bounded-color-word', 'bounded-color-direct')
BITMAP_METHODS = ('bitmap', 'bitmap-color', 'bitmap-opt', 'bitmap-color-opt')
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'NUMEXPR_NUM_THREADS')
DEFAULT_BOUNDED = dict(query_block=32, ref_chunk=2048, build_chunk=4096)
DEFAULT_INDEX = dict(build_chunk=4096)
DEFAULT_BITMAP = dict(build_chunk=4096, query_word_chunk=256)
SCALE_BASE = 30000


# ----------------------------------------------------------------------------- measurement helpers
def rss():
    return psutil.Process().memory_info().rss


def _status_kib(field):
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(field + ':'):
            return int(line.split()[1]) * 1024
    raise KeyError(field)


def exact_peaks_available():
    try:
        Path('/proc/self/clear_refs').write_text('5')
        _status_kib('VmHWM')
        return True
    except OSError:
        return False


def reset_peak():
    """Linux: reset the kernel RSS high-water mark to the current RSS (proc(5), clear_refs value 5)."""
    Path('/proc/self/clear_refs').write_text('5')


def release_free_heap():
    """Return freed allocator memory to the OS; returns what was called (glibc or macOS)."""
    if sys.platform.startswith('linux'):
        ctypes.CDLL('libc.so.6').malloc_trim(0)
        return 'malloc_trim(0)'
    if sys.platform == 'darwin':
        libc = ctypes.CDLL('/usr/lib/libSystem.B.dylib')
        libc.malloc_zone_pressure_relief.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.malloc_zone_pressure_relief(None, 0)
        return 'malloc_zone_pressure_relief(NULL, 0)'
    return None


class Sampler:
    """RSS every 5 ms, per phase; stops the process if RSS exceeds the budget."""
    def __init__(self, budget_bytes, on_exceed):
        self.phase, self.peak, self.budget, self.on_exceed = 'build', {}, budget_bytes, on_exceed
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        process = psutil.Process()
        while not self.done.is_set():
            value = process.memory_info().rss
            self.peak[self.phase] = max(self.peak.get(self.phase, 0), value)
            if value > self.budget:
                self.on_exceed(value)
            self.done.wait(.005)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()


# ----------------------------------------------------------------------------- workload
def synthesize(root, seed=542):
    """Shape-matched synthetic stand-in for the Git-ignored workload: same array names, dtypes and shapes.

    57 int16 features, 316 (feature, bin) tokens, no missing cells, 27,000 benign + 3,000 adware
    reference rows and 16,000 query appearances drawn with repetition. Rows come from a skewed
    latent-cluster model; 12 features copy others so some posting lists coincide (color classes).
    Not CIC-AndMal2017 traffic: brute-force memory does not depend on the values, but posting-list
    lengths (inverted/color work) only approximate the real workload. Never use for accuracy claims.
    """
    guard()
    rng = np.random.default_rng(seed)
    features, tokens, clusters, alpha, dominant = 57, 316, 24, 0.12, 16
    counts = rng.choice([2, 3, 4, 5, 6, 8, 10], features)
    copies = {int(j): int(rng.integers(10)) for j in rng.choice(np.arange(10, features), 12, replace=False)}
    for j, source in copies.items():
        counts[j] = counts[source]
    free = [f for f in range(features) if f not in copies and f not in copies.values()]
    while counts.sum() != tokens:
        j = rng.choice(free)
        step = 1 if counts.sum() < tokens else -1
        if 2 <= counts[j] + step <= 10:
            counts[j] += step
    probs = [[rng.dirichlet(np.full(c, alpha)) for c in counts] for _ in range(2 * clusters)]
    # Near-constant features (one bin dominant in every cluster) produce the long postings of the real data.
    for f in rng.choice(free, dominant, replace=False):
        top, share = rng.integers(counts[f]), rng.uniform(.85, .99)
        for k in range(2 * clusters):
            probs[k][f] = (1 - share) * probs[k][f] + share * (np.arange(counts[f]) == top)
    weights = 1 / (1 + np.arange(clusters)) ** 1.1

    def rows(n, offset, w):
        cl = rng.choice(clusters, n, p=w / w.sum()) + offset
        out = np.empty((n, features), np.int16)
        for f in range(features):
            cdf = np.cumsum([probs[k][f] for k in range(2 * clusters)], axis=1)[cl]
            out[:, f] = np.minimum((rng.random((n, 1)) > cdf).sum(axis=1), counts[f] - 1)
        for j, s in copies.items():
            out[:, j] = out[:, s]
        return out

    benign = rows(27000, 0, weights)
    adware = rows(3000, 0, rng.permutation(weights))
    pool = np.r_[rows(7000, 0, weights), rows(1000, clusters, weights)]   # half the clusters unseen
    queries = pool[rng.integers(0, len(pool), 16000)]
    counts = counts.astype(np.int64)
    root.mkdir(exist_ok=False)
    np.savez(root / 'workload.npz', benign=benign, adware=adware, queries=queries, counts=counts)
    k = 16000 // 10
    ref = np.r_[benign[:16000 - k], adware[:k]]
    lengths = np.array([np.count_nonzero(ref[:, f] == b) for f, c in enumerate(counts) for b in range(c)])
    sample = queries[:: 16000 // 400]
    agree = np.mean([(ref == q).sum(axis=1).mean() for q in sample])
    save_json(root / 'workload.json', {
        'sha256': sha(root / 'workload.npz'), 'synthetic': True, 'seed': seed,
        'generator': 'experiments.brute_memory_benchmark.synthesize',
        'note': 'shape-matched synthetic stand-in; not CIC-AndMal2017 traffic',
        'stats_at_16000_rows': {
            'tokens': int(tokens), 'nonempty_postings': int((lengths > 0).sum()),
            'posting_length_median_p90_max': [float(np.median(lengths[lengths > 0])),
                                              float(np.percentile(lengths[lengths > 0], 90)), int(lengths.max())],
            'mean_matching_features_per_query_row_pair': float(agree),
            'real_workload_for_comparison': {'nonempty_postings': 311, 'posting_length_median_p90_max': [1612, 7937, 15830],
                                             'mean_matching_features_per_query_row_pair': 6150898391 / 16000 / 16000}},
        'distinct_reference_rows_at_30000': int(len(np.unique(np.r_[benign, adware], axis=0)))})
    print(json.dumps(json.loads((root / 'workload.json').read_text())['stats_at_16000_rows'], indent=1))


def workload(root, rows, factor, queries):
    """Reference, queries and bin counts; factor > 1 tiles the 30,000-row prefix like retrieval_scaling."""
    if factor == 1:
        ref, q, counts = load(root, rows)
    else:
        if rows != SCALE_BASE:
            raise ValueError('synthetic scaling copies the 30,000-row reference only')
        ref, q, counts = load(root, SCALE_BASE)
        ref = np.tile(ref, (factor, 1))
    return ref, (q if queries is None else q[:queries]), counts


def expected_scores(root, rows, factor, queries, scores):
    """Check against the verified certificate (full queries) or the scaled certificate (prefixes)."""
    verified = json.loads((root / 'verified.json').read_text())
    if sha(root / 'workload.npz') != verified['workload_sha256']:
        raise ValueError('workload changed after verification')
    if factor == 1 and len(scores) == verified['queries']:
        return score_hash(scores) == verified['sizes'][str(rows)]['score_sha256'], 'verified.json'
    if factor == 1 and len(scores) < verified['queries']:
        ref, q, counts = workload(root, rows, factor, len(scores))
        oracle = BruteForce(ref, counts).score(q)
        return bool(np.array_equal(scores, oracle, equal_nan=True)), 'packed brute-force oracle (query prefix)'
    meta = json.loads((root / 'scaled_verified.json').read_text())
    if rows != SCALE_BASE or sha(root / 'scaled_scores.npy') != meta['scores_file_sha256'] \
            or meta['workload_sha256'] != verified['workload_sha256'] or len(scores) > meta['queries'] \
            or (factor > 1 and str(factor) not in meta['sizes']):
        raise ValueError('no certificate covers this trial; run retrieval_scaling verify first')
    expected = np.load(root / 'scaled_scores.npy')[:len(scores)]
    return bool(np.array_equal(scores, expected, equal_nan=True)), 'scaled_verified.json'


def make(method, ref, counts, config):
    if method == 'brute':
        return BruteForce(ref, counts)
    if method == 'bounded':
        return BoundedBruteForce(ref, counts, **{**DEFAULT_BOUNDED,
                                                 **{k: config[k] for k in DEFAULT_BOUNDED if k in config}})
    if method == 'inverted':
        return InvertedIndex(ref, counts, colors=False)
    if method == 'color':
        return InvertedIndex(ref, counts, colors=True)
    if method == 'bounded-inverted':
        return BoundedInvertedIndex(ref, counts, colors=False,
                                    build_chunk=config.get('build_chunk', DEFAULT_INDEX['build_chunk']))
    if method in ('bounded-color-word', 'bounded-color-direct'):
        return BoundedInvertedIndex(ref, counts, colors=True, strategy=method.rsplit('-', 1)[1],
                                    build_chunk=config.get('build_chunk', DEFAULT_INDEX['build_chunk']))
    if method == 'bitmap':
        options = {k: config[k] for k in DEFAULT_BITMAP if k in config}
        return BitmapIndex(ref, counts, **{**DEFAULT_BITMAP, **options})
    if method == 'bitmap-color':
        options = {k: config[k] for k in DEFAULT_BITMAP if k in config}
        return ColorBitmapIndex(ref, counts, **{**DEFAULT_BITMAP, **options})
    if method in ('bitmap-opt', 'bitmap-color-opt'):
        options = {k: config[k] for k in DEFAULT_BITMAP if k in config}
        cls = OptimizedColorBitmapIndex if method == 'bitmap-color-opt' else OptimizedBitmapIndex
        return cls(ref, counts, **{**DEFAULT_BITMAP, **options})
    raise ValueError(f'unknown method: {method}')


def _bitmap_density(bitmaps, rows):
    slots = int(bitmaps.shape[0]) * int(rows)
    if not slots:
        return 0.0
    population = sum(int(word).bit_count() for word in bitmaps.flat)
    return population / slots


# ----------------------------------------------------------------------------- one isolated trial
def trial(root, out, tag, method, rows, factor, queries, batch, config, trace, trim, budget_mib):
    record = {'tag': tag, 'method': method, 'reference_rows': rows * factor, 'base_rows': rows, 'factor': factor,
              'batch_rows': batch, 'config': _trial_config(method, config), 'trace': trace, 'trim': trim,
              'budget_mib': budget_mib, 'rss_after_imports_bytes': rss()}
    record['available_bytes_at_admission'] = guard()
    exact = exact_peaks_available()
    record['exact_phase_peaks'] = exact
    path = out / f'{tag}.json'

    def exceeded(value):
        record.update(outcome='over_budget', rss_at_stop_bytes=value, os_process_peak_rss_bytes=peak_rss())
        save_json(path, record)
        os._exit(3)

    ref, q, counts = workload(root, rows, factor, queries)
    record['queries'] = len(q)
    record['rss_after_load_bytes'] = rss()
    with Sampler(budget_mib * MIB, exceeded) as mem:
        if trace:
            tracemalloc.start()
        if exact:
            reset_peak()
        record['rss_before_build_bytes'] = rss()
        begin = time.perf_counter_ns()
        index = make(method, ref, counts, config)
        record['build_seconds'] = (time.perf_counter_ns() - begin) / 1e9
        record['rss_after_build_bytes'] = rss()
        if exact:
            record['build_peak_rss_bytes'] = _status_kib('VmHWM')
        if trace:
            current, top = tracemalloc.get_traced_memory()
            record.update(traced_build_peak_bytes=top, traced_after_build_bytes=current)
            tracemalloc.reset_peak()
        if trim:
            record['trim_call'] = release_free_heap()
            record['rss_after_trim_bytes'] = rss()
        mem.phase = 'query'
        if exact:
            reset_peak()
        record['rss_before_query_bytes'] = before = rss()
        index.score(q[:WINDOW])                  # fixed warm-up; the timed pass starts again at row zero
        scores, batches = timed_score(index, q, batch)
        sample = np.linspace(0, len(q) - 1, min(INDIVIDUAL_QUERIES, len(q)), dtype=int)
        single_scores, single = timed_score(index, q[sample], 1)
        record['rss_after_query_bytes'] = rss()
        if exact:
            record['query_peak_rss_bytes'] = peak = _status_kib('VmHWM')
            record['query_incremental_rss_bytes'] = peak - before
        if trace:
            current, top = tracemalloc.get_traced_memory()
            record.update(traced_query_peak_bytes=top, traced_after_query_bytes=current,
                          traced_query_incremental_bytes=top - record['traced_after_build_bytes'])
            tracemalloc.stop()
    np.testing.assert_array_equal(single_scores, scores[sample])
    equal, certificate = expected_scores(root, rows, factor, len(q), scores)
    if not equal:
        raise AssertionError(f'{tag}: scores differ from {certificate}')
    arrays = index.arrays()
    resident_bytes = sum(a.nbytes for a in arrays.values())
    record.update(outcome='completed', scores_equal_certificate=True, certificate=certificate,
                  score_sha256=score_hash(scores), resident_array_bytes=resident_bytes,
                  persistent_index_bytes=resident_bytes,
                  scratch_bytes=index.scratch_bytes() if method in BOUNDED_METHODS else None,
                  rss_sampled_by_phase_bytes=mem.peak, os_process_peak_rss_bytes=peak_rss(),
                  vocabulary_tokens=int(len(counts) and np.sum(counts)),
                  color_class_count=(int(index.color_count) if method in ('bitmap-color', 'bitmap-color-opt') else
                                     int(len(index.offsets) - 1) if method in ('color', 'bounded-color-word',
                                                                            'bounded-color-direct') else None),
                  bitmap_count=(int(index.bitmaps.shape[0]) if method in BITMAP_METHODS else None),
                  bitmap_posting_density=(_bitmap_density(index.bitmaps, index.rows)
                                          if method in BITMAP_METHODS else None),
                  construction_scratch_estimate_bytes=(index.construction_scratch_bytes()
                                                       if method in BITMAP_METHODS else None),
                  temporary_query_scratch_estimate_bytes=(index.query_scratch_bytes()
                                                          if method in BITMAP_METHODS else None),
                  window_latency_ms=percentiles(batches), single_query_latency_ms=percentiles(single),
                  query_seconds=sum(batches) / 1e9, queries_per_second=len(q) * 1e9 / sum(batches),
                  timings_valid=not trace)
    save_json(path, record)


# ----------------------------------------------------------------------------- plans
def _bounded(**kw):
    return {**DEFAULT_BOUNDED, **kw}


def _index(**kw):
    return {**DEFAULT_INDEX, **kw}


def _bitmap(**kw):
    return {**DEFAULT_BITMAP, **kw}


def _trial_config(method, config):
    if method == 'bounded':
        return {key: config[key] for key in ('query_block', 'ref_chunk', 'build_chunk')}
    if method in BOUNDED_METHODS:
        return {'build_chunk': config['build_chunk']}
    if method in BITMAP_METHODS:
        return {key: config[key] for key in ('build_chunk', 'query_word_chunk')}
    return None


def _label(method, config):
    if method == 'bounded':
        return f"bounded-b{config['query_block']}-c{config['ref_chunk']}-k{config['build_chunk']}"
    if method in BOUNDED_METHODS:
        return f"{method}-k{config['build_chunk']}"
    if method in BITMAP_METHODS:
        return f"{method}-k{config['build_chunk']}-w{config['query_word_chunk']}"
    return method


def plan(name, repeats):
    """(tag, method, rows, factor, queries, batch, config, trace, trim) for every trial, in run order."""
    jobs = []

    def add(r, arms, rows, factor=1, queries=None, batch=WINDOW, trace=False, trim=False, prefix=name):
        # Rotate arm order between repeats, as the original driver does.
        arms = arms[r % len(arms):] + arms[:r % len(arms)]
        for method, config in arms:
            tag = f'{prefix}_{rows * factor}_{_label(method, config)}_n{batch}_r{r}'
            jobs.append((tag, method, rows, factor, queries, batch, config, trace, trim))

    four = [('brute', None), ('bounded', _bounded()), ('inverted', None), ('color', None)]
    index_arms = four + [('bounded-inverted', _index()), ('bounded-color-word', _index()),
                         ('bounded-color-direct', _index())]
    for r in range(repeats):
        if name == 'main':
            for rows in SIZES:
                add(r, four, rows)
        elif name == 'chunks':
            arms = [('brute', None)] + [('bounded', _bounded(query_block=b, ref_chunk=c))
                                        for b in (8, 32, 128) for c in (256, 1024, 2048, 8192, 32768)]
            arms += [('bounded', _bounded(build_chunk=k)) for k in (512, 32768)]
            add(r, arms, 30000)
        elif name == 'batch':
            for batch in (1, 200, 2000, 16000):
                add(r, [('brute', None), ('bounded', _bounded())], 30000, batch=batch)
        elif name == 'scale':
            for factor in (1, 2, 4, 8):
                add(r, four, SCALE_BASE, factor=factor, queries=2000)
        elif name == 'diagnose':
            for rows in (4000, 16000, 30000):
                add(r, four, rows, trace=True, prefix='trace')
                add(r, four, rows, trim=True, prefix='trim')
        elif name == 'index-light':
            for rows in (4000, 16000):
                add(r, index_arms, rows)
        elif name == 'index-main':
            for rows in SIZES:
                add(r, index_arms, rows)
        elif name == 'index-diagnose':
            for rows in (4000, 16000, 30000):
                add(r, index_arms, rows, trace=True, prefix='index-trace')
                add(r, index_arms, rows, trim=True, prefix='index-trim')
        elif name == 'index-chunks':
            arms = [('inverted', None), ('color', None)]
            for build_chunk in (512, 4096, 32768):
                arms += [('bounded-inverted', _index(build_chunk=build_chunk)),
                         ('bounded-color-word', _index(build_chunk=build_chunk)),
                         ('bounded-color-direct', _index(build_chunk=build_chunk))]
            add(r, arms, 30000)
        elif name in ('bitmap-smoke', 'bitmap-smoke-trace'):
            add(r, index_arms + [('bitmap', _bitmap()), ('bitmap-color', _bitmap())],
                250, queries=128, batch=32, trace=(name == 'bitmap-smoke-trace'))
        elif name == 'bitmap-light':
            bitmap_arms = index_arms + [('bitmap', _bitmap()), ('bitmap-color', _bitmap())]
            for rows in (4000, 16000):
                add(r, bitmap_arms, rows)
        elif name in ('bitmap-opt-light', 'bitmap-opt-repeat', 'bitmap-opt-trace'):
            arms = [('bounded', _bounded()), ('bitmap', _bitmap()), ('bitmap-opt', _bitmap()),
                    ('bitmap-color', _bitmap()), ('bitmap-color-opt', _bitmap())]
            for rows in (4000, 16000, 30000):
                add(r, arms, rows, queries=2000 if name == 'bitmap-opt-repeat' else 512,
                    trace=(name == 'bitmap-opt-trace'))
        elif name == 'bitmap-main':
            bitmap_arms = index_arms + [('bitmap', _bitmap()), ('bitmap-color', _bitmap())]
            for rows in SIZES:
                add(r, bitmap_arms, rows)
        elif name == 'bitmap-diagnose':
            bitmap_arms = index_arms + [('bitmap', _bitmap()), ('bitmap-color', _bitmap())]
            for rows in (250, 4000, 16000, 30000):
                add(r, bitmap_arms, rows, trace=True, prefix='bitmap-trace')
        elif name == 'bitmap-chunks':
            arms = list(index_arms)
            for build_chunk in (512, 4096, 32768):
                for query_word_chunk in (64, 256, 1024):
                    config = _bitmap(build_chunk=build_chunk, query_word_chunk=query_word_chunk)
                    arms += [('bitmap', config), ('bitmap-color', config)]
            add(r, arms, 30000)
        else:
            raise ValueError(name)
    return jobs


def run(root, out, name, repeats, budget_mib):
    guard()
    if json.loads((root / 'verified.json').read_text())['workload_sha256'] != sha(root / 'workload.npz'):
        raise ValueError('verified inputs changed')
    out.mkdir(exist_ok=False)
    env = {**os.environ, **{k: '1' for k in THREADS}}
    records = []
    for i, (tag, method, rows, factor, queries, batch, config, trace, trim) in enumerate(plan(name, repeats)):
        cmd = [sys.executable, '-m', __spec__.name, 'trial', str(root), str(out), tag, method, str(rows),
               '--factor', str(factor), '--batch', str(batch), '--budget-mib', str(budget_mib)]
        if queries:
            cmd += ['--queries', str(queries)]
        if config:
            if 'query_block' in config:
                cmd += ['--query-block', str(config['query_block']), '--ref-chunk', str(config['ref_chunk'])]
            cmd += ['--build-chunk', str(config['build_chunk'])]
            if 'query_word_chunk' in config:
                cmd += ['--query-word-chunk', str(config['query_word_chunk'])]
        cmd += ['--trace'] * trace + ['--trim'] * trim
        result = subprocess.run(cmd, env=env)
        path = out / f'{tag}.json'
        if result.returncode not in (0, 3) or not path.exists():
            raise subprocess.CalledProcessError(result.returncode, cmd)
        records.append(json.loads(path.read_text()))
        print(f'[{i + 1}] {tag}: {records[-1]["outcome"]}', flush=True)
    environment = {'platform': platform.platform(), 'python': platform.python_version(), 'numpy': np.__version__,
                   'psutil': psutil.__version__, 'libc': platform.libc_ver(), 'cpus': os.cpu_count(),
                   'memory_bytes': psutil.virtual_memory().total, 'processor': platform.processor(),
                   'single_numeric_thread': True}
    thp = Path('/sys/kernel/mm/transparent_hugepage/enabled')
    if thp.exists():
        environment['transparent_hugepage'] = thp.read_text().strip()
    workload_meta = json.loads((root / 'workload.json').read_text())
    save_json(out / 'summary.json', {'plan': name, 'repeats': repeats, 'budget_mib': budget_mib, 'trials': records,
                                     'workload_sha256': workload_meta['sha256'],
                                     'synthetic_workload': bool(workload_meta.get('synthetic')),
                                     'verified_sha256': sha(root / 'verified.json'), 'environment': environment})
    summarize(out)


# ----------------------------------------------------------------------------- summary
def summarize(out):
    data = json.loads((out / 'summary.json').read_text())
    groups = {}
    for t in data['trials']:
        key = (t['reference_rows'], t['tag'].split('_')[2], t['batch_rows'], t['trace'], t['trim'])
        groups.setdefault(key, []).append(t)
    mib = lambda v: f'{v / MIB:.1f}' if v is not None else '—'  # noqa: E731
    med = lambda ts, f: float(np.median([f(t) for t in ts]))  # noqa: E731
    rows = ['| Rows | Arm | Batch | n | Build ms | Resident B | RSS before query MiB | Build peak MiB | Query peak MiB '
            '| Query incr. MiB | OS peak MiB | q/s | 1-row p50/p95 ms | 200-row p50/p95 ms | Exact |',
            '|' + '---:|' * 3 + '---:|' * 12]
    for (n, arm, batch, trace, trim), ts in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        done = [t for t in ts if t['outcome'] == 'completed']
        if not done:
            rows.append(f'| {n:,} | {arm} | {batch} | {len(ts)} | over budget ({ts[0]["budget_mib"]} MiB) |' + ' |' * 10)
            continue
        get = lambda k: med(done, lambda t: t.get(k) or 0)  # noqa: E731
        exact = all(t['exact_phase_peaks'] for t in done)
        flag = ' (trace)' if trace else ' (trim)' if trim else ''
        lat = lambda k: '/'.join(f"{med(done, lambda t: t[k][p]):.3f}" for p in ('p50', 'p95'))  # noqa: E731
        rows.append(f"| {n:,} | {arm}{flag} | {batch} | {len(done)} | {get('build_seconds') * 1e3:.2f} "
                    f"| {int(get('resident_array_bytes')):,} | {mib(get('rss_before_query_bytes'))} "
                    f"| {mib(get('build_peak_rss_bytes')) if exact else '—'} "
                    f"| {mib(get('query_peak_rss_bytes')) if exact else mib(med(done, lambda t: t['rss_sampled_by_phase_bytes'].get('query', 0)))} "
                    f"| {mib(get('query_incremental_rss_bytes')) if exact else '—'} | {mib(get('os_process_peak_rss_bytes'))} "
                    f"| {get('queries_per_second'):,.0f} | {lat('single_query_latency_ms')} | {lat('window_latency_ms')} "
                    f"| {'yes' if all(t['scores_equal_certificate'] for t in done) else 'NO'} |")
    bitmap_trials = [t for t in data['trials'] if t['method'] in BITMAP_METHODS and t['outcome'] == 'completed']
    if bitmap_trials:
        rows += ['', '| Rows | Arm | Vocabulary | Color classes | Bitmap count | Posting density | Persistent B '
                 '| Build scratch estimate B | Query scratch estimate B | Traced query increment MiB |',
                 '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for (n, arm, batch, trace, trim), ts in sorted(groups.items()):
            selected = [t for t in ts if t['method'] in BITMAP_METHODS and t['outcome'] == 'completed']
            for t in selected:
                rows.append(f"| {n:,} | {t['tag'].split('_')[2]} | {t['vocabulary_tokens']:,} "
                            f"| {t['color_class_count'] if t['color_class_count'] is not None else '—'} "
                            f"| {t['bitmap_count']:,} | {t['bitmap_posting_density']:.4f} "
                            f"| {t['persistent_index_bytes']:,} | {t['construction_scratch_estimate_bytes']:,} "
                            f"| {t['temporary_query_scratch_estimate_bytes']:,} "
                            f"| {mib(t.get('traced_query_incremental_bytes')) if t.get('traced_query_incremental_bytes') is not None else '—'} |")
    if any(t['trace'] for t in data['trials']):
        rows += ['', '| Rows | Arm | tracemalloc build peak MiB | live after build MiB | query peak above build MiB |',
                 '|---:|---|---:|---:|---:|']
        for (n, arm, batch, trace, trim), ts in sorted(groups.items()):
            if trace:
                rows.append(f"| {n:,} | {arm} | {mib(med(ts, lambda t: t['traced_build_peak_bytes']))} "
                            f"| {mib(med(ts, lambda t: t['traced_after_build_bytes']))} "
                            f"| {mib(med(ts, lambda t: t['traced_query_incremental_bytes']))} |")
    if any(t['trim'] for t in data['trials']):
        rows += ['', '| Rows | Arm | RSS after build MiB | after trim MiB | query peak MiB | query incr. MiB |',
                 '|---:|---|---:|---:|---:|---:|']
        for (n, arm, batch, trace, trim), ts in sorted(groups.items()):
            if trim:
                rows.append(f"| {n:,} | {arm} | {mib(med(ts, lambda t: t['rss_after_build_bytes']))} "
                            f"| {mib(med(ts, lambda t: t['rss_after_trim_bytes']))} "
                            f"| {mib(med(ts, lambda t: t.get('query_peak_rss_bytes') or 0))} "
                            f"| {mib(med(ts, lambda t: t.get('query_incremental_rss_bytes') or 0))} |")
    head = (f"Plan `{data['plan']}`, {data['repeats']} repeat(s), medians over repeats; "
            f"{'SYNTHETIC shape-matched workload' if data['synthetic_workload'] else 'verified real workload'}; "
            f"{data['environment']['platform']}, Python {data['environment']['python']}, NumPy {data['environment']['numpy']}.")
    text = head + '\n\n' + '\n'.join(rows) + '\n'
    (out / 'summary.md').write_text(text)
    print(text)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('synthesize')
    c.add_argument('root', type=Path)
    c.add_argument('--seed', type=int, default=542)
    c = sub.add_parser('run')
    c.add_argument('root', type=Path)
    c.add_argument('out', type=Path)
    c.add_argument('--plan', choices=['main', 'chunks', 'batch', 'scale', 'diagnose', 'index-light',
                                      'index-main', 'index-diagnose', 'index-chunks', 'bitmap-smoke',
                                      'bitmap-smoke-trace', 'bitmap-light', 'bitmap-opt-light', 'bitmap-opt-repeat',
                                      'bitmap-opt-trace',
                                      'bitmap-main', 'bitmap-diagnose',
                                      'bitmap-chunks'],
                   required=True)
    c.add_argument('--repeats', type=int, default=3)
    c.add_argument('--budget-mib', type=int, default=512)
    c = sub.add_parser('summarize')
    c.add_argument('out', type=Path)
    c = sub.add_parser('trial')
    c.add_argument('root', type=Path)
    c.add_argument('out', type=Path)
    c.add_argument('tag')
    c.add_argument('method', choices=METHODS)
    c.add_argument('rows', type=int, choices=SIZES)
    c.add_argument('--factor', type=int, default=1)
    c.add_argument('--queries', type=int)
    c.add_argument('--batch', type=int, default=WINDOW)
    c.add_argument('--query-block', type=int, default=DEFAULT_BOUNDED['query_block'])
    c.add_argument('--ref-chunk', type=int, default=DEFAULT_BOUNDED['ref_chunk'])
    c.add_argument('--build-chunk', type=int, default=DEFAULT_BOUNDED['build_chunk'])
    c.add_argument('--query-word-chunk', type=int, default=DEFAULT_BITMAP['query_word_chunk'])
    c.add_argument('--trace', action='store_true')
    c.add_argument('--trim', action='store_true')
    c.add_argument('--budget-mib', type=int, default=512)
    a = p.parse_args()
    if a.command == 'synthesize':
        synthesize(a.root, a.seed)
    elif a.command == 'run':
        run(a.root, a.out, a.plan, a.repeats, a.budget_mib)
    elif a.command == 'summarize':
        summarize(a.out)
    else:
        config = dict(query_block=a.query_block, ref_chunk=a.ref_chunk, build_chunk=a.build_chunk,
                      query_word_chunk=a.query_word_chunk)
        trial(a.root, a.out, a.tag, a.method, a.rows, a.factor, a.queries, a.batch, config, a.trace, a.trim,
              a.budget_mib)
