"""FAISS kNN arms in the native benchmark's trial format, against the same certified stage and oracle.

    python -m experiments.faiss_knn_bench run STAGE OUT [--repeats 3] [--arms binary:knn-range,...]
                                              [--rust-binary rust/flow_index/target/release/native_bench]
    python -m experiments.faiss_knn_bench worker ENCODING STRATEGY STAGE SIZE CONFIGS OUTFILE
    python -m experiments.faiss_knn_bench summary OUT [--rust RUST_TRIALS_DIR ...]

STAGE comes from `python -m experiments.rust_native_stage` (certified 4K/16K/30K inputs, labels and the
independent vote oracle for the first 2,000 queries). `run` mirrors `experiments.rust_matched_trials`:
the same sizes, configuration groups ((1,5), (1000,57), all six), rotated arm order, one fresh worker
process per trial under the same 512 MiB sampled RSS watchdog, and every output compared with the
oracle on every vote cell before the record is kept. OUT must not exist.

The worker mirrors `native_bench worker knn`: load, build (one-hot encoding + FAISS `add` + labels),
one untimed 200-query warmup window, 200-query windows over all queries, then 256 evenly spaced single
queries that must equal their window answers. Every timed call is end to end: query validation and
encoding, FAISS calls, class aggregation and vote extraction. It prints the same `key value` lines
(`window_*`, `single_*`, `build_ns`, `persistent_bytes`, `os_peak_bytes`, ...) plus FAISS-specific
timings. FAISS and BLAS run single-threaded, like the Rust arms.

`--rust-binary` adds the four native arms (`native_bench worker knn METHOD ...`, invoked exactly as
`rust_matched_trials` does) to the same rotation, so FAISS and Rust trials alternate under the same host
conditions; their records are unchanged native records with `backend rust`. Existing baselines are not
read or written.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time

import numpy as np
import psutil

from experiments.benchmark_flow_retrieval import guard, sha
from experiments.rust_matched_trials import GROUPS
from experiments.rust_native_stage import GRID

ARMS = ('binary:knn-range', 'binary:range', 'flat-ip:knn-range', 'flat-ip:range')
RUST_ARMS = ('rust:partition', 'rust:histogram', 'rust:bitmap-histogram', 'rust:color-bitmap-histogram')
SIZES = (4000, 16000, 30000)
BUDGET = 512 * 2**20
THREAD_ENV = {name: '1' for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                                     'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}


def single_positions(n):
    """The 256 evenly spaced individual queries of the native harness."""
    k = min(256, n)
    return [i * (n - 1) // (k - 1) if k > 1 else 0 for i in range(k)]


def percentiles(ns):
    ms = np.asarray(ns, dtype=float) / 1e6
    return {q: f'{np.percentile(ms, p):.6f}' for q, p in (('p50', 50), ('p95', 95), ('p99', 99))}


def peak_bytes():
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage if sys.platform == 'darwin' else usage * 1024  # macOS bytes, Linux KiB


def worker(encoding, strategy, stage, size, configs, out):
    from pipeline.faiss_knn import FaissKnnIndex, FaissStats, load_faiss
    faiss = load_faiss()
    m = {'allocation_tracking_enabled': 'false', 'backend': 'faiss', 'faiss_version': faiss.__version__,
         'numpy_version': np.__version__, 'python_version': platform.python_version(),
         'encoding': encoding, 'strategy': strategy}
    stage = Path(stage)
    file = lambda name: stage / f'{size}_{name}.npy'  # noqa: E731
    ref, counts, labels = np.load(file('reference')), np.load(file('counts')), np.load(file('labels'))
    queries = np.load(file('knn_queries'))
    cfg = [tuple(map(int, c.split(':'))) for c in configs.split('/')]
    proc = psutil.Process()
    m['rss_after_load_bytes'] = proc.memory_info().rss
    started = time.perf_counter_ns()
    index = FaissKnnIndex(ref, counts, labels, 2, encoding, strategy, threads=1)
    m['build_ns'] = time.perf_counter_ns() - started
    m['faiss_threads'] = faiss.omp_get_max_threads()
    m['persistent_bytes'] = index.persistent_bytes()
    m['code_dim'] = index.dim
    m['rss_after_build_bytes'] = proc.memory_info().rss
    nq = len(queries)
    votes = np.zeros((len(cfg), nq, 2), np.int64)
    index.retrieve_many(queries[:200], cfg)  # untimed warmup
    stats, window_ns, single_ns = FaissStats(), [], []
    for start in range(0, nq, 200):
        block = queries[start:start + 200]
        t = time.perf_counter_ns()
        got = index.retrieve_many(block, cfg, stats)
        window_ns.append(time.perf_counter_ns() - t)
        votes[:, start:start + len(block)] = got
    ok = True
    for pos in single_positions(nq):
        t = time.perf_counter_ns()
        got = index.retrieve_many(queries[pos:pos + 1], cfg)
        single_ns.append(time.perf_counter_ns() - t)
        ok &= bool((got[:, 0] == votes[:, pos]).all())
    if not ok:
        raise AssertionError('a single-query answer differs from its window answer')
    m['rss_after_query_bytes'] = proc.memory_info().rss
    m.update(query_encode_ns=stats.encode_ns, knn_search_ns=stats.knn_ns, range_search_ns=stats.range_ns,
             range_calls=stats.range_calls, range_results=stats.range_results,
             distance_ns=stats.encode_ns + stats.knn_ns + stats.range_ns,
             aggregation_ns=stats.aggregation_ns, extraction_ns=stats.extraction_ns,
             encode_ns=0, decode_ns=0, merge_ns=0, wire_bytes=0, messages=0, largest_message_bytes=0,
             queries=nq, configurations=len(cfg))
    for prefix, ns, rows in (('window', window_ns, 200), ('single', single_ns, 1)):
        m[f'{prefix}_calls'], m[f'{prefix}_rows'], m[f'{prefix}_total_ns'] = len(ns), rows, sum(ns)
        m.update({f'{prefix}_{q}_ms': v for q, v in percentiles(ns).items()})
    m['os_peak_bytes'] = peak_bytes()
    m['outcome'] = 'completed'
    np.save(out, votes)
    for k, v in m.items():
        print(k, v, flush=True)


def admitted(wait_seconds):
    """The unchanged admission guard; with a wait, poll it instead of failing while memory is short."""
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            return guard()
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(5)


def run(stage, out, repeats, arms, rust_binary=None, admission_wait=0):
    admitted(admission_wait)
    stage, out = Path(stage), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((stage / 'stage.json').read_text())
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    env = dict(os.environ, **THREAD_ENV)
    env.pop('CSE542_ALLOW_FINAL_TEST', None)
    rust_env = dict(env, FLOW_BENCH_BUDGET_BYTES=str(BUDGET))
    if rust_binary is not None:
        arms = tuple(arms) + RUST_ARMS
    host = {'platform': platform.platform(), 'machine': platform.machine(), 'processor': platform.processor(),
            'python': sys.version, 'arms': list(arms), 'repeats': repeats, 'thread_env': THREAD_ENV,
            'rust_binary': None if rust_binary is None else str(rust_binary), 'admission_wait_s': admission_wait,
            'rust_binary_sha256': None if rust_binary is None else sha(rust_binary)}
    (out / 'environment.json').write_text(json.dumps(host, indent=2) + '\n')
    records = []
    for repeat in range(repeats):
        for size in SIZES:
            oracle = np.load(stage / f'{size}_knn_votes.npy')
            for group in GROUPS:
                configs = '/'.join(f'{GRID[i][0]}:{GRID[i][1]}' for i in group)
                for arm in arms[repeat % len(arms):] + arms[:repeat % len(arms)]:
                    admitted(admission_wait)
                    kind, rest = arm.split(':')
                    method = rest if kind == 'rust' else f'faiss-{kind}-{rest}'
                    tag = f'{size}_{method}_{"-".join(map(str, group))}_{repeat}'
                    output = out / f'{tag}.npy'
                    if kind == 'rust':
                        args = [str(rust_binary), 'worker', 'knn', rest, str(stage), str(size), configs, '0',
                                str(output)]
                    else:
                        args = [sys.executable, '-m', 'experiments.faiss_knn_bench', 'worker', kind, rest,
                                str(stage), str(size), configs, str(output)]
                    with (out / f'{tag}.txt').open('w') as f:
                        child = subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT,
                                                 env=rust_env if kind == 'rust' else env)
                        proc = psutil.Process(child.pid)
                        while child.poll() is None:
                            try:
                                if proc.memory_info().rss > BUDGET:
                                    child.terminate()
                                    child.wait()
                                    raise RuntimeError(f'{tag} exceeded RSS watchdog')
                            except psutil.NoSuchProcess:
                                break
                            time.sleep(.05)
                        if child.wait() != 0:
                            raise RuntimeError(f'{tag} failed; see {out / f"{tag}.txt"}')
                    np.testing.assert_array_equal(np.load(output), oracle[list(group)])
                    record = {'tag': tag, 'size': size, 'method': method, 'configs': configs,
                              'repeat': repeat, 'shards': 0, 'verified': True,
                              'backend': 'rust' if kind == 'rust' else 'faiss'}
                    for line in (out / f'{tag}.txt').read_text().splitlines():
                        if ' ' in line:
                            k, v = line.split(' ', 1)
                            record[k] = v
                    records.append(record)
                    (out / 'trials.json').write_text(json.dumps(records, indent=2) + '\n')
                    print(tag, 'verified', flush=True)
    return records


# ----------------------------------------------------------------------------------------- summary

LABELS = {'partition': 'Rust A partition', 'histogram': 'Rust B histogram', 'bitmap-histogram': 'Rust C bitmap',
          'color-bitmap-histogram': 'Rust D color bitmap'}
GROUP_NAMES = {'1:5': 'tight (1,5)', '1000:57': 'broad (1000,57)', '/'.join(f'{k}:{r}' for k, r in GRID): 'grid'}


def rate(record):
    return int(record['window_calls']) * int(record['window_rows']) / (int(record['window_total_ns']) / 1e9)


def load_trials(path):
    return json.loads((Path(path) / 'trials.json').read_text())


def same_votes(faiss_dir, rust_dirs, faiss_trials):
    """Byte-compare every FAISS vote file with every Rust vote file of the same size and configuration."""
    compared = 0
    for rust_dir in rust_dirs:
        for rec in load_trials(rust_dir):
            if rec.get('backend', 'rust') != 'rust':
                continue
            theirs = Path(rust_dir) / f'{rec["tag"]}.npy'
            if not theirs.exists():
                continue
            reference = np.load(theirs)
            for mine in faiss_trials:
                if (mine['size'], mine['configs']) == (rec['size'], rec['configs']):
                    np.testing.assert_array_equal(np.load(Path(faiss_dir) / f'{mine["tag"]}.npy'), reference)
                    compared += 1
    return compared


def summary(out, rust_dirs):
    everything = load_trials(out)
    trials = [r for r in everything if r.get('backend') == 'faiss']
    rust_dirs = [Path(out)] * any(r.get('backend') == 'rust' for r in everything) + list(rust_dirs)
    rust = [r for d in rust_dirs for r in load_trials(d) if r.get('backend', 'rust') == 'rust']
    if not all(r.get('verified') for r in trials + rust):
        raise AssertionError('unverified trial in summary input')
    compared = same_votes(out, rust_dirs, trials)
    methods = sorted({r['method'] for r in trials})
    rust_methods = [m for m in LABELS if any(r['method'] == m for r in rust)]
    columns = [(m, LABELS[m]) for m in rust_methods] + [(m, m) for m in methods]
    everything = rust + trials

    def cell(size, configs, method, key=rate, fmt='{:,.0f}'):
        values = [key(r) for r in everything if (r['size'], r['configs'], r['method']) == (size, configs, method)]
        if not values:
            return '-'
        if len(values) == 1:
            return fmt.format(values[0])
        return f'{fmt.format(statistics.median(values))} ({fmt.format(min(values))}-{fmt.format(max(values))})'

    lines = [f'# FAISS kNN local evaluation: `{Path(out).name}`', '',
             f'{len(trials)} FAISS trials, every vote cell equal to the staged oracle'
             f'{f"; {len(rust)} Rust trials, also equal to the oracle" if rust else ""}.'
             f' FAISS vote files byte-compared with Rust vote files: {compared}.', '',
             '## Throughput, queries/s (median of repeats, min-max)', '',
             '| N | Configuration | ' + ' | '.join(c for _, c in columns) + ' |',
             '|---:|---|' + '---:|' * len(columns)]
    for size in SIZES:
        for configs, name in GROUP_NAMES.items():
            lines.append(f'| {size:,} | {name} | ' + ' | '.join(cell(size, configs, m) for m, _ in columns) + ' |')
    lines += ['', '## Single-query p50 ms (median of repeats)', '',
              '| N | Configuration | ' + ' | '.join(c for _, c in columns) + ' |',
              '|---:|---|' + '---:|' * len(columns)]
    for size in SIZES:
        for configs, name in GROUP_NAMES.items():
            lines.append(f'| {size:,} | {name} | ' + ' | '.join(
                cell(size, configs, m, lambda r: float(r['single_p50_ms']), '{:.3f}') for m, _ in columns) + ' |')
    grid = '/'.join(f'{k}:{r}' for k, r in GRID)
    lines += ['', '## Build (grid trials) and logical persistent bytes', '',
              '| N | ' + ' | '.join(c for _, c in columns) + ' |', '|---:|' + '---:|' * len(columns)]
    for size in SIZES:
        row = []
        for m, _ in columns:
            build = cell(size, grid, m, lambda r: int(r['build_ns']) / 1e6, '{:.2f}')
            nbytes = cell(size, grid, m, lambda r: int(r['persistent_bytes']), '{:,.0f}')
            row.append(f'{build.split(" ")[0]} ms / {nbytes.split(" ")[0]} B')
        lines.append(f'| {size:,} | ' + ' | '.join(row) + ' |')
    lines += ['', '## FAISS time split, 30,000 positions (median ms per 2,000 queries)', '',
              '| Arm | Configuration | encode | kNN search | range search | aggregation | extraction | '
              'range calls | rows returned | peak RSS MiB |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in methods:
        for configs, name in GROUP_NAMES.items():
            rs = [r for r in trials if (r['size'], r['configs'], r['method']) == (30000, configs, m)]
            if not rs:
                continue
            med = lambda k: statistics.median(int(r[k]) for r in rs)  # noqa: E731
            lines.append(f'| {m} | {name} | ' + ' | '.join(
                f'{med(k) / 1e6:.1f}' for k in ('query_encode_ns', 'knn_search_ns', 'range_search_ns',
                                                 'aggregation_ns', 'extraction_ns'))
                + f' | {med("range_calls"):,.0f} | {med("range_results"):,.0f} | {med("os_peak_bytes") / 2**20:.0f} |')
    text = '\n'.join(lines) + '\n'
    (Path(out) / 'summary.md').write_text(text)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('stage', type=Path)
    r.add_argument('out', type=Path)
    r.add_argument('--repeats', type=int, default=3)
    r.add_argument('--arms', default=','.join(ARMS))
    r.add_argument('--rust-binary', type=Path, help='also run the four native arms in the same rotation')
    r.add_argument('--admission-wait', type=float, default=0,
                   help='seconds to wait for the 4.50 GiB admission guard before a trial (default: fail at once)')
    w = sub.add_parser('worker')
    for name in ('encoding', 'strategy', 'stage', 'size', 'configs', 'out'):
        w.add_argument(name)
    s = sub.add_parser('summary')
    s.add_argument('out', type=Path)
    s.add_argument('--rust', type=Path, nargs='*', default=[])
    a = p.parse_args()
    if a.command == 'worker':
        worker(a.encoding, a.strategy, a.stage, int(a.size), a.configs, a.out)
    elif a.command == 'run':
        arms = tuple(a.arms.split(','))
        if a.repeats < 1 or any(x not in ARMS for x in arms):
            p.error(f'repeats must be positive; arms from {",".join(ARMS)}')
        run(a.stage, a.out, a.repeats, arms, a.rust_binary, a.admission_wait)
    else:
        summary(a.out, a.rust)


if __name__ == '__main__':
    main()
