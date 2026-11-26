"""EC2 retrieval: the representative subset, fixed memory budgets and synthetic scaling (handoff 2-3).

Reuses the verified workload, the implementations of pipeline/flow_retrieval.py (the original three plus
BoundedBruteForce, the memory-bounded packed brute force) and the trial machinery of
experiments/benchmark_flow_retrieval.py unchanged. `verify`, `benchmark` and `budget` cover all four arms;
`subset` runs the existing three-method `trial` command. Adds:

* **Synthetic systems scaling.** The 30,000-row verified reference is replicated K times as named copies
  with unique row positions (np.tile): each copy keeps its feature bins, existing duplicate source rows stay
  separate rows, nothing is deduplicated. Because every copy is identical, the exact maximum-agreement
  score of every query is unchanged, which gives an independent check on top of the three-way equality.
  This is a synthetic systems workload, never more independent traffic or applications.
* **Fixed memory budgets.** Each trial can run in a child process with a hard memory limit: a cgroup
  (systemd-run MemoryMax, swap off) on Linux hosts that allow it, or RLIMIT_AS otherwise. A trial that is
  killed or raises MemoryError is recorded as over budget; nothing is retried with more memory.

    python -m experiments.retrieval_scaling subset ROOT OUT --sender-certificate SENDER/verified.json
    python -m experiments.retrieval_scaling verify ROOT [--factors 1 2 4 8 16 32] [--queries 2000]
    python -m experiments.retrieval_scaling benchmark ROOT OUT [--factors ...] [--queries 2000] [--repeats 3]
    python -m experiments.retrieval_scaling budget ROOT OUT --budgets-mib 256 512 1024 2048 \
        [--factors ...] [--queries 200] [--enforce cgroup|rlimit]

ROOT is a workload directory that already passed `benchmark_flow_retrieval verify` (verified.json).
`subset` first requires the receiving certificate to equal the sender's (workload and per-size score digests,
work counts), then runs the existing `benchmark_flow_retrieval trial` for 1,000 and 30,000 rows x 3 methods x
3 repeats in the handoff's rotated order, validates all 18 JSON/NPZ pairs and writes OUT/summary.json.
`verify` writes ROOT/scaled_verified.json and must pass before `benchmark` or `budget` time anything.
Every output directory must be new; nothing is overwritten.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import time

import numpy as np
import psutil

from experiments.benchmark_flow_retrieval import (
    WINDOW, INDIVIDUAL_QUERIES, RssSampler, build as _build, guard, load, peak_rss, percentiles, save_json,
    score_hash, sha, timed_score)
from pipeline.flow_retrieval import BoundedBruteForce, BruteForce, Work

# The three original arms plus the memory-bounded packed brute force (pipeline/flow_retrieval.py,
# docs/developer/bounded-brute-force.md) with its default block sizes.
METHODS = ('brute', 'bounded', 'inverted', 'color')

BASE = 30000                       # the largest verified real reference prefix
FACTORS = (1, 2, 4, 8, 16, 32)
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'NUMEXPR_NUM_THREADS')


def build(method, ref, counts):
    return BoundedBruteForce(ref, counts) if method == 'bounded' else _build(method, ref, counts)


def scaled(root, factor, queries):
    """(reference of BASE x factor rows, the first `queries` archived queries, bin counts)."""
    ref, q, counts = load(root, BASE)
    if factor * len(ref) >= np.iinfo(np.uint32).max // ref.shape[1]:
        raise ValueError('scaled reference exceeds uint32 posting capacity')
    return np.tile(ref, (factor, 1)), q[:queries], counts


def verify(root, factors, queries):
    guard()
    verified = json.loads((root / 'verified.json').read_text())
    if sha(root / 'workload.npz') != verified['workload_sha256']:
        raise ValueError('workload changed after verification')
    out = root / 'scaled_verified.json'
    if out.exists():
        raise FileExistsError(out)
    base_ref, q, counts = scaled(root, 1, queries)
    base_scores = BruteForce(base_ref, counts).score(q)
    sizes = {}
    for k in factors:
        ref, q, counts = scaled(root, k, queries)
        brute = BruteForce(ref, counts).score(q)
        np.testing.assert_array_equal(brute, base_scores)        # copies cannot change a maximum
        sizes[str(k)] = {'reference_rows': len(ref), 'score_sha256': score_hash(brute)}
        for method in ('inverted', 'color'):
            work = Work()
            np.testing.assert_array_equal(build(method, ref, counts).score(q, work), brute)
            sizes[str(k)][method] = asdict(work)
        np.testing.assert_array_equal(build('bounded', ref, counts).score(q), brute)
        print(f'verified x{k}: {len(ref):,} reference rows x {len(q):,} queries', flush=True)
    # Every scaled reference has exactly these scores; trials compare against them (any query prefix).
    with (root / 'scaled_scores.npy').open('xb') as f:
        np.save(f, base_scores)
    save_json(out, {'workload_sha256': verified['workload_sha256'], 'base_rows': BASE, 'queries': len(q),
                    'base_score_sha256': score_hash(base_scores),
                    'scores_file_sha256': sha(root / 'scaled_scores.npy'), 'sizes': sizes})


def cgroup_memory():
    """Effective cgroup v2 limits of this process: memory.max, memory.swap.max and memory.peak, if readable."""
    try:
        rel = Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1]
    except (OSError, IndexError):
        return {}
    base = Path('/sys/fs/cgroup') / rel.lstrip('/')
    info = {'cgroup': rel}
    for name in ('memory.max', 'memory.swap.max', 'memory.peak'):
        try:
            value = (base / name).read_text().strip()
            info[name] = value if value == 'max' else int(value)
        except (OSError, ValueError):
            pass
    return info


def subset(root, out, sender_certificate):
    """Handoff section 2: compare certificates, run the 18 existing trials, validate and aggregate them."""
    from experiments.benchmark_flow_retrieval import SIZES  # noqa: F401  (the runner's accepted sizes)
    mine = json.loads((root / 'verified.json').read_text())
    theirs = json.loads(Path(sender_certificate).read_text())
    if mine != theirs:
        diff = [k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k)]
        raise AssertionError(f'receiving certificate differs from the sender\'s in {sorted(diff)}')
    out.mkdir(exist_ok=False)
    env = {**os.environ, **{k: '1' for k in THREADS}}
    orders = (('brute', 'inverted', 'color'), ('inverted', 'color', 'brute'), ('color', 'brute', 'inverted'))
    trials = []
    for n in (1000, 30000):
        for repeat in range(3):
            for method in orders[repeat]:
                subprocess.run([sys.executable, '-m', 'experiments.benchmark_flow_retrieval', 'trial', str(root),
                                str(out), str(n), method, str(repeat)], env=env, check=True)
                record = json.loads((out / f'{n}_{method}_{repeat}.json').read_text())
                npz = out / f'{n}_{method}_{repeat}.npz'
                if record['score_sha256'] != mine['sizes'][str(n)]['score_sha256']:
                    raise AssertionError(f'{n}/{method}/{repeat}: score digest differs from the certificate')
                if npz.stat().st_size != record['artifact_bytes']:
                    raise AssertionError(f'{npz.name}: size differs from artifact_bytes')
                trials.append(record)
            print(f'subset {n} rows, trial {repeat + 1}/3', flush=True)
    save_json(out / 'summary.json', {'kind': 'ec2_subset', 'suite': 'retrieval', 'trials': trials,
                                     'certificate_equal_to_sender': True, 'verified_sha256': sha(root / 'verified.json'),
                                     'workload_sha256': mine['workload_sha256'], 'environment': _environment()})


def trial(root, out, factor, method, repeat, queries, budget_mib=0):
    """One fresh-process trial (same measurements as benchmark_flow_retrieval.trial)."""
    available = guard()
    tag = f'x{factor}_{method}_{repeat}' + (f'_{budget_mib}MiB' if budget_mib else '')
    enforcement = os.environ.get('RETRIEVAL_ENFORCEMENT', 'none')
    record = {'factor': factor, 'reference_rows': BASE * factor, 'method': method, 'trial': repeat,
              'queries': queries, 'budget_mib': budget_mib or None, 'enforcement': enforcement,
              'available_bytes_at_admission': available}
    if budget_mib and enforcement == 'cgroup':
        limits = cgroup_memory()
        if limits.get('memory.max') != budget_mib * 2**20 or limits.get('memory.swap.max') not in (0, None):
            raise RuntimeError(f'effective cgroup limits {limits} do not match the {budget_mib} MiB budget without swap')
        record['cgroup_limits'] = limits
    try:
        ref, q, counts = scaled(root, factor, queries)
        with RssSampler() as mem:
            before = mem.rss()
            begin = time.perf_counter_ns()
            index = build(method, ref, counts)
            build_s = (time.perf_counter_ns() - begin) / 1e9
            built = mem.rss()
            mem.phase = 'query'
            index.score(q[:WINDOW])
            scores, batches = timed_score(index, q, WINDOW)
            sample = np.linspace(0, len(q) - 1, min(INDIVIDUAL_QUERIES, len(q)), dtype=int)
            single_scores, single = timed_score(index, q[sample], 1)
            np.testing.assert_array_equal(single_scores, scores[sample])
        meta = json.loads((root / 'scaled_verified.json').read_text())
        verified = meta['sizes'][str(factor)]
        if sha(root / 'scaled_scores.npy') != meta['scores_file_sha256']:
            raise ValueError('verified scores file changed')
        expected = np.load(root / 'scaled_scores.npy')[:len(q)]
        if not np.array_equal(scores, expected, equal_nan=True):
            raise AssertionError(f'scores differ from the verified scores: x{factor}/{method}')
        arrays = index.arrays()
        file = out / f'{tag}.npz'
        np.savez(file, **arrays)
        artifact = file.stat().st_size
        if budget_mib or factor > 1:
            file.unlink()        # sizes are recorded; scaled layouts reach hundreds of MiB each
        record.update(outcome='completed', build_seconds=build_s, artifact_bytes=artifact,
                      resident_array_bytes=sum(a.nbytes for a in arrays.values()),
                      rss_before_build_bytes=before, rss_after_build_bytes=built,
                      rss_sampled_by_phase_bytes=mem.peak, os_process_peak_rss_bytes=peak_rss(),
                      window_latency_ms=percentiles(batches), single_query_latency_ms=percentiles(single),
                      query_seconds=sum(batches) / 1e9, queries_per_second=len(q) * 1e9 / sum(batches),
                      score_sha256=score_hash(scores), work=verified.get(method))
        if enforcement == 'cgroup':
            record['cgroup_peak_bytes'] = cgroup_memory().get('memory.peak')
    except MemoryError:
        record.update(outcome='over_budget', reason='MemoryError', os_process_peak_rss_bytes=peak_rss())
    save_json(out / f'{tag}.json', record)


def _child(root, out, factor, method, repeat, queries, budget_mib, enforce):
    cmd = [sys.executable, '-m', __spec__.name, 'trial', str(root), str(out), str(factor), method,
           str(repeat), '--queries', str(queries)]
    env = {**os.environ, **{k: '1' for k in THREADS}}
    preexec = None
    if budget_mib:
        cmd += ['--budget-mib', str(budget_mib)]
        env['RETRIEVAL_ENFORCEMENT'] = enforce
        if enforce == 'cgroup':
            prefix = ['systemd-run', '--scope', '--quiet', '-p', f'MemoryMax={budget_mib}M', '-p', 'MemorySwapMax=0']
            if os.geteuid() != 0:
                prefix = ['sudo', '-n', '-E', '--preserve-env=PYTHONPATH,PATH'] + prefix
            cmd = prefix + cmd
        else:
            limit = budget_mib * 2**20
            preexec = lambda: resource.setrlimit(resource.RLIMIT_AS, (limit, limit))  # noqa: E731
    result = subprocess.run(cmd, env=env, preexec_fn=preexec)
    tag = f'x{factor}_{method}_{repeat}' + (f'_{budget_mib}MiB' if budget_mib else '')
    path = out / f'{tag}.json'
    if result.returncode != 0:
        if not budget_mib:
            raise subprocess.CalledProcessError(result.returncode, cmd)
        # Killed by the cgroup OOM killer (SIGKILL) or failed under the limit: over budget.
        if path.exists():
            path.unlink()
        save_json(path, {'factor': factor, 'reference_rows': BASE * factor, 'method': method, 'trial': repeat,
                         'queries': queries, 'budget_mib': budget_mib, 'enforcement': enforce,
                         'outcome': 'over_budget', 'reason': f'exit status {result.returncode}'})
    return json.loads(path.read_text())


def _environment():
    return {'platform': platform.platform(), 'python': platform.python_version(), 'numpy': np.__version__,
            'psutil': psutil.__version__, 'cpus': os.cpu_count(), 'memory_bytes': psutil.virtual_memory().total,
            'processor': platform.processor(), 'single_numeric_thread': True}


def _ready(root):
    scaled_v = json.loads((root / 'scaled_verified.json').read_text())
    if sha(root / 'workload.npz') != scaled_v['workload_sha256']:
        raise ValueError('workload changed after scaled verification')
    return scaled_v


def benchmark(root, out, factors, queries, repeats):
    guard()
    scaled_v = _ready(root)
    if scaled_v['queries'] != queries:
        raise ValueError(f'scaled verification used {scaled_v["queries"]} queries, not {queries}')
    out.mkdir(exist_ok=False)
    trials = []
    for k in factors:
        for repeat in range(repeats):
            r = repeat % len(METHODS)
            for method in METHODS[r:] + METHODS[:r]:                    # rotate order as the original does
                trials.append(_child(root, out, k, method, repeat, queries, 0, 'none'))
            print(f'benchmarked x{k} ({BASE * k:,} rows), trial {repeat + 1}/{repeats}', flush=True)
    save_json(out / 'summary.json', {'kind': 'synthetic_scaling', 'trials': trials, 'base_rows': BASE,
                                     'queries': queries, 'scaled_verified_sha256': sha(root / 'scaled_verified.json'),
                                     'environment': _environment()})


def budget(root, out, factors, queries, budgets, enforce):
    guard()
    scaled_v = _ready(root)
    if scaled_v['queries'] < queries:
        raise ValueError('budget runs may use at most the verified queries')
    if enforce == 'cgroup' and not shutil.which('systemd-run'):
        raise RuntimeError('systemd-run not found: use --enforce rlimit')
    out.mkdir(exist_ok=False)
    trials = []
    for mib in budgets:
        for method in METHODS:
            for k in factors:
                record = _child(root, out, k, method, 0, queries, mib, enforce)
                trials.append(record)
                print(f'budget {mib} MiB, {method}, x{k}: {record["outcome"]}', flush=True)
                if record['outcome'] != 'completed':
                    break                       # larger references of this method will not fit either
    save_json(out / 'summary.json', {'kind': 'memory_budget', 'trials': trials, 'budgets_mib': budgets,
                                     'enforcement': enforce, 'base_rows': BASE, 'queries': queries,
                                     'scaled_verified_sha256': sha(root / 'scaled_verified.json'),
                                     'environment': _environment()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('subset')
    c.add_argument('root', type=Path)
    c.add_argument('out', type=Path)
    c.add_argument('--sender-certificate', type=Path, required=True)
    for command in ('verify', 'benchmark', 'budget', 'trial'):
        c = sub.add_parser(command)
        c.add_argument('root', type=Path)
        if command != 'verify':
            c.add_argument('out', type=Path)
        if command == 'trial':
            c.add_argument('factor', type=int)
            c.add_argument('method', choices=METHODS)
            c.add_argument('repeat', type=int)
            c.add_argument('--budget-mib', type=int, default=0)
        else:
            c.add_argument('--factors', type=int, nargs='+', default=list(FACTORS))
        c.add_argument('--queries', type=int, default=200 if command == 'budget' else 2000)
        if command == 'benchmark':
            c.add_argument('--repeats', type=int, default=3)
        if command == 'budget':
            c.add_argument('--budgets-mib', type=int, nargs='+', required=True)
            c.add_argument('--enforce', choices=['cgroup', 'rlimit'], default='cgroup')
    a = p.parse_args()
    if a.command == 'subset':
        subset(a.root, a.out, a.sender_certificate)
    elif a.command == 'verify':
        verify(a.root, a.factors, a.queries)
    elif a.command == 'trial':
        trial(a.root, a.out, a.factor, a.method, a.repeat, a.queries, a.budget_mib)
    elif a.command == 'benchmark':
        benchmark(a.root, a.out, a.factors, a.queries, a.repeats)
    else:
        budget(a.root, a.out, a.factors, a.queries, a.budgets_mib, a.enforce)
