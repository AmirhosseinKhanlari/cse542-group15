"""Run one C, Ck or Mt epoch on a Linux host. No AWS API or transfer.

An epoch is one fresh worker process and one coordinator process. The worker builds its own index from the
frozen package, announces a loopback port, and exits after serving one coordinator. Warm-up and measured
epochs use exactly the same code path; only the ``--phase`` label differs, and the comparator excludes
warm-ups from the reported statistics.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.benchmark_flow_retrieval import guard, sha  # noqa: E402
from experiments.rust_distributed_check import BIN, command  # noqa: E402
from experiments.aws_mantis_integration_lib import (  # noqa: E402
    parse_metrics, parse_usage, utc_iso, write_json_new,
)


def _remaining(deadline):
    if not deadline:
        return None
    return deadline - time.time()


def _check_deadline(deadline, what):
    remaining = _remaining(deadline)
    if remaining is not None and remaining <= 0:
        raise TimeoutError(f'global deadline exceeded before {what}')


def _pin(command, cpu):
    emulator = os.getenv('MANTIS_LOCAL_BINFMT')
    if emulator:
        command = [emulator, command[0], *command]
    if cpu is None:
        return command
    taskset = shutil.which('taskset')
    if taskset is None:
        raise RuntimeError('taskset is required for explicit CPU allocation')
    return [taskset, '-c', str(cpu), *command]


@contextmanager
def measured(args, work, role, deadline=None):
    # GNU time waits for precisely this child: kernel peak RSS and CPU, including construction.
    _check_deadline(deadline, role)
    fmt = 'user_s %U\nsystem_s %S\nwall_s %e\ncpu_percent %P\npeak_rss_kib %M'
    args = ['/usr/bin/time', '-f', fmt, '-o', work / f'{role}.usage', *args]
    with (work / f'{role}.log').open('x') as log:
        proc = subprocess.Popen(args, stdout=log, stderr=log, start_new_session=True)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def verify(work, oracle, k, full):
    cells = np.load(work / 'cells.npy')
    votes = np.load(work / 'votes.npy')
    queries, width = oracle.shape
    if cells.shape != (queries, 1, width) or votes.shape != (1, queries, 1):
        raise ValueError('unexpected coordinator output shape')
    cumulative = oracle.cumsum(axis=1)
    # With fewer than k eligible rows (including an all-missing query), check the whole radius.
    cutoff = np.where(cumulative[:, -1] >= k, (cumulative >= k).argmax(axis=1), width - 1)
    prefix = np.arange(width) <= cutoff[:, None]
    actual = cells[:, 0, :]
    np.testing.assert_array_equal(actual[prefix], oracle[prefix])
    if full:
        np.testing.assert_array_equal(actual, oracle)
    np.testing.assert_array_equal(votes.ravel(), cumulative[np.arange(queries), cutoff])


def run_epoch(a):
    epoch_start = time.monotonic()
    if a.arm not in ('C', 'Ck', 'Mt'):
        raise ValueError(f'unsupported arm {a.arm}')
    if a.k <= 0 or a.batch <= 0:
        raise ValueError('k and batch must be positive')
    if a.arm != 'Mt' and a.mode != 'heap':
        raise ValueError('only Mt has an mmap mode')
    _check_deadline(a.deadline_epoch, 'worker startup')
    guard()
    if sha(BIN) != a.binary_sha256:
        raise ValueError('binary does not match its approved digest')
    if sha(a.package / 'package.json') != a.package_sha256:
        raise ValueError('frozen package does not match its approved digest')
    lock = json.loads((a.package / 'package.json').read_text())
    if lock['workers'] != 1:
        raise ValueError('this harness requires one worker')
    if a.feature_set and lock.get('feature_set') != a.feature_set:
        raise ValueError(f'package feature set {lock.get("feature_set")!r} != {a.feature_set!r}')
    feature_set = a.feature_set or lock.get('feature_set')
    stage = a.package / 'stage'
    manifest = stage / 'manifest.txt'
    if sha(manifest) != lock['manifest_sha256'] or sha(a.package / 'oracle.npy') != lock['oracle_sha256']:
        raise ValueError('manifest or oracle changed')
    oracle = np.load(a.package / 'oracle.npy')
    a.out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=a.out) as tmp:
        work = Path(tmp)
        port = work / 'port'
        mode = {'mantis_mode': a.mode} if a.arm == 'Mt' else {}
        worker = _pin(command('worker', manifest=manifest, shard_root=stage, shard_id=0, backend=a.arm,
                              listen='127.0.0.1:0', port_file=port, **mode), a.worker_cpu)
        with measured(worker, a.out, 'worker', a.deadline_epoch) as proc:
            start = time.monotonic()
            while not port.exists() or not port.read_text().strip():
                if proc.poll() is not None:
                    raise RuntimeError(f'worker exited before becoming ready: see {a.out}/worker.log')
                if time.monotonic() - start > a.worker_timeout:
                    raise TimeoutError(f'worker did not become ready within {a.worker_timeout}s')
                _check_deadline(a.deadline_epoch, 'worker readiness')
                time.sleep(.01)
            ready_s = time.monotonic() - start
            worker_process, = psutil.Process(proc.pid).children()
            ready_rss_bytes = worker_process.memory_info().rss
            coordinator = _pin(command('coordinate', manifest=manifest, queries=stage / 'queries.npy',
                                       endpoints='127.0.0.1:' + port.read_text().strip(), backend=a.arm,
                                       configs=f'{a.k}:{oracle.shape[1] - 1}', batch_size=a.batch,
                                       out=work / 'votes.npy', cells_out=work / 'cells.npy',
                                       metrics_out=a.out / 'metrics.txt'), a.coordinator_cpu)
            with measured(coordinator, a.out, 'coordinator', a.deadline_epoch) as coord:
                timeout = a.coordinator_timeout
                remaining = _remaining(a.deadline_epoch)
                if remaining is not None:
                    timeout = min(timeout, max(1.0, remaining))
                if coord.wait(timeout=timeout):
                    raise RuntimeError(f'epoch failed: see logs in {a.out}')
                if proc.wait(timeout=10):
                    raise RuntimeError(f'worker failed after serving: see {a.out}/worker.log')
        verify(work, oracle, a.k, a.arm == 'C')
        metrics = parse_metrics(a.out / 'metrics.txt')
        worker_usage = parse_usage(a.out / 'worker.usage')
        coordinator_usage = parse_usage(a.out / 'coordinator.usage')
        batch_ms = np.asarray(metrics['batch_ns'], dtype=float) / 1e6
        open_ns = 0
        if a.arm == 'Mt':
            entry, = (line for line in (a.out / 'worker.log').read_text().splitlines()
                      if line.startswith('mantis_index_open_ns '))
            open_ns = int(entry.split()[1])
        result = {
            'schema_version': 1,
            'epoch_id': f'{feature_set}/k{a.k}-b{a.batch}/{a.arm}/{a.phase}-{a.rep}',
            'run_id': a.run_id,
            'feature_set': feature_set,
            'arm': a.arm,
            'k': a.k,
            'batch': a.batch,
            'phase': a.phase,
            'rep': a.rep,
            'order': a.order,
            'order_position': a.order_position,
            'warmup': a.phase == 'warmup',
            'package_sha256': a.package_sha256,
            'binary_sha256': a.binary_sha256,
            'config_sha256': a.config_sha256,
            'source_commit': a.source_commit,
            'queries': len(oracle),
            'workers': 1,
            'mode': a.mode,
            'worker_cpu': a.worker_cpu,
            'coordinator_cpu': a.coordinator_cpu,
            'worker_start_to_port_s': ready_s,
            'index_build_ns': metrics['worker.0.build_ns'] - open_ns,
            'index_open_ns': open_ns if a.arm == 'Mt' else None,
            'worker_ready_rss_bytes': ready_rss_bytes,
            'index_bytes': int(metrics.get('worker.0.index_bytes', 0)),
            'index_phase': f'file build + {a.mode} open' if a.arm == 'Mt' else 'in-memory construction',
            'throughput_qps': float(metrics['throughput_qps']),
            'end_to_end_ns': int(metrics['end_to_end_ns']),
            'end_to_end_ms': float(metrics['end_to_end_ns']) / 1e6,
            'epoch_wall_s': time.monotonic() - epoch_start,
            'batch_ns': metrics['batch_ns'],
            'batch_ms_p50_p95_p99': np.percentile(batch_ms, [50, 95, 99]).tolist(),
            'startup_ns': int(metrics.get('startup_ns', 0)),
            'serialize_ns': int(metrics.get('serialize_ns', 0)),
            'deserialize_ns': int(metrics.get('deserialize_ns', 0)),
            'reduce_ns': int(metrics.get('reduce_ns', 0)),
            'request_bytes': int(metrics.get('request_bytes', 0)),
            'response_bytes': int(metrics.get('response_bytes', 0)),
            'worker_compute_ns': int(metrics.get('worker_compute_ns', 0)),
            'worker_encode_ns': int(metrics.get('worker_encode_ns', 0)),
            'worker_rows': metrics.get('worker.0.rows'),
            'worker_usage': worker_usage,
            'coordinator_usage': coordinator_usage,
            'vote_sha256': sha(work / 'votes.npy'),
            'cells_sha256': sha(work / 'cells.npy'),
            'oracle_mismatches': 0,
            'status': 'verified',
            'verified_at_utc': utc_iso(),
            'metrics': metrics,
        }
    write_json_new(a.out / 'verified.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('package', type=Path)
    p.add_argument('package_sha256')
    p.add_argument('binary_sha256')
    p.add_argument('out', type=Path)
    p.add_argument('--arm', choices=['C', 'Ck', 'Mt'], required=True)
    p.add_argument('--k', type=int, required=True)
    p.add_argument('--batch', type=int, required=True)
    p.add_argument('--mode', choices=['heap', 'mmap'], default='heap')
    p.add_argument('--phase', choices=['warmup', 'measured'], default='measured')
    p.add_argument('--rep', type=int, default=1)
    p.add_argument('--order', default='')
    p.add_argument('--order-position', type=int, default=0)
    p.add_argument('--feature-set', choices=['A', 'B'])
    p.add_argument('--run-id', default='')
    p.add_argument('--config-sha256', default='')
    p.add_argument('--source-commit', default='')
    p.add_argument('--deadline-epoch', type=float, default=0.0,
                   help='absolute Unix time after which no new phase may start')
    p.add_argument('--worker-timeout', type=float, default=180.0)
    p.add_argument('--coordinator-timeout', type=float, default=600.0)
    p.add_argument('--worker-cpu', type=int)
    p.add_argument('--coordinator-cpu', type=int)
    a = p.parse_args()
    a.package = a.package.resolve()
    a.out = a.out.resolve()
    try:
        run_epoch(a)
    except BaseException as error:
        if a.out.is_dir():
            try:
                write_json_new(a.out / 'error.json', {
                    'epoch_id': f'{a.feature_set or "?"}/k{a.k}-b{a.batch}/{a.arm}/{a.phase}-{a.rep}',
                    'status': 'failed',
                    'error': f'{type(error).__name__}: {error}',
                    'failed_at_utc': utc_iso(),
                })
            except FileExistsError:
                pass
        raise


if __name__ == '__main__':
    # Let context managers reap both measured process groups on supervisor shutdown.
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    for name in ('SIGTERM', 'SIGINT', 'SIGHUP'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), terminate)
    main()
