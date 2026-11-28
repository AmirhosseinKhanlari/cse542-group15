"""Run one C, Ck or Mt epoch on an assigned Linux host. No AWS API or transfer."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

import numpy as np

from experiments.benchmark_flow_retrieval import guard, save_json, sha
from experiments.rust_distributed_check import BIN, command


@contextmanager
def measured(args, work, role):
    # GNU time waits for precisely this child: kernel peak RSS and CPU, including construction.
    fmt = 'user_s %U\nsystem_s %S\nwall_s %e\ncpu_percent %P\npeak_rss_kib %M'
    args = ['/usr/bin/time', '-f', fmt, '-o', work/f'{role}.usage', *args]
    with (work/f'{role}.log').open('x') as log:
        proc = subprocess.Popen(args, stdout=log, stderr=log, start_new_session=True)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def verify(work, oracle, k, full):
    cells = np.load(work/'cells.npy')
    votes = np.load(work/'votes.npy')
    queries, width = oracle.shape
    if cells.shape != (queries, 1, width) or votes.shape != (1, queries, 1):
        raise ValueError('unexpected coordinator output shape')
    cumulative = oracle.cumsum(axis=1)
    # With fewer than k eligible rows (including an all-missing query), check the whole radius.
    cutoff = np.where(cumulative[:, -1] >= k, (cumulative >= k).argmax(axis=1), width-1)
    prefix = np.arange(width) <= cutoff[:, None]
    actual = cells[:, 0, :]
    np.testing.assert_array_equal(actual[prefix], oracle[prefix])
    if full:
        np.testing.assert_array_equal(actual, oracle)
    np.testing.assert_array_equal(votes.ravel(), cumulative[np.arange(queries), cutoff])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('package', type=Path)
    p.add_argument('package_sha256')
    p.add_argument('binary_sha256')
    p.add_argument('out', type=Path)
    p.add_argument('--arm', choices=['C', 'Ck', 'Mt'], required=True)
    p.add_argument('--k', type=int, choices=[1, 10], required=True)
    p.add_argument('--batch', type=int, choices=[1, 200], required=True)
    p.add_argument('--mode', choices=['heap', 'mmap'], default='heap')
    a = p.parse_args()
    guard()
    if sha(BIN) != a.binary_sha256 or sha(a.package/'package.json') != a.package_sha256:
        p.error('binary or frozen package does not match its approved digest')
    lock = json.loads((a.package/'package.json').read_text())
    stage = a.package/'stage'
    manifest = stage/'manifest.txt'
    if sha(manifest) != lock['manifest_sha256'] or sha(a.package/'oracle.npy') != lock['oracle_sha256']:
        p.error('manifest or oracle changed')
    if lock['workers'] != 1 or (a.arm != 'Mt' and a.mode != 'heap'):
        p.error('A/B requires one worker; only Mt has an mmap mode')
    oracle = np.load(a.package/'oracle.npy')
    a.out.mkdir()
    # Stage/manifest are read-only inputs except for Mt scratch in the worker directory.
    with tempfile.TemporaryDirectory(dir=a.out) as tmp:
        work = Path(tmp)
        port = work/'port'
        mode = {'mantis_mode': a.mode} if a.arm == 'Mt' else {}
        worker = command('worker', manifest=manifest, shard_root=stage, shard_id=0, backend=a.arm,
                         listen='127.0.0.1:0', port_file=port, **mode)
        with measured(worker, a.out, 'worker') as proc:
            start = time.monotonic()
            while not port.exists() or not port.read_text().strip():
                if proc.poll() is not None or time.monotonic() - start > 180:
                    raise RuntimeError(f'worker did not become ready: see {a.out}/worker.log')
                time.sleep(.01)
            ready_s = time.monotonic() - start
            coordinator = command('coordinate', manifest=manifest, queries=stage/'queries.npy',
                                  endpoints='127.0.0.1:' + port.read_text().strip(), backend=a.arm,
                                  configs=f'{a.k}:{oracle.shape[1]-1}', batch_size=a.batch,
                                  out=work/'votes.npy', cells_out=work/'cells.npy', metrics_out=a.out/'metrics.txt')
            with measured(coordinator, a.out, 'coordinator') as coord:
                if coord.wait(timeout=600) or proc.wait(timeout=10):
                    raise RuntimeError(f'epoch failed: see logs in {a.out}')
        verify(work, oracle, a.k, a.arm == 'C')
        metrics = dict(line.split(maxsplit=1) for line in (a.out/'metrics.txt').read_text().splitlines())
        batch_ms = np.asarray(metrics['batch_ns'].split(','), dtype=float) / 1e6
        result = {'package_sha256': a.package_sha256, 'binary_sha256': a.binary_sha256,
                  'arm': a.arm, 'mode': a.mode, 'k': a.k, 'batch': a.batch, 'queries': len(oracle),
                  'worker_start_to_port_s': ready_s, 'throughput_qps': float(metrics['throughput_qps']),
                  'batch_ms_p50_p95_p99': np.percentile(batch_ms, [50, 95, 99]).tolist(),
                  'vote_sha256': sha(work/'votes.npy'), 'cells_sha256': sha(work/'cells.npy'),
                  'oracle_mismatches': 0}
    save_json(a.out/'verified.json', result)


if __name__ == '__main__':
    # Let context managers reap both measured process groups on supervisor shutdown.
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    main()
