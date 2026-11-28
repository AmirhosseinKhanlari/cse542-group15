"""Run direct and real loopback A/B/C/D against the frozen 30K vote certificate.

python -m experiments.rust_distributed_check WORKLOAD NATIVE_STAGE NEW_OUTPUT
"""
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from experiments.benchmark_flow_retrieval import guard, load, sha
from experiments.rust_native_stage import GRID

ROOT = Path(__file__).resolve().parents[1]
# FLOW_DISTRIBUTED_BIN selects another build (for example a scratch CARGO_TARGET_DIR or a RUSTFLAGS ablation).
BIN = Path(os.environ.get('FLOW_DISTRIBUTED_BIN', ROOT / 'rust/flow_index/target/release/flow_distributed'))


def command(name, **options):
    args = [str(BIN), name]
    for key, value in options.items():
        args.extend(['--' + key.replace('_', '-'), str(value)])
    return args


def run(name, **options):
    subprocess.run(command(name, **options), check=True, timeout=180)


@contextmanager
def workers(stage, arm, work, count, expect_ok=True, **worker_options):
    """Port files announce completed builds. Reap even a worker still in accept()."""
    procs = []
    with ExitStack() as stack:
        try:
            for i in range(count):
                log = stack.enter_context((work / f'worker-{i}.log').open('x'))
                procs.append(subprocess.Popen(command(
                    'worker', manifest=stage/'manifest.txt', shard_root=stage, shard_id=i,
                    backend=arm, port_file=work/f'{i}.port', **worker_options), stdout=log, stderr=log))
            endpoints = []
            deadline = time.monotonic() + 60
            for i, proc in enumerate(procs):
                port = work / f'{i}.port'
                while not port.exists() or not port.read_text().strip():
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(f'worker {i} failed startup: {(work/f"worker-{i}.log").read_text()}')
                    time.sleep(.01)
                endpoints.append('127.0.0.1:' + port.read_text().strip())
            yield endpoints
            if expect_ok:
                for i, proc in enumerate(procs):
                    if proc.wait(timeout=10):
                        raise RuntimeError((work / f'worker-{i}.log').read_text())
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=10)


def coordinate(stage, arm, work, count, configs, batch):
    work.mkdir()
    with workers(stage, arm, work, count) as endpoints:
        run('coordinate', manifest=stage/'manifest.txt', queries=stage/'queries.npy',
            endpoints=','.join(endpoints), backend=arm, configs=configs, batch_size=batch,
            out=work/'votes.npy', metrics_out=work/'metrics.txt')
    return np.load(work/'votes.npy')


def certified(workload, native, out):
    record = json.loads((ROOT/'results/rust_eval_stage_20261126_a1/stage.json').read_text())
    if sha(workload/'workload.npz') != record['workload_sha256'] or sha(workload/'verified.json') != record['verified_sha256']:
        raise ValueError('unexpected workload or verification file')
    if record['synthetic'] or record['grid'] != list(map(list, GRID)) or record['knn_queries'] != 2000:
        raise ValueError('unexpected certificate schema')
    src = {key: native/f'30000_{file}.npy' for key, file in [
        ('reference', 'reference'), ('labels', 'labels'), ('counts', 'counts'), ('queries', 'knn_queries')]}
    ref, queries, counts = load(workload, 30000)
    for key, expected in [('reference', ref), ('queries', queries[:2000]), ('counts', counts),
                          ('labels', np.repeat([0, 1], [27000, 3000]))]:
        np.testing.assert_array_equal(np.load(src[key]), expected)
    expected = np.load(native/'30000_knn_votes.npy')
    digest = hashlib.sha256(expected.tobytes()).hexdigest()
    if expected.dtype != '<i8' or expected.shape != (6, 2000, 2) or digest != record['sizes']['30000']['knn_votes_sha256']:
        raise ValueError('invalid staged Python vote oracle')
    configs = ','.join(f'{k}:{r}' for k, r in GRID)
    out.mkdir()
    for arm in 'ABCD':
        guard()
        path = out/f'direct-{arm}.npy'
        run('direct', **src, backend=arm, configs=configs, out=path)
        np.testing.assert_array_equal(np.load(path), expected)
    for count in [1, 2, 4]:
        stage = out/f'stage-{count}'
        guard()
        run('stage', **src, workers=count, out=stage)
        for arm in 'ABCD':
            guard()
            votes = coordinate(stage, arm, out/f'{arm}-{count}', count, configs, 200)
            np.testing.assert_array_equal(votes, expected, err_msg=f'{arm}/{count}')
    print(f'PASS: 4 direct and 12 socket runs; ordered vote SHA-256 {digest}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('workload', 'native', 'out'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    certified(args.workload, args.native, args.out)
