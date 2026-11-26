"""Run four native kNN arms in fresh processes against one certified stage."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import psutil

from experiments.benchmark_flow_retrieval import guard
from experiments.rust_native_stage import GRID

ARMS = ('partition', 'histogram', 'bitmap-histogram', 'color-bitmap-histogram')
GROUPS = ((0,), (5,), tuple(range(6)))


def run(binary, stage, out, repeats, shards=0):
    guard()
    stage, out = Path(stage), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((stage / 'stage.json').read_text())
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    records = []
    for repeat in range(repeats):
        for size in (4000, 16000, 30000):
            oracle = np.load(stage / f'{size}_knn_votes.npy')
            for group in GROUPS:
                configs = '/'.join(f'{GRID[i][0]}:{GRID[i][1]}' for i in group)
                arms = ARMS if shards == 0 else ARMS[:2]
                for method in arms[repeat % len(arms):] + arms[:repeat % len(arms)]:
                    guard()
                    tag = f'{size}_{method}_{"-".join(map(str, group))}_{repeat}'
                    output = out / f'{tag}.npy'
                    env = dict(os.environ, FLOW_BENCH_BUDGET_BYTES=str(512 * 2**20))
                    args = [str(binary), 'worker', 'knn', method, str(stage), str(size),
                            configs, str(shards), str(output)]
                    with (out / f'{tag}.txt').open('w') as f:
                        child = subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT, env=env)
                        proc = psutil.Process(child.pid)
                        while child.poll() is None:
                            try:
                                if proc.memory_info().rss > 512 * 2**20:
                                    child.terminate()
                                    child.wait()
                                    raise RuntimeError(f'{tag} exceeded RSS watchdog')
                            except psutil.NoSuchProcess:
                                break
                            time.sleep(.05)
                        if child.wait() != 0:
                            raise RuntimeError(f'{tag} failed')
                    np.testing.assert_array_equal(np.load(output), oracle[list(group)])
                    record = {'tag': tag, 'size': size, 'method': method, 'configs': configs,
                              'repeat': repeat, 'shards': shards, 'verified': True}
                    for line in (out / f'{tag}.txt').read_text().splitlines():
                        if ' ' in line:
                            k, v = line.split(' ', 1)
                            record[k] = v
                    records.append(record)
                    (out / 'trials.json').write_text(json.dumps(records, indent=2) + '\n')
                    print(tag, 'verified', flush=True)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('stage', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--shards', type=int, choices=(0, 4), default=0,
                   help='4 runs the existing packed-only serial shard simulator')
    a = p.parse_args()
    if a.repeats < 1:
        p.error('repeats must be positive')
    run(a.binary, a.stage, a.out, a.repeats, a.shards)


if __name__ == '__main__':
    main()
