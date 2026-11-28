"""Separate input, construction, persistent-index and query-scratch heap for the native kNN arms.

    cargo build --release --features profile-alloc --bin native_bench        # counting allocator
    python -m experiments.rust_heap_profile BINARY STAGE NEW_OUT [--sizes 4000] [--arms ...] [--drop-input]

Every trial is a fresh `native_bench worker knn` process over a certified native stage
(`python -m experiments.rust_native_stage`), and its votes must equal the staged oracle. The binary must be built
with `--features profile-alloc`: the run stops if a worker reports that allocation tracking is off.

Byte counts come from the counting global allocator (requested sizes; not RSS, not allocator overhead):

| field | meaning |
| --- | --- |
| `input_heap_bytes` | decoded reference, counts, labels and queries after loading |
| `load_heap_peak_bytes` | peak during loading (includes the npy read-plus-decode transient) |
| `build_heap_peak_bytes` | peak above the pre-build heap during construction |
| `index_heap_bytes` | heap still held after construction: the persistent index allocations |
| `build_temporary_peak_bytes` | `build_heap_peak - index_heap`: construction-only temporaries |
| `steady_heap_bytes` | total live heap before queries (index + inputs, or index + queries with `--drop-input`) |
| `query_heap_peak_bytes` | peak above the steady heap while answering: per-call scratch plus returned votes |
| `retained_scratch_bytes` | query buffers an index keeps between calls (packed arms) |
| `persistent_bytes` | **logical** array payload computed from lengths; not a measurement |

OS figures (`rss_after_*`, `lifetime_hwm_after_*`) are recorded alongside but are not used for these fields.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from experiments.benchmark_flow_retrieval import guard
from experiments.rust_native_stage import GRID

ARMS = ('partition', 'histogram', 'weighted-histogram', 'weighted-histogram-vectors', 'bitmap-histogram', 'color-bitmap-histogram',
        'bitmap-histogram-kstop', 'color-bitmap-histogram-kstop')
GROUPS = {'tight': (0,), 'broad': (5,), 'grid': tuple(range(6))}


def run(binary, stage, out, sizes, arms, groups, drop_input):
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for size in sizes:
        oracle = np.load(stage / f'{size}_knn_votes.npy')
        for group in groups:
            configs = '/'.join(f'{GRID[i][0]}:{GRID[i][1]}' for i in GROUPS[group])
            for arm in arms:
                guard()
                tag = f'{size}_{arm}_{group}'
                output = out / f'{tag}.npy'
                env = dict(os.environ, FLOW_BENCH_BUDGET_BYTES=str(512 * 2**20))
                if drop_input:
                    env['FLOW_BENCH_DROP_INPUT'] = '1'
                else:
                    env.pop('FLOW_BENCH_DROP_INPUT', None)
                with (out / f'{tag}.txt').open('x') as f:
                    subprocess.run([str(binary), 'worker', 'knn', arm, str(stage), str(size), configs, '0', str(output)],
                                   stdout=f, stderr=subprocess.STDOUT, env=env, check=True, timeout=600)
                np.testing.assert_array_equal(np.load(output), oracle[list(GROUPS[group])], err_msg=tag)
                fields = dict(line.split(' ', 1) for line in (out / f'{tag}.txt').read_text().splitlines() if ' ' in line)
                if fields.get('allocation_tracking_enabled') != 'true':
                    raise RuntimeError('binary lacks --features profile-alloc; heap fields would be unavailable (-1)')
                record = {'tag': tag, 'size': size, 'arm': arm, 'group': group, 'drop_input': drop_input,
                          'verified': True, **fields}
                records.append(record)
                (out / 'trials.json').write_text(json.dumps(records, indent=2) + '\n')
                print(tag, 'verified', flush=True)
    write_table(records, out / 'heap.md')
    return records


def kib(value):
    v = int(value)
    return '–' if v < 0 else f'{v / 1024:,.1f}'


def write_table(records, path):
    lines = ['Heap by phase, KiB (counting allocator; `persistent` is the logical payload, not a measurement):', '',
             '| N | group | arm | input | load peak | build temp peak | index heap | persistent (logical) | steady | query peak | retained scratch | distinct rows |',
             '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"| {r['size']} | {r['group']} | {r['arm']} | {kib(r['input_heap_bytes'])} | {kib(r['load_heap_peak_bytes'])} | "
                     f"{kib(r['build_temporary_peak_bytes'])} | {kib(r['index_heap_bytes'])} | {kib(r['persistent_bytes'])} | "
                     f"{kib(r['steady_heap_bytes'])} | {kib(r['query_heap_peak_bytes'])} | {kib(r['retained_scratch_bytes'])} | "
                     f"{r['distinct_rows']} |")
    path.write_text('\n'.join(lines) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('binary', type=Path)
    p.add_argument('stage', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--sizes', nargs='+', type=int, default=[4000], choices=[4000, 16000, 30000])
    p.add_argument('--arms', nargs='+', default=list(ARMS), choices=ARMS)
    p.add_argument('--groups', nargs='+', default=['grid'], choices=list(GROUPS))
    p.add_argument('--drop-input', action='store_true', help='free the decoded reference after construction')
    a = p.parse_args()
    run(a.binary, a.stage, a.out, a.sizes, a.arms, a.groups, a.drop_input)


if __name__ == '__main__':
    main()
