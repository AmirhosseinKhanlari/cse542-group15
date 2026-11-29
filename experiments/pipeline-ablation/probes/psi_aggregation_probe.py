"""Read-only probe (audit for the mergeable-PSI milestone; no pipeline code changed): where the B1 per-batch PSI cost
goes, and whether splitting a batch's rows into mergeable partial histograms can reduce it.

For one workload and its M3 monitor calibration, per batch size and partition count k, times on the STREAM batches:
- `sequential`: the B1 path, `bin_indices` (pandas per feature) + `psi_from_bins`;
- `merged_k`: rows split into k parts; per part `bin_indices` + int64 `bincount` per feature (the histogram map of
  `experiments/bounded_replay.merged_psi` / `pipeline/parallel_replay.map_partition`), counts summed, then the
  detector's `_smooth` + `psi` once (never an average of part PSI). k parts run in ONE process: this isolates the
  per-part fixed cost; it is not a parallel measurement;
- `payload`: pickle bytes and time of one part's features (what a process worker would receive) and of its counts.
Checks that merged PSI equals sequential PSI exactly (bitwise) for every batch.

    python experiments/pipeline-ablation/probes/psi_aggregation_probe.py --workload W --monitor M --out X.json
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from drift_detection import drift_psi
from pipeline.kernel import monitor
from pipeline.workload.ingest import open_stream
from pipeline.workload.reader import Workload


def merged(reference, names, X, k):
    parts = np.array_split(np.arange(len(X)), k)
    counts = [np.zeros(len(r['expected']), dtype=np.int64) for r in reference.values()]
    t_map = 0.0
    for rows in parts:
        t0 = time.perf_counter()
        B = drift_psi.bin_indices(reference, pd.DataFrame(X[rows], columns=names))
        local = [np.bincount(B[B[:, j] >= 0, j], minlength=len(c)).astype(np.int64) for j, c in enumerate(counts)]
        t_map += time.perf_counter() - t0
        for target, part in zip(counts, local):
            target += part
    t0 = time.perf_counter()
    values = np.array([drift_psi.psi(np.asarray(r['expected']), drift_psi._smooth(c)) if c.any() else np.nan
                       for c, r in zip(counts, reference.values())])
    return values, t_map, time.perf_counter() - t0, local


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workload', required=True)
    p.add_argument('--monitor', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--sizes', default='100,500,2000,5000')
    p.add_argument('--parts', default='1,2,4')
    p.add_argument('--repeats', type=int, default=3)
    a = p.parse_args()
    w = Workload(a.workload, verify=False)
    reference, _, calibration = monitor.load(a.monitor)
    names = calibration['features']
    X = np.concatenate([b.X for b in open_stream(w, names)])
    report = {'workload': w.workload_id, 'features': len(names), 'rows': int(len(X)), 'results': []}
    for size in map(int, a.sizes.split(',')):
        batches = [X[i:i + size] for i in range(0, len(X) - size + 1, size)][:200]
        seq = []
        for _ in range(a.repeats):
            t0 = time.perf_counter()
            ref_values = [drift_psi.psi_from_bins(reference, drift_psi.bin_indices(reference, pd.DataFrame(b, columns=names)))
                          for b in batches]
            seq.append((time.perf_counter() - t0) / len(batches))
        # split of the sequential cost: binning versus PSI from bins
        t0 = time.perf_counter()
        Bs = [drift_psi.bin_indices(reference, pd.DataFrame(b, columns=names)) for b in batches]
        t_bin = (time.perf_counter() - t0) / len(batches)
        t0 = time.perf_counter()
        for B in Bs:
            drift_psi.psi_from_bins(reference, B)
        t_psi = (time.perf_counter() - t0) / len(batches)
        row = {'batch_rows': size, 'batches': len(batches), 'sequential_ms': 1000 * min(seq),
               'sequential_bin_indices_ms': 1000 * t_bin, 'sequential_psi_from_bins_ms': 1000 * t_psi, 'merged': {}}
        for k in map(int, a.parts.split(',')):
            best, equal = None, True
            for _ in range(a.repeats):
                t_map = t_reduce = 0.0
                for b, expected in zip(batches, ref_values):
                    values, m, r, local = merged(reference, names, b, k)
                    t_map, t_reduce = t_map + m, t_reduce + r
                    equal &= bool(np.array_equal(values, expected, equal_nan=True))
                total = (t_map + t_reduce) / len(batches)
                if best is None or total < best[0]:
                    best = (total, t_map / len(batches), t_reduce / len(batches))
            part = batches[0][:max(1, size // k)]
            t0 = time.perf_counter()
            task = pickle.dumps(part, protocol=5)
            t_pickle = time.perf_counter() - t0
            result = pickle.dumps(local, protocol=5)
            row['merged'][k] = {'total_ms': 1000 * best[0], 'map_ms_all_parts': 1000 * best[1],
                                'map_ms_per_part': 1000 * best[1] / k, 'reduce_and_psi_ms': 1000 * best[2],
                                'psi_bitwise_equal_to_sequential': equal,
                                'task_payload_bytes_per_part': len(task), 'task_pickle_ms_per_part': 1000 * t_pickle,
                                'result_payload_bytes_per_part': len(result)}
        report['results'].append(row)
        print(json.dumps(row))
    Path(a.out).write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
