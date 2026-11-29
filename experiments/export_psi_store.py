"""Export a workload's STREAM as a `spark/psi_dev.py` store (the B1d input; the same layout B1m's `store` source uses).

Writes `<out>/manifest.json`, one worker Parquet file per batch (`id`, `x`; one row group per partition), id-only
sidecars and `reference.json` (the monitor calibration's reference, byte for byte). Features only: no label column is
read or written. Then validates the store with `psi_dev.validate --no-allowlist` and, with --check-b1, compares
`psi_dev`'s sequential reduce with a B1 run's psi.npy.

    python -m experiments.export_psi_store --workload W --monitor M --partitions 8 --out STORE [--check-b1 RUN_DIR]
"""
import argparse
import contextlib
import io
import json
import shutil
from pathlib import Path

import numpy as np

from drift_detection import drift_psi
from pipeline.kernel import aggregation
from pipeline.workload.reader import Workload


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workload', required=True), p.add_argument('--monitor', required=True)
    p.add_argument('--partitions', type=int, default=8), p.add_argument('--out', required=True)
    p.add_argument('--check-b1')
    a = p.parse_args()
    w = Workload(a.workload)
    monitor_dir, out = Path(a.monitor), Path(a.out)
    calibration = json.loads((monitor_dir / 'calibration.json').read_text())
    names = calibration['features']
    out.mkdir(parents=True, exist_ok=False)
    manifest = aggregation.export_store(w, names, a.partitions, out)
    shutil.copyfile(monitor_dir / 'reference.json', out / 'reference.json')
    dev = aggregation.psi_dev()
    with contextlib.redirect_stdout(io.StringIO()):
        dev.validate(argparse.Namespace(store=str(out), reference=str(out / 'reference.json'),
                                        thresholds=str(monitor_dir / 'thresholds.json'), trace=None,
                                        expect_manifest=None, strict_hashes=False, no_allowlist=True,
                                        out=str(out / 'validation.json')))
    report = {'store': str(out), 'batches': len(manifest['batches']), 'partitions': a.partitions,
              'validation': json.loads((out / 'validation.json').read_text())['rows']}
    if a.check_b1:
        ref_bytes = (out / 'reference.json').read_bytes()
        thr_bytes = (monitor_dir / 'thresholds.json').read_bytes()
        thresholds = drift_psi.Thresholds(**json.loads(thr_bytes))
        hashes = (dev.sha_bytes(json.dumps(names).encode()), dev.sha_bytes(ref_bytes), dev.sha_bytes(thr_bytes))
        windows, timing = dev.run_sequential(dev.make_tasks(manifest, 'export-check', 1, *hashes), str(out), 'local',
                                             ref_bytes, thresholds, hashes[2], names)
        psi = np.load(Path(a.check_b1) / 'psi.npy')
        events = [json.loads(x) for x in (Path(a.check_b1) / 'events.jsonl').read_text().splitlines()]
        # Bitwise check on THIS platform: B1's own path (bin_indices + psi_from_bins) recomputed here. The recorded B1
        # run may come from another platform, where numpy.log can differ in the last unit (seen: <= 7e-18 between
        # macOS and Linux), so against it the PSI is compared with a tolerance and the alarm decisions exactly.
        import pandas as pd
        from pipeline.workload.ingest import open_stream
        reference = drift_psi.load_reference(out / 'reference.json')
        same, decisions, diff = 0, 0, 0.0
        for win, b, row, e in zip(windows, open_stream(w, names), psi, events):
            local = drift_psi.psi_from_bins(reference, drift_psi.bin_indices(reference, pd.DataFrame(b.X, columns=names)))
            same += bool(np.array_equal(win['psi'], local, equal_nan=True))
            decisions += (win['psi_alarm'] == e['signals']['alarm_psi'] and win['k'] == e['signals']['psi_k'])
            diff = max(diff, float(np.nanmax(np.abs(win['psi'] - row))))
        n = len(windows)
        report.update(batches_compared=n, psi_bitwise_equal_to_b1_same_platform=same == n == len(psi),
                      psi_alarm_and_k_equal_to_b1_run=decisions == n, psi_max_abs_diff_to_b1_run=diff,
                      psi_within_1e_12_of_b1_run=diff <= 1e-12)
        report['psi_dev_sequential_seconds'] = timing['wall_s']
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
