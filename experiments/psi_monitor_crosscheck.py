"""Real-data differential check of a B1 run against the standalone drift detector (`drift_detection.drift_psi`).

For every stream batch: recompute PSI with the slow reference path `score_window` on the same features, rebuild
the detector's `WindowStats` (flag rate 0.0, uncertainty from the run's max probabilities) and apply `alarms` with the
run's calibrated thresholds. Compares PSI (absolute tolerance 1e-12, the existing score_window / psi_from_bins test),
exceed counts and alarm decisions (exactly, except batches where a feature's threshold lies within that batch's
observed PSI discrepancy between the two paths; such batches are counted and reported). Also re-derives the reference proportions from the REF rows with `_proportions`.

    python -m experiments.psi_monitor_crosscheck --run RUN_DIR --workload W --monitor MONITOR_DIR --out REPORT.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from drift_detection import drift_psi
from pipeline.kernel import monitor
from pipeline.workload.ingest import open_stream
from pipeline.workload.reader import Workload


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True), p.add_argument('--workload', required=True)
    p.add_argument('--monitor', required=True), p.add_argument('--out', required=True)
    a = p.parse_args()
    run, w = Path(a.run), Workload(a.workload)
    reference, thresholds, calibration = monitor.load(a.monitor)
    names = calibration['features']
    X_ref, _ = monitor.features_only(w, 'TRAIN', names, max_rank=calibration['reference_rows'])
    edges = w.schema['binning']['edges']
    reference_equal = all(np.array_equal(reference[n]['expected'],
                                         drift_psi._proportions(drift_psi._clean(X_ref[:, j]), np.asarray(edges[n])))
                          for j, n in enumerate(names))
    psi = np.load(run / 'psi.npy')
    scores = np.load(run / 'max_probability.npy')
    events = [json.loads(line) for line in (run / 'events.jsonl').read_text().splitlines()]
    T = np.asarray(list(thresholds.psi_feat.values()))
    max_err, ties, compared, mismatches = 0.0, 0, 0, []
    for batch, event in zip(open_stream(w, names), events):
        slow = drift_psi.score_window(reference, pd.DataFrame(batch.X, columns=names)).to_numpy()
        max_err = max(max_err, float(np.nanmax(np.abs(psi[batch.t] - slow))))
        rows = slice(batch.offset, batch.offset + len(batch.row_uid))
        stats = drift_psi.WindowStats(slow, 0.0, float((scores[rows].astype(np.float64) < calibration['config']['confidence'])
                                                       .mean()), np.nan, np.nan, len(slow))
        err = float(np.nanmax(np.abs(psi[batch.t] - slow)))
        if err > 0 and np.any(np.abs(slow - T) <= err):          # the two paths differ near a threshold
            ties += 1
            continue
        compared += 1
        fired = drift_psi.alarms(stats, thresholds)
        got = event['signals']
        if (got['alarm'], got['psi_k'], got['alarm_psi'], got['alarm_uncertain']) != \
                (bool(fired['any']), int(fired['k']), bool(fired['psi']), bool(fired['uncertain'])):
            mismatches.append(batch.t)
    report = {'run': str(run), 'batches': len(events), 'reference_equals_proportions': bool(reference_equal),
              'psi_max_abs_error': max_err, 'psi_within_1e-12': max_err <= 1e-12,
              'decisions_compared': compared, 'batches_skipped_threshold_within_discrepancy': ties,
              'decision_mismatches': mismatches,
              'alarm_batches': [e['t'] for e in events if e['signals']['alarm']],
              'all_passed': bool(reference_equal and max_err <= 1e-12 and not mismatches)}
    Path(a.out).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))
    return 0 if report['all_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
