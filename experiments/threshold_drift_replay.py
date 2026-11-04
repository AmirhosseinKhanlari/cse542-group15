"""Calibrate and replay the selected unweighted Random Forest at threshold 0.20."""
import argparse
import gc
import hashlib
import json
import resource
import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from drift_detection.drift_psi import WindowStats, bootstrap_take, calibrate, fit_reference, psi_from_bins
from experiments.adware_coverage_check import watchdog
from experiments.random_forest_baseline import _app_partition_signature
from experiments.selected_model_drift import _pools
from pipeline.app_partitioning import AppDisjointPartitions
from pipeline.classifier import BaselineClassifier, ThresholdClassifier
from pipeline.drift_adapter import CalibratedDriftAdapter


def verify_assignments(parts, assignments):
    groups = [set(assignments[k]) for k in ('train_apps', 'validation_apps', 'detector_calibration_apps', 'replay_apps')]
    if any(a & b for i, a in enumerate(groups) for b in groups[i + 1:]):
        raise ValueError('app partitions overlap')
    train, validation, calibration, replay = groups
    if train != parts.training_apps or validation | calibration | replay != parts.replay_apps:
        raise ValueError('assignments do not match model partition')
    if not calibration or not replay:
        raise ValueError('calibration and replay must be nonempty')
    return train, calibration, replay


def training_reference(parts, model, seed):
    """Reservoir sampling by random keys, from training apps only."""
    rng = np.random.default_rng(seed)
    names = list(model.feature_names)
    limits = {0: 36000, 1: 4000}
    reservoir = {label: (np.empty((0, len(names)), dtype=np.float32), np.empty(0)) for label in limits}
    for batch in parts.training_batches(10000):
        labels = batch.labels.to_numpy()
        for label in limits:
            values = batch.features.loc[labels == label].to_numpy(dtype=np.float32)
            old, oldkeys = reservoir[label]
            keys = np.concatenate((oldkeys, rng.random(len(values))))
            values = np.concatenate((old, values))
            if len(keys) > limits[label]:
                keep = np.argpartition(keys, -limits[label])[-limits[label]:]
                values, keys = values[keep], keys[keep]
            reservoir[label] = values, keys
    if any(len(reservoir[k][0]) < limits[k] for k in limits):
        raise ValueError('insufficient training flows for reference')
    frame = pd.DataFrame(np.concatenate([reservoir[0][0], reservoir[1][0]]), columns=names)
    return fit_reference(frame, names)


def calibrate_thresholds(reference, pools, seed, threshold=0.2, window_count=600):
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(window_count):
        bi = bootstrap_take(pools[0], 9000, rng, 200)
        ai = bootstrap_take(pools[1], 1000, rng, 200)
        bins = np.concatenate((pools[0].B[bi], pools[1].B[ai]))
        probs = np.concatenate((pools[0].P[bi], pools[1].P[ai]))
        null.append(WindowStats(psi_from_bins(reference, bins), float((probs > threshold).mean()),
                                float((np.maximum(probs, 1 - probs) < 0.8).mean()),
                                float('nan'), float('nan'), len(probs)))
    return calibrate(reference, null)


def observed_counts(values):
    """Exclude unused categorical levels from app and family summaries."""
    return {str(key): int(count) for key, count in values.value_counts().items() if count}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run(data, model_path, sweep_dir, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    threading.Thread(target=watchdog, daemon=True).start()
    sweep = Path(sweep_dir)
    prior = json.loads((sweep / 'summary.json').read_text())
    assignments = json.loads((sweep / 'app_assignments.json').read_text())
    parts = AppDisjointPartitions(data, seed=prior['seed'])
    signature = _app_partition_signature(data, parts)
    model = BaselineClassifier.load(model_path)
    if signature != prior['dataset_signature'] or signature != model.app_partition_signature:
        raise ValueError('model, dataset and app split signatures differ')
    train, calibration, replay = verify_assignments(parts, assignments)
    unseen = set(assignments['unseen_families'])
    classifier = ThresholdClassifier(model, 0.2)
    print('Fitting training reference', flush=True)
    reference = training_reference(parts, model, 42)
    if not reference:
        raise ValueError('empty reference')
    print('Scoring independent calibration apps', flush=True)
    pools = _pools(parts, calibration, reference, model, unseen, calibration=True)
    counts = {str(label): int(pools[label].n) for label in (0, 1)}
    thresholds = calibrate_thresholds(reference, pools, seed=42)
    del pools
    gc.collect()
    (output / 'reference.json').write_text(json.dumps(reference, indent=2, allow_nan=False) + '\n')
    (output / 'thresholds.json').write_text(json.dumps(asdict(thresholds), indent=2, allow_nan=False) + '\n')
    (output / 'assignments.json').write_text(json.dumps(assignments, indent=2) + '\n')
    cached_probs = None
    detector = CalibratedDriftAdapter(reference, thresholds, lambda _: cached_probs, retain_history=False)
    matrix = np.zeros((2, 2), dtype=np.int64)
    rows = []
    inference_seconds = 0.0
    print('Replaying chronological batches', flush=True)
    for batch in parts._batches(replay, 10000):
        start = time.perf_counter()
        cached_probs = classifier.predict_adware_probability(batch.features)
        predictions = (cached_probs > classifier.threshold).astype(int)
        inference_seconds += time.perf_counter() - start
        # Only features and predictions are supplied; truth and metadata remain evaluation-only.
        drift = detector.check(batch.batch_id, batch.features, predictions)
        labels = batch.labels.to_numpy()
        matrix_batch = confusion_matrix(labels, predictions, labels=[0, 1])
        matrix += matrix_batch
        meta = batch.metadata
        families = observed_counts(meta.family)
        apps = observed_counts(meta.app_id)
        row = {'batch_id': batch.batch_id, 'flows': len(labels),
               'start_timestamp': str(meta.timestamp.iloc[0]), 'end_timestamp': str(meta.timestamp.iloc[-1]),
               'predicted_adware': int(predictions.sum()), 'adware_labels': int(labels.sum()),
               'confusion_matrix': matrix_batch.tolist(), 'apps': apps, 'families': families,
               'unseen_family_flows': int(meta.family.isin(unseen).sum()),
               'detected': drift.detected, 'measurements': drift.measurements}
        rows.append(row)
        if batch.batch_id % 20 == 0:
            print(f'Replayed batch {batch.batch_id}', flush=True)
    full = [r for r in rows if r['flows'] == 10000]
    tn, fp, fn, tp = matrix.ravel().tolist()
    summary = {'model': str(model_path), 'model_sha256': file_sha256(model_path),
               'dataset_signature': signature, 'threshold': 0.2, 'threshold_rule': 'probability > threshold',
               'train_apps': len(train), 'calibration_apps': len(calibration), 'replay_apps': len(replay),
               'unseen_families': sorted(unseen), 'calibration_flows_by_class': counts,
               'reference_sample': {'benign': 36000, 'adware': 4000},
               'calibration': {'bootstrap_windows': 600, 'window_size': 10000, 'benign': 9000, 'adware': 1000, 'seed': 42},
               'replay_flows': int(matrix.sum()), 'replay_batches': len(rows), 'full_batches': len(full),
               'full_batch_alarms': sum(r['detected'] for r in full),
               'full_batches_with_unseen': sum(r['unseen_family_flows'] > 0 for r in full),
               'full_alarms_with_unseen': sum(r['detected'] and r['unseen_family_flows'] > 0 for r in full),
               'full_batches_without_unseen': sum(r['unseen_family_flows'] == 0 for r in full),
               'full_alarms_without_unseen': sum(r['detected'] and r['unseen_family_flows'] == 0 for r in full),
               'confusion_matrix': matrix.tolist(), 'accuracy': (tn + tp) / matrix.sum(),
               'precision': tp / (tp + fp) if tp + fp else 0, 'recall': tp / (tp + fn) if tp + fn else 0,
               'inference_seconds': inference_seconds, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               'limitations': ['Calibration uses bootstrap windows with an assumed 90/10 class mix, not independently validated no-change traffic.',
                   'Chronological replay changes in class mix and other properties; alarms without Selfmite are not automatically false alarms.',
                   'Last partial batch differs from calibration window size; excluded from full-window counts.',
                   'Training apps may have future timestamps relative to replay; replay was previously examined.',
                   'No retraining or operational decision engine is run.']}
    (output / 'windows.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data-cleaning/output/flows_sorted.parquet')
    parser.add_argument('--model', default='results/app_disjoint.joblib')
    parser.add_argument('--sweep-dir', default='results/model_sweep_20261103')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run(args.data, args.model, args.sweep_dir, args.output)


if __name__ == '__main__':
    main()
