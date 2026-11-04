"""Compare the selected classifier and baseline on matched drift windows."""
import argparse
import gc
import json
import resource
import sys
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np

from drift_detection.drift_psi import Pool, WindowStats, alarms, bin_indices, bootstrap_take, calibrate, psi_from_bins
from experiments.controlled_drift_check import paired_windows
from experiments.model_search import _probabilities
from experiments.random_forest_baseline import _app_partition_signature
from pipeline.app_partitioning import AppDisjointPartitions
from pipeline.classifier import BaselineClassifier


def _pools(parts, apps, reference, model, unseen, *, calibration=False):
    """Score one model at a time to avoid retaining two large forests in memory."""
    keys = (0, 1) if calibration else ('benign', 'seen', 'unseen')
    values = {key: {'bins': [], 'apps': [], 'probabilities': []} for key in keys}
    for batch in parts._batches(apps, 10000):
        x = batch.features.to_numpy(dtype=np.float32)
        probabilities = _probabilities(model, x)
        bins = bin_indices(reference, batch.features)
        label = batch.labels.to_numpy()
        is_unseen = batch.metadata.family.isin(unseen).to_numpy()
        if calibration and is_unseen.any():
            raise ValueError('unseen family present in detector calibration')
        masks = ({0: label == 0, 1: label == 1} if calibration else
                 {'benign': label == 0, 'seen': (label == 1) & ~is_unseen,
                  'unseen': (label == 1) & is_unseen})
        for key, mask in masks.items():
            if mask.any():
                entry = values[key]
                entry['bins'].append(bins[mask])
                entry['probabilities'].append(probabilities[mask])
                entry['apps'].extend(batch.metadata.loc[mask, 'app_id'].astype(str))
        if batch.batch_id % 25 == 0:
            print(f"{'Calibration' if calibration else 'Replay'} batch {batch.batch_id}", flush=True)
    pools = {}
    for key, entry in values.items():
        if not entry['bins']:
            raise ValueError(f'no data for group {key}')
        bins, app_ids = np.concatenate(entry['bins']), np.asarray(entry['apps'], dtype=object)
        y = np.full(len(app_ids), key not in (0, 'benign'))
        family = np.full(len(app_ids), str(key), dtype=object)
        pools[key] = Pool(bins, np.concatenate(entry['probabilities']), y, family, app_ids)
    return pools


def calibrate_both(reference, baseline, selected, selected_threshold, seed=42):
    """Fit model-specific alarms on identical no-change bootstrap windows."""
    rng = np.random.default_rng(seed)
    stats = {'baseline': [], 'selected': []}
    for _ in range(600):
        bi = bootstrap_take(baseline[0], 9000, rng, 200)
        ai = bootstrap_take(baseline[1], 1000, rng, 200)
        bins = np.concatenate((baseline[0].B[bi], baseline[1].B[ai]))
        psi = psi_from_bins(reference, bins)
        for name, pool, threshold in (('baseline', baseline, 0.5),
                                      ('selected', selected, selected_threshold)):
            p = np.concatenate((pool[0].P[bi], pool[1].P[ai]))
            stats[name].append(WindowStats(psi, float((p > threshold).mean()),
                                           float((np.maximum(p, 1-p) < 0.8).mean()),
                                           float('nan'), float('nan'), len(p)))
    return {key: calibrate(reference, v) for key, v in stats.items()}


def score(reference, thresholds, windows, decision_threshold):
    bins = np.concatenate([pool.B[ix] for pool, ix in windows])
    p = np.concatenate([pool.P[ix] for pool, ix in windows])
    stats = WindowStats(psi_from_bins(reference, bins), float((p > decision_threshold).mean()),
                        float((np.maximum(p, 1-p) < 0.8).mean()), float('nan'), float('nan'), len(p))
    fired = alarms(stats, thresholds)
    return {'alarm': bool(fired['any']), 'psi_alarm': bool(fired['psi']),
            'flag_alarm': bool(fired['flag']), 'uncertainty_alarm': bool(fired['uncertain']),
            'psi_mean': stats.psi_mean, 'flag_rate': stats.flag_rate, 'uncertain_rate': stats.uncertain}


def run(sweep_dir, calibration_dir, data, baseline_path, output):
    sweep, cal_dir, output = Path(sweep_dir), Path(calibration_dir), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    summary = json.loads((sweep / 'summary.json').read_text())
    assign = json.loads((sweep / 'app_assignments.json').read_text())
    reference = json.loads((cal_dir / 'reference.json').read_text())
    parts = AppDisjointPartitions(data, seed=summary['seed'])
    signature = _app_partition_signature(data, parts)
    if signature != summary['dataset_signature']:
        raise ValueError('dataset or model training split differs from the search')
    train, validation, cal, replay = (set(assign[k]) for k in
                                      ('train_apps', 'validation_apps', 'detector_calibration_apps', 'replay_apps'))
    if train != parts.training_apps or (validation | cal | replay) != parts.replay_apps:
        raise ValueError('app assignments do not cover the expected splits')
    if any(a & b for i, a in enumerate((train, validation, cal, replay))
           for b in (train, validation, cal, replay)[i + 1:]):
        raise ValueError('app partitions overlap')
    unseen = set(assign['unseen_families'])
    baseline = BaselineClassifier.load(baseline_path)
    if baseline.app_partition_signature != signature:
        raise ValueError('baseline model does not match dataset')
    winner = summary['selected']
    threshold = winner['threshold']
    print(f"Scoring baseline calibration apps ({len(cal)}) and replay apps ({len(replay)})", flush=True)
    base_cal = _pools(parts, cal, reference, baseline, unseen, calibration=True)
    base = _pools(parts, replay, reference, baseline, unseen)
    if winner['name'] == 'random_forest_default':
        selected_cal, sel = base_cal, base
        del baseline
    else:
        del baseline
        gc.collect()
        selected = joblib.load(winner['model_path'])
        if winner['name'] == 'lightgbm_default':
            selected = selected['model']
        print(f"Scoring {winner['name']} calibration and replay apps", flush=True)
        selected_cal = _pools(parts, cal, reference, selected, unseen, calibration=True)
        sel = _pools(parts, replay, reference, selected, unseen)
        del selected
        gc.collect()
    for left, right in ((base_cal, selected_cal), (base, sel)):
        for key in left:
            if not np.array_equal(left[key].app, right[key].app) or not np.array_equal(left[key].B, right[key].B):
                raise ValueError('model scores are not aligned on the same replay rows')
    thresholds = calibrate_both(reference, base_cal, selected_cal, threshold)
    del base_cal, selected_cal
    mapping = {id(base[key]): sel[key] for key in base}
    rows = []
    for index, (control, shifted) in enumerate(paired_windows(base['benign'], base['seen'], base['unseen'])):
        def convert(windows):
            return [(mapping[id(pool)], ix) for pool, ix in windows]
        rows.append({'pair': index,
                     'baseline': {'control': score(reference, thresholds['baseline'], control, 0.5),
                                  'unseen': score(reference, thresholds['baseline'], shifted, 0.5)},
                     'selected': {'control': score(reference, thresholds['selected'], convert(control), threshold),
                                  'unseen': score(reference, thresholds['selected'], convert(shifted), threshold)}})
    if not rows:
        raise ValueError('insufficient flows for matched windows')
    def metrics(name):
        return {'control_alarms': sum(row[name]['control']['alarm'] for row in rows),
                'unseen_alarms': sum(row[name]['unseen']['alarm'] for row in rows),
                'unseen_only_alarms': sum(row[name]['unseen']['alarm'] and not row[name]['control']['alarm'] for row in rows)}
    result = {'selected_model': winner['name'], 'selected_threshold': threshold,
              'training_apps': len(train), 'validation_apps': len(validation),
              'detector_calibration_apps': len(cal), 'replay_apps': len(replay),
              'unseen_families': sorted(unseen), 'matched_pairs': len(rows),
              'control_composition': {'benign': 9000, 'seen_adware': 1000, 'unseen_adware': 0},
              'unseen_composition': {'benign': 9000, 'seen_adware': 500, 'unseen_adware': 500},
              'baseline': metrics('baseline'), 'selected': metrics('selected'),
              'peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)),
              'limitations': ['The detector calibration set contains few adware apps and cannot represent all seen families.',
                              'One split, seed, unseen family and 25 matched pairs; apps may recur across windows.',
                              'The replay has been examined in earlier experiments; it is not a fresh untouched test.',
                              'Windows are constructed from shuffled app chunks rather than a natural chronological stream.',
                              'Threshold selection used separate validation apps; detector thresholds were calibrated separately.']}
    for key in thresholds:
        (output / f'{key}_thresholds.json').write_text(json.dumps(asdict(thresholds[key]), indent=2, allow_nan=False) + '\n')
    (output / 'windows.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
    (output / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep-dir', required=True)
    parser.add_argument('--calibration-dir', default='results/real_drift_check_20261103')
    parser.add_argument('--data', default='data-cleaning/output/flows_sorted.parquet')
    parser.add_argument('--baseline', default='results/app_disjoint.joblib')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run(args.sweep_dir, args.calibration_dir, args.data, args.baseline, args.output)


if __name__ == '__main__':
    main()
