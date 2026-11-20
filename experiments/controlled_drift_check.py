"""Compare matched real-flow windows using existing model and calibration artifacts."""
import argparse
import hashlib
import json
import resource
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from drift_detection.drift_psi import Pool, SequentialStream, Thresholds, WindowStats, alarms, bin_indices, psi_from_bins
from experiments.random_forest_baseline import _app_partition_signature
from pipeline.app_groups import DEFAULT_PATH, AppGroups
from pipeline.classifier import BaselineClassifier


def paired_windows(benign, seen, unseen, *, seed=42, window_size=10000):
    """Yield paired windows, reusing flows within a pair but never across pairs."""
    if window_size <= 0 or window_size % 20:
        raise ValueError('window_size must be a positive multiple of 20')
    rng = np.random.default_rng(seed)
    streams = [SequentialStream(pool, rng, chunk=200) for pool in (benign, seen, unseen)]
    n_benign, n_seen, n_unseen = window_size * 9 // 10, window_size // 10, window_size // 20
    while True:
        bi, si, ui = (streams[0].take(n_benign), streams[1].take(n_seen), streams[2].take(n_unseen))
        if any(ix is None for ix in (bi, si, ui)):
            return
        yield ([(benign, bi), (seen, si)],
               [(benign, bi), (seen, si[:n_seen - n_unseen]), (unseen, ui)])


def score_parts(reference, thresholds, parts):
    """Use the calibrated adapter's hard-label convention without exposing labels."""
    bins = np.concatenate([pool.B[ix] for pool, ix in parts])
    probabilities = np.concatenate([pool.P[ix] for pool, ix in parts])
    stats = WindowStats(
        psi_from_bins(reference, bins), float((probabilities > 0.5).mean()),
        float((np.maximum(probabilities, 1 - probabilities) < 0.8).mean()),
        float('nan'), float('nan'), len(probabilities),
    )
    alarm = alarms(stats, thresholds)
    return {'alarm': bool(alarm['any']), 'alarm_psi': bool(alarm['psi']),
            'alarm_flag': bool(alarm['flag']), 'alarm_uncertain': bool(alarm['uncertain']),
            'psi_mean': stats.psi_mean, 'flag_rate': stats.flag_rate,
            'uncertain_rate': stats.uncertain, 'features_over_threshold': alarm['k']}


def run_check(data, model_path, calibration_dir, output, *, seed=42, groups_path=DEFAULT_PATH):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    data, calibration_dir = Path(data), Path(calibration_dir)
    prior = json.loads((calibration_dir / 'summary.json').read_text())
    assignments = json.loads((calibration_dir / 'app_assignments.json').read_text())
    reference = json.loads((calibration_dir / 'reference.json').read_text())
    thresholds = Thresholds(**json.loads((calibration_dir / 'thresholds.json').read_text()))
    if (prior['seed'] != seed or prior['calibration_window_size'] != 10000
            or prior['calibration_adware_share'] != 0.1 or prior['calibration_confidence'] != 0.8):
        raise ValueError('prior calibration configuration does not match this experiment')
    if list(reference) != list(thresholds.psi_feat):
        raise ValueError('reference and threshold feature order differs')
    app_groups = AppGroups.load(groups_path)
    if app_groups.settings.get('partition_seed') != seed:
        raise ValueError('app groups were built with a different partition seed')
    parts = app_groups.partitions(data)
    model = BaselineClassifier.load(model_path)
    if getattr(model, 'app_partition_signature', None) != _app_partition_signature(data, parts):
        raise ValueError('saved model does not match this dataset and training split')
    # These thresholds were calibrated on 2026-11-03, before the held-out apps were split, so
    # calibration here means validation + detector calibration apps together.
    training, replay = app_groups.training, app_groups.replay
    calibration = app_groups.validation | app_groups.detector_calibration
    if set(assignments['calibration']) != calibration:
        raise ValueError('saved calibration artifacts were made with different calibration apps')
    unseen_families = set(prior['unseen_families'])
    if not unseen_families or unseen_families != set(parts.summary['unseen_replay_families']):
        raise ValueError('unseen family assignments do not match the saved split')
    if not set(reference).issubset(model.feature_names):
        raise ValueError('reference has features outside the model schema')
    for batch in pq.ParquetFile(data).iter_batches(
            batch_size=65536, columns=['app_id', 'family', 'y'], use_threads=False):
        metadata = batch.to_pandas()
        invalid = metadata['app_id'].isin(calibration) & metadata['family'].isin(unseen_families)
        if invalid.any():
            raise ValueError('unseen-family apps must not be used for calibration')
    print(f'Loading replay flows: {len(replay)} replay apps; {len(calibration)} separate calibration apps', flush=True)

    # Store only compact bin indices, probabilities, and app IDs, not full features.
    groups = {key: {'bins': [], 'probs': [], 'apps': []} for key in ('benign', 'seen', 'unseen')}
    for batch in parts._batches(replay, 10000):
        probabilities = model.predict_adware_probability(batch.features).to_numpy()
        bins = bin_indices(reference, batch.features)
        y = batch.labels.to_numpy()
        unseen_mask = batch.metadata.family.isin(unseen_families).to_numpy()
        masks = {'benign': y == 0, 'seen': (y == 1) & ~unseen_mask,
                 'unseen': (y == 1) & unseen_mask}
        for key, mask in masks.items():
            if mask.any():
                groups[key]['bins'].append(bins[mask])
                groups[key]['probs'].append(probabilities[mask])
                groups[key]['apps'].extend(batch.metadata.loc[mask, 'app_id'].astype(str))
        if batch.batch_id % 25 == 0:
            print(f'Prepared replay batch {batch.batch_id}', flush=True)
    pools = {}
    for key, values in groups.items():
        if not values['probs']:
            raise ValueError(f'no {key} replay flows available')
        probabilities = np.concatenate(values['probs'])
        app_ids = np.asarray(values['apps'], dtype=object)
        pools[key] = Pool(np.concatenate(values['bins']), probabilities,
                          np.full(len(probabilities), key != 'benign'),
                          np.full(len(probabilities), key, dtype=object), app_ids)
    del groups
    rows = []
    for index, (control, shifted) in enumerate(paired_windows(
            pools['benign'], pools['seen'], pools['unseen'], seed=seed)):
        rows.append({'pair': index, 'control': score_parts(reference, thresholds, control),
                     'unseen': score_parts(reference, thresholds, shifted)})
    if not rows:
        raise ValueError('insufficient disjoint flows for a matched pair of windows')
    control_alarms = sum(r['control']['alarm'] for r in rows)
    shifted_alarms = sum(r['unseen']['alarm'] for r in rows)
    summary = {
        'seed': seed, 'dataset_sha256': model.app_partition_signature['dataset_sha256'],
        'model_training_app_signature': model.app_partition_signature['training_apps_sha256'],
        'calibration_artifacts': str(calibration_dir),
        'reference_sha256': hashlib.sha256((calibration_dir / 'reference.json').read_bytes()).hexdigest(),
        'thresholds_sha256': hashlib.sha256((calibration_dir / 'thresholds.json').read_bytes()).hexdigest(),
        'training_apps': len(training),
        'calibration_apps': len(calibration), 'replay_apps': len(replay),
        'unseen_families': sorted(unseen_families), 'window_size': 10000,
        'control_composition': {'benign': 9000, 'seen_adware': 1000, 'unseen_adware': 0},
        'shifted_composition': {'benign': 9000, 'seen_adware': 500, 'unseen_adware': 500},
        'matched_window_pairs': len(rows), 'control_alarms': control_alarms,
        'control_alarm_rate': control_alarms / len(rows), 'unseen_alarms': shifted_alarms,
        'unseen_alarm_rate': shifted_alarms / len(rows),
        'control_and_unseen_alarm': sum(r['control']['alarm'] and r['unseen']['alarm'] for r in rows),
        'control_only_alarm': sum(r['control']['alarm'] and not r['unseen']['alarm'] for r in rows),
        'unseen_only_alarm': sum(r['unseen']['alarm'] and not r['control']['alarm'] for r in rows),
        'peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)),
        'limitations': ['One split, seed, held-out family and model.',
                        'Windows share 95% of their flows within each pair; different pairs do not reuse flows but may share apps.',
                        'Replay windows are constructed from shuffled, time-ordered app chunks, not a naturally chronological stream.',
                        'No-change means the controlled seen-family mixture; app/family composition may still vary.',
                        'Calibration artifacts were selected before this evaluation and are not re-fitted on replay.'],
    }
    with (output / 'summary.json').open('x') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write('\n')
    with (output / 'windows.json').open('x') as f:
        json.dump(rows, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data-cleaning/output/flows_sorted.parquet')
    parser.add_argument('--model', default='results/app_disjoint.joblib')
    parser.add_argument('--calibration-dir', default='results/real_drift_check_20261103')
    parser.add_argument('--output', required=True, help='new output directory')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--app-groups', default=str(DEFAULT_PATH))
    args = parser.parse_args()
    run_check(args.data, args.model, args.calibration_dir, args.output, seed=args.seed,
              groups_path=args.app_groups)


if __name__ == '__main__':
    main()
