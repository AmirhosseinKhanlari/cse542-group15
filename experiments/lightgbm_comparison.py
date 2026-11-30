"""Compare LightGBM and the saved Random Forest on identical held-out windows."""
import argparse
import hashlib
import json
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix

from drift_detection.drift_psi import Pool, WindowStats, bin_indices, bootstrap_take, calibrate, psi_from_bins
from experiments.controlled_drift_check import paired_windows, score_parts
from experiments.random_forest_baseline import _app_partition_signature
from pipeline.app_groups import DEFAULT_PATH, AppGroups
from pipeline.classifier import BaselineClassifier


def _make_pools(groups):
    """Make aligned pools; feature bins and app order are shared by both models."""
    rf_pools, lgb_pools = {}, {}
    for key, group in groups.items():
        if not group['bins']:
            raise ValueError(f'no {key} flows available')
        bins = np.concatenate(group['bins'])
        apps = np.asarray(group['apps'], dtype=object)
        rf = np.concatenate(group['rf'])
        lgb = np.concatenate(group['lightgbm'])
        labels = np.full(len(apps), key not in ('benign', 0))
        family = np.full(len(apps), str(key), dtype=object)
        rf_pools[key] = Pool(bins, rf, labels, family, apps)
        lgb_pools[key] = Pool(bins, lgb, labels, family, apps)
    return rf_pools, lgb_pools


def _append_batch(groups, batch, reference, rf, lgb, masks):
    features = batch.features.to_numpy(dtype=np.float32)
    start = time.perf_counter()
    rf_probability = rf.predict_adware_probability(batch.features).to_numpy()
    rf_seconds = time.perf_counter() - start
    start = time.perf_counter()
    light_probability = lgb.predict_proba(features)[:, 1]
    light_seconds = time.perf_counter() - start
    probabilities = {'rf': rf_probability, 'lightgbm': light_probability}
    timings = {'rf': rf_seconds, 'lightgbm': light_seconds}
    bins = bin_indices(reference, batch.features)
    for key, mask in masks.items():
        if mask.any():
            groups[key]['bins'].append(bins[mask])
            for name, values in probabilities.items():
                groups[key][name].append(values[mask])
            groups[key]['apps'].extend(batch.metadata.loc[mask, 'app_id'].astype(str))
    return probabilities, timings


def _new_groups(keys):
    return {key: {'bins': [], 'apps': [], 'rf': [], 'lightgbm': []} for key in keys}


def calibrate_models(reference, rf_pools, lgb_pools, training_rows, seed):
    """Use identical app-bootstrap draws and the original reference sampling RNG state."""
    rng = np.random.default_rng(seed)
    # The reference sample in the existing diagnostic consumed one random key per
    # training row before calibration. Advancing reproduces its bootstrap draws.
    rng.random(training_rows)
    null = {'rf': [], 'lightgbm': []}
    for _ in range(600):
        bi = bootstrap_take(rf_pools[0], 9000, rng, 200)
        ai = bootstrap_take(rf_pools[1], 1000, rng, 200)
        bins = np.concatenate((rf_pools[0].B[bi], rf_pools[1].B[ai]))
        psi = psi_from_bins(reference, bins)
        for name, pools in (('rf', rf_pools), ('lightgbm', lgb_pools)):
            p = np.concatenate((pools[0].P[bi], pools[1].P[ai]))
            null[name].append(WindowStats(psi, float((p > 0.5).mean()),
                                          float((np.maximum(p, 1-p) < 0.8).mean()),
                                          float('nan'), float('nan'), len(p)))
    return {name: calibrate(reference, stats) for name, stats in null.items()}


def _matches(original, reproduced):
    for name in ('psi_feat', 'psi_m', 'flag_lo', 'flag_hi', 'unc_hi'):
        left, right = getattr(original, name), getattr(reproduced, name)
        if isinstance(left, dict):
            if list(left) != list(right) or not np.allclose(list(left.values()), list(right.values()), rtol=1e-12, atol=1e-12):
                return False
        elif not np.isclose(left, right, rtol=1e-12, atol=1e-12):
            return False
    return True


def run_comparison(data, rf_path, calibration_dir, rf_windows_path, output, *, seed=42, groups_path=DEFAULT_PATH):
    from pipeline.optional import require
    lgb = require('lightgbm', 'lightgbm', 'the LightGBM comparison')

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    data, calibration_dir = Path(data), Path(calibration_dir)
    prior = json.loads((calibration_dir / 'summary.json').read_text())
    assignments = json.loads((calibration_dir / 'app_assignments.json').read_text())
    reference = json.loads((calibration_dir / 'reference.json').read_text())
    from drift_detection.drift_psi import Thresholds
    original_thresholds = Thresholds(**json.loads((calibration_dir / 'thresholds.json').read_text()))
    previous_windows = json.loads(Path(rf_windows_path).read_text())
    if (prior['seed'] != seed or prior['calibration_window_size'] != 10000
            or prior['calibration_adware_share'] != 0.1 or prior['calibration_confidence'] != 0.8
            or prior['calibration_bootstrap_windows'] != 600):
        raise ValueError('calibration settings do not match the comparison')
    app_groups = AppGroups.load(groups_path)
    if app_groups.settings.get('partition_seed') != seed:
        raise ValueError('app groups were built with a different partition seed')
    parts = app_groups.partitions(data)
    rf = BaselineClassifier.load(rf_path)
    signature = _app_partition_signature(data, parts)
    if getattr(rf, 'app_partition_signature', None) != signature:
        raise ValueError('Random Forest does not match dataset and training apps')
    # These thresholds were calibrated on 2026-11-03, before the held-out apps were split, so
    # calibration here means validation + detector calibration apps together.
    train, replay = app_groups.training, app_groups.replay
    cal = app_groups.validation | app_groups.detector_calibration
    if set(assignments['calibration']) != cal:
        raise ValueError('saved calibration artifacts were made with different calibration apps')
    unseen = set(prior['unseen_families'])
    if not unseen or unseen != set(parts.summary['unseen_replay_families']):
        raise ValueError('unseen family assignments do not match')
    if list(reference) != list(original_thresholds.psi_feat) or not set(reference).issubset(rf.feature_names):
        raise ValueError('reference and threshold features do not match model')
    print(f'Preparing {parts.train_count:,} training flows for LightGBM', flush=True)
    x = np.empty((parts.train_count, len(rf.feature_names)), dtype=np.float32)
    y = np.empty(parts.train_count, dtype=np.int8)
    offset = 0
    for batch in parts.training_batches(10000):
        end = offset + len(batch.labels)
        x[offset:end] = batch.features.loc[:, list(rf.feature_names)].to_numpy(dtype=np.float32)
        y[offset:end] = batch.labels.to_numpy(dtype=np.int8)
        offset = end
    if offset != parts.train_count or set(np.unique(y)) != {0, 1}:
        raise ValueError('unexpected training count or classes')
    light = lgb.LGBMClassifier(n_estimators=100, random_state=seed, n_jobs=1, verbosity=-1)
    start = time.perf_counter()
    light.fit(x, y)
    train_seconds = time.perf_counter() - start
    del x, y
    if list(light.classes_) != [0, 1] or list(rf.model.classes_) != [0, 1]:
        raise ValueError('expected class order [0, 1]')
    model_file = output / 'lightgbm.joblib'
    joblib.dump({'model': light, 'feature_names': list(rf.feature_names),
                 'app_partition_signature': signature, 'lightgbm_version': lgb.__version__}, model_file)
    print(f'LightGBM trained in {train_seconds:.2f}s; scoring calibration apps', flush=True)

    groups = _new_groups((0, 1))
    for batch in parts._batches(cal, 10000):
        labels = batch.labels.to_numpy()
        if batch.metadata.family.isin(unseen).any():
            raise ValueError('unseen family occurs in calibration')
        _append_batch(groups, batch, reference, rf, light, {0: labels == 0, 1: labels == 1})
    rf_cal, lgb_cal = _make_pools(groups)
    del groups
    thresholds = calibrate_models(reference, rf_cal, lgb_cal, parts.train_count, seed)
    if not _matches(original_thresholds, thresholds['rf']):
        raise ValueError('recomputed Random Forest thresholds differ from stored calibration')
    del rf_cal, lgb_cal
    print('Both detectors calibrated on the same bootstrap windows; scoring held-out replay', flush=True)

    groups = _new_groups(('benign', 'seen', 'unseen'))
    matrices = {key: np.zeros((2, 2), dtype=np.int64) for key in ('rf', 'lightgbm')}
    family_counts = {name: {'seen_total': 0, 'seen_correct': 0, 'unseen_total': 0, 'unseen_correct': 0}
                     for name in matrices}
    replay_rows = 0
    inference_seconds = {'rf': 0.0, 'lightgbm': 0.0}
    for batch in parts._batches(replay, 10000):
        labels = batch.labels.to_numpy()
        unseen_mask = batch.metadata.family.isin(unseen).to_numpy()
        masks = {'benign': labels == 0, 'seen': (labels == 1) & ~unseen_mask,
                 'unseen': (labels == 1) & unseen_mask}
        probabilities, timings = _append_batch(groups, batch, reference, rf, light, masks)
        for name, values in probabilities.items():
            inference_seconds[name] += timings[name]
            pred = (values > 0.5).astype(np.int8)
            matrices[name] += confusion_matrix(labels, pred, labels=[0, 1])
            for family in ('seen', 'unseen'):
                family_counts[name][f'{family}_total'] += int(masks[family].sum())
                family_counts[name][f'{family}_correct'] += int((pred[masks[family]] == 1).sum())
        replay_rows += len(labels)
        if batch.batch_id % 25 == 0:
            print(f'Scored replay batch {batch.batch_id}', flush=True)
    rf_pools, lgb_pools = _make_pools(groups)
    del groups
    mapping = {id(rf_pools[key]): lgb_pools[key] for key in rf_pools}
    rows = []
    for index, (control, shifted) in enumerate(paired_windows(rf_pools['benign'], rf_pools['seen'], rf_pools['unseen'], seed=seed)):
        def convert(parts):
            return [(mapping[id(pool)], ix) for pool, ix in parts]
        row = {'pair': index,
               'rf': {'control': score_parts(reference, thresholds['rf'], control),
                      'unseen': score_parts(reference, thresholds['rf'], shifted)},
               'lightgbm': {'control': score_parts(reference, thresholds['lightgbm'], convert(control)),
                            'unseen': score_parts(reference, thresholds['lightgbm'], convert(shifted))}}
        if index >= len(previous_windows):
            raise ValueError('comparison created extra matched windows')
        for condition in ('control', 'unseen'):
            for key, old in previous_windows[index][condition].items():
                if not np.isclose(row['rf'][condition][key], old, rtol=1e-12, atol=1e-12):
                    raise ValueError(f'previous Random Forest result differs at pair {index}: {key}')
        rows.append(row)
    if not rows or len(rows) != len(previous_windows):
        raise ValueError('comparison did not reproduce all previous matched windows')
    def metrics(name):
        (tn, fp), (fn, tp) = matrices[name].tolist()
        total = tn + fp + fn + tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        fc = family_counts[name]
        return {'confusion_matrix': [[tn, fp], [fn, tp]], 'accuracy': (tn + tp) / total,
                'replay_probability_inference_seconds': inference_seconds[name],
                'precision': p, 'recall': r, 'f1': 2*p*r/(p+r) if p+r else 0.0,
                'seen_adware_recall': fc['seen_correct']/fc['seen_total'] if fc['seen_total'] else None,
                'unseen_adware_recall': fc['unseen_correct']/fc['unseen_total'] if fc['unseen_total'] else None,
                'seen_adware_flows': fc['seen_total'], 'unseen_adware_flows': fc['unseen_total'],
                'control_alarms': sum(row[name]['control']['alarm'] for row in rows),
                'unseen_alarms': sum(row[name]['unseen']['alarm'] for row in rows),
                'unseen_only_alarms': sum(row[name]['unseen']['alarm'] and not row[name]['control']['alarm'] for row in rows)}
    summary = {'dataset_sha256': signature['dataset_sha256'], 'training_apps_sha256': signature['training_apps_sha256'],
               'reference_sha256': hashlib.sha256((calibration_dir / 'reference.json').read_bytes()).hexdigest(),
               'training_apps': len(train), 'calibration_apps': len(cal), 'replay_apps': len(replay),
               'training_flows': parts.train_count, 'replay_flows': replay_rows,
               'unseen_families': sorted(unseen), 'seed': seed, 'matched_pairs': len(rows),
               'lightgbm_version': lgb.__version__, 'lightgbm_parameters': {'n_estimators': 100, 'n_jobs': 1, 'random_state': seed, 'class_weight': None},
               'lightgbm_training_seconds': train_seconds,
               'peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)),
               'random_forest': metrics('rf'), 'lightgbm': metrics('lightgbm'),
               'limitations': ['One split, seed, unseen family and untuned LightGBM configuration.',
                               'Same 25 matched window pairs; each pair shares 95% of its flows and apps may repeat across pairs.',
                               'Both models calibrated separately on the same 600 bootstrap windows; calibration is not an independent false-alarm validation.',
                               'Replay app training times can precede or follow training apps; not a causal deployment evaluation.']}
    for name in ('rf', 'lightgbm'):
        with (output / f'{name}_thresholds.json').open('x') as f:
            json.dump(asdict(thresholds[name]), f, indent=2, allow_nan=False)
    with (output / 'summary.json').open('x') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    with (output / 'windows.json').open('x') as f:
        json.dump(rows, f, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data-cleaning/output/flows_sorted.parquet')
    parser.add_argument('--rf-model', default='results/app_disjoint.joblib')
    parser.add_argument('--calibration-dir', default='results/real_drift_check_20261103')
    parser.add_argument('--rf-windows', default='results/controlled_drift_check_20261103/windows.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--app-groups', default=str(DEFAULT_PATH))
    args = parser.parse_args()
    run_comparison(args.data, args.rf_model, args.calibration_dir, args.rf_windows, args.output, seed=args.seed,
                   groups_path=args.app_groups)


if __name__ == '__main__':
    main()
