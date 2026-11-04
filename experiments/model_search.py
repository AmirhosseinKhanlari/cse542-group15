"""Small app-disjoint classifier search; never tune on the replay apps."""
import argparse
import gc
import json
import random
import resource
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn import config_context

from experiments.random_forest_baseline import _app_partition_signature
from pipeline.app_partitioning import AppDisjointPartitions
from pipeline.classifier import BaselineClassifier


def split_validation_apps(app_labels, seed=20261103):
    """Split known calibration apps by class, keeping each side disjoint."""
    rng = random.Random(seed)
    validation, detector_calibration = set(), set()
    for label in (0, 1):
        apps = sorted(app for app, y in app_labels.items() if y == label)
        if len(apps) < 2:
            raise ValueError(f'need at least two calibration apps for class {label}')
        rng.shuffle(apps)
        n = max(1, min(len(apps) - 1, len(apps) // 2))
        validation.update(apps[:n])
        detector_calibration.update(apps[n:])
    return validation, detector_calibration


def summarize(y, predictions):
    (tn, fp), (fn, tp) = confusion_matrix(y, predictions, labels=[0, 1]).tolist()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {'confusion_matrix': [[tn, fp], [fn, tp]],
            'accuracy': (tn + tp) / (tn + fp + fn + tp),
            'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def choose_threshold(labels, probabilities):
    """Pick the highest validation F1; break ties by precision and then threshold."""
    candidates = []
    for threshold in np.arange(1, 20) / 20:
        metrics = summarize(labels, probabilities > threshold)
        candidates.append((metrics['f1'], metrics['precision'], float(threshold), metrics))
    return max(candidates, key=lambda item: (item[0], item[1], item[2]))


def _load_rows(parts, app_ids, expected_rows=None):
    if expected_rows is None:
        # Validation is a small held-out app subset; size is obtained from metadata only.
        expected_rows = 0
        for batch in pq.ParquetFile(parts.path).iter_batches(batch_size=65536, columns=['app_id']):
            expected_rows += int(batch.to_pandas()['app_id'].isin(app_ids).sum())
    x = np.empty((expected_rows, 57), dtype=np.float32)
    y = np.empty(expected_rows, dtype=np.int8)
    offset = 0
    for batch in parts._batches(app_ids, 10000):
        end = offset + len(batch.labels)
        x[offset:end] = batch.features.to_numpy(dtype=np.float32)
        y[offset:end] = batch.labels.to_numpy(dtype=np.int8)
        offset = end
    if offset != expected_rows or not np.isfinite(x).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError('unexpected row count, invalid features, or missing class')
    return x, y


def _probabilities(model, x, *, batch_size=10000):
    scores = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), batch_size):
        end = min(start + batch_size, len(x))
        with config_context(working_memory=128):
            if isinstance(model, BaselineClassifier):
                # The saved wrapper expects its named DataFrame schema.
                import pandas as pd
                scores[start:end] = model.predict_adware_probability(
                    pd.DataFrame(x[start:end], columns=model.feature_names)).to_numpy()
            else:
                scores[start:end] = model.predict_proba(x[start:end])[:, 1]
    return scores


def run_search(data, baseline_path, light_path, assignments_path, output, *, seed=42, knn_sample=5000):
    import lightgbm as lgb

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    parts = AppDisjointPartitions(data, seed=seed)
    assignments = json.loads(Path(assignments_path).read_text())
    train_apps, original_cal, replay = (set(assignments[k]) for k in ('train', 'calibration', 'replay'))
    if (train_apps != parts.training_apps or original_cal | replay != parts.replay_apps
            or train_apps & original_cal or train_apps & replay or original_cal & replay):
        raise ValueError('saved app assignments do not match this split')
    app_labels, app_families = {}, {}
    for batch in pq.ParquetFile(data).iter_batches(batch_size=65536, columns=['app_id', 'family', 'y']):
        frame = batch.to_pandas().drop_duplicates()
        for app, family, label in frame.itertuples(index=False, name=None):
            if app in original_cal:
                info = (int(label), str(family))
                if app in app_labels and (app_labels[app], app_families[app]) != info:
                    raise ValueError('inconsistent app metadata')
                app_labels[app], app_families[app] = info
    if set(app_labels) != original_cal:
        raise ValueError('some calibration apps are missing from the dataset')
    validation, detector_cal = split_validation_apps(app_labels)
    unseen = set(parts.summary['unseen_replay_families'])
    if any(app_families[a] in unseen for a in original_cal):
        raise ValueError('unseen families must not be in validation or calibration')
    split = {'train_apps': sorted(train_apps), 'validation_apps': sorted(validation),
             'detector_calibration_apps': sorted(detector_cal), 'replay_apps': sorted(replay),
             'validation_app_families': sorted({app_families[a] for a in validation if app_labels[a] == 1}),
             'detector_calibration_app_families': sorted({app_families[a] for a in detector_cal if app_labels[a] == 1}),
             'unseen_families': sorted(unseen), 'validation_split_seed': 20261103}
    (output / 'app_assignments.json').write_text(json.dumps(split, indent=2) + '\n')
    print(f'Training {len(train_apps)} apps; validation {len(validation)} apps; reserved detector calibration {len(detector_cal)} apps; replay {len(replay)} apps', flush=True)
    x, y = _load_rows(parts, train_apps, parts.train_count)
    xv, yv = _load_rows(parts, validation)
    if knn_sample < 2 or knn_sample > len(y):
        raise ValueError('KNN sample size must be between 2 and the training size')
    scaler = StandardScaler().fit(x)
    scaled = scaler.transform(x).astype(np.float32, copy=False)
    # Stratified random sample: proportional allocation by class, fixed seed.
    rng = np.random.default_rng(seed)
    n_pos = min(int(round(knn_sample * float(y.mean()))), int((y == 1).sum()))
    n_pos = max(1, min(n_pos, knn_sample - 1))
    ids = np.concatenate((rng.choice(np.flatnonzero(y == 0), knn_sample - n_pos, replace=False),
                          rng.choice(np.flatnonzero(y == 1), n_pos, replace=False)))
    signature = _app_partition_signature(data, parts)
    candidates = []

    def evaluate(name, model, model_path, training_seconds):
        start = time.perf_counter()
        probabilities = _probabilities(model, xv)
        score_time = time.perf_counter() - start
        f1, precision, threshold, metrics = choose_threshold(yv, probabilities)
        default = summarize(yv, probabilities > 0.5)
        row = {'name': name, 'model_path': str(model_path), 'threshold': threshold,
               'validation': metrics, 'validation_default_threshold': default,
               'validation_inference_seconds': score_time, 'training_seconds': training_seconds}
        candidates.append(row)
        print(f"{name}: validation F1={f1:.4f}, precision={precision:.4f}, threshold={threshold:.2f}, score={score_time:.1f}s", flush=True)

    rf = BaselineClassifier.load(baseline_path)
    if rf.app_partition_signature != signature:
        raise ValueError('Random Forest model does not match training split')
    evaluate('random_forest_default', rf, baseline_path, rf.training_seconds)
    del rf
    gc.collect()

    existing = joblib.load(light_path)
    if existing.get('app_partition_signature') != signature:
        raise ValueError('LightGBM model does not match training split')
    evaluate('lightgbm_default', existing['model'], light_path, None)
    del existing
    gc.collect()

    for weighted in (False, True):
        name = 'sgd_logistic_balanced' if weighted else 'sgd_logistic_default'
        estimator = SGDClassifier(loss='log_loss', class_weight='balanced' if weighted else None,
                                  random_state=seed, max_iter=1000, tol=1e-3, n_jobs=1)
        start = time.perf_counter()
        estimator.fit(scaled, y)
        seconds = time.perf_counter() - start
        model = Pipeline([('scale', scaler), ('classifier', estimator)])
        path = output / f'{name}.joblib'
        joblib.dump(model, path)
        evaluate(name, model, path, seconds)
        del estimator, model
        gc.collect()

    for neighbors in (5, 15):
        name = f'knn_k{neighbors}_sample{knn_sample}'
        estimator = KNeighborsClassifier(n_neighbors=neighbors, algorithm='brute', n_jobs=1)
        start = time.perf_counter()
        estimator.fit(scaled[ids], y[ids])
        seconds = time.perf_counter() - start
        model = Pipeline([('scale', scaler), ('classifier', estimator)])
        path = output / f'{name}.joblib'
        joblib.dump(model, path)
        evaluate(name, model, path, seconds)
        del estimator, model
        gc.collect()

    name = 'lightgbm_balanced'
    model = lgb.LGBMClassifier(n_estimators=100, class_weight='balanced', random_state=seed, n_jobs=1, verbosity=-1)
    start = time.perf_counter()
    model.fit(x, y)
    seconds = time.perf_counter() - start
    path = output / f'{name}.joblib'
    joblib.dump(model, path)
    evaluate(name, model, path, seconds)
    del model
    gc.collect()

    name = 'random_forest_balanced'
    model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=seed, n_jobs=1)
    start = time.perf_counter()
    model.fit(x, y)
    seconds = time.perf_counter() - start
    path = output / f'{name}.joblib'
    joblib.dump(model, path)
    evaluate(name, model, path, seconds)
    del model, x, y, scaled
    gc.collect()

    # Save validation results before expensive held-out evaluation.
    winner = max(candidates, key=lambda r: (r['validation']['f1'], r['validation']['precision'], r['threshold']))
    (output / 'validation.json').write_text(json.dumps({'candidates': candidates, 'selected': winner['name'],
                                                        'validation_flows': len(yv)}, indent=2) + '\n')
    print(f"Selected by validation F1: {winner['name']} at threshold {winner['threshold']:.2f}", flush=True)
    baseline = BaselineClassifier.load(baseline_path)
    if winner['name'] == 'random_forest_default':
        selected = baseline
    else:
        selected = joblib.load(winner['model_path'])
        if winner['name'] == 'lightgbm_default':
            selected = selected['model']
    matrices = {name: np.zeros((2, 2), dtype=np.int64) for name in ('baseline', 'selected')}
    family_counts = {name: {'seen_total': 0, 'seen_correct': 0, 'unseen_total': 0, 'unseen_correct': 0} for name in matrices}
    start = time.perf_counter()
    for batch in parts._batches(replay, 10000):
        values = batch.features.to_numpy(dtype=np.float32)
        label = batch.labels.to_numpy()
        predictions = {'baseline': baseline.predict_adware_probability(batch.features).to_numpy() > 0.5,
                       'selected': _probabilities(selected, values) > winner['threshold']}
        is_unseen = batch.metadata.family.isin(unseen).to_numpy() & (label == 1)
        is_seen = ~is_unseen & (label == 1)
        for name, pred in predictions.items():
            matrices[name] += confusion_matrix(label, pred, labels=[0, 1])
            for fam, mask in (('seen', is_seen), ('unseen', is_unseen)):
                family_counts[name][f'{fam}_total'] += int(mask.sum())
                family_counts[name][f'{fam}_correct'] += int(pred[mask].sum())
        if batch.batch_id % 20 == 0:
            print(f'Evaluated held-out replay batch {batch.batch_id}', flush=True)
    def final_metrics(name):
        (tn, fp), (fn, tp) = matrices[name].tolist()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        counts = family_counts[name]
        return {'confusion_matrix': [[tn, fp], [fn, tp]], 'accuracy': (tn + tp) / (tn + fp + fn + tp),
                'precision': precision, 'recall': recall,
                'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                'seen_adware_recall': counts['seen_correct'] / counts['seen_total'] if counts['seen_total'] else None,
                'unseen_adware_recall': counts['unseen_correct'] / counts['unseen_total'] if counts['unseen_total'] else None}
    result = {'dataset_signature': signature, 'seed': seed, 'knn_training_sample': knn_sample,
              'knn_training_sample_adware': n_pos, 'training_flows': parts.train_count,
              'validation_apps': len(validation), 'validation_flows': len(yv),
              'detector_calibration_apps_reserved': len(detector_cal), 'replay_apps': len(replay),
              'selected': winner, 'baseline_heldout': final_metrics('baseline'),
              'selected_heldout': final_metrics('selected'), 'heldout_scoring_seconds': time.perf_counter() - start,
              'peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)),
              'libraries': {'scikit_learn': sklearn_version, 'lightgbm': lgb.__version__},
              'limitations': ['One app split, one seed and one unseen family.',
                              'Validation contains only a few seen-adware apps and cannot represent all families.',
                              'KNN uses a 5,000-flow stratified training sample; other candidates use full training data.',
                              'The held-out replay has appeared in prior exploratory experiments, so it is not a fresh untouched test.',
                              'Classification model selection does not validate drift detection; recalibrate it on the reserved apps.',
                              'Training apps may occur later in time than replay apps.']}
    (output / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data-cleaning/output/flows_sorted.parquet')
    parser.add_argument('--baseline', default='results/app_disjoint.joblib')
    parser.add_argument('--lightgbm', default='results/lightgbm_comparison_20261103/lightgbm.joblib')
    parser.add_argument('--assignments', default='results/real_drift_check_20261103/app_assignments.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--knn-sample', type=int, default=5000)
    args = parser.parse_args()
    run_search(args.data, args.baseline, args.lightgbm, args.assignments, args.output, knn_sample=args.knn_sample)


if __name__ == '__main__':
    main()
