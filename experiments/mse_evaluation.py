"""Frozen exploratory MSE extension to final_psi_knn. Uses only verified passive Rk records; no classifier retraining."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import pickle
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score

from experiments.final_psi_knn import batch_table, find_cells

FEATURE_SETS = {
    'uncertainty': ['uncertain'],
    'psi_uncertainty': ['uncertain', 'psi_k', 'psi_mean', 'psi_max'],
    'knn_uncertainty': ['uncertain', 'knn_d1_mean', 'knn_d1_p90', 'd1_share_above_cal_q99'],
    'full': ['uncertain', 'psi_k', 'psi_mean', 'psi_max', 'knn_d1_mean', 'knn_d1_p90',
             'd1_share_above_cal_q99'],
}
ESTIMATORS = ('ols', 'interaction_ols', 'shallow_rf')
PUBLISHED_MODELS = {
    'uncertainty': ('maxprob', True), 'psi_uncertainty': ('psi', True),
    'knn_uncertainty': ('knn', True), 'full': ('psi+knn', True),
}
METRICS = ('mse', 'rmse', 'mae', 'auroc', 'r2')
BOOTSTRAPS = 1000
SEED = 0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def r2_score(y: np.ndarray, prediction: np.ndarray) -> float | None:
    denominator = float(np.square(y - y.mean()).sum())
    return 1.0 - float(np.square(y - prediction).sum()) / denominator if denominator > 0 else None


def scores(y: np.ndarray, prediction: np.ndarray, target: np.ndarray) -> dict:
    residual = prediction - y
    try:
        area = float(roc_auc_score(target.astype(bool), prediction)) if np.unique(target).size == 2 else None
    except ValueError:
        area = None
    return {
        'mse': float(np.mean(np.square(residual))),
        'rmse': float(np.sqrt(np.mean(np.square(residual)))),
        'mae': float(np.mean(np.abs(residual))),
        'auroc': area,
        'r2': r2_score(y, prediction),
    }


def standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1.0
    return (train - mean) / scale, (test - mean) / scale, mean, scale


def interaction_design(x: np.ndarray) -> np.ndarray:
    """Standardized main effects and each distinct pair product; no squares or intercept."""
    if x.ndim != 2:
        raise ValueError('X must be two dimensional')
    i, j = np.triu_indices(x.shape[1], k=1)
    if not len(i):
        return x.copy()
    return np.column_stack((x, x[:, i] * x[:, j]))


def fit_predict_fold(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, estimator: str):
    transform = {'kind': estimator}
    if estimator in ('ols', 'interaction_ols'):
        z_train, z_test, mean, scale = standardize(x_train, x_test)
        if estimator == 'ols':
            design_train = np.column_stack((np.ones(len(z_train)), z_train))
            design_test = np.column_stack((np.ones(len(z_test)), z_test))
        else:
            design_train = np.column_stack((np.ones(len(z_train)), interaction_design(z_train)))
            design_test = np.column_stack((np.ones(len(z_test)), interaction_design(z_test)))
        fit_start = time.perf_counter()
        coef, _, rank, _ = np.linalg.lstsq(design_train, y_train, rcond=None)
        fit_seconds = time.perf_counter() - fit_start
        predict_start = time.perf_counter()
        prediction = design_test @ coef
        predict_seconds = time.perf_counter() - predict_start
        model_bytes = len(pickle.dumps({'coef': coef, 'mean': mean, 'scale': scale}, protocol=pickle.HIGHEST_PROTOCOL))
        transform.update({'mean': mean.tolist(), 'scale': scale.tolist(), 'rank': int(rank),
                          'design_columns': int(design_train.shape[1])})
    elif estimator == 'shallow_rf':
        model = RandomForestRegressor(
            n_estimators=64, max_depth=3, min_samples_leaf=32, max_features=1.0,
            bootstrap=True, criterion='squared_error', random_state=42, n_jobs=1,
        )
        fit_start = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - fit_start
        predict_start = time.perf_counter()
        prediction = model.predict(x_test)
        predict_seconds = time.perf_counter() - predict_start
        model_bytes = len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
        transform.update({'n_estimators': 64, 'max_depth': 3, 'min_samples_leaf': 32,
                          'max_features': 1.0, 'bootstrap': True, 'random_state': 42,
                          'n_jobs': 1, 'tree_depths': [int(t.tree_.max_depth) for t in model.estimators_]})
    else:
        raise ValueError(f'unknown estimator {estimator}')
    return np.asarray(prediction, dtype=float), transform, fit_seconds, predict_seconds, model_bytes


def fit_oof(x: np.ndarray, y: np.ndarray, day: np.ndarray, estimator: str):
    prediction = np.full(len(y), np.nan)
    fold_records, fit_seconds = [], 0.0
    unique_days = sorted(set(day.tolist()), key=str)
    for held_out in unique_days:
        test = day == held_out
        train = ~test
        if not test.any() or not train.any():
            raise ValueError(f'empty train/test day split: {held_out}')
        pred, transform, fit_seconds_fold, predict_seconds, model_bytes = fit_predict_fold(
            x[train], y[train], x[test], estimator)
        prediction[test] = pred
        fit_seconds += fit_seconds_fold + predict_seconds
        fold_records.append({'held_out_day': str(held_out), 'train_batches': int(train.sum()),
                             'test_batches': int(test.sum()), 'transform': transform,
                             'fit_seconds': fit_seconds_fold, 'predict_seconds': predict_seconds,
                             'predict_seconds_per_batch': predict_seconds / int(test.sum()),
                             'serialized_model_bytes': model_bytes})
    if not np.isfinite(prediction).all():
        raise ValueError(f'{estimator} did not predict every eligible batch exactly once')
    return prediction, fold_records, fit_seconds


def training_mean_oof(y: np.ndarray, day: np.ndarray) -> tuple[np.ndarray, list]:
    prediction = np.full(len(y), np.nan)
    records = []
    for held_out in sorted(set(day.tolist()), key=str):
        test = day == held_out
        train = ~test
        prediction[test] = y[train].mean()
        records.append({'held_out_day': str(held_out), 'train_batches': int(train.sum()),
                        'test_batches': int(test.sum()), 'mean_error': float(y[train].mean())})
    return prediction, records


def bootstrap_day_indices(day: np.ndarray, draws: int, seed: int) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    days = sorted(set(day.tolist()), key=str)
    by_day = {d: np.flatnonzero(day == d) for d in days}
    choices = np.random.default_rng(seed).choice(np.asarray(days, dtype=object), size=(draws, len(days)), replace=True)
    indices = [np.concatenate([by_day[d] for d in selected]) for selected in choices]
    return indices, choices, [str(d) for d in days]


def percentile_interval(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def compare_pair(y, target, predictions, indices, first: str, second: str) -> list[dict]:
    point_a = scores(y, predictions[first], target)
    point_b = scores(y, predictions[second], target)
    boot = {m: [] for m in METRICS}
    for ix in indices:
        a, b = scores(y[ix], predictions[first][ix], target[ix]), scores(y[ix], predictions[second][ix], target[ix])
        for metric in METRICS:
            if a[metric] is not None and b[metric] is not None:
                boot[metric].append(a[metric] - b[metric])
    rows = []
    for metric in METRICS:
        lo, hi = percentile_interval(boot[metric])
        rows.append({'contrast': f'{first}_minus_{second}', 'metric': metric,
                     'first': first, 'second': second, 'delta_first_minus_second': point_a[metric] - point_b[metric]
                     if point_a[metric] is not None and point_b[metric] is not None else None,
                     'ci95_lo': lo, 'ci95_hi': hi, 'valid_bootstrap_draws': len(boot[metric]),
                     'bootstrap_draws': len(indices), 'ci_method': 'paired day-block percentile; conditional on OOF fits'})
    return rows


def compare_did(y, target, predictions, indices, estimator: str) -> list[dict]:
    """(full - PSI+uncertainty)_nonlinear minus the same OLS contrast; negative favors nonlinear familiarity."""
    boot = {m: [] for m in METRICS}
    for ix in indices:
        sm = {k: scores(y[ix], v[ix], target[ix]) for k, v in predictions.items()}
        for metric in METRICS:
            vals = [sm[f'{estimator}:full'][metric], sm[f'{estimator}:psi_uncertainty'][metric],
                    sm[f'ols:full'][metric], sm[f'ols:psi_uncertainty'][metric]]
            if all(v is not None for v in vals):
                d = (vals[0] - vals[1]) - (vals[2] - vals[3])
                boot[metric].append(float(d))
    point = {k: scores(y, v, target) for k, v in predictions.items()}
    rows = []
    for metric in METRICS:
        vals = [point[f'{estimator}:full'][metric], point[f'{estimator}:psi_uncertainty'][metric],
                point['ols:full'][metric], point['ols:psi_uncertainty'][metric]]
        delta = (vals[0] - vals[1]) - (vals[2] - vals[3]) if all(v is not None for v in vals) else None
        lo, hi = percentile_interval(boot[metric])
        rows.append({'contrast': f'{estimator}_DID_vs_ols', 'metric': metric,
                     'first': f'{estimator}:full_minus_psi_uncertainty',
                     'second': 'ols:full_minus_psi_uncertainty', 'delta_first_minus_second': delta,
                     'ci95_lo': lo, 'ci95_hi': hi, 'valid_bootstrap_draws': len(boot[metric]),
                     'bootstrap_draws': len(indices), 'ci_method': 'paired day-block percentile; conditional on OOF fits'})
    return rows


def s1_equal_fold_pair(records: list[dict], estimator: str, first: str, second: str, metric: str) -> dict:
    """Equal-weight S1 fold mean; same resampled calendar-day choices are applied within each fold."""
    day_sets = [tuple(sorted(set(map(str, r['dataset']['day'])))) for r in records]
    if len(set(day_sets)) != 1 or len(records) != 5:
        raise ValueError('S1 folds must expose the same seven calendar days')
    day_names = list(day_sets[0])
    _, choices, _ = bootstrap_day_indices(records[0]['dataset']['day'], BOOTSTRAPS, SEED)
    per_fold = []
    key_for = lambda name: 'constant:constant' if name == 'constant' else f'{estimator}:{name}'
    for r in records:
        d, p = r['dataset'], r['pred']
        a, b = p[key_for(first)], p[key_for(second)]
        sa, sb = scores(d['y'], a, d['target'])[metric], scores(d['y'], b, d['target'])[metric]
        per_fold.append(None if sa is None or sb is None else float(sa - sb))
    valid_point = [v for v in per_fold if v is not None]
    point = float(np.mean(valid_point)) if len(valid_point) == 5 else None
    boot = []
    for selected_days in choices:
        deltas = []
        valid = True
        for r in records:
            d, p = r['dataset'], r['pred']
            indexes = {name: np.flatnonzero(np.asarray([str(day) == name for day in d['day']]))
                       for name in day_names}
            ix = np.concatenate([indexes[str(day)] for day in selected_days])
            sa = scores(d['y'][ix], p[key_for(first)][ix], d['target'][ix])[metric]
            sb = scores(d['y'][ix], p[key_for(second)][ix], d['target'][ix])[metric]
            if sa is None or sb is None:
                valid = False
                break
            deltas.append(float(sa - sb))
        if valid:
            boot.append(float(np.mean(deltas)))
    lo, hi = percentile_interval(boot)
    valid_folds = [v for v in per_fold if v is not None]
    leave_one_out = [float(np.mean([v for j, v in enumerate(per_fold) if j != i]))
                     for i in range(len(per_fold)) if all(v is not None for j, v in enumerate(per_fold) if j != i)]
    return {'delta_equal_fold_mean': point, 'ci95_lo': lo, 'ci95_hi': hi,
            'valid_bootstrap_draws': len(boot), 'bootstrap_draws': BOOTSTRAPS,
            'fold_delta_min': min(valid_folds) if valid_folds else None,
            'fold_delta_max': max(valid_folds) if valid_folds else None,
            'favorable_folds': sum(v < 0 for v in valid_folds) if metric != 'auroc' else sum(v > 0 for v in valid_folds),
            'leave_one_fold_out_mean_min': min(leave_one_out) if leave_one_out else None,
            'leave_one_fold_out_mean_max': max(leave_one_out) if leave_one_out else None,
            'ci_method': 'paired shared-calendar-day block bootstrap within folds; equal-weight fold mean'}


def s1_equal_fold_did(records: list[dict], estimator: str, metric: str) -> dict:
    day_sets = [tuple(sorted(set(map(str, r['dataset']['day'])))) for r in records]
    if len(set(day_sets)) != 1 or len(records) != 5:
        raise ValueError('S1 folds must expose the same seven calendar days')
    day_names = list(day_sets[0])
    _, choices, _ = bootstrap_day_indices(records[0]['dataset']['day'], BOOTSTRAPS, SEED)

    def fold_did(r, ix=None):
        d, p = r['dataset'], r['pred']
        if ix is None:
            ix = np.arange(len(d['y']))
        vals = [scores(d['y'][ix], p[f'{estimator}:full'][ix], d['target'][ix])[metric],
                scores(d['y'][ix], p[f'{estimator}:psi_uncertainty'][ix], d['target'][ix])[metric],
                scores(d['y'][ix], p[f'ols:full'][ix], d['target'][ix])[metric],
                scores(d['y'][ix], p['ols:psi_uncertainty'][ix], d['target'][ix])[metric]]
        if any(v is None for v in vals):
            return None
        return float((vals[0] - vals[1]) - (vals[2] - vals[3]))

    point_folds = [fold_did(r) for r in records]
    point = float(np.mean(point_folds)) if all(v is not None for v in point_folds) else None
    boot = []
    for selected in choices:
        draw = []
        for r in records:
            d = r['dataset']
            by_day = {name: np.flatnonzero(np.asarray([str(day) == name for day in d['day']])) for name in day_names}
            ix = np.concatenate([by_day[str(day)] for day in selected])
            val = fold_did(r, ix)
            if val is None:
                draw = []
                break
            draw.append(val)
        if draw:
            boot.append(float(np.mean(draw)))
    lo, hi = percentile_interval(boot)
    return {'delta_equal_fold_mean': point, 'ci95_lo': lo, 'ci95_hi': hi,
            'valid_bootstrap_draws': len(boot), 'bootstrap_draws': BOOTSTRAPS,
            'fold_delta_min': min(point_folds) if all(v is not None for v in point_folds) else None,
            'fold_delta_max': max(point_folds) if all(v is not None for v in point_folds) else None,
            'ci_method': 'paired shared-calendar-day block bootstrap within folds; equal-weight fold mean'}


def dataset_from_cell(scenario, workload_id, cell, run, cal):
    q99 = cal.get('cal_all_flows', {}).get('d1_q99')
    if q99 is None:
        raise ValueError(f'missing CAL d1 q99 for {workload_id}')
    table = batch_table(cell, run, q99)
    events = [json.loads(line) for line in (cell / 'events.jsonl').read_text().splitlines()]
    batch = np.load(cell / 'evaluation_batches.npz')
    d1 = np.load(cell / 'familiarity_d1.npy', mmap_mode='r')
    if len(events) != len(batch['t']) or [int(e['t']) for e in events] != list(map(int, batch['t'])):
        raise ValueError(f'event and evaluation-batch order mismatch: {workload_id}')
    if sum(map(int, batch['rows'])) != len(d1):
        raise ValueError(f'familiarity d1 does not cover every stream row: {workload_id}')
    if len(set(int(e['t']) for e in events)) != len(events):
        raise ValueError(f'duplicate batch index: {workload_id}')
    eval_rows_all = np.asarray(batch['evaluation_rows'], dtype=int)
    correct_all = np.asarray(batch['evaluation_correct'], dtype=int)
    total_rows_all = np.asarray(batch['rows'], dtype=int)
    if np.any(eval_rows_all < 0) or np.any(eval_rows_all > total_rows_all):
        raise ValueError(f'evaluation rows exceed total batch rows: {workload_id}')
    if np.any(correct_all < 0) or np.any(correct_all > eval_rows_all):
        raise ValueError(f'evaluation correct counts exceed evaluation rows: {workload_id}')
    keep = np.array([
        table['error'][i] is not None and table['eval_rows'][i] > 0 and
        all(table[name][i] is not None and np.isfinite(table[name][i])
            for name in ('uncertain', 'psi_k', 'psi_mean', 'psi_max', 'knn_d1_mean',
                         'knn_d1_p90', 'd1_share_above_cal_q99'))
        for i in range(len(events))
    ])
    if not keep.any():
        raise ValueError(f'no eligible batch rows: {workload_id}')
    y = np.asarray(table['error'], dtype=float)[keep]
    day = np.asarray(table['day'], dtype=object)[keep]
    x_all = {}
    for name in ('uncertain', 'psi_k', 'psi_mean', 'psi_max', 'knn_d1_mean', 'knn_d1_p90',
                'd1_share_above_cal_q99'):
        x_all[name] = np.asarray(table[name], dtype=float)[keep]
    x = {name: np.column_stack([x_all[c] for c in cols]) for name, cols in FEATURE_SETS.items()}
    row_t = np.asarray(batch['t'], dtype=int)[keep]
    eval_rows = np.asarray(batch['evaluation_rows'], dtype=int)[keep]
    if np.any(~np.isfinite(y)) or np.any(y < 0) or np.any(y > 1):
        raise ValueError(f'invalid evaluation error target: {workload_id}')
    if len(np.unique(day)) != 7:
        raise ValueError(f'expected seven day clusters, found {len(np.unique(day))}: {workload_id}')
    if scenario == 'S0':
        target = y >= np.quantile(y, 0.9)
        target_definition = 'worst_decile_evaluation_error_batches'
    else:
        from pipeline.workload import spec as spec_mod
        spec_path = run['reproducibility']['config']['workload']['spec']
        onset = spec_mod.load(spec_path)['scenario']['onset_day']
        target = np.asarray([str(d) >= onset for d in day], dtype=bool)
        target_definition = f'post_onset_batches_day_ge_{onset}'
    return {'scenario': scenario, 'workload_id': workload_id, 'cell_id': run['cell']['cell_id'],
            'y': y, 'day': day, 'target': np.asarray(target, dtype=bool), 'target_definition': target_definition,
            'X': x, 'batch_t': row_t, 'eval_rows': eval_rows, 'keep': keep,
            'excluded_batches': int((~keep).sum()), 'days': sorted(set(map(str, day)))}


def verify_inputs(config_path: Path, collection: Path, cal_root: Path):
    config = yaml.safe_load(config_path.read_text())
    frozen = {(r['scenario'], r['workload_id']): r for r in config['inputs']['cells']}
    found = find_cells(collection)
    if set(found) != set(frozen):
        raise ValueError(f'collection cells differ from frozen register: found={sorted(found)}, expected={sorted(frozen)}')
    records = []
    for key, (cell, run) in found.items():
        spec = frozen[key]
        if run['cell']['cell_id'] != spec['cell_id']:
            raise ValueError(f'cell ID mismatch for {key}')
        attempt_manifest = cell.parents[1] / 'SHA256SUMS'
        if sha256(attempt_manifest) != spec['attempt_manifest_sha256']:
            raise ValueError(f'attempt manifest hash mismatch for {key}')
        listed = {line.split('  ', 1)[1]: line.split('  ', 1)[0] for line in attempt_manifest.read_text().splitlines()}
        for name, expected in spec['sha256'].items():
            path = cal_root / f'{key[1]}.json' if name == 'cal_d1.json' else cell / name
            if sha256(path) != expected:
                raise ValueError(f'input hash mismatch: {path}')
            if name != 'cal_d1.json' and listed.get(f'results/{spec["cell_id"]}/{name}') != expected:
                raise ValueError(f'input not bound by attempt manifest: {path}')
        records.append((key, cell, run, json.loads((cal_root / f'{key[1]}.json').read_text())))
    return config, records


def published_parity(dataset, predictions, tables: Path, tolerance=5e-7):
    rows = list(csv.DictReader((tables / 'psi_knn_batch.csv').open()))
    look = {(r['scenario'], r['workload_id'], r['model'], r['with_maxprob']): r for r in rows}
    checks = []
    for feature_set, (model, with_mp) in PUBLISHED_MODELS.items():
        key = (dataset['scenario'], dataset['workload_id'], model, str(with_mp))
        expected = look.get(key)
        if expected is None or expected.get('status') != 'ok':
            raise ValueError(f'published OLS parity row missing: {key}')
        p = predictions[f'ols:{feature_set}']
        observed = scores(dataset['y'], p, dataset['target'])
        for metric, column in (('r2', 'r2_oof'), ('auroc', 'auroc_oof')):
            ref = float(expected[column])
            got = observed[metric]
            difference = abs(got - ref) if got is not None else math.inf
            checks.append({'scenario': dataset['scenario'], 'workload_id': dataset['workload_id'],
                           'model': model, 'with_maxprob': with_mp, 'metric': metric,
                           'published': ref, 'recomputed': got, 'absolute_difference': difference,
                           'tolerance': tolerance, 'pass': difference <= tolerance})
            if difference > tolerance:
                raise ValueError(f'published parity failed {key} {metric}: {got} vs {ref}')
    return checks


def write_csv(path: Path, rows: list[dict]):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, restval='NA')
        writer.writeheader()
        writer.writerows(rows)


def current_peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS returns bytes; Linux and other supported POSIX hosts return KiB.
    return int(value if sys.platform == 'darwin' else value * 1024)


def run(args=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default='configs/research/mse-evaluation/analysis.yaml')
    ap.add_argument('--collection', required=True)
    ap.add_argument('--cal-d1', required=True)
    ap.add_argument('--tables', default='docs/results/tables')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(args)
    config_path, collection, cal_root, tables = map(lambda x: Path(x).resolve(),
                                                    (a.config, a.collection, a.cal_d1, a.tables))
    output = Path(a.out).resolve()
    config, raw_records = verify_inputs(config_path, collection, cal_root)
    if output.exists():
        raise FileExistsError(f'refusing to overwrite existing output: {output}')
    output.mkdir(parents=True)
    start = time.perf_counter()
    cpu_start = time.process_time()
    result_rows, daily_rows, prediction_rows, comparison_rows, did_rows, decisions, parity = [], [], [], [], [], [], []
    timing_rows, fold_records, s1_cache, workload_cache = [], {}, {}, {}

    for (scenario, workload_id), cell, run_record, cal in raw_records:
        extraction_start = time.perf_counter()
        dataset = dataset_from_cell(scenario, workload_id, cell, run_record, cal)
        timing_rows.append({'scenario': scenario, 'workload_id': workload_id, 'cell_id': dataset['cell_id'],
                            'estimator': 'input_extraction', 'feature_set': 'all',
                            'extract_seconds': time.perf_counter() - extraction_start,
                            'batches_eligible': len(dataset['y']), 'peak_rss_bytes_so_far': current_peak_rss_bytes()})
        y, day, target = dataset['y'], dataset['day'], dataset['target']
        pred: dict[str, np.ndarray] = {}
        training_records = {}
        constant, constant_folds = training_mean_oof(y, day)
        pred['constant:constant'] = constant
        training_records['constant:constant'] = constant_folds
        for estimator in ESTIMATORS:
            for feature_set, x in dataset['X'].items():
                name = f'{estimator}:{feature_set}'
                p, folds, fit_seconds = fit_oof(x, y, day, estimator)
                pred[name] = p
                training_records[name] = folds
                for fold in folds:
                    timing_rows.append({'scenario': scenario, 'workload_id': workload_id,
                                        'cell_id': dataset['cell_id'], 'estimator': estimator,
                                        'feature_set': feature_set, 'held_out_day': fold['held_out_day'],
                                        'train_batches': fold['train_batches'], 'test_batches': fold['test_batches'],
                                        'fit_seconds': fold['fit_seconds'], 'prediction_seconds': fold['predict_seconds'],
                                        'prediction_seconds_per_batch': fold['predict_seconds_per_batch'],
                                        'serialized_model_bytes': fold['serialized_model_bytes'],
                                        'peak_rss_bytes_so_far': current_peak_rss_bytes()})
                if time.perf_counter() - start > 7200 or current_peak_rss_bytes() > 4 * 1024**3:
                    raise RuntimeError('MSE resource cap exceeded; partial output retained for audit')
        # Every model sees exactly the same OOF rows and each eligible batch is predicted once.
        for name, p in pred.items():
            if len(p) != len(y) or not np.isfinite(p).all():
                raise ValueError(f'incomplete OOF predictions: {name}')
        clipped = {name: np.clip(p, 0.0, 1.0) for name, p in pred.items()}
        workload_cache[f'{scenario}:{workload_id}'] = {'dataset': dataset, 'pred': pred}
        if scenario == 'S1':
            s1_cache[workload_id] = {'dataset': dataset, 'pred': pred}
        workload_key = f'{scenario}:{workload_id}'
        fold_records[workload_key] = {'cell_id': dataset['cell_id'], 'target_definition': dataset['target_definition'],
                                      'excluded_batches': dataset['excluded_batches'], 'kept_batches': len(y),
                                      'days': dataset['days'], 'models': training_records}
        for name, p in pred.items():
            estimator, feature_set = name.split(':', 1)
            for clipping, candidate in (('raw', p), ('clipped_0_1', clipped[name])):
                stat = scores(y, candidate, target)
                result_rows.append({'scenario': scenario, 'workload_id': workload_id, 'cell_id': dataset['cell_id'],
                                    'estimator': estimator, 'feature_set': feature_set, 'prediction_version': clipping,
                                    'batches': len(y), 'days': len(dataset['days']), 'target': dataset['target_definition'],
                                    **stat})
                for d in dataset['days']:
                    ix = np.asarray([str(value) == d for value in day])
                    dstat = scores(y[ix], candidate[ix], target[ix])
                    daily_rows.append({'scenario': scenario, 'workload_id': workload_id, 'held_out_day': d,
                                       'estimator': estimator, 'feature_set': feature_set,
                                       'prediction_version': clipping, 'batches': int(ix.sum()), **dstat})
            for i, t in enumerate(dataset['batch_t']):
                prediction_rows.append({'scenario': scenario, 'workload_id': workload_id, 'cell_id': dataset['cell_id'],
                                        'batch_t': int(t), 'held_out_day': str(day[i]), 'evaluation_rows': int(dataset['eval_rows'][i]),
                                        'observed_error': float(y[i]), 'target': int(target[i]), 'estimator': estimator,
                                        'feature_set': feature_set, 'prediction_raw': float(p[i]),
                                        'prediction_clipped_0_1': float(clipped[name][i]),
                                        'squared_error_raw': float((p[i] - y[i])**2),
                                        'absolute_error_raw': float(abs(p[i] - y[i]))})

        draws, _, day_names = bootstrap_day_indices(day, BOOTSTRAPS, SEED)
        comparison_pairs = [
            ('full', 'psi_uncertainty', 'full_vs_psi_uncertainty'),
            ('full', 'uncertainty', 'full_vs_uncertainty'),
            ('full', 'constant', 'full_vs_constant'),
            ('knn_uncertainty', 'uncertainty', 'knn_uncertainty_vs_uncertainty'),
            ('knn_uncertainty', 'constant', 'knn_uncertainty_vs_constant'),
        ]
        for estimator in ESTIMATORS:
            localized = {feature: pred[f'{estimator}:{feature}'] for feature in FEATURE_SETS}
            localized['constant'] = constant
            for first, second, contrast_name in comparison_pairs:
                rows = compare_pair(y, target, localized, draws, first, second)
                for row in rows:
                    comparison_rows.append({'scenario': scenario, 'workload_id': workload_id,
                                            'estimator': estimator, 'contrast_name': contrast_name, **row})
            if estimator in ('interaction_ols', 'shallow_rf'):
                for row in compare_did(y, target, pred, draws, estimator):
                    did_rows.append({'scenario': scenario, 'workload_id': workload_id, 'estimator': estimator, **row})

        parity.extend(published_parity(dataset, pred, tables))
    # Decision rows apply the frozen rule per workload. S1 consistency is the count of favorable fold contrasts;
    # fold batches are never pooled to create an S1 point estimate.
    s1_records = [s1_cache[w] for w in sorted(s1_cache)]
    s1_did_summary = {est: s1_equal_fold_did(s1_records, est, 'mse')
                      for est in ('interaction_ols', 'shallow_rf')}
    s1_favorable = {}
    for estimator in ESTIMATORS:
        s1_favorable[estimator] = sum(
            scores(r['dataset']['y'], r['pred'][f'{estimator}:full'], r['dataset']['target'])['mse'] <
            scores(r['dataset']['y'], r['pred'][f'{estimator}:psi_uncertainty'], r['dataset']['target'])['mse']
            for r in s1_records)
    for workload_key, record in fold_records.items():
        scenario, workload_id = workload_key.split(':', 1)
        cached = s1_cache.get(workload_id) if scenario == 'S1' else None
        if cached is None:
            # S0 cache is retained below in workload_cache too.
            cached = workload_cache[workload_key]
        d, pred = cached['dataset'], cached['pred']
        y, day, target = d['y'], d['day'], d['target']
        for estimator in ESTIMATORS:
            full_stat = scores(y, pred[f'{estimator}:full'], target)
            base_stat = scores(y, pred[f'{estimator}:psi_uncertainty'], target)
            uncertainty_stat = scores(y, pred[f'{estimator}:uncertainty'], target)
            const_stat = scores(y, pred['constant:constant'], target)
            comp = next(r for r in comparison_rows if r['scenario'] == scenario and r['workload_id'] == workload_id
                        and r['estimator'] == estimator and r['contrast_name'] == 'full_vs_psi_uncertainty'
                        and r['metric'] == 'mse')
            relative = (base_stat['mse'] - full_stat['mse']) / base_stat['mse'] if base_stat['mse'] else None
            ci_favorable = comp['ci95_hi'] is not None and comp['ci95_hi'] < 0
            if scenario == 'S0':
                day_deltas = []
                for name in d['days']:
                    ix = np.asarray([str(v) == name for v in day])
                    day_deltas.append(scores(y[ix], pred[f'{estimator}:full'][ix], target[ix])['mse'] -
                                      scores(y[ix], pred[f'{estimator}:psi_uncertainty'][ix], target[ix])['mse'])
                favorable_consistency, consistency_required = sum(v < 0 for v in day_deltas), 5
            else:
                favorable_consistency, consistency_required = s1_favorable[estimator], 4
            practical = (relative is not None and relative >= 0.05 and ci_favorable and
                         favorable_consistency >= consistency_required and
                         full_stat['mse'] < uncertainty_stat['mse'] and full_stat['mse'] < const_stat['mse'])
            did = next((r for r in did_rows if r['scenario'] == scenario and r['workload_id'] == workload_id
                        and r['estimator'] == estimator and r['metric'] == 'mse'), None)
            if scenario == 'S1' and estimator in s1_did_summary:
                nonlinear_did = s1_did_summary[estimator]
            else:
                nonlinear_did = did or {}
            did_favorable = (nonlinear_did.get('ci95_hi') is not None and nonlinear_did['ci95_hi'] < 0)
            decisions.append({'scenario': scenario, 'workload_id': workload_id, 'estimator': estimator,
                              'full_mse': full_stat['mse'], 'psi_uncertainty_mse': base_stat['mse'],
                              'relative_mse_reduction': relative, 'delta_mse_ci95_lo': comp['ci95_lo'],
                              'delta_mse_ci95_hi': comp['ci95_hi'], 'ci_favorable': ci_favorable,
                              'full_mse_below_uncertainty': full_stat['mse'] < uncertainty_stat['mse'],
                              'full_mse_below_constant': full_stat['mse'] < const_stat['mse'],
                              'favorable_s0_days_or_s1_folds': favorable_consistency,
                              'consistency_required': consistency_required,
                              'meets_full_practical_effect_rule': bool(practical),
                              'nonlinear_did_delta_mse': (nonlinear_did.get('delta_equal_fold_mean') if scenario == 'S1'
                                                          else nonlinear_did.get('delta_first_minus_second')),
                              'nonlinear_did_ci95_lo': nonlinear_did.get('ci95_lo'),
                              'nonlinear_did_ci95_hi': nonlinear_did.get('ci95_hi'),
                              'nonlinear_did_scope': 'S1_equal_fold' if scenario == 'S1' else 'workload',
                              'meets_nonlinear_familiarity_rule': bool(practical and estimator != 'ols' and did_favorable),
                              'thresholds_from_register': True})

    # S1 equal-fold mean contrasts; same resampled calendar-day choices are used in each fold.
    s1_summary_rows = []
    s1_pairs = [('full', 'psi_uncertainty'), ('full', 'uncertainty'), ('full', 'constant'),
                ('knn_uncertainty', 'uncertainty'), ('knn_uncertainty', 'constant')]
    for estimator in ESTIMATORS:
        for first, second in s1_pairs:
            for metric in METRICS:
                summary = s1_equal_fold_pair(s1_records, estimator, first, second, metric)
                s1_summary_rows.append({'estimator': estimator, 'contrast': f'{first}_minus_{second}',
                                        'metric': metric, **summary})
        if estimator in ('interaction_ols', 'shallow_rf'):
            for metric in METRICS:
                s1_summary_rows.append({'estimator': estimator, 'contrast': f'{estimator}_DID_vs_ols',
                                        'metric': metric, **s1_equal_fold_did(s1_records, estimator, metric)})

    write_csv(output / 'predictions.csv', prediction_rows)
    write_csv(output / 'metrics.csv', result_rows)
    write_csv(output / 'daily_metrics.csv', daily_rows)
    write_csv(output / 'paired_comparisons.csv', comparison_rows)
    write_csv(output / 'nonlinear_difference_in_differences.csv', did_rows)
    write_csv(output / 's1_equal_fold_comparisons.csv', s1_summary_rows)
    write_csv(output / 'timings.csv', timing_rows)
    write_csv(output / 'decision_rules.csv', decisions)
    write_csv(output / 'parity_checks.csv', parity)
    elapsed = time.perf_counter() - start
    peak = current_peak_rss_bytes()
    if elapsed > 7200 or peak > 4 * 1024**3:
        raise RuntimeError('MSE resource cap exceeded after output; report failure, do not continue')
    manifest = {
        'schema_version': 1, 'protocol': 'configs/research/mse-evaluation/analysis.yaml',
        'protocol_sha256': sha256(config_path), 'protocol_commit': '16f3e5975021a30943e92789b50e0925751c8f20',
        'execution_commit': os.popen('git rev-parse HEAD').read().strip(),
        'base_commit': config['base_commit'], 'input_cell_ids': [r['cell_id'] for r in config['inputs']['cells']],
        'input_attempt_manifest_hashes': {r['cell_id']: r['attempt_manifest_sha256'] for r in config['inputs']['cells']},
        'source_validation': 'all input hashes and attempt-manifest digests matched before fit',
        'workloads': fold_records, 'published_ols_parity_checks': parity,
        'models': {'estimators': ESTIMATORS, 'feature_sets': FEATURE_SETS, 'bootstrap_draws': BOOTSTRAPS, 'seed': SEED},
        'runtime': {'wall_seconds': elapsed, 'process_cpu_seconds': time.process_time()-cpu_start,
                    'peak_rss_bytes': peak, 'rss_limit_bytes': 4*1024**3, 'wall_limit_seconds': 7200},
        'environment': {'platform': platform.platform(), 'python': sys.version,
                        'numpy': np.__version__, 'sklearn': __import__('sklearn').__version__},
        'outputs': ['predictions.csv','metrics.csv','daily_metrics.csv','paired_comparisons.csv',
                    'nonlinear_difference_in_differences.csv','s1_equal_fold_comparisons.csv','timings.csv',
                    'decision_rules.csv','parity_checks.csv'],
        'note': 'S1 equal-fold summaries preserve folds and shared calendar-day bootstrap draws; per-fold results remain visible.'
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    checks = []
    for file in sorted(output.iterdir()):
        if file.is_file() and file.name != 'SHA256SUMS':
            checks.append(f'{sha256(file)}  {file.name}')
    (output / 'SHA256SUMS').write_text('\n'.join(checks) + '\n')
    return output


def main(argv=None):
    print(run(argv))


if __name__ == '__main__':
    main()
