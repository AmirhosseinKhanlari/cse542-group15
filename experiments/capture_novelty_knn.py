"""One frozen 1-NN novelty comparison against capture_novelty's saved B predictions."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from experiments import capture_novelty as old
from pipeline import snapshots
from pipeline.app_groups import AppGroups
from pipeline.app_partitioning import app_batches
from pipeline.reserve import check_not_reserved

CONFIG = Path('configs/capture_novelty_knn.json')
MANIFEST = Path('splits/capture_novelty_feasibility.json')
SCORES = Path('results/capture_novelty_feasibility_20261124/scores.csv')


def scale_from_training(train, test):
    train, test = np.asarray(train, float), np.asarray(test, float)
    mean, std = train.mean(axis=0), train.std(axis=0)
    keep = std > 0
    if not keep.any():
        raise ValueError('all profile coordinates are constant in training')
    return (train[:, keep] - mean[keep]) / std[keep], (test[:, keep] - mean[keep]) / std[keep], keep


def nearest(train, test):
    # Training IDs are sorted: argmin resolves exact ties to the first ID.
    distances = np.sqrt(((test[:, None, :] - train[None, :, :]) ** 2).sum(axis=2))
    ix = np.argmin(distances, axis=1)
    return distances[np.arange(len(test)), ix], ix


def check_folds(man, groups):
    items = man['items']
    check_not_reserved(items)
    dev = set().union(*(groups.group(g) for g in ('training', 'validation', 'detector_calibration', 'replay')))
    if not set(items) <= dev or len({v['identity'] for v in items.values()}) != len(items):
        raise ValueError('population not development-only or APK identities overlap')
    for family, fold in man['folds'].items():
        roles = [set(fold[k]) for k in ('train', 'calibration', 'known_test', 'unknown_test', 'excluded_known')]
        if set.union(*roles) != set(items) or sum(map(len, roles)) != len(items):
            raise ValueError(f'overlapping or missing roles: {family}')
        if roles[3] != {c for c, v in items.items() if v['family'] == family}:
            raise ValueError(f'family holdout mismatch: {family}')


def load_profiles(man, cfg):
    items = man['items']
    arrays = {key: [] for key in items}
    for batch in app_batches(old.DATA, items, 50000):
        ids = batch.metadata.app_id.astype(str).to_numpy()
        t = pd.to_datetime(batch.metadata.timestamp)
        for cap in np.unique(ids):
            mask = ids == cap
            elapsed = (t[mask] - pd.Timestamp(items[cap]['start'])).dt.total_seconds().to_numpy()
            duration = batch.features.loc[mask, 'Flow Duration'].to_numpy(dtype=float) / 1e6
            selected = (elapsed >= 0) & (elapsed < cfg['window_seconds']) & (elapsed + duration <= cfg['window_seconds'])
            arrays[cap].append(batch.features.loc[mask, cfg['features']].to_numpy(dtype=np.float64)[selected])
    profiles = {}
    for cap, chunks in arrays.items():
        if not chunks or not any(len(x) for x in chunks):
            raise ValueError(f'no completed flows: {cap}')
        profiles[cap] = old.profiles(np.concatenate(chunks), cfg)[0]
    return profiles


def analyze(profiles, man, cfg, reference, e):
    items, results, records = man['items'], {}, []
    reference = reference.set_index(['holdout', 'role', 'capture'], verify_integrity=True)
    for family, fold in man['folds'].items():
        train, cal, known, unknown = (fold[k] for k in ('train', 'calibration', 'known_test', 'unknown_test'))
        eval_ids = cal + known + unknown
        x_train = np.array([profiles[c] for c in train])
        x_eval = np.array([profiles[c] for c in eval_ids])
        y_train = np.array([items[c]['family'] for c in train])
        rf = RandomForestClassifier(n_estimators=cfg['trees'], min_samples_leaf=cfg['min_samples_leaf'],
                                    random_state=cfg['seed'], n_jobs=-1).fit(x_train, y_train)
        probabilities = rf.predict_proba(x_eval)
        rf_score, rf_class = 1 - probabilities.max(axis=1), rf.classes_[probabilities.argmax(axis=1)]
        scaled_train, scaled_eval, mask = scale_from_training(x_train, x_eval)
        dist, nearest_idx = nearest(scaled_train, scaled_eval)
        roles = ['calibration'] * len(cal) + ['known_test'] * len(known) + ['unknown_test'] * len(unknown)
        original = np.array([reference.loc[(family, role, cap), 'B'] for role, cap in zip(roles, eval_ids)], float)
        if not np.allclose(rf_score, original, rtol=0, atol=e['score_tolerance']):
            raise ValueError(f'B scores differ in {family}: max {np.max(np.abs(rf_score - original))}')
        y_binary = np.r_[np.zeros(len(known)), np.ones(len(unknown))]
        b_eval, e_eval = rf_score[len(cal):], dist[len(cal):]
        threshold = old.cutoff(dist[:len(cal)], e['target_calibration_fpr'])
        known_slice = slice(len(cal), len(cal) + len(known))
        true_known = [items[cap]['family'] for cap in known]
        neighbors = np.array([train[i] for i in nearest_idx])
        nn_class = np.array([items[c]['family'] for c in neighbors])
        pairs = [(u, k) for u in unknown for k in known
                 if items[u]['source'] == items[k]['source'] and items[u]['day'] == items[k]['day']]
        values = dict(zip(eval_ids, dist))
        paired_auc = np.mean([(values[u] > values[k]) + 0.5 * (values[u] == values[k]) for u, k in pairs]) if pairs else None
        result = {'B_auc': float(roc_auc_score(y_binary, b_eval)), 'E_auc': float(roc_auc_score(y_binary, e_eval)),
                  'false_positives': int((dist[known_slice] > threshold).sum()),
                  'detections': int((dist[len(cal) + len(known):] > threshold).sum()),
                  'known_test': len(known), 'unknown_test': len(unknown), 'calibration': len(cal), 'train': len(train),
                  'training_features_nonconstant': int(mask.sum()), 'threshold': threshold,
                  'known_rf_balanced_accuracy': float(balanced_accuracy_score(true_known, rf_class[known_slice])),
                  'known_nn_balanced_accuracy': float(balanced_accuracy_score(true_known, nn_class[known_slice])),
                  'chance_balanced_accuracy': 1 / len(set(y_train)),
                  'matched_pairs': len(pairs), 'matched_auc': float(paired_auc) if paired_auc is not None else None,
                  'matched_unknown_apks': len({u for u, _ in pairs}), 'matched_known_apks': len({k for _, k in pairs}),
                  'B_max_score_error': float(np.max(np.abs(rf_score - original)))}
        result['E_minus_B'] = result['E_auc'] - result['B_auc']
        results[family] = result
        for i, (cap, role) in enumerate(zip(eval_ids, roles)):
            records.append({'holdout': family, 'role': role, 'capture': cap, 'family': items[cap]['family'],
                            'source': items[cap]['source'], 'day': items[cap]['day'], 'B': rf_score[i], 'E': dist[i],
                            'rf_predicted_family': rf_class[i], 'nearest_capture': neighbors[i],
                            'nearest_family': nn_class[i]})
    return results, records


def run(output):
    if os.environ.get('CSE542_ALLOW_FINAL_TEST'):
        raise ValueError('reserve override is not allowed')
    if Path(output).exists():
        raise FileExistsError(output)
    e, cfg, man = (json.loads(p.read_text()) for p in (CONFIG, old.CONFIG, MANIFEST))
    for path, key in ((old.CONFIG, 'original_config_sha256'), (MANIFEST, 'manifest_sha256'),
                      (SCORES, 'original_scores_sha256'), (Path(old.__file__), 'original_code_sha256')):
        if old.sha(path) != e[key]:
            raise ValueError(f'frozen digest mismatch: {path}')
    v2_text = subprocess.check_output(['git', 'show', old.V2_REF], text=True)
    if (man['dataset_sha256'] != old.sha(old.DATA) or man['groups_sha256'] != old.sha(old.GROUPS)
            or man['summary_sha256'] != old.sha(old.SUMMARY)
            or man['v2_metadata_sha256'] != hashlib.sha256(v2_text.encode()).hexdigest()):
        raise ValueError('original dataset or metadata digest mismatch')
    check_folds(man, AppGroups.load(old.GROUPS))
    profiles = load_profiles(man, cfg)
    results, records = analyze(profiles, man, cfg, pd.read_csv(SCORES), e)
    macro = {name: float(np.mean([r[name] for r in results.values()])) for name in ('B_auc', 'E_auc')}
    without_selfmite = {name: float(np.mean([r[name] for f, r in results.items() if f != 'Selfmite']))
                        for name in ('B_auc', 'E_auc')}
    criteria = e['decision']
    checks = {'macro_auc': macro['E_auc'] >= criteria['minimum_macro_auc'],
              'macro_gain': macro['E_auc'] - macro['B_auc'] >= criteria['minimum_macro_gain'],
              'improving_families': sum(r['E_minus_B'] > 0 for r in results.values()) >= criteria['minimum_improving_families']}
    summary = {'folds': results, 'macro': macro, 'macro_without_selfmite': without_selfmite, 'numeric_checks': checks,
               'collection_strata_review_required': True, 'config_sha256': old.sha(CONFIG),
               'original_manifest_sha256': old.sha(MANIFEST), 'original_scores_sha256': old.sha(SCORES),
               'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                               'sklearn': sklearn.__version__, 'platform': platform.platform()}}
    work = snapshots.begin(output)
    (work / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    pd.DataFrame(records).to_csv(work / 'scores.csv', index=False)
    snapshots.finish(work, output, experiment='experiments.capture_novelty_knn', configs={'config': CONFIG},
                     resolved=e, seeds={'rf': cfg['seed']},
                     inputs={'dataset': {'path': str(old.DATA), 'sha256': man['dataset_sha256']},
                             'manifest': {'path': str(MANIFEST), 'sha256': old.sha(MANIFEST)},
                             'original_scores': {'path': str(SCORES), 'sha256': old.sha(SCORES)}})
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    run(parser.parse_args().output)
