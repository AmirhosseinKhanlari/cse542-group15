"""Compare nested app-level training sets against the same held-out replay."""
import argparse
import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from experiments.model_search import _load_rows
from experiments.random_forest_baseline import _app_partition_signature
from pipeline.app_partitioning import AppDisjointPartitions


def summarize_counts(matrix, family):
    (tn, fp), (fn, tp) = matrix.tolist()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    total = tn + fp + fn + tp
    return {'confusion_matrix': [[tn, fp], [fn, tp]],
            'accuracy': (tn + tp) / total, 'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            'benign_flag_rate': fp / (tn + fp) if tn + fp else None,
            'seen_adware_recall': family['seen_correct'] / family['seen_total'] if family['seen_total'] else None,
            'unseen_adware_recall': family['unseen_correct'] / family['unseen_total'] if family['unseen_total'] else None}


def training_stages(assignments):
    """Return nested sets; replay stays independent of every training stage."""
    keys = ('train_apps', 'validation_apps', 'detector_calibration_apps', 'replay_apps')
    train, validation, calibration, replay = (set(assignments[key]) for key in keys)
    sets = (train, validation, calibration, replay)
    if any(left & right for i, left in enumerate(sets) for right in sets[i + 1:]):
        raise ValueError('app assignment partitions overlap')
    if any(not group for group in sets):
        raise ValueError('all app assignment partitions must be nonempty')
    return [train, train | validation, train | validation | calibration], replay


def run(data, sweep_dir, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    sweep = Path(sweep_dir)
    prior = json.loads((sweep / 'summary.json').read_text())
    assignments = json.loads((sweep / 'app_assignments.json').read_text())
    stages, replay_apps = training_stages(assignments)
    parts = AppDisjointPartitions(data, seed=prior['seed'])
    if (_app_partition_signature(data, parts) != prior['dataset_signature']
            or stages[0] != parts.training_apps
            or (stages[-1] | replay_apps) != (parts.training_apps | parts.replay_apps)):
        raise ValueError('dataset or app assignments do not match the saved baseline')
    unseen = set(assignments['unseen_families'])
    if unseen != set(parts.summary['unseen_replay_families']):
        raise ValueError('unseen family does not match the saved baseline')
    app_info = {}
    for batch in pq.ParquetFile(data).iter_batches(batch_size=65536, columns=['app_id', 'family', 'y']):
        for app, family, label in batch.to_pandas().itertuples(index=False, name=None):
            item = (str(family), int(label))
            if app in app_info and app_info[app][:2] != item:
                raise ValueError(f'inconsistent metadata for app {app!r}')
            previous = app_info.get(app, (item[0], item[1], 0))
            app_info[app] = (item[0], item[1], previous[2] + 1)
    if any(app_info[a][0] in unseen for apps in stages for a in apps):
        raise ValueError('unseen-family app found in training')

    def describe(apps):
        return {'apps': len(apps),
                'benign_apps': sum(app_info[a][1] == 0 for a in apps),
                'adware_apps': sum(app_info[a][1] == 1 for a in apps),
                'benign_flows': sum(app_info[a][2] for a in apps if app_info[a][1] == 0),
                'adware_flows': sum(app_info[a][2] for a in apps if app_info[a][1] == 1)}

    baseline = prior['baseline_heldout']
    baseline_tn, baseline_fp = baseline['confusion_matrix'][0]
    baseline = {**baseline, 'benign_flag_rate': baseline_fp / (baseline_tn + baseline_fp)}
    results = [{'name': 'original_training', 'training': describe(stages[0]),
                'metrics': baseline, 'source': 'existing saved experiment; no retraining'}]
    (output / 'assignments.json').write_text(json.dumps({
        'training_stages': [sorted(s) for s in stages], 'replay_apps': sorted(replay_apps),
        'unseen_families': sorted(unseen)}, indent=2) + '\n')
    for name, apps in zip(('plus_validation_apps', 'plus_all_reserved_apps'), stages[1:]):
        counts = describe(apps)
        rows = counts['benign_flows'] + counts['adware_flows']
        print(f'{name}: training {len(apps)} apps and {rows:,} flows', flush=True)
        x, y = _load_rows(parts, apps, rows)
        model = RandomForestClassifier(n_estimators=100, random_state=prior['seed'], n_jobs=1)
        started = time.perf_counter()
        model.fit(x, y)
        training_seconds = time.perf_counter() - started
        del x, y
        matrix = np.zeros((2, 2), dtype=np.int64)
        family = {'seen_total': 0, 'seen_correct': 0, 'unseen_total': 0, 'unseen_correct': 0}
        replay_count = 0
        for batch in parts._batches(replay_apps, 10000):
            predicted = model.predict(batch.features.to_numpy(dtype=np.float32))
            labels = batch.labels.to_numpy()
            matrix += confusion_matrix(labels, predicted, labels=[0, 1])
            is_unseen = batch.metadata.family.isin(unseen).to_numpy() & (labels == 1)
            for key, mask in (('unseen', is_unseen), ('seen', ~is_unseen & (labels == 1))):
                family[key + '_total'] += int(mask.sum())
                family[key + '_correct'] += int(predicted[mask].sum())
            replay_count += len(labels)
            if batch.batch_id % 25 == 0:
                print(f'{name}: evaluated replay batch {batch.batch_id}', flush=True)
        if replay_count != sum(sum(row) for row in baseline['confusion_matrix']):
            raise ValueError('replay flow count differs from saved baseline')
        results.append({'name': name, 'training': counts,
                        'metrics': summarize_counts(matrix, family), 'training_seconds': training_seconds})
        (output / 'partial_results.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
        print(f'{name}: training {training_seconds:.1f}s; F1 {results[-1]["metrics"]["f1"]:.4f}', flush=True)
        del model
        gc.collect()
    summary = {'dataset_signature': prior['dataset_signature'], 'seed': prior['seed'],
               'classifier': 'RandomForestClassifier, 100 trees, no class weighting',
               'threshold': 0.5, 'replay_apps': len(replay_apps),
               'replay_flows': sum(sum(row) for row in baseline['confusion_matrix']),
               'unseen_families': sorted(unseen), 'stages': results,
               'peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)),
               'limitations': ['One seeded nested app split and one unseen family.',
                               'The replay has appeared in earlier exploratory experiments and is not a fresh test.',
                               'Training and replay are app-disjoint but do not enforce a causal time cutoff.',
                               'Added apps are mostly benign; the training class mix changes along with app count.',
                               'The final stage uses previously reserved detector-calibration apps for training; new independent calibration apps are required before using that model for drift detection.',
                               'This is classifier evaluation only; no detector was calibrated or tested.']}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data-cleaning/output/flows_sorted.parquet')
    parser.add_argument('--sweep-dir', default='results/model_sweep_20261103')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run(args.data, args.sweep_dir, args.output)


if __name__ == '__main__':
    main()
