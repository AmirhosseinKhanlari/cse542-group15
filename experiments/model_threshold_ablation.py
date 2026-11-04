"""Evaluate the saved baseline at its original and validation-selected thresholds."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from experiments.random_forest_baseline import _app_partition_signature
from pipeline.app_partitioning import AppDisjointPartitions
from pipeline.classifier import BaselineClassifier


def run(data, model_path, sweep_dir, output):
    sweep, output = Path(sweep_dir), Path(output)
    if output.exists():
        raise FileExistsError(output)
    summary = json.loads((sweep / 'summary.json').read_text())
    validation = json.loads((sweep / 'validation.json').read_text())
    assignments = json.loads((sweep / 'app_assignments.json').read_text())
    parts = AppDisjointPartitions(data, seed=summary['seed'])
    signature = _app_partition_signature(data, parts)
    model = BaselineClassifier.load(model_path)
    if signature != summary['dataset_signature'] or model.app_partition_signature != signature:
        raise ValueError('dataset or baseline model does not match the original split')
    replay = set(assignments['replay_apps'])
    if replay & parts.training_apps or not replay <= parts.replay_apps:
        raise ValueError('replay apps are not disjoint from training')
    tuned = next(row['threshold'] for row in validation['candidates'] if row['name'] == 'random_forest_default')
    matrices = {name: np.zeros((2, 2), dtype=np.int64) for name in ('default', 'validation_tuned')}
    unseen = set(assignments['unseen_families'])
    family = {name: {'seen_total': 0, 'seen_correct': 0, 'unseen_total': 0, 'unseen_correct': 0} for name in matrices}
    for batch in parts._batches(replay, 10000):
        scores = model.predict_adware_probability(batch.features).to_numpy()
        y = batch.labels.to_numpy()
        is_unseen = batch.metadata.family.isin(unseen).to_numpy() & (y == 1)
        for name, threshold in (('default', 0.5), ('validation_tuned', tuned)):
            prediction = scores > threshold
            matrices[name] += confusion_matrix(y, prediction, labels=[0, 1])
            for key, mask in (('unseen', is_unseen), ('seen', (y == 1) & ~is_unseen)):
                family[name][key + '_total'] += int(mask.sum())
                family[name][key + '_correct'] += int(prediction[mask].sum())
        if batch.batch_id % 25 == 0:
            print(f'Baseline replay batch {batch.batch_id}', flush=True)
    def metrics(name):
        (tn, fp), (fn, tp) = matrices[name].tolist()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        counts = family[name]
        return {'confusion_matrix': [[tn, fp], [fn, tp]], 'accuracy': (tn + tp)/(tn + fp + fn + tp),
                'precision': precision, 'recall': recall,
                'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                'seen_adware_recall': counts['seen_correct'] / counts['seen_total'],
                'unseen_adware_recall': counts['unseen_correct'] / counts['unseen_total']}
    result = {'baseline_default_threshold': 0.5, 'baseline_tuned_threshold': tuned,
              'default': metrics('default'), 'validation_tuned': metrics('validation_tuned'),
              'selected_balanced_forest': summary['selected_heldout'],
              'replay_apps': len(replay), 'limitations': summary['limitations']}
    if result['default']['confusion_matrix'] != summary['baseline_heldout']['confusion_matrix']:
        raise ValueError('baseline replay does not match the original search')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(result, indent=2), flush=True)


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
