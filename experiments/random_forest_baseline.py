"""Train or load a baseline and evaluate chronological Parquet replay batches."""
import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from pipeline.classifier import BaselineClassifier
from pipeline.parquet_replay import ParquetPartitions


def evaluate_batch(classifier, batch):
    if not batch.labels.isin([0, 1]).all() or len(batch.labels) == 0:
        raise ValueError('evaluation labels must be nonempty and contain only 0 or 1')
    start = time.perf_counter()
    predictions = classifier.predict(batch.features)
    inference_seconds = time.perf_counter() - start
    if len(predictions) != len(batch.labels):
        raise ValueError('classifier must produce one prediction per flow')
    precision, recall, f1, _ = precision_recall_fscore_support(
        batch.labels, predictions, average='binary', pos_label=1, zero_division=0)
    matrix = confusion_matrix(batch.labels, predictions, labels=[0, 1])
    return {'batch_id': batch.batch_id, 'flows': len(batch.labels),
            'accuracy': float(accuracy_score(batch.labels, predictions)),
            'precision': float(precision), 'recall': float(recall), 'f1': float(f1),
            'confusion_matrix': matrix.tolist(), 'inference_seconds': inference_seconds}


def peak_memory_bytes():
    # ru_maxrss is bytes on macOS and KiB on Linux; this is a process-wide peak.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == 'darwin' else value * 1024)


def _app_partition_signature(parquet_path, parts):
    """Bind models to both the actual source file and selected training apps."""
    digest = hashlib.sha256()
    with Path(parquet_path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    app_bytes = json.dumps(sorted(parts.training_apps), ensure_ascii=False,
                           separators=(',', ':')).encode('utf-8')
    return {'dataset_sha256': digest.hexdigest(),
            'training_apps_sha256': hashlib.sha256(app_bytes).hexdigest()}


def run_experiment(parquet_path, *, batch_size=10000, model_in=None, model_out=None,
                   seed=42, n_estimators=100, n_jobs=1, strategy='global_timestamp',
                   partition_seed=42, unseen_families=()):
    if strategy == 'global_timestamp':
        if unseen_families:
            raise ValueError('unseen_families requires app_disjoint partitioning')
        parts = ParquetPartitions(parquet_path)
        signature = None
    elif strategy == 'app_disjoint':
        from pipeline.app_partitioning import AppDisjointPartitions
        parts = AppDisjointPartitions(parquet_path, seed=partition_seed,
                                      unseen_families=tuple(unseen_families))
        signature = _app_partition_signature(parquet_path, parts)
    else:
        raise ValueError(f'unknown partition strategy: {strategy}')
    if model_in is not None and model_out is not None:
        raise ValueError('model_in and model_out cannot be used together')
    if model_out is not None and Path(model_out).exists():
        raise FileExistsError(f'model output already exists: {model_out}')
    if model_in is not None:
        classifier = BaselineClassifier.load(model_in)
        saved_signature = getattr(classifier, 'app_partition_signature', None)
        if signature is not None and saved_signature != signature:
            raise ValueError('loaded model has no matching app-disjoint dataset and training-app signature')
        if signature is None and saved_signature is not None:
            raise ValueError('app-disjoint model cannot be used with global_timestamp partitioning')
    else:
        classifier = BaselineClassifier(random_state=seed, n_estimators=n_estimators, n_jobs=n_jobs)
        classifier.fit_batches(parts.training_batches(batch_size), parts.train_count)
        if signature is not None:
            classifier.app_partition_signature = signature
        if model_out is not None:
            classifier.save(model_out)
    results = [evaluate_batch(classifier, batch) for batch in parts.replay_batches(batch_size)]
    if (sum(batch['flows'] for batch in results) != parts.total_count - parts.train_count
            or [batch['batch_id'] for batch in results] != list(range(len(results)))):
        raise ValueError('replay iterator did not produce all expected rows in order')
    return {'model_source': 'loaded' if model_in is not None else 'trained',
            'model_training_seconds': classifier.training_seconds,
            'model_training_rows': classifier.training_rows,
            'dataset_training_rows': parts.train_count, 'dataset_total_rows': parts.total_count,
            'partition_strategy': strategy,
            'partition_seed': partition_seed if strategy == 'app_disjoint' else None,
            'partition_summary': parts.summary if strategy == 'app_disjoint' else None,
            'partition_signature': signature,
            'feature_names': list(classifier.feature_names),
            'random_state': classifier.model.random_state,
            'n_estimators': classifier.model.n_estimators,
            'process_peak_memory_bytes': peak_memory_bytes(), 'batches': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sorted_parquet', type=Path)
    parser.add_argument('--batch-size', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-estimators', type=int, default=100)
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--partition-strategy', choices=['global_timestamp', 'app_disjoint'],
                        default='global_timestamp')
    parser.add_argument('--partition-seed', type=int, default=42)
    parser.add_argument('--unseen-family', action='append', default=[],
                        help='Hold out this adware family from training; repeat as needed')
    models = parser.add_mutually_exclusive_group()
    models.add_argument('--model-in', type=Path, help='Load an existing model without training')
    models.add_argument('--model-out', type=Path, help='Save newly trained model')
    parser.add_argument('--output', type=Path, help='JSON results path')
    args = parser.parse_args()
    prefix = 'app_disjoint' if args.partition_strategy == 'app_disjoint' else 'random_forest'
    model_out = None if args.model_in else (args.model_out or Path(f'results/{prefix}.joblib'))
    output = args.output or Path(f'results/{prefix}.json')
    for path in (model_out, output):
        if path is not None and path.exists():
            raise FileExistsError(f'output already exists: {path}')
    if model_out is not None and model_out.resolve() == output.resolve():
        raise ValueError('model and results must use different output paths')
    report = run_experiment(args.sorted_parquet, batch_size=args.batch_size, model_in=args.model_in,
                            model_out=model_out, seed=args.seed, n_estimators=args.n_estimators,
                            n_jobs=args.n_jobs, strategy=args.partition_strategy,
                            partition_seed=args.partition_seed, unseen_families=args.unseen_family)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f"Wrote {len(report['batches'])} batch results to {output}")


if __name__ == '__main__':
    main()
