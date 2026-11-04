"""Compare uniform and app-balanced adware sampling on held-out families."""
import argparse
import gc
import json
import random
import resource
import threading
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from experiments.adware_coverage_check import sample_rows, watchdog
from experiments.app_coverage_check import summarize_counts, training_stages
from experiments.random_forest_baseline import _app_partition_signature
from pipeline.app_partitioning import AppDisjointPartitions
from pipeline.partitioning import FEATURE_COLUMNS


def assignments(info, train, replay, heldout, seed):
    benign = {a for a in train if info[a][1] == 0}
    candidates = {a for a in train if info[a][1] == 1}
    test = set(replay)
    held = {a for a in candidates if info[a][0] == heldout}
    substitutes = sorted(a for a in replay if info[a][1] == 1 and info[a][0] == 'Selfmite')
    random.Random(seed).shuffle(substitutes)
    substitutes = set(substitutes[:2])
    if not held or len(substitutes) != 2:
        raise ValueError('Need held-out training apps and two Selfmite substitutes')
    candidates = (candidates - held) | substitutes
    test = (test - substitutes) | held
    if (benign | candidates) & test or any(info[a][0] == heldout for a in candidates):
        raise ValueError('Invalid held-out assignment')
    return benign, candidates, test



def reduced_coverage(info, apps, seed):
    """Select approximately half of each family deterministically."""
    groups = {}
    for app in sorted(apps):
        groups.setdefault(info[app][0], []).append(app)
    rng = random.Random(seed)
    selected = set()
    for family in sorted(groups):
        group = groups[family][:]
        rng.shuffle(group)
        selected.update(group[:max(1, len(group) // 2)])
    return selected


def quotas(counts, total, seed):
    """Allocate near-equal counts, redistributing capacity from smaller apps."""
    if total < len(counts) or total > sum(counts.values()):
        raise ValueError('Insufficient sample size or available flows')
    remaining = dict(counts)
    result = {app: 0 for app in counts}
    rng = random.Random(seed)
    while total:
        apps = sorted(a for a, capacity in remaining.items() if capacity)
        if not apps:
            raise ValueError('Insufficient capacity')
        share, remainder = divmod(total, len(apps))
        rng.shuffle(apps)
        for index, app in enumerate(apps):
            amount = min(remaining[app], share + (index < remainder))
            result[app] += amount
            remaining[app] -= amount
            total -= amount
    return result


def balanced_rows(parts, info, apps, total, seed):
    counts = {app: info[app][2] for app in apps}
    allocation = quotas(counts, total, seed)
    rng = np.random.default_rng(seed)
    positions = {app: np.sort(rng.choice(counts[app], allocation[app], replace=False))
                 for app in sorted(apps)}
    offsets = {app: 0 for app in apps}
    x = np.empty((total, len(FEATURE_COLUMNS)), dtype=np.float32)
    dest = 0
    for batch in parts._batches(apps, 10000):
        frame = batch.metadata.app_id
        for app, indices in frame.groupby(frame, sort=False, observed=True).indices.items():
            start = offsets[app]
            end = start + len(indices)
            left, right = np.searchsorted(positions[app], (start, end))
            local = indices[positions[app][left:right] - start]
            if len(local):
                if not np.all(batch.labels.iloc[local].to_numpy() == 1):
                    raise ValueError('Unexpected adware label')
                x[dest:dest + len(local)] = batch.features.iloc[local].to_numpy(dtype=np.float32)
                dest += len(local)
            offsets[app] = end
    if dest != total or offsets != counts:
        raise ValueError('Sample or source count mismatch')
    return x, allocation


def run(data, sweep_dir, output, resume_from=None, coverage="high", methods=("uniform", "app_balanced")):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    threading.Thread(target=watchdog, daemon=True).start()
    sweep = Path(sweep_dir)
    prior = json.loads((sweep / 'summary.json').read_text())
    stages, replay = training_stages(json.loads((sweep / 'app_assignments.json').read_text()))
    parts = AppDisjointPartitions(data, seed=prior['seed'])
    if _app_partition_signature(data, parts) != prior['dataset_signature']:
        raise ValueError('Dataset differs from original experiment')
    info = {}
    for batch in pq.ParquetFile(data).iter_batches(batch_size=65536, columns=['app_id', 'family', 'y']):
        for (app, family, label), count in batch.to_pandas().groupby(['app_id', 'family', 'y'], observed=True).size().items():
            item = (str(family), int(label))
            if app in info and info[app][:2] != item:
                raise ValueError('Inconsistent app metadata')
            info[app] = (*item, info.get(app, (*item, 0))[2] + int(count))
    if stages[-1] | replay != set(info):
        raise ValueError('App assignments do not cover dataset')
    configs = [(f, s, *assignments(info, stages[-1], replay, f, s))
               for f in ('Dowgin', 'Gooligan', 'Youmi') for s in (42, 7)]
    if coverage == 'low':
        configs = [(family, seed, benign, reduced_coverage(info, apps, seed), test)
                   for family, seed, benign, apps, test in configs]
    (output / 'assignments.json').write_text(json.dumps([
        {'heldout': f, 'seed': s, 'benign_train': sorted(b), 'adware_train': sorted(a), 'replay': sorted(t)}
        for f, s, b, a, t in configs], indent=2) + '\n')
    results = []
    if resume_from is not None:
        previous = Path(resume_from)
        if json.loads((previous / 'assignments.json').read_text()) != json.loads((output / 'assignments.json').read_text()):
            raise ValueError('Prior assignments do not match')
        results = json.loads((previous / 'partial_results.json').read_text())
        (output / 'partial_results.json').write_text(json.dumps(results, indent=2) + '\n')
    print('Sampling shared benign flows', flush=True)
    benign_x = sample_rows(parts, info, configs[0][2], 120000, 20261104, 0)
    for family, seed, benign, apps, test in configs:
        for method in methods:
            if any(r['heldout'] == family and r['seed'] == seed and r['method'] == method for r in results):
                print(f'Reusing completed {family} seed={seed} {method}', flush=True)
                continue
            print(f'{family} seed={seed} {method}: {len(apps)} adware apps', flush=True)
            if method == 'uniform':
                positive = sample_rows(parts, info, apps, 40000, 100000 + seed, 1)
                allocation = None
            else:
                positive, allocation = balanced_rows(parts, info, apps, 40000, 100000 + seed)
            x = np.concatenate((benign_x, positive))
            y = np.concatenate((np.zeros(120000, dtype=np.uint8), np.ones(40000, dtype=np.uint8)))
            del positive
            model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=4)
            started = time.perf_counter()
            model.fit(x, y)
            training_seconds = time.perf_counter() - started
            del x, y
            matrix = np.zeros((2, 2), dtype=np.int64)
            family_counts = dict(seen_total=0, seen_correct=0, unseen_total=0, unseen_correct=0)
            inference_seconds = 0.0
            batches = 0
            for batch in parts._batches(test, 10000):
                started = time.perf_counter()
                predicted = model.predict(batch.features.to_numpy(dtype=np.float32))
                inference_seconds += time.perf_counter() - started
                labels = batch.labels.to_numpy()
                matrix += confusion_matrix(labels, predicted, labels=[0, 1])
                unseen = batch.metadata.family.eq(family).to_numpy() & (labels == 1)
                for key, mask in [('unseen', unseen), ('seen', ~unseen & (labels == 1))]:
                    family_counts[key + '_total'] += int(mask.sum())
                    family_counts[key + '_correct'] += int(predicted[mask].sum())
                batches += 1
            if matrix.sum() != sum(info[a][2] for a in test):
                raise ValueError('Replay count mismatch')
            result = {'heldout': family, 'seed': seed, 'method': method,
                      'adware_train_apps': len(apps), 'benign_train_apps': len(benign),
                      'replay_apps': len(test), 'replay_flows': int(matrix.sum()), 'replay_batches': batches,
                      'adware_allocation': allocation, 'training_seconds': training_seconds,
                      'inference_seconds': inference_seconds, 'metrics': summarize_counts(matrix, family_counts),
                      'family_counts': family_counts}
            results.append(result)
            (output / 'partial_results.json').write_text(json.dumps(results, indent=2) + '\n')
            print(f'  F1={result["metrics"]["f1"]:.4f}, unseen recall={result["metrics"]["unseen_adware_recall"]:.4f}', flush=True)
            del model
            gc.collect()
    summary = {'coverage': coverage, 'methods': list(methods), 'dataset_signature': prior['dataset_signature'], 'benign_sample_seed': 20261104,
               'adware_sample_seed': '100000 + seed', 'training_class_counts': [120000, 40000],
               'classifier': 'RandomForestClassifier(n_estimators=100, n_jobs=4, random_state=seed)',
               'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'results': results}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data-cleaning/output/flows_sorted.parquet')
    parser.add_argument('--sweep-dir', default='results/model_sweep_20261103')
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume-from', help='Reuse matching checkpoint from an interrupted run')
    parser.add_argument('--coverage', choices=['low', 'high'], default='high')
    parser.add_argument('--method', choices=['both', 'uniform', 'app_balanced'], default='both')
    args = parser.parse_args()
    methods = ("uniform", "app_balanced") if args.method == "both" else (args.method,)
    run(args.data, args.sweep_dir, args.output, args.resume_from, args.coverage, methods)


if __name__ == '__main__':
    main()
