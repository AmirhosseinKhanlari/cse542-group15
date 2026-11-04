"""Compare adware-app coverage with matched flow counts and replay apps."""
import argparse
import gc
import json
import os
import random
import resource
import threading
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from experiments.app_coverage_check import summarize_counts, training_stages
from experiments.random_forest_baseline import _app_partition_signature
from pipeline.app_partitioning import AppDisjointPartitions
from pipeline.partitioning import FEATURE_COLUMNS


def scenarios(info, train, replay, heldout, seed):
    """Select nested adware training apps and a fixed, disjoint replay set."""
    benign_train = {a for a in train if info[a][1] == 0}
    benign_replay = {a for a in replay if info[a][1] == 0}
    candidates = {a for a in train if info[a][1] == 1}
    test = {a for a in replay if info[a][1] == 1}
    if heldout == 'Ewind':
        held = {a for a in candidates if info[a][0] == heldout}
        substitutes = sorted(a for a in test if info[a][0] == 'Selfmite')
        random.Random(seed).shuffle(substitutes)
        substitutes = set(substitutes[:2])
        if not held or len(substitutes) != 2:
            raise ValueError('Ewind holdout requires Ewind and two Selfmite apps')
        candidates = (candidates - held) | substitutes
        test = (test - substitutes) | held
    if any(info[a][0] == heldout for a in candidates) or not any(info[a][0] == heldout for a in test):
        raise ValueError('held-out family is not exclusively in replay')
    if candidates & test or benign_train & benign_replay:
        raise ValueError('training and replay apps overlap')
    groups = {}
    for app in sorted(candidates):
        groups.setdefault(info[app][0], []).append(app)
    rng = random.Random(seed)
    low = set()
    for family in sorted(groups):
        group = groups[family][:]
        rng.shuffle(group)
        low.update(group[:max(1, len(group) // 2)])
    return benign_train, low, candidates, benign_replay | test


def sample_rows(parts, info, apps, count, seed, label):
    """Uniformly sample flow positions without materializing the full partition."""
    total = sum(info[a][2] for a in apps)
    if count > total:
        raise ValueError(f'Only {total} flows available for sample of {count}')
    positions = np.sort(np.random.default_rng(seed).choice(total, count, replace=False))
    x = np.empty((count, len(FEATURE_COLUMNS)), dtype=np.float32)
    seen = set()
    offset = dest = 0
    for batch in parts._batches(apps, 10000):
        end = offset + len(batch.labels)
        left, right = np.searchsorted(positions, (offset, end))
        local = positions[left:right] - offset
        if len(local):
            if not np.all(batch.labels.iloc[local].to_numpy() == label):
                raise ValueError('unexpected label in selected apps')
            x[dest:dest + len(local)] = batch.features.iloc[local].to_numpy(dtype=np.float32)
            seen.update(batch.metadata.app_id.iloc[local].tolist())
            dest += len(local)
        offset = end
    if offset != total or dest != count or seen != apps:
        raise ValueError('flow count or sampled app coverage mismatch')
    return x


def watchdog():
    while True:
        with open('/proc/self/status') as f:
            rss = next(int(line.split()[1]) for line in f if line.startswith('VmRSS:')) * 1024
        with open('/proc/meminfo') as f:
            available = next(int(line.split()[1]) for line in f if line.startswith('MemAvailable:')) * 1024
        if rss >= 6.5 * 1024**3 or available < 1024**3:
            print(f'Memory watchdog stopped experiment: RSS={rss}, available={available}', flush=True)
            os._exit(2)
        time.sleep(1)


def run(data, sweep_dir, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    threading.Thread(target=watchdog, daemon=True).start()
    sweep = Path(sweep_dir)
    prior = json.loads((sweep / 'summary.json').read_text())
    stages, replay = training_stages(json.loads((sweep / 'app_assignments.json').read_text()))
    parts = AppDisjointPartitions(data, seed=prior['seed'])
    if _app_partition_signature(data, parts) != prior['dataset_signature']:
        raise ValueError('dataset does not match prior experiment')
    info = {}
    for batch in pq.ParquetFile(data).iter_batches(batch_size=65536, columns=['app_id', 'family', 'y']):
        for app, family, label in batch.to_pandas().itertuples(index=False, name=None):
            item = (str(family), int(label))
            if app in info and info[app][:2] != item:
                raise ValueError(f'inconsistent app metadata: {app}')
            info[app] = (*item, info.get(app, (*item, 0))[2] + 1)
    if stages[-1] | replay != set(info):
        raise ValueError('app assignments do not cover dataset')
    configs = []
    for heldout in ('Selfmite', 'Ewind'):
        for seed in (42, 7):
            benign, low, high, test = scenarios(info, stages[-1], replay, heldout, seed)
            for name, apps in [('low', low), ('high', high)]:
                if sum(info[a][2] for a in apps) < 40000:
                    raise ValueError('insufficient adware flows in training apps')
                configs.append((heldout, seed, name, benign, apps, test))
    (output / 'assignments.json').write_text(json.dumps([
        {'heldout': h, 'seed': s, 'coverage': n, 'benign_train': sorted(b),
         'adware_train': sorted(a), 'replay': sorted(t)} for h, s, n, b, a, t in configs], indent=2) + '\n')
    print('Sampling fixed benign training flows', flush=True)
    benign_x = sample_rows(parts, info, configs[0][3], 120000, 20261104, 0)
    results = []
    for heldout, seed, name, benign, apps, test in configs:
        print(f'{heldout} seed={seed} {name}: {len(apps)} adware apps', flush=True)
        positive_x = sample_rows(parts, info, apps, 40000, 100000 + seed, 1)
        x = np.concatenate((benign_x, positive_x))
        y = np.concatenate((np.zeros(len(benign_x), dtype=np.uint8), np.ones(len(positive_x), dtype=np.uint8)))
        del positive_x
        model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=4)
        started = time.perf_counter()
        model.fit(x, y)
        training_seconds = time.perf_counter() - started
        del x, y
        matrix = np.zeros((2, 2), dtype=np.int64)
        family = dict(seen_total=0, seen_correct=0, unseen_total=0, unseen_correct=0)
        inference_seconds = 0.0
        batches = 0
        for batch in parts._batches(test, 10000):
            started = time.perf_counter()
            predicted = model.predict(batch.features.to_numpy(dtype=np.float32))
            inference_seconds += time.perf_counter() - started
            labels = batch.labels.to_numpy()
            matrix += confusion_matrix(labels, predicted, labels=[0, 1])
            unseen = batch.metadata.family.eq(heldout).to_numpy() & (labels == 1)
            for key, mask in [('unseen', unseen), ('seen', ~unseen & (labels == 1))]:
                family[key + '_total'] += int(mask.sum())
                family[key + '_correct'] += int(predicted[mask].sum())
            batches += 1
        expected = sum(info[a][2] for a in test)
        if matrix.sum() != expected:
            raise ValueError('replay flow count mismatch')
        result = {'heldout': heldout, 'seed': seed, 'coverage': name,
                  'adware_training_apps': len(apps), 'benign_training_apps': len(benign),
                  'training_flows': 160000, 'replay_apps': len(test), 'replay_flows': expected,
                  'replay_batches': batches, 'training_seconds': training_seconds,
                  'inference_seconds': inference_seconds, 'metrics': summarize_counts(matrix, family),
                  'family_counts': family}
        results.append(result)
        (output / 'partial_results.json').write_text(json.dumps(results, indent=2) + '\n')
        print(f'  train={training_seconds:.1f}s inference={inference_seconds:.1f}s F1={result["metrics"]["f1"]:.4f}', flush=True)
        del model
        gc.collect()
    summary = {'dataset_signature': prior['dataset_signature'], 'benign_sample_seed': 20261104,
               'positive_sample_seed': '100000 + model seed', 'classifier': 'RandomForestClassifier, 100 trees, no class weight, n_jobs=4',
               'results': results, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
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
