"""Checkpoint comparison for the update strategies (follows step 1).

For each update strategy and each shifted phase (Selfmite, benign shift), find the first
update that could use labels from that phase (after batch T). Replay the strategy with
updates stopped from T, so batches after T are scored by the model as it was just before
that update (the checkpoint). Compare the continuing run with the checkpoint run on the
same batches of the phase after T, with app-clustered bootstrap CIs. Before T the two runs
must be identical; this is checked.

Usage: python3 -m experiments.update_checkpoint_check --config configs/update_comparison.yaml --output DIR
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

from pipeline.app_groups import AppGroups
from pipeline.classifier import BaselineClassifier
from pipeline.experiment_config import DEFAULT_UPDATE_CONFIG, load_update_config
from pipeline.mixed_windows import WindowSettings
from pipeline.provenance import code_version, file_sha256
from pipeline.update_checkpoints import StopUpdatingAfter, first_update_using
from pipeline.update_strategies import (ScheduledPolicy, app_totals, build_plan, clustered_difference,
                                        format_difference, load_group, make_strategy, pooled, run_strategy)

STRATEGIES = ('incremental', 'full_retrain')
PHASES = ('selfmite', 'benign_shift')


def _diff(entry):
    return format_difference(entry)


def run(config_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    base, config = load_update_config(config_path)
    (output / 'config.yaml').write_text(Path(config_path).read_text())
    data_path, model_path = base['inputs']['data'], base['inputs']['model']
    groups = AppGroups.load(base['inputs']['app_groups'])
    groups.check_dataset(data_path)
    model = BaselineClassifier.load(model_path)
    groups.check_model(model)
    feature_names = model.feature_names
    del model
    gc.collect()
    train = load_group(groups, data_path, 'training', feature_names)
    replay = load_group(groups, data_path, 'replay', feature_names)
    plan = build_plan(replay, WindowSettings.from_config(base), config['plan']['phases'],
                      unseen_families=sorted(groups.unseen_families),
                      shifted_benign_sets=config['plan']['shifted_benign_sets'],
                      labels_per_batch=config['labels']['per_batch'], delay=config['labels']['delay_batches'],
                      seed=base['seed'] + 6)
    interval, threshold = config['schedule']['interval_batches'], base['classifier']['decision_threshold']

    def replay_with(name, policy):
        strategy = make_strategy(name, BaselineClassifier.load(model_path).model,
                                 new_trees=config['strategies']['incremental_new_trees'],
                                 n_jobs=config['strategies']['n_jobs'])
        rows, log, _ = run_strategy(strategy, plan, replay, train.X, train.y, threshold=threshold, policy=policy)
        del strategy
        gc.collect()
        return rows, log

    keep_rows, keep_log = replay_with('keep', ScheduledPolicy(interval))
    rng = np.random.default_rng(base['seed'])
    results = {}
    for name in STRATEGIES:
        print(f'Strategy {name}: continuing run', flush=True)
        continuing, log = replay_with(name, ScheduledPolicy(interval))
        results[name] = {}
        for phase in PHASES:
            batches = [t for t, p in enumerate(plan.phases) if p == phase]
            stop = first_update_using(log, batches[0])
            if stop is None or stop >= batches[-1]:
                results[name][phase] = {'checkpoint_after_batch': stop, 'note': 'no update used this phase in time'}
                continue
            print(f'Strategy {name}: checkpoint before the update after batch {stop} ({phase})', flush=True)
            frozen, frozen_log = replay_with(name, StopUpdatingAfter(ScheduledPolicy(interval), stop))
            identical_before = ([r['confusion_matrix'] for r in continuing[:stop + 1]]
                                == [r['confusion_matrix'] for r in frozen[:stop + 1]])
            later = [t for t in batches if t > stop]
            entry = {'checkpoint_after_batch': stop, 'compared_batches': [later[0], later[-1]],
                     'identical_before_checkpoint': identical_before,
                     'updates_after_checkpoint_in_phase': [u['after_batch'] for u in log
                                                           if stop <= u['after_batch'] < later[-1] and u['training_rows']],
                     'continuing': pooled([continuing[t] for t in later]),
                     'checkpoint': pooled([frozen[t] for t in later]),
                     'keep': pooled([keep_rows[t] for t in later])}
            cont_totals, frozen_totals, keep_totals = (app_totals(rows, later) for rows in (continuing, frozen, keep_rows))
            for label, other in (('continuing_minus_checkpoint', frozen_totals), ('continuing_minus_keep', keep_totals),
                                 ('checkpoint_minus_keep', None)):
                mine, ref = (frozen_totals, keep_totals) if other is None else (cont_totals, other)
                entry[label] = {metric: clustered_difference(mine, ref, metric, rng)
                                for metric in ('recall', 'benign_flag_rate')}
            results[name][phase] = entry
            del frozen, frozen_log
            gc.collect()
    summary = {'kind': 'checkpoint comparison of update strategies; exploratory',
               'config': str(config_path), 'placeholders': config.get('placeholders', []),
               'provenance': {'code_version': code_version(), 'model_sha256': file_sha256(model_path),
                              'dataset_sha256': groups.dataset_sha256,
                              'app_groups_sha256': file_sha256(base['inputs']['app_groups'])},
               'results': results, 'runtime_seconds': time.perf_counter() - started}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    lines = ['| Strategy | Phase | Checkpoint before update after batch | Compared batches | '
             'Recall: continuing minus checkpoint [95% CI] | Benign flagged: continuing minus checkpoint | '
             'Recall: checkpoint minus keep | Recall: continuing minus keep | Identical before checkpoint |',
             '|' + ' --- |' * 9]
    for name in STRATEGIES:
        for phase in PHASES:
            e = results[name][phase]
            if 'continuing' not in e:
                lines.append(f"| {name} | {phase} | {e['checkpoint_after_batch']} | – | – | – | – | – | – |")
                continue
            lines.append(f"| {name} | {phase} | {e['checkpoint_after_batch']} | {e['compared_batches'][0]}-"
                         f"{e['compared_batches'][1]} | {_diff(e['continuing_minus_checkpoint']['recall'])} | "
                         f"{_diff(e['continuing_minus_checkpoint']['benign_flag_rate'])} | "
                         f"{_diff(e['checkpoint_minus_keep']['recall'])} | {_diff(e['continuing_minus_keep']['recall'])} | "
                         f"{e['identical_before_checkpoint']} |")
    text = '\n'.join(lines) + '\n'
    (output / 'report.md').write_text(text)
    print(text, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=str(DEFAULT_UPDATE_CONFIG))
    parser.add_argument('--output', required=True, help='new output directory')
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == '__main__':
    main()
