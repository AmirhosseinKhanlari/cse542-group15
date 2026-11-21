"""Update-strategy comparison, step 1: keep / incremental / full retrain / threshold-only, scheduled updates.

Driven by configs/update_comparison.yaml, which builds on configs/drift_experiment.yaml
(the frozen v3 detector baseline: same data, model, app groups, batch construction,
decision threshold and seed).

1. Load training and replay flows (v3 groups; the final test is never read).
2. Build ONE replay plan of mixed batches (phases: normal, Selfmite, benign shift),
   choose the labelled rows of each batch with a separate generator, and save the plan.
3. Run each strategy on the plan with the same delayed labels and scheduled update
   opportunities. Each batch is predicted before any of its labels exist, and later
   batches are scored with the strategy's own current model.
4. Report quality per phase (recall on flows from adware-labelled captures, share of
   benign flows flagged, F1), differences from keep on the same flows with app-clustered
   bootstrap CIs (all flows, and flows from apps with / without released labels),
   and costs (updates, labels, training and inference time, model size, memory).

The drift detector is not used here; alarm-triggered updates are step 2.
"""
import argparse
import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from pipeline.app_groups import AppGroups
from pipeline.classifier import BaselineClassifier
from pipeline.experiment_config import DEFAULT_UPDATE_CONFIG, load_update_config
from pipeline.mixed_windows import WindowSettings
from pipeline.provenance import code_version, file_sha256
from pipeline.update_strategies import (STRATEGIES, SUBPOPULATIONS, build_plan, compare_to_keep, format_difference,
                                        load_group, make_strategy, phase_segments, phase_summary, pooled,
                                        run_strategy, subpopulation_masks)


def peak_rss_bytes():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024))


def save_plan(plan, data, path):
    sizes = [len(rows) for rows in plan.batches]
    labelled_sizes = [len(rows) for rows in plan.labelled]
    rows = np.concatenate(plan.batches)
    np.savez_compressed(path, rows=rows, offsets=np.cumsum([0, *sizes]),
                        labelled=np.concatenate(plan.labelled), labelled_offsets=np.cumsum([0, *labelled_sizes]),
                        phases=np.array(plan.phases), captures=data.capture[rows].astype(str),
                        delay=np.array(plan.delay))


def labels_by_update(plan, data, log, unseen_families, shifted_benign_sets):
    """For each update opportunity: labels released so far, and how many came from the shifted traffic."""
    masks = subpopulation_masks(data, unseen_families, shifted_benign_sets)
    out = []
    for update in log:
        newest = update['newest_labelled_batch']
        rows = np.concatenate(plan.labelled[:newest + 1]) if newest >= 0 else np.empty(0, dtype=np.int64)
        out.append({'after_batch': update['after_batch'], 'newest_labelled_batch': newest,
                    'labels_released': int(len(rows)), 'unseen_family_labels': int(masks['unseen'][rows].sum()),
                    'shifted_benign_labels': int(masks['benign_shift'][rows].sum())})
    return out


def _num(value, digits=3):
    return '–' if value is None else f'{value:.{digits}f}'


def _diff(entry, digits=3):
    return format_difference(entry, digits)


def _top(entry):
    """Largest single-app contribution (signed, in metric units) and the leave-one-app-out range."""
    if not entry:
        return '–'
    low, high = entry['leave_one_app_out_range'] or (None, None)
    spread = f'{low:+.3f} to {high:+.3f}' if low is not None else '–'
    return f"{entry['top_app_contribution']:+.3f} ({entry['top_app'][:8]}, {entry['top_app_flows']} flows) / {spread}"


def report(summary):
    phases = [p['name'] for p in summary['plan']['phases']]
    compared = summary['compared_to_keep']
    names = ' / '.join(STRATEGIES)
    lines = [f'| Phase | Batches | Recall: {names} | Benign flagged: {names} | F1: {names} |', '|' + ' --- |' * 5]
    for phase in phases:
        cells = {metric: ' / '.join(_num(summary['strategies'][n]['phases'][phase]['all'][metric]) for n in STRATEGIES)
                 for metric in ('recall', 'benign_flag_rate', 'f1')}
        batches = summary['strategies']['keep']['phases'][phase]['all']['batches']
        lines.append(f"| {phase} | {batches} | {cells['recall']} | {cells['benign_flag_rate']} | {cells['f1']} |")
    lines += ['', '| Phase | Segment (batches) | Strategy | Recall vs keep [95% CI, apps resampled] | '
              'Recall: largest single-app contribution / range leaving one app out | Benign flagged vs keep [95% CI] |',
              '|' + ' --- |' * 6]
    for phase in phases:
        for segment in ('all', 'with_phase_labels'):
            for name in STRATEGIES[1:]:
                entry = compared[name][phase][segment]
                recall = entry['pooled']['all']['recall']
                lines.append(f"| {phase} | {segment} ({entry['batches']}) | {name} | {_diff(recall)} | {_top(recall)} | "
                             f"{_diff(entry['pooled']['all']['benign_flag_rate'])} |")
    lines += ['', '| Phase | Strategy | Recall vs keep: apps with released labels / without | '
              'Benign flagged vs keep: apps with released labels / without |', '|' + ' --- |' * 4]
    for phase in phases:
        for name in STRATEGIES[1:]:
            pooled_entry = compared[name][phase]['with_phase_labels']['pooled']
            lines.append(f"| {phase} | {name} | {_diff(pooled_entry['labelled_apps']['recall'])} / "
                         f"{_diff(pooled_entry['unlabelled_apps']['recall'])} | "
                         f"{_diff(pooled_entry['labelled_apps']['benign_flag_rate'])} / "
                         f"{_diff(pooled_entry['unlabelled_apps']['benign_flag_rate'])} |")
    lines += ['', '| Strategy | Updates performed | Labels used in training | Training seconds | Inference seconds | '
              'Trees at end | Tree nodes at end |', '|' + ' --- |' * 7]
    for name in STRATEGIES:
        s = summary['strategies'][name]
        performed = [u for u in s['updates'] if u['training_rows']]
        lines.append(f"| {name} | {len(performed)} of {len(s['updates'])} | {s['labels_used_in_training']:,} | "
                     f"{s['timing']['training_seconds']:.3g} | {s['timing']['inference_seconds']:.3g} | "
                     f"{s['final_trees']} | {s['final_tree_nodes']:,} |")
    lines += ['', '| Update after batch | Labels released | Unseen-family labels | Shifted-benign labels |',
              '|' + ' --- |' * 4]
    for u in summary['labels_by_update']:
        lines.append(f"| {u['after_batch']} | {u['labels_released']:,} | {u['unseen_family_labels']:,} | "
                     f"{u['shifted_benign_labels']:,} |")
    return '\n'.join(lines) + '\n'


def run(config_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    base, config = load_update_config(config_path)
    (output / 'config.yaml').write_text(Path(config_path).read_text())
    (output / 'base_config.yaml').write_text(Path(config['base']).read_text())
    (output / 'resolved_config.yaml').write_text(yaml.safe_dump({'base': base, 'update': config}, sort_keys=False))
    for source in (config, base):
        if source.get('placeholders'):
            print(f"NOTE: placeholder settings not yet agreed: {', '.join(source['placeholders'])}", flush=True)
    data_path, model_path = base['inputs']['data'], base['inputs']['model']
    groups = AppGroups.load(base['inputs']['app_groups'])
    groups.check_dataset(data_path)
    model = BaselineClassifier.load(model_path)
    groups.check_model(model)
    feature_names = model.feature_names
    del model
    gc.collect()
    print('Loading training and replay flows', flush=True)
    train = load_group(groups, data_path, 'training', feature_names)
    replay = load_group(groups, data_path, 'replay', feature_names)
    settings = WindowSettings.from_config(base)
    unseen = sorted(groups.unseen_families)
    shifted = config['plan']['shifted_benign_sets']
    plan = build_plan(replay, settings, config['plan']['phases'], unseen_families=unseen,
                      shifted_benign_sets=shifted, labels_per_batch=config['labels']['per_batch'],
                      delay=config['labels']['delay_batches'], seed=base['seed'] + 6)
    save_plan(plan, replay, output / 'replay_plan.npz')
    print(f'Plan: {len(plan.batches)} batches, {sum(map(len, plan.batches)):,} flows', flush=True)
    strategies, rows_by_strategy = {}, {}
    for name in STRATEGIES:
        print(f'Strategy {name}', flush=True)
        strategy = make_strategy(name, BaselineClassifier.load(model_path).model,
                                 new_trees=config['strategies']['incremental_new_trees'],
                                 n_jobs=config['strategies']['n_jobs'])
        rows, log, timing = run_strategy(strategy, plan, replay, train.X, train.y,
                                         threshold=base['classifier']['decision_threshold'],
                                         interval=config['schedule']['interval_batches'])
        performed = [u for u in log if u['training_rows']]
        if name == 'incremental':
            used = sum(u['training_rows'] for u in performed)
        else:
            used = max((u['labels_released'] for u in performed), default=0)
        rows_by_strategy[name] = rows
        strategies[name] = {'overall': pooled(rows), 'updates': log, 'timing': timing,
                            'labels_used_in_training': used, 'final_trees': strategy.trees,
                            'final_tree_nodes': int(sum(e.tree_.node_count for e in strategy.model.estimators_)),
                            'process_peak_rss_bytes_so_far': peak_rss_bytes()}
        (output / f'batches_{name}.json').write_text(json.dumps(rows, indent=1) + '\n')
        print(f"  overall recall {_num(strategies[name]['overall']['recall'])}, benign flagged "
              f"{_num(strategies[name]['overall']['benign_flag_rate'])}, training {timing['training_seconds']:.3g}s",
              flush=True)
        del strategy
        gc.collect()
    # Keep and full retrain act at every opportunity with new labels, so keep's log gives segments shared by all.
    segments = phase_segments(rows_by_strategy['keep'], strategies['keep']['updates'])
    for name in STRATEGIES:
        strategies[name]['phases'] = phase_summary(rows_by_strategy[name], segments)
    masks = subpopulation_masks(replay, unseen, shifted)
    used_rows = np.concatenate(plan.batches)
    summary = {
        'kind': 'update-strategy comparison, step 1 (scheduled updates); exploratory',
        'placeholders': {'update': config.get('placeholders', []), 'base': base.get('placeholders', [])},
        'provenance': {'code_version': code_version(), 'app_groups': base['inputs']['app_groups'],
                       'app_groups_sha256': file_sha256(base['inputs']['app_groups']),
                       'model_sha256': file_sha256(model_path), 'dataset_sha256': groups.dataset_sha256,
                       'identity_unit': groups.identity_unit},
        'plan': {'phases': config['plan']['phases'], 'batches': len(plan.batches),
                 'flows': int(len(used_rows)), 'labels_per_batch': config['labels']['per_batch'],
                 'delay_batches': plan.delay, 'interval_batches': config['schedule']['interval_batches'],
                 'flows_used_by_subpopulation': {key: int(masks[key][used_rows].sum()) for key in SUBPOPULATIONS},
                 'pool_flows_by_subpopulation': {key: int(masks[key].sum()) for key in SUBPOPULATIONS}},
        'labels_by_update': labels_by_update(plan, replay, strategies['keep']['updates'], unseen, shifted),
        'training_flows': len(train), 'replay_flows_available': len(replay),
        'segments': {phase: {k: [min(v), max(v)] if v else None for k, v in seg.items()}
                     for phase, seg in segments.items()},
        'strategies': strategies,
        'compared_to_keep': compare_to_keep(rows_by_strategy, segments, base['seed']),
        'runtime_seconds': time.perf_counter() - started, 'peak_rss_bytes': peak_rss_bytes(),
        'limitations': [
            'One replay plan, one seed, one app split; one unseen family (2 replay captures) and one benign shift.',
            'Scheduled update opportunities only; the drift detector is not used (step 2).',
            'Incremental means adding trees fitted on new labels; existing trees are never changed.',
            'Updated models are scored on later flows from the same replay apps that supplied labels; results are '
            'split into flows from apps with and without released labels (released, not necessarily used yet).',
            'With fewer than 10 apps carrying a metric (e.g. the 2 Selfmite apps), no CI is given; per-app values '
            'are reported instead.',
            'CIs resample apps (packages) within one plan and one fitted model per update; they do not cover '
            'variation across plans, seeds or app splits.',
            'Recall is on flows from adware-labelled captures; labels come from the capture.',
            'The 0.20 decision threshold stays fixed for keep, incremental and full retrain; retune_threshold '
            're-picks it on released labels.',
            'Peak memory is the process high-water mark, not per strategy.'],
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    text = report(summary)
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
