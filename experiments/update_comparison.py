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

Fits and predictions are cached (--cache use|refresh|off; see docs/developer/caching.md), and the
output directory is written as an atomic snapshot with `snapshot.json`. `--report-from DIR` prints
the report of an earlier run without rerunning anything.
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

from pipeline import snapshots
from pipeline.app_groups import AppGroups
from pipeline.experiment_config import DEFAULT_UPDATE_CONFIG, load_update_config
from pipeline.mixed_windows import WindowSettings
from pipeline.provenance import code_version, file_sha256
from pipeline.run_cache import MODES, RunCache
from pipeline.update_strategies import (STRATEGIES, SUBPOPULATIONS, BaseForest, build_plan, compare_to_keep,
                                        format_difference, load_group, make_strategy, phase_segments, phase_summary,
                                        pooled, run_strategy, subpopulation_masks)


def peak_rss_bytes():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024))


def save_plan(plan, data, path):
    """The ordered replay plan and its label-release schedule (`released_after_batch` per labelled row)."""
    sizes = [len(rows) for rows in plan.batches]
    labelled_sizes = [len(rows) for rows in plan.labelled]
    rows = np.concatenate(plan.batches)
    np.savez_compressed(path, rows=rows, offsets=np.cumsum([0, *sizes]),
                        labelled=np.concatenate(plan.labelled), labelled_offsets=np.cumsum([0, *labelled_sizes]),
                        released_after_batch=np.repeat(np.arange(len(plan.labelled)) + plan.delay, labelled_sizes),
                        phases=np.array(plan.phases), captures=data.capture[rows].astype(str),
                        delay=np.array(plan.delay))


def fit_counts(log):
    """How many of a run's fits were done now and how many were reused from the cache."""
    counts = {}
    for update in log:
        if update.get('cache') in ('fitted', 'reused', 'off'):
            counts[update['cache']] = counts.get(update['cache'], 0) + 1
    return counts


def cache_note(summary, runs):
    """One report line on how the cache was used; `runs` are the per-run summaries."""
    cache = summary.get('cache')
    if not cache:
        return []
    reused = sum(r.get('fits', {}).get('reused', 0) for r in runs)
    fitted = sum(r.get('fits', {}).get('fitted', 0) for r in runs)
    return ['', f"Cache mode `{cache['mode']}`: {fitted} fits done in this run, {reused} reused from the cache. The "
                'training seconds of a reused fit are those recorded when it was fitted. Inference seconds and peak '
                'memory describe this run only (cached predictions are read, not computed); measure costs with '
                '`--cache off`.']


def add_cache_options(parser):
    parser.add_argument('--cache', choices=MODES, default=None,
                        help="use: read and write the cache (default, or $CSE542_CACHE); refresh: recompute and "
                             "overwrite; off: neither read nor write")
    parser.add_argument('--cache-dir', default=None, help='cache directory (default cache/, or $CSE542_CACHE_DIR)')
    parser.add_argument('--report-from', metavar='DIR', help="print the report of an earlier run's summary.json")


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
    lines += cache_note(summary, summary['strategies'].values())
    return '\n'.join(lines) + '\n'


def run(config_path, output, cache=None):
    cache = cache if cache is not None else RunCache()
    started = time.perf_counter()
    base, config = load_update_config(config_path)
    output = Path(output)
    work = snapshots.begin(output)          # renamed to `output` once the run is complete
    resolved = {'base': base, 'update': config}
    (work / 'config.yaml').write_text(Path(config_path).read_text())
    (work / 'base_config.yaml').write_text(Path(config['base']).read_text())
    (work / 'resolved_config.yaml').write_text(yaml.safe_dump(resolved, sort_keys=False))
    for source in (config, base):
        if source.get('placeholders'):
            print(f"NOTE: placeholder settings not yet agreed: {', '.join(source['placeholders'])}", flush=True)
    data_path, model_path = base['inputs']['data'], base['inputs']['model']
    groups = AppGroups.load(base['inputs']['app_groups'])
    groups.check_dataset(data_path)
    forest = BaseForest(model_path, cache=cache)       # the 1.2 GB forest is loaded only when a strategy needs it
    groups.check_model(forest)
    feature_names = forest.feature_names
    print('Loading training and replay flows', flush=True)
    train = load_group(groups, data_path, 'training', feature_names)
    replay = load_group(groups, data_path, 'replay', feature_names)
    settings = WindowSettings.from_config(base)
    unseen = sorted(groups.unseen_families)
    shifted = config['plan']['shifted_benign_sets']
    plan = build_plan(replay, settings, config['plan']['phases'], unseen_families=unseen,
                      shifted_benign_sets=shifted, labels_per_batch=config['labels']['per_batch'],
                      delay=config['labels']['delay_batches'], seed=base['seed'] + 6)
    save_plan(plan, replay, work / 'replay_plan.npz')
    print(f'Plan: {len(plan.batches)} batches, {sum(map(len, plan.batches)):,} flows', flush=True)
    strategies, rows_by_strategy, probabilities_by_strategy = {}, {}, {}
    for name in STRATEGIES:
        print(f'Strategy {name}', flush=True)
        strategy = make_strategy(name, forest, new_trees=config['strategies']['incremental_new_trees'],
                                 n_jobs=config['strategies']['n_jobs'], cache=cache)
        probabilities = []
        rows, log, timing = run_strategy(strategy, plan, replay, train.X, train.y,
                                         threshold=base['classifier']['decision_threshold'],
                                         interval=config['schedule']['interval_batches'], probabilities=probabilities)
        probabilities_by_strategy[name] = np.concatenate(probabilities)
        performed = [u for u in log if u['training_rows']]
        if name == 'incremental':
            used = sum(u['training_rows'] for u in performed)
        else:
            used = max((u['labels_released'] for u in performed), default=0)
        rows_by_strategy[name] = rows
        strategies[name] = {'overall': pooled(rows), 'updates': log, 'timing': timing,
                            'labels_used_in_training': used, 'final_trees': strategy.trees,
                            'final_tree_nodes': strategy.tree_nodes(), 'fits': fit_counts(log),
                            'process_peak_rss_bytes_so_far': peak_rss_bytes()}
        (work / f'batches_{name}.json').write_text(json.dumps(rows, indent=1) + '\n')
        print(f"  overall recall {_num(strategies[name]['overall']['recall'])}, benign flagged "
              f"{_num(strategies[name]['overall']['benign_flag_rate'])}, training {timing['training_seconds']:.3g}s",
              flush=True)
        del strategy
        gc.collect()
    np.savez_compressed(work / 'predictions.npz', rows=np.concatenate(plan.batches), **probabilities_by_strategy)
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
                       'model_sha256': forest.sha256, 'dataset_sha256': groups.dataset_sha256,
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
    summary['cache'] = cache.summary()          # final counts, including the predictions written above
    (work / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    text = report(summary)
    (work / 'report.md').write_text(text)
    snapshots.finish(work, output, experiment='experiments.update_comparison',
                     configs={'config': config_path, 'base': config['base']}, resolved=resolved,
                     seeds={'base': base['seed'], 'plan': base['seed'] + 6, 'labels': [base['seed'] + 6, 1],
                            'bootstrap': base['seed']},
                     inputs={'dataset': {'path': data_path, 'sha256': groups.dataset_sha256},
                             'app_groups': {'path': base['inputs']['app_groups'],
                                            'sha256': summary['provenance']['app_groups_sha256']},
                             'model': {'path': model_path, 'sha256': forest.sha256}},
                     cache=cache)
    print(text, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=str(DEFAULT_UPDATE_CONFIG))
    parser.add_argument('--output', help='new output directory')
    add_cache_options(parser)
    args = parser.parse_args()
    if args.report_from:
        print(report(json.loads((Path(args.report_from) / 'summary.json').read_text())), end='')
        return
    if not args.output:
        parser.error('--output is required (or use --report-from)')
    run(args.config, args.output, RunCache(args.cache_dir, args.cache))


if __name__ == '__main__':
    main()
