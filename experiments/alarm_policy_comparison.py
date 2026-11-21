"""Update-policy comparison, step 2: scheduled updates versus updates triggered by detector alarms.

Driven by configs/alarm_policy.yaml, which names the step-1 config (plan, labels, schedule,
strategies) and through it the frozen v3 baseline (data, model, groups, batches, threshold,
detector settings). For every strategy (keep, incremental, full retrain, threshold only) and
both policies, the same replay plan is run with the drift detector monitoring each batch with
the strategy's current model. Under the alarm policy, an alarm (one investigation) opens an
update opportunity, after a cooldown since the last performed update.

Reports per strategy and policy: alarms (investigations) per phase, updates performed, quality
per phase, training and detector-recalibration time; and alarm minus scheduled differences on
the same flows with app-clustered bootstrap CIs. The final test group is never read.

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
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from experiments.threshold_drift_replay import training_reference
from experiments.update_comparison import add_cache_options, cache_note, fit_counts, save_plan
from pipeline import snapshots
from pipeline.app_groups import AppGroups
from pipeline.experiment_config import DEFAULT_ALARM_CONFIG, load_alarm_config
from pipeline.mixed_windows import WindowSettings
from pipeline.provenance import code_version, file_sha256
from pipeline.run_cache import RunCache
from pipeline.update_policies import AlarmPolicy, DetectorMonitor, bins_for
from pipeline.update_strategies import (STRATEGIES, BaseForest, ScheduledPolicy, app_totals, build_plan,
                                        clustered_difference, format_difference, load_group, make_strategy, pooled,
                                        run_strategy)

POLICIES = ('scheduled', 'alarm')
BASELINE_THRESHOLDS = Path('results/mixed_replay_20261120_v3_clean/thresholds.json')


def peak_rss_bytes():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024))


def _num(value, digits=3):
    return '–' if value is None else f'{value:.{digits}f}'


def _diff(entry):
    return format_difference(entry)


def summarize_run(rows, log, timing, monitor, strategy, phases, policy_name):
    per_phase = {}
    for phase in phases:
        part = [r for r in rows if r['phase'] == phase]
        per_phase[phase] = {**pooled(part), 'alarms': int(sum(r['detector']['alarm'] for r in part))}
    performed = [u for u in log if u['training_rows']]
    alarm_count = int(sum(r['detector']['alarm'] for r in rows))
    return {'phases': per_phase, 'overall': pooled(rows), 'alarms': alarm_count,
            # Under the alarm policy every alarm is investigated; the schedule records alarms but does not act on them.
            'investigations': alarm_count if policy_name == 'alarm' else 0,
            'opportunities': len(log), 'updates_performed': len(performed),
            'effective_updates': sum(1 for u in performed if u.get('changed', True)),
            'update_batches': [u['after_batch'] for u in performed], 'updates': log, 'timing': timing,
            'detector_initial_calibration_seconds': monitor.initial_calibration_seconds,
            'detector_recalibrations': monitor.recalibrations,
            'detector_recalibration_seconds': monitor.recalibration_seconds,
            'final_trees': strategy.trees, 'final_threshold': strategy.threshold, 'fits': fit_counts(log)}


def report(summary):
    phases = summary['phases']
    lines = ['| Strategy | Policy | Alarms per phase | Investigations | Updates performed (effective) | Recall per phase | '
             'Benign flagged per phase | Training s | Detector recalibrations (s) |', '|' + ' --- |' * 9]
    for name in STRATEGIES:
        for policy in POLICIES:
            r = summary['runs'][name][policy]
            alarms = ' / '.join(str(r['phases'][p]['alarms']) for p in phases)
            recall = ' / '.join(_num(r['phases'][p]['recall']) for p in phases)
            benign = ' / '.join(_num(r['phases'][p]['benign_flag_rate']) for p in phases)
            lines.append(f"| {name} | {policy} | {alarms} | {r['investigations']} | {r['updates_performed']} "
                         f"({r['effective_updates']}) | {recall} | {benign} | {r['timing']['training_seconds']:.3g} | "
                         f"{r['detector_recalibrations']} ({r['detector_recalibration_seconds']:.3g}) |")
    lines += ['', f"Phases in order: {', '.join(phases)}.", '',
              '| Strategy | Phase | Recall: alarm minus scheduled [95% CI, apps resampled] | '
              'Benign flagged: alarm minus scheduled [95% CI] |', '|' + ' --- |' * 4]
    for name in STRATEGIES[1:]:
        for phase in phases:
            d = summary['alarm_minus_scheduled'][name][phase]
            lines.append(f"| {name} | {phase} | {_diff(d['recall'])} | {_diff(d['benign_flag_rate'])} |")
    lines += ['', f"Initial detector thresholds equal the v3 baseline's: {summary['initial_thresholds_match_v3_baseline']}"]
    lines += cache_note(summary, [r for runs in summary['runs'].values() for r in runs.values()])
    return '\n'.join(lines) + '\n'


def run(config_path, output, cache=None):
    cache = cache if cache is not None else RunCache()
    started = time.perf_counter()
    base, update, alarm = load_alarm_config(config_path)
    output = Path(output)
    work = snapshots.begin(output)          # renamed to `output` once the run is complete
    resolved = {'base': base, 'update': update, 'alarm': alarm}
    (work / 'config.yaml').write_text(Path(config_path).read_text())
    (work / 'resolved_config.yaml').write_text(yaml.safe_dump(resolved, sort_keys=False))
    for source in (alarm, update, base):
        if source.get('placeholders'):
            print(f"NOTE: placeholder settings not yet agreed: {', '.join(source['placeholders'])}", flush=True)
    data_path, model_path = base['inputs']['data'], base['inputs']['model']
    groups = AppGroups.load(base['inputs']['app_groups'])
    groups.check_dataset(data_path)
    forest = BaseForest(model_path, cache=cache)       # the 1.2 GB forest is loaded only when a strategy needs it
    groups.check_model(forest)
    feature_names = forest.feature_names
    print('Fitting the training reference and loading flows', flush=True)
    reference = training_reference(groups.partitions(data_path), forest, base['seed'],
                                   base['reference']['benign_flows'], base['reference']['adware_flows'])
    train = load_group(groups, data_path, 'training', feature_names)
    replay = load_group(groups, data_path, 'replay', feature_names)
    calibration = load_group(groups, data_path, 'detector_calibration', feature_names)
    replay_bins = bins_for(reference, replay.X, feature_names)
    calibration_bins = bins_for(reference, calibration.X, feature_names)
    settings = WindowSettings.from_config(base)
    plan = build_plan(replay, settings, update['plan']['phases'], unseen_families=sorted(groups.unseen_families),
                      shifted_benign_sets=update['plan']['shifted_benign_sets'],
                      labels_per_batch=update['labels']['per_batch'], delay=update['labels']['delay_batches'],
                      seed=base['seed'] + 6)
    save_plan(plan, replay, work / 'replay_plan.npz')
    phases = [p['name'] for p in update['plan']['phases']]
    runs, rows_by, probabilities_by = {}, {}, {}
    initial_match = None
    for name in STRATEGIES:
        runs[name], rows_by[name] = {}, {}
        for policy_name in POLICIES:
            print(f'Strategy {name}, policy {policy_name}', flush=True)
            strategy = make_strategy(name, forest, new_trees=update['strategies']['incremental_new_trees'],
                                     n_jobs=update['strategies']['n_jobs'], cache=cache)
            policy = (ScheduledPolicy(update['schedule']['interval_batches']) if policy_name == 'scheduled'
                      else AlarmPolicy(alarm['policy']['cooldown_batches']))
            monitor = DetectorMonitor(reference, replay_bins, calibration, calibration_bins, settings,
                                      bootstrap_windows=base['detector']['bootstrap_windows'],
                                      alpha=base['detector']['calibration_alpha'],
                                      q_feat=base['detector']['psi_feature_quantile'], seed=base['seed'] + 1,
                                      recalibrate=alarm['detector']['recalibrate_after_update'])
            probabilities = []
            rows, log, timing = run_strategy(strategy, plan, replay, train.X, train.y,
                                             threshold=base['classifier']['decision_threshold'], policy=policy,
                                             monitor=monitor, probabilities=probabilities)
            probabilities_by[f'{name}__{policy_name}'] = np.concatenate(probabilities)
            if name == 'keep' and policy_name == 'scheduled' and BASELINE_THRESHOLDS.exists():
                initial_match = asdict(monitor.thresholds) == json.loads(BASELINE_THRESHOLDS.read_text())
            runs[name][policy_name] = summarize_run(rows, log, timing, monitor, strategy, phases, policy_name)
            rows_by[name][policy_name] = rows
            (work / f'batches_{name}_{policy_name}.json').write_text(json.dumps(rows, indent=1) + '\n')
            r = runs[name][policy_name]
            print(f"  alarms {r['alarms']}, updates {r['updates_performed']}, recall {_num(r['overall']['recall'])}, "
                  f"benign flagged {_num(r['overall']['benign_flag_rate'])}", flush=True)
            del strategy
            gc.collect()
    np.savez_compressed(work / 'predictions.npz', rows=np.concatenate(plan.batches), **probabilities_by)
    rng = np.random.default_rng(base['seed'])
    differences = {}
    for name in STRATEGIES[1:]:
        differences[name] = {}
        for phase in phases:
            batches = [t for t, p in enumerate(plan.phases) if p == phase]
            sched = app_totals(rows_by[name]['scheduled'], batches)
            alarm_totals = app_totals(rows_by[name]['alarm'], batches)
            differences[name][phase] = {metric: clustered_difference(alarm_totals, sched, metric, rng)
                                        for metric in ('recall', 'benign_flag_rate')}
    summary = {
        'kind': 'update-policy comparison, step 2 (scheduled vs alarm-triggered); exploratory',
        'placeholders': {'alarm': alarm.get('placeholders', []), 'update': update.get('placeholders', []),
                         'base': base.get('placeholders', [])},
        'provenance': {'code_version': code_version(), 'app_groups_sha256': file_sha256(base['inputs']['app_groups']),
                       'model_sha256': forest.sha256, 'dataset_sha256': groups.dataset_sha256},
        'phases': phases, 'plan_batches': len(plan.batches),
        'policy': {'interval_batches': update['schedule']['interval_batches'],
                   'cooldown_batches': alarm['policy']['cooldown_batches'],
                   'recalibrate_after_update': alarm['detector']['recalibrate_after_update']},
        'initial_thresholds_match_v3_baseline': initial_match,
        'runs': runs, 'alarm_minus_scheduled': differences,
        'runtime_seconds': time.perf_counter() - started, 'peak_rss_bytes': peak_rss_bytes(),
        'limitations': [
            'One plan, one seed, one app split; one unseen family and one benign shift.',
            'Labels arrive continuously under both policies; the alarm decides only when to update.',
            'Under the alarm policy every alarm is an investigation; their cost is not modelled beyond the count.',
            'With fewer than 10 apps carrying a metric (e.g. the 2 Selfmite apps), no CI is given; per-app values are.',
            'CIs resample apps within this one plan.'],
    }
    summary['cache'] = cache.summary()
    (work / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    text = report(summary)
    (work / 'report.md').write_text(text)
    snapshots.finish(work, output, experiment='experiments.alarm_policy_comparison',
                     configs={'config': config_path, 'update': alarm['update_config'],
                              'base': update['base']}, resolved=resolved,
                     seeds={'base': base['seed'], 'plan': base['seed'] + 6, 'labels': [base['seed'] + 6, 1],
                            'detector': base['seed'] + 1, 'reference': base['seed'], 'bootstrap': base['seed']},
                     inputs={'dataset': {'path': data_path, 'sha256': groups.dataset_sha256},
                             'app_groups': {'path': base['inputs']['app_groups'],
                                            'sha256': summary['provenance']['app_groups_sha256']},
                             'model': {'path': model_path, 'sha256': forest.sha256}},
                     cache=cache)
    print(text, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=str(DEFAULT_ALARM_CONFIG))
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
