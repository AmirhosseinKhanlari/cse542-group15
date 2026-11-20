"""Run the mixed-batch checks for several placeholder settings.

Variants come from configs/placeholder_sweep.yaml; each overrides settings of
the base config by dotted name. Flows are scored once and reused, because
scoring depends only on inputs, reference and seed, which variants may not change.
Writes sweep.json, report.md (result tables), and per variant its fully resolved
config and batch tables.
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import yaml

from experiments.mixed_replay_check import TABLES, _jsonable, evaluate, pool_report, prepare, provenance
from pipeline.experiment_config import get, load_config, validate

DEFAULT_SWEEP = Path(__file__).resolve().parent.parent / 'configs' / 'placeholder_sweep.yaml'
SHARED = ('inputs', 'reference', 'seed')  # settings that `prepare` depends on


def apply_overrides(base, overrides):
    """A validated copy of `base` with dotted-name overrides applied."""
    config = copy.deepcopy(base)
    for dotted, value in overrides.items():
        if dotted.split('.')[0] in SHARED:
            raise ValueError(f'{dotted} changes scoring; run it as a separate experiment')
        get(config, dotted)  # KeyError for a misspelled setting
        *parents, last = dotted.split('.')
        target = config
        for key in parents:
            target = target[key]
        target[last] = copy.deepcopy(value)
    return validate(config)


def load_sweep(path):
    sweep = yaml.safe_load(Path(path).read_text())
    base = load_config(sweep['base'])
    names = [v['name'] for v in sweep['variants']]
    if len(set(names)) != len(names):
        raise ValueError('variant names must be unique')
    return base, [(v['name'], v.get('description', ''), apply_overrides(base, v.get('set') or {}))
                  for v in sweep['variants']]


def _pct(count, total):
    return f'{count}/{total} ({100 * count / total:.0f}%)' if total else '–'


def _num(value, digits=3):
    return '–' if value is None else f'{value:.{digits}f}'


def _ci(mean, ci, digits=3):
    if mean is None:
        return '–'
    return f'{mean:+.{digits}f} [{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]' if ci else f'{mean:+.{digits}f}'


def normal_rows(results):
    """Test 1: alarms on normal traffic (K-fold development check and frozen detector)."""
    lines = ['| Variant | Batch size | Adware share | K-fold: alarms | K-fold: nominal upper bound | '
             'K-fold: alarms per fold | Frozen: alarms | Frozen: nominal upper bound | Frozen: alarms per app group | '
             'Meets acceptance (frozen)? |',
             '|' + ' --- |' * 10]
    for r in results:
        far, frozen = r['false_alarm_check'], r['frozen_normal_check']
        per = lambda summary: ', '.join(f"{g['alarms']}/{g['batches']}" for g in summary['by_group'])
        lines.append(
            f"| {r['name']} | {r['window_size']} | {r['adware_share'][0]:.2f}–{r['adware_share'][1]:.2f} | "
            f"{_pct(far['any_alarms'], far['batches'])} | {_num(far['any_rate_upper_bound'])} | {per(far)} | "
            f"{_pct(frozen['any_alarms'], frozen['batches'])} | {_num(frozen['any_rate_upper_bound'])} | "
            f"{per(frozen)} | {'yes' if frozen['meets_acceptance'] else 'no'} |")
    return '\n'.join(lines) + '\n'


def paired_rows(results, key='paired_check'):
    """Test 2: alarms against measured degradation in paired substitution batches."""
    benign = key == 'benign_shift_check'
    measure = 'Benign flagged' if benign else 'Recall'
    lines = [f'| Variant | Fraction substituted | Mean substituted share of batch | Pairs | Alarms: control | '
             f'Alarms: treated | Only treated / only control | McNemar p | {measure}: control → treated (pooled) | '
             f'{"Rise" if benign else "Drop"} per pair [95% CI] | Degraded batches | Alarms when degraded | '
             'Alarms when not degraded |',
             '|' + ' --- |' * 13]
    for r in results:
        for p in r[key]:
            if not p['pairs']:
                lines.append(f"| {r['name']} | {p['fraction']:.2f} | – | 0 | " + ' – |' * 9)
                continue
            if benign:
                pooled = (p['benign_flag_rate_control_pooled'], p['benign_flag_rate_treated_pooled'])
                change = _ci(p['benign_flag_rate_rise_mean'], p['benign_flag_rate_rise_ci'])
            else:
                pooled = (p['recall_control_pooled'], p['recall_treated_pooled'])
                change = _ci(p['recall_drop_mean'], p['recall_drop_ci'])
            short = f" (of {p['requested_pairs']}; {p['exhausted_pool']} ran out)" if p['exhausted_pool'] else ''
            lines.append(
                f"| {r['name']} | {p['fraction']:.2f} | {_num(p['mean_substituted_share'])} | {p['pairs']}{short} | "
                f"{p['control_alarms']} | {p['treated_alarms']} | {p['alarm_only_treated']} / "
                f"{p['alarm_only_control']} | {_num(p['mcnemar_p'], 2)} | {_num(pooled[0])} → {_num(pooled[1])} | "
                f"{change} | {p.get('degraded_batches', '–')} | "
                f"{_pct(p['alarms_when_degraded'], p['degraded_batches'])} | "
                f"{_pct(p['alarms_when_not_degraded'], p['not_degraded_batches'])} |")
    return '\n'.join(lines) + '\n'


def replay_rows(results):
    lines = ['| Variant | Selfmite fraction of adware | Alarms before onset | Alarms after onset | '
             'First post-onset alarm (batches after onset) | Recall before → after |',
             '|' + ' --- |' * 6]
    for r in results:
        rep = r['replay']
        before, after = rep.get('before_unseen', {}), rep.get('with_unseen', {})
        unseen = ', '.join(str(p['unseen_fraction']) for p in r['schedule'] if p['unseen_fraction'])
        stopped = ' (pool ran out)' if rep['stopped_early'] else ''
        delay = rep.get('first_post_onset_alarm', {}).get('delay_windows')
        lines.append(
            f"| {r['name']} | {unseen} | {_pct(before.get('any_alarms', 0), before.get('batches', 0))} | "
            f"{_pct(after.get('any_alarms', 0), after.get('batches', 0))}{stopped} | "
            f"{'none' if delay is None else delay} | {_num(before.get('recall'))} → {_num(after.get('recall'))} |")
    return '\n'.join(lines) + '\n'


def run(sweep_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    sweep_text = Path(sweep_path).read_text()
    (output / 'sweep.yaml').write_text(sweep_text)
    base, variants = load_sweep(sweep_path)
    base_text = Path(yaml.safe_load(sweep_text)['base']).read_text()
    (output / 'base_config.yaml').write_text(base_text)
    prepared = prepare(base)
    results = []
    for name, description, config in variants:
        print(f'Variant {name}: {description}', flush=True)
        t0 = time.perf_counter()
        result = evaluate(config, prepared)
        folder = output / name
        folder.mkdir()
        (folder / 'resolved_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        for key, filename in TABLES.items():
            (folder / f'{filename}.json').write_text(json.dumps(_jsonable(result[key]), indent=1) + '\n')
        results.append({'name': name, 'description': description, 'window_size': config['windows']['size'],
                        'adware_share': [config['windows']['adware_share']['min'],
                                         config['windows']['adware_share']['max']],
                        'schedule': config['replay']['schedule'],
                        'resolved_config_sha256': hashlib.sha256(
                            yaml.safe_dump(config, sort_keys=True).encode()).hexdigest(),
                        'false_alarm_check': result['far'], 'frozen_normal_check': result['frozen'],
                        'paired_check': result['paired'], 'benign_shift_check': result['benign_shift'],
                        'replay': result['replay'], 'seconds': time.perf_counter() - t0})
        far = result['far']
        print(f"  K-fold normal batches alarmed {far['any_alarms']}/{far['batches']}; "
              f"frozen {result['frozen']['any_alarms']}/{result['frozen']['batches']}", flush=True)
    summary = {'sweep_config': str(sweep_path),
               'provenance': provenance(base, base_text, prepared),
               'replay_pools': pool_report(prepared['replay'], base['classifier']['decision_threshold']),
               'variants': results, 'runtime_seconds': time.perf_counter() - started}
    (output / 'sweep.json').write_text(json.dumps(summary, indent=2) + '\n')
    report = '\n'.join([normal_rows(results), paired_rows(results, 'paired_check'),
                        paired_rows(results, 'benign_shift_check'), replay_rows(results)])
    (output / 'report.md').write_text(report)
    print(report, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sweep', default=str(DEFAULT_SWEEP))
    parser.add_argument('--output', required=True, help='new output directory')
    args = parser.parse_args()
    run(args.sweep, args.output)


if __name__ == '__main__':
    main()
