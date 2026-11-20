"""Run the mixed-batch experiment for several placeholder settings.

Variants come from configs/placeholder_sweep.yaml; each overrides settings of
the base config by dotted name. Flows are scored once and reused, because
scoring depends only on inputs, reference and seed, which variants may not change.
Writes sweep.json, report.md (a results table) and per-variant batch tables.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import yaml

from experiments.mixed_replay_check import _jsonable, evaluate, prepare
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


def report_rows(results):
    lines = ['| Variant | Batch size | Adware share | Selfmite share | Normal batches tested | Alarms | Upper bound | '
             'Meets 5%? | Replay alarms: known only | Replay alarms: with Selfmite | Recall: known only | '
             'Recall: with Selfmite |',
             '|' + ' --- |' * 12]
    for r in results:
        far, rep = r['false_alarm_check'], r['replay']
        before, after = rep.get('before_unseen', {}), rep.get('with_unseen', {})
        unseen = ', '.join(str(p['unseen_share']) for p in r['schedule'] if p['unseen_share'])
        stopped = ' (pool ran out)' if rep['stopped_early'] else ''
        lines.append(
            f"| {r['name']} | {r['window_size']} | {r['adware_share'][0]:.2f}–{r['adware_share'][1]:.2f} | "
            f"{unseen} | {far['test_batches']} | {_pct(far['any_alarms'], far['test_batches'])} | "
            f"{_num(far['any_rate_upper_bound'])} | {'yes' if far['meets_target'] else 'no'} | "
            f"{_pct(before.get('any_alarms', 0), before.get('batches', 0))} | "
            f"{_pct(after.get('any_alarms', 0), after.get('batches', 0))}{stopped} | "
            f"{_num(before.get('recall'))} | {_num(after.get('recall'))} |")
    return '\n'.join(lines) + '\n'


def run(sweep_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    (output / 'sweep.yaml').write_text(Path(sweep_path).read_text())
    base, variants = load_sweep(sweep_path)
    prepared = prepare(base)
    results = []
    for name, description, config in variants:
        print(f'Variant {name}: {description}', flush=True)
        t0 = time.perf_counter()
        far_table, far, _, replay_table, replay = evaluate(config, prepared)
        folder = output / name
        folder.mkdir()
        (folder / 'false_alarm_batches.json').write_text(json.dumps(_jsonable(far_table), indent=1) + '\n')
        (folder / 'replay_batches.json').write_text(json.dumps(_jsonable(replay_table), indent=1) + '\n')
        results.append({'name': name, 'description': description, 'window_size': config['windows']['size'],
                        'adware_share': [config['windows']['adware_share']['min'],
                                         config['windows']['adware_share']['max']],
                        'schedule': config['replay']['schedule'], 'false_alarm_check': far, 'replay': replay,
                        'seconds': time.perf_counter() - t0})
        print(f"  normal batches alarmed {far['any_alarms']}/{far['test_batches']}; "
              f"upper bound {far['any_rate_upper_bound']:.3f}", flush=True)
    recall = {key: float((pool.P > base['classifier']['decision_threshold']).mean())
              for key, pool in prepared['replay'].items() if key != 'benign'}
    summary = {'sweep_config': str(sweep_path),
               'model_sha256': prepared['model_sha256'], 'dataset_sha256': prepared['groups'].dataset_sha256,
               'classifier_recall_by_replay_pool': recall, 'variants': results,
               'runtime_seconds': time.perf_counter() - started}
    (output / 'sweep.json').write_text(json.dumps(summary, indent=2) + '\n')
    (output / 'report.md').write_text(report_rows(results))
    print(report_rows(results), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sweep', default=str(DEFAULT_SWEEP))
    parser.add_argument('--output', required=True, help='new output directory')
    args = parser.parse_args()
    run(args.sweep, args.output)


if __name__ == '__main__':
    main()
