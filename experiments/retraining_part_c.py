"""E2 Part C: does labelled Benign2017 traffic reduce benign false positives on held-out Benign2017 packages?

Preregistration addendum: docs/developer/retraining-part-c.md. Settings: configs/retraining_part_c.yaml.
Reuses the locked Part A populations (H1 / H2 halves of the replay Benign2017 packages, E_b, the 16
known-family side-effect captures) and Part A's loaders, fitting and scoring.

Arms (seed 42, full-data RF refits with the frozen forest's hyperparameters, `sample_weight` on additions):
the seed-matched baseline refit R0r_s42 (must equal Part A's bit for bit), all H1 flows at w = 1 and w = 5,
and two realistic-budget samples of H1 (806 and 4,697 flows, w = 1). The saved Linux forest R0 is scored
as a historical reference only.

Primary metric: Benign2017 FPR on H2 (E_b ∩ Benign2017) at the threshold where each model's known-family
recall equals the baseline's known-family recall at 0.20 (interpolated on the ROC). The read-off uses
evaluation labels: a diagnostic, not a deployable cutoff. Null deltas for the noise band come from the Part
A null arms (R0r seeds 7 and 1, N0 seeds 42, 7, 1, each against its seed-matched baseline).

Subcommands: `check` (lock and inputs; fits nothing), `run --output DIR`, `report DIR`.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from experiments import retraining_part_a as pa
from experiments.retraining_stage0 import auc, rate_at, roc_curve_strict

REPO = pa.REPO
DEFAULT_CONFIG = REPO / 'configs' / 'retraining_part_c.yaml'
ARM_ORDER = ('C_w1', 'C_w5', 'Cb_placeholder', 'Cb_generous')
PRIMARY_ARMS = ('C_w1', 'C_w5')
BUDGET_ARMS = ('Cb_placeholder', 'Cb_generous')


# ----- read-off ------------------------------------------------------------------------

def fpr_at_recall(pos, neg, target_recall):
    """The ROC point (rule p > t) whose recall on `pos` equals the target, linearly interpolated.

    Returns {'fpr', 'recall', 'low', 'high', 'weight'} (usable with `rate_at`). Where several thresholds give
    exactly the target recall, the one with the lowest FPR is used (the efficient point).
    """
    if not len(pos) or not len(neg):
        raise ValueError('need positive and negative scores')
    thresholds, fpr, tpr = roc_curve_strict(pos, neg)
    target = float(np.clip(target_recall, 0.0, 1.0))
    exact = np.flatnonzero(np.isclose(tpr, target, rtol=0, atol=1e-12))
    if len(exact):
        i = exact[np.argmin(fpr[exact])]
        return {'fpr': float(fpr[i]), 'recall': float(tpr[i]), 'low': float(thresholds[i]),
                'high': float(thresholds[i]), 'weight': 0.0}
    j = int(np.flatnonzero(tpr < target)[0])
    i = j - 1                                   # tpr[i] > target > tpr[j]
    weight = (target - tpr[j]) / (tpr[i] - tpr[j])
    return {'fpr': float(fpr[j] + weight * (fpr[i] - fpr[j])), 'recall': target,
            'low': float(thresholds[i]), 'high': float(thresholds[j]), 'weight': float(weight)}


def flag_fraction(point, scores):
    """Per-row expected flag (0, 1 or the interpolation weight) at an interpolated operating point."""
    high = (scores > point['high']).astype(float)
    low = (scores > point['low']).astype(float)
    return high + point['weight'] * (low - high)


def matched(p, base_p, masks, target_recall):
    """The arm's and the baseline's operating points at the target known-family recall."""
    known, h2 = masks['known16'], masks['B17']
    return (fpr_at_recall(p[known], p[h2], target_recall), fpr_at_recall(base_p[known], base_p[h2], target_recall))


def bootstrap_upper(p, base_p, pt, pt_base, masks, identity, rules):
    """One-sided package-bootstrap upper bound of the H2 FPR difference (arm minus baseline)."""
    h2 = masks['B17']
    keys, inverse = np.unique(identity[h2].astype(str), return_inverse=True)
    arm = np.bincount(inverse, weights=flag_fraction(pt, p[h2]), minlength=len(keys))
    base = np.bincount(inverse, weights=flag_fraction(pt_base, base_p[h2]), minlength=len(keys))
    n = np.bincount(inverse, minlength=len(keys)).astype(float)
    rng = np.random.default_rng(rules.get('bootstrap_seed', 0))
    draws = rng.integers(0, len(keys), size=(rules['n_boot'], len(keys)))
    counts = np.apply_along_axis(np.bincount, 1, draws, minlength=len(keys))
    d = (counts @ arm - counts @ base) / (counts @ n)
    return float(np.quantile(d, rules['bootstrap_confidence'])), int(len(keys))


def readout(p, base_p, masks, identity, threshold, rules):
    """Fixed-threshold and matched-known-recall comparison of one model with the baseline."""
    known, h2, other, selfmite = masks['known16'], masks['B17'], masks['other_benign'], masks['selfmite']
    target = float(np.mean(base_p[known] > threshold))           # baseline known-family recall at 0.20
    pt, pt_base = matched(p, base_p, masks, target)
    upper, packages = bootstrap_upper(p, base_p, pt, pt_base, masks, identity, rules)

    def at(point, scores, mask):
        return rate_at(point, scores, mask)
    fixed = {name: {'baseline': float(np.mean(base_p[m] > threshold)), 'arm': float(np.mean(p[m] > threshold))}
             for name, m in (('h2_fpr', h2), ('other_benign_fpr', other), ('known_recall', known),
                             ('selfmite_recall', selfmite))}
    out = {'target_known_recall': target,
           'matched': {'h2_fpr': [at(pt_base, base_p, h2), at(pt, p, h2)],
                       'other_benign_fpr': [at(pt_base, base_p, other), at(pt, p, other)],
                       'selfmite_recall': [at(pt_base, base_p, selfmite), at(pt, p, selfmite)],
                       'thresholds': [pt['low'], pt['high']], 'weight': pt['weight']},
           'fixed': fixed,
           'auc_known_vs_h2': [auc(base_p[known], base_p[h2]), auc(p[known], p[h2])],
           'bootstrap_upper_h2_delta': upper, 'h2_packages': packages,
           'baseline_matched_equals_fixed': bool(np.isclose(at(pt_base, base_p, h2), fixed['h2_fpr']['baseline'],
                                                            atol=1e-12))}
    m = out['matched']
    out['delta'] = {'h2_fpr': m['h2_fpr'][1] - m['h2_fpr'][0],
                    'other_benign_fpr': m['other_benign_fpr'][1] - m['other_benign_fpr'][0],
                    'selfmite_recall': m['selfmite_recall'][1] - m['selfmite_recall'][0],
                    'h2_fpr_fixed': fixed['h2_fpr']['arm'] - fixed['h2_fpr']['baseline'],
                    'known_recall_fixed': fixed['known_recall']['arm'] - fixed['known_recall']['baseline']}
    return out


def classify(r, noise_range, rules):
    """One label per arm: improvement, regression, threshold trade-off or null (preregistered)."""
    d = r['delta']
    checks = {'h2_reduction': d['h2_fpr'] <= -rules['success_fpr_reduction'],
              'beyond_noise': abs(d['h2_fpr']) > rules['noise_multiple'] * noise_range,
              'bootstrap': r['bootstrap_upper_h2_delta'] < 0,
              'other_benign_ok': d['other_benign_fpr'] <= rules['max_other_benign_fpr_rise'],
              'selfmite_ok': -d['selfmite_recall'] <= rules['max_selfmite_recall_loss']}
    if all(checks.values()):
        label = 'improvement'
    elif not (checks['other_benign_ok'] and checks['selfmite_ok']):
        label = 'regression'
    elif -d['h2_fpr_fixed'] >= rules['tradeoff_fixed_fpr_reduction']:
        label = 'threshold trade-off'
    else:
        label = 'null'
    return {'label': label, 'checks': checks}


def verdict(labels):
    """Part C overall: pass if a primary arm improves; then whether a realistic budget suffices."""
    primary = [a for a in PRIMARY_ARMS if labels.get(a) == 'improvement']
    budget = [a for a in BUDGET_ARMS if labels.get(a) == 'improvement']
    if not primary:
        return {'pass': False, 'primary_improving': [], 'budget_improving': budget,
                'reading': 'no improvement with abundant Benign2017 labels'
                           + (' (a budget arm improved alone: inconsistent, treat as inconclusive)' if budget else '')}
    reading = ('potentially achievable under a realistic label budget' if budget
               else 'improvement only with abundant labels')
    return {'pass': True, 'primary_improving': primary, 'budget_improving': budget, 'reading': reading}


def analyze(predictions, null_predictions, masks, identity, threshold, rules):
    base = predictions['R0r_s42']
    nulls = []
    for name, p in null_predictions.items():
        if name == 'R0r_s42':
            continue                                 # the baseline itself (its delta is 0 by construction)
        seed = name.rsplit('_s', 1)[-1]
        ref = null_predictions.get(f'R0r_s{seed}', base) if not name.startswith('R0r') else base
        nulls.append({'arm': name, 'delta_h2_fpr': readout(p, ref, masks, identity, threshold, rules)['delta']['h2_fpr']})
    deltas = [0.0] + [n['delta_h2_fpr'] for n in nulls]
    noise_range = max(deltas) - min(deltas)
    arms = {}
    for name in ('R0', *ARM_ORDER):
        if name not in predictions:
            continue
        r = readout(predictions[name], base, masks, identity, threshold, rules)
        if name != 'R0':
            r['classification'] = classify(r, noise_range, rules)
        arms[name] = r
    labels = {a: arms[a]['classification']['label'] for a in ARM_ORDER if a in arms}
    return {'noise': {'null_deltas': nulls, 'range': noise_range}, 'arms': arms, 'labels': labels,
            'verdict': verdict(labels)}


# ----- masks, arms, run ----------------------------------------------------------------

def part_c_masks(replay, pop, part_a_cfg):
    masks = pa.masks_from(replay, pop, part_a_cfg)
    masks['other_benign'] = masks['E_b'] & np.isin(replay.benign_set, ['Benign2015', 'Benign2016'])
    masks['selfmite'] = masks['sel_A'] | masks['sel_B']
    masks['H1'] = (replay.y == 0) & np.isin(replay.capture, pop['h1']['captures'])
    return masks


def addition_rows(cfg, masks):
    """{arm: (row indices, weight)}; the budget samples are nested prefixes of one seeded permutation."""
    h1 = np.flatnonzero(masks['H1'])
    order = h1[np.random.default_rng(cfg['h1_sample_seed']).permutation(len(h1))]
    out = {}
    for name in ARM_ORDER:
        spec = cfg['arms'][name]
        rows = h1 if spec['source'] == 'h1_all' else np.sort(order[:spec['flows']])
        out[name] = (rows, float(spec['weight']))
    return out


def load(config_path):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a_cfg = pa.load_config(REPO / cfg['part_a_config'])
    return cfg, a_cfg


def run(config_path, output, *, allow_unlocked=False, n_jobs=-1, check_only=False):
    from pipeline import snapshots
    from pipeline.app_groups import AppGroups
    from pipeline.update_strategies import BaseForest, load_group
    if os.environ.get('CSE542_ALLOW_FINAL_TEST'):
        raise SystemExit('refusing to run with CSE542_ALLOW_FINAL_TEST set')
    cfg, a_cfg = load(config_path)
    pop_path = REPO / a_cfg['populations_file']
    lock_files = [config_path, REPO / 'docs' / 'developer' / 'retraining-part-c.md', REPO / cfg['part_a_config'], pop_path]
    locked, problems = pa.lock_status(lock_files)
    if not locked and not allow_unlocked:
        raise SystemExit('preregistration not locked: ' + '; '.join(problems))
    if pa.file_sha(pop_path) != cfg['part_a_populations_sha256']:
        raise SystemExit('Part A populations file differs from the locked one')
    run_dir = REPO / cfg['part_a_run']
    if pa.file_sha(run_dir / 'predictions.npz') != cfg['part_a_predictions_sha256']:
        raise SystemExit('Part A predictions (null arms) differ from the recorded file')
    output = Path(output) if output else None
    if output is not None and output.exists():
        raise SystemExit(f'{output} exists; choose a new output directory')
    pop = json.loads(pop_path.read_text())
    groups = AppGroups.load(a_cfg['inputs']['app_groups'])
    groups.check_dataset(a_cfg['inputs']['data'])
    base = BaseForest(a_cfg['inputs']['model'])
    groups.check_model(base)
    train = load_group(groups, a_cfg['inputs']['data'], 'training', base.feature_names)
    replay = pa.load_replay(groups, a_cfg['inputs']['data'], base.feature_names)
    rebuilt = pa.prepare_populations(replay, train.y, groups, a_cfg, pa.read_v2_summary())
    if json.dumps(rebuilt, sort_keys=True) != json.dumps(pop, sort_keys=True):
        raise SystemExit('populations rebuilt from the data differ from the preregistered file')
    masks = part_c_masks(replay, pop, a_cfg)
    additions = addition_rows(cfg, masks)
    if check_only:
        print(f"check passed: locked={locked} {problems or ''}; H1 {int(masks['H1'].sum()):,} flows; "
              f"H2 (E_b Benign2017) {int(masks['B17'].sum()):,} flows; known16 {int(masks['known16'].sum()):,}; "
              f"arms {[(k, len(r), w) for k, (r, w) in additions.items()]}; machine {platform.machine()}")
        return None
    with np.load(run_dir / 'predictions.npz') as f:
        part_a = {k: f[k] for k in ['R0r_s42', *cfg['null_arms']]}
    work = snapshots.begin(output)
    started = time.perf_counter()
    template = base.template()
    predictions, records = {}, []
    model = base.load()
    predictions['R0'] = pa.score(model, replay.X, n_jobs)
    del model
    for name, extra in [('R0r_s42', [])] + [(a, [(replay.X[r], replay.y[r], w)]) for a, (r, w) in additions.items()]:
        t0 = time.perf_counter()
        model = pa.fit_rf(template, train.X, train.y, extra, cfg['seed'], n_jobs)
        predictions[name] = pa.score(model, replay.X, n_jobs)
        records.append({'arm': name, 'added_rows': int(sum(len(e[1]) for e in extra)),
                        'weight': extra[0][2] if extra else None, 'fit_seconds': time.perf_counter() - t0,
                        'nodes': int(sum(e.tree_.node_count for e in model.estimators_))})
        print(f'{name}: {records[-1]["fit_seconds"]:.1f}s', flush=True)
        del model
        if name == 'R0r_s42' and not np.array_equal(predictions['R0r_s42'], part_a['R0r_s42']):
            raise SystemExit('the seed-42 baseline refit differs from Part A on this machine: environment changed')
    nulls = {k: part_a[k] for k in cfg['null_arms']}
    nulls.update({'R0r_s42': part_a['R0r_s42']})
    rules = {**cfg['rules']}
    analysis = analyze(predictions, {k: v for k, v in nulls.items()}, masks, replay.identity,
                       a_cfg['decision_threshold'], rules)
    np.savez_compressed(work / 'predictions.npz', **predictions)
    np.savez_compressed(work / 'masks.npz', **{k: masks[k] for k in ('E_b', 'B17', 'known16', 'other_benign',
                                                                     'selfmite', 'H1')},
                        identity=replay.identity.astype(str),
                        **{f'added__{a}': r for a, (r, _) in additions.items()})
    (work / 'arms.json').write_text(json.dumps(records, indent=1) + '\n')
    (work / 'config.yaml').write_text(Path(config_path).read_text())
    summary = {'kind': 'E2 Part C (Benign2017 adaptation); exploratory', 'locked': locked, 'lock_problems': problems,
               'rules': rules, 'threshold': a_cfg['decision_threshold'], 'analysis': analysis,
               'baseline_equals_part_a_r0r_s42': True,
               'machine': {'platform': platform.platform(), 'machine': platform.machine(), 'cpus': os.cpu_count()},
               'runtime_seconds': time.perf_counter() - started}
    (work / 'summary.json').write_text(json.dumps(summary, indent=1, default=pa._json_default) + '\n')
    (work / 'report.md').write_text(report(summary))
    snapshots.finish(work, output, experiment='experiments.retraining_part_c',
                     configs={'config': config_path, 'part_a_config': REPO / cfg['part_a_config']},
                     resolved={'config': cfg}, seeds={'arms': cfg['seed'], 'h1_sample': cfg['h1_sample_seed']},
                     inputs={'dataset': {'path': a_cfg['inputs']['data'], 'sha256': groups.dataset_sha256},
                             'model': {'path': a_cfg['inputs']['model'], 'sha256': base.sha256},
                             'populations': {'path': str(pop_path), 'sha256': pa.file_sha(pop_path)},
                             'part_a_predictions': {'path': str(run_dir / 'predictions.npz'),
                                                    'sha256': cfg['part_a_predictions_sha256']}})
    print(report(summary), flush=True)
    return summary


def _p(x):
    return '–' if x is None else f'{100 * x:+.1f}'


def _r(x):
    return '–' if x is None else f'{100 * x:.1f}'


def report(summary):
    a = summary['analysis']
    v = a['verdict']
    nulls = ', '.join(f"{n['arm']} {_p(n['delta_h2_fpr'])}" for n in a['noise']['null_deltas'])
    lines = ['# E2 Part C: Benign2017 adaptation', '',
             f"Locked: **{summary['locked']}**. Machine: {summary['machine']['platform']}. Baseline: the seed-42 Mac "
             'refit R0r_s42 (equal to Part A\'s). Primary metric: H2 Benign2017 FPR at the threshold giving each model '
             'the baseline\'s known-family recall at 0.20 (a diagnostic read-off using evaluation labels). Differences '
             'are arm minus baseline, in percentage points. Exploratory.', '',
             f"**Verdict: {'PASS' if v['pass'] else 'no pass'}: {v['reading']}.** Arm labels: "
             + ', '.join(f'{k} = {l}' for k, l in a['labels'].items()), '',
             f"Noise range of the null deltas on the primary metric: {_r(a['noise']['range'])} points "
             f"({nulls}).", '',
             '| Arm | H2 FPR at matched known recall: baseline / arm (Δ) | Bootstrap upper bound of Δ | '
             'Other-benign FPR Δ | Selfmite recall Δ | At 0.20: H2 FPR baseline / arm | At 0.20: known recall baseline / arm | '
             'AUC known vs H2: baseline / arm | Label |', '|' + ' --- |' * 9]
    for name, r in a['arms'].items():
        m, f, d = r['matched'], r['fixed'], r['delta']
        label = r.get('classification', {}).get('label', 'historical reference')
        lines.append(f"| {name} | {_r(m['h2_fpr'][0])} / {_r(m['h2_fpr'][1])} ({_p(d['h2_fpr'])}) | "
                     f"{_p(r['bootstrap_upper_h2_delta'])} | {_p(d['other_benign_fpr'])} | {_p(d['selfmite_recall'])} | "
                     f"{_r(f['h2_fpr']['baseline'])} / {_r(f['h2_fpr']['arm'])} | "
                     f"{_r(f['known_recall']['baseline'])} / {_r(f['known_recall']['arm'])} | "
                     f"{r['auc_known_vs_h2'][0]:.3f} / {r['auc_known_vs_h2'][1]:.3f} | {label} |")
    first = next(iter(a['arms'].values()))
    lines += ['', f"Target known-family recall (baseline at 0.20): {_r(first['target_known_recall'])}%. H2 packages "
              f"in the bootstrap: {first['h2_packages']}. Baseline matched read-off equals its 0.20 FPR: "
              f"{first['baseline_matched_equals_fixed']}."]
    return '\n'.join(lines) + '\n'


def report_from(directory):
    directory = Path(directory)
    cfg = yaml.safe_load((directory / 'config.yaml').read_text())
    summary = json.loads((directory / 'summary.json').read_text())
    with np.load(directory / 'predictions.npz') as f:
        predictions = {k: f[k] for k in f.files}
    with np.load(directory / 'masks.npz') as f:
        masks = {k: f[k] for k in f.files if not k.startswith('added__') and k != 'identity'}
        identity = f['identity']
    with np.load(REPO / cfg['part_a_run'] / 'predictions.npz') as f:
        nulls = {k: f[k] for k in ['R0r_s42', *cfg['null_arms']]}
    summary['analysis'] = analyze(predictions, nulls, masks, identity, summary['threshold'], summary['rules'])
    return report(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('check')
    c.add_argument('--config', default=str(DEFAULT_CONFIG))
    c.add_argument('--allow-unlocked', action='store_true')
    r = sub.add_parser('run')
    r.add_argument('--config', default=str(DEFAULT_CONFIG))
    r.add_argument('--output', required=True)
    r.add_argument('--allow-unlocked', action='store_true')
    r.add_argument('--n-jobs', type=int, default=-1)
    rep = sub.add_parser('report')
    rep.add_argument('directory')
    args = parser.parse_args()
    if args.command == 'check':
        run(args.config, None, allow_unlocked=args.allow_unlocked, check_only=True)
    elif args.command == 'run':
        run(args.config, args.output, allow_unlocked=args.allow_unlocked, n_jobs=args.n_jobs)
    else:
        print(report_from(args.directory), end='')


if __name__ == '__main__':
    main()
