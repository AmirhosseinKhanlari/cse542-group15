"""E2 Stage 0: reproduce the recorded retraining runs, then compare frozen and retrained models at matched FPR.

See docs/developer/retraining-stage0.md and docs/plans/research-assessment-final.md (Section 5.1).
Stage 0 builds no new model. It reuses the existing experiments and their outputs:

1. `verify REFERENCE NEW` checks that a fresh run of `experiments.update_comparison` or
   `experiments.alarm_policy_comparison` reproduces a recorded run exactly. It compares every
   `batches_*.json` row (confusion matrix, per-app counts, threshold, trees, flows, phase, and the
   detector's alarm), and the saved replay plan. Any difference exits with status 1: stop and investigate
   before reading anything else.

2. `analyze` reads the fresh runs (which, unlike the recorded `_final` runs, save `predictions.npz`) and
   the replay labels. It recomputes every per-batch confusion matrix from the saved probabilities as an
   alignment check, then compares each retrained model with the frozen forest:
   - at the fixed decision threshold, as originally reported;
   - at matched realized benign FPR: FPR* is the frozen forest's realized benign false-positive rate at
     its fixed threshold, on the benign flows of the same batches. The retrained model's recall is read
     off its ROC at FPR*, linearly interpolated between neighbouring thresholds.
   The comparison covers each phase, on all of its batches and on the batches after the retrained run's
   first update that used labels from that phase. The primary comparison is Selfmite recall on the
   batches after Selfmite labels.

   Decision rules (Section 5.1), evaluated on the primary comparison:
   - if |matched difference - fixed-threshold difference| >= 0.02, flag a documentation correction;
   - if the matched difference (retrained minus frozen) >= 0.03, flag that E2's premise has changed.

The matched-FPR threshold is chosen with evaluation labels, so it is a diagnostic read-off, not a
deployable cutoff. The retrained runs score different batches with different refits; one pooled
threshold is applied across a segment. The final test is never read: replay labels come through
`AppGroups`, whose reader refuses reserved captures.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

BATCH_KEYS = ('batch', 'phase', 'flows', 'threshold', 'trees', 'confusion_matrix', 'by_app',
              'unseen_flows', 'benign_shift_flows')
PLAN_KEYS = ('rows', 'offsets', 'labelled', 'labelled_offsets', 'released_after_batch', 'phases', 'captures',
             'delay')
DOC_CORRECTION_POINTS = 0.02
PREMISE_CHANGE_POINTS = 0.03
SECONDARY_FPR = 0.10
PRIMARY = ('selfmite', 'with_phase_labels', 'unseen')


# ----- verify: exact reproduction ------------------------------------------------------

def compare_batch_rows(reference, new, name):
    """Differences between two lists of per-batch rows (the `batches_*.json` format)."""
    out = []
    if len(reference) != len(new):
        return [f'{name}: {len(reference)} batches in the reference, {len(new)} in the new run']
    for r, n in zip(reference, new):
        b = r.get('batch')
        for key in BATCH_KEYS:
            if key in r and key not in n:
                out.append(f'{name} batch {b}: {key!r} missing in the new run')
            elif key in r and r[key] != n[key]:
                detail = '' if key == 'by_app' else f': {r[key]!r} against {n[key]!r}'
                out.append(f'{name} batch {b}: {key} differs{detail}')
        if 'detector' in r:
            if 'detector' not in n:
                out.append(f'{name} batch {b}: detector signals missing in the new run')
            elif bool(r['detector'].get('alarm')) != bool(n['detector'].get('alarm')):
                out.append(f'{name} batch {b}: detector alarm differs')
    return out


def compare_plans(reference, new):
    """Differences between two saved replay plans (`replay_plan.npz`)."""
    out = []
    with np.load(reference, allow_pickle=False) as a, np.load(new, allow_pickle=False) as b:
        for key in PLAN_KEYS:
            if key not in a.files:
                continue
            if key not in b.files:
                out.append(f'replay_plan.npz: {key} missing in the new run')
            elif not np.array_equal(a[key], b[key]):
                out.append(f'replay_plan.npz: {key} differs')
    return out


def verify(reference, new):
    """(differences, notes) between a recorded run directory and a fresh one."""
    reference, new = Path(reference), Path(new)
    files = sorted(p.name for p in reference.glob('batches_*.json'))
    if not files:
        return [f'{reference}: no batches_*.json files; is this a run directory?'], []
    differences, notes = [], []
    batches = 0
    for name in files:
        if not (new / name).exists():
            differences.append(f'{name}: missing in the new run')
            continue
        ref_rows = json.loads((reference / name).read_text())
        new_rows = json.loads((new / name).read_text())
        batches += len(ref_rows)
        differences += compare_batch_rows(ref_rows, new_rows, name)
    extra = sorted({p.name for p in new.glob('batches_*.json')} - set(files))
    notes += [f'{name}: only in the new run' for name in extra]
    if (reference / 'replay_plan.npz').exists() and (new / 'replay_plan.npz').exists():
        differences += compare_plans(reference / 'replay_plan.npz', new / 'replay_plan.npz')
    else:
        notes.append('replay_plan.npz not in both runs; plan not compared')
    notes.append(f'compared {len(files)} batch files, {batches} batches')
    return differences, notes


# ----- matched-FPR analysis ------------------------------------------------------------

def roc_curve_strict(pos, neg):
    """ROC vertices for the rule `p > t`: (thresholds ascending, FPR, TPR).

    Candidate thresholds are -inf (flag everything) and every distinct score; ties move together.
    """
    pos, neg = np.sort(np.asarray(pos, float)), np.sort(np.asarray(neg, float))
    thresholds = np.concatenate([[-np.inf], np.unique(np.concatenate([pos, neg]))])
    fpr = (len(neg) - np.searchsorted(neg, thresholds, side='right')) / max(len(neg), 1)
    tpr = (len(pos) - np.searchsorted(pos, thresholds, side='right')) / max(len(pos), 1)
    return thresholds, fpr, tpr


def operating_point(pos, neg, target_fpr):
    """Recall at a target FPR, linearly interpolated on the ROC of `p > t`.

    Returns {'recall', 'fpr', 'low', 'high', 'weight'}: the read-off is a mixture of flagging at
    threshold `high` (weight 1 - w) and at `low` (weight w), with low <= high. On a stretch of the
    ROC where several thresholds give exactly the target FPR, the one with the highest recall is used.
    """
    if not len(neg) or not len(pos):
        raise ValueError('need positive and negative scores')
    thresholds, fpr, tpr = roc_curve_strict(pos, neg)
    target = float(np.clip(target_fpr, 0.0, 1.0))
    exact = np.flatnonzero(np.isclose(fpr, target, rtol=0, atol=1e-12))
    if len(exact):
        i = exact[np.argmax(tpr[exact])]
        return {'recall': float(tpr[i]), 'fpr': float(fpr[i]), 'low': float(thresholds[i]),
                'high': float(thresholds[i]), 'weight': 0.0}
    # fpr is non-increasing in the threshold: find the first threshold whose FPR drops below the target.
    j = int(np.flatnonzero(fpr < target)[0])
    i = j - 1                                   # fpr[i] > target > fpr[j]
    weight = (target - fpr[j]) / (fpr[i] - fpr[j])
    return {'recall': float(tpr[j] + weight * (tpr[i] - tpr[j])), 'fpr': target,
            'low': float(thresholds[i]), 'high': float(thresholds[j]), 'weight': float(weight)}


def rate_at(point, scores, mask):
    """Share of `scores[mask]` flagged at an interpolated operating point."""
    s = scores[mask]
    if not len(s):
        return None
    high = float(np.mean(s > point['high']))
    low = float(np.mean(s > point['low']))
    return high + point['weight'] * (low - high)


def auc(pos, neg):
    """ROC AUC (Mann-Whitney, ties count one half)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    ranks = _average_ranks(np.concatenate([pos, neg]))
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _average_ranks(values):
    order = np.argsort(values, kind='mergesort')
    ranks = np.empty(len(values))
    sorted_values = values[order]
    starts = np.flatnonzero(np.concatenate([[True], sorted_values[1:] != sorted_values[:-1]]))
    ends = np.concatenate([starts[1:], [len(values)]])
    for s, e in zip(starts, ends):
        ranks[order[s:e]] = (s + e + 1) / 2
    return ranks


def batch_matrix(y, pred):
    return [[int((~pred & (y == 0)).sum()), int((pred & (y == 0)).sum())],
            [int((~pred & (y == 1)).sum()), int((pred & (y == 1)).sum())]]


def check_consistency(arm, plan_batches, labels):
    """Recompute each batch's confusion matrix from saved probabilities; list mismatches with batches_*.json."""
    out = []
    offsets = np.cumsum([0, *map(len, plan_batches)])
    if len(arm['probability']) != offsets[-1]:
        return [f"{arm['name']}: {len(arm['probability'])} probabilities for {offsets[-1]} plan rows"]
    for t, row in enumerate(arm['rows']):
        p = arm['probability'][offsets[t]:offsets[t + 1]]
        expected = batch_matrix(labels['y'][plan_batches[t]], p > row['threshold'])
        if expected != row['confusion_matrix']:
            out.append(f"{arm['name']} batch {t}: probabilities give {expected}, batches file has "
                       f"{row['confusion_matrix']}")
    return out


def segments_for(arm):
    """Batch numbers per phase: all, and after the arm's first update that used labels from the phase."""
    from pipeline.update_strategies import phase_segments
    return phase_segments(arm['rows'], arm['updates'])


def compare_arm(frozen, arm, plan_batches, labels, unseen_families):
    """Fixed-threshold and matched-FPR comparison of `arm` with the frozen forest, per phase and segment."""
    offsets = np.cumsum([0, *map(len, plan_batches)])
    out = {}
    for phase, seg in segments_for(arm).items():
        out[phase] = {}
        for segment, batches in seg.items():
            if not batches:
                out[phase][segment] = None
                continue
            index = np.concatenate([np.arange(offsets[b], offsets[b + 1]) for b in batches])
            rows = np.concatenate([plan_batches[b] for b in batches])
            y = labels['y'][rows]
            family, capture, benign_set = labels['family'][rows], labels['capture'][rows], labels['benign_set'][rows]
            benign = y == 0
            targets = {'all_adware': y == 1, 'unseen': (y == 1) & np.isin(family, list(unseen_families)),
                       'known': (y == 1) & ~np.isin(family, list(unseen_families))}
            p_frozen, p_arm = frozen['probability'][index], arm['probability'][index]
            thr_frozen = np.array([frozen['rows'][b]['threshold'] for b in batches]).repeat(
                [len(plan_batches[b]) for b in batches])
            thr_arm = np.array([arm['rows'][b]['threshold'] for b in batches]).repeat(
                [len(plan_batches[b]) for b in batches])
            flag_frozen, flag_arm = p_frozen > thr_frozen, p_arm > thr_arm
            fpr_star = float(flag_frozen[benign].mean()) if benign.any() else None
            entry = {'batches': [min(batches), max(batches)], 'n_batches': len(batches),
                     'benign_flows': int(benign.sum()), 'fpr_star': fpr_star,
                     'fixed': {'frozen_benign_fpr': fpr_star,
                               'arm_benign_fpr': float(flag_arm[benign].mean()) if benign.any() else None},
                     'targets': {}}
            for name, mask in targets.items():
                if not mask.any() or not benign.any():
                    continue
                at_star_frozen = operating_point(p_frozen[mask], p_frozen[benign], fpr_star)
                at_star_arm = operating_point(p_arm[mask], p_arm[benign], fpr_star)
                at_10_frozen = operating_point(p_frozen[mask], p_frozen[benign], SECONDARY_FPR)
                at_10_arm = operating_point(p_arm[mask], p_arm[benign], SECONDARY_FPR)
                fixed_frozen, fixed_arm = float(flag_frozen[mask].mean()), float(flag_arm[mask].mean())
                t = {'flows': int(mask.sum()),
                     'fixed': {'frozen_recall': fixed_frozen, 'arm_recall': fixed_arm,
                               'difference': fixed_arm - fixed_frozen},
                     'matched_fpr': {'frozen_recall': at_star_frozen['recall'], 'arm_recall': at_star_arm['recall'],
                                     'difference': at_star_arm['recall'] - at_star_frozen['recall'],
                                     'arm_thresholds': [at_star_arm['low'], at_star_arm['high']],
                                     'arm_weight': at_star_arm['weight'],
                                     'frozen_matches_its_fixed_recall': bool(
                                         np.isclose(at_star_frozen['recall'], fixed_frozen, atol=1e-12))},
                     'at_fpr_0.10': {'frozen_recall': at_10_frozen['recall'], 'arm_recall': at_10_arm['recall'],
                                     'difference': at_10_arm['recall'] - at_10_frozen['recall']},
                     'auc': {'frozen': auc(p_frozen[mask], p_frozen[benign]), 'arm': auc(p_arm[mask], p_arm[benign])}}
                if name == 'unseen':
                    # Per capture: the unseen family has too few captures for a CI (Selfmite: 2).
                    t['per_capture'] = {
                        str(c): {'flows': int((mask & (capture == c)).sum()),
                                 'fixed': [float(flag_frozen[mask & (capture == c)].mean()),
                                           float(flag_arm[mask & (capture == c)].mean())],
                                 'matched_fpr': [rate_at(at_star_frozen, p_frozen, mask & (capture == c)),
                                                 rate_at(at_star_arm, p_arm, mask & (capture == c))]}
                        for c in sorted(set(capture[mask]))}
                    # Benign false-positive rate per benign set at the arm's matched-FPR operating point.
                    t['matched_fpr']['arm_benign_fpr_by_set'] = {
                        str(s): rate_at(at_star_arm, p_arm, benign & (benign_set == s))
                        for s in sorted(set(benign_set[benign]))}
                entry['targets'][name] = t
            out[phase][segment] = entry
    return out


def decision_flags(comparison, primary=PRIMARY):
    """Section 5.1 rules on the primary comparison (phase, segment, target)."""
    phase, segment, target = primary
    entry = (comparison.get(phase) or {}).get(segment)
    if not entry or target not in entry['targets']:
        return {'evaluated': False, 'reason': f'no {target} flows in {phase}/{segment}'}
    t = entry['targets'][target]
    fixed, matched = t['fixed']['difference'], t['matched_fpr']['difference']
    return {'evaluated': True, 'fixed_difference': fixed, 'matched_difference': matched,
            'gap': matched - fixed, 'flows': t['flows'], 'batches': entry['batches'],
            'documentation_correction': abs(matched - fixed) >= DOC_CORRECTION_POINTS,
            'premise_changed': matched >= PREMISE_CHANGE_POINTS}


# ----- loading runs --------------------------------------------------------------------

def load_plan_batches(run):
    with np.load(Path(run) / 'replay_plan.npz', allow_pickle=False) as plan:
        rows, offsets = plan['rows'], plan['offsets']
        captures = plan['captures'] if 'captures' in plan.files else None
        phases = plan['phases'].astype(str).tolist()
    return [rows[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)], captures, phases


def load_run(run):
    """Arms of a step-1 or step-2 run: {arm name: {'rows', 'updates', 'probability'}}."""
    run = Path(run)
    summary = json.loads((run / 'summary.json').read_text())
    if not (run / 'predictions.npz').exists():
        raise FileNotFoundError(f'{run}/predictions.npz is missing: runs made before commit 2ff9ea7 do not save '
                                'per-flow probabilities; re-run the experiment at the current commit')
    with np.load(run / 'predictions.npz', allow_pickle=False) as predictions:
        probabilities = {k: predictions[k] for k in predictions.files if k != 'rows'}
        prediction_rows = predictions['rows']
    arms = {}
    if 'strategies' in summary:                        # step 1
        for name, s in summary['strategies'].items():
            arms[name] = {'name': name, 'updates': s['updates'],
                          'rows': json.loads((run / f'batches_{name}.json').read_text()),
                          'probability': probabilities[name]}
    elif 'runs' in summary:                            # step 2
        for name, policies in summary['runs'].items():
            for policy, r in policies.items():
                key = f'{name}__{policy}'           # predictions.npz key; the batches file uses one underscore
                arms[key] = {'name': key, 'updates': r['updates'],
                             'rows': json.loads((run / f'batches_{name}_{policy}.json').read_text()),
                             'probability': probabilities[key]}
    else:
        raise ValueError(f'{run}/summary.json is neither a step-1 nor a step-2 summary')
    return summary, arms, prediction_rows


def analyze_run(label, run_dir, labels, unseen_families, frozen='keep', retrained=('full_retrain',)):
    """Consistency checks and frozen-vs-retrained comparisons for one run directory."""
    summary, arms, prediction_rows = load_run(run_dir)
    plan_batches, captures, phases = load_plan_batches(run_dir)
    problems = []
    if not np.array_equal(prediction_rows, np.concatenate(plan_batches)):
        problems.append(f'{label}: predictions.npz rows differ from the replay plan')
    if captures is not None and not np.array_equal(captures.astype(str),
                                                   labels['capture'][np.concatenate(plan_batches)].astype(str)):
        problems.append(f'{label}: replay plan captures differ from the loaded replay group (data mismatch)')
    for arm in arms.values():
        problems += check_consistency(arm, plan_batches, labels)
    if problems:
        return {'label': label, 'run': str(run_dir), 'problems': problems}
    comparisons = {name: compare_arm(arms[frozen], arms[name], plan_batches, labels, unseen_families)
                   for name in retrained if name in arms}
    return {'label': label, 'run': str(run_dir), 'problems': [], 'frozen': frozen,
            'comparisons': comparisons, 'flags': {name: decision_flags(c) for name, c in comparisons.items()}}


def load_replay_labels(groups, data_path, batch_size=50000):
    """Labels and metadata of the replay group, in the order `load_group` uses (features are not read)."""
    parts = {key: [] for key in ('y', 'family', 'capture', 'benign_set')}
    for batch in groups.batches(data_path, 'replay', batch_size):
        parts['y'].append(batch.labels.to_numpy(dtype=np.int8))
        parts['family'].append(batch.metadata['family'].astype(str).to_numpy(object))
        parts['capture'].append(batch.metadata['app_id'].astype(str).to_numpy(object))
        parts['benign_set'].append(batch.metadata['benign_set'].astype(str).to_numpy(object))
    return {key: np.concatenate(value) for key, value in parts.items()}


# ----- report --------------------------------------------------------------------------

def _pct(x):
    return '–' if x is None else f'{100 * x:.1f}'


def _pts(x):
    return '–' if x is None else f'{100 * x:+.1f}'


def report(summary):
    lines = ['# E2 Stage 0: frozen vs retrained at matched benign FPR', '',
             'Recall is on flows from adware-labelled captures. FPR* is the frozen forest\'s realized benign FPR at '
             'its fixed threshold on the same batches. Differences are retrained minus frozen, in percentage points. '
             'The matched-FPR threshold is chosen with evaluation labels: a diagnostic, not a deployable cutoff.', '']
    lines += ['## Decision rules (primary: Selfmite recall, batches after Selfmite labels)', '',
              '| Run | Retrained arm | Batches | Selfmite flows | Fixed-threshold diff | Matched-FPR diff | Gap | '
              'Doc correction (gap >= 2 pts) | Premise changed (matched >= +3 pts) |', '|' + ' --- |' * 9]
    for run in summary['runs']:
        for name, f in run.get('flags', {}).items():
            if not f['evaluated']:
                lines.append(f"| {run['label']} | {name} | – | – | – | – | – | not evaluated: {f['reason']} | – |")
                continue
            lines.append(f"| {run['label']} | {name} | {f['batches'][0]}-{f['batches'][1]} | {f['flows']:,} | "
                         f"{_pts(f['fixed_difference'])} | {_pts(f['matched_difference'])} | "
                         f"{_pts(f['gap'])} | {'YES' if f['documentation_correction'] else 'no'} | "
                         f"{'YES' if f['premise_changed'] else 'no'} |")
    lines += ['', '## Details', '',
              '| Run | Arm | Phase | Segment (batches) | Target | Flows | FPR* | Arm FPR at fixed threshold | '
              'Recall fixed: frozen / arm | Recall at FPR*: frozen / arm (diff) | Recall at FPR 0.10: frozen / arm | '
              'AUC: frozen / arm |', '|' + ' --- |' * 12]
    for run in summary['runs']:
        for problem in run.get('problems', []):
            lines.append(f"| {run['label']} | PROBLEM | {problem} |" + ' |' * 9)
        for name, comparison in run.get('comparisons', {}).items():
            for phase, segments in comparison.items():
                for segment, e in segments.items():
                    if not e:
                        continue
                    for target, t in e['targets'].items():
                        lines.append(
                            f"| {run['label']} | {name} | {phase} | {segment} ({e['batches'][0]}-{e['batches'][1]}) | "
                            f"{target} | {t['flows']:,} | {_pct(e['fpr_star'])} | {_pct(e['fixed']['arm_benign_fpr'])} | "
                            f"{_pct(t['fixed']['frozen_recall'])} / {_pct(t['fixed']['arm_recall'])} | "
                            f"{_pct(t['matched_fpr']['frozen_recall'])} / {_pct(t['matched_fpr']['arm_recall'])} "
                            f"({_pts(t['matched_fpr']['difference'])}) | {_pct(t['at_fpr_0.10']['frozen_recall'])} / "
                            f"{_pct(t['at_fpr_0.10']['arm_recall'])} | "
                            f"{t['auc']['frozen']:.3f} / {t['auc']['arm']:.3f} |")
    lines += ['', '## Selfmite per capture (batches after Selfmite labels; no CI with 2 captures)', '',
              '| Run | Arm | Capture | Flows | Fixed: frozen / arm | At FPR*: frozen / arm |', '|' + ' --- |' * 6]
    for run in summary['runs']:
        for name, comparison in run.get('comparisons', {}).items():
            e = (comparison.get(PRIMARY[0]) or {}).get(PRIMARY[1])
            if not e or PRIMARY[2] not in e['targets']:
                continue
            for capture, c in e['targets'][PRIMARY[2]]['per_capture'].items():
                lines.append(f"| {run['label']} | {name} | {capture.rsplit('-', 1)[-1][:8]} | {c['flows']:,} | "
                             f"{_pct(c['fixed'][0])} / {_pct(c['fixed'][1])} | "
                             f"{_pct(c['matched_fpr'][0])} / {_pct(c['matched_fpr'][1])} |")
    lines += ['', 'Known families are reported pooled only (E1 isolation, research-assessment-final.md Section 5.7).']
    return '\n'.join(lines) + '\n'


def analyze(runs, output, *, data_path=None, app_groups_path=None, accept_e1_exposure=False):
    """runs: list of (label, run directory, frozen arm, retrained arms). Writes a snapshot to `output`."""
    from pipeline import snapshots
    from pipeline.app_groups import AppGroups
    from pipeline.provenance import file_sha256
    started = time.perf_counter()
    resolved = yaml.safe_load((Path(runs[0][1]) / 'resolved_config.yaml').read_text())
    base = resolved['base']
    data_path = data_path or base['inputs']['data']
    app_groups_path = app_groups_path or base['inputs']['app_groups']
    output = Path(output)
    work = snapshots.begin(output)
    groups = AppGroups.load(app_groups_path)
    groups.check_dataset(data_path)
    labels = load_replay_labels(groups, data_path)
    unseen = sorted(groups.unseen_families)
    results = [analyze_run(label, run, labels, unseen, frozen, retrained) for label, run, frozen, retrained in runs]
    summary = {'kind': 'E2 Stage 0: frozen vs retrained at matched benign FPR; exploratory',
               'rules': {'documentation_correction_points': DOC_CORRECTION_POINTS,
                         'premise_change_points': PREMISE_CHANGE_POINTS, 'primary': list(PRIMARY),
                         'secondary_fpr': SECONDARY_FPR},
               'unseen_families': unseen, 'accept_e1_exposure': accept_e1_exposure,
               'runs': results, 'runtime_seconds': time.perf_counter() - started}
    (work / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    text = report(summary)
    (work / 'report.md').write_text(text)
    snapshots.finish(work, output, experiment='experiments.retraining_stage0',
                     configs={}, resolved={'runs': [[label, str(run), frozen, list(retrained)]
                                                    for label, run, frozen, retrained in runs]},
                     seeds={},
                     inputs={'dataset': {'path': data_path, 'sha256': groups.dataset_sha256},
                             'app_groups': {'path': app_groups_path, 'sha256': file_sha256(app_groups_path)}})
    print(text, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    v = sub.add_parser('verify', help='does a fresh run reproduce a recorded run exactly?')
    v.add_argument('reference')
    v.add_argument('new')
    v.add_argument('--limit', type=int, default=40, help='differences to print')
    a = sub.add_parser('analyze', help='frozen vs retrained at matched benign FPR')
    a.add_argument('--step1', action='append', default=[], metavar='LABEL=DIR',
                   help='a step-1 run (frozen arm keep, retrained arm full_retrain); repeatable')
    a.add_argument('--step2', action='append', default=[], metavar='LABEL=DIR',
                   help='a step-2 run (frozen keep__scheduled; retrained full_retrain__scheduled and '
                        'full_retrain__alarm); repeatable')
    a.add_argument('--output', required=True, help='new output directory')
    a.add_argument('--data', help='sorted dataset (default: from the first run\'s resolved config)')
    a.add_argument('--app-groups', help='app groups file (default: from the first run\'s resolved config)')
    a.add_argument('--accept-e1-exposure', action='store_true',
                   help='record that E1 was not preregistered before these outputs were opened')
    args = parser.parse_args()
    if args.command == 'verify':
        differences, notes = verify(args.reference, args.new)
        for note in notes:
            print(f'note: {note}')
        for line in differences[:args.limit]:
            print(f'DIFFERENT: {line}')
        if len(differences) > args.limit:
            print(f'... and {len(differences) - args.limit} more')
        print('REPRODUCED: per-batch results identical' if not differences
              else f'NOT REPRODUCED: {len(differences)} differences; stop and investigate')
        sys.exit(1 if differences else 0)
    runs = []
    for spec in args.step1:
        label, _, directory = spec.partition('=')
        runs.append((label, directory, 'keep', ('full_retrain',)))
    for spec in args.step2:
        label, _, directory = spec.partition('=')
        runs.append((label, directory, 'keep__scheduled', ('full_retrain__scheduled', 'full_retrain__alarm')))
    if not runs or any(not r[0] or not r[1] for r in runs):
        parser.error('give at least one --step1 or --step2 as LABEL=DIR')
    summary = analyze(runs, args.output, data_path=args.data, app_groups_path=args.app_groups,
                      accept_e1_exposure=args.accept_e1_exposure)
    bad = [r for r in summary['runs'] if r['problems']]
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
