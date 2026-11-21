"""Feature-set comparison: nine published flow features against the saved 57-feature Random Forest.

Question: at the same benign false-positive budget on validation, does a Random Forest on nine
published flow features catch more adware than the saved 57-feature forest? Exploratory: the replay
plan scored here has been examined before. Driven by configs/feature_set_comparison.yaml, whose `base`
(configs/drift_experiment.yaml) gives the frozen v3 inputs. The drift detector and update strategies
are not used.

1. Check the dataset hash, the v3 app groups and the saved forest's training-group signature and
   hyperparameters (unweighted, 100 trees, random_state 42).
2. Check the nine features against the feature allowlist and the forest's features (no column is ever
   dropped or substituted). Train a second forest on exactly the baseline's training rows, in the same
   order, with the same labels, hyperparameters and seed: only the feature columns differ. Optionally,
   refit the 57-feature forest the same way and check whether its scores are identical to the saved
   forest's; a difference is reported with the answer (the saved forest stays the baseline).
3. On v3 validation, without the captures whose package also occurs in training, choose each forest's
   threshold independently: highest adware recall with at most the budgeted share of benign flows
   flagged, under P(adware) > threshold (`pipeline.feature_sets.select_threshold`). Write the frozen
   thresholds to `thresholds.json` before any replay row is loaded.
4. Load v3 replay and the existing Step 1 plan (130,000 flows). Verify its provenance (dataset, app
   groups and model hashes), row order (saved capture IDs, and a rebuild with the unchanged plan code)
   and package membership. Score both forests on these identical rows.
5. Check that the saved forest at 0.20 reproduces the frozen keep baseline on the plan (stop otherwise),
   then report the three rows: 57 features at 0.20 (historical), 57 at its validation-selected cutoff,
   nine at its validation-selected cutoff. The primary comparison is the second against the third.

Detector-calibration, excluded and final-test captures are never read; the run refuses to start with
the final-test override (CSE542_ALLOW_FINAL_TEST=1) set.
"""
import argparse
import copy
import json
import os
import resource
import shlex
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import yaml
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

from pipeline import snapshots
from pipeline.app_groups import ALL_GROUPS, AppGroups, package_id
from pipeline.classifier import BaselineClassifier
from pipeline.experiment_config import get, load_config
from pipeline.feature_sets import (PUBLISHED_NINE, PUBLISHED_NINE_SOURCE, budget_fraction, flag, flow_metrics,
                                   select_threshold, verify_feature_set)
from pipeline.mixed_windows import WindowSettings
from pipeline.partitioning import FEATURE_COLUMNS
from pipeline.provenance import file_sha256
from pipeline.reserve import ALLOW_ENV
from pipeline.update_strategies import build_plan, clustered_difference, describe_forest, forest_probability, load_group

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / 'configs' / 'feature_set_comparison.yaml'
EXPERIMENT = 'experiments.feature_set_comparison'
MODELS = ('forest_57', 'forest_9')
ROWS = (
    ('historical', 'forest_57', '57-feature forest at 0.20 (historical context)'),
    ('forest_57_selected', 'forest_57', '57-feature forest at its validation-selected cutoff'),
    ('forest_9_selected', 'forest_9', 'Nine-feature forest at its validation-selected cutoff'),
)
BASELINE_EXPECTED = {'n_estimators': 100, 'random_state': 42, 'class_weight': None}
STEP1_KIND = 'update-strategy comparison, step 1'


class ProvenanceError(ValueError):
    """An input does not match what the experiment requires (dataset, groups, model, or replay plan)."""


class HistoricalBaselineMismatch(RuntimeError):
    """The saved forest at 0.20 does not reproduce the frozen keep baseline on the Step 1 plan."""


# ----- settings ------------------------------------------------------------------------

def load_settings(path=DEFAULT_CONFIG):
    """(config, base config), both checked."""
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError('configuration must be a mapping')
    required = {'base': str, 'features.names': list, 'features.source': str, 'features.source_commit': str,
                'threshold_selection.max_validation_benign_fpr': float, 'step1_run.directory': str,
                'step1_run.expected_batches': int, 'step1_run.expected_flows': int,
                'step1_run.expected_keep_confusion': list, 'checks.baseline_refit': bool,
                'comparison.material_benign_fpr_difference': float, 'comparison.bootstrap': int, 'fit.n_jobs': int}
    for name, kind in required.items():
        try:
            value = get(config, name)
        except KeyError:
            raise ValueError(f'missing setting: {name}') from None
        ok = (isinstance(value, (int, float)) and not isinstance(value, bool)) if kind is float else \
            (isinstance(value, kind) and not (kind is int and isinstance(value, bool)))
        if not ok:
            raise ValueError(f'{name} must be {kind.__name__}, got {value!r}')
    budget_fraction(get(config, 'threshold_selection.max_validation_benign_fpr'))
    keep = get(config, 'step1_run.expected_keep_confusion')
    if (len(keep) != 2 or any(len(r) != 2 for r in keep)
            or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for r in keep for v in r)):
        raise ValueError('step1_run.expected_keep_confusion must be [[TN, FP], [FN, TP]] counts')
    if not 0 < get(config, 'comparison.material_benign_fpr_difference') < 1:
        raise ValueError('comparison.material_benign_fpr_difference must be in (0, 1)')
    if get(config, 'comparison.bootstrap') < 1:
        raise ValueError('comparison.bootstrap must be positive')
    for name in config.get('placeholders', []):
        get(config, name)
    return config, load_config(config['base'])


# ----- models --------------------------------------------------------------------------

def _jsonable(value):
    try:
        json.dumps(value, allow_nan=False)
        return value
    except (TypeError, ValueError):
        return repr(value)


def describe_baseline(classifier):
    """Check the saved classifier is the unweighted 100-tree, seed-42 forest on the 57 allowlisted features."""
    model = classifier.model
    problems = []
    if type(model) is not RandomForestClassifier:
        problems.append(f'expected a RandomForestClassifier, got {type(model).__name__}')
    params = model.get_params(deep=False)
    for key, expected in BASELINE_EXPECTED.items():
        if params.get(key) != expected:
            problems.append(f'{key} is {params.get(key)!r}, expected {expected!r}')
    if tuple(classifier.feature_names) != tuple(FEATURE_COLUMNS):
        problems.append('feature names differ from pipeline.partitioning.FEATURE_COLUMNS')
    if len(getattr(model, 'estimators_', ())) != BASELINE_EXPECTED['n_estimators']:
        problems.append(f'{len(getattr(model, "estimators_", ()))} fitted trees')
    if problems:
        raise ProvenanceError('saved baseline forest: ' + '; '.join(problems))
    return {'estimator': f'{type(model).__module__}.{type(model).__qualname__}',
            'params': {k: _jsonable(v) for k, v in sorted(params.items())},
            'features': len(classifier.feature_names), 'training_rows': classifier.training_rows,
            'max_features_per_split': int(model.estimators_[0].max_features_),
            'app_partition_signature': classifier.app_partition_signature, **describe_forest(model)}


def fit_like(template, X, y, n_jobs):
    """A forest with exactly `template`'s hyperparameters (sklearn `clone`), fitted on (X, y).

    `n_jobs` changes only how many cores fit the trees: scikit-learn draws every tree's seed before
    fitting in parallel, so the fitted forest does not depend on it. Returns (forest, fit seconds)."""
    model = clone(template).set_params(n_jobs=n_jobs)
    X = np.ascontiguousarray(X, dtype=np.float32)
    started = time.perf_counter()
    model.fit(X, y)
    seconds = time.perf_counter() - started
    model.set_params(n_jobs=1)
    return model, seconds


def score(model, X, n_jobs=1):
    """P(adware) per row, bitwise identical to single-threaded `predict_proba` (`forest_probability`)."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    return forest_probability(model, X, n_jobs)[:, list(model.classes_).index(1)]


# ----- validation --------------------------------------------------------------------------

def validation_filter(validation, training_captures):
    """Mask of validation flows to keep, without captures whose package also occurs in training.

    Returns (mask, report); the report counts captures, packages and flows kept and removed per class."""
    training_packages = {package_id(c) for c in training_captures}
    captures = validation.capture.astype(str)
    unique, first = np.unique(captures, return_index=True)
    label = dict(zip(unique.tolist(), validation.y[first].tolist()))
    removed = sorted(c for c in unique.tolist() if package_id(c) in training_packages)
    mask = ~np.isin(captures, removed)
    report = {'shared_packages': sorted({package_id(c) for c in removed}), 'removed_captures': removed}
    for name, y in (('benign', 0), ('adware', 1)):
        kept_caps = [c for c in unique.tolist() if label[c] == y and c not in removed]
        gone_caps = [c for c in removed if label[c] == y]
        report[name] = {'captures_kept': len(kept_caps), 'captures_removed': len(gone_caps),
                        'packages_kept': len({package_id(c) for c in kept_caps}),
                        'packages_removed': len({package_id(c) for c in gone_caps}),
                        'flows_kept': int(((validation.y == y) & mask).sum()),
                        'flows_removed': int(((validation.y == y) & ~mask).sum())}
    if not report['benign']['flows_kept'] or not report['adware']['flows_kept']:
        raise ValueError('filtered validation must keep both benign and adware flows')
    return mask, report


def freeze_thresholds(labels, scores_by_model, max_benign_fpr, historical_threshold):
    """Each model's validation-selected threshold, chosen independently from validation labels and scores
    only, plus the historical threshold's validation counts. The result is frozen before replay."""
    frozen = {'max_validation_benign_fpr': str(budget_fraction(max_benign_fpr)), 'models': {}}
    for name in MODELS:
        scores = scores_by_model[name]
        chosen = select_threshold(labels, scores, max_benign_fpr)
        frozen['models'][name] = {'selected': chosen}
    historical = flow_metrics(labels, flag(scores_by_model['forest_57'], historical_threshold))
    frozen['models']['forest_57']['historical'] = {'threshold': float(historical_threshold), **historical}
    return frozen


def threshold_of(frozen, row):
    key, model = row[0], row[1]
    if key == 'historical':
        return frozen['models']['forest_57']['historical']['threshold']
    return frozen['models'][model]['selected']['threshold']


def validation_fpr_of(frozen, row):
    key, model = row[0], row[1]
    if key == 'historical':
        return frozen['models']['forest_57']['historical']['benign_fpr']
    return frozen['models'][model]['selected']['benign_fpr']


# ----- replay plan -------------------------------------------------------------------------

def verify_provenance(step1_summary, *, dataset_sha256, app_groups_sha256, model_sha256, expected_flows,
                      expected_batches):
    """The Step 1 run used this dataset, these app groups (package identity) and this saved forest."""
    problems = []
    if not str(step1_summary.get('kind', '')).startswith(STEP1_KIND):
        problems.append(f"summary kind is {step1_summary.get('kind')!r}, expected {STEP1_KIND!r}")
    prov = step1_summary.get('provenance', {})
    for key, expected in (('dataset_sha256', dataset_sha256), ('app_groups_sha256', app_groups_sha256),
                          ('model_sha256', model_sha256)):
        if prov.get(key) != expected:
            problems.append(f'{key} {str(prov.get(key))[:12]}… does not match {str(expected)[:12]}…')
    if prov.get('identity_unit') != 'package':
        problems.append(f"identity unit {prov.get('identity_unit')!r}, expected 'package' (v3)")
    plan = step1_summary.get('plan', {})
    if plan.get('flows') != expected_flows or plan.get('batches') != expected_batches:
        problems.append(f"plan has {plan.get('flows')} flows in {plan.get('batches')} batches, expected "
                        f'{expected_flows} in {expected_batches}')
    if problems:
        raise ProvenanceError('Step 1 run provenance: ' + '; '.join(problems))
    return {'code_version': prov.get('code_version'), 'app_groups': prov.get('app_groups'),
            'dataset_sha256': dataset_sha256, 'app_groups_sha256': app_groups_sha256, 'model_sha256': model_sha256}


def verify_plan_arrays(plan, replay, members, *, expected_flows, expected_batches):
    """Check the saved plan against the loaded v3 replay rows.

    `plan`: the arrays of `replay_plan.npz`; `members`: {group name: set of capture IDs} for every group.
    Checks the row count, batch boundaries, that no row repeats, that every saved capture ID equals the
    capture of its row in this replay (row order and membership), that every capture is a replay capture,
    and that no replay package occurs in any other group."""
    rows, offsets = np.asarray(plan['rows']), np.asarray(plan['offsets'])
    phases, captures = np.asarray(plan['phases']).astype(str), np.asarray(plan['captures']).astype(str)
    problems = []
    if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer):
        raise ProvenanceError('plan rows must be a 1-D integer array')
    if len(rows) != expected_flows:
        problems.append(f'{len(rows)} rows, expected {expected_flows}')
    if (len(offsets) != expected_batches + 1 or offsets[0] != 0 or offsets[-1] != len(rows)
            or (np.diff(offsets) <= 0).any()):
        problems.append(f'batch offsets do not describe {expected_batches} nonempty batches of the plan rows')
    if len(phases) != len(offsets) - 1:
        problems.append(f'{len(phases)} phases for {len(offsets) - 1} batches')
    if len(np.unique(rows)) != len(rows):
        problems.append('a row occurs more than once')
    if rows.min(initial=0) < 0 or rows.max(initial=-1) >= len(replay):
        raise ProvenanceError(f'plan rows fall outside the {len(replay):,} loaded replay rows; ' + '; '.join(problems))
    actual = replay.capture[rows].astype(str)
    if captures.shape != actual.shape or not np.array_equal(captures, actual):
        differ = int((captures != actual).sum()) if captures.shape == actual.shape else len(rows)
        problems.append(f'{differ} saved capture IDs differ from the captures of their rows in this replay '
                        '(row order or membership changed)')
    used = set(np.unique(actual).tolist())
    outside = sorted(used - set(members['replay']))
    if outside:
        problems.append(f'{len(outside)} plan captures are not v3 replay captures, e.g. {outside[0]}')
    for name in ALL_GROUPS:
        if name == 'replay':
            continue
        if used & set(members.get(name, ())):
            problems.append(f'plan contains {name} captures')
        shared = {package_id(c) for c in used} & {package_id(c) for c in members.get(name, ())}
        if shared:
            problems.append(f'{len(shared)} plan packages also occur in {name}, e.g. {sorted(shared)[0]}')
    if problems:
        raise ProvenanceError('Step 1 replay plan: ' + '; '.join(problems))
    y = replay.y[rows]
    return {'flows': int(len(rows)), 'batches': int(len(offsets) - 1), 'benign_flows': int((y == 0).sum()),
            'adware_flows': int((y == 1).sum()), 'captures': len(used),
            'packages': len({package_id(c) for c in used}),
            'batches_by_phase': {p: int((phases == p).sum()) for p in dict.fromkeys(phases.tolist())}}


def rebuild_step1_plan(resolved, replay, unseen_families):
    """Rebuild the plan from the Step 1 run's own resolved settings, with the plan code it used."""
    base1, update1 = resolved['base'], resolved['update']
    return build_plan(replay, WindowSettings.from_config(base1), update1['plan']['phases'],
                      unseen_families=sorted(unseen_families), shifted_benign_sets=update1['plan']['shifted_benign_sets'],
                      labels_per_batch=update1['labels']['per_batch'], delay=update1['labels']['delay_batches'],
                      seed=base1['seed'] + 6)


def check_rebuild(plan, rebuilt):
    """The saved plan's rows, batch boundaries and phases equal the rebuilt plan's."""
    rows = np.concatenate(rebuilt.batches)
    offsets = np.cumsum([0, *map(len, rebuilt.batches)])
    same = {'rows': bool(np.array_equal(np.asarray(plan['rows']), rows)),
            'offsets': bool(np.array_equal(np.asarray(plan['offsets']), offsets)),
            'phases': np.asarray(plan['phases']).astype(str).tolist() == list(rebuilt.phases)}
    if not all(same.values()):
        raise ProvenanceError(f'the saved Step 1 plan differs from its rebuild: {same}')
    return same


def per_batch_confusion(y, flagged, offsets):
    out = []
    for start, end in zip(offsets[:-1], offsets[1:]):
        out.append(flow_metrics(y[start:end], flagged[start:end])['confusion_matrix'])
    return out


def check_historical(per_batch, expected, step1_summary=None, step1_keep_batches=None):
    """Raise HistoricalBaselineMismatch unless the saved forest at 0.20 reproduces the frozen keep baseline:
    the expected total, Step 1's pooled keep result, and (when available) every batch of `batches_keep.json`."""
    total = np.sum(np.asarray(per_batch, dtype=np.int64), axis=0).tolist()
    problems = []
    if total != expected:
        problems.append(f'pooled {total} instead of the expected {expected}')
    step1_total = None
    if step1_summary is not None:
        step1_total = step1_summary['strategies']['keep']['overall']['confusion_matrix']
        if total != step1_total:
            problems.append(f"pooled {total} instead of Step 1's keep {step1_total}")
    differing = None
    if step1_keep_batches is not None:
        saved = [row['confusion_matrix'] for row in step1_keep_batches]
        if len(saved) != len(per_batch):
            problems.append(f'{len(per_batch)} batches against {len(saved)} in batches_keep.json')
        else:
            differing = [i for i, (a, b) in enumerate(zip(per_batch, saved)) if a != b]
            if differing:
                problems.append(f'{len(differing)} batches differ from batches_keep.json, first batch {differing[0]}')
    if problems:
        raise HistoricalBaselineMismatch('the saved 57-feature forest at 0.20 does not reproduce the frozen keep '
                                         'baseline on the Step 1 plan: ' + '; '.join(problems) +
                                         '. Investigate before interpreting the comparison.')
    return {'expected': expected, 'reproduced': total, 'step1_keep': step1_total,
            'batches_compared': None if step1_keep_batches is None else len(per_batch),
            'batches_identical': None if differing is None else not differing}


# ----- evaluation --------------------------------------------------------------------------

def evaluate_row(scores, threshold, replay, rows, phases, unseen_families):
    """Metrics of one model at one threshold on the plan rows (strict rule P > threshold)."""
    y, family, capture = replay.y[rows], replay.family[rows].astype(str), replay.capture[rows].astype(str)
    flagged = flag(scores, threshold)
    out = {'threshold': float(threshold), **flow_metrics(y, flagged)}
    adware = y == 1
    unseen = adware & np.isin(family, sorted(unseen_families))
    for name, mask in (('known', adware & ~unseen), ('unseen', unseen)):
        caught, total = int(flagged[mask].sum()), int(mask.sum())
        out[f'{name}_adware_flows'], out[f'{name}_adware_caught'] = total, caught
        out[f'recall_{name}'] = caught / total if total else None
    out['unseen_captures'] = []
    for cap in sorted(set(capture[unseen].tolist())):
        mask = unseen & (capture == cap)
        out['unseen_captures'].append({'capture': cap, 'package': package_id(cap),
                                       'family': str(family[mask][0]), 'flows': int(mask.sum()),
                                       'caught': int(flagged[mask].sum()),
                                       'recall': float(flagged[mask].mean())})
    out['by_phase'] = {p: flow_metrics(y[phases == p], flagged[phases == p]) for p in dict.fromkeys(phases.tolist())}
    return out


def identity_totals(identity, y, flagged, mask):
    """{identity: [tn, fp, fn, tp]} over the rows in `mask` (the layout `clustered_difference` uses)."""
    identity, y, flagged = identity[mask].astype(str), y[mask], flagged[mask]
    keys, inverse = np.unique(identity, return_inverse=True)
    columns = [~flagged & (y == 0), flagged & (y == 0), ~flagged & (y == 1), flagged & (y == 1)]
    counts = np.stack([np.bincount(inverse, weights=c, minlength=len(keys)) for c in columns], axis=1)
    totals = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for key, row in zip(keys.tolist(), counts.astype(np.int64)):
        totals[key] = row
    return totals


def compare_rows(reference_scores, reference_threshold, scores, threshold, replay, rows, unseen_families,
                 *, n_boot, seed):
    """Differences (model minus reference) on the same flows, with CIs that resample packages."""
    y, family, identity = replay.y[rows], replay.family[rows].astype(str), replay.identity[rows]
    ref, mine = flag(reference_scores, reference_threshold), flag(scores, threshold)
    unseen = (y == 1) & np.isin(family, sorted(unseen_families))
    everything = np.ones(len(y), dtype=bool)
    rng = np.random.default_rng(seed)
    out = {}
    for name, mask, metric in (('recall', everything, 'recall'), ('recall_known', ~unseen, 'recall'),
                               ('recall_unseen', unseen, 'recall'), ('benign_fpr', everything, 'benign_flag_rate')):
        out[name] = clustered_difference(identity_totals(identity, y, mine, mask),
                                         identity_totals(identity, y, ref, mask), metric, rng, n_boot)
    return out


def tradeoff_verdict(row_57, row_9, material):
    """Which forest caught more adware, and whether that came with materially more benign flags."""
    d_caught = row_9['adware_caught'] - row_57['adware_caught']
    d_benign = row_9['benign_flagged'] - row_57['benign_flagged']
    d_fpr = row_9['benign_fpr'] - row_57['benign_fpr']
    base = {'adware_caught_difference': d_caught, 'benign_flagged_difference': d_benign,
            'benign_fpr_difference': d_fpr, 'material_benign_fpr_difference': material}
    if d_caught == 0:
        return {**base, 'kind': 'same_adware', 'more_adware': None,
                'text': 'Both forests caught the same number of adware flows.'}
    more, less = ('nine-feature', '57-feature') if d_caught > 0 else ('57-feature', 'nine-feature')
    extra_fpr = d_fpr if d_caught > 0 else -d_fpr
    extra_benign = d_benign if d_caught > 0 else -d_benign
    if extra_fpr >= material:
        kind = 'tradeoff'
        text = (f'Tradeoff: the {more} forest caught {abs(d_caught):,} more adware flows but flagged '
                f'{extra_benign:,} more benign flows ({extra_fpr * 100:+.1f} points of benign false-positive rate).')
    elif extra_benign <= 0:
        kind = 'more_adware_no_more_benign'
        text = (f'The {more} forest caught {abs(d_caught):,} more adware flows and flagged {abs(extra_benign):,} '
                f'fewer benign flows than the {less} forest.')
    else:
        kind = 'more_adware_slightly_more_benign'
        text = (f'The {more} forest caught {abs(d_caught):,} more adware flows and flagged {extra_benign:,} more '
                f'benign flows ({extra_fpr * 100:+.2f} points, below the {material * 100:.1f}-point margin).')
    return {**base, 'kind': kind, 'more_adware': more, 'text': text}


# ----- the experiment ----------------------------------------------------------------------

def refit_baseline_check(template, train_X, train_y, val_X, val_scores, n_jobs):
    """Refit the 57-feature forest the way the nine-feature forest is fitted; compare with the saved one."""
    model, seconds = fit_like(template, train_X, train_y, n_jobs)
    refit_scores = score(model, val_X, n_jobs)
    result = {'identical_validation_scores': bool(np.array_equal(refit_scores, val_scores)),
              'max_abs_score_difference': float(np.max(np.abs(refit_scores - val_scores))),
              'same_tree_and_node_counts': describe_forest(model) == describe_forest(template),
              'timing': {'fit_seconds': seconds}}
    del model
    return result


def experiment_core(*, train_X, train_y, validation, validation_mask, baseline_model, nine_index, max_benign_fpr,
                    historical_threshold, load_replay, unseen_families, n_jobs=1, on_frozen=None,
                    refit_check=False, material=0.01, n_boot=2000, seed=42):
    """Fit, select and freeze thresholds on validation, then (only then) load and score the replay.

    `load_replay()` returns (replay GroupData, plan rows, batch offsets, phase of each plan row); it is
    called after `on_frozen(frozen thresholds, validation scores)`. Nothing from the replay reaches the
    threshold selection."""
    nine_index = list(nine_index)
    if nine_index != sorted(set(nine_index)):
        raise ValueError("the nine-feature columns must keep the baseline's column order without repeats")
    val_X, val_y = validation.X[validation_mask], validation.y[validation_mask]
    val_scores = {'forest_57': score(baseline_model, val_X, n_jobs)}
    refit = None
    if refit_check:
        print('Refitting the 57-feature forest on the same rows (check)', flush=True)
        refit = refit_baseline_check(baseline_model, train_X, train_y, val_X, val_scores['forest_57'], n_jobs)
    print(f'Fitting the nine-feature forest on {len(train_y):,} training rows', flush=True)
    nine_model, fit_seconds = fit_like(baseline_model, train_X[:, nine_index], train_y, n_jobs)
    val_scores['forest_9'] = score(nine_model, val_X[:, nine_index], n_jobs)
    frozen = freeze_thresholds(val_y, val_scores, max_benign_fpr, historical_threshold)
    snapshot_of_frozen = copy.deepcopy(frozen)
    if on_frozen is not None:
        on_frozen(frozen, {**val_scores, 'labels': val_y})
    # ----- replay: thresholds are frozen from here on -----
    replay, rows, offsets, phases = load_replay()
    X = replay.X[rows]
    replay_scores = {'forest_57': score(baseline_model, X, n_jobs), 'forest_9': score(nine_model, X[:, nine_index], n_jobs)}
    del X
    results = {}
    for row in ROWS:
        results[row[0]] = evaluate_row(replay_scores[row[1]], threshold_of(frozen, row), replay, rows, phases,
                                       unseen_families)
        results[row[0]]['validation_benign_fpr'] = validation_fpr_of(frozen, row)
    comparison = compare_rows(replay_scores['forest_57'], threshold_of(frozen, ROWS[1]), replay_scores['forest_9'],
                              threshold_of(frozen, ROWS[2]), replay, rows, unseen_families, n_boot=n_boot, seed=seed)
    if frozen != snapshot_of_frozen:
        raise RuntimeError('frozen thresholds changed during the replay evaluation')
    y = replay.y[rows]
    historical_batches = per_batch_confusion(y, flag(replay_scores['forest_57'], historical_threshold), offsets)
    return {'frozen': frozen, 'validation_scores': val_scores, 'validation_labels': val_y,
            'replay_scores': replay_scores, 'rows': rows, 'offsets': offsets, 'results': results,
            'comparison': comparison,
            'verdict': tradeoff_verdict(results['forest_57_selected'], results['forest_9_selected'], material),
            'historical_batches': historical_batches, 'refit_check': refit,
            'forest_9': {**describe_forest(nine_model), 'timing': {'fit_seconds': fit_seconds},
                         'max_features_per_split': int(nine_model.estimators_[0].max_features_)}}


def peak_rss_bytes():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024))


def _phases_per_row(plan):
    offsets = np.asarray(plan['offsets'])
    return np.repeat(np.asarray(plan['phases']).astype(str), np.diff(offsets))


def run(config_path, output):
    if os.environ.get(ALLOW_ENV) == '1':
        raise SystemExit(f'{ALLOW_ENV}=1 is set; this experiment never uses the final-test override. Unset it.')
    started = time.perf_counter()
    config, base = load_settings(config_path)
    data_path, model_path, groups_path = (base['inputs'][k] for k in ('data', 'model', 'app_groups'))
    step1_dir = Path(config['step1_run']['directory'])
    for path in (data_path, model_path, groups_path, step1_dir / 'replay_plan.npz', step1_dir / 'summary.json',
                 step1_dir / 'resolved_config.yaml', step1_dir / 'batches_keep.json'):
        if not Path(path).exists():
            raise FileNotFoundError(f'required input {path} is missing')
    historical_threshold = base['classifier']['decision_threshold']
    if historical_threshold != 0.2:
        raise ValueError(f'base decision threshold is {historical_threshold}, expected the historical 0.20')
    output = Path(output)
    work = snapshots.begin(output)          # renamed to `output` once the run is complete
    (work / 'config.yaml').write_text(Path(config_path).read_text())
    (work / 'base_config.yaml').write_text(Path(config['base']).read_text())
    resolved = {'base': base, 'feature_set_comparison': config}
    (work / 'resolved_config.yaml').write_text(yaml.safe_dump(resolved, sort_keys=False))

    groups = AppGroups.load(groups_path)
    if groups.identity_unit != 'package':
        raise ProvenanceError(f'{groups_path} uses {groups.identity_unit} identity; v3 package groups are required')
    print('Checking the dataset hash', flush=True)
    groups.check_dataset(data_path)
    model_sha256, groups_sha256 = file_sha256(model_path), file_sha256(groups_path)
    classifier = BaselineClassifier.load(model_path)
    groups.check_model(classifier)              # trained on this dataset and these training captures
    baseline = describe_baseline(classifier)
    names = config['features']['names']
    if config['features']['source'] != PUBLISHED_NINE_SOURCE['url'] or tuple(names) != PUBLISHED_NINE:
        raise ValueError('features.names and features.source must be the published nine-feature list '
                         '(pipeline.feature_sets.PUBLISHED_NINE), in that order')
    nine_index = verify_feature_set(names, model_features=classifier.feature_names, expected_count=9)
    feature_names = classifier.feature_names
    baseline_model = classifier.model
    del classifier

    print('Loading v3 training and validation flows', flush=True)
    train = load_group(groups, data_path, 'training', feature_names)
    if len(train) != baseline['training_rows'] or set(train.capture.tolist()) != set(groups.training):
        raise ProvenanceError(f'loaded {len(train):,} training rows from {len(set(train.capture.tolist()))} captures; '
                              f"the saved forest was trained on {baseline['training_rows']:,} rows of "
                              f'{len(groups.training)} captures')
    validation = load_group(groups, data_path, 'validation', feature_names)
    validation_mask, validation_report = validation_filter(validation, groups.training)
    unseen = sorted(groups.unseen_families)
    members = {name: set(groups.group(name)) for name in ALL_GROUPS}
    checks = {}

    def on_frozen(frozen, val_scores):
        (work / 'thresholds.json').write_text(json.dumps(frozen, indent=2) + '\n')
        np.savez_compressed(work / 'validation_scores.npz', labels=val_scores['labels'],
                            captures=validation.capture[validation_mask].astype(str),
                            forest_57=val_scores['forest_57'], forest_9=val_scores['forest_9'])
        checks['thresholds_sha256_at_freeze'] = file_sha256(work / 'thresholds.json')
        for name in MODELS:
            chosen = frozen['models'][name]['selected']
            print(f"  {name}: threshold {chosen['threshold']:.6g}, validation benign FPR {chosen['benign_fpr']:.4f}, "
                  f"recall {chosen['recall']:.4f} (frozen before replay)", flush=True)

    def load_replay():
        print('Loading v3 replay and the Step 1 plan', flush=True)
        replay = load_group(groups, data_path, 'replay', feature_names)
        step1_summary = json.loads((step1_dir / 'summary.json').read_text())
        checks['step1_provenance'] = verify_provenance(
            step1_summary, dataset_sha256=groups.dataset_sha256, app_groups_sha256=groups_sha256,
            model_sha256=model_sha256, expected_flows=config['step1_run']['expected_flows'],
            expected_batches=config['step1_run']['expected_batches'])
        with np.load(step1_dir / 'replay_plan.npz', allow_pickle=False) as stored:
            plan = {key: stored[key] for key in ('rows', 'offsets', 'phases', 'captures')}
        checks['plan'] = verify_plan_arrays(plan, replay, members, expected_flows=config['step1_run']['expected_flows'],
                                            expected_batches=config['step1_run']['expected_batches'])
        resolved1 = yaml.safe_load((step1_dir / 'resolved_config.yaml').read_text())
        if resolved1['base']['inputs'] != base['inputs'] or resolved1['base']['classifier'] != base['classifier']:
            raise ProvenanceError("the Step 1 run's inputs or classifier settings differ from this base config")
        checks['plan_rebuild'] = check_rebuild(plan, rebuild_step1_plan(resolved1, replay, unseen))
        checks['step1_summary'] = step1_summary
        checks['step1_keep_batches'] = json.loads((step1_dir / 'batches_keep.json').read_text())
        return replay, plan['rows'], np.asarray(plan['offsets']), _phases_per_row(plan)

    core = experiment_core(train_X=train.X, train_y=train.y, validation=validation, validation_mask=validation_mask,
                           baseline_model=baseline_model, nine_index=nine_index,
                           max_benign_fpr=config['threshold_selection']['max_validation_benign_fpr'],
                           historical_threshold=historical_threshold, load_replay=load_replay, unseen_families=unseen,
                           n_jobs=config['fit']['n_jobs'], on_frozen=on_frozen,
                           refit_check=config['checks']['baseline_refit'],
                           material=config['comparison']['material_benign_fpr_difference'],
                           n_boot=config['comparison']['bootstrap'], seed=base['seed'])
    if file_sha256(work / 'thresholds.json') != checks['thresholds_sha256_at_freeze']:
        raise RuntimeError('thresholds.json changed after it was frozen')
    # Stop here, before any result is written, if the historical model does not reproduce the keep baseline.
    historical = check_historical(core['historical_batches'], config['step1_run']['expected_keep_confusion'],
                                  checks['step1_summary'], checks['step1_keep_batches'])
    np.savez_compressed(work / 'predictions.npz', rows=core['rows'], offsets=core['offsets'],
                        forest_57=core['replay_scores']['forest_57'], forest_9=core['replay_scores']['forest_9'])
    command = (f'python3 -m {EXPERIMENT} --config {shlex.quote(str(config_path))} '
               f'--output {shlex.quote(str(output))}')
    summary = {
        'kind': 'feature-set comparison (57 vs nine published features, same validation FP budget); exploratory',
        'question': 'At a 10% validation false-positive budget, which forest catches more adware on the Step 1 replay?',
        'placeholders': config.get('placeholders', []),
        'features': {'forest_57': list(feature_names), 'forest_9': list(names),
                     'forest_9_source': PUBLISHED_NINE_SOURCE, 'forest_9_columns': nine_index},
        'baseline': baseline,
        'forest_9': {**core['forest_9'], 'params': baseline['params'],
                     'same_as_baseline': ['training rows and order', 'labels', 'hyperparameters (sklearn clone)',
                                          'random_state'],
                     'fit_setup_reproduces_saved_forest': (None if core['refit_check'] is None else
                                                           core['refit_check']['identical_validation_scores'])},
        'training': {'rows': int(len(train)), 'captures': len(groups.training),
                     'adware_rows': int(train.y.sum()), 'benign_rows': int((train.y == 0).sum())},
        'validation': {**validation_report, 'flows_total': int(len(validation))},
        'thresholds': core['frozen'],
        'replay': {'step1_run': str(step1_dir), 'plan': checks['plan'], 'unseen_families': unseen},
        'results': core['results'],
        'comparison_forest_9_minus_forest_57_selected': core['comparison'],
        'verdict': core['verdict'],
        'checks': {'historical_keep_baseline': historical, 'step1_provenance': checks['step1_provenance'],
                   'plan_rebuild': checks['plan_rebuild'], 'baseline_refit': core['refit_check'],
                   'thresholds_frozen_before_replay': True,
                   'thresholds_sha256': checks['thresholds_sha256_at_freeze'],
                   'final_test_override': False,
                   'groups_read': ['training', 'validation', 'replay']},
        'provenance': {'dataset_sha256': groups.dataset_sha256, 'app_groups_sha256': groups_sha256,
                       'model_sha256': model_sha256, 'step1_plan_sha256': file_sha256(step1_dir / 'replay_plan.npz'),
                       'step1_summary_sha256': file_sha256(step1_dir / 'summary.json'),
                       'rerun_command': command},
        'runtime_seconds': time.perf_counter() - started, 'peak_rss_bytes': peak_rss_bytes(),
        'limitations': [
            'Exploratory: the Step 1 replay has been examined in earlier work.',
            'One app split, one training run per feature set (seed 42), one replay plan; one unseen family (2 captures).',
            'Validation contains adware from few known families; thresholds are chosen on flows, not apps.',
            'The nine features are those chosen in a public implementation, not necessarily the feature set behind '
            "the CICAndMal2017 paper's reported results.",
            "max_features='sqrt' is the same setting for both forests but resolves to a different number of "
            'features per split (see max_features_per_split).',
            'CIs resample packages within this one plan; with fewer than 10 packages (Selfmite) per-package values '
            'are reported instead.'],
    }
    (work / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    text = report(summary)
    (work / 'report.md').write_text(text)
    snapshots.finish(work, output, experiment=EXPERIMENT, configs={'config': config_path, 'base': config['base']},
                     resolved=resolved, seeds={'forest_random_state': baseline['params']['random_state'],
                                               'bootstrap': base['seed']},
                     inputs={'dataset': {'path': data_path, 'sha256': groups.dataset_sha256},
                             'app_groups': {'path': groups_path, 'sha256': groups_sha256},
                             'model': {'path': model_path, 'sha256': model_sha256},
                             'step1_plan': {'path': str(step1_dir / 'replay_plan.npz'),
                                            'sha256': summary['provenance']['step1_plan_sha256']},
                             'step1_summary': {'path': str(step1_dir / 'summary.json'),
                                               'sha256': summary['provenance']['step1_summary_sha256']}})
    print(text, flush=True)
    return summary


# ----- report --------------------------------------------------------------------------

def _pct(value, digits=1):
    return '–' if value is None else f'{value * 100:.{digits}f}%'


def _diff(entry):
    if not entry:
        return '–'
    value = f"{entry['difference'] * 100:+.1f} pts"
    if entry['ci'] is not None:
        return f"{value} [{entry['ci'][0] * 100:+.1f}, {entry['ci'][1] * 100:+.1f}]"
    return value + ' (per package: ' + ', '.join(f'{v * 100:+.1f}' for v in entry['per_app'].values()) + ')'


def answer(summary):
    """The plain-language answer to the question."""
    r57, r9 = summary['results']['forest_57_selected'], summary['results']['forest_9_selected']
    budget = float(Fraction(summary['thresholds']['max_validation_benign_fpr']))
    verdict = summary['verdict']
    if verdict['more_adware'] is None:
        lead = 'Both forests caught the same number of adware flows on replay'
    else:
        lead = f"The {verdict['more_adware']} forest caught more adware on replay"
    refit = summary['checks'].get('baseline_refit')
    caveat = ('' if refit is None or refit['identical_validation_scores'] else
              ' CAUTION: refitting the 57-feature forest on the same rows did not reproduce the saved forest, so the '
              'difference may partly come from the fitting setup (e.g. library version), not only the features.')
    return (f"At a {budget * 100:.0f}% validation false-positive budget: {lead} "
            f"({r9['adware_caught']:,} of {r9['adware_flows']:,} adware flows for the nine-feature forest, "
            f"{r57['adware_caught']:,} for the 57-feature forest). The 57-feature forest flagged "
            f"{r57['benign_flagged']:,} of {r57['benign_flows']:,} benign flows ({_pct(r57['benign_fpr'])}); the "
            f"nine-feature forest flagged {r9['benign_flagged']:,} ({_pct(r9['benign_fpr'])}). {verdict['text']} "
            'Exploratory: this replay has been examined before.' + caveat)


def report(summary):
    results = summary['results']
    unseen_caps = results['historical']['unseen_captures']
    cap_heads = ' | '.join(f"{c['family']} capture {c['package'][:12]}: caught / flows" for c in unseen_caps)
    unseen_name = '/'.join(summary['replay']['unseen_families']) or 'unseen'
    head = (f'| Model | Threshold | Validation benign FPR | Replay benign FPR (flagged / benign) | Precision | F1 | '
            f'Recall, adware-labelled captures | Recall, known families | Recall, {unseen_name} | {cap_heads} |')
    lines = ['# Feature-set comparison (exploratory)', '', answer(summary), '',
             'Primary comparison: row 2 against row 3. Row 1 is historical context. Thresholds were chosen on '
             'validation and frozen before any replay row was loaded; neither was adjusted on replay.', '',
             head, '|' + ' --- |' * (9 + len(unseen_caps))]
    for key, _, label in ROWS:
        r = results[key]
        caps = ' | '.join(f"{c['caught']:,} / {c['flows']:,} ({_pct(c['recall'])})" for c in r['unseen_captures'])
        lines.append(f"| {label} | {r['threshold']:.6g} | {_pct(r['validation_benign_fpr'], 2)} | "
                     f"{_pct(r['benign_fpr'])} ({r['benign_flagged']:,} / {r['benign_flows']:,}) | {_pct(r['precision'])} | "
                     f"{_pct(r['f1'])} | {_pct(r['recall'])} ({r['adware_caught']:,} / {r['adware_flows']:,}) | "
                     f"{_pct(r['recall_known'])} | {_pct(r['recall_unseen'])} | {caps} |")
    c = summary['comparison_forest_9_minus_forest_57_selected']
    lines += ['', 'Nine-feature minus 57-feature forest (both at validation-selected cutoffs), same flows; '
              '95% CI resampling packages, or per-package values with fewer than 10 packages:', '',
              f"- recall {_diff(c['recall'])}; known families {_diff(c['recall_known'])}; "
              f"{unseen_name} {_diff(c['recall_unseen'])}",
              f"- benign false-positive rate {_diff(c['benign_fpr'])}", '']
    v = summary['validation']
    lines += ['Validation used for thresholds (v3 validation without captures whose package occurs in training): '
              f"benign {v['benign']['packages_kept']} packages / {v['benign']['flows_kept']:,} flows, adware "
              f"{v['adware']['packages_kept']} packages / {v['adware']['flows_kept']:,} flows; removed "
              f"{len(v['removed_captures'])} capture(s) ({v['benign']['flows_removed'] + v['adware']['flows_removed']:,} "
              f"flows) of {len(v['shared_packages'])} package(s) shared with training.", '']
    checks = summary['checks']
    refit = checks['baseline_refit']
    refit_text = ('not run' if refit is None else
                  'identical validation scores' if refit['identical_validation_scores'] else
                  f"CAUTION: scores differ (max {refit['max_abs_score_difference']:.3g}); the saved and refitted "
                  '57-feature forests are not identical, so the comparison may include a library or setup difference')
    lines += ['Checks:', '',
              f"- historical forest at 0.20 reproduces the frozen keep baseline: {checks['historical_keep_baseline']['reproduced']}"
              f" (batches identical to Step 1: {checks['historical_keep_baseline']['batches_identical']})",
              '- Step 1 plan: provenance hashes match; saved capture IDs match row order; rebuild identical: '
              f"{all(checks['plan_rebuild'].values())}",
              f'- 57-feature forest refitted on the same rows: {refit_text}',
              f"- features per split (max_features='sqrt'): 57-feature {summary['baseline']['max_features_per_split']}, "
              f"nine-feature {summary['forest_9']['max_features_per_split']}", '',
              f"Rerun: `{summary['provenance']['rerun_command']}` (choose a new output directory).", '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default='configs/feature_set_comparison.yaml')
    parser.add_argument('--output', help='new output directory')
    parser.add_argument('--report-from', metavar='DIR', help="print the report of an earlier run's summary.json")
    args = parser.parse_args()
    if args.report_from:
        print(report(json.loads((Path(args.report_from) / 'summary.json').read_text())), end='')
        return
    if not args.output:
        parser.error('--output is required (or use --report-from)')
    run(args.config, args.output)


if __name__ == '__main__':
    main()
