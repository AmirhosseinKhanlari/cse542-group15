"""Tests for the feature-set comparison (pipeline/feature_sets.py, experiments/feature_set_comparison.py).

All synthetic: no real data, saved model or Step 1 run is needed.
"""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier

from experiments import feature_set_comparison as fsc
from experiments.update_comparison import save_plan
from pipeline.classifier import BaselineClassifier
from pipeline.feature_sets import (NO_FLAGS_THRESHOLD, PUBLISHED_NINE, FeatureSetError, candidate_thresholds, flag,
                                   flow_metrics, select_threshold, verify_feature_set)
from pipeline.interfaces import Batch
from pipeline.mixed_windows import WindowSettings
from pipeline.partitioning import FEATURE_COLUMNS
from pipeline.update_strategies import GroupData, build_plan

NINE_INDEX = [FEATURE_COLUMNS.index(name) for name in PUBLISHED_NINE]


def make_group(rng, spec, n_features=len(FEATURE_COLUMNS)):
    """spec: list of (captures, flows per capture, label, family, benign collection, signal shift)."""
    parts = []
    for captures, flows, label, family, collection, shift in spec:
        n = captures * flows
        names = [f'06_01_2017-{family.lower()}-{collection.lower() or "x"}-pkg{family}{collection}{i}'
                 for i in range(captures)]
        X = rng.normal(0.0, 1.0, size=(n, n_features)).astype(np.float32)
        X[:, NINE_INDEX[0]] += shift                 # signal on a nine-feature column
        X[:, 2] += shift * 0.8                       # and on a column only the 57-feature forest has
        parts.append((X, np.full(n, label, np.int8), np.full(n, family, object),
                      np.repeat(names, flows).astype(object), np.full(n, collection, object)))
    X, y, family, capture, collection = (np.concatenate([p[i] for p in parts]) for i in range(5))
    identity = np.array([c.rsplit('-', 1)[-1] for c in capture], dtype=object)
    return GroupData(np.ascontiguousarray(X), y, family, capture, identity, collection, np.zeros(len(y), bool))


def replay_with_labels(replay, y):
    out = copy.copy(replay)
    out.y = y
    return out


class FeatureSetTest(unittest.TestCase):
    # ----- feature list ------------------------------------------------------------

    def test_published_nine_are_allowlisted_in_model_order(self):
        self.assertEqual(len(PUBLISHED_NINE), 9)
        index = verify_feature_set(PUBLISHED_NINE, model_features=FEATURE_COLUMNS, expected_count=9)
        self.assertEqual(index, NINE_INDEX)
        self.assertEqual(index, sorted(index))       # the subset keeps the baseline's column order

    def test_mismatches_fail_without_substitution(self):
        cases = {
            'renamed': [*PUBLISHED_NINE[:8], 'min_seg_size_fwd'],
            'wrong case': [*PUBLISHED_NINE[:8], 'Min_seg_size_forward'],
            'extra space': [*PUBLISHED_NINE[:8], 'min_seg_size_forward '],
            'repeated': [*PUBLISHED_NINE[:8], PUBLISHED_NINE[0]],
            'eight': list(PUBLISHED_NINE[:8]),
        }
        for label, names in cases.items():
            with self.subTest(label), self.assertRaises(FeatureSetError) as raised:
                verify_feature_set(names, expected_count=9)
            if label in ('renamed', 'wrong case', 'extra space'):
                self.assertIn('not substituted', str(raised.exception))
        model_features = [name for name in FEATURE_COLUMNS if name != 'Flow IAT Max']
        with self.assertRaisesRegex(FeatureSetError, "model's features"):
            verify_feature_set(PUBLISHED_NINE, model_features=model_features)

    # ----- threshold rule ----------------------------------------------------------

    def test_strict_rule_and_tied_scores(self):
        # 10 benign flows: 8 at 0.1, 2 at 0.5; adware: 3 tied with benign at 0.5, 2 at 0.9.
        labels = np.array([0] * 10 + [1] * 5)
        scores = np.array([0.1] * 8 + [0.5] * 2 + [0.5] * 3 + [0.9] * 2)
        chosen = select_threshold(labels, scores, 0.10)
        # Flagging the 0.5 group would flag 2 of 10 benign (20%), and a tie cannot be split, so the
        # threshold stays at 0.5: flows exactly at 0.5 are not flagged.
        self.assertEqual(chosen['threshold'], 0.5)
        self.assertEqual((chosen['tp'], chosen['fp']), (2, 0))
        self.assertEqual(chosen['next_higher_validation_score'], 0.9)
        self.assertFalse(flag(np.array([0.5]), 0.5)[0])
        self.assertTrue(flag(np.array([0.5000001]), 0.5)[0])
        # With a 20% budget the 0.5 group fits: threshold 0.1 flags it (P > 0.1).
        wider = select_threshold(labels, scores, 0.20)
        self.assertEqual((wider['threshold'], wider['tp'], wider['fp']), (0.1, 5, 2))

    def test_budget_boundary_is_exact(self):
        # 0.7 * 10 is 7.000000000000001 in floating point; the exact budget allows exactly 7 of 10.
        labels = np.array([0] * 10 + [1])
        scores = np.array([0.9] * 7 + [0.1] * 3 + [0.95])
        self.assertEqual(select_threshold(labels, scores, 0.7)['fp'], 0)        # 0.9 is enough for the adware
        scores = np.array([0.9] * 7 + [0.1] * 3 + [0.5])
        chosen = select_threshold(labels, scores, 0.7)
        self.assertEqual((chosen['threshold'], chosen['tp'], chosen['fp']), (0.1, 1, 7))
        self.assertEqual(select_threshold(labels, scores, 0.69)['tp'], 0)

    def test_no_flags_option_and_tie_breaks(self):
        # Every adware flow is tied with more benign flows than the budget allows: flag nothing.
        labels = np.array([0] * 10 + [1] * 5)
        scores = np.array([0.9] * 5 + [0.1] * 5 + [0.9] * 5)
        chosen = select_threshold(labels, scores, 0.10)
        self.assertTrue(chosen['no_flags'])
        self.assertEqual(chosen['threshold'], NO_FLAGS_THRESHOLD)    # 0.9 also flags nothing; higher wins
        # Equal recall: the lower false-positive rate wins over a lower threshold.
        labels = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
        scores = np.array([0.3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.8, 0.8])
        chosen = select_threshold(labels, scores, 0.10)
        self.assertEqual((chosen['threshold'], chosen['tp'], chosen['fp']), (0.3, 2, 0))
        self.assertIn(0.0, candidate_thresholds(scores))

    def test_matches_brute_force(self):
        rng = np.random.default_rng(3)
        for trial in range(40):
            n = int(rng.integers(5, 60))
            labels = rng.integers(0, 2, size=n)
            labels[:2] = [0, 1]
            scores = np.round(rng.random(n), int(rng.integers(1, 3)))      # coarse grid: many ties
            budget = float(rng.choice([0.0, 0.05, 0.1, 0.25, 0.5]))
            chosen = select_threshold(labels, scores, budget)
            best = None
            for t in sorted(set(np.concatenate([[0.0, 1.0], scores, np.linspace(0, 1, 201)]))):
                pred = scores > t
                fp, tp = int((pred & (labels == 0)).sum()), int((pred & (labels == 1)).sum())
                if fp > budget * (labels == 0).sum() + 1e-12:
                    continue
                key = (tp, -fp)
                if best is None or key > best[0]:
                    best = (key, t)
            self.assertEqual((chosen['tp'], -chosen['fp']), best[0], f'trial {trial}')
            pred = scores > chosen['threshold']
            self.assertEqual(chosen['tp'], int((pred & (labels == 1)).sum()))

    def test_long_decimal_budget_does_not_overflow(self):
        # A budget like 1/3 as a float has denominator 10**16; the cap must still be exact.
        rng = np.random.default_rng(0)
        labels = np.r_[np.zeros(20000, int), np.ones(2000, int)]
        scores = np.r_[rng.random(20000), rng.random(2000)]
        budget = 0.3333333333333333
        chosen = select_threshold(labels, scores, budget)
        self.assertLessEqual(chosen['fp'], int(budget * 20000))
        self.assertLess(chosen['candidates_within_budget'], chosen['candidates_evaluated'])

    def test_rejects_invalid_scores(self):
        with self.assertRaises(ValueError):
            select_threshold([0, 1], [0.2, 1.2], 0.1)
        with self.assertRaises(ValueError):
            select_threshold([0, 0], [0.2, 0.3], 0.1)                  # needs both classes
        with self.assertRaises(ValueError):
            select_threshold([0, 1], [0.2, 0.3], 1.5)


class ExperimentCoreTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.train = make_group(rng, [(30, 60, 0, 'Benign', 'Old', 0.0), (12, 60, 1, 'Alpha', '', 1.5)])
        self.validation = make_group(rng, [(12, 40, 0, 'Benign', 'Old', 0.0), (5, 40, 1, 'Alpha', '', 1.5)])
        self.replay = make_group(rng, [(20, 50, 0, 'Benign', 'Old', 0.0), (6, 50, 0, 'Benign', 'New', 0.3),
                                       (8, 50, 1, 'Alpha', '', 1.5), (2, 60, 1, 'Selfmite', '', 1.0)])
        self.model = RandomForestClassifier(n_estimators=12, random_state=42).fit(self.train.X, self.train.y)
        self.rows = np.random.default_rng(1).permutation(len(self.replay))[:1000]
        self.offsets = np.arange(0, 1001, 100)
        self.phases = np.repeat(['normal'] * 5 + ['shift'] * 5, 100)

    def core(self, replay, events=None):
        events = events if events is not None else []

        def load_replay():
            events.append('replay loaded')
            return replay, self.rows, self.offsets, self.phases

        mask = np.ones(len(self.validation), bool)
        return fsc.experiment_core(train_X=self.train.X, train_y=self.train.y, validation=self.validation,
                                   validation_mask=mask, baseline_model=self.model, nine_index=NINE_INDEX,
                                   max_benign_fpr=0.10, historical_threshold=0.2, load_replay=load_replay,
                                   unseen_families=['Selfmite'], n_jobs=1, n_boot=50,
                                   on_frozen=lambda frozen, scores: events.append('frozen'))

    def test_thresholds_frozen_before_replay_and_independent_of_replay_labels(self):
        events = []
        first = self.core(self.replay, events)
        self.assertEqual(events, ['frozen', 'replay loaded'])
        flipped = replay_with_labels(self.replay, (1 - self.replay.y).astype(np.int8))
        second = self.core(flipped)
        self.assertEqual(json.dumps(first['frozen'], sort_keys=True), json.dumps(second['frozen'], sort_keys=True))
        for row in fsc.ROWS:
            self.assertEqual(first['results'][row[0]]['threshold'], second['results'][row[0]]['threshold'])
        self.assertNotEqual(first['results']['forest_9_selected']['confusion_matrix'],
                            second['results']['forest_9_selected']['confusion_matrix'])
        # Replay scores do not depend on labels either: only the metrics changed.
        for name in fsc.MODELS:
            np.testing.assert_array_equal(first['replay_scores'][name], second['replay_scores'][name])

    def test_rows_respect_budget_and_strict_rule(self):
        out = self.core(self.replay)
        for name in fsc.MODELS:
            chosen = out['frozen']['models'][name]['selected']
            self.assertLessEqual(chosen['fp'], 0.10 * chosen['benign_flows'])
            scores = out['validation_scores'][name]
            self.assertEqual(chosen['fp'], int(((scores > chosen['threshold']) & (out['validation_labels'] == 0)).sum()))
        self.assertEqual(out['results']['historical']['threshold'], 0.2)
        nine = out['results']['forest_9_selected']
        y = self.replay.y[self.rows]
        flagged = out['replay_scores']['forest_9'] > nine['threshold']
        self.assertEqual(nine['confusion_matrix'], flow_metrics(y, flagged)['confusion_matrix'])
        self.assertEqual(sum(c['flows'] for c in nine['unseen_captures']), nine['unseen_adware_flows'])
        self.assertEqual(len(nine['unseen_captures']), 2)
        self.assertEqual(nine['known_adware_flows'] + nine['unseen_adware_flows'], nine['adware_flows'])
        self.assertEqual(np.sum(out['historical_batches'], axis=0).tolist(),
                         out['results']['historical']['confusion_matrix'])
        self.assertEqual(out['forest_9']['max_features_per_split'], 3)          # sqrt(9)

    def test_nine_feature_forest_changes_only_the_columns(self):
        out = self.core(self.replay)
        same, _ = fsc.fit_like(self.model, self.train.X[:, NINE_INDEX], self.train.y, n_jobs=2)
        np.testing.assert_array_equal(fsc.score(same, self.replay.X[self.rows][:, NINE_INDEX]),
                                      out['replay_scores']['forest_9'])
        params = {k: v for k, v in same.get_params().items() if k != 'n_jobs'}
        self.assertEqual(params, {k: v for k, v in self.model.get_params().items() if k != 'n_jobs'})
        # Refitting the 57-feature forest the same way reproduces it exactly.
        check = fsc.refit_baseline_check(self.model, self.train.X, self.train.y, self.validation.X,
                                         fsc.score(self.model, self.validation.X), n_jobs=2)
        self.assertTrue(check['identical_validation_scores'])

    def test_unordered_feature_columns_are_rejected(self):
        with self.assertRaises(ValueError):
            fsc.experiment_core(train_X=self.train.X, train_y=self.train.y, validation=self.validation,
                                validation_mask=np.ones(len(self.validation), bool), baseline_model=self.model,
                                nine_index=list(reversed(NINE_INDEX)), max_benign_fpr=0.1, historical_threshold=0.2,
                                load_replay=None, unseen_families=['Selfmite'])

    def test_report_renders(self):
        out = self.core(self.replay)
        validation = {'benign': {'packages_kept': 1, 'flows_kept': 2, 'flows_removed': 0},
                      'adware': {'packages_kept': 1, 'flows_kept': 2, 'flows_removed': 0},
                      'removed_captures': [], 'shared_packages': []}
        summary = {'results': out['results'], 'thresholds': out['frozen'], 'verdict': out['verdict'],
                   'comparison_forest_9_minus_forest_57_selected': out['comparison'], 'validation': validation,
                   'replay': {'unseen_families': ['Selfmite']},
                   'checks': {'historical_keep_baseline': {'reproduced': [[1, 2], [3, 4]], 'batches_identical': True},
                              'plan_rebuild': {'rows': True}, 'baseline_refit': None},
                   'baseline': {'max_features_per_split': 7}, 'forest_9': out['forest_9'],
                   'provenance': {'rerun_command': 'python3 -m experiments.feature_set_comparison --output x'}}
        text = fsc.report(summary)
        self.assertIn('At a 10% validation false-positive budget', text)
        data_rows = [line for line in text.splitlines()
                     if line.startswith('| ') and not line.startswith(('| Model', '| ---'))]
        self.assertEqual(len(data_rows), 3)
        self.assertIn('0.20 (historical context)', data_rows[0])
        json.dumps(out['comparison'])                                           # plain JSON
        self.assertNotIn('CAUTION', fsc.answer(summary))
        summary['checks']['baseline_refit'] = {'identical_validation_scores': False, 'max_abs_score_difference': 0.01}
        self.assertIn('CAUTION', fsc.answer(summary))                          # in the answer, not only the checks


class ValidationFilterTest(unittest.TestCase):
    def test_removes_validation_captures_whose_package_is_in_training(self):
        rng = np.random.default_rng(0)
        validation = make_group(rng, [(3, 10, 0, 'Benign', 'Old', 0.0), (2, 5, 1, 'Alpha', '', 1.0)])
        shared = sorted(set(validation.capture[validation.y == 0].tolist()))[0]   # a benign capture
        training = ['07_05_2017-be-2016-' + shared.rsplit('-', 1)[-1], '07_05_2017-be-2016-other']
        mask, report = fsc.validation_filter(validation, training)
        self.assertEqual(report['removed_captures'], [shared])
        self.assertEqual(report['benign']['captures_removed'], 1)
        self.assertEqual(report['benign']['flows_removed'], 10)
        self.assertEqual(report['benign']['flows_kept'], 20)
        self.assertEqual(report['adware']['flows_kept'], 10)
        self.assertFalse(mask[validation.capture == shared].any())
        self.assertEqual(int(mask.sum()), 30)


class PlanChecksTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.replay = make_group(rng, [(30, 60, 0, 'Benign', 'Old', 0.0), (10, 60, 0, 'Benign', 'New', 0.0),
                                       (10, 60, 1, 'Alpha', '', 1.0), (2, 200, 1, 'Selfmite', '', 1.0)])
        self.settings = WindowSettings(size=100, piece_flows=10, share_min=0.1, share_max=0.3,
                                       decision_threshold=0.2, confidence=0.8)
        self.phases = [{'name': 'normal', 'batches': 4, 'unseen_fraction': 0.0, 'benign_shift_fraction': 0.0},
                       {'name': 'selfmite', 'batches': 3, 'unseen_fraction': 1.0, 'benign_shift_fraction': 0.0},
                       {'name': 'benign_shift', 'batches': 3, 'unseen_fraction': 0.0, 'benign_shift_fraction': 1.0}]
        self.resolved = {'base': {'seed': 36, 'windows': {'size': 100, 'app_piece_flows': 10,
                                                          'adware_share': {'min': 0.1, 'max': 0.3}},
                                  'classifier': {'decision_threshold': 0.2},
                                  'detector': {'uncertainty_confidence': 0.8}},
                         'update': {'plan': {'phases': self.phases, 'shifted_benign_sets': ['New']},
                                    'labels': {'per_batch': 5, 'delay_batches': 2}}}
        plan = fsc.rebuild_step1_plan(self.resolved, self.replay, ['Selfmite'])
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / 'replay_plan.npz'
        save_plan(plan, self.replay, path)                     # the Step 1 writer
        with np.load(path, allow_pickle=False) as stored:
            self.plan = {key: stored[key] for key in ('rows', 'offsets', 'phases', 'captures')}
        self.members = {'replay': set(self.replay.capture.tolist()), 'training': {'06_01_2017-be-x-pkgTrain'},
                        'validation': set(), 'detector_calibration': set(), 'final_test': set(), 'excluded': set()}

    def tearDown(self):
        self.tmp.cleanup()

    def verify(self, plan=None, members=None, flows=1000):
        return fsc.verify_plan_arrays(plan or self.plan, self.replay, members or self.members,
                                      expected_flows=flows, expected_batches=10)

    def test_saved_plan_passes_and_rebuilds(self):
        info = self.verify()
        self.assertEqual(info['flows'], 1000)
        self.assertEqual(info['batches_by_phase'], {'normal': 4, 'selfmite': 3, 'benign_shift': 3})
        self.assertTrue(all(fsc.check_rebuild(self.plan, fsc.rebuild_step1_plan(self.resolved, self.replay,
                                                                                 ['Selfmite'])).values()))
        other = copy.deepcopy(self.resolved)
        other['base']['seed'] = 37
        with self.assertRaises(fsc.ProvenanceError):
            fsc.check_rebuild(self.plan, fsc.rebuild_step1_plan(other, self.replay, ['Selfmite']))

    def test_tampered_plans_fail(self):
        swapped = dict(self.plan, rows=self.plan['rows'].copy())
        swapped['rows'][[0, 1]] = swapped['rows'][[1, 0]]
        if self.replay.capture[swapped['rows'][0]] == self.replay.capture[swapped['rows'][1]]:
            swapped['rows'][[0, 500]] = swapped['rows'][[500, 0]]
        repeated = dict(self.plan, rows=self.plan['rows'].copy())
        repeated['rows'][1] = repeated['rows'][0]
        cases = {'row order': swapped, 'repeated row': repeated}
        for label, plan in cases.items():
            with self.subTest(label), self.assertRaises(fsc.ProvenanceError):
                self.verify(plan)
        with self.assertRaises(fsc.ProvenanceError):
            self.verify(flows=999)
        used = self.replay.capture[self.plan['rows'][0]]
        for group in ('detector_calibration', 'final_test', 'excluded'):
            members = {**self.members, 'replay': self.members['replay'] - {used}, group: {used}}
            with self.subTest(group), self.assertRaises(fsc.ProvenanceError):
                self.verify(members=members)
        shared_package = {**self.members, 'training': {'07_07_2017-be-x-' + used.rsplit('-', 1)[-1]}}
        with self.assertRaisesRegex(fsc.ProvenanceError, 'packages also occur in training'):
            self.verify(members=shared_package)

    def test_provenance(self):
        summary = {'kind': 'update-strategy comparison, step 1 (scheduled updates); exploratory',
                   'provenance': {'dataset_sha256': 'd' * 64, 'app_groups_sha256': 'g' * 64, 'model_sha256': 'm' * 64,
                                  'identity_unit': 'package', 'code_version': {'commit': 'c'}},
                   'plan': {'flows': 1000, 'batches': 10}}
        expected = dict(dataset_sha256='d' * 64, app_groups_sha256='g' * 64, model_sha256='m' * 64,
                        expected_flows=1000, expected_batches=10)
        fsc.verify_provenance(summary, **expected)
        for key, value in (('dataset_sha256', 'x' * 64), ('model_sha256', 'x' * 64), ('identity_unit', 'capture')):
            bad = copy.deepcopy(summary)
            bad['provenance'][key] = value
            with self.subTest(key), self.assertRaises(fsc.ProvenanceError):
                fsc.verify_provenance(bad, **expected)

    def test_historical_baseline_check(self):
        per_batch = [[[50, 30], [5, 15]], [[60, 20], [10, 10]]]
        expected = [[110, 50], [15, 25]]
        summary = {'strategies': {'keep': {'overall': {'confusion_matrix': expected}}}}
        keep = [{'confusion_matrix': b} for b in per_batch]
        result = fsc.check_historical(per_batch, expected, summary, keep)
        self.assertTrue(result['batches_identical'])
        with self.assertRaises(fsc.HistoricalBaselineMismatch):
            fsc.check_historical(per_batch, [[110, 50], [16, 24]], summary, keep)
        # Same totals but different batches still fail.
        moved = [{'confusion_matrix': [[51, 29], [5, 15]]}, {'confusion_matrix': [[59, 21], [10, 10]]}]
        with self.assertRaises(fsc.HistoricalBaselineMismatch):
            fsc.check_historical(per_batch, expected, summary, moved)


class BaselineAndSettingsTest(unittest.TestCase):
    def fitted(self, **params):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(120, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
        y = pd.Series(np.r_[np.zeros(80, int), np.ones(40, int)])
        classifier = BaselineClassifier(random_state=42, n_estimators=100)
        classifier.model.set_params(**params)
        classifier.fit_batches([Batch(0, X, y)], len(y))
        classifier.app_partition_signature = {'dataset_sha256': 'd', 'training_apps_sha256': 't'}
        return classifier

    def test_describe_baseline(self):
        info = fsc.describe_baseline(self.fitted())
        self.assertEqual((info['trees'], info['features'], info['max_features_per_split']), (100, 57, 7))
        with self.assertRaisesRegex(fsc.ProvenanceError, 'class_weight'):
            fsc.describe_baseline(self.fitted(class_weight='balanced'))

    def test_settings_file(self):
        config, base = fsc.load_settings('configs/feature_set_comparison.yaml')
        self.assertEqual(tuple(config['features']['names']), PUBLISHED_NINE)
        self.assertEqual(config['threshold_selection']['max_validation_benign_fpr'], 0.10)
        self.assertEqual(config['step1_run']['expected_keep_confusion'], [[67039, 40078], [7059, 15824]])
        self.assertEqual(base['inputs']['app_groups'], 'splits/app_groups_v3.json')
        self.assertEqual(base['classifier']['decision_threshold'], 0.2)

    def test_refuses_final_test_override_and_missing_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'out'
            with patch.dict(os.environ, {'CSE542_ALLOW_FINAL_TEST': '1'}), self.assertRaises(SystemExit):
                fsc.run('configs/feature_set_comparison.yaml', output)
            config = yaml.safe_load(Path('configs/feature_set_comparison.yaml').read_text())
            config['step1_run']['directory'] = str(Path(tmp) / 'no_such_step1_run')
            path = Path(tmp) / 'config.yaml'
            path.write_text(yaml.safe_dump(config))
            with patch.dict(os.environ, {'CSE542_ALLOW_FINAL_TEST': ''}), self.assertRaises(FileNotFoundError):
                fsc.run(path, output)
            self.assertFalse(output.exists())

    def test_verdicts(self):
        def row(caught, flagged, benign=1000):
            return {'adware_caught': caught, 'benign_flagged': flagged, 'benign_fpr': flagged / benign}
        self.assertEqual(fsc.tradeoff_verdict(row(100, 100), row(120, 150), 0.01)['kind'], 'tradeoff')
        self.assertEqual(fsc.tradeoff_verdict(row(100, 100), row(120, 90), 0.01)['kind'], 'more_adware_no_more_benign')
        self.assertEqual(fsc.tradeoff_verdict(row(100, 100), row(120, 105), 0.01)['kind'],
                         'more_adware_slightly_more_benign')
        self.assertEqual(fsc.tradeoff_verdict(row(130, 160), row(120, 100), 0.01)['more_adware'], '57-feature')
        self.assertEqual(fsc.tradeoff_verdict(row(130, 160), row(120, 100), 0.01)['kind'], 'tradeoff')
        self.assertEqual(fsc.tradeoff_verdict(row(100, 100), row(100, 50), 0.01)['kind'], 'same_adware')


if __name__ == '__main__':
    unittest.main()
