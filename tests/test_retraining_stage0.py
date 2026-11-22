"""Tests for E2 Stage 0 (experiments/retraining_stage0.py): exact reproduction check and matched-FPR read-off."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from experiments.retraining_stage0 import (analyze_run, auc, compare_batch_rows, decision_flags, load_replay_labels,
                                           load_run, operating_point, rate_at, roc_curve_strict, verify)
from experiments.update_comparison import save_plan
from pipeline.mixed_windows import WindowSettings
from pipeline.update_strategies import GroupData, build_plan, make_strategy, run_strategy

PHASES = [{'name': 'normal', 'batches': 6, 'unseen_fraction': 0.0, 'benign_shift_fraction': 0.0},
          {'name': 'selfmite', 'batches': 6, 'unseen_fraction': 1.0, 'benign_shift_fraction': 0.0},
          {'name': 'benign_shift', 'batches': 6, 'unseen_fraction': 0.0, 'benign_shift_fraction': 1.0}]


def group(rng, spec):
    """spec: list of (apps, flows per app, mean, label, family, collection)."""
    parts = []
    for apps, flows, mean, label, family, collection in spec:
        n = apps * flows
        capture = np.repeat([f'{family}{collection}-{i}' for i in range(apps)], flows).astype(object)
        parts.append((rng.normal(mean, 1.0, size=(n, 3)).astype(np.float32), np.full(n, label, np.int8),
                      np.full(n, family, object), capture, np.full(n, collection, object)))
    X, y, family, capture, collection = (np.concatenate([p[i] for p in parts]) for i in range(5))
    return GroupData(X, y, family, capture, capture.copy(), collection, np.zeros(len(y), bool))


class OperatingPointTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        # Forest-like scores: many ties on a 0.01 grid.
        self.pos = np.round(np.clip(rng.normal(0.45, 0.2, 800), 0, 1), 2)
        self.neg = np.round(np.clip(rng.normal(0.2, 0.15, 3000), 0, 1), 2)

    def test_reproduces_a_fixed_threshold_at_its_own_fpr(self):
        for threshold in (0.1, 0.2, 0.35, 0.5):
            fpr = np.mean(self.neg > threshold)
            point = operating_point(self.pos, self.neg, fpr)
            self.assertAlmostEqual(point['recall'], np.mean(self.pos > threshold), places=12)
            self.assertEqual(point['weight'], 0.0)

    def test_interpolated_point_hits_the_target_fpr_exactly(self):
        for target in np.linspace(0.013, 0.97, 25):
            point = operating_point(self.pos, self.neg, target)
            self.assertAlmostEqual(rate_at(point, self.neg, np.ones(len(self.neg), bool)), target, places=12)
            self.assertAlmostEqual(rate_at(point, self.pos, np.ones(len(self.pos), bool)), point['recall'],
                                   places=12)
            self.assertLessEqual(point['low'], point['high'])

    def test_recall_is_non_decreasing_in_the_fpr_budget(self):
        recalls = [operating_point(self.pos, self.neg, t)['recall'] for t in np.linspace(0, 1, 101)]
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip(recalls, recalls[1:])))
        self.assertEqual(recalls[-1], 1.0)

    def test_matches_a_brute_force_interpolation(self):
        thresholds = np.concatenate([[-np.inf], np.unique(np.concatenate([self.pos, self.neg]))])
        fpr = np.array([np.mean(self.neg > t) for t in thresholds])
        tpr = np.array([np.mean(self.pos > t) for t in thresholds])
        t2, f2, r2 = roc_curve_strict(self.pos, self.neg)
        np.testing.assert_array_equal(t2, thresholds)
        np.testing.assert_allclose(f2, fpr)
        np.testing.assert_allclose(r2, tpr)
        for target in (0.05, 0.1, 0.123, 0.34, 0.5):
            # np.interp needs increasing x: reverse the curve.
            expected = np.interp(target, fpr[::-1], tpr[::-1])
            if target in set(fpr):
                expected = tpr[fpr == target].max()
            self.assertAlmostEqual(operating_point(self.pos, self.neg, target)['recall'], expected, places=12)

    def test_auc_with_ties(self):
        self.assertEqual(auc([1, 1], [0, 0]), 1.0)
        self.assertEqual(auc([0.5], [0.5]), 0.5)
        self.assertAlmostEqual(auc([0.2, 0.8], [0.5]), 0.5)

    def test_rejects_empty_classes(self):
        with self.assertRaises(ValueError):
            operating_point([], [0.1], 0.1)


class Fixture:
    """A small replay, a plan, and keep / full-retrain runs written in the experiments' formats."""

    def __init__(self):
        rng = np.random.default_rng(0)
        self.replay = group(rng, [(30, 100, 0.0, 0, 'Benign', 'Benign2015'), (20, 100, 0.0, 0, 'Benign', 'Benign2017'),
                                  (20, 100, 2.0, 1, 'Alpha', ''), (10, 100, 1.0, 1, 'Selfmite', '')])
        self.replay.X[self.replay.benign_set == 'Benign2017', 0] += 1.0
        self.train = group(rng, [(30, 100, 0.0, 0, 'Benign', 'Benign2015'), (10, 100, 2.0, 1, 'Alpha', '')])
        settings = WindowSettings(size=200, piece_flows=20, share_min=0.1, share_max=0.3,
                                  decision_threshold=0.5, confidence=0.8)
        self.plan = build_plan(self.replay, settings, PHASES, unseen_families=['Selfmite'],
                               shifted_benign_sets=['Benign2017'], labels_per_batch=30, delay=2, seed=1)
        model = RandomForestClassifier(n_estimators=8, max_depth=6, random_state=0).fit(self.train.X, self.train.y)
        self.arms = {}
        for name in ('keep', 'full_retrain'):
            strategy = make_strategy(name, model, new_trees=3, n_jobs=1)
            probabilities = []
            rows, log, _ = run_strategy(strategy, self.plan, self.replay, self.train.X, self.train.y, threshold=0.5,
                                        interval=3, probabilities=probabilities)
            self.arms[name] = (rows, log, np.concatenate(probabilities))
        self.labels = {'y': self.replay.y, 'family': self.replay.family, 'capture': self.replay.capture,
                       'benign_set': self.replay.benign_set}

    def write_step1(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True)
        save_plan(self.plan, self.replay, directory / 'replay_plan.npz')
        np.savez_compressed(directory / 'predictions.npz', rows=np.concatenate(self.plan.batches),
                            **{name: arm[2] for name, arm in self.arms.items()})
        for name, (rows, _, _) in self.arms.items():
            (directory / f'batches_{name}.json').write_text(json.dumps(rows))
        summary = {'strategies': {name: {'updates': log} for name, (_, log, _) in self.arms.items()}}
        (directory / 'summary.json').write_text(json.dumps(summary))
        return directory

    def write_step2(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True)
        save_plan(self.plan, self.replay, directory / 'replay_plan.npz')
        keys = {'keep': ['scheduled', 'alarm'], 'full_retrain': ['scheduled', 'alarm']}
        probabilities, runs = {}, {}
        for name, policies in keys.items():
            rows, log, p = self.arms[name]
            runs[name] = {}
            for policy in policies:
                probabilities[f'{name}__{policy}'] = p
                runs[name][policy] = {'updates': log}
                (directory / f'batches_{name}_{policy}.json').write_text(json.dumps(rows))
        np.savez_compressed(directory / 'predictions.npz', rows=np.concatenate(self.plan.batches), **probabilities)
        (directory / 'summary.json').write_text(json.dumps({'runs': runs}))
        return directory


class VerifyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = Fixture()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.reference = self.fixture.write_step1(self.tmp / 'reference')
        self.new = self.fixture.write_step1(self.tmp / 'new')

    def edit(self, name, change):
        path = self.new / name
        rows = json.loads(path.read_text())
        change(rows)
        path.write_text(json.dumps(rows))

    def test_identical_runs_reproduce(self):
        differences, notes = verify(self.reference, self.new)
        self.assertEqual(differences, [])
        self.assertTrue(any('2 batch files' in n for n in notes))

    def test_a_changed_confusion_matrix_is_reported(self):
        def change(rows):
            rows[5]['confusion_matrix'][0][0] += 1
        self.edit('batches_full_retrain.json', change)
        differences, _ = verify(self.reference, self.new)
        self.assertEqual(len(differences), 1)
        self.assertIn('batch 5: confusion_matrix differs', differences[0])

    def test_per_app_counts_threshold_and_alarm_are_compared(self):
        def change(rows):
            app = next(iter(rows[0]['by_app']))
            rows[0]['by_app'][app][0] += 1
            rows[1]['threshold'] = 0.25
        self.edit('batches_keep.json', change)
        differences, _ = verify(self.reference, self.new)
        self.assertTrue(any('batch 0: by_app differs' in d for d in differences))
        self.assertTrue(any('batch 1: threshold differs' in d for d in differences))
        ref = [{'batch': 0, 'detector': {'alarm': True}}]
        self.assertEqual(compare_batch_rows(ref, [{'batch': 0, 'detector': {'alarm': True}}], 'x'), [])
        self.assertEqual(len(compare_batch_rows(ref, [{'batch': 0, 'detector': {'alarm': False}}], 'x')), 1)

    def test_missing_files_and_plan_changes_are_reported(self):
        (self.new / 'batches_keep.json').unlink()
        with np.load(self.new / 'replay_plan.npz') as plan:
            arrays = {k: plan[k] for k in plan.files}
        arrays['labelled'] = arrays['labelled'][::-1].copy()
        np.savez_compressed(self.new / 'replay_plan.npz', **arrays)
        differences, _ = verify(self.reference, self.new)
        self.assertIn('batches_keep.json: missing in the new run', differences)
        self.assertIn('replay_plan.npz: labelled differs', differences)

    def test_a_directory_without_batch_files_fails(self):
        differences, _ = verify(self.tmp, self.new)
        self.assertEqual(len(differences), 1)


class AnalyzeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = Fixture()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_step1_run_is_consistent_and_compared(self):
        run = self.fixture.write_step1(self.tmp / 'step1')
        result = analyze_run('s1', run, self.fixture.labels, ['Selfmite'])
        self.assertEqual(result['problems'], [])
        comparison = result['comparisons']['full_retrain']
        self.assertEqual(set(comparison), {'normal', 'selfmite', 'benign_shift'})
        entry = comparison['selfmite']['with_phase_labels']
        self.assertIsNotNone(entry)
        target = entry['targets']['unseen']
        # The frozen forest's ROC read-off at its own realized FPR is its fixed-threshold recall.
        self.assertTrue(target['matched_fpr']['frozen_matches_its_fixed_recall'])
        self.assertAlmostEqual(target['fixed']['difference'],
                               target['fixed']['arm_recall'] - target['fixed']['frozen_recall'])
        selfmite = set(self.fixture.replay.capture[self.fixture.replay.family == 'Selfmite'])
        self.assertTrue(target['per_capture'])
        self.assertLessEqual(set(target['per_capture']), selfmite)
        self.assertNotIn('per_capture', entry['targets']['all_adware'])     # known families stay pooled
        flags = result['flags']['full_retrain']
        self.assertTrue(flags['evaluated'])
        self.assertAlmostEqual(flags['gap'], flags['matched_difference'] - flags['fixed_difference'])

    def test_fixed_threshold_figures_equal_the_batch_files(self):
        run = self.fixture.write_step1(self.tmp / 'step1')
        result = analyze_run('s1', run, self.fixture.labels, ['Selfmite'])
        rows, _, _ = self.fixture.arms['full_retrain']
        entry = result['comparisons']['full_retrain']['selfmite']['all']
        batches = range(entry['batches'][0], entry['batches'][1] + 1)
        tp = sum(rows[b]['confusion_matrix'][1][1] for b in batches)
        fn = sum(rows[b]['confusion_matrix'][1][0] for b in batches)
        self.assertAlmostEqual(entry['targets']['all_adware']['fixed']['arm_recall'], tp / (tp + fn))

    def test_step2_run_format(self):
        run = self.fixture.write_step2(self.tmp / 'step2')
        result = analyze_run('s2', run, self.fixture.labels, ['Selfmite'], frozen='keep__scheduled',
                             retrained=('full_retrain__scheduled', 'full_retrain__alarm'))
        self.assertEqual(result['problems'], [])
        self.assertEqual(set(result['flags']), {'full_retrain__scheduled', 'full_retrain__alarm'})

    def test_misaligned_probabilities_are_caught(self):
        run = self.fixture.write_step1(self.tmp / 'step1')
        with np.load(run / 'predictions.npz') as p:
            arrays = {k: p[k] for k in p.files}
        arrays['full_retrain'] = np.roll(arrays['full_retrain'], 7)
        np.savez_compressed(run / 'predictions.npz', **arrays)
        result = analyze_run('s1', run, self.fixture.labels, ['Selfmite'])
        self.assertTrue(result['problems'])
        self.assertNotIn('comparisons', result)

    def test_labels_from_a_different_dataset_are_caught(self):
        run = self.fixture.write_step1(self.tmp / 'step1')
        labels = copy.deepcopy(self.fixture.labels)
        labels['capture'] = labels['capture'][::-1].copy()
        result = analyze_run('s1', run, labels, ['Selfmite'])
        self.assertTrue(any('captures differ' in p for p in result['problems']))

    def test_runs_without_saved_probabilities_are_refused(self):
        run = self.fixture.write_step1(self.tmp / 'old')
        (run / 'predictions.npz').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'predictions.npz'):
            load_run(run)

    def test_decision_rules(self):
        def comparison(fixed, matched):
            return {'selfmite': {'with_phase_labels': {'batches': [80, 89], 'targets': {'unseen': {
                'flows': 100, 'fixed': {'difference': fixed}, 'matched_fpr': {'difference': matched}}}}}}
        self.assertEqual(decision_flags(comparison(0.0, 0.01))['documentation_correction'], False)
        self.assertEqual(decision_flags(comparison(0.0, 0.02))['documentation_correction'], True)
        self.assertEqual(decision_flags(comparison(0.03, 0.0))['documentation_correction'], True)
        self.assertEqual(decision_flags(comparison(0.0, 0.029))['premise_changed'], False)
        self.assertEqual(decision_flags(comparison(0.0, 0.03))['premise_changed'], True)
        self.assertFalse(decision_flags({'selfmite': {'with_phase_labels': None}})['evaluated'])

    def test_only_the_replay_group_is_read(self):
        import pandas as pd

        class Batch:
            labels = pd.Series([0, 1])
            metadata = pd.DataFrame({'family': ['Benign', 'Selfmite'], 'app_id': ['a', 'b'],
                                     'benign_set': ['Benign2015', '']})

        class Groups:
            requested = []

            def batches(self, data, name, batch_size):
                self.requested.append(name)
                return [Batch()]

        groups = Groups()
        labels = load_replay_labels(groups, 'unused.parquet')
        self.assertEqual(groups.requested, ['replay'])
        np.testing.assert_array_equal(labels['y'], [0, 1])


if __name__ == '__main__':
    unittest.main()
