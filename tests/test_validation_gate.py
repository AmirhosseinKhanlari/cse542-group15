"""Tests for the validation gate (pipeline/validation_gate.py): decisions, package split, gated replay."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from pipeline.mixed_windows import WindowSettings
from pipeline.update_strategies import GroupData, build_plan, make_strategy, run_strategy
from pipeline.validation_gate import (ACCEPT_FPR, ACCEPT_RECALL, GateCriteria, GatedRetrain, evaluate,
                                      evaluation_mask, validation_packages)

LOOSE = GateCriteria(min_adware_flows=20, min_benign_flows=50, min_adware_packages=2, min_benign_packages=3,
                     n_boot=300)


def population(rng, n_packages=20, flows=50, adware_share=0.3):
    """Labels and packages: each package is all adware or all benign, like a capture."""
    groups = np.repeat([f'pkg{i}' for i in range(n_packages)], flows)
    adware_packages = rng.choice(n_packages, int(n_packages * adware_share), replace=False)
    y = np.isin(np.repeat(np.arange(n_packages), flows), adware_packages).astype(np.int8)
    return y, groups


def scores(rng, y, recall, fpr):
    """Scores whose flags at 0.5 hit roughly the given recall and benign FPR."""
    flag = np.where(y == 1, rng.random(len(y)) < recall, rng.random(len(y)) < fpr)
    return np.where(flag, rng.uniform(0.6, 1.0, len(y)), rng.uniform(0.0, 0.4, len(y)))


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.y, self.groups = population(self.rng)
        self.deployed = scores(self.rng, self.y, 0.60, 0.30)

    def decide(self, candidate, criteria=LOOSE):
        return evaluate(candidate, self.deployed, self.y, self.groups, 0.5, criteria)

    def test_beneficial_recall_gain_is_accepted(self):
        d = self.decide(scores(np.random.default_rng(1), self.y, 0.85, 0.28))
        self.assertTrue(d['accepted'], d['reason'])
        self.assertEqual(d['reason'], ACCEPT_RECALL)
        self.assertGreater(d['recall_difference'], 0.1)
        self.assertIn('bootstrap', d)

    def test_beneficial_fpr_reduction_is_accepted(self):
        candidate = self.deployed.copy()
        benign_flagged = np.flatnonzero((self.y == 0) & (self.deployed > 0.5))
        candidate[benign_flagged[: len(benign_flagged) // 2]] = 0.1      # halve the false positives, same recall
        d = self.decide(candidate)
        self.assertTrue(d['accepted'], d['reason'])
        self.assertEqual(d['reason'], ACCEPT_FPR)
        self.assertEqual(d['recall_difference'], 0.0)

    def test_recall_gain_with_unacceptable_fpr_rise_is_a_regression(self):
        d = self.decide(scores(np.random.default_rng(2), self.y, 0.90, 0.50))
        self.assertFalse(d['accepted'])
        self.assertEqual(d['reason'], 'rejected: regression')

    def test_harmful_candidate_is_rejected(self):
        d = self.decide(scores(np.random.default_rng(3), self.y, 0.30, 0.30))
        self.assertFalse(d['accepted'])
        self.assertEqual(d['reason'], 'rejected: regression')

    def test_neutral_candidate_is_rejected_as_negligible(self):
        d = self.decide(self.deployed.copy())
        self.assertFalse(d['accepted'])
        self.assertEqual(d['reason'], 'rejected: negligible improvement')

    def test_invalid_candidates(self):
        bad = self.deployed.copy()
        bad[0] = np.nan
        self.assertTrue(self.decide(bad)['reason'].startswith('invalid'))
        self.assertTrue(self.decide(self.deployed * 2)['reason'].startswith('invalid'))
        self.assertTrue(self.decide(self.deployed[:-1])['reason'].startswith('invalid'))
        d = evaluate(self.deployed, self.deployed, self.y * 2, self.groups, 0.5, LOOSE)
        self.assertTrue(d['reason'].startswith('invalid'))
        self.assertFalse(d['accepted'])

    def test_insufficient_evidence(self):
        strict = GateCriteria(**{**LOOSE.__dict__, 'min_adware_packages': 50})
        d = self.decide(scores(np.random.default_rng(1), self.y, 0.85, 0.28), strict)
        self.assertFalse(d['accepted'])
        self.assertEqual(d['reason'], 'insufficient evidence: too few adware_packages')
        empty = evaluate([], [], [], [], 0.5, LOOSE)
        self.assertTrue(empty['reason'].startswith('insufficient evidence'))

    def test_gain_concentrated_in_one_package_is_not_confirmed(self):
        candidate = self.deployed.copy()
        adware_pkgs = sorted(set(self.groups[self.y == 1]))
        one = (self.groups == adware_pkgs[0]) & (self.y == 1)
        candidate[one] = 0.95                                            # all the gain comes from one package
        criteria = GateCriteria(min_adware_flows=20, min_benign_flows=50, min_adware_packages=2,
                                min_benign_packages=3, min_recall_gain=0.02, n_boot=500, confidence=0.95)
        d = self.decide(candidate, criteria)
        self.assertGreaterEqual(d['recall_difference'], 0.02)
        self.assertFalse(d['accepted'])
        self.assertIn('bootstrap', d['reason'])
        no_bootstrap = GateCriteria(**{**criteria.__dict__, 'confidence': None})
        self.assertTrue(self.decide(candidate, no_bootstrap)['accepted'])

    def test_decision_is_json_ready_and_criteria_validated(self):
        d = self.decide(scores(np.random.default_rng(1), self.y, 0.85, 0.28))
        json.dumps(d)
        with self.assertRaises(ValueError):
            GateCriteria(min_recall_gain=1.5)
        with self.assertRaises(ValueError):
            GateCriteria(confidence=0.3)


class SplitTest(unittest.TestCase):
    def test_package_level_deterministic_split(self):
        groups = np.repeat([f'p{i}' for i in range(400)], 3)
        val = validation_packages(groups, 0.3)
        np.testing.assert_array_equal(val, validation_packages(groups, 0.3))
        for g in np.unique(groups):
            self.assertEqual(len(set(val[groups == g])), 1)               # a package is on one side only
        share = len(set(groups[val])) / 400
        self.assertTrue(0.22 < share < 0.38, share)
        np.testing.assert_array_equal(evaluation_mask(groups, 0.3), ~val)
        self.assertFalse(np.array_equal(val, validation_packages(groups, 0.3, salt='other')))
        # The split of a package does not depend on which other packages are present.
        self.assertEqual(bool(validation_packages(np.array(['p7']), 0.3)[0]), bool(val[groups == 'p7'][0]))
        with self.assertRaises(ValueError):
            validation_packages(groups, 1.0)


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


PHASES = [{'name': 'normal', 'batches': 4, 'unseen_fraction': 0.0, 'benign_shift_fraction': 0.0},
          {'name': 'unseen', 'batches': 10, 'unseen_fraction': 1.0, 'benign_shift_fraction': 0.0}]


class GatedReplayTest(unittest.TestCase):
    """Integration: the gate inside run_strategy on a small replay with an unseen family."""

    def setUp(self):
        rng = np.random.default_rng(0)
        self.replay = group(rng, [(40, 60, 0.0, 0, 'Benign', 'Old'), (20, 60, 3.0, 1, 'Alpha', ''),
                                  (24, 60, -3.0, 1, 'Zeta', '')])
        self.train = group(rng, [(30, 60, 0.0, 0, 'Benign', 'Old'), (10, 60, 3.0, 1, 'Alpha', '')])
        settings = WindowSettings(size=200, piece_flows=20, share_min=0.2, share_max=0.3,
                                  decision_threshold=0.5, confidence=0.8)
        self.plan = build_plan(self.replay, settings, PHASES, unseen_families=['Zeta'], shifted_benign_sets=[],
                               labels_per_batch=80, delay=1, seed=1)
        self.model = RandomForestClassifier(n_estimators=10, max_depth=6, random_state=0).fit(self.train.X,
                                                                                             self.train.y)

    def replay_with(self, strategy):
        probabilities = []
        rows, log, _ = run_strategy(strategy, self.plan, self.replay, self.train.X, self.train.y, threshold=0.5,
                                    interval=3, probabilities=probabilities)
        return rows, log, np.concatenate(probabilities)

    def test_beneficial_candidate_is_deployed_and_logged(self):
        gated = GatedRetrain(self.model, LOOSE, validation_fraction=0.4, n_jobs=1)
        rows, log, _ = self.replay_with(gated)
        decisions = [u['gate'] for u in log if 'gate' in u]
        self.assertTrue(decisions)
        self.assertEqual(len(decisions), len(gated.decisions))            # every decision is recorded
        accepted = [u for u in log if u.get('gate', {}).get('accepted')]
        self.assertTrue(accepted, [d['reason'] for d in decisions])
        first = accepted[0]['after_batch']
        before = sum(r['confusion_matrix'][1][1] for r in rows if r['batch'] <= first and r['phase'] == 'unseen')
        after = [r for r in rows if r['batch'] > first and r['phase'] == 'unseen']
        recall_after = (sum(r['confusion_matrix'][1][1] for r in after)
                        / sum(sum(r['confusion_matrix'][1]) for r in after))
        self.assertGreater(recall_after, 0.5)
        json.dumps(log)

    def test_harmful_candidate_never_replaces_the_deployed_model(self):
        weak = RandomForestClassifier(n_estimators=1, max_depth=1, max_features=1, bootstrap=False, random_state=3)
        gated = GatedRetrain(self.model, LOOSE, validation_fraction=0.4, template=weak, n_jobs=1)
        deployed = gated.model
        rows_gated, log, p_gated = self.replay_with(gated)
        rows_keep, _, p_keep = self.replay_with(make_strategy('keep', self.model, new_trees=1, n_jobs=1))
        self.assertTrue(all(not u['gate']['accepted'] for u in log if 'gate' in u))
        self.assertIs(gated.model, deployed)
        np.testing.assert_array_equal(p_gated, p_keep)                    # every batch scored by the deployed model
        self.assertEqual([r['confusion_matrix'] for r in rows_gated], [r['confusion_matrix'] for r in rows_keep])
        self.assertTrue(all(not u['changed'] for u in log if 'gate' in u))  # no effective update, no recalibration

    def test_validation_labels_never_train_the_candidate(self):
        seen = []

        class Recording(RandomForestClassifier):
            def fit(self, X, y, sample_weight=None):
                seen.append(np.asarray(X).copy())
                return super().fit(X, y, sample_weight)

        gated = GatedRetrain(self.model, LOOSE, validation_fraction=0.4,
                             template=Recording(n_estimators=5, max_depth=4, random_state=0), n_jobs=1)
        _, log, _ = self.replay_with(gated)
        val = validation_packages(self.replay.identity, 0.4)
        val_vectors = {v.tobytes() for v in self.replay.X[val]}
        self.assertTrue(seen)
        for X in seen:
            replay_part = X[len(self.train.X):]
            self.assertFalse(any(v.tobytes() in val_vectors for v in replay_part))
        for u in log:
            if 'gate' in u:
                g = u['gate']
                if u['training_rows']:
                    self.assertEqual(g['candidate_training_rows'] + g['validation_rows'],
                                     len(self.train.X) + g['released_labels'])

    def test_many_flows_from_one_validation_app_do_not_trigger_fit(self):
        gate = GatedRetrain(self.model, n_jobs=1)
        gate.threshold = 0.2
        keys = np.array([f'pkg{k}' for k in range(200)])
        held = keys[validation_packages(keys, 0.3)]
        groups = np.repeat(held[:11], [200] + [100] * 10)
        y = np.repeat([1, 0], [200, 1000])
        X = np.zeros((len(y), 3))
        with patch.object(RandomForestClassifier, 'fit', side_effect=AssertionError('unexpected fit')):
            u = gate.update(X, y, self.train.X, self.train.y, X, y, groups)
        self.assertIs(gate.model, self.model)
        self.assertEqual((u['training_rows'], u['fit_seconds'], u['changed']), (0, 0.0, False))
        self.assertEqual(u['action'], 'insufficient evidence: too few adware_packages')
        self.assertEqual(u['gate']['counts']['adware_packages'], 1)
        # Identical flow counts but now exactly three positive held-out packages.
        groups[:200] = np.resize(held[10:13], 200)  # disjoint identities from the negatives below
        groups[200:] = np.repeat(held[:10], 100)
        u = gate.update(X, y, self.train.X, self.train.y, X, y, groups)
        self.assertEqual(u['training_rows'], len(self.train.y))
        self.assertIn('candidate', u['gate'])

    def test_delayed_cumulative_labels_match_fit_first_including_deployment(self):
        # Compare against the old fit-then-evaluate path on the same released rows.
        # A deterministic candidate gives both modes the same forest on eligible updates.
        class FitFirst(GatedRetrain):
            def update(inner, new_X, new_y, train_X, train_y, all_X, all_y, all_groups):
                from sklearn.base import clone
                val = validation_packages(all_groups, inner.validation_fraction, inner.salt)
                candidate = clone(inner.template).fit(np.concatenate([train_X, all_X[~val]]),
                                                      np.concatenate([train_y, all_y[~val]]))
                d = evaluate(candidate.predict_proba(all_X[val])[:, 1], inner.adware_probability(all_X[val]),
                             all_y[val], all_groups[val], inner.threshold, inner.criteria)
                if d['accepted']:
                    inner._model = candidate
                return dict(action=d['reason'], changed=d['accepted'], consumed=True, training_rows=len(train_y), gate=d)

        criteria = GateCriteria(**{**LOOSE.__dict__, 'min_benign_flows': 100})
        def replay(cls):
            return self.replay_with(cls(self.model, criteria, validation_fraction=0.4, n_jobs=1))
        old_rows, old_log, old_p = replay(FitFirst)
        rows, log, p = replay(GatedRetrain)
        self.assertEqual(rows, old_rows)
        np.testing.assert_array_equal(p, old_p)
        self.assertEqual([(u['action'], u['changed']) for u in log], [(u['action'], u['changed']) for u in old_log])
        self.assertEqual(log[0]['training_rows'], 0)
        self.assertTrue(any(u['changed'] for u in log))
        for u in log:
            last = u['after_batch'] - self.plan.delay
            released = np.concatenate(self.plan.labelled[:last + 1])
            held = released[validation_packages(self.replay.identity[released], 0.4)]
            self.assertEqual(u['gate']['released_labels'], len(released))
            self.assertEqual(u['gate']['validation_rows'], len(held))
            self.assertEqual(u['gate']['counts']['adware_flows'], int(self.replay.y[held].sum()))

    def test_needs_packages(self):
        gated = GatedRetrain(self.model, LOOSE, n_jobs=1)
        gated.threshold = 0.5
        with self.assertRaises(ValueError):
            gated.update(self.train.X[:5], self.train.y[:5], self.train.X, self.train.y, self.train.X[:5],
                         self.train.y[:5])


if __name__ == '__main__':
    unittest.main()
