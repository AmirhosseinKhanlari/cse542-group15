"""Multi-class validation gate (pipeline/kernel/gate.py): metrics against sklearn, the cluster bootstrap against a
brute-force resampling, and every decision route."""
import unittest

import numpy as np
from sklearn.metrics import f1_score, recall_score

from pipeline.kernel import gate
from pipeline.kernel.gate import MulticlassGateCriteria

LOOSE = dict(min_validation_flows=10, min_clusters=3, min_class_support=5, n_boot=300)


def sample(seed=0, n=400, classes=(1, 3, 7, 9), clusters=40):
    rng = np.random.default_rng(seed)
    y = rng.choice(classes, size=n)
    groups = rng.integers(0, clusters, size=n)
    return rng, y, groups


def corrupt(rng, y, rate, classes=(1, 3, 7, 9, 11)):
    pred = y.copy()
    flip = rng.random(len(y)) < rate
    pred[flip] = rng.choice(classes, size=flip.sum())
    return pred


class GateMetricTests(unittest.TestCase):
    def test_scores_equal_sklearn(self):
        for seed in range(5):
            rng, y, _ = sample(seed)
            pred = corrupt(rng, y, 0.3)                           # includes a class (11) absent from y
            labels = np.unique(y)
            f1, recall = gate.scores(y, pred, labels)
            self.assertAlmostEqual(f1, f1_score(y, pred, labels=labels, average='macro', zero_division=0), places=12)
            np.testing.assert_allclose(recall, recall_score(y, pred, labels=labels, average=None, zero_division=0),
                                       rtol=0, atol=1e-12)

    def test_bootstrap_equals_brute_force_resampling(self):
        rng, y, groups = sample(1, n=200, clusters=12)
        c, d = corrupt(rng, y, 0.2), corrupt(rng, y, 0.35)
        criteria = MulticlassGateCriteria(**{**LOOSE, 'n_boot': 25})
        labels = np.unique(y)
        fast = gate._bootstrap_gain(y, c, d, groups, labels, criteria)
        keys, inverse = np.unique(groups, return_inverse=True)
        draws = np.random.default_rng(criteria.seed).integers(0, len(keys), size=(criteria.n_boot, len(keys)))
        for b in range(criteria.n_boot):
            rows = np.concatenate([np.flatnonzero(inverse == k) for k in draws[b]])
            expected = (f1_score(y[rows], c[rows], labels=labels, average='macro', zero_division=0)
                        - f1_score(y[rows], d[rows], labels=labels, average='macro', zero_division=0))
            self.assertAlmostEqual(fast[b], expected, places=12)


class GateDecisionTests(unittest.TestCase):
    def test_insufficient_evidence_before_any_score(self):
        _, y, groups = sample(2, n=8)
        out = gate.evaluate(y, y, y, groups, MulticlassGateCriteria(**{**LOOSE, 'min_validation_flows': 10}))
        self.assertFalse(out['accepted'])
        self.assertTrue(out['reason'].startswith('insufficient evidence: too few validation_flows'))
        self.assertNotIn('macro_f1_gain', out)

    def test_identical_models_are_a_negligible_improvement(self):
        rng, y, groups = sample(3)
        pred = corrupt(rng, y, 0.3)
        out = gate.evaluate(pred, pred, y, groups, MulticlassGateCriteria(**LOOSE))
        self.assertEqual(out['reason'], 'rejected: negligible improvement')
        self.assertEqual(out['macro_f1_gain'], 0.0)

    def test_clear_improvement_is_accepted_and_confirmed(self):
        rng, y, groups = sample(4)
        out = gate.evaluate(corrupt(rng, y, 0.05), corrupt(rng, y, 0.4), y, groups, MulticlassGateCriteria(**LOOSE))
        self.assertTrue(out['accepted'], out['reason'])
        self.assertGreater(out['bootstrap']['macro_f1_gain_lower'], 0)
        self.assertEqual(out['bootstrap']['cluster'], 'origin_batch')

    def test_per_class_recall_regression_is_rejected_despite_a_macro_gain(self):
        rng, y, groups = sample(5)
        deployed = corrupt(rng, y, 0.4)
        candidate = y.copy()
        candidate[y == 7] = 1                                     # perfect elsewhere, class 7 lost entirely
        out = gate.evaluate(candidate, deployed, y, groups,
                            MulticlassGateCriteria(**{**LOOSE, 'min_macro_f1_gain': -1.0}))
        self.assertEqual(out['reason'], 'rejected: regression')
        self.assertEqual(out['worst_class'], 7)

    def test_small_classes_are_not_judged_for_recall(self):
        rng, y, groups = sample(6)
        y[:3] = 42                                                # a class with 3 validation flows
        deployed = y.copy()
        candidate = y.copy()
        candidate[:3] = 1
        out = gate.evaluate(candidate, deployed, y, groups,
                            MulticlassGateCriteria(**{**LOOSE, 'min_macro_f1_gain': -1.0, 'confidence': None}))
        self.assertEqual(out['classes_judged_for_recall'], 4)
        self.assertNotEqual(out['worst_class'], 42)

    def test_unconfirmed_gain_is_insufficient_evidence(self):
        rng, y, _ = sample(7, n=60, clusters=3)
        groups = np.repeat(np.arange(3), 20)
        deployed = corrupt(rng, y, 0.3)
        candidate = deployed.copy()
        hit = np.flatnonzero(candidate != y)[:2]
        candidate[hit] = y[hit]                                   # a tiny gain on few clusters
        out = gate.evaluate(candidate, deployed, y, groups,
                            MulticlassGateCriteria(**{**LOOSE, 'min_macro_f1_gain': 0.0, 'confidence': 0.99}))
        self.assertIn(out['reason'], ('insufficient evidence: improvement not confirmed by the cluster bootstrap',
                                      'rejected: negligible improvement'))
        self.assertFalse(out['accepted'])

    def test_decisions_are_deterministic(self):
        rng, y, groups = sample(8)
        c, d = corrupt(rng, y, 0.1), corrupt(rng, y, 0.3)
        a = gate.evaluate(c, d, y, groups, MulticlassGateCriteria(**LOOSE))
        b = gate.evaluate(c, d, y, groups, MulticlassGateCriteria(**LOOSE))
        self.assertEqual(a, b)

    def test_invalid_criteria_are_refused(self):
        with self.assertRaises(ValueError):
            MulticlassGateCriteria(cluster='app')
        with self.assertRaises(ValueError):
            MulticlassGateCriteria(confidence=0.3)


if __name__ == '__main__':
    unittest.main()
