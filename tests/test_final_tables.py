"""Statistical helpers of experiments/final_tables.py and experiments/final_psi_knn.py."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import final_psi_knn as pk  # noqa: E402
from experiments import final_tables as ft  # noqa: E402


class DescribeTest(unittest.TestCase):
    def test_na_values_are_not_zero(self):
        d = ft.describe([None, float('nan'), 'x'])
        self.assertEqual(d['n'], 0)
        self.assertIsNone(d['mean'])

    def test_single_value_has_no_interval(self):
        d = ft.describe([2.0])
        self.assertEqual((d['n'], d['mean'], d['ci95_lo']), (1, 2.0, None))

    def test_t_interval(self):
        d = ft.describe([1.0, 2.0, 3.0])
        self.assertAlmostEqual(d['mean'], 2.0)
        self.assertAlmostEqual(d['sd'], 1.0)
        self.assertAlmostEqual(d['ci95_hi'] - d['mean'], 4.302652729911275 / np.sqrt(3), places=6)


class ClaimsTest(unittest.TestCase):
    def pair(self, seed, lo, hi):
        return {'deployment': 'd', 'matrix': 'm', 'workload_id': 'w', 'model_seed': seed, 'matched_axes': '{}',
                'arm': 'B4', 'arm_variant': '{}', 'baseline_arm': 'B3', 'baseline_variant': '{}',
                'd_accuracy': (lo + hi) / 2, 'd_accuracy_ci95_lo': lo, 'd_accuracy_ci95_hi': hi,
                'd_macro_f1': None, 'd_macro_f1_ci95_lo': None, 'd_macro_f1_ci95_hi': None}

    def claim(self, pairs):
        return {c['metric']: c['claim'] for c in ft.claims(pairs)}

    def test_all_seeds_must_agree(self):
        self.assertTrue(self.claim([self.pair(s, 0.01, 0.02) for s in (42, 43, 44)])['d_accuracy'].startswith('superior'))
        mixed = [self.pair(42, 0.01, 0.02), self.pair(43, -0.005, 0.01), self.pair(44, 0.01, 0.03)]
        self.assertTrue(self.claim(mixed)['d_accuracy'].startswith('non-inferior'))
        mixed[1] = self.pair(43, -0.03, 0.01)
        self.assertTrue(self.claim(mixed)['d_accuracy'].startswith('no claim'))
        self.assertEqual(self.claim(mixed)['d_macro_f1'], 'no CI')


class MacroF1Test(unittest.TestCase):
    def test_batch_counts_reproduce_macro_f1(self):
        from experiments.derive_metrics import macro_f1
        rng = np.random.default_rng(1)
        y, p = rng.integers(0, 4, 400), rng.integers(0, 4, 400)
        ev = rng.random(400) < 0.6
        batch = np.repeat(np.arange(8), 50)
        tp, fp, fn = ft._class_counts(y, p, ev, batch, 8, np.unique(y[ev]))
        self.assertAlmostEqual(ft._macro_f1(tp.sum(0), fp.sum(0), fn.sum(0)), macro_f1(y[ev], p[ev], np.unique(y[ev])))


class GateSplitTest(unittest.TestCase):
    def test_insufficient_evidence_and_judged_rejections_are_separated(self):
        log = [{'action': 'insufficient evidence: too few validation_flows'},
               {'action': 'insufficient evidence: too few validation_flows, clusters'},
               {'action': 'rejected: regression'}, {'action': 'rejected: negligible improvement'},
               {'action': 'accepted: macro-F1 improved'}, {'action': 'skipped: no new labels'}]
        self.assertEqual(ft._gate_split(log), (2, 2))
        self.assertEqual(ft._gate_split(None), (0, 0))


class PsiKnnTest(unittest.TestCase):
    def test_lodo_never_trains_on_the_held_out_day(self):
        day = np.repeat(np.array(['a', 'b', 'c']), 10)
        y = np.where(day == 'c', 100.0, 0.0)          # a day-specific level cannot be learned from the other days
        X = np.random.default_rng(0).random((30, 1))
        pred = pk.lodo_ols(X, y, day)
        self.assertLess(np.abs(pred[day == 'c']).max(), 60)

    def test_r2_and_auroc(self):
        y = np.array([0.0, 1.0, 2.0, 3.0])
        self.assertAlmostEqual(pk.r2(y, y), 1.0)
        self.assertEqual(pk.auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertIsNone(pk.auroc([1, 1], [0.1, 0.2]))


if __name__ == '__main__':
    unittest.main()
