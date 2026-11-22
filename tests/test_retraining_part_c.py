"""Synthetic tests for E2 Part C (experiments/retraining_part_c.py)."""
import unittest

import numpy as np
import yaml

from experiments import retraining_part_c as pc

CFG = yaml.safe_load((pc.REPO / 'configs' / 'retraining_part_c.yaml').read_text())
RULES = {**CFG['rules'], 'n_boot': 400}


def population(seed=0):
    """Known adware, H2 Benign2017, other benign and Selfmite flows, in packages of 40 flows."""
    rng = np.random.default_rng(seed)
    parts = [('known16', 1200, 2.0), ('B17', 2400, 0.6), ('other_benign', 2400, 0.0), ('selfmite', 800, 1.2)]
    n = sum(k for _, k, _ in parts)
    masks = {name: np.zeros(n, bool) for name, _, _ in parts}
    logit = np.empty(n)
    identity = np.empty(n, dtype=object)
    start = 0
    for name, k, mean in parts:
        sl = slice(start, start + k)
        masks[name][sl] = True
        logit[sl] = rng.normal(mean, 1.0, k)
        identity[sl] = [f'{name}-{i // 40}' for i in range(k)]
        start += k
    base = 1 / (1 + np.exp(-(logit - 1.0)))
    return masks, identity, base, rng


class ReadoffTest(unittest.TestCase):
    def test_fpr_at_recall_matches_brute_force_and_fixed_threshold(self):
        rng = np.random.default_rng(1)
        pos = np.round(rng.beta(4, 2, 600), 2)
        neg = np.round(rng.beta(2, 4, 900), 2)
        for t in (0.2, 0.35, 0.5):
            pt = pc.fpr_at_recall(pos, neg, np.mean(pos > t))
            self.assertAlmostEqual(pt['fpr'], np.mean(neg > t), places=12)          # grid ties: exact vertex
        for target in np.linspace(0.05, 0.95, 19):
            pt = pc.fpr_at_recall(pos, neg, target)
            self.assertAlmostEqual(np.mean(pc.flag_fraction(pt, pos)), target, places=12)
            self.assertAlmostEqual(np.mean(pc.flag_fraction(pt, neg)), pt['fpr'], places=12)
        with self.assertRaises(ValueError):
            pc.fpr_at_recall([], [0.1], 0.5)


class AnalyzeTest(unittest.TestCase):
    def setUp(self):
        self.masks, self.identity, self.base, self.rng = population()
        self.nulls = {'R0r_s42': self.base}
        for name in CFG['null_arms']:
            self.nulls[name] = np.clip(self.base + self.rng.normal(0, 0.003, len(self.base)), 0, 1)

    def run_arms(self, arms):
        predictions = {'R0': self.base.copy(), 'R0r_s42': self.base, **arms}
        return pc.analyze(predictions, self.nulls, self.masks, self.identity, 0.20, RULES)

    def test_real_improvement(self):
        better = self.base.copy()
        better[self.masks['B17']] *= 0.6                 # only held-out Benign2017 scores fall
        a = self.run_arms({'C_w1': better, 'C_w5': better, 'Cb_placeholder': self.base.copy(),
                           'Cb_generous': better})
        self.assertEqual(a['labels']['C_w1'], 'improvement')
        self.assertTrue(a['verdict']['pass'])
        self.assertEqual(a['verdict']['reading'], 'potentially achievable under a realistic label budget')
        self.assertEqual(a['labels']['Cb_placeholder'], 'null')

    def test_threshold_tradeoff_is_not_an_improvement(self):
        shifted = self.base * 0.7                        # every score falls: fewer flags, same ranking
        a = self.run_arms({k: shifted for k in pc.ARM_ORDER})
        r = a['arms']['C_w1']
        self.assertLess(r['delta']['h2_fpr_fixed'], -0.03)
        self.assertLess(r['delta']['known_recall_fixed'], 0)
        self.assertLess(abs(r['delta']['h2_fpr']), 0.005)
        self.assertEqual(a['labels']['C_w1'], 'threshold trade-off')
        self.assertFalse(a['verdict']['pass'])

    def test_regressions(self):
        harmful = self.base.copy()
        harmful[self.masks['B17']] *= 0.6
        harmful[self.masks['other_benign']] = np.minimum(1, harmful[self.masks['other_benign']] * 1.6)
        self.assertEqual(self.run_arms({'C_w1': harmful})['labels']['C_w1'], 'regression')
        selfmite_loss = self.base.copy()
        selfmite_loss[self.masks['B17']] *= 0.6
        selfmite_loss[self.masks['selfmite']] *= 0.5
        self.assertEqual(self.run_arms({'C_w1': selfmite_loss})['labels']['C_w1'], 'regression')

    def test_abundant_labels_only_and_null(self):
        better = self.base.copy()
        better[self.masks['B17']] *= 0.6
        a = self.run_arms({'C_w1': better, 'C_w5': self.base.copy(), 'Cb_placeholder': self.base.copy(),
                           'Cb_generous': self.base.copy()})
        self.assertEqual(a['verdict']['reading'], 'improvement only with abundant labels')
        a = self.run_arms({k: self.base.copy() for k in pc.ARM_ORDER})
        self.assertTrue(all(label == 'null' for label in a['labels'].values()))
        self.assertEqual(a['verdict']['reading'], 'no improvement with abundant Benign2017 labels')

    def test_small_gain_within_noise_or_bootstrap_is_not_an_improvement(self):
        noisy = dict(self.nulls)
        noisy['N0_s7'] = self.base.copy()
        noisy['N0_s7'][self.masks['B17']] *= 0.5        # a null arm that moves a lot: wide noise band
        better = self.base.copy()
        better[self.masks['B17']] *= 0.8
        predictions = {'R0r_s42': self.base, 'C_w1': better}
        a = pc.analyze(predictions, noisy, self.masks, self.identity, 0.20, RULES)
        self.assertFalse(a['arms']['C_w1']['classification']['checks']['beyond_noise'])
        self.assertNotEqual(a['labels']['C_w1'], 'improvement')

    def test_report_renders(self):
        a = self.run_arms({k: self.base.copy() for k in pc.ARM_ORDER})
        text = pc.report({'locked': False, 'machine': {'platform': 'test'}, 'analysis': a})
        self.assertIn('Verdict: no pass', text)


class ArmsAndLockTest(unittest.TestCase):
    def test_budget_samples_are_nested_h1_subsets(self):
        h1 = np.zeros(50000, bool)
        h1[np.random.default_rng(0).choice(50000, 34181, replace=False)] = True
        rows = pc.addition_rows(CFG, {'H1': h1})
        self.assertEqual(len(rows['C_w1'][0]), 34181)
        self.assertEqual(rows['C_w5'][1], 5.0)
        small, large = set(rows['Cb_placeholder'][0]), set(rows['Cb_generous'][0])
        self.assertEqual((len(small), len(large)), (806, 4697))
        self.assertTrue(small <= large <= set(np.flatnonzero(h1)))

    def test_unlocked_run_is_refused_before_reading_data(self):
        import os
        import subprocess
        status = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'configs/retraining_part_c.yaml'],
                                cwd=pc.REPO).returncode
        tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', 'configs/retraining_part_c.yaml'],
                                 cwd=pc.REPO, capture_output=True).returncode == 0
        if tracked and status == 0 and (pc.REPO / 'docs/developer/retraining-part-c.md').exists():
            self.skipTest('the preregistration is committed; the unlocked path cannot be exercised here')
        with self.assertRaises(SystemExit):
            pc.run(pc.DEFAULT_CONFIG, None, check_only=True)
        os.environ['CSE542_ALLOW_FINAL_TEST'] = '1'
        try:
            with self.assertRaises(SystemExit):
                pc.run(pc.DEFAULT_CONFIG, None, check_only=True, allow_unlocked=True)
        finally:
            del os.environ['CSE542_ALLOW_FINAL_TEST']


if __name__ == '__main__':
    unittest.main()
