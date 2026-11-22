"""Synthetic tests for the temporal feasibility experiment (experiments/temporal_feasibility.py)."""
import unittest

import numpy as np
import yaml

from experiments import temporal_feasibility as tf

try:
    import hmmlearn  # noqa: F401
    HAVE_HMM = True
except ImportError:
    HAVE_HMM = False

CFG = yaml.safe_load((tf.REPO / 'configs' / 'temporal_feasibility.yaml').read_text())
CFG['metrics']['bootstrap']['n_boot'] = 200
FAST = {**CFG, 'hmm': {**CFG['hmm'], 'restarts': [42], 'n_iter': 50}}   # synthetic end-to-end tests only


class SequenceTest(unittest.TestCase):
    def test_windows_boundaries_and_empty_windows(self):
        t = np.array([100.0, 100.0, 129.9, 130.0, 250.0, 399.0, 400.0, 500.0])
        p = np.array([0.1, 0.3, 0.2, 0.9, 0.5, 0.7, 0.4, 0.8])
        means, n = tf.window_stats(t, p, 100.0, 30, 10)
        self.assertEqual(n.tolist(), [3, 1, 0, 0, 0, 1, 0, 0, 0, 1])     # 250 s -> (250 - 100) // 30 = window 5
        self.assertAlmostEqual(means[0], 0.2)
        self.assertTrue(np.isnan(means[2]))
        self.assertAlmostEqual(means[9], 0.7)                    # 399 s is in the last window; 400 s is outside

    def test_symbols_and_cutpoints(self):
        cuts = tf.cutpoints(np.array([[0.1, 0.2, np.nan], [0.3, 0.4, 0.5]]))
        s = tf.symbols(np.array([np.nan, 0.05, 0.25, 0.45]), cuts)
        self.assertEqual(s.tolist(), [0, 1, 2, 3])

    def test_shuffle_changes_only_order_and_is_deterministic(self):
        seq = np.array([1, 1, 2, 3, 3, 3, 0, 2, 1, 3])
        a, b = tf.shuffled(seq, 'cap-1', 7), tf.shuffled(seq, 'cap-1', 7)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(sorted(a.tolist()), sorted(seq.tolist()))
        self.assertFalse(np.array_equal(tf.shuffled(seq, 'cap-1', 7), tf.shuffled(seq, 'cap-2', 7)))


class FoldTest(unittest.TestCase):
    def test_families_and_packages_never_span_folds(self):
        rng = np.random.default_rng(0)
        caps = [f'c{i}' for i in range(300)]
        y = (rng.random(300) < 0.15).astype(int)
        family = np.where(y == 1, rng.choice(['F1', 'F2', 'F3', 'F4', 'F5', 'F6'], 300), 'Benign').astype(object)
        identity = np.array([f'pkg{i // 2}' for i in range(300)], dtype=object)    # two captures per package
        folds = tf.assign_folds(caps, y, family, identity, 5, 1)
        for key, cls in ((family, 1), (identity, 0)):
            for g in set(key[y == cls]):
                self.assertEqual(len({folds[c] for c, k, yy in zip(caps, key, y) if k == g and yy == cls}), 1)
        self.assertEqual(folds, tf.assign_folds(caps, y, family, identity, 5, 1))


class MetricTest(unittest.TestCase):
    def test_weighted_auc(self):
        s = np.array([0.1, 0.4, 0.35, 0.8, 0.8])
        y = np.array([0, 0, 1, 1, 0])
        # positives 0.35 and 0.8 against negatives 0.1, 0.4, 0.8: (1 + 0 + 0) + (1 + 1 + 0.5) = 3.5 of 6 pairs
        self.assertAlmostEqual(tf.weighted_auc(s, y), 3.5 / 6)
        w = np.array([2, 1, 1, 1, 1])
        dup_s, dup_y = np.r_[s, s[0]], np.r_[y, y[0]]
        self.assertAlmostEqual(tf.weighted_auc(s, y, w), tf.weighted_auc(dup_s, dup_y))

    def test_threshold_metrics_respect_the_fpr_budget(self):
        rng = np.random.default_rng(0)
        y = np.r_[np.zeros(200, int), np.ones(40, int)]
        s = np.r_[rng.random(200), rng.random(40) + 0.5]
        m = tf.threshold_metrics(s, y, 0.10)
        self.assertLessEqual(m['benign_fpr'], 0.10)
        self.assertGreater(m['recall'], 0.5)

    def test_outcome_rules(self):
        rules = CFG['rules']
        good = {'B-C': 0.08, 'B-A': 0.06, 'A-flow': 0.10}
        ci = {'B-C': [0.02, 0.1], 'B-A': [0.01, 0.1], 'A-flow': [0.05, 0.15]}
        lofo = {'F1': {'B-C': 0.05, 'B-A': 0.04}}
        b17 = {'B-C': 0.05, 'B-A': 0.03, 'A-flow': 0.08}
        self.assertTrue(tf.outcome(good, ci, lofo, b17, rules).startswith('Outcome 1'))
        self.assertTrue(tf.outcome(good, ci, {'F1': {'B-C': -0.01, 'B-A': 0.04}}, b17, rules).startswith('Outcome 2'))
        weak = {'B-C': 0.0, 'B-A': -0.01, 'A-flow': 0.02}
        self.assertTrue(tf.outcome(weak, {**ci, 'A-flow': [-0.01, 0.05]}, lofo, b17, rules).startswith('Outcome 3'))


def synthetic_caps(order_matters, n_adware=60, n_benign=200, seed=0):
    """Capture window means. order_matters: adware rises over time, benign falls, same levels overall."""
    rng = np.random.default_rng(seed)
    caps = []
    ramp = np.linspace(0.2, 0.8, 10)
    for i in range(n_adware + n_benign):
        y = int(i < n_adware)
        if order_matters:
            means = (ramp if y else ramp[::-1]) + rng.normal(0, 0.03, 10)
        else:
            means = rng.normal(0.6 if y else 0.4, 0.08, 10)
        fam = f'F{i % 6}' if y else 'Benign'
        caps.append({'capture': f'c{i}', 'y': y, 'family': fam, 'identity': f'p{i}', 'benign_set': 'Benign2017',
                     'means': np.clip(means, 0, 1)})
    y = np.array([c['y'] for c in caps])
    folds = tf.assign_folds([c['capture'] for c in caps], y, np.array([c['family'] for c in caps], dtype=object),
                            np.array([c['identity'] for c in caps], dtype=object), 5, 3)
    for c in caps:
        c['fold'] = folds[c['capture']]
    return caps


@unittest.skipUnless(HAVE_HMM, 'hmmlearn not installed')
class EndToEndTest(unittest.TestCase):
    def run_case(self, order_matters):
        caps = synthetic_caps(order_matters)
        scores, _ = tf.capture_scores(caps, FAST)
        flow_scores = np.concatenate([c['means'] for c in caps])          # one "flow" per window, for the reference
        flow_cap = np.repeat(np.arange(len(caps)), 10)
        return tf.analyze(caps, scores, (flow_scores, flow_cap), FAST)

    def test_order_signal_is_found_and_the_shuffle_removes_it(self):
        a = self.run_case(True)
        m = a['metrics']
        self.assertGreater(m['B_hmm_ordered']['auc'], 0.9)
        self.assertLess(abs(m['A_aggregation']['auc'] - 0.5), 0.15)       # same levels: aggregation is blind
        self.assertLess(m['C_hmm_shuffled']['auc'], 0.75)
        self.assertTrue(a['outcome'].startswith('Outcome 1'))

    def test_level_signal_is_aggregation_not_order(self):
        a = self.run_case(False)
        m = a['metrics']
        self.assertGreater(m['A_aggregation']['auc'], 0.9)
        self.assertLess(abs(a['differences']['B-C']), 0.05)               # order carries nothing here
        self.assertFalse(a['outcome'].startswith('Outcome 1'))


if __name__ == '__main__':
    unittest.main()
