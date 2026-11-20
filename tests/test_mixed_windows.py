"""Tests for mixed batches, range calibration, the false-alarm check and the YAML config."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from drift_detection.drift_psi import Pool, fit_reference
from pipeline.experiment_config import DEFAULT_CONFIG, load_config, validate
from pipeline.interfaces import Batch
from pipeline.mixed_windows import (WindowSettings, batch_stats, build_pools, calibrate_range, false_alarm_check,
                                    paired_unseen_check, scheduled_replay)

FEATURES = ['f0', 'f1', 'f2']


def make_pool(rng, apps, flows_per_app, shift, label, family):
    """A pool of synthetic flows: binned features plus a model probability per flow."""
    n = apps * flows_per_app
    frame = pd.DataFrame(rng.normal(shift, 1.0, size=(n, len(FEATURES))), columns=FEATURES)
    probs = np.clip(rng.normal(0.8 if label else 0.1, 0.1, n), 0, 1)
    app = np.repeat([f'{family}-{i}' for i in range(apps)], flows_per_app).astype(object)
    return frame, probs, app, np.full(n, family, dtype=object)


class MixedWindowsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        benign = make_pool(rng, 40, 300, 0.0, 0, 'benign')
        known = make_pool(rng, 20, 300, 1.0, 1, 'Alpha')
        unseen = make_pool(rng, 5, 300, -2.0, 1, 'Zeta')
        self.reference = fit_reference(pd.concat([benign[0][:3000], known[0][:500]]), FEATURES)

        def pool(parts, label):
            frame, probs, app, family = parts
            from drift_detection.drift_psi import bin_indices
            return Pool(bin_indices(self.reference, frame), probs, np.full(len(probs), bool(label)), family, app)
        self.pools = {'benign': pool(benign, 0), 'known': pool(known, 1), 'unseen': pool(unseen, 1)}
        self.settings = WindowSettings(size=500, piece_flows=50, share_min=0.1, share_max=0.3,
                                       decision_threshold=0.5, confidence=0.8)

    def test_counts_follow_the_share_range_and_unseen_is_a_fraction_of_adware(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            (nb, nk, nu), share = self.settings.counts(rng, unseen_fraction=0.25)
            self.assertTrue(0.1 <= share <= 0.3)
            self.assertEqual(nb + nk + nu, 500)
            self.assertEqual(nk + nu, round(share * 500))          # class mix follows the draw only
            self.assertEqual(nu, round(0.25 * (nk + nu)))         # family mix within adware is fixed

    def test_example_100_flows_10_adware_20_percent_unseen(self):
        settings = WindowSettings(100, 50, share_min=0.10, share_max=0.10, decision_threshold=0.5, confidence=0.8)
        rng = np.random.default_rng(2)
        self.assertEqual(settings.counts(rng, unseen_fraction=0.0)[0], (90, 10, 0))
        self.assertEqual(settings.counts(rng, unseen_fraction=0.2)[0], (90, 8, 2))
        self.assertEqual(settings.counts(rng, unseen_fraction=1.0)[0], (90, 0, 10))

    def test_replay_records_actual_shares(self):
        thresholds = calibrate_range(self.pools['benign'], self.pools['known'], self.reference, self.settings,
                                     bootstrap_windows=100, alpha=0.05, q_feat=0.99,
                                     rng=np.random.default_rng(4))
        table, _ = scheduled_replay(self.pools, self.reference, thresholds, self.settings,
                                    [{'batches': 10, 'unseen_fraction': 0.25}], seed=5)
        adware = table.known_adware_flows + table.unseen_flows
        np.testing.assert_allclose(table.adware_share, adware / table.flows)
        np.testing.assert_allclose(table.adware_share, table.drawn_adware_share, atol=1 / 500)
        np.testing.assert_array_equal(table.unseen_flows, np.round(0.25 * adware).astype(int))
        np.testing.assert_allclose(table.unseen_flow_share, table.unseen_flows / table.flows)

    def test_paired_check_keeps_benign_flows_and_adware_count(self):
        thresholds = calibrate_range(self.pools['benign'], self.pools['known'], self.reference, self.settings,
                                     bootstrap_windows=300, alpha=0.05, q_feat=0.99,
                                     rng=np.random.default_rng(4))
        table, summary = paired_unseen_check(self.pools, self.reference, thresholds, self.settings,
                                             [0.5, 1.0], batches=8, seed=7)
        control = table[table.unseen_fraction == 0].set_index('window')
        for level in (0.5, 1.0):
            treated = table[table.unseen_fraction == level].set_index('window')
            self.assertEqual(list(treated.index), list(control.index))
            np.testing.assert_array_equal(treated.benign_flows, control.benign_flows)
            np.testing.assert_array_equal(treated.adware_share, control.adware_share)
            np.testing.assert_array_equal(treated.drawn_adware_share, control.drawn_adware_share)
            adware = treated.known_adware_flows + treated.unseen_flows
            np.testing.assert_array_equal(treated.unseen_flows, np.round(level * adware).astype(int))
        self.assertTrue((control.unseen_flows == 0).all())
        self.assertEqual([row['unseen_fraction'] for row in summary], [0.5, 1.0])
        strong = summary[-1]
        self.assertEqual(strong['pairs'], 8)
        # The synthetic unseen family is far from the reference, so alarms appear only with it.
        self.assertGreater(strong['alarm_only_with_unseen'], strong['alarm_only_in_control'])
        self.assertLessEqual(strong['mean_actual_unseen_share'], self.settings.share_max)

    def test_batch_stats_uses_the_decision_threshold(self):
        ix = np.arange(100)
        low = WindowSettings(500, 50, 0.1, 0.3, decision_threshold=0.05, confidence=0.8)
        high = WindowSettings(500, 50, 0.1, 0.3, decision_threshold=0.95, confidence=0.8)
        parts = [(self.pools['benign'], ix), (self.pools['known'], ix)]
        flag_low = batch_stats(self.reference, parts, low)[0].flag_rate
        flag_high = batch_stats(self.reference, parts, high)[0].flag_rate
        self.assertGreater(flag_low, flag_high)
        probs = np.concatenate([self.pools['benign'].P[ix], self.pools['known'].P[ix]])
        self.assertAlmostEqual(flag_low, float((probs > 0.05).mean()))
        stats, matrix = batch_stats(self.reference, parts, self.settings)
        self.assertEqual(sum(map(sum, matrix)), 200)

    def test_false_alarm_check_uses_distinct_batches_and_reports_a_bound(self):
        table, summary = false_alarm_check(self.pools['benign'], self.pools['known'], self.reference,
                                           self.settings, folds=4, bootstrap_windows=200, alpha=0.05,
                                           q_feat=0.99, bound_confidence=0.95, seed=3)
        self.assertEqual(summary['test_batches'], len(table))
        self.assertGreater(len(table), 10)
        self.assertEqual(set(table.fold), {0, 1, 2, 3})
        self.assertTrue((table.unseen_flows == 0).all())
        self.assertTrue(table.adware_share.between(0.1, 0.3).all())
        self.assertGreaterEqual(summary['any_rate_upper_bound'], summary['any_rate'])
        self.assertEqual(summary['batches_needed_with_zero_alarms'], 59)
        # Distinct batches: per fold, flows drawn never exceed what the held-out apps have.
        self.assertLessEqual(table.benign_flows.sum(), self.pools['benign'].n)
        again, _ = false_alarm_check(self.pools['benign'], self.pools['known'], self.reference, self.settings,
                                     folds=4, bootstrap_windows=200, alpha=0.05, q_feat=0.99,
                                     bound_confidence=0.95, seed=3)
        pd.testing.assert_frame_equal(table, again)

    def test_scheduled_replay_follows_schedule_and_detects_a_strong_unseen_family(self):
        thresholds = calibrate_range(self.pools['benign'], self.pools['known'], self.reference, self.settings,
                                     bootstrap_windows=300, alpha=0.05, q_feat=0.99,
                                     rng=np.random.default_rng(4))
        schedule = [{'batches': 8, 'unseen_fraction': 0.0}, {'batches': 8, 'unseen_fraction': 1.0}]
        table, stopped = scheduled_replay(self.pools, self.reference, thresholds, self.settings, schedule, seed=5)
        self.assertFalse(stopped)
        self.assertEqual(len(table), 16)
        self.assertEqual(list(table.window), list(range(16)))
        self.assertTrue((table[table.unseen_fraction == 0].unseen_flows == 0).all())
        with_unseen = table[table.unseen_fraction > 0]
        self.assertTrue((with_unseen.known_adware_flows == 0).all())
        # The synthetic unseen family is far from everything else, so it should alarm.
        self.assertGreater(with_unseen.alarm_any.mean(), 0.5)

    def test_scheduled_replay_stops_when_a_pool_runs_out(self):
        thresholds = calibrate_range(self.pools['benign'], self.pools['known'], self.reference, self.settings,
                                     bootstrap_windows=100, alpha=0.05, q_feat=0.99,
                                     rng=np.random.default_rng(4))
        schedule = [{'batches': 1000, 'unseen_fraction': 1.0}]
        table, stopped = scheduled_replay(self.pools, self.reference, thresholds, self.settings, schedule, seed=5)
        self.assertTrue(stopped)
        self.assertLessEqual(table.unseen_flows.sum(), self.pools['unseen'].n)

    def test_build_pools_splits_classes_and_keeps_labels_out_of_probability_input(self):
        rng = np.random.default_rng(6)
        frame = pd.DataFrame(rng.normal(size=(6, 3)), columns=FEATURES)
        metadata = pd.DataFrame({'app_id': ['b1', 'b1', 'a1', 'a1', 'z1', 'z1'],
                                 'family': ['Benign', 'Benign', 'Alpha', 'Alpha', 'Zeta', 'Zeta']})
        batch = Batch(0, frame, pd.Series([0, 0, 1, 1, 1, 1]), metadata)
        seen_columns = []

        def probability(features):
            seen_columns.append(list(features.columns))
            return np.full(len(features), 0.5)
        pools = build_pools([batch], self.reference, probability, ['Zeta'])
        self.assertEqual({k: p.n for k, p in pools.items()}, {'benign': 2, 'known': 2, 'unseen': 2})
        self.assertEqual(seen_columns, [FEATURES])
        self.assertEqual(set(pools['unseen'].family), {'Zeta'})


class ConfigTest(unittest.TestCase):
    def test_committed_config_is_valid(self):
        config = load_config(DEFAULT_CONFIG)
        self.assertEqual(config['classifier']['decision_threshold'], 0.2)
        self.assertIn('windows.adware_share', config['placeholders'])

    def test_invalid_settings_are_rejected(self):
        base = load_config(DEFAULT_CONFIG)
        cases = [('windows', 'size', 0), ('classifier', 'decision_threshold', 1.5),
                 ('false_alarm_check', 'folds', 1)]
        for section, key, value in cases:
            config = copy.deepcopy(base)
            config[section][key] = value
            with self.assertRaises(ValueError, msg=f'{section}.{key}={value}'):
                validate(config)
        config = copy.deepcopy(base)
        config['windows']['adware_share'] = {'min': 0.4, 'max': 0.1}
        with self.assertRaises(ValueError):
            validate(config)
        config = copy.deepcopy(base)
        del config['replay']['schedule']
        with self.assertRaisesRegex(ValueError, 'missing setting: replay.schedule'):
            validate(config)
        config = copy.deepcopy(base)
        config['replay']['schedule'] = [{'batches': 5}]
        with self.assertRaises(ValueError):
            validate(config)
        config = copy.deepcopy(base)
        config['placeholders'] = ['windows.no_such_setting']
        with self.assertRaisesRegex(ValueError, 'not a setting'):
            validate(config)

    def test_load_from_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'c.yaml'
            config = load_config(DEFAULT_CONFIG)
            config['windows']['size'] = 2000
            path.write_text(yaml.safe_dump(config))
            self.assertEqual(load_config(path)['windows']['size'], 2000)


if __name__ == '__main__':
    unittest.main()
