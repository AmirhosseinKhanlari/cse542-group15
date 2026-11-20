"""Tests for mixed batches, calibration, the normal-traffic checks, paired substitution checks and the config."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from drift_detection.drift_psi import bin_indices, fit_reference
from experiments.mixed_replay_check import benign_shift_pools, pool_report, replay_summary
from pipeline.experiment_config import DEFAULT_CONFIG, load_config, validate
from pipeline.interfaces import Batch
from pipeline.mixed_windows import (TaggedPool, WindowSettings, batch_stats, build_pools, calibrate_range,
                                    false_alarm_check, frozen_normal_check, paired_substitution_check,
                                    scheduled_replay)

FEATURES = ['f0', 'f1', 'f2']
LIMITS = {'recall_drop': 0.05, 'benign_flag_rate_rise': 0.05}


def make_parts(rng, apps, flows_per_app, shift, prob_mean, family, collection=''):
    """Synthetic flows: features, a model probability per flow, and app/collection tags."""
    n = apps * flows_per_app
    frame = pd.DataFrame(rng.normal(shift, 1.0, size=(n, len(FEATURES))), columns=FEATURES)
    probs = np.clip(rng.normal(prob_mean, 0.1, n), 0, 1)
    app = np.repeat([f'{family}{collection}-{i}' for i in range(apps)], flows_per_app).astype(object)
    return frame, probs, app, np.full(n, family, dtype=object), np.full(n, collection, dtype=object)


class MixedWindowsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        old = make_parts(rng, 30, 300, 0.0, 0.1, 'Benign', 'Old')
        new = make_parts(rng, 10, 300, 0.3, 0.6, 'Benign', 'New')     # a benign collection flagged more often
        known = make_parts(rng, 20, 300, 1.0, 0.8, 'Alpha')
        unseen = make_parts(rng, 5, 300, -2.0, 0.3, 'Zeta')             # missed more often by the classifier
        self.reference = fit_reference(pd.concat([old[0][:3000], known[0][:500]]), FEATURES)

        def pool(parts_list, label):
            frame = pd.concat([p[0] for p in parts_list], ignore_index=True)
            probs, app, family, collection = (np.concatenate([p[i] for p in parts_list]) for i in range(1, 5))
            tags = {'capture': app, 'benign_set': collection, 'routine': np.arange(len(probs)) % 5 == 0}
            return TaggedPool(bin_indices(self.reference, frame), probs, np.full(len(probs), bool(label)),
                              family, app, tags)
        self.pools = {'benign': pool([old, new], 0), 'known': pool([known], 1), 'unseen': pool([unseen], 1)}
        self.settings = WindowSettings(size=500, piece_flows=50, share_min=0.1, share_max=0.3,
                                       decision_threshold=0.5, confidence=0.8)
        self.thresholds = calibrate_range(self.pools['benign'], self.pools['known'], self.reference, self.settings,
                                          bootstrap_windows=300, alpha=0.05, q_feat=0.99,
                                          rng=np.random.default_rng(4))

    def adware_pools(self):
        return {'benign': self.pools['benign'], 'known': self.pools['known'], 'substitute': self.pools['unseen']}

    # ----- batch construction ---------------------------------------------------------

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

    def test_tagged_pool_subset_keeps_tags(self):
        mask = self.pools['benign'].tags['benign_set'] == 'New'
        sub = self.pools['benign'].subset(mask)
        self.assertEqual(sub.n, int(mask.sum()))
        self.assertEqual(set(sub.tags['benign_set']), {'New'})
        np.testing.assert_array_equal(sub.tags['capture'], sub.app)

    def test_build_pools_tags_rows_uses_identity_and_keeps_labels_out_of_probability_input(self):
        rng = np.random.default_rng(6)
        frame = pd.DataFrame(rng.normal(size=(6, 3)), columns=FEATURES)
        metadata = pd.DataFrame({'app_id': ['x-b1', 'y-b1', 'x-a1', 'x-a1', 'x-z1', 'x-z1'],
                                 'family': ['Benign', 'Benign', 'Alpha', 'Alpha', 'Zeta', 'Zeta'],
                                 'benign_set': ['Benign2016', 'Benign2017', '', '', '', ''],
                                 'is_routine': [True, False, False, False, True, False]})
        batch = Batch(0, frame, pd.Series([0, 0, 1, 1, 1, 1]), metadata)
        seen_columns = []

        def probability(features):
            seen_columns.append(list(features.columns))
            return np.full(len(features), 0.5)
        pools = build_pools([batch], self.reference, probability, ['Zeta'], identity=lambda c: c.rsplit('-', 1)[1])
        self.assertEqual({k: p.n for k, p in pools.items()}, {'benign': 2, 'known': 2, 'unseen': 2})
        self.assertEqual(seen_columns, [FEATURES])
        self.assertEqual(set(pools['unseen'].family), {'Zeta'})
        self.assertEqual(list(pools['benign'].app), ['b1', 'b1'])                 # two captures, one package
        self.assertEqual(list(pools['benign'].tags['capture']), ['x-b1', 'y-b1'])
        self.assertEqual(list(pools['benign'].tags['benign_set']), ['Benign2016', 'Benign2017'])
        self.assertEqual(list(pools['unseen'].tags['routine']), [True, False])
        self.assertEqual(pools['benign'].n_apps, 1)

    # ----- normal traffic -------------------------------------------------------------

    def test_false_alarm_check_separates_calibration_rate_from_acceptance(self):
        normal = self.pools['benign'].subset(self.pools['benign'].tags['benign_set'] == 'Old')
        table, summary = false_alarm_check(normal, self.pools['known'], self.reference, self.settings, folds=4,
                                           bootstrap_windows=200, alpha=0.03, acceptance=0.5, q_feat=0.99,
                                           bound_confidence=0.95, seed=3)
        self.assertEqual(summary['test_batches'], len(table))
        self.assertGreater(len(table), 10)
        self.assertEqual(set(table.fold), {0, 1, 2, 3})
        self.assertEqual(summary['calibration_alpha'], 0.03)
        self.assertEqual(summary['acceptance_max_rate'], 0.5)
        self.assertEqual(summary['meets_acceptance'], summary['any_rate_upper_bound'] <= 0.5)
        self.assertEqual(summary['batches_needed_with_zero_alarms'], 5)        # judged against 0.5, not 0.03
        self.assertEqual(sum(g['batches'] for g in summary['by_group']), len(table))
        self.assertEqual(sum(g['alarms'] for g in summary['by_group']), summary['any_alarms'])
        self.assertTrue((table.unseen_flows == 0).all())
        self.assertTrue(table.adware_share.between(0.1, 0.3).all())
        self.assertLessEqual(table.benign_flows.sum(), normal.n)
        again, _ = false_alarm_check(normal, self.pools['known'], self.reference, self.settings, folds=4,
                                     bootstrap_windows=200, alpha=0.03, acceptance=0.5, q_feat=0.99,
                                     bound_confidence=0.95, seed=3)
        pd.testing.assert_frame_equal(table, again)
        _, strict = false_alarm_check(normal, self.pools['known'], self.reference, self.settings, folds=4,
                                      bootstrap_windows=200, alpha=0.03, acceptance=0.001, q_feat=0.99,
                                      bound_confidence=0.95, seed=3)
        self.assertFalse(strict['meets_acceptance'])
        self.assertEqual(strict['batches_needed_with_zero_alarms'], 2995)

    def test_frozen_normal_check_uses_one_set_of_thresholds_across_app_groups(self):
        table, summary = frozen_normal_check(self.pools['benign'], self.pools['known'], self.reference,
                                             self.thresholds, self.settings, groups=3, acceptance=0.05,
                                             bound_confidence=0.95, seed=8)
        self.assertEqual(set(table.app_group), {0, 1, 2})
        self.assertEqual(summary['batches'], len(table))
        self.assertEqual([g['batches'] for g in summary['by_group']],
                         [int((table.app_group == g).sum()) for g in range(3)])
        self.assertIn('nominal', summary['note'])

    # ----- paired substitution --------------------------------------------------------

    def test_adware_substitution_keeps_benign_rows_and_adware_count(self):
        table, summary = paired_substitution_check(self.adware_pools(), self.reference, self.thresholds,
                                                   self.settings, replace='known', fractions=[0.5, 1.0],
                                                   batches=8, seed=7, limits=LIMITS)
        control = table[table.fraction == 0].set_index('window')
        self.assertTrue((control.substituted_flows == 0).all())
        for level in (0.5, 1.0):
            treated = table[table.fraction == level].set_index('window')
            self.assertEqual(list(treated.index), list(control.index))
            np.testing.assert_array_equal(treated.benign_flows, control.benign_flows)
            np.testing.assert_array_equal(treated.adware_share, control.adware_share)
            adware = treated.known_adware_flows + treated.unseen_flows
            np.testing.assert_array_equal(treated.unseen_flows, np.round(level * adware).astype(int))
            np.testing.assert_array_equal(treated.substituted_flows, treated.unseen_flows)
        for row in summary:
            self.assertEqual(row['pairs'], 8)
            self.assertIsNone(row['exhausted_pool'])
            self.assertEqual(row['benign_flag_rate_rise_mean'], 0.0)   # identical benign rows
            self.assertEqual(row['alarms_when_degraded'] + row['alarms_when_not_degraded'], row['treated_alarms'])
            self.assertEqual(row['alarms_when_degraded'] + row['missed_degraded'], row['degraded_batches'])
            self.assertEqual(row['degraded_batches'] + row['not_degraded_batches'], row['pairs'])
            lo, hi = row['recall_drop_ci']
            self.assertLessEqual(lo, row['recall_drop_mean'])
            self.assertLessEqual(row['recall_drop_mean'], hi)
        strong = summary[-1]
        self.assertGreater(strong['recall_drop_mean'], 0.05)            # Zeta is missed more often
        self.assertEqual(strong['degraded_batches'], 8)
        self.assertGreater(strong['alarm_only_treated'], strong['alarm_only_control'])

    def test_benign_substitution_raises_the_benign_flag_rate(self):
        pools = benign_shift_pools(self.pools, ['New'])
        table, summary = paired_substitution_check(pools, self.reference, self.thresholds, self.settings,
                                                   replace='benign', fractions=[0.25, 1.0], batches=6, seed=9,
                                                   limits=LIMITS)
        control = table[table.fraction == 0].set_index('window')
        for level in (0.25, 1.0):
            treated = table[table.fraction == level].set_index('window')
            np.testing.assert_array_equal(treated.adware_share, control.adware_share)
            np.testing.assert_array_equal(treated.known_adware_flows, control.known_adware_flows)
            np.testing.assert_array_equal(treated.substituted_flows, np.round(level * treated.benign_flows).astype(int))
            self.assertTrue((treated.unseen_flows == 0).all())
        full = summary[-1]
        self.assertEqual(full['recall_drop_mean'], 0.0)                 # identical adware rows
        self.assertGreater(full['benign_flag_rate_rise_mean'], 0.05)
        self.assertGreater(full['benign_flag_rate_treated_pooled'], full['benign_flag_rate_control_pooled'])
        self.assertEqual(full['degraded_batches'], 6)

    def test_common_prefix_when_a_pool_runs_out_and_zero_pairs(self):
        small = dict(self.adware_pools(), substitute=self.pools['unseen'].subset(np.arange(self.pools['unseen'].n) < 300))
        _, summary = paired_substitution_check(small, self.reference, self.thresholds, self.settings,
                                               replace='known', fractions=[0.25, 1.0], batches=20, seed=7)
        quarter, full = summary
        self.assertEqual(quarter['pairs'], full['pairs'])                # one common prefix for every level
        self.assertEqual(full['pairs'], full['completed_pairs'])
        self.assertLess(full['completed_pairs'], quarter['completed_pairs'])
        self.assertEqual(full['exhausted_pool'], 'substitute')
        empty = dict(self.adware_pools(), substitute=self.pools['unseen'].subset(np.zeros(self.pools['unseen'].n, bool)))
        table, summary = paired_substitution_check(empty, self.reference, self.thresholds, self.settings,
                                                   replace='known', fractions=[0.5], batches=5, seed=7)
        self.assertEqual(summary[0]['pairs'], 0)
        self.assertEqual(summary[0]['exhausted_pool'], 'substitute')
        with self.assertRaisesRegex(ValueError, 'unique'):
            paired_substitution_check(self.adware_pools(), self.reference, self.thresholds, self.settings,
                                      replace='known', fractions=[0.5, 0.5], batches=5, seed=7)

    # ----- scheduled replay -----------------------------------------------------------

    def test_replay_records_actual_shares(self):
        table, _ = scheduled_replay(self.pools, self.reference, self.thresholds, self.settings,
                                    [{'batches': 10, 'unseen_fraction': 0.25}], seed=5)
        adware = table.known_adware_flows + table.unseen_flows
        np.testing.assert_allclose(table.adware_share, adware / table.flows)
        np.testing.assert_allclose(table.adware_share, table.drawn_adware_share, atol=1 / 500)
        np.testing.assert_array_equal(table.unseen_flows, np.round(0.25 * adware).astype(int))
        np.testing.assert_allclose(table.unseen_flow_share, table.unseen_flows / table.flows)

    def test_scheduled_replay_follows_schedule_and_detects_a_strong_unseen_family(self):
        schedule = [{'batches': 8, 'unseen_fraction': 0.0}, {'batches': 8, 'unseen_fraction': 1.0}]
        table, stopped = scheduled_replay(self.pools, self.reference, self.thresholds, self.settings, schedule,
                                          seed=5)
        self.assertFalse(stopped)
        self.assertEqual(list(table.window), list(range(16)))
        self.assertTrue((table[table.unseen_fraction == 0].unseen_flows == 0).all())
        with_unseen = table[table.unseen_fraction > 0]
        self.assertTrue((with_unseen.known_adware_flows == 0).all())
        self.assertGreater(with_unseen.alarm_any.mean(), 0.5)

    def test_scheduled_replay_stops_when_a_pool_runs_out(self):
        table, stopped = scheduled_replay(self.pools, self.reference, self.thresholds, self.settings,
                                          [{'batches': 1000, 'unseen_fraction': 1.0}], seed=5)
        self.assertTrue(stopped)
        self.assertLessEqual(table.unseen_flows.sum(), self.pools['unseen'].n)

    def test_onset_uses_actual_unseen_flows(self):
        rows = []
        for window, (fraction, unseen, alarm) in enumerate([(0, 0, False), (0, 0, True), (0.01, 0, True),
                                                           (0.01, 3, False), (0.01, 2, True)]):
            rows.append({'window': window, 'unseen_fraction': fraction, 'unseen_flows': unseen,
                         'alarm_any': alarm, **{f'alarm_{s}': alarm for s in ('psi', 'flag', 'uncertain')},
                         'f1': 0.5, 'confusion_matrix': [[90, 0], [5, 5]]})
        summary = replay_summary(pd.DataFrame(rows), False, 100)
        # Window 2 asked for unseen flows but rounded to none, so the onset is window 3.
        self.assertEqual(summary['before_unseen']['batches'], 3)
        self.assertEqual(summary['before_unseen']['any_alarms'], 2)
        self.assertEqual(summary['with_unseen']['batches'], 2)
        self.assertEqual(summary['first_post_onset_alarm']['onset_window'], 3)
        self.assertEqual(summary['first_post_onset_alarm']['delay_windows'], 1)

    def test_pool_report(self):
        report = pool_report(self.pools, 0.5)
        self.assertEqual(set(report['unseen_recall_by_capture']), set(self.pools['unseen'].tags['capture']))
        self.assertGreater(report['benign_flag_rate_by_collection']['New'],
                           report['benign_flag_rate_by_collection']['Old'])
        self.assertEqual(set(report['flag_rate_by_routine']['known']), {'routine', 'non_routine'})


class ConfigTest(unittest.TestCase):
    def test_committed_config_is_valid(self):
        config = load_config(DEFAULT_CONFIG)
        self.assertEqual(config['classifier']['decision_threshold'], 0.2)
        for name in ('windows.adware_share', 'degradation_limits', 'false_alarm_check.acceptance_max_rate'):
            self.assertIn(name, config['placeholders'])
        self.assertEqual(config['degradation_limits'], LIMITS)
        self.assertTrue(config['inputs']['app_groups'].endswith('app_groups_v3.json'))
        self.assertEqual(config['detector']['calibration_alpha'], 0.05)
        self.assertEqual(config['false_alarm_check']['acceptance_max_rate'], 0.05)

    def test_invalid_settings_are_rejected(self):
        base = load_config(DEFAULT_CONFIG)
        cases = [('windows', 'size', 0), ('classifier', 'decision_threshold', 1.5),
                 ('false_alarm_check', 'folds', 1), ('degradation_limits', 'recall_drop', 0),
                 ('degradation_limits', 'benign_flag_rate_rise', 1.5), ('detector', 'calibration_alpha', 0),
                 ('false_alarm_check', 'acceptance_max_rate', 2), ('paired_check', 'unseen_fractions', [0.5, 0.5]),
                 ('benign_shift_check', 'fractions', []), ('benign_shift_check', 'shifted_benign_sets', []),
                 ('frozen_normal_check', 'app_groups', 0)]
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
        config['replay']['schedule'] = [{'batches': 5, 'unseen_fraction': 0.0}, {'batches': 5, 'unseen_fraction': 0.5},
                                        {'batches': 5, 'unseen_fraction': 0.0}]
        with self.assertRaisesRegex(ValueError, 'return'):
            validate(config)
        config = copy.deepcopy(base)
        del config['detector']['calibration_alpha']
        config['detector']['false_alarm_target'] = 0.05          # the old, ambiguous name is no longer read
        with self.assertRaisesRegex(ValueError, 'missing setting: detector.calibration_alpha'):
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
