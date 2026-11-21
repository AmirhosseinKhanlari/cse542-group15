"""Tests for step 2: alarm-triggered update opportunities and the detector monitor."""
import copy
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from drift_detection.drift_psi import fit_reference
from pipeline.experiment_config import DEFAULT_ALARM_CONFIG, load_alarm_config, validate_alarm
from pipeline.mixed_windows import WindowSettings
from pipeline.update_policies import AlarmPolicy, DetectorMonitor, bins_for
from pipeline.update_strategies import ScheduledPolicy, build_plan, make_strategy, run_strategy

try:                                    # `unittest discover -s tests` puts tests/ on sys.path
    from test_update_strategies import PHASES, group
except ImportError:                     # `python3 -m unittest tests.test_update_policies`
    from tests.test_update_strategies import PHASES, group

NAMES = ['f0', 'f1', 'f2']


class AlarmPolicyTest(unittest.TestCase):
    def test_cooldown_counts_from_the_last_performed_update(self):
        policy = AlarmPolicy(cooldown=3)
        self.assertFalse(policy.opportunity(0, None))
        self.assertFalse(policy.opportunity(0, {'alarm': False}))
        self.assertTrue(policy.opportunity(1, {'alarm': True}))
        policy.done(1, performed=False)                  # a skipped update does not start the cooldown
        self.assertTrue(policy.opportunity(2, {'alarm': True}))
        policy.done(2, performed=True)
        self.assertFalse(policy.opportunity(4, {'alarm': True}))
        self.assertTrue(policy.opportunity(5, {'alarm': True}))
        with self.assertRaises(ValueError):
            AlarmPolicy(cooldown=0)


class DetectorMonitorTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.replay = group(rng, [(40, 100, 0.0, 0, 'Benign', 'Old'), (20, 100, 0.0, 0, 'Benign', 'New'),
                                  (20, 100, 3.0, 1, 'Alpha', ''), (10, 100, -3.0, 1, 'Zeta', '')])
        self.train = group(rng, [(30, 100, 0.0, 0, 'Benign', 'Old'), (10, 100, 3.0, 1, 'Alpha', '')])
        self.calibration = group(rng, [(30, 100, 0.0, 0, 'Benign', 'Old'), (10, 100, 3.0, 1, 'Alpha', '')])
        self.reference = fit_reference(pd.DataFrame(self.train.X, columns=NAMES), NAMES)
        self.settings = WindowSettings(size=200, piece_flows=20, share_min=0.1, share_max=0.3,
                                       decision_threshold=0.5, confidence=0.8)
        self.plan = build_plan(self.replay, self.settings, PHASES, unseen_families=['Zeta'],
                               shifted_benign_sets=['New'], labels_per_batch=40, delay=1, seed=1)
        self.replay_bins = bins_for(self.reference, self.replay.X, NAMES)
        self.calibration_bins = bins_for(self.reference, self.calibration.X, NAMES)

    def model(self):
        return RandomForestClassifier(n_estimators=5, max_depth=6, random_state=0).fit(self.train.X, self.train.y)

    def monitor(self, recalibrate=True):
        return DetectorMonitor(self.reference, self.replay_bins, self.calibration, self.calibration_bins,
                               self.settings, bootstrap_windows=100, alpha=0.05, q_feat=0.99, seed=3,
                               recalibrate=recalibrate)

    def run_policy(self, name, policy, monitor):
        strategy = make_strategy(name, self.model(), new_trees=3, n_jobs=1)
        rows, log, _ = run_strategy(strategy, self.plan, self.replay, self.train.X, self.train.y, threshold=0.5,
                                    policy=policy, monitor=monitor)
        return strategy, rows, log

    def test_monitor_does_not_change_predictions(self):
        plain, _, _ = run_strategy(make_strategy('keep', self.model(), new_trees=1, n_jobs=1), self.plan,
                                   self.replay, self.train.X, self.train.y, threshold=0.5, interval=4)
        _, watched, _ = self.run_policy('keep', ScheduledPolicy(4), self.monitor())
        self.assertEqual([r['confusion_matrix'] for r in plain], [r['confusion_matrix'] for r in watched])
        self.assertTrue(all({'alarm', 'flag_rate', 'uncertain', 'psi_k'} <= set(r['detector']) for r in watched))

    def test_unseen_family_raises_alarms_that_trigger_updates(self):
        monitor = self.monitor()
        strategy, rows, log = self.run_policy('full_retrain', AlarmPolicy(cooldown=2), monitor)
        alarms = {r['batch'] for r in rows if r['detector']['alarm']}
        self.assertTrue(any(r['detector']['alarm'] for r in rows if r['phase'] == 'unseen'))
        self.assertTrue(all(u['after_batch'] in alarms for u in log))          # only alarms open opportunities
        performed = [u['after_batch'] for u in log if u['training_rows']]
        self.assertTrue(all(b - a >= 2 for a, b in zip(performed, performed[1:])))   # cooldown respected
        self.assertEqual(monitor.calibrations, 1 + len(performed))           # recalibrated after each update
        self.assertEqual(monitor.recalibrations, len(performed))
        self.assertGreater(monitor.initial_calibration_seconds, 0)
        self.assertTrue(all(u['trigger'] == 'alarm' for u in log))

    def test_unchanged_threshold_retune_does_not_recalibrate_or_restart_cooldown(self):
        monitor = self.monitor()
        policy = AlarmPolicy(cooldown=2)
        strategy, _, log = self.run_policy('retune_threshold', policy, monitor)
        changed = [u for u in log if u['training_rows'] and u['changed']]
        self.assertEqual(monitor.recalibrations, len(changed))
        if changed:
            self.assertEqual(policy.last_update, changed[-1]['after_batch'])

    def test_keep_never_recalibrates_and_recalibration_can_be_off(self):
        monitor = self.monitor()
        _, _, log = self.run_policy('keep', AlarmPolicy(cooldown=2), monitor)
        self.assertEqual(monitor.calibrations, 1)
        off = self.monitor(recalibrate=False)
        _, _, log = self.run_policy('incremental', ScheduledPolicy(4), off)
        self.assertGreater(sum(u['training_rows'] > 0 for u in log), 0)
        self.assertEqual(off.calibrations, 1)

    def test_calibration_uses_the_strategy_threshold(self):
        strategy = make_strategy('keep', self.model(), new_trees=1, n_jobs=1)
        strategy.threshold = 0.5
        monitor = self.monitor()
        monitor.calibrate(strategy)
        first = monitor.thresholds
        strategy.threshold = 0.05                    # flags far more flows, so the normal flag-rate range moves up
        monitor.calibrate(strategy)
        self.assertGreater(monitor.thresholds.flag_lo, first.flag_lo)


class AlarmConfigTest(unittest.TestCase):
    def test_committed_config_is_valid(self):
        base, update, alarm = load_alarm_config(DEFAULT_ALARM_CONFIG)
        self.assertEqual(alarm['policy']['cooldown_batches'], 10)
        self.assertTrue(alarm['detector']['recalibrate_after_update'])
        self.assertEqual(update['schedule']['interval_batches'], 20)

    def test_invalid_settings_are_rejected(self):
        _, _, alarm = load_alarm_config(DEFAULT_ALARM_CONFIG)
        for section, key, value in (('policy', 'cooldown_batches', 0), ('detector', 'recalibrate_after_update', 'yes')):
            bad = copy.deepcopy(alarm)
            bad[section][key] = value
            with self.assertRaises(ValueError):
                validate_alarm(bad)
        bad = copy.deepcopy(alarm)
        bad['placeholders'] = None
        with self.assertRaisesRegex(ValueError, 'placeholders must be a list'):
            validate_alarm(bad)
        bad = copy.deepcopy(alarm)
        del bad['policy']
        with self.assertRaisesRegex(ValueError, 'missing setting: policy.cooldown_batches'):
            validate_alarm(bad)


if __name__ == '__main__':
    unittest.main()
