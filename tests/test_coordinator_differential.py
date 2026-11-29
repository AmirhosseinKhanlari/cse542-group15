"""Differential tests: the shared coordinator against the existing `run_strategy` on identical inputs.

Fixtures are the existing ones of tests/test_update_strategies.py, test_update_policies.py and
test_validation_gate.py. For every strategy (keep, incremental, full_retrain, retune_threshold, gated_retrain) and
both policies (scheduled; alarm with the existing DetectorMonitor, with and without recalibration) the coordinator
must reproduce run_strategy's per-batch rows (batch order, phase, opportunities so far, trees, threshold, confusion
matrices, per-app counts with released-label flags, detector signals), its update log (opportunities, skipped
opportunities, labels released / new, consumption, gate decisions, trees after) and bitwise-equal probabilities.
Timings are excluded.
"""
import copy
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from drift_detection.drift_psi import fit_reference
from pipeline.kernel.coordinator import Coordinator
from pipeline.kernel.labels import HistoricalReference, LabelFlow, LabelStore
from pipeline.kernel.adapters import MemorySink
from pipeline.kernel.reference import (DetectorMonitorAdapter, ReplayPlanLabelSource, ReplayPlanSource, StrategyModel,
                                       StrategyUpdater, run_strategy_log, run_strategy_rows)
from pipeline.mixed_windows import WindowSettings
from pipeline.update_policies import AlarmPolicy, DetectorMonitor, bins_for
from pipeline.update_strategies import ScheduledPolicy, build_plan, make_strategy, run_strategy
from pipeline.validation_gate import GateCriteria, GatedRetrain
from tests.test_update_strategies import PHASES, group

VOLATILE = ('seconds', 'wall_seconds', 'fit_seconds', 'materialize_seconds')
NAMES = ['f0', 'f1', 'f2']


def strip(log):
    return [{k: v for k, v in entry.items() if k not in VOLATILE} for entry in log]


def coordinated(strategy, plan, data, train, threshold, policy, monitor=None):
    model = StrategyModel(strategy, threshold)
    flow = LabelFlow(ReplayPlanLabelSource(plan, data), LabelStore(plan.delay), lookup=lambda rows: data.X[rows])
    sink = MemorySink()
    coord = Coordinator(ReplayPlanSource(plan, data), model, sink=sink, labels=flow,
                        monitor=DetectorMonitorAdapter(monitor) if monitor is not None else None,
                        policy=policy, updater=StrategyUpdater(strategy),
                        history=HistoricalReference.from_arrays(train.X, train.y))
    result = coord.run()
    return (run_strategy_rows(result, sink.outputs, plan, data, flow.store), run_strategy_log(result),
            np.concatenate([o.score for o in sink.outputs]), result)


class CoordinatorMatchesRunStrategy(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.replay = group(rng, [(40, 100, 0.0, 0, 'Benign', 'Old'), (20, 100, 0.0, 0, 'Benign', 'New'),
                                  (20, 100, 3.0, 1, 'Alpha', ''), (10, 100, -3.0, 1, 'Zeta', '')])
        self.train = group(rng, [(30, 100, 0.0, 0, 'Benign', 'Old'), (10, 100, 3.0, 1, 'Alpha', '')])
        self.calibration = group(rng, [(30, 100, 0.0, 0, 'Benign', 'Old'), (10, 100, 3.0, 1, 'Alpha', '')])
        self.settings = WindowSettings(size=200, piece_flows=20, share_min=0.1, share_max=0.3, decision_threshold=0.5,
                                       confidence=0.8)
        self.plan = build_plan(self.replay, self.settings, PHASES, unseen_families=['Zeta'],
                               shifted_benign_sets=['New'], labels_per_batch=40, delay=2, seed=1)
        self.reference = fit_reference(pd.DataFrame(self.train.X, columns=NAMES), NAMES)
        self.replay_bins = bins_for(self.reference, self.replay.X, NAMES)
        self.calibration_bins = bins_for(self.reference, self.calibration.X, NAMES)

    def forest(self):
        return RandomForestClassifier(n_estimators=5, max_depth=6, random_state=0).fit(self.train.X, self.train.y)

    def monitor(self, recalibrate):
        return DetectorMonitor(self.reference, self.replay_bins, self.calibration, self.calibration_bins,
                               self.settings, bootstrap_windows=60, alpha=0.05, q_feat=0.99, seed=3,
                               recalibrate=recalibrate)

    def strategy(self, name):
        if name == 'gated_retrain':
            loose = GateCriteria(min_adware_flows=20, min_benign_flows=20, min_adware_packages=1, min_benign_packages=1,
                                 min_recall_gain=0.0, max_fpr_increase=0.5, confidence=None)
            return GatedRetrain(self.forest(), loose, validation_fraction=0.4, n_jobs=1)
        return make_strategy(name, self.forest(), new_trees=3, n_jobs=1)

    def compare(self, name, make_policy, monitor_args=None):
        expected_probs = []
        old = self.strategy(name)
        monitor = self.monitor(*monitor_args) if monitor_args is not None else None
        rows, log, _ = run_strategy(old, self.plan, self.replay, self.train.X, self.train.y, threshold=0.5,
                                    policy=make_policy(), monitor=monitor, probabilities=expected_probs)
        new = self.strategy(name)
        monitor = self.monitor(*monitor_args) if monitor_args is not None else None
        got_rows, got_log, got_probs, result = coordinated(new, self.plan, self.replay, self.train, 0.5, make_policy(),
                                                           monitor)
        self.assertEqual(got_rows, rows, name)
        self.assertEqual(strip(got_log), strip(log), name)
        np.testing.assert_array_equal(got_probs, np.concatenate(expected_probs))
        self.assertEqual(old.trees, new.trees)
        self.assertEqual(old.threshold, new.threshold)
        effective = sum(1 for u in log if u['training_rows'] and u.get('changed', True))
        self.assertEqual(len(result['model_versions']) - 1, effective)
        return log, result

    def test_scheduled_policy_every_strategy(self):
        for name in ('keep', 'incremental', 'full_retrain', 'retune_threshold', 'gated_retrain'):
            with self.subTest(name=name):
                log, _ = self.compare(name, lambda: ScheduledPolicy(3))
                self.assertTrue(log)

    def test_alarm_policy_with_detector_monitor(self):
        for name in ('keep', 'full_retrain', 'retune_threshold', 'gated_retrain'):
            for recalibrate in (True, False):
                with self.subTest(name=name, recalibrate=recalibrate):
                    self.compare(name, lambda: AlarmPolicy(cooldown=2), (recalibrate,))

    def test_fixture_exercises_every_decision_path(self):
        log, result = self.compare('full_retrain', lambda: AlarmPolicy(cooldown=2), (True,))
        self.assertTrue(any(e['signals']['alarm'] for e in result['events']))
        self.assertTrue(any(u['action'].startswith('skipped') for u in log))      # opportunity without new labels
        self.assertTrue(any(u['training_rows'] for u in log))
        log, _ = self.compare('gated_retrain', lambda: ScheduledPolicy(3))
        self.assertTrue(any(u.get('gate', {}).get('accepted') for u in log))
        self.assertTrue(any('gate' in u and not u['gate']['accepted'] for u in log))
        log, result = self.compare('retune_threshold', lambda: ScheduledPolicy(3))
        unchanged = [u for u in log if u['training_rows'] and not u.get('changed', True)]
        self.assertTrue(unchanged)                                               # trained, predictions unchanged
        self.assertEqual(len(result['model_versions']) - 1, sum(1 for u in log if u['training_rows'] and u['changed']))

    def test_gate_validation_isolation_is_preserved(self):
        log, _ = self.compare('gated_retrain', lambda: ScheduledPolicy(3))
        gates = [u['gate'] for u in log if 'gate' in u]
        self.assertTrue(gates)
        for g in gates:                                        # validation rows never train the candidate
            if g.get('candidate_training_rows'):
                self.assertLess(g['candidate_training_rows'] - len(self.train.y), g['released_labels'])


if __name__ == '__main__':
    unittest.main()
