"""Fast regression check of the whole replay loop on a small deterministic fixture.

Every strategy runs under both policies (scheduled, alarm-triggered) with the frozen-detector monitor.
The fixture includes a delayed label release, detector alarms, and effective updates. The expected
outputs (event order, update counts, confusion matrices, thresholds) are stored in
tests/expected/replay_regression.json. Every run recomputes them with the current code and no cache,
and timings are never compared. The full-size experiments stay out of this fast path.

After an intended behavior change, regenerate the file and review its diff before committing:

    CSE542_UPDATE_EXPECTED=1 python3 -m unittest tests.test_replay_regression
"""
import json
import os
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from drift_detection.drift_psi import fit_reference
from pipeline.mixed_windows import WindowSettings
from pipeline.update_policies import AlarmPolicy, DetectorMonitor, bins_for
from pipeline.update_strategies import STRATEGIES, ScheduledPolicy, build_plan, make_strategy, run_strategy

try:                                    # `unittest discover -s tests` puts tests/ on sys.path
    from test_update_strategies import PHASES, group
except ImportError:                     # `python3 -m unittest tests.test_replay_regression`
    from tests.test_update_strategies import PHASES, group

EXPECTED = Path(__file__).resolve().parent / 'expected' / 'replay_regression.json'
UPDATE_ENV = 'CSE542_UPDATE_EXPECTED'
NAMES = ['f0', 'f1', 'f2']
DELAY = 2
POLICIES = ('scheduled', 'alarm')


def fixture():
    """Synthetic groups (as in the step-2 tests), a plan with delayed labels, and the detector inputs."""
    rng = np.random.default_rng(0)
    replay = group(rng, [(40, 100, 0.0, 0, 'Benign', 'Old'), (20, 100, 0.0, 0, 'Benign', 'New'),
                         (20, 100, 3.0, 1, 'Alpha', ''), (10, 100, -3.0, 1, 'Zeta', '')])
    train = group(rng, [(30, 100, 0.0, 0, 'Benign', 'Old'), (10, 100, 3.0, 1, 'Alpha', '')])
    calibration = group(rng, [(30, 100, 0.0, 0, 'Benign', 'Old'), (10, 100, 3.0, 1, 'Alpha', '')])
    reference = fit_reference(pd.DataFrame(train.X, columns=NAMES), NAMES)
    settings = WindowSettings(size=200, piece_flows=20, share_min=0.1, share_max=0.3,
                              decision_threshold=0.5, confidence=0.8)
    plan = build_plan(replay, settings, PHASES, unseen_families=['Zeta'], shifted_benign_sets=['New'],
                      labels_per_batch=40, delay=DELAY, seed=1)
    return {'replay': replay, 'train': train, 'calibration': calibration, 'reference': reference,
            'settings': settings, 'plan': plan, 'replay_bins': bins_for(reference, replay.X, NAMES),
            'calibration_bins': bins_for(reference, calibration.X, NAMES)}


def replay_once(f, name, policy_name):
    model = RandomForestClassifier(n_estimators=5, max_depth=6, random_state=0).fit(f['train'].X, f['train'].y)
    strategy = make_strategy(name, model, new_trees=3, n_jobs=1)
    policy = ScheduledPolicy(4) if policy_name == 'scheduled' else AlarmPolicy(cooldown=2)
    monitor = DetectorMonitor(f['reference'], f['replay_bins'], f['calibration'], f['calibration_bins'],
                              f['settings'], bootstrap_windows=100, alpha=0.05, q_feat=0.99, seed=3, recalibrate=True)
    return run_strategy(strategy, f['plan'], f['replay'], f['train'].X, f['train'].y, threshold=0.5,
                        policy=policy, monitor=monitor)


def summarize(plan, rows, log):
    """Order of events within the replay, update counts and per-batch results; no timings."""
    updates = {u['after_batch']: u for u in log}
    events = []
    for row in rows:
        t = row['batch']
        detector = row['detector']
        if detector['alarm']:
            events.append([t, 'alarm', [k for k in ('alarm_psi', 'alarm_flag', 'alarm_uncertain') if detector[k]]])
        released = len(plan.released_after(t))
        if released:
            events.append([t, 'labels released', released])
        if t in updates:
            u = updates[t]
            effective = bool(u['training_rows'] > 0 and u.get('changed', True))
            events.append([t, 'update', u['action'], u['new_labels'], u['training_rows'], effective])
    performed = [u for u in log if u['training_rows'] > 0]
    return {'events': events,
            'opportunities': len(log),
            'updates_performed': len(performed),
            'effective_updates': sum(bool(u.get('changed', True)) for u in performed),
            'confusion_matrices': [row['confusion_matrix'] for row in rows],
            'thresholds': [row['threshold'] for row in rows],
            'trees': [row['trees'] for row in rows]}


def compute():
    f = fixture()
    return {f'{name}/{policy}': summarize(f['plan'], *replay_once(f, name, policy)[:2])
            for name in STRATEGIES for policy in POLICIES}


class ReplayRegressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.got = json.loads(json.dumps(compute()))          # tuples -> lists, as stored
        if os.environ.get(UPDATE_ENV) == '1':
            EXPECTED.parent.mkdir(parents=True, exist_ok=True)
            EXPECTED.write_text(json.dumps(cls.got, indent=1) + '\n')

    def test_outputs_match_the_expected_file(self):
        if not EXPECTED.exists():
            self.fail(f'{EXPECTED} is missing; create it with {UPDATE_ENV}=1')
        expected = json.loads(EXPECTED.read_text())
        self.assertEqual(sorted(expected), sorted(self.got))
        for run in expected:
            for key in expected[run]:
                with self.subTest(run=run, output=key):
                    self.assertEqual(expected[run][key], self.got[run][key],
                                     f'{run} {key} changed; if intended, regenerate with {UPDATE_ENV}=1 and review')

    def test_fixture_covers_delayed_labels_alarms_and_effective_updates(self):
        first_release = min(e[0] for run in self.got.values() for e in run['events'] if e[1] == 'labels released')
        self.assertEqual(first_release, DELAY)              # labels of batch 0 arrive after batch DELAY
        for name in STRATEGIES:
            alarm_run = self.got[f'{name}/alarm']
            self.assertTrue(any(e[1] == 'alarm' for e in alarm_run['events']), name)
            updates = [e for e in alarm_run['events'] if e[1] == 'update']
            alarms = {e[0] for e in alarm_run['events'] if e[1] == 'alarm'}
            self.assertTrue(all(e[0] in alarms for e in updates), name)    # only alarms open opportunities
            if name != 'keep':
                self.assertGreater(alarm_run['effective_updates'], 0, name)
                self.assertGreater(self.got[f'{name}/scheduled']['effective_updates'], 0, name)


if __name__ == '__main__':
    unittest.main()
