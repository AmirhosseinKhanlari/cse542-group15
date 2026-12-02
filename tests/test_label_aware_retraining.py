"""Label timing on the normal coordinator ordering; no CESNET files needed."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import yaml

from experiments import label_aware_retraining as study
from experiments.label_aware_retraining import LabelCount, OnsetAlarm, PendingAlarm
from pipeline.kernel.adapt import CooldownAfterAttempt, SuspendOnFailedRecalibration
from pipeline.kernel.adapters import MemorySink
from pipeline.kernel.contracts import Batch, Output, Release
from pipeline.kernel.coordinator import Coordinator
from pipeline.kernel.labels import LabelFlow, LabelStore


def released(t, origin, rows):
    return Release(t, origin, rows, rows.astype(np.uint32), np.ones(len(rows), dtype=np.int16),
                   np.full(len(rows), origin, dtype=np.int64))


def admit(store, t, count):
    rows = np.arange(count) + 100 * t
    store.admit(released(t, t - store.delay, rows), None)


class LabelTimingTest(unittest.TestCase):
    def test_failed_admission_refuses_immediate_and_pending_before_loading_stream_labels(self):
        w = SimpleNamespace(feature_columns=lambda _: ['feature'], workload_id='w', manifest={'content_id': 'c'},
                            spec={'labels': {'delay_batches': 2}}, schedule=np.array([[0, 0], [1, 1]]))
        model = {'sha256': 'model', 'settings': {'task': 'CATEGORY', 'feature_set': 'B'}}
        calibration = {'config': yaml.safe_load(study.FINAL_SETTINGS.read_text())['drift'], 'monitor_key': 'key',
                       'provenance': {'model_sha256': 'model', 'content_id': 'c'}, 'holdout_null_check': {'rate': .08}}
        with (tempfile.TemporaryDirectory() as tmp, patch.object(study, 'Workload', return_value=w),
              patch.object(study.training, 'load', return_value=(None, model)),
              patch.object(study.monitor, 'load', return_value=(None, None, calibration)),
              patch.object(study, 'LabelOracle') as labels):
            for name in ('C', 'E-100', 'E-250', 'E-500'):
                self.assertIsNone(study.run_cell(Path(tmp), None, None, None, name))
                record = json.loads((Path(tmp) / name / 'run.json').read_text())
                self.assertEqual(record['status'], 'refused')
                self.assertTrue(record['admission']['enforced'])
                self.assertNotIn('updates', record)
            labels.assert_not_called()

    def test_pending_counts_origin_at_alarm_but_not_older_flows_released_later(self):
        store = LabelStore(delay=2)
        policy = PendingAlarm(store, threshold=3, cooldown=3)
        for t, n, alarm, expected in [(3, 10, True, False), (4, 10, True, False),
                                       (5, 2, True, False), (6, 1, False, True)]:
            admit(store, t, n)
            self.assertEqual(policy.opportunity(t, {'alarm': alarm}), expected)
            self.assertEqual(policy.pending, 3)
        store.mark_consumed()
        policy.done(6, True)
        self.assertEqual(policy.anchors, {6: 3})
        self.assertIsNone(policy.pending)
        for t in (7, 8, 9, 10, 11):
            admit(store, t, 5)
            ready = policy.opportunity(t, {'alarm': t <= 9})
            self.assertEqual(policy.pending, None if t < 9 else 9)
            self.assertEqual(ready, t == 11)

    def test_label_count_uses_unconsumed_releases_and_counts_during_cooldown(self):
        store = LabelStore(delay=2)
        policy = LabelCount(store, threshold=4, cooldown=3)
        for t, count, ready in [(2, 3, False), (3, 2, True), (4, 5, False), (5, 0, False),
                                (6, 2, True), (7, 0, False), (8, 1, False), (9, 1, False)]:
            admit(store, t, count)
            self.assertEqual(policy.opportunity(t, {'alarm': False}), ready)
            if ready:
                store.mark_consumed()
                policy.done(t, True)
        self.assertEqual(store.unconsumed_count(), 2)

    def test_attempt_cooldown_resets_pending_even_if_candidate_was_rejected(self):
        store = LabelStore(delay=1)
        wait = PendingAlarm(store, threshold=1, cooldown=2)
        wrapped = CooldownAfterAttempt(wait, SimpleNamespace(last_fitted=True))
        admit(store, 1, 5)
        self.assertFalse(wrapped.opportunity(1, {'alarm': True}))
        admit(store, 2, 1)
        self.assertTrue(wrapped.opportunity(2, {'alarm': False}))
        wrapped.done(2, False)
        self.assertIsNone(wait.pending)
        self.assertFalse(wrapped.opportunity(3, {'alarm': True}))
        self.assertIsNone(wait.pending)
        self.assertFalse(wrapped.opportunity(4, {'alarm': True}))
        self.assertEqual(wait.pending, 4)

    def test_suspension_blocks_pending_decision_and_oracle_fires_only_once(self):
        store = LabelStore(delay=1)
        monitor = SimpleNamespace(recalibrations=[])
        wrapped = SuspendOnFailedRecalibration(PendingAlarm(store, 1, 2), monitor, limit=0.075)
        oracle = OnsetAlarm(PendingAlarm(store, 1, 2), onset=1)
        admit(store, 1, 1)
        self.assertFalse(wrapped.opportunity(1, {'alarm': True}))
        self.assertFalse(oracle.opportunity(1, None))
        admit(store, 2, 1)
        monitor.recalibrations.append({'holdout_null_check': {'rate': 0.10}})
        self.assertFalse(wrapped.opportunity(2, {'alarm': True}))
        self.assertTrue(oracle.opportunity(2, None))
        oracle.done(2, True)
        for t in (3, 4, 5):
            admit(store, t, 10)
            self.assertFalse(oracle.opportunity(t, {'alarm': True}))

    def test_incumbent_serves_through_qualifying_release_batch(self):
        class Source:
            def planned_rows(self, t):
                return np.array([t]) if t >= 0 else np.empty(0, dtype=int)

            def release(self, t):
                return released(t, t - 2, self.planned_rows(t - 2))

        class Model:
            version = 0

            def predict(self, batch):
                return Output(np.array([self.version]), np.ones(1))

            def digest(self, output):
                return '00'

            def version_info(self):
                return {'v': self.version}

            def state(self):
                return {}

        class Updater:
            def update(self, context):
                view = context.store.available()
                if int(view.groups.max()) != context.t - context.store.delay:
                    raise AssertionError('refit did not receive exactly the released prefix')
                context.model.version += 1
                return {'action': 'test refit', 'training_rows': len(view), 'consumed': True}

        store = LabelStore(2)
        policy = PendingAlarm(store, threshold=2, cooldown=3)
        sink = MemorySink()
        alarm = SimpleNamespace(start=lambda model: None, model_changed=lambda model: None,
                                observe=lambda b, out, ctx: {'alarm': b.t in (2, 3, 4, 7, 8, 9)})
        batches = [Batch(t, 'day', np.array([t]), np.array([t], np.uint32), np.array([[1.0]])) for t in range(14)]
        result = Coordinator(batches, Model(), labels=LabelFlow(Source(), store), policy=policy,
                             monitor=alarm, updater=Updater(), sink=sink).run()
        self.assertEqual(policy.anchors, {5: 2, 11: 8})
        self.assertEqual([item['from_batch'] for item in result['model_versions']], [0, 6, 12])
        self.assertEqual([int(out.prediction[0]) for out in sink.outputs], [0] * 6 + [1] * 6 + [2] * 2)
