import unittest

import numpy as np
import pandas as pd

from drift_detection.drift_psi import alarms, calibrate, fit_reference
from pipeline.classifier import BaselineClassifier
from pipeline.drift_adapter import CalibratedDriftAdapter, measure_window
from pipeline.interfaces import Batch
from pipeline.mocks import MockDecisionEngine
from pipeline.orchestrator import run
from pipeline.replay import replay


class DriftAdapterTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(13)
        self.train = pd.DataFrame({'a': rng.normal(size=500), 'b': rng.normal(size=500)})
        labels = pd.Series((self.train.a > 0).astype(int))
        self.model = BaselineClassifier(n_estimators=10, random_state=3).fit_batches(
            [Batch(0, self.train, labels)], len(labels))
        self.ref = fit_reference(self.train, ['a', 'b'])
        self.calibration = []
        for _ in range(35):
            x = pd.DataFrame({'a': rng.normal(size=50), 'b': rng.normal(size=50)})
            self.calibration.append(measure_window(self.ref, x, self.model.predict(x),
                                                   self.model.predict_adware_probability(x)))
        self.thresholds = calibrate(self.ref, self.calibration)
        self.detector = CalibratedDriftAdapter(self.ref, self.thresholds, self.model.predict_adware_probability)

    def test_adapter_matches_upstream_and_preserves_order(self):
        x = self.train.iloc[:100].copy().reset_index(drop=True)
        predictions = self.model.predict(x)
        stats = measure_window(self.ref, x, predictions, self.model.predict_adware_probability(x))
        expected = alarms(stats, self.thresholds)
        actual = self.detector.check(4, x, predictions)
        self.assertEqual(actual.detected, expected['any'])
        self.assertEqual(actual.measurements['flag_rate'], float(predictions.mean()))
        self.assertEqual(actual.measurements['alarm_psi'], float(expected['psi']))
        self.assertEqual(actual.measurements['alarm_flag'], float(expected['flag']))
        self.assertEqual(actual.measurements['alarm_uncertain'], float(expected['uncertain']))
        self.assertEqual(self.detector.history[0]['batch_id'], 4)
        self.assertEqual(self.model.predict_adware_probability(x[['b', 'a']]).tolist(),
                         self.model.predict_adware_probability(x).tolist())

    def test_orchestration_and_labels_do_not_reach_detector(self):
        features = self.train.iloc[:100].reset_index(drop=True)
        outcomes = []
        for labels in [pd.Series([0] * 100), pd.Series([1] * 100)]:
            detector = CalibratedDriftAdapter(self.ref, self.thresholds, self.model.predict_adware_probability)
            result = run(replay(features, labels, 50), self.model, detector, MockDecisionEngine())
            self.assertEqual(len(result), 2)
            outcomes.append(detector.history)
        self.assertEqual(outcomes[0], outcomes[1])

    def test_rejects_metadata_before_probability_callback(self):
        calls = []
        detector = CalibratedDriftAdapter(
            self.ref, self.thresholds, lambda frame: calls.append(frame)
        )
        for column in ("y", "app_id", "Source IP"):
            with self.subTest(column=column), self.assertRaises(ValueError):
                detector.check(0, self.train.iloc[:2].assign(**{column: 1}), [0, 1])
        self.assertEqual(calls, [])

    def test_history_can_be_disabled_without_changing_measurements(self):
        features = self.train.iloc[:50]
        predictions = self.model.predict(features)
        other = CalibratedDriftAdapter(
            self.ref, self.thresholds, self.model.predict_adware_probability,
            retain_history=False,
        )
        expected = self.detector.check(0, features, predictions)
        actual = other.check(0, features, predictions)
        self.assertEqual(expected, actual)
        self.assertEqual(other.history, [])

    def test_bad_inputs_and_reference_order(self):
        with self.assertRaises(ValueError):
            CalibratedDriftAdapter(dict(reversed(list(self.ref.items()))), self.thresholds,
                                   self.model.predict_adware_probability)
        with self.assertRaises(ValueError):
            self.detector.check(0, self.train.iloc[:2], [0])
        with self.assertRaises(ValueError):
            measure_window(self.ref, self.train.iloc[:2], [0, 1], [0.2, float('nan')])
        with self.assertRaises(ValueError):
            self.detector.check(0, self.train[['a']].iloc[:2], [0, 1])


if __name__ == '__main__':
    unittest.main()
