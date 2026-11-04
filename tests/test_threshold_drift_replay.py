import unittest

import numpy as np
import pandas as pd

from experiments.threshold_drift_replay import observed_counts, verify_assignments
from pipeline.classifier import ThresholdClassifier
from pipeline.drift_adapter import CalibratedDriftAdapter
from pipeline.interfaces import Batch
from pipeline.orchestrator import run
from pipeline.mocks import MockDecisionEngine
from drift_detection.drift_psi import calibrate, fit_reference
from pipeline.drift_adapter import measure_window


class Probabilities:
    def predict_adware_probability(self, features):
        return features['p']


class ThresholdReplayTest(unittest.TestCase):
    def test_threshold_is_strict_and_baseline_unchanged(self):
        classifier = ThresholdClassifier(Probabilities(), 0.2)
        values = pd.DataFrame({'p': [0.19, 0.2, 0.21]})
        self.assertEqual(classifier.predict(values).tolist(), [0, 0, 1])
        with self.assertRaises(ValueError):
            ThresholdClassifier(Probabilities(), float('nan'))

    def test_detector_does_not_receive_labels(self):
        model = ThresholdClassifier(Probabilities(), 0.2)
        frame = pd.DataFrame({'p': np.linspace(0.01, 0.99, 100)})
        reference = fit_reference(frame, ['p'])
        stats = [measure_window(reference, frame, model.predict(frame), model.predict_adware_probability(frame)) for _ in range(30)]
        thresholds = calibrate(reference, stats)
        outputs = []
        for labels in (pd.Series([0] * 100), pd.Series([1] * 100)):
            detector = CalibratedDriftAdapter(reference, thresholds, model.predict_adware_probability)
            run([Batch(0, frame, labels)], model, detector, MockDecisionEngine())
            outputs.append(detector.history)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0][0]['flag_rate'], float(model.predict(frame).mean()))

    def test_unused_categorical_metadata_excluded(self):
        values = pd.Series(pd.Categorical(['seen', 'seen'], categories=['seen', 'unseen']))
        self.assertEqual(observed_counts(values), {'seen': 2})

    def test_assignment_overlap_rejected(self):
        class Parts:
            training_apps = {'a'}
            replay_apps = {'b', 'c', 'd'}
        groups = {'train_apps': ['a'], 'validation_apps': ['b'],
                  'detector_calibration_apps': ['c'], 'replay_apps': ['d']}
        self.assertEqual(verify_assignments(Parts(), groups), ({'a'}, {'c'}, {'d'}))
        groups['replay_apps'] = ['c', 'd']
        with self.assertRaises(ValueError):
            verify_assignments(Parts(), groups)


if __name__ == '__main__':
    unittest.main()
