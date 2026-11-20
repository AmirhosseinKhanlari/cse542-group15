import unittest

import numpy as np

from experiments.model_search import choose_threshold, summarize
from pipeline.app_groups import split_validation_apps
from experiments.selected_model_drift import calibrate_both
from drift_detection.drift_psi import Pool


class ModelSearchTest(unittest.TestCase):
    def test_validation_and_calibration_apps_are_disjoint_and_reproducible(self):
        labels = {f'benign-{i}': 0 for i in range(6)}
        labels.update({f'adware-{i}': 1 for i in range(4)})
        validation, calibration = split_validation_apps(labels, seed=7)
        self.assertFalse(validation & calibration)
        self.assertEqual(validation | calibration, set(labels))
        self.assertEqual({labels[a] for a in validation}, {0, 1})
        self.assertEqual({labels[a] for a in calibration}, {0, 1})
        self.assertEqual((validation, calibration), split_validation_apps(labels, seed=7))
        with self.assertRaises(ValueError):
            split_validation_apps({'benign-1': 0, 'benign-2': 0, 'adware': 1})

    def test_drift_calibration_uses_each_selected_threshold(self):
        pools = {}
        for label, probability in ((0, 0.4), (1, 0.8)):
            bins = np.tile(np.array([[0], [1]], dtype=np.int16), (100, 1))
            pools[label] = Pool(bins, np.full(len(bins), probability),
                                np.full(len(bins), bool(label)),
                                np.full(len(bins), 'family'), np.full(len(bins), f'app-{label}'))
        reference = {'f': {'edges': [0.0], 'expected': [0.5, 0.5]}}
        thresholds = calibrate_both(reference, pools, pools, selected_threshold=0.3, seed=4)
        self.assertAlmostEqual(thresholds['baseline'].flag_mean, 0.1)
        self.assertAlmostEqual(thresholds['selected'].flag_mean, 1.0)
        self.assertEqual(thresholds['baseline'].psi_feat, thresholds['selected'].psi_feat)

    def test_threshold_selection_uses_validation_f1(self):
        labels = np.array([0, 0, 1, 1])
        probs = np.array([0.1, 0.3, 0.4, 0.8])
        f1, precision, threshold, metrics = choose_threshold(labels, probs)
        self.assertEqual((f1, precision), (1.0, 1.0))
        self.assertGreaterEqual(threshold, 0.3)
        self.assertLess(threshold, 0.4)
        self.assertEqual(metrics['confusion_matrix'], [[2, 0], [0, 2]])
        self.assertEqual(summarize(labels, probs > 0.5)['recall'], 0.5)


if __name__ == '__main__':
    unittest.main()
