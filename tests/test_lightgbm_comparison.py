import unittest

import numpy as np

from experiments.lightgbm_comparison import _make_pools, _matches, calibrate_models


class LightGBMComparisonTest(unittest.TestCase):
    def test_models_use_same_calibration_draws(self):
        groups = {}
        for label, probability in ((0, 0.2), (1, 0.8)):
            values = np.tile(np.array([[0], [1]], dtype=np.int16), (100, 1))
            probs = np.full(len(values), probability)
            groups[label] = {'bins': [values], 'apps': [f'app-{label}'] * len(values),
                             'rf': [probs], 'lightgbm': [probs.copy()]}
        reference = {'f': {'edges': [0.0], 'expected': [0.5, 0.5]}}
        rf, light = _make_pools(groups)
        thresholds = calibrate_models(reference, rf, light, training_rows=20, seed=42)
        self.assertTrue(_matches(thresholds['rf'], thresholds['lightgbm']))
        self.assertEqual(thresholds['rf'].n_boot, 600)


    def test_different_probabilities_get_separate_thresholds(self):
        groups = {}
        for label, rf_probability, light_probability in ((0, 0.2, 0.5), (1, 0.8, 0.8)):
            bins = np.tile(np.array([[0], [1]], dtype=np.int16), (100, 1))
            groups[label] = {'bins': [bins], 'apps': [f'app-{label}'] * len(bins),
                             'rf': [np.full(len(bins), rf_probability)],
                             'lightgbm': [np.full(len(bins), light_probability)]}
        reference = {'f': {'edges': [0.0], 'expected': [0.5, 0.5]}}
        rf, light = _make_pools(groups)
        thresholds = calibrate_models(reference, rf, light, training_rows=20, seed=42)
        self.assertEqual(thresholds['rf'].psi_feat, thresholds['lightgbm'].psi_feat)
        self.assertNotEqual(thresholds['rf'].unc_hi, thresholds['lightgbm'].unc_hi)


if __name__ == '__main__':
    unittest.main()
