import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.capture_novelty_knn import analyze, check_folds, nearest, scale_from_training


class NearestProfileTest(unittest.TestCase):
    def test_training_only_scaling_and_constant_columns(self):
        train = np.array([[1., 20., 7.], [3., 24., 7.]])
        a, b, mask = scale_from_training(train, [[100., 22., 10000.]])
        np.testing.assert_array_equal(mask, [True, True, False])
        np.testing.assert_allclose(a, [[-1., -1.], [1., 1.]])
        np.testing.assert_allclose(b, [[98., 0.]])

    def test_nearest_distance_and_deterministic_ties(self):
        d, idx = nearest(np.array([[0., 0.], [2., 0.]]), np.array([[1., 0.], [2., 3.]]))
        np.testing.assert_allclose(d, [1., 3.])
        np.testing.assert_array_equal(idx, [0, 1])

    def test_no_varying_features_rejected(self):
        with self.assertRaises(ValueError):
            scale_from_training([[1., 1.], [1., 1.]], [[1., 1.]])

    def test_roles_are_checked_including_unknown_against_calibration(self):
        class Groups:
            def group(self, name):
                return {'a', 'b', 'c', 'd'} if name == 'training' else set()

        man = {'items': {'a': {'identity': 'a', 'family': 'A'}, 'b': {'identity': 'b', 'family': 'B'},
                         'c': {'identity': 'c', 'family': 'B'}, 'd': {'identity': 'd', 'family': 'B'}},
               'folds': {'A': {'train': ['b'], 'calibration': ['c'], 'known_test': ['d'],
                               'unknown_test': ['a'], 'excluded_known': []}}}
        with patch('experiments.capture_novelty_knn.check_not_reserved'):
            check_folds(man, Groups())
            man['folds']['A']['calibration'].append('a')
            with self.assertRaises(ValueError):
                check_folds(man, Groups())

    def test_rf_reconstruction_mismatch_fails_before_results(self):
        items = {k: {'family': f, 'source': 's', 'day': '01_01_2020'}
                 for k, f in [('a', 'A'), ('b', 'B'), ('c', 'A'), ('d', 'B'), ('e', 'X')]}
        man = {'items': items, 'folds': {'X': {'train': ['a', 'b'], 'calibration': ['c'],
                                               'known_test': ['d'], 'unknown_test': ['e']}}}
        profiles = {k: np.array([float(i), float(i % 2)]) for i, k in enumerate(items)}
        reference = pd.DataFrame([{'holdout': 'X', 'role': role, 'capture': cap, 'B': 2.}
                                  for role, cap in [('calibration', 'c'), ('known_test', 'd'),
                                                    ('unknown_test', 'e')]])
        with self.assertRaisesRegex(ValueError, 'B scores differ'):
            analyze(profiles, man, {'trees': 5, 'min_samples_leaf': 1, 'seed': 1}, reference,
                    {'score_tolerance': 1e-14, 'target_calibration_fpr': .1})


if __name__ == '__main__':
    unittest.main()
