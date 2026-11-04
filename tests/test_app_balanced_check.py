import unittest

import numpy as np
import pandas as pd

from experiments.app_balanced_check import assignments, balanced_rows, quotas, reduced_coverage
from pipeline.interfaces import Batch
from pipeline.partitioning import FEATURE_COLUMNS


class BalancedSamplingTest(unittest.TestCase):
    def test_quotas_redistribute_small_apps(self):
        result = quotas({'small': 2, 'big': 20, 'medium': 20}, 20, 42)
        self.assertEqual(result['small'], 2)
        self.assertEqual(result['big'], 9)
        self.assertEqual(result['medium'], 9)
        self.assertEqual(sum(result.values()), 20)
        with self.assertRaises(ValueError):
            quotas({'small': 2}, 3, 42)

    def test_balanced_sample_streams_each_app_without_replacement(self):
        class Parts:
            def _batches(self, apps, batch_size):
                del apps, batch_size
                for batch_id in range(2):
                    features = pd.DataFrame(np.arange(batch_id * 6 * 57, (batch_id + 1) * 6 * 57).reshape(6, 57), columns=FEATURE_COLUMNS)
                    yield Batch(batch_id, features, pd.Series([1] * 6), pd.DataFrame({'app_id': pd.Categorical(['a', 'b'] * 3, categories=['a', 'b', 'unused'])}))
        info = {'a': ('other', 1, 6), 'b': ('other', 1, 6)}
        rows, allocation = balanced_rows(Parts(), info, set(info), 8, 42)
        repeated, _ = balanced_rows(Parts(), info, set(info), 8, 42)
        self.assertEqual(allocation, {'a': 4, 'b': 4})
        self.assertEqual(len(set(rows[:, 0])), 8)
        np.testing.assert_array_equal(rows, repeated)

    def test_reduced_coverage_preserves_families_and_is_nested(self):
        info = {'a': ('a', 1, 1), 'b': ('a', 1, 1), 'c': ('b', 1, 1), 'd': ('b', 1, 1)}
        selected = reduced_coverage(info, set(info), 42)
        self.assertTrue(selected < set(info))
        self.assertEqual({info[a][0] for a in selected}, {'a', 'b'})
        self.assertEqual(selected, reduced_coverage(info, set(info), 42))

    def test_heldout_family_has_no_training_apps(self):
        info = {'b': ('benign', 0, 1), 'e': ('Ewind', 1, 1), 'd': ('Dowgin', 1, 1),
                's1': ('Selfmite', 1, 1), 's2': ('Selfmite', 1, 1), 'd2': ('Dowgin', 1, 1)}
        benign, train, replay = assignments(info, {'b', 'e', 'd'}, {'s1', 's2', 'd2'}, 'Dowgin', 42)
        self.assertFalse((benign | train) & replay)
        self.assertEqual({a for a in replay if info[a][0] == 'Dowgin'}, {'d', 'd2'})
        self.assertFalse(any(info[a][0] == 'Dowgin' for a in train))


if __name__ == '__main__':
    unittest.main()
