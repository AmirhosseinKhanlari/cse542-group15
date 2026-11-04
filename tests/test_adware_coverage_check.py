import unittest

import numpy as np
import pandas as pd

from pipeline.interfaces import Batch
from pipeline.partitioning import FEATURE_COLUMNS

from experiments.adware_coverage_check import sample_rows, scenarios


class CoverageScenariosTest(unittest.TestCase):
    def setUp(self):
        self.info = {
            'b1': ('benign', 0, 10), 'b2': ('benign', 0, 10),
            'e1': ('Ewind', 1, 10), 'e2': ('Ewind', 1, 10),
            'a1': ('Other', 1, 10), 'a2': ('Other', 1, 10),
            's1': ('Selfmite', 1, 10), 's2': ('Selfmite', 1, 10),
            's3': ('Selfmite', 1, 10), 'e3': ('Ewind', 1, 10),
        }
        self.train = {'b1', 'e1', 'e2', 'a1', 'a2'}
        self.replay = set(self.info) - self.train

    def test_nested_app_sets_and_fixed_replay(self):
        for family in ('Selfmite', 'Ewind'):
            benign, low, high, replay = scenarios(self.info, self.train, self.replay, family, 42)
            self.assertTrue(low < high)
            self.assertFalse((benign | high) & replay)
            self.assertTrue(all(self.info[a][0] != family for a in high))
            self.assertTrue(any(self.info[a][0] == family for a in replay))
            self.assertEqual({self.info[a][0] for a in low}, {self.info[a][0] for a in high})
            self.assertEqual((benign, low, high, replay), scenarios(self.info, self.train, self.replay, family, 42))

    def test_sampling_is_reproducible_and_covers_apps(self):
        class FakePartitions:
            def _batches(self, apps, batch_size):
                del apps, batch_size
                features = pd.DataFrame(np.arange(8 * len(FEATURE_COLUMNS)).reshape(8, -1), columns=FEATURE_COLUMNS)
                yield Batch(0, features, pd.Series([1] * 8), pd.DataFrame({'app_id': ['a'] * 4 + ['b'] * 4}))

        info = {'a': ('other', 1, 4), 'b': ('other', 1, 4)}
        first = sample_rows(FakePartitions(), info, set(info), 6, 42, 1)
        second = sample_rows(FakePartitions(), info, set(info), 6, 42, 1)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(set(first[:, 0])), 6)
        with self.assertRaises(ValueError):
            sample_rows(FakePartitions(), info, set(info), 9, 42, 1)

    def test_missing_heldout_family_rejected(self):
        with self.assertRaises(ValueError):
            scenarios(self.info, self.train, self.replay, 'unknown', 42)


if __name__ == '__main__':
    unittest.main()
