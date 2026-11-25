import unittest

import numpy as np

from experiments.color_class_feasibility import measure


class ColorClassFeasibilityTest(unittest.TestCase):
    def test_equal_lengths_do_not_imply_equal_lists_and_missing_is_excluded(self):
        ref = np.array([[0, 0, 1], [1, 1, 0], [1, 1, -1]])
        query = np.array([[0, 0, 0], [1, 1, -1], [-1, -1, -1]])
        out = measure(ref, query, [3, 2, 2])
        self.assertEqual((out['nonempty'], out['unique']), (6, 3))
        self.assertEqual(out['traversals'], [5, 3])
        self.assertEqual(out['entries_visited'], [7, 4])
        self.assertEqual(out['query_reuse_histogram'], {0: 1, 1: 2})
        self.assertEqual(out['conventional_bytes'], 4 * (8 + 8))
        self.assertEqual(out['color_bytes'], 4 * (4 + 4 + 7))
