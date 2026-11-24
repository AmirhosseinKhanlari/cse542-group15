import unittest

import numpy as np

from experiments.capture_novelty import cutoff, profiles, split_families


class CaptureNoveltyTest(unittest.TestCase):
    def test_disjoint_and_holdout(self):
        items = {f'{f}{i}': {'family': f} for f, n in [('a', 7), ('b', 2), ('c', 6)] for i in range(n)}
        s = split_families(items, 'a', 42)
        self.assertEqual(s, split_families(items, 'a', 42))
        roles = [set(s[k]) for k in ('train', 'calibration', 'known_test', 'unknown_test', 'excluded_known')]
        self.assertEqual(sum(map(len, roles)), len(set.union(*roles)))
        self.assertEqual(len(roles[3]), 7)
        self.assertEqual(len(roles[4]), 2)

    def test_statistics_and_threshold(self):
        x = np.tile(np.arange(11), (3, 1)).astype(float)
        x[:, 0] = [1, 2, 3]
        b, c = profiles(x, {'quantiles': [.1, .25, .5, .75, .9]})
        self.assertEqual(b[0], 3)
        self.assertAlmostEqual(b[5], 2)
        self.assertAlmostEqual(b[16], 2 / 3)
        self.assertEqual(len(c), len(b) + 66)
        self.assertEqual(cutoff(np.arange(20), .1), 17)


if __name__ == '__main__':
    unittest.main()
