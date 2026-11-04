import unittest

import numpy as np

from drift_detection.drift_psi import Pool, Thresholds
from experiments.controlled_drift_check import paired_windows, score_parts


def pool(start, count, adware):
    ids = np.arange(start, start + count)
    return Pool(ids.reshape(-1, 1), np.full(count, 0.25), np.full(count, adware),
                np.full(count, 'family', dtype=object), np.full(count, str(start), dtype=object))


class ControlledWindowsTest(unittest.TestCase):
    def test_paired_composition_and_no_reuse_across_pairs(self):
        pairs = list(paired_windows(pool(0, 60, False), pool(1000, 10, True),
                                    pool(2000, 3, True), seed=42, window_size=20))
        self.assertEqual(len(pairs), 3)
        earlier = set()
        for control, shifted in pairs:
            control_ids = [int(row) for p, ix in control for row in p.B[ix, 0]]
            shifted_ids = [int(row) for p, ix in shifted for row in p.B[ix, 0]]
            self.assertEqual(len(control_ids), 20)
            self.assertEqual(len(shifted_ids), 20)
            self.assertEqual(sum(x < 1000 for x in control_ids), 18)
            self.assertEqual(sum(1000 <= x < 2000 for x in control_ids), 2)
            self.assertEqual(sum(x < 1000 for x in shifted_ids), 18)
            self.assertEqual(sum(1000 <= x < 2000 for x in shifted_ids), 1)
            self.assertEqual(sum(x >= 2000 for x in shifted_ids), 1)
            self.assertEqual(len(set(control_ids) & set(shifted_ids)), 19)
            self.assertTrue(earlier.isdisjoint(set(control_ids) | set(shifted_ids)))
            earlier.update(control_ids + shifted_ids)

    def test_score_uses_probabilities_without_labels(self):
        # A probability tie must follow the classifier's benign tie-breaking.
        reference = {'f': {'edges': [], 'expected': [1.0]}}
        thresholds = Thresholds({'f': 1.0}, 1, 0.7, 0.9, 0.9, 0.05, 600)
        flows = Pool(np.zeros((2, 1), dtype=np.int16), np.array([0.5, 0.8]),
                     np.array([True, False]), np.array(['x', 'x']), np.array(['a', 'a']))
        result = score_parts(reference, thresholds, [(flows, np.array([0, 1]))])
        self.assertEqual(result['flag_rate'], 0.5)
        self.assertEqual(result['uncertain_rate'], 0.5)
        self.assertTrue(result['alarm_flag'])
        # Evaluation labels cannot affect the detector's score.
        flows.y[:] = ~flows.y
        self.assertEqual(result, score_parts(reference, thresholds, [(flows, np.array([0, 1]))]))

    def test_invalid_window_size(self):
        with self.assertRaises(ValueError):
            list(paired_windows(pool(0, 40, False), pool(1000, 10, True),
                                pool(2000, 10, True), window_size=21))


if __name__ == '__main__':
    unittest.main()
