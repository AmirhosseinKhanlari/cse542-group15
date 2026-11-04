import unittest

import numpy as np

from experiments.app_coverage_check import summarize_counts, training_stages


class AppCoverageTest(unittest.TestCase):
    def test_nested_training_and_fixed_replay(self):
        assignments = {'train_apps': ['a', 'b'], 'validation_apps': ['c'],
                       'detector_calibration_apps': ['d'], 'replay_apps': ['e', 'f']}
        stages, replay = training_stages(assignments)
        self.assertEqual(stages, [{'a', 'b'}, {'a', 'b', 'c'}, {'a', 'b', 'c', 'd'}])
        self.assertEqual(replay, {'e', 'f'})
        self.assertTrue(all(not (stage & replay) for stage in stages))
        assignments['validation_apps'].append('a')
        with self.assertRaises(ValueError):
            training_stages(assignments)

    def test_confusion_and_family_metrics(self):
        matrix = np.array([[70, 10], [5, 15]])
        families = {'seen_total': 10, 'seen_correct': 8, 'unseen_total': 10, 'unseen_correct': 7}
        result = summarize_counts(matrix, families)
        self.assertEqual(result['confusion_matrix'], [[70, 10], [5, 15]])
        self.assertEqual(result['recall'], 0.75)
        self.assertEqual(result['seen_adware_recall'], 0.8)
        self.assertEqual(result['unseen_adware_recall'], 0.7)
        self.assertEqual(result['benign_flag_rate'], 0.125)


if __name__ == '__main__':
    unittest.main()
