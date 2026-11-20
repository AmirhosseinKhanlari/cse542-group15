import unittest

import numpy as np

from experiments.app_coverage_check import summarize_counts, training_stages
from pipeline.app_groups import AppGroups


class AppCoverageTest(unittest.TestCase):
    def test_nested_training_and_fixed_replay(self):
        apps = {'a': ('Benign', 0, 1), 'b': ('Alpha', 1, 1), 'c': ('Benign', 0, 1), 'c2': ('Alpha', 1, 1),
                'd': ('Benign', 0, 1), 'd2': ('Alpha', 1, 1), 'e': ('Benign', 0, 1), 'f': ('Alpha', 1, 1)}
        groups = AppGroups({'a', 'b'}, {'c', 'c2'}, {'d', 'd2'}, {'e', 'f'}, apps)
        stages, replay = training_stages(groups)
        self.assertEqual(stages, [{'a', 'b'}, {'a', 'b', 'c', 'c2'}, {'a', 'b', 'c', 'c2', 'd', 'd2'}])
        self.assertEqual(replay, {'e', 'f'})
        self.assertTrue(all(not (stage & replay) for stage in stages))
        with self.assertRaises(ValueError):
            AppGroups({'a', 'b'}, {'c', 'c2', 'a'}, {'d', 'd2'}, {'e', 'f'}, apps)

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
