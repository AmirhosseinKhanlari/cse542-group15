"""Focused tests for the isolated hybrid RF + selective kNN experiment.

No workload files are needed: the tests cover the delayed-release boundary, exact tie-inclusive counts against an
exhaustive oracle, the selective-invocation rule, correction accounting and the no-reference parity case.
"""
import unittest

import numpy as np

from experiments.hybrid_rf_knn import (
    apply_selective, available_reference_mask, correction_stats, daily_metrics, knn_counts, knn_prediction,
    mcnemar_test, recovery_summary, released_prefix,
)


def exhaustive_counts(reference, labels, queries, classes, k):
    out = np.zeros((len(queries), len(classes)), np.int64)
    for i, query in enumerate(queries):
        distances = np.array([np.sum((row != query) & (query >= 0)) for row in reference])
        if not len(distances):
            continue
        cutoff = np.sort(distances)[min(k, len(distances)) - 1]
        for distance, label in zip(distances, labels):
            if distance <= cutoff:
                out[i, label] += 1
    return out


class DelayedReleaseTest(unittest.TestCase):
    def test_mask_uses_end_of_release_batch(self):
        origins = np.array([0, 1, 2, 10, 11])
        delay = 10
        expected = {
            10: [],
            11: [0],
            12: [0, 1],
            20: [0, 1, 2],
            21: [0, 1, 2, 10],
            22: [0, 1, 2, 10, 11],
        }
        for t, want in expected.items():
            got = origins[available_reference_mask(origins, delay, t)].tolist()
            self.assertEqual(got, want, t)
            self.assertEqual(int(released_prefix(origins, delay, t)), len(want), t)

    def test_released_prefix_never_contains_future_label(self):
        origins = np.arange(0, 100, 3)
        for t in range(0, 120):
            n = released_prefix(origins, 7, t)
            self.assertTrue(np.all(origins[:n] < t - 7))
            if n < len(origins):
                self.assertGreaterEqual(int(origins[n]), t - 7)


class ExactRetrievalTest(unittest.TestCase):
    def setUp(self):
        self.reference = np.array([
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
            [2, 2, 2],
        ], dtype=np.int16)
        self.labels = np.array([0, 1, 2, 2, 1], dtype=np.int64)
        self.queries = np.array([
            [0, 0, 0],
            [0, 0, 1],
            [1, 1, 0],
            [2, 2, 2],
            [0, 0, 2],
        ], dtype=np.int16)
        self.classes = np.array([10, 11, 12], dtype=np.int16)
        self.bin_counts = np.array([3, 3, 3], dtype=np.int64)

    def test_counts_match_exhaustive_oracle(self):
        got = knn_counts(self.reference, self.labels, self.queries, self.classes, self.bin_counts, [1, 2, 3, 10])
        for k in (1, 2, 3, 10):
            want = exhaustive_counts(self.reference, self.labels, self.queries, self.classes, k)
            np.testing.assert_array_equal(got[k], want, err_msg=f'k={k}')

    def test_prediction_decodes_global_labels(self):
        counts = knn_counts(self.reference, self.labels, self.queries, self.classes, self.bin_counts, [1])
        prediction, has_vote = knn_prediction(counts[1], self.classes)
        self.assertTrue(has_vote.all())
        self.assertTrue(set(prediction.tolist()).issubset(set(self.classes.tolist())))

    def test_empty_reference_has_no_vote(self):
        counts = knn_counts(np.empty((0, 3), np.int16), np.empty(0, np.int64), self.queries, self.classes,
                            self.bin_counts, [1, 5])
        prediction, has_vote = knn_prediction(counts[1], self.classes)
        self.assertFalse(has_vote.any())
        np.testing.assert_array_equal(prediction, -1)

    def test_incomplete_reference_is_refused(self):
        bad = self.reference.copy()
        bad[0, 0] = -1
        with self.assertRaises(ValueError):
            knn_counts(bad, self.labels, self.queries, self.classes, self.bin_counts, [1])


class SelectiveRuleTest(unittest.TestCase):
    def test_invocation_is_strictly_below_threshold(self):
        base = np.array([1, 2, 3], np.int16)
        confidence = np.array([0.79, 0.80, 0.81], np.float32)
        knn = np.array([9, 8, 7], np.int16)
        prediction, invoked, override = apply_selective(base, confidence, knn, np.ones(3, bool), 0.80)
        np.testing.assert_array_equal(invoked, [True, False, False])
        np.testing.assert_array_equal(override, [True, False, False])
        np.testing.assert_array_equal(prediction, [9, 2, 3])

    def test_no_vote_keeps_base_prediction(self):
        base = np.array([1, 2, 3], np.int16)
        confidence = np.array([0.1, 0.1, 0.1], np.float32)
        knn = np.array([-1, 8, 7], np.int16)
        has_vote = np.array([False, True, True])
        prediction, _, override = apply_selective(base, confidence, knn, has_vote, 1.0)
        np.testing.assert_array_equal(override, [False, True, True])
        np.testing.assert_array_equal(prediction, [1, 8, 7])

    def test_empty_released_store_preserves_base_exactly(self):
        base = np.array([4, 5, 6], np.int16)
        confidence = np.array([0.0, 0.0, 0.0], np.float32)
        counts = knn_counts(np.empty((0, 2), np.int16), np.empty(0, np.int64),
                            np.array([[0, 0], [0, 0], [0, 0]], np.int16),
                            np.array([4, 5, 6], np.int16), np.array([2, 2]), [1, 5, 10])
        for k in (1, 5, 10):
            knn, has_vote = knn_prediction(counts[k], np.array([4, 5, 6]))
            prediction, _, _ = apply_selective(base, confidence, knn, has_vote, 0.9)
            np.testing.assert_array_equal(prediction, base)


class CorrectionAccountingTest(unittest.TestCase):
    def test_corrected_harmed_and_unchanged(self):
        y = np.array([1, 1, 2, 2, 3])
        base = np.array([1, 2, 2, 1, 3])
        hybrid = np.array([1, 1, 2, 3, 2])
        evaluation = np.ones(5, bool)
        invoked = np.array([True, True, False, True, True])
        stats = correction_stats(y, base, hybrid, evaluation, invoked)
        self.assertEqual(stats['evaluation_rows'], 5)
        self.assertEqual(stats['invoked_rows'], 4)
        self.assertEqual(stats['overridden_rows'], 3)
        self.assertEqual(stats['corrected_rows'], 1)
        self.assertEqual(stats['harmed_rows'], 1)
        self.assertEqual(stats['unchanged_error_rows'], 1)
        self.assertEqual(stats['unchanged_correct_rows'], 2)
        self.assertAlmostEqual(stats['correction_rate_of_base_errors'], 0.5)
        self.assertAlmostEqual(stats['correction_rate_of_invoked_base_errors'], 0.5)
        self.assertAlmostEqual(stats['override_rate_of_evaluation_rows'], 0.6)
        self.assertAlmostEqual(stats['override_precision'], 1 / 3)
        self.assertAlmostEqual(stats['incorrect_override_rate'], 1 / 3)
        self.assertAlmostEqual(stats['net_accuracy_gain'], 0.0)

    def test_evaluation_mask_excludes_label_eligible_rows(self):
        y = np.array([1, 1])
        base = np.array([1, 2])
        hybrid = np.array([1, 1])
        stats = correction_stats(y, base, hybrid, np.array([False, True]), np.array([False, True]))
        self.assertEqual(stats['evaluation_rows'], 1)
        self.assertEqual(stats['corrected_rows'], 1)

    def test_mcnemar(self):
        balanced = mcnemar_test(10, 10)
        self.assertEqual(balanced['p_value'], 1.0)
        self.assertEqual(balanced['discordant'], 20)
        self.assertEqual(mcnemar_test(0, 0)['p_value'], 1.0)
        skewed = mcnemar_test(10, 100)
        self.assertLess(skewed['p_value'], 0.001)
        self.assertGreater(skewed['chi2'], 0)


class RecoveryTest(unittest.TestCase):
    def test_per_day_delta_and_first_positive_day(self):
        days = ['d0', 'd1', 'd2']
        day_codes = np.array([0, 0, 1, 1, 2, 2])
        y = np.array([1, 1, 1, 1, 1, 1])
        base = np.array([1, 2, 2, 2, 2, 2])
        hybrid = np.array([1, 1, 2, 2, 1, 1])
        evaluation = np.ones(6, bool)
        daily = daily_metrics(y, hybrid, evaluation, day_codes, days)
        self.assertEqual(daily['d0']['accuracy'], 1.0)
        self.assertAlmostEqual(daily['d1']['accuracy'], 0.0)
        self.assertAlmostEqual(daily['d2']['accuracy'], 1.0)
        recovery = recovery_summary(y, base, hybrid, evaluation, day_codes, days, 'd1')
        self.assertTrue(recovery['available'])
        self.assertEqual(recovery['first_post_onset_day_with_positive_accuracy_delta'], 'd2')
        self.assertAlmostEqual(recovery['post_onset_accuracy_delta_vs_base'], 0.5)
        self.assertAlmostEqual(recovery['per_day']['d2']['accuracy_delta_vs_base'], 1.0)


if __name__ == '__main__':
    unittest.main()
