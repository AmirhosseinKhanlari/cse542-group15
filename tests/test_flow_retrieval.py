import unittest

import numpy as np

from experiments.feature_overlap_feasibility import flow_novelty
from pipeline.flow_retrieval import BruteForce, InvertedIndex, Work


class ExactRetrievalTest(unittest.TestCase):
    def check_scores(self, reference, queries, counts, expected=None):
        oracle = flow_novelty(queries, reference)
        # The historical API returns novelty; compare it after the same subtraction.
        for index in (BruteForce(reference, counts), InvertedIndex(reference, counts),
                      InvertedIndex(reference, counts, colors=True)):
            scores = index.score(queries)
            np.testing.assert_array_equal(1 - scores, oracle)
            if expected is not None:
                np.testing.assert_array_equal(scores, expected)
        return oracle

    def test_repeated_color_multiplies_matches_and_positions_are_distinct(self):
        ref = np.array([[0, 0, 1], [1, 1, 0], [1, 1, 0]])
        queries = np.array([[0, 0, 0], [1, 1, 0], [0, 1, 0]])
        self.check_scores(ref, queries, [2, 2, 2], [2/3, 1., 2/3])
        conventional, grouped = Work(), Work()
        InvertedIndex(ref, [2, 2, 2]).score(queries, conventional)
        InvertedIndex(ref, [2, 2, 2], colors=True).score(queries, grouped)
        self.assertEqual((conventional.traversals, grouped.traversals), (9, 5))
        self.assertEqual((conventional.entries, grouped.entries), (15, 8))

    def test_missing_unseen_empty_tokens_and_denominator(self):
        ref = np.array([[0, -1, 0], [0, 1, 1], [-1, -1, -1], [-1, 0, -1]])
        queries = np.array([[0, 1, 2], [-1, 0, -1], [-1, 1, -1],
                            [2, -1, -1], [-1, -1, -1], [91000, -1, -1]])
        self.check_scores(ref, queries, [3, 2, 3], [2/3, 1., 1., 0., np.nan, 0.])
        self.check_scores(ref[:1], queries, [3, 2, 3], [.5, np.nan, np.nan, 0., np.nan, 0.])
        self.check_scores(ref[:0], queries, [3, 2, 3], [np.nan]*6)

    def test_packed_word_boundaries_and_blocked_against_scalar(self):
        rng = np.random.default_rng(790)
        ref = rng.integers(0, 10, (2053, 57), dtype=np.int16)
        queries = ref[rng.choice(len(ref), 37, replace=False)].astype(np.int64)
        queries[::2, :16] = 11
        queries[::2, 16:21] = -1
        queries[-1] = -1
        for reference in (ref, np.where(rng.random(ref.shape) < .15, -1, ref)):
            self.check_scores(reference, queries, [10]*57)
        expected = np.ones(len(queries))
        expected[::2] = 36 / 52
        expected[-1] = np.nan
        np.testing.assert_array_equal(BruteForce(ref, [10]*57).score(queries), expected)

    def test_rejects_invalid_shapes_reference_bins_and_missing_markers(self):
        with self.assertRaises(ValueError):
            InvertedIndex([[2]], [2])
        brute = BruteForce([[0]], [2])
        for invalid in ([1], [[1, 2]], [[-2]], [[1.0]]):
            with self.assertRaises(ValueError):
                brute.score(invalid)
