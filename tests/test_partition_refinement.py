import unittest

import numpy as np

from pipeline.flow_retrieval import InvertedIndex
from pipeline.partition_refinement import (
    PartitionSummary,
    canonical_summary,
    merge_summaries,
    refine_partition_direct,
    refine_partition_word,
    summarize_partition,
)


def offsets(counts):
    counts = np.asarray(counts, dtype=np.uint32)
    return np.r_[np.uint32(0), np.cumsum(counts, dtype=np.uint32)]


class PartitionRefinementTest(unittest.TestCase):
    def check_strategies(self, reference, counts, expected=None):
        layout = offsets(counts)
        expected_summary = InvertedIndex(reference, counts, colors=True).token_to_color
        for strategy in ('direct', 'word'):
            summary = summarize_partition(reference, layout, strategy)
            np.testing.assert_array_equal(summary.token_class, expected_summary)
            if expected is not None:
                np.testing.assert_array_equal(summary.token_class, expected)
            expected_count = np.zeros(int(layout[-1]), dtype=np.uint32)
            for token in range(len(expected_count)):
                feature = int(np.searchsorted(layout, token, side='right') - 1)
                bin_id = token - int(layout[feature])
                expected_count[token] = np.count_nonzero(reference[:, feature] == bin_id)
            np.testing.assert_array_equal(summary.token_count, expected_count)

    def test_repeated_color_classes_preserve_canonical_order(self):
        ref = np.array([[0, 0, 1], [1, 1, 0], [1, 1, 0]])
        self.check_strategies(ref, [2, 2, 2], [0, 1, 0, 1, 1, 0])

    def test_missing_empty_and_unseen_tokens(self):
        ref = np.array([[0, -1, 0], [0, 1, 1], [-1, -1, -1], [-1, 0, -1]])
        self.check_strategies(ref, [3, 2, 3])
        self.check_strategies(ref[:0], [3, 2, 3])

    def test_word_boundaries_and_random_duplicate_features(self):
        rng = np.random.default_rng(4217)
        for rows in (1, 63, 64, 65, 129):
            ref = rng.integers(0, 6, (rows, 11), dtype=np.int16)
            ref[:, 7] = ref[:, 2]
            ref[:, 9] = ref[:, 4]
            ref[rng.random(ref.shape) < .1] = -1
            self.check_strategies(ref, [6] * 11)

    def test_canonical_summary_uses_first_nonempty_token(self):
        token_class = np.array([5, 7, 5, 7, 9], dtype=np.uint32)
        token_count = np.array([1, 1, 1, 0, 1], dtype=np.uint32)
        summary = canonical_summary(token_class, token_count)
        np.testing.assert_array_equal(summary.token_class, [0, 1, 0, np.iinfo(np.uint32).max, 2])

    def test_word_refinement_honors_word_bits(self):
        rng = np.random.default_rng(420)
        ref = rng.integers(0, 5, (129, 7), dtype=np.int16)
        ref[rng.random(ref.shape) < .1] = -1
        layout = offsets([5] * 7)
        expected = refine_partition_direct(ref, layout)
        for word_bits in (1, 7, 63, 64):
            summary = refine_partition_word(ref, layout, word_bits=word_bits)
            np.testing.assert_array_equal(summary.token_class, expected.token_class)
            np.testing.assert_array_equal(summary.token_count, expected.token_count)
        with self.assertRaises(ValueError):
            refine_partition_word(ref, layout, word_bits=0)

    def test_merge_rejects_occurrence_overflow(self):
        left = PartitionSummary(np.array([0], dtype=np.uint32),
                                np.array([np.iinfo(np.uint32).max], dtype=np.uint32))
        right = PartitionSummary(np.array([0], dtype=np.uint32), np.array([1], dtype=np.uint32))
        with self.assertRaises(ValueError):
            merge_summaries(left, right)

    def test_distributed_merge_matches_sequential_partition(self):
        rng = np.random.default_rng(811)
        ref = rng.integers(0, 5, (70, 7), dtype=np.int16)
        ref[rng.random(ref.shape) < .12] = -1
        layout = offsets([5] * 7)
        sequential = summarize_partition(ref, layout, 'word')
        shards = [ref[:17], ref[17:17], ref[17:40], ref[40:]]
        summaries = [summarize_partition(shard, layout, 'direct' if i % 2 else 'word')
                     for i, shard in enumerate(shards)]
        merged = merge_summaries(merge_summaries(summaries[0], summaries[1]),
                                 merge_summaries(summaries[2], summaries[3]))
        np.testing.assert_array_equal(merged.token_class, sequential.token_class)
        np.testing.assert_array_equal(merged.token_count, sequential.token_count)

    def test_merge_is_associative_and_count_additive(self):
        rng = np.random.default_rng(99)
        layout = offsets([4] * 5)
        parts = [summarize_partition(rng.integers(0, 4, (n, 5)), layout, 'word')
                 for n in (9, 13, 21)]
        left = merge_summaries(merge_summaries(parts[0], parts[1]), parts[2])
        right = merge_summaries(parts[0], merge_summaries(parts[1], parts[2]))
        np.testing.assert_array_equal(left.token_class, right.token_class)
        np.testing.assert_array_equal(left.token_count, sum(p.token_count.astype(np.uint64) for p in parts))


if __name__ == '__main__':
    unittest.main()
