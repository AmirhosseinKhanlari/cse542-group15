import unittest

import numpy as np

from pipeline.bitmap_indexing import BitmapIndex, ColorBitmapIndex
from pipeline.bounded_indexing import BoundedInvertedIndex
from pipeline.flow_retrieval import BruteForce, InvertedIndex, Work


class BitmapIndexingTest(unittest.TestCase):
    def assert_matches_oracle(self, reference, counts, queries, *, build_chunks=(1, 7, 4096),
                              word_chunks=(1, 2, 256)):
        expected = BruteForce(reference, counts).score(queries)
        for cls in (BitmapIndex, ColorBitmapIndex):
            baseline = InvertedIndex(reference, counts, colors=(cls is ColorBitmapIndex))
            baseline_work = Work()
            baseline.score(queries, baseline_work)
            expected_work = (baseline_work.traversals, baseline_work.entries,
                             baseline_work.missing_traversals, baseline_work.missing_entries)
            for build_chunk in build_chunks:
                for query_word_chunk in word_chunks:
                    kwargs = dict(build_chunk=build_chunk, query_word_chunk=query_word_chunk)
                    index = cls(reference, counts, **kwargs)
                    actual_work = Work()
                    actual = index.score(queries, actual_work)
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual((actual_work.traversals, actual_work.entries,
                                      actual_work.missing_traversals, actual_work.missing_entries), expected_work)
                    arrays = index.arrays()
                    self.assertEqual(sum(value.nbytes for value in arrays.values()),
                                     sum(value.nbytes for value in index.arrays().values()))
                    if len(reference) % 64:
                        used = len(reference) % 64
                        padding_mask = np.uint64(~((1 << used) - 1) & ((1 << 64) - 1))
                        self.assertFalse(np.any(index.bitmaps[:, -1] & padding_mask))
                        self.assertFalse(np.any(index.missing[:, -1] & padding_mask))

    def test_word_boundaries_and_partial_words(self):
        rng = np.random.default_rng(7441)
        counts = np.array([4, 3, 5, 2])
        queries = np.array([[0, 1, 2, 0], [3, 2, 1, 1], [-1, -1, -1, -1],
                            [99, 0, -1, 1]], dtype=np.int16)
        for rows in (0, 1, 63, 64, 65, 127, 128, 129):
            reference = np.column_stack([
                rng.integers(0, count, rows, dtype=np.int16) for count in counts
            ]).astype(np.int16)
            if rows:
                reference[::11, 1] = -1
                reference[::17, 3] = -1
            self.assert_matches_oracle(reference, counts, queries,
                                       build_chunks=(1, 13, 4096), word_chunks=(1, 2, 3))

    def test_missing_unseen_duplicate_lists_and_weighted_colors(self):
        reference = np.array([
            [0, 0, 1, 2, -1, 1],
            [1, 1, 0, 0, 1, 0],
            [1, 1, 0, 0, -1, 0],
            [0, 0, 1, 2, 2, 1],
            [-1, -1, -1, -1, 1, -1],
        ], dtype=np.int16)
        queries = np.array([
            [0, 0, 1, 2, 2, 1],
            [1, 1, 0, 0, 1, 0],
            [9, 0, -1, 2, 9, 1],
            [-1, -1, -1, -1, -1, -1],
        ], dtype=np.int16)
        self.assert_matches_oracle(reference, [2, 2, 2, 3, 3, 2], queries)
        colors = ColorBitmapIndex(reference, [2, 2, 2, 3, 3, 2], build_chunk=2)
        self.assertEqual(colors.color_count, 4)
        expected_colors = BoundedInvertedIndex(reference, [2, 2, 2, 3, 3, 2], colors=True).token_to_color
        np.testing.assert_array_equal(colors.token_to_color, expected_colors)
        self.assertEqual(colors.token_to_color[0], colors.token_to_color[2])
        self.assertEqual(colors.token_to_color[1], colors.token_to_color[3])
        self.assertEqual(colors.token_to_color[0], colors.token_to_color[5])
        direct = ColorBitmapIndex(reference, [2, 2, 2, 3, 3, 2], strategy='direct', build_chunk=2)
        np.testing.assert_array_equal(direct.score(queries), BruteForce(reference, [2, 2, 2, 3, 3, 2]).score(queries))

    def test_randomized_and_adversarial(self):
        rng = np.random.default_rng(991)
        for rows, features in ((2, 1), (64, 7), (65, 11), (193, 16)):
            counts = rng.integers(2, 7, features)
            if features > 2:
                counts[1:3] = counts[0]
            reference = np.column_stack([
                rng.integers(0, count, rows, dtype=np.int16) for count in counts
            ]).astype(np.int16)
            reference[rng.random(reference.shape) < 0.17] = -1
            if features > 2:
                reference[:, 1] = reference[:, 0]
                reference[:, 2] = reference[:, 0]
            queries = rng.integers(-1, int(counts.max()) + 3, (31, features), dtype=np.int16)
            self.assert_matches_oracle(reference, counts, queries,
                                       build_chunks=(3, 32, 257), word_chunks=(1, 2, 5))

        all_same = np.zeros((65, 9), dtype=np.int16)
        queries = np.zeros((4, 9), dtype=np.int16)
        self.assert_matches_oracle(all_same, [2] * 9, queries, build_chunks=(1, 64), word_chunks=(1, 2))
        ordinary = BitmapIndex(all_same, [2] * 9)
        deduplicated = ColorBitmapIndex(all_same, [2] * 9)
        self.assertEqual(ordinary.bitmaps.shape[0], 9)
        self.assertEqual(deduplicated.bitmaps.shape[0], 1)

    def test_empty_reference_queries_and_validation(self):
        counts = [2, 3]
        empty = np.empty((0, 2), dtype=np.int16)
        queries = np.array([[0, 1], [-1, -1]], dtype=np.int16)
        self.assert_matches_oracle(empty, counts, queries)
        self.assertEqual(BitmapIndex(empty, counts).score(np.empty((0, 2), np.int16)).shape, (0,))
        all_missing = np.full((65, 2), -1, dtype=np.int16)
        self.assert_matches_oracle(all_missing, counts, np.array([[0, 1], [-1, -1]], dtype=np.int16),
                                   build_chunks=(5,), word_chunks=(1,))
        with self.assertRaises(ValueError):
            BitmapIndex([[0, 0]], counts, build_chunk=0)
        with self.assertRaises(ValueError):
            ColorBitmapIndex([[0, 0]], counts, query_word_chunk=0)
        with self.assertRaises(ValueError):
            BitmapIndex([[0, 0]], counts).score([[0]])
        with self.assertRaises(ValueError):
            BitmapIndex([[0, 0]], counts).score([[-2, 0]])

    def test_configuration_changes_do_not_change_persistent_bytes(self):
        rng = np.random.default_rng(414)
        ref = rng.integers(0, 4, (65, 8), dtype=np.int16)
        ref[::9, ::2] = -1
        sizes = []
        for cls in (BitmapIndex, ColorBitmapIndex):
            for build_chunk, word_chunk in ((1, 1), (7, 2), (128, 9)):
                index = cls(ref, [4] * 8, build_chunk=build_chunk, query_word_chunk=word_chunk)
                sizes.append(sum(array.nbytes for array in index.arrays().values()))
                self.assertGreater(index.construction_scratch_bytes(), 0)
                self.assertGreater(index.query_scratch_bytes(), 0)
        self.assertEqual(sizes[:3], [sizes[0]] * 3)
        self.assertEqual(sizes[3:], [sizes[3]] * 3)


if __name__ == '__main__':
    unittest.main()
