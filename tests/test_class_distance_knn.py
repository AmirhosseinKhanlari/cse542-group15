import tracemalloc
import unittest

import numpy as np

from pipeline.class_distance_knn import (
    PackedMismatchScanner, build_histogram, build_shard_histograms,
    contiguous_shards, interleaved_shards, merge_histograms,
    one_pass_knn_counts, two_pass_knn_counts,
)
from pipeline.flow_retrieval import BruteForce


def fixture(seed=542, rows=81, features=17, classes=3):
    rng = np.random.default_rng(seed)
    reference = rng.integers(0, 4, (rows, features), dtype=np.int16)
    labels = rng.integers(0, classes, rows, dtype=np.int64)
    queries = rng.integers(-1, 5, (9, features), dtype=np.int64)
    queries[0] = -1
    queries[1] = reference[3]
    queries[2] = reference[0]
    return reference, np.full(features, 4, dtype=np.int32), labels, queries


class ClassDistanceKNNTest(unittest.TestCase):
    def test_distances_match_existing_scorer(self):
        reference, counts, labels, queries = fixture()
        scanner = PackedMismatchScanner(reference, counts, query_block=3, ref_chunk=7, build_chunk=11)
        scores = BruteForce(reference, counts).score(queries)
        distances = np.empty((len(queries), len(reference)), dtype=np.int64)
        for i, j, b, m, block, _ in scanner.mismatch_chunks(queries):
            distances[i:i + b, j:j + m] = block
        for qi, query in enumerate(queries):
            valid = int((query >= 0).sum())
            if not valid:
                self.assertTrue(np.isnan(scores[qi]))
                continue
            block = distances[qi]
            self.assertTrue((block >= 0).all())
            self.assertAlmostEqual(float(scores[qi]), (valid - int(block.min())) / valid, places=12)
            mask = query >= 0
            for row in (0, 7, 40, len(reference) - 1):
                manual = int(np.count_nonzero(query[mask] != reference[row][mask]))
                self.assertEqual(int(block[row]), manual)

    def test_shard_merge_is_bit_identical(self):
        reference, counts, labels, queries = fixture()
        scanner = PackedMismatchScanner(reference, counts, query_block=4, ref_chunk=13, build_chunk=5)
        for limit in (None, 3, 17):
            single = build_histogram(scanner, labels, queries, max_distance=limit)
            shards = (contiguous_shards(len(reference), 4), interleaved_shards(len(reference), 4),
                      contiguous_shards(len(reference), 100))
            for parts in shards:
                local = build_shard_histograms(scanner, labels, queries, parts, max_distance=limit)
                np.testing.assert_array_equal(merge_histograms(local).counts, single.counts)
                np.testing.assert_array_equal(merge_histograms(reversed(local)).counts, single.counts)

    def test_knn_matches_both_bounded_baselines(self):
        reference, counts, labels, queries = fixture(rows=64)
        scanner = PackedMismatchScanner(reference, counts, query_block=5, ref_chunk=11, build_chunk=9)
        hist = build_histogram(scanner, labels, queries)
        for k in (1, 2, 5, 16, 64, 100):
            for radius in (-1, 0, 1, 2, 5, 17, 25):
                expected = two_pass_knn_counts(scanner, labels, queries, k, radius)
                baseline = one_pass_knn_counts(scanner, labels, queries, k, radius)
                got = hist.knn_counts(k, radius)
                np.testing.assert_array_equal(baseline, expected, f'baseline k={k} r={radius}')
                np.testing.assert_array_equal(got, expected, f'histogram k={k} r={radius}')

    def test_inclusive_radius_and_boundary_ties(self):
        reference = np.array([[0, 0], [0, 1], [0, 1], [1, 1]], dtype=np.int16)
        counts, labels = np.array([2, 2]), np.array([0, 1, 2, 0], dtype=np.int64)
        queries = np.array([[0, 0], [-1, -1]], dtype=np.int64)
        scanner = PackedMismatchScanner(reference, counts, query_block=2, ref_chunk=3, build_chunk=2)
        hist = build_histogram(scanner, labels, queries)
        np.testing.assert_array_equal(hist.knn_counts(2, 1)[0], [1, 1, 1])
        np.testing.assert_array_equal(hist.knn_counts(1, 1)[0], [1, 0, 0])
        np.testing.assert_array_equal(hist.knn_counts(2, 0)[0], [1, 0, 0])
        np.testing.assert_array_equal(hist.knn_counts(2, -1)[0], [0, 0, 0])
        np.testing.assert_array_equal(hist.knn_counts(2, 5)[0], [1, 1, 1])
        np.testing.assert_array_equal(hist.knn_counts(5, 5)[0], [2, 1, 1])
        np.testing.assert_array_equal(hist.knn_counts(5, 1)[0], [1, 1, 1])
        np.testing.assert_array_equal(hist.knn_counts(2, 1)[1], [0, 0, 0])

    def test_empty_inputs_and_validation(self):
        reference = np.array([[0, 0], [1, 1]], dtype=np.int16)
        counts, labels = np.array([2, 2]), np.array([0, 1], dtype=np.int64)
        queries = np.array([[-1, -1], [0, 0]], dtype=np.int64)
        scanner = PackedMismatchScanner(reference, counts)
        hist = build_histogram(scanner, labels, queries)
        np.testing.assert_array_equal(hist.knn_counts(1, 2), [[0, 0], [1, 0]])
        empty = PackedMismatchScanner(np.empty((0, 2), np.int16), counts)
        empty_hist = build_histogram(empty, np.empty(0, np.int64), queries)
        np.testing.assert_array_equal(empty_hist.knn_counts(3, 2), np.zeros((2, 1), dtype=np.int64))
        np.testing.assert_array_equal(one_pass_knn_counts(empty, np.empty(0, np.int64), queries, 3, 2),
                                      np.zeros((2, 1), dtype=np.int64))
        with self.assertRaises(ValueError):
            PackedMismatchScanner([[0, 0]], [20, 20])
        with self.assertRaises(ValueError):
            PackedMismatchScanner([[-1, 0]], [2, 2])
        with self.assertRaises(ValueError):
            build_histogram(scanner, [0], queries)
        with self.assertRaises(ValueError):
            hist.knn_counts(0, 1)
        with self.assertRaises(ValueError):
            merge_histograms([])

    def test_scratch_does_not_grow_with_reference_size(self):
        rng = np.random.default_rng(11)
        peaks = {}
        for rows in (512, 4096):
            reference = rng.integers(0, 10, (rows, 16), dtype=np.int16)
            scanner = PackedMismatchScanner(reference, [10] * 16,
                                            query_block=8, ref_chunk=64, build_chunk=256)
            next(iter(scanner.mismatch_chunks(reference[:1])))
            tracemalloc.start()
            seen = 0
            for _, _, _, m, _, _ in scanner.mismatch_chunks(rng.integers(0, 10, (32, 16))):
                seen += m
            peaks[rows] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            self.assertTrue(seen)
        self.assertLess(max(peaks.values()), 4 * 2**20, peaks)
        self.assertLess(peaks[4096], peaks[512] * 2, peaks)


if __name__ == '__main__':
    unittest.main()
