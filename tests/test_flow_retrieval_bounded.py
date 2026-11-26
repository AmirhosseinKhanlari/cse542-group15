import tracemalloc
import unittest

import numpy as np

from experiments.feature_overlap_feasibility import flow_novelty
from pipeline.flow_retrieval import BoundedBruteForce, BruteForce

SIZES = [dict(query_block=1, ref_chunk=1, build_chunk=1), dict(query_block=3, ref_chunk=7, build_chunk=5),
         dict(), dict(query_block=64, ref_chunk=100000, build_chunk=100000)]


class BoundedBruteForceTest(unittest.TestCase):
    """The bounded variant must reproduce BruteForce bit for bit, layout and scores."""

    def same(self, reference, queries, counts, sizes=SIZES):
        original = BruteForce(reference, counts)
        expected = original.score(queries)
        for kw in sizes:
            bounded = BoundedBruteForce(reference, counts, **kw)
            self.assertEqual(bounded.packed, original.packed)
            np.testing.assert_array_equal(bounded.data, original.data)
            self.assertEqual(bounded.data.dtype, original.data.dtype)
            self.assertEqual(bounded.arrays().keys(), original.arrays().keys())
            got = bounded.score(queries)
            # Bit-level equality, including NaN positions.
            self.assertEqual(got.tobytes(), expected.tobytes(), kw)
        return expected

    def test_packed_random_against_original_and_oracle(self):
        rng = np.random.default_rng(542)
        for features in (1, 15, 16, 17, 57, 64):
            ref = rng.integers(0, 10, (300, features), dtype=np.int16)
            queries = np.r_[ref[rng.choice(300, 20)], rng.integers(-1, 12, (30, features))].astype(np.int64)
            queries[-1] = -1
            expected = self.same(ref, queries, [10] * features)
            np.testing.assert_array_equal(1 - expected, flow_novelty(queries, ref))

    def test_unpacked_missing_and_wide_bins(self):
        rng = np.random.default_rng(7)
        ref = rng.integers(0, 10, (257, 23), dtype=np.int16)
        ref[rng.random(ref.shape) < .2] = -1
        ref[5] = -1
        queries = rng.integers(-1, 11, (41, 23))
        queries[3] = -1
        self.same(ref, queries, [10] * 23)
        wide = rng.integers(0, 40, (90, 9))
        self.same(wide, rng.integers(-1, 45, (13, 9)), [40] * 9)

    def test_many_features_use_wider_accumulator(self):
        rng = np.random.default_rng(3)
        ref = rng.integers(0, 3, (50, 300), dtype=np.int16)
        queries = np.r_[ref[:4], rng.integers(-1, 4, (6, 300))]
        self.same(ref, queries, [3] * 300, [dict(query_block=4, ref_chunk=16, build_chunk=9)])
        self.assertEqual(BoundedBruteForce(ref, [3] * 300)._scratch()[2].dtype, np.uint16)

    def test_edge_cases_from_original_suite(self):
        ref = np.array([[0, -1, 0], [0, 1, 1], [-1, -1, -1], [-1, 0, -1]])
        queries = np.array([[0, 1, 2], [-1, 0, -1], [-1, 1, -1], [2, -1, -1], [-1, -1, -1], [91000, -1, -1]])
        for r in (ref, ref[:1], ref[:0], ref[1:2]):
            self.same(r, queries, [3, 2, 3])
        self.same(np.empty((0, 3), np.int16), queries, [3, 2, 3])
        rng = np.random.default_rng(790)
        ref = rng.integers(0, 10, (2053, 57), dtype=np.int16)
        q = ref[rng.choice(len(ref), 37, replace=False)].astype(np.int64)
        q[::2, :16], q[::2, 16:21], q[-1] = 11, -1, -1
        self.same(ref, q, [10] * 57)

    def test_rejects_like_original(self):
        bad = [([[2]], [2]), ([[-2]], [3]), ([[0.0]], [2]), ([[0, 1]], [2]), ([[0]], [0]), ([[0]], [70000])]
        for ref, counts in bad:
            with self.assertRaises(ValueError):
                BruteForce(ref, counts)
            with self.assertRaises(ValueError):
                BoundedBruteForce(ref, counts)
        with self.assertRaises(ValueError):
            BoundedBruteForce([[0]], [2], ref_chunk=0)
        brute = BoundedBruteForce([[0]], [2])
        for invalid in ([1], [[1, 2]], [[-2]], [[1.0]]):
            with self.assertRaises(ValueError):
                brute.score(invalid)

    def test_scratch_does_not_grow_with_reference_or_batch(self):
        rng = np.random.default_rng(11)
        peaks = {}
        for rows, batch in ((4000, 50), (16000, 50), (16000, 2000)):
            ref = rng.integers(0, 10, (rows, 57), dtype=np.int16)
            q = rng.integers(0, 10, (batch, 57))
            index = BoundedBruteForce(ref, [10] * 57, query_block=32, ref_chunk=512, build_chunk=1024)
            index.score(q[:1])                       # allocate the reusable buffers first
            tracemalloc.start()
            index.score(q)
            peaks[rows, batch] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        # Scratch is bounded by the block/chunk sizes (well under 1 MiB here), not by rows or batch size.
        self.assertLess(max(peaks.values()), 2**20, peaks)


if __name__ == '__main__':
    unittest.main()
