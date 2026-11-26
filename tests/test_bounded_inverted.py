import tracemalloc
import unittest

import numpy as np

from pipeline.bounded_indexing import BoundedInvertedIndex, _offsets
from pipeline.flow_retrieval import BruteForce, InvertedIndex, Work


class BoundedInvertedIndexTest(unittest.TestCase):
    def check(self, reference, counts, queries, sizes=None):
        sizes = sizes or (dict(build_chunk=1), dict(build_chunk=5), dict(build_chunk=4096))
        original = InvertedIndex(reference, counts)
        expected = original.score(queries)
        expected_work = Work()
        original.score(queries, expected_work)
        for colors in (False, True):
            baseline = InvertedIndex(reference, counts, colors=colors)
            baseline_arrays = baseline.arrays()
            baseline_work = Work()
            baseline_scores = baseline.score(queries, baseline_work)
            for strategy in (('word', 'direct') if colors else (None,)):
                for size in sizes:
                    kwargs = dict(size)
                    if colors:
                        kwargs['strategy'] = strategy
                    bounded = BoundedInvertedIndex(reference, counts, colors=colors, **kwargs)
                    got_arrays = bounded.arrays()
                    self.assertEqual(got_arrays.keys(), baseline_arrays.keys())
                    for key in baseline_arrays:
                        self.assertEqual(got_arrays[key].dtype, baseline_arrays[key].dtype, (key, strategy, size))
                        np.testing.assert_array_equal(got_arrays[key], baseline_arrays[key],
                                                      err_msg=f'{key} {strategy} {size}')
                    work = Work()
                    scores = bounded.score(queries, work)
                    self.assertEqual(scores.tobytes(), baseline_scores.tobytes(), (colors, strategy, size))
                    self.assertEqual((work.traversals, work.entries, work.missing_traversals, work.missing_entries),
                                     (baseline_work.traversals, baseline_work.entries,
                                      baseline_work.missing_traversals, baseline_work.missing_entries))
        brute = BruteForce(reference, counts).score(queries)
        np.testing.assert_array_equal(expected, brute)

    def test_repeated_colors_and_missing_denominator(self):
        ref = np.array([[0, 0, 1], [1, 1, 0], [1, 1, 0]])
        queries = np.array([[0, 0, 0], [1, 1, 0], [0, 1, 0]])
        self.check(ref, [2, 2, 2], queries)
        ref = np.array([[0, -1, 0], [0, 1, 1], [-1, -1, -1], [-1, 0, -1]])
        queries = np.array([[0, 1, 2], [-1, 0, -1], [-1, 1, -1],
                            [2, -1, -1], [-1, -1, -1], [91000, -1, -1]])
        self.check(ref, [3, 2, 3], queries)

    def test_original_and_color_arrays_match_across_chunks(self):
        rng = np.random.default_rng(1907)
        ref = rng.integers(0, 7, (2053, 23), dtype=np.int16)
        ref[:, 7] = ref[:, 2]
        ref[:, 9] = ref[:, 4]
        ref[::13] = -1
        queries = np.r_[ref[rng.choice(len(ref), 29, replace=False)],
                        rng.integers(-1, 9, (23, 23))]
        self.check(ref, [7] * 23, queries, sizes=(dict(build_chunk=1), dict(build_chunk=64),
                                                  dict(build_chunk=2053)))

    def test_empty_reference_and_empty_tokens(self):
        rng = np.random.default_rng(5)
        queries = rng.integers(-1, 4, (11, 4))
        self.check(np.empty((0, 4), np.int16), [3] * 4, queries)
        ref = np.zeros((7, 4), np.int16)
        ref[:, 2] = -1
        self.check(ref, [3, 3, 3, 3], queries)

    def test_offset_overflow_uses_total_postings(self):
        with self.assertRaises(ValueError):
            _offsets(np.array([np.iinfo(np.uint32).max, 1], dtype=np.uint32))

    def test_rejects_invalid_inputs_like_original(self):
        bad = [([[2]], [2]), ([[-2]], [3]), ([[0.0]], [2]), ([[0, 1]], [2]),
               ([[0]], [0]), ([[0]], [70000])]
        for reference, counts in bad:
            with self.assertRaises(ValueError):
                InvertedIndex(reference, counts)
            with self.assertRaises(ValueError):
                BoundedInvertedIndex(reference, counts)
        with self.assertRaises(ValueError):
            BoundedInvertedIndex([[0]], [2], build_chunk=0)
        with self.assertRaises(ValueError):
            BoundedInvertedIndex([[0]], [2], colors=True, strategy='invalid')

    def test_refinement_scratch_is_vocabulary_bounded(self):
        rng = np.random.default_rng(77)
        layout = np.r_[np.uint32(0), np.cumsum(np.full(9, 4, dtype=np.uint32), dtype=np.uint32)]
        peaks = {}
        for rows in (512, 4096):
            ref = rng.integers(0, 4, (rows, 9), dtype=np.int16)
            tracemalloc.start()
            try:
                BoundedInvertedIndex(ref, [4] * 9, colors=True, strategy='word')
                peaks[rows] = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
        self.assertEqual(list(peaks), [512, 4096])
        self.assertLess(max(peaks.values()), 2**20, peaks)

    def test_scratch_estimate_ignores_reference_size(self):
        rng = np.random.default_rng(78)
        small = rng.integers(0, 4, (64, 9), dtype=np.int16)
        large = rng.integers(0, 4, (4096, 9), dtype=np.int16)
        for colors, strategy in ((False, None), (True, 'word'), (True, 'direct')):
            kwargs = {'colors': colors, 'build_chunk': 37}
            if strategy:
                kwargs['strategy'] = strategy
            a = BoundedInvertedIndex(small, [4] * 9, **kwargs)
            b = BoundedInvertedIndex(large, [4] * 9, **kwargs)
            self.assertEqual(a.scratch_bytes(), b.scratch_bytes())
            self.assertGreater(a.scratch_bytes(), 0)


if __name__ == '__main__':
    unittest.main()
