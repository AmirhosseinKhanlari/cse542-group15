import unittest

import numpy as np

from experiments import brute_memory_benchmark as benchmark
from pipeline.flow_retrieval import InvertedIndex


class BruteMemoryBenchmarkTest(unittest.TestCase):
    def test_index_plans_cover_every_arm(self):
        arms = {'brute', 'bounded', 'inverted', 'color', 'bounded-inverted',
                'bounded-color-word', 'bounded-color-direct'}
        jobs = benchmark.plan('index-light', 1)
        self.assertEqual({job[1] for job in jobs}, arms)
        self.assertEqual(len({job[0] for job in jobs}), len(jobs))

    def test_bitmap_plan_adds_arms_without_changing_existing_index_plans(self):
        expected = {'brute', 'bounded', 'inverted', 'color', 'bounded-inverted',
                    'bounded-color-word', 'bounded-color-direct'}
        self.assertEqual({job[1] for job in benchmark.plan('index-light', 1)}, expected)
        jobs = benchmark.plan('bitmap-smoke', 2)
        self.assertEqual({job[1] for job in jobs}, expected | {'bitmap', 'bitmap-color'})
        self.assertEqual(len({job[0] for job in jobs}), len(jobs))
        self.assertTrue(all(not job[7] for job in jobs))
        self.assertTrue(all(job[7] for job in benchmark.plan('bitmap-smoke-trace', 1)))

    def test_bitmap_benchmark_arms_match_brute_force(self):
        rng = np.random.default_rng(815)
        ref = rng.integers(0, 5, (65, 8), dtype=np.int16)
        ref[::7, 3] = -1
        ref[:, 1] = ref[:, 0]
        queries = rng.integers(-1, 7, (11, 8), dtype=np.int16)
        expected = benchmark.make('brute', ref, [5] * 8, {}).score(queries)
        for method in ('bitmap', 'bitmap-color', 'bitmap-opt', 'bitmap-color-opt'):
            index = benchmark.make(method, ref, [5] * 8,
                                   {'build_chunk': 9, 'query_word_chunk': 1})
            np.testing.assert_array_equal(index.score(queries), expected)
            self.assertGreater(index.vocabulary_size(), 0)
            self.assertGreater(index.construction_scratch_bytes(), 0)
            self.assertGreater(index.query_scratch_bytes(), 0)
            density = benchmark._bitmap_density(index.bitmaps, index.rows)
            self.assertGreaterEqual(density, 0.0)
            self.assertLessEqual(density, 1.0)
            if method in ('bitmap-color', 'bitmap-color-opt'):
                self.assertGreaterEqual(index.actual_color_count(), 0)

    def test_bounded_index_arms_match_original_arrays_and_scores(self):
        rng = np.random.default_rng(811)
        ref = rng.integers(0, 6, (257, 9), dtype=np.int16)
        ref[rng.random(ref.shape) < .12] = -1
        counts = [6] * 9
        queries = rng.integers(-1, 8, (19, 9))
        for method, colors in (('bounded-inverted', False), ('bounded-color-word', True),
                               ('bounded-color-direct', True)):
            got = benchmark.make(method, ref, counts, {'build_chunk': 37})
            expected = InvertedIndex(ref, counts, colors=colors)
            got_arrays, expected_arrays = got.arrays(), expected.arrays()
            self.assertEqual(got_arrays.keys(), expected_arrays.keys())
            for key in expected_arrays:
                self.assertEqual(got_arrays[key].dtype, expected_arrays[key].dtype)
                np.testing.assert_array_equal(got_arrays[key], expected_arrays[key])
            self.assertEqual(got.score(queries).tobytes(), expected.score(queries).tobytes())
            self.assertGreater(got.scratch_bytes(), 0)


if __name__ == '__main__':
    unittest.main()
