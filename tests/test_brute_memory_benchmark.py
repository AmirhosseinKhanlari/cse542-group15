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
