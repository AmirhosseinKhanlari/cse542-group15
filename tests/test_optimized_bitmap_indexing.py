import unittest

import numpy as np

from pipeline.flow_retrieval import BruteForce, Work
from pipeline.optimized_bitmap_indexing import OptimizedBitmapIndex, OptimizedColorBitmapIndex


class OptimizedBitmapTest(unittest.TestCase):
    def test_exact_complete_missing_and_boundaries(self):
        rng = np.random.default_rng(841)
        for rows in (0, 1, 63, 64, 65, 129, 300):
            for missing in (False, True):
                ref = rng.integers(0, 4, (rows, 12), dtype=np.int16)
                ref[:, 1:5] = ref[:, :1]
                if missing:
                    ref[::7, ::3] = -1
                queries = rng.integers(-1, 7, (31, 12), dtype=np.int16)
                queries[0] = -1
                queries[1] = 0
                expected = BruteForce(ref, [4] * 12).score(queries)
                for cls in (OptimizedBitmapIndex, OptimizedColorBitmapIndex):
                    for chunk in (1, 2, 5):
                        index = cls(ref, [4] * 12, build_chunk=7, query_word_chunk=chunk)
                        np.testing.assert_array_equal(index.score(queries), expected)
                        np.testing.assert_array_equal(index.score(queries, Work()), expected)
                        np.testing.assert_array_equal(index.score(queries[:0]), expected[:0])


if __name__ == '__main__':
    unittest.main()
