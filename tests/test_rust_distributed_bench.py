import unittest

import numpy as np

from experiments.rust_distributed_bench import cells, votes
from experiments.rust_native_stage import GRID, knn_oracle


class ReplicatedOracleTest(unittest.TestCase):
    def test_scaled_cells_match_expanded_scalar_votes(self):
        rng = np.random.default_rng(542)
        ref = rng.integers(0, 3, (41, 7))
        labels = rng.integers(0, 2, len(ref))
        queries = rng.integers(-1, 5, (25, 7))
        queries[0] = -1
        grid = GRID + [(5, 3), (9, -1)]
        for copies in (1, 8, 32):
            expected = knn_oracle(np.tile(ref, (copies, 1)), np.tile(labels, copies), queries, grid)
            np.testing.assert_array_equal(votes(cells(ref, labels, queries), copies, grid), expected)
