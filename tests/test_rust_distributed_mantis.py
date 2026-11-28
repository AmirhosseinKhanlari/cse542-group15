"""Socket-level correctness of the Mantis plain-bitmap backend (Mt) and --cells-out (build flow_distributed --release).

Separate OS processes over loopback TCP, the same staging and oracle as tests/test_rust_distributed.py:
- Mt (and Ck, which has never been TCP-tested with empty shards) votes equal the independent knn_oracle;
- Mt's heap and mmap TCP cells equal Ck's, including the full top-10 prefix and its boundary ties;
- --cells-out is refused for the TOP1 partition backend;
- direct mode for Mt (heap and mmap) equals the oracle.
"""
import subprocess
import unittest

import numpy as np

from experiments.rust_distributed_check import BIN, command, run, workers
from experiments.rust_native_stage import knn_oracle
from tests import test_rust_distributed as baseline


def coordinate_cells(stage, arm, work, count, configs, batch, **worker_options):
    work.mkdir()
    with workers(stage, arm, work, count, **worker_options) as endpoints:
        run('coordinate', manifest=stage/'manifest.txt', queries=stage/'queries.npy', endpoints=','.join(endpoints),
            backend=arm, configs=configs, batch_size=batch, out=work/'votes.npy', metrics_out=work/'metrics.txt',
            cells_out=work/'cells.npy')
    return np.load(work/'votes.npy'), np.load(work/'cells.npy')


@unittest.skipUnless(BIN.exists(), 'build flow_distributed --release for socket tests')
class MantisDistributedTest(unittest.TestCase):
    setUp = baseline.DistributedTest.setUp
    stage = baseline.DistributedTest.stage

    def test_mantis_and_ck_global_votes(self):
        for n, w, copies in [(129, 1, 1), (63, 2, 1), (65, 4, 2), (1, 8, 1), (0, 2, 1), (64, 4, 1), (1025, 4, 1)]:
            stage, ref, y, q = self.stage(n, w, copies=copies)
            classes = int(max(y, default=0)) + 1
            for grid in [[(2, 5), (1, 0), (1, -3)], [(9000, 7), (2, 3)], [(1, -1)]]:
                expected = knn_oracle(ref, y, q, grid, classes)
                for arm in ('Mt', 'Ck'):
                    with self.subTest(n=n, w=w, arm=arm, grid=grid):
                        work = stage/f'{arm}-{grid[0][0]}-{grid[0][1]}'
                        votes, _ = coordinate_cells(stage, arm, work, w, ','.join(f'{k}:{r}' for k, r in grid), 35)
                        self.assertEqual(votes.dtype, np.dtype('<i8'))
                        np.testing.assert_array_equal(votes, expected)

    def test_tcp_modes_match_ck_and_brute_force_top_ten_with_ties(self):
        stage, ref, y, q = self.stage(1025, 4)
        features = ref.shape[1]
        grid = f'1:{features},10:{features}'
        _, cells_ck = coordinate_cells(stage, 'Ck', stage/'ck', 4, grid, 16)
        for mode in ('heap', 'mmap'):
            _, cells = coordinate_cells(stage, 'Mt', stage/mode, 4, grid, 16, mantis_mode=mode)
            np.testing.assert_array_equal(cells, cells_ck)
            self.assertFalse(list(stage.glob('worker-*/mantis-*')))
        self.assertEqual(cells_ck.shape, (len(q), int(y.max()) + 1, features + 1))
        per_level = cells_ck.sum(axis=1)
        for i, row in enumerate(q):
            valid = row >= 0
            if not valid.any():
                self.assertEqual(per_level[i].sum(), 0)
                continue
            dist = ((ref != row) & valid).sum(axis=1)
            d1 = int(dist.min())
            self.assertEqual(int(np.flatnonzero(per_level[i])[0]), d1)
            self.assertEqual(int(per_level[i, d1]), int((dist == d1).sum()))
            nearest = np.sort(dist)[:10]
            observed = np.repeat(np.arange(features + 1), np.minimum(per_level[i], 10))[:10]
            np.testing.assert_array_equal(observed, nearest)
            cutoff = nearest[-1]
            for label in range(cells_ck.shape[1]):
                expected = np.bincount(dist[y == label], minlength=features + 1)
                np.testing.assert_array_equal(cells_ck[i, label, :cutoff+1], expected[:cutoff+1])

    def test_cells_out_refused_for_partition_backend(self):
        stage, *_ = self.stage(10, 1)
        out = stage/'a'
        out.mkdir()
        proc = subprocess.run(command('coordinate', manifest=stage/'manifest.txt', queries=stage/'queries.npy',
                                      endpoints='127.0.0.1:9', backend='A', configs='1:3', out=out/'votes.npy',
                                      cells_out=out/'cells.npy'), capture_output=True, text=True, timeout=60)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('cells-out', proc.stderr)
        self.assertFalse((out/'votes.npy').exists())

    def test_mantis_direct_heap_and_mmap(self):
        rng = np.random.default_rng(7)
        root = self.root/'direct'
        root.mkdir()
        ref = rng.integers(0, 4, (700, 6), dtype=np.int16)
        y = rng.integers(0, 2, 700).astype('uint8')
        q = rng.integers(-1, 6, (40, 6), dtype=np.int16)
        q[0] = -1
        for name, value in [('reference', ref), ('labels', y), ('queries', q), ('counts', [4]*6)]:
            np.save(root/f'{name}.npy', value)
        grid = [(1, 6), (5, 2), (300, 6), (2, -1)]
        expected = knn_oracle(ref, y, q, grid, 2)
        for mode in ('heap', 'mmap'):
            out = root/f'votes-{mode}.npy'
            run('direct', reference=root/'reference.npy', labels=root/'labels.npy', counts=root/'counts.npy',
                queries=root/'queries.npy', backend='Mt', configs=','.join(f'{k}:{r}' for k, r in grid),
                out=out, mantis_mode=mode, batch_size=13)
            np.testing.assert_array_equal(np.load(out), expected)
            self.assertEqual(sorted(p.name for p in root.iterdir() if 'mantis' in p.name), [],
                             'scratch index and labels must be removed')


if __name__ == '__main__':
    unittest.main()
