"""Focused checks for the local follow-ups: factorial sweeps, k-stop and weighted arms over TCP, real-reference
staging rules and the crossover report. Synthetic fixtures only; socket tests need `flow_distributed --release`
(or FLOW_DISTRIBUTED_BIN)."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import factorial_report, rust_distributed_bench as bench, stage_real_reference as staging
from experiments.rust_distributed_check import BIN, coordinate, run
from experiments.rust_native_stage import knn_oracle

NEW_ARMS = ('Ck', 'Dk', 'Bw')


class SweepScheduleTest(unittest.TestCase):
    def test_sweeps_are_single_configs_and_deduplicated(self):
        both = bench.sweep_grids(['r', 'k'])
        self.assertTrue(all(len(v) == 1 for v in both.values()))
        configs = [v[0] for v in both.values()]
        self.assertEqual(len(configs), len(set(configs)))
        self.assertEqual(len(configs), len(bench.R_SWEEP) + len(bench.K_SWEEP) - 1)  # (1, 57) is shared
        self.assertIn('k1r57', both)
        self.assertEqual([c for c in configs if c[0] == 1], [(1, r) for r in (0, 1, 2, 3, 5, 8, 13, 21, 34, 57)])
        self.assertEqual(list(bench.sweep_grids(['k'])), [f'k{k}r57' for k, _ in bench.K_SWEEP])
        # Sweep points are accepted as --grids names (scheduled one epoch at a time by the EC2 script).
        with mock.patch('sys.argv', ['b', 'bench', '--input', 'x', '--out', 'y', '--grids', 'k128r57', 'tight']), \
             mock.patch.object(bench, 'bench') as run:
            bench.main()
        self.assertEqual(run.call_args[0][0].grids, ['k128r57', 'tight'])

    def test_replicated_votes_still_follow_ceil_k_over_copies(self):
        # The oracle identity the sweep relies on for replicated populations.
        rng = np.random.default_rng(5)
        ref = rng.integers(0, 3, (37, 6))
        labels = rng.integers(0, 2, len(ref))
        queries = rng.integers(-1, 4, (9, 6))
        hist = bench.cells(ref, labels, queries)
        for copies, (k, r) in [(4, (9, 6)), (8, (1, 2)), (3, (100, 6))]:
            np.testing.assert_array_equal(bench.votes(hist, copies, [(k, r)]),
                                          copies * bench.votes(hist, 1, [(-(-k // copies), r)]))


class CrossoverReportTest(unittest.TestCase):
    def record(self, arm, k, r, qps, w=0, resp=None, rep=0):
        rec = {'population': 30000, 'arm': arm, 'w': w, 'configs': [[k, r]], 'reference': 'certified-30k',
               'qps': qps, 'end_to_end_ns': int(2000 / qps * 1e9), 'batch_ns': [10**6] * 10, 'rep': rep}
        if resp is not None:
            rec.update(response_bytes=resp * 2000, request_bytes=1000, reduce_ns=10**6)
        return rec

    def test_crossover_located_between_points(self):
        self.assertEqual(factorial_report.crossover([0, 1, 2, 3], [5, 4, 2, 1], [3, 3, 3, 3]), (1, 2, True))
        self.assertIsNone(factorial_report.crossover([0, 1], [5, 4], [1, 1]))
        self.assertEqual(factorial_report.crossings([0, 1, 2, 3], [5, 1, 5, 1], [3, 3, 3, 3]), [(0, 1), (1, 2), (2, 3)])
        self.assertIn('3 times', factorial_report.noisy([0, 1, 2, 3], [5, 1, 5, 1], [3, 3, 3, 3]))

    def test_report_end_to_end(self):
        rows = []
        for r, (b, c) in zip((0, 5, 13, 57), [(100, 300), (100, 250), (95, 80), (90, 50)]):
            rows += [self.record('B', 1, r, b), self.record('C', 1, r, c)]
        for k, (a, h) in zip((1, 128, 1000), [(10, 60), (70, 60), (900, 60)]):
            rows += [self.record('A', k, 57, 50, w=4, resp=a), self.record('B', k, 57, 60, w=4, resp=h)]
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, out = Path(tmp) / 'run', Path(tmp) / 'report'
            run_dir.mkdir()
            (run_dir / 'trials.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows + [{'error': 'x'}]))
            with mock.patch('sys.argv', ['factorial_report', str(run_dir), '--out', str(out)]):
                factorial_report.main()
            text = (out / 'report.md').read_text()
            self.assertIn('C is faster up to r = 5; B is faster from r = 13', text)
            self.assertIn('A (TOP1) responses are smaller up to k = 1; B (HST1) from k = 128', text)
            self.assertEqual(len((out / 'points.csv').read_text().splitlines()), 1 + len(rows))


class StagingRulesTest(unittest.TestCase):
    class Groups:
        def __init__(self, replay):
            self.replay = set(replay)

        def identity(self, cap):
            return cap.split(':')[0]

    def split(self):
        roles = {'p1': 'reference', 'p2': 'calibration', 'p3': 'evaluation', 'p4': 'unknown'}
        types = {'p1:a': 'bold', 'p1:b': 'b17', 'p2:a': 'adware', 'p3:a': 'bold', 'p4:a': 'unknown'}
        return {'roles': roles, 'types': types}

    def test_selection_excludes_query_roles_and_types(self):
        groups = self.Groups(['p1:a', 'p1:b', 'p2:a', 'p3:a', 'p4:a'])
        with mock.patch.object(staging, 'reserved_captures', return_value=frozenset({'zz'})), \
             mock.patch.object(staging, 'check_not_reserved'):
            chosen = staging.select_captures(groups, self.split(), ['reference', 'calibration'], ['bold'])
            self.assertEqual(chosen, {'p1:a': 'bold', 'p2:a': 'adware'})
            with self.assertRaises(ValueError):
                staging.select_captures(groups, self.split(), ['evaluation'], ['bold'])

    def test_reserved_capture_is_refused(self):
        groups = self.Groups(['p1:a', 'p2:a'])
        with mock.patch.object(staging, 'reserved_captures', return_value=frozenset({'p1:a'})):
            with self.assertRaises(AssertionError):
                staging.select_captures(groups, self.split(), ['reference', 'calibration'], ['bold'])

    def test_reservoir_is_independent_of_batch_boundaries(self):
        rows = np.arange(300 * 57, dtype=np.int16).reshape(300, 57) % 7
        src = np.c_[np.arange(300) // 50, np.arange(300) % 50]
        samples = []
        for cuts in ([300], [1, 99, 200], [37] * 8 + [4]):
            pool, start = staging.Reservoir(40, 9), 0
            for n in cuts:
                pool.add(rows[start:start + n], src[start:start + n])
                start += n
            samples.append(pool.ordered())
        for got_rows, got_src in samples[1:]:
            np.testing.assert_array_equal(got_rows, samples[0][0])
            np.testing.assert_array_equal(got_src, samples[0][1])
        self.assertEqual(len(samples[0][0]), 40)
        self.assertTrue(np.all(np.diff(samples[0][1][:, 0] * 100 + samples[0][1][:, 1]) > 0))  # stream order

    def test_duplicate_stats(self):
        ref = np.array([[0, 1], [0, 1], [0, 1], [1, 1], [1, 1]], np.int16)
        labels = np.array([0, 0, 1, 1, 1])
        self.assertEqual(staging.duplicate_stats(ref, labels), {
            'distinct_vectors': 2, 'distinct_vector_label_pairs': 3, 'vectors_with_both_labels': 1, 'max_multiplicity': 3})


@unittest.skipUnless(BIN.exists(), 'build flow_distributed --release (or set FLOW_DISTRIBUTED_BIN)')
class NewArmsSocketTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rng = np.random.default_rng(542)
        pool = rng.integers(0, 3, (40, 7), dtype=np.int16)
        self.ref = pool[rng.integers(0, 40, 1500)]  # heavy duplication and exact ties
        self.y = rng.integers(0, 3, len(self.ref)).astype('uint8')
        self.q = rng.integers(-1, 5, (45, 7), dtype=np.int16)
        self.q[0], self.q[1] = -1, self.ref[0]
        self.src = {}
        for key, value in [('reference', self.ref), ('labels', self.y), ('queries', self.q), ('counts', [3] * 7)]:
            self.src[key] = self.root / f'{key}.npy'
            np.save(self.src[key], value)

    def test_new_arms_tcp_and_direct_equal_oracle(self):
        grids = [[(1, 0)], [(1, 7)], [(1000, 7)], [(2, 2), (64, 7), (1, -1), (5, 3)]]
        for w in (1, 3):
            stage = self.root / f'stage-{w}'
            run('stage', **self.src, workers=w, copies=1, out=stage)
            for grid in grids:
                expected = knn_oracle(self.ref, self.y, self.q, grid, 3)
                configs = ','.join(f'{k}:{r}' for k, r in grid)
                for arm in NEW_ARMS:
                    with self.subTest(w=w, arm=arm, grid=grid):
                        work = self.root / f'{arm}-{w}-{len(grid)}-{grid[0][0]}-{grid[0][1]}'
                        np.testing.assert_array_equal(coordinate(stage, arm, work, w, configs, 17), expected)
                        metrics = dict(l.split(' ', 1) for l in (work / 'metrics.txt').read_text().splitlines())
                        self.assertEqual(metrics['backend'], arm)
                        shard_compute = [int(metrics[f'worker.{i}.compute_ns']) for i in range(w)]
                        self.assertEqual(sum(shard_compute), int(metrics['worker_compute_ns']))
        for arm in NEW_ARMS:
            grid = grids[-1]
            out, metrics = self.root / f'direct-{arm}.npy', self.root / f'direct-{arm}.txt'
            run('direct', reference=self.src['reference'], labels=self.src['labels'], counts=self.src['counts'],
                queries=self.src['queries'], backend=arm, configs=','.join(f'{k}:{r}' for k, r in grid),
                batch_size=10, out=out, metrics_out=metrics)
            np.testing.assert_array_equal(np.load(out), knn_oracle(self.ref, self.y, self.q, grid, 3))
            fields = dict(l.split(' ', 1) for l in metrics.read_text().splitlines())
            pairs = len(np.unique(np.c_[self.ref, self.y], axis=0))  # Bw scans distinct (vector, label) pairs
            self.assertEqual(int(fields['worker.0.distinct_rows']), pairs if arm == 'Bw' else 0)
            self.assertEqual(int(fields['kstop_levels']) > 0, arm != 'Bw')

    def test_real_reference_package_round_trip(self):
        src = self.root / 'real'
        src.mkdir()
        labels = np.repeat(np.array([0, 1], np.uint8), [1350, 150])
        arrays = {'reference': self.ref, 'labels': labels, 'counts': np.full(7, 3, np.int64), 'queries': self.q}
        for name, value in arrays.items():
            np.save(src / f'{name}.npy', value)
        manifest = {'format': 'real-reference-v1', 'replicated': False, 'copies': 1, 'duplicates': {},
                    'files': {f'{n}.npy': bench.sha(src / f'{n}.npy') for n in arrays}}
        (src / 'manifest.json').write_text(json.dumps(manifest))
        pkg = self.root / 'pkg'
        with mock.patch.object(bench, 'guard'), mock.patch.object(bench, 'revision', return_value='test'):
            bench.prepare_real(argparse.Namespace(reference=src, out=pkg, seed=7))
            bench.audit_real(argparse.Namespace(input=pkg, reference=src))
        meta = json.loads((pkg / 'package.json').read_text())
        self.assertEqual((meta['reference_kind'], meta['copies'], meta['population']), ('real', 1, 1500))
        np.testing.assert_array_equal(np.load(pkg / 'expected-grid.npy'),
                                      knn_oracle(self.ref, labels, self.q, bench.GRID))
        # A real factorial sweep through bench() and the report, on the tiny package (direct and one TCP worker).
        sweep = self.root / 'sweep'
        args = argparse.Namespace(input=pkg, out=sweep, workers=[0, 1], arms=['A', 'B', 'Ck', 'Bw'], grids=['grid'],
                                  configs=None, sweep=['k'], batch=200, reps=1, profile=False, endpoints=None)
        with mock.patch.object(bench, 'guard', return_value=0), mock.patch.object(bench, 'revision', return_value='test'):
            bench.bench(args)
        records = [json.loads(l) for l in (sweep / 'trials.jsonl').read_text().splitlines()]
        self.assertEqual(len(records), 2 * 4 * len(bench.K_SWEEP))
        self.assertTrue(all(r['reference'] == 'real' and r['copies'] == 1 and len(r['configs']) == 1 for r in records))
        self.assertTrue(all('worker.0.compute_ns' in r for r in records if r['w'] == 1))
        with mock.patch('sys.argv', ['factorial_report', str(sweep), '--out', str(self.root / 'report')]):
            factorial_report.main()
        self.assertIn('Communication:', (self.root / 'report' / 'report.md').read_text())
        shard = pkg / 'w2' / 'worker-0001' / 'reference.npy'
        tampered = np.load(shard)
        tampered[3, 2] = (tampered[3, 2] + 1) % 3
        np.save(shard, tampered)
        with mock.patch.object(bench, 'guard'), self.assertRaises(AssertionError):
            bench.audit_real(argparse.Namespace(input=pkg, reference=src))


if __name__ == '__main__':
    unittest.main()
