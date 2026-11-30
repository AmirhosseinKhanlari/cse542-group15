"""Runner contracts; no trial, process, workload artifact or benchmark is needed."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments import class_distance_knn as bench


class RunnerTest(unittest.TestCase):
    def test_cli_routes_grid_and_128_query_default(self):
        with patch.object(bench, 'run') as run:
            bench.main(['in', 'out', '--k', '2', '1000', '--radius', '0', '57', '--shards', '0', '8'])
            opts = run.call_args.kwargs
            self.assertEqual((opts['ks'], opts['radii'], opts['shards'], opts['queries']),
                             ([2, 1000], [0, 57], [0, 8], 128))

    def test_prefix_reads_preserve_row_order_and_own_only_selected_arrays(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = np.arange(60, dtype='<i2').reshape(20, 3)
            np.savez(root/'workload.npz', benign=a, adware=a[::-1], queries=a, counts=[3]*3)
            ref, labels, q, _ = bench.load(root, 10, 2)
            np.testing.assert_array_equal(ref, np.concatenate([a[:9], a[-1:]]))
            np.testing.assert_array_equal(q, a[:2])
            self.assertIsNone(q.base)
            self.assertEqual(labels.dtype, np.uint8)
            np.testing.assert_array_equal(labels, [0]*9 + [1])
            with self.assertRaises(ValueError):
                bench.load(root, 10, 21)

    def test_refuses_reused_shared_or_input_output_directories(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            inputs = parent / 'in'
            inputs.mkdir()
            link = parent / 'link'
            link.symlink_to(inputs, target_is_directory=True)
            for bad in (inputs, inputs/'new', link/'new'):
                with self.assertRaises((ValueError, FileExistsError)):
                    bench.new_output(inputs, bad)
            out = parent/'fresh'
            bench.new_output(inputs, out)
            with self.assertRaises(FileExistsError):
                bench.new_output(inputs, out)

    def test_reserve_override_fails_before_read_or_launch(self):
        with patch.dict(os.environ, CSE542_ALLOW_FINAL_TEST='1'), patch.object(bench, 'isolated') as launch:
            with self.assertRaisesRegex(ValueError, 'reserve override'):
                bench.main(['missing', 'out'])
            launch.assert_not_called()

    def test_certification_does_not_accept_wrong_or_missing_configuration(self):
        for bad in ({'2:1': 'abc'}, {'2:0': 'def'}, {}):
            with self.assertRaises(ValueError):
                bench.check_digests([[2, 0]], bad, {'2:0': 'abc'})

    def test_low_memory_refusal_precedes_opening_workload_in_child(self):
        with patch.object(bench, 'guard', side_effect=RuntimeError('not admitted')), patch.object(bench, 'load') as load:
            self.assertEqual(bench.trial({})['outcome'], 'not_admitted')
            load.assert_not_called()

    def test_incorrect_trial_stops_suite_without_publishing_success(self):
        with TemporaryDirectory() as tmp, patch.object(bench, 'guard'), patch.object(bench, 'verify_inputs'), \
             patch.object(bench, 'code_version', return_value={}), patch.object(bench, 'sha', return_value='test'), \
             patch.object(bench, 'isolated', side_effect=[{'outcome': 'completed', 'digests': {'1:0': 'oracle'}},
                                                         {'outcome': 'completed', 'digests': {'1:0': 'wrong'}}]) as jobs:
            out = Path(tmp).resolve() / 'new'
            with self.assertRaisesRegex(RuntimeError, 'incorrect'):
                bench.main([str(out.parent / 'input'), str(out), '--k', '1', '--radius', '0'])
            self.assertEqual(jobs.call_count, 2)
            self.assertFalse((out / 'summary.json').exists())
            self.assertIn('"outcome": "incorrect"', (out / '1000-0-0-histogram-0.json').read_text())

    def test_untimed_certificate_uses_all_ties_and_no_missing_only_rows(self):
        r = np.array([[1, 0], [0, 1], [1, 1]], np.int16)
        q = np.array([[0, 0], [-1, -1]])
        cfg = [(1, 1), (10, 2)]
        expected = np.array([[[1, 1], [0, 0]], [[1, 2], [0, 0]]])
        self.assertEqual(bench.oracle(r, np.array([0, 1, 1]), q, cfg), bench.digests(cfg, expected))

    def test_controller_selects_fresh_single_thread_child_per_call(self):
        with patch.object(bench.subprocess, 'run') as spawn:
            spawn.return_value.returncode = 0
            spawn.return_value.stdout = '{"outcome": "completed"}'
            bench.isolated({'method': 'heap'})
            bench.isolated({'method': 'partition'})
            self.assertEqual(spawn.call_count, 2)
            call = spawn.call_args
            self.assertEqual(call.args[0][0], bench.sys.executable)
            self.assertEqual(call.args[0][-1], '--worker')
            for key in bench.THREADS:
                self.assertEqual(call.kwargs['env'][key], '1')
