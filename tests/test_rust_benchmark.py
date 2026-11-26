"""Smoke-check the native benchmark protocol when its release worker is available."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.brute_memory_benchmark import METHODS, make, _bounded, _index
from experiments.rust_benchmark import BINARY, run


class RustBenchmarkAdmissionTest(unittest.TestCase):
    def test_changed_workload_is_rejected_before_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'input'
            root.mkdir()
            (root / 'workload.npz').write_bytes(b'changed')
            (root / 'verified.json').write_text('{"workload_sha256": "not-the-hash"}')
            out = Path(tmp) / 'output'
            with patch('experiments.rust_benchmark.guard', return_value=0):
                with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                    run(root, out, [4000], 1)
            self.assertFalse(out.exists())


@unittest.skipUnless(BINARY.is_file(), 'build the release rust_bench worker first')
class RustBenchmarkTest(unittest.TestCase):
    def test_worker_scores_and_phase_protocol(self):
        ref = np.array([[0, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=np.int16)
        q = np.array([[0, 1, 0], [1, 0, 1], [-1, 1, 0]], dtype=np.int16)
        counts = np.array([2, 2, 2], dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, value in [('reference', ref), ('queries', q), ('counts', counts)]:
                np.save(root / f'{name}.npy', value)
            for method in METHODS:
                with self.subTest(method=method):
                    scores, singles = root / f'{method}_scores.npy', root / f'{method}_single.npy'
                    cmd = [str(BINARY), method, *(str(root / f'{n}.npy') for n in ('reference', 'counts', 'queries')),
                           str(scores), str(singles)]
                    result = subprocess.run(cmd, input='\n' * 4, capture_output=True, text=True, check=True)
                    lines = result.stdout.splitlines()
                    self.assertEqual(lines[:4], ['before_build', 'after_build', 'before_query', 'after_query'])
                    metrics = json.loads(lines[4])
                    config = _bounded() if method == 'bounded' else _index() if method.startswith('bounded-') else None
                    expected = make(method, ref, counts, config).score(q)
                    np.testing.assert_array_equal(np.load(scores), expected)
                    np.testing.assert_array_equal(np.load(singles), expected)
                    self.assertEqual(metrics['resident_bytes'],
                                     sum(a.nbytes for a in make(method, ref, counts, config).arrays().values()))
                    self.assertEqual(len(metrics['batch_ns']), 1)
                    self.assertEqual(len(metrics['single_ns']), len(q))


if __name__ == '__main__':
    unittest.main()
