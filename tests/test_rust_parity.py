import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from experiments import rust_parity

REPO = Path(__file__).resolve().parents[1]
# Only a binary native to this OS: e.g. a Windows build seen from WSL cannot open Linux temp paths.
BINARY = REPO / 'rust' / 'flow_index' / 'target' / 'release' / ('flow-index.exe' if os.name == 'nt' else 'flow-index')
QUICK = ('repeated_colors', 'missing_denominator', 'word_boundary_65', 'error_zero_count', 'error_queries_float')


class RustParityExportTest(unittest.TestCase):
    def test_export_writes_inputs_variants_and_python_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'parity'
            manifest = rust_parity.export(out, prefixes=QUICK, log=lambda line: None)
            self.assertEqual(set(manifest['cases']), {'repeated_colors', 'missing_denominator',
                                                      'word_boundary_65_rows', 'error_zero_count',
                                                      'error_queries_float'})
            self.assertEqual(json.loads((out / 'manifest.json').read_text())['numpy'], np.__version__)
            case = out / 'missing_denominator'
            lines = (case / 'variants.txt').read_text().splitlines()
            ids = [line.split()[0] for line in lines]
            self.assertEqual(len(ids), len(set(ids)))
            for method in rust_parity.METHODS:
                self.assertIn(method, ids)
            color = case / 'expected' / 'bounded-color-direct-bc5'
            self.assertTrue((color / 'arrays' / 'token_to_color.npy').is_file())
            self.assertEqual(np.load(color / 'work.npy').dtype, np.dtype('<i8'))
            np.testing.assert_array_equal(np.load(color / 'scores.npy'),
                                          np.load(case / 'expected' / 'brute' / 'scores.npy'))
            summary = case / 'expected' / 'partition-word-b7'
            self.assertEqual(np.load(summary / 'token_class.npy').dtype, np.dtype('<u4'))
            # Error variants record a rejection and no outputs.
            self.assertFalse((out / 'error_zero_count' / 'expected').exists())
            with self.assertRaises(FileExistsError):
                rust_parity.export(out, prefixes=QUICK, log=lambda line: None)

    def test_export_rejects_error_variants_python_accepts(self):
        with self.assertRaises(AssertionError):
            rust_parity.expected('error', {'method': 'brute'}, np.array([[0]]), [2], None)

    @unittest.skipUnless(BINARY.is_file(),
                         'build rust/flow_index first: cargo build --release --manifest-path rust/flow_index/Cargo.toml')
    def test_rust_port_reproduces_python_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'parity'
            rust_parity.export(out, prefixes=QUICK, log=lambda line: None)
            result = subprocess.run([str(BINARY), 'parity', str(out)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('0 failure(s)', result.stdout)


if __name__ == '__main__':
    unittest.main()
