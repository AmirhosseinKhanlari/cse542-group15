"""Exporter and native-oracle checks for the Rust kNN / bitmap ports (no reference data needed)."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

import numpy as np

from experiments.rust_knn_parity import REFERENCE_REVISION
from experiments.rust_native_stage import GRID, knn_oracle

REPO = Path(__file__).resolve().parents[1]
BINARY = REPO / 'rust' / 'flow_index' / 'target' / 'release' / ('flow-index.exe' if os.name == 'nt' else 'flow-index')
QUICK = ('knn_global_boundary', 'knn_tied_full_shards', 'knn_error_overlap', 'bitmap_missing_65', 'bitmap_error_bin')


def exhaustive(reference, labels, queries, configurations, classes):
    """Scalar oracle of the Python kNN suite: sort eligible distances, count every row at the cutoff."""
    out = np.zeros((len(configurations), len(queries), classes), np.int64)
    for i, query in enumerate(queries):
        if all(v == -1 for v in query):
            continue
        pairs = [(sum(1 for x, v in zip(row, query) if v >= 0 and x != v), c) for row, c in zip(reference, labels)]
        for a, (k, radius) in enumerate(configurations):
            eligible = sorted(d for d, _ in pairs if d <= radius)
            if eligible:
                cutoff = eligible[min(k, len(eligible)) - 1]
                for d, c in pairs:
                    out[a, i, c] += d <= cutoff
    return out


def reference_tree(dest):
    """Snapshot the reference commit with `git archive`, or None when it is not available locally."""
    archive = Path(dest) / 'ref.tar'
    with archive.open('wb') as f:
        made = subprocess.run(['git', 'archive', REFERENCE_REVISION, 'pipeline', 'experiments'], cwd=REPO,
                              stdout=f, stderr=subprocess.DEVNULL)
    if made.returncode != 0:
        return None
    tree = Path(dest) / 'ref'
    with tarfile.open(archive) as tar:
        tar.extractall(tree, filter='data')
    (tree / 'REVISION').write_text(REFERENCE_REVISION + '\n')
    return tree


class NativeStageOracleTest(unittest.TestCase):
    def test_vectorized_oracle_matches_scalar_oracle(self):
        rng = np.random.default_rng(6011)
        for rows, features in ((0, 5), (1, 3), (90, 7), (300, 57)):
            ref = rng.integers(0, 4, (rows, features), dtype=np.int16)
            ref[: rows // 3] = ref[rng.integers(0, max(rows, 1), rows // 3)] if rows else ref[:0]
            labels = rng.integers(0, 2, rows).astype(np.uint8)
            q = rng.integers(-1, 6, (12, features)).astype(np.int16)
            q[0] = -1
            configs = GRID + [(3, 0), (2, 1), (500, 2)]
            np.testing.assert_array_equal(knn_oracle(ref, labels, q, configs), exhaustive(ref, labels, q, configs, 2))


class RustKnnParityExportTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('git'), 'git not available')
    def test_export_runs_against_the_reference_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = reference_tree(tmp)
            if tree is None:
                self.skipTest(f'reference commit {REFERENCE_REVISION[:7]} not in this clone')
            out = Path(tmp) / 'fixtures'
            cmd = [sys.executable, '-m', 'experiments.rust_knn_parity', 'export', str(out),
                   '--reference-tree', str(tree), '--cases', *QUICK]
            done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            manifest = json.loads((out / 'manifest.json').read_text())
            self.assertEqual(manifest['reference_revision'], REFERENCE_REVISION)
            self.assertEqual(set(manifest['cases']), {'knn_global_boundary', 'knn_tied_full_shards',
                                                      'knn_error_overlap', 'bitmap_missing_65', 'bitmap_error_bin'})
            case = out / 'knn_global_boundary'
            ref, y = np.load(case / 'reference.npy'), np.load(case / 'labels.npy')
            q = np.load(case / 'queries.npy')
            variants = (case / 'variants.txt').read_text().splitlines()
            vid, _, *params = variants[0].split()
            cfg = [tuple(map(int, c.split(':'))) for c in dict(p.split('=') for p in params)['configs'].split('/')]
            np.testing.assert_array_equal(np.load(case / 'expected' / vid / 'votes.npy'),
                                          exhaustive(ref, y, q, cfg, 3))
            self.assertFalse((out / 'knn_error_overlap' / 'expected').exists())
            if BINARY.is_file():
                result = subprocess.run([str(BINARY), 'parity', str(out)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('0 failure(s)', result.stdout)


if __name__ == '__main__':
    unittest.main()
