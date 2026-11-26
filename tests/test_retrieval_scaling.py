"""Synthetic reference scaling and memory-budget trials (experiments/retrieval_scaling.py)."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import retrieval_scaling as rs


def workload(root, queries=40, seed=0):
    """A small stand-in with the verified workload's shapes: 27,000 + 3,000 reference rows, 57 features."""
    rng = np.random.default_rng(seed)
    benign = rng.integers(0, 10, (27000, 57)).astype(np.int16)
    adware = rng.integers(0, 10, (3000, 57)).astype(np.int16)
    q = np.concatenate([benign[:queries // 2], rng.integers(-1, 10, (queries - queries // 2, 57))]).astype(np.int16)
    np.savez(root / 'workload.npz', benign=benign, adware=adware, queries=q, counts=np.full(57, 10))
    digest = hashlib.sha256((root / 'workload.npz').read_bytes()).hexdigest()
    (root / 'workload.json').write_text(json.dumps({'sha256': digest}))
    (root / 'verified.json').write_text(json.dumps({'workload_sha256': digest}))


class ScalingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'w'
        self.root.mkdir()
        workload(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_copies_keep_unique_positions_and_exact_scores(self):
        ref, q, counts = rs.scaled(self.root, 3, 40)
        self.assertEqual(len(ref), 3 * rs.BASE)
        np.testing.assert_array_equal(ref[rs.BASE:2 * rs.BASE], ref[:rs.BASE])    # named copies, not dedup
        rs.verify(self.root, [1, 2], 40)
        meta = json.loads((self.root / 'scaled_verified.json').read_text())
        self.assertEqual(meta['sizes']['2']['reference_rows'], 2 * rs.BASE)
        self.assertEqual(meta['sizes']['1']['score_sha256'], meta['sizes']['2']['score_sha256'])
        with self.assertRaises(FileExistsError):                                  # never overwritten
            rs.verify(self.root, [1], 40)

    def test_trial_checks_scores_and_records_measurements(self):
        rs.verify(self.root, [1, 2], 40)
        out = Path(self.tmp.name) / 'out'
        out.mkdir()
        rs.trial(self.root, out, 2, 'color', 0, 20)
        record = json.loads((out / 'x2_color_0.json').read_text())
        self.assertEqual((record['outcome'], record['reference_rows'], record['queries']), ('completed', 60000, 20))
        self.assertFalse((out / 'x2_color_0.npz').exists())                       # only x1 layouts are kept
        self.assertGreater(record['resident_array_bytes'], 0)
        rs.trial(self.root, out, 2, 'bounded', 0, 20)                             # memory-bounded arm
        bounded = json.loads((out / 'x2_bounded_0.json').read_text())
        self.assertEqual(bounded['outcome'], 'completed')
        self.assertEqual(bounded['score_sha256'], record['score_sha256'])
        # A changed verified score makes the trial fail instead of timing a different answer.
        scores = np.load(self.root / 'scaled_scores.npy')
        scores[0] += 0.5
        np.save(self.root / 'tampered.npy', scores)
        (self.root / 'scaled_scores.npy').unlink()
        (self.root / 'tampered.npy').rename(self.root / 'scaled_scores.npy')
        with self.assertRaises(ValueError):
            rs.trial(self.root, out, 1, 'brute', 1, 20)


if __name__ == '__main__':
    unittest.main()
