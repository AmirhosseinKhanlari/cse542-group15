"""Adversarial fixtures for the optional FAISS kNN backend against two independent oracles.

Skipped when faiss-cpu is not installed (it is optional; see experiments/requirements-faiss.txt).
"""
import itertools
import unittest

import numpy as np

from pipeline import faiss_knn
from experiments.rust_native_stage import knn_oracle

HAVE_FAISS = faiss_knn.available()
ARMS = [(e, s) for e in faiss_knn.ENCODINGS for s in faiss_knn.STRATEGIES]


def sorted_oracle(ref, labels, queries, configs, classes):
    """A second oracle written differently: sort every row's distance, find the cutoff, count."""
    features = ref.shape[1]
    out = np.zeros((len(configs), len(queries), classes), np.int64)
    for i, q in enumerate(queries):
        valid = [f for f in range(features) if q[f] >= 0]
        if not valid:
            continue
        d = [sum(int(row[f]) != int(q[f]) for f in valid) for row in ref]
        ordered = sorted(d)
        for a, (k, r) in enumerate(configs):
            r = min(r, features)
            if r < 0:
                continue
            cut = min(r, ordered[k - 1]) if k <= len(ordered) else r
            for dist, y in zip(d, labels):
                if dist <= cut:
                    out[a, i, y] += 1
    return out


def adversarial(rng, rows, features, max_bins=4, classes=3, missing=0.2, oov=0.1, dup=0.5):
    counts = rng.integers(1, max_bins + 1, features)
    ref = rng.integers(0, counts, (rows, features))
    if rows > 1 and dup:  # many exact duplicates -> massive distance ties
        src = rng.integers(0, max(1, rows // 4), rows)
        take = rng.random(rows) < dup
        ref[take] = ref[src[take]]
    labels = rng.integers(0, classes, rows)
    nq = 40
    q = rng.integers(0, counts, (nq, features))
    q[rng.random(q.shape) < missing] = -1
    oov_mask = rng.random(q.shape) < oov
    q[oov_mask] = (counts + rng.integers(0, 3, features))[np.nonzero(oov_mask)[1]]
    q[0] = -1  # no valid feature
    if rows:
        q[1] = ref[0]  # exact duplicate of a reference row
        q[2] = np.where(np.arange(features) % 2 == 0, -1, ref[-1])
    q[3] = counts  # every value OOV
    q[4] = 32767  # extreme OOV
    return ref, counts, labels, q


def grid(features, rows):
    ks = sorted({1, 2, 3, 5, max(1, rows - 1), max(1, rows), rows + 1, rows + 7})
    rs = sorted({-5, -1, 0, 1, 2, features // 2, features - 1, features, features + 3})
    return list(itertools.product(ks, rs))


@unittest.skipUnless(HAVE_FAISS, 'faiss-cpu not installed (optional)')
class FaissKnnAdversarial(unittest.TestCase):
    def check(self, ref, counts, labels, queries, configs, classes):
        want = knn_oracle(ref, labels, queries, configs, classes)
        np.testing.assert_array_equal(want, sorted_oracle(ref, labels, queries, configs, classes))
        for encoding, strategy in ARMS:
            index = faiss_knn.FaissKnnIndex(ref, counts, labels, classes, encoding, strategy, range_block=7)
            got = index.retrieve_many(queries, configs)
            self.assertEqual(got.dtype, np.int64)
            self.assertEqual(got.shape, (len(configs), len(queries), classes))
            np.testing.assert_array_equal(got, want, err_msg=f'{encoding}/{strategy}')
            for c, cfg in enumerate(configs[:5]):  # single configurations and single queries agree
                np.testing.assert_array_equal(index.retrieve_many(queries, [cfg])[0], want[c])
            for i in sorted({0, 1, 3, len(queries) - 1} & set(range(len(queries)))):
                np.testing.assert_array_equal(index.retrieve_many(queries[i:i + 1], configs)[:, 0], want[:, i])
        return want

    def test_randomized_adversarial(self):
        rng = np.random.default_rng(542)
        cases = [(1, 1), (2, 1), (7, 3), (33, 5), (64, 9), (65, 17), (129, 23), (257, 8)]
        for rows, features in cases:
            for trial in range(2):
                with self.subTest(rows=rows, features=features, trial=trial):
                    ref, counts, labels, q = adversarial(rng, rows, features, max_bins=1 + 3 * trial)
                    want = self.check(ref, counts, labels, q, grid(features, rows), 3)
                    self.assertTrue((want[:, 0] == 0).all())  # no valid feature

    def test_heavy_ties_kth_boundary(self):
        # 10 identical rows per class at distance 0, 30 rows at distance 1: k = 5 must count all 20 ties.
        counts = np.array([2, 2])
        ref = np.array([[0, 0]] * 20 + [[0, 1]] * 30)
        labels = np.array([0] * 10 + [1] * 10 + [2] * 30)
        q = np.array([[0, 0], [0, -1], [1, 1], [-1, -1], [5, 0]])
        configs = [(1, 0), (5, 2), (20, 2), (21, 2), (21, 0), (50, 2), (51, 2), (1, 1), (1000, 1)]
        want = self.check(ref, counts, labels, q, configs, 3)
        np.testing.assert_array_equal(want[1, 0], [10, 10, 0])  # all boundary ties
        np.testing.assert_array_equal(want[3, 0], [10, 10, 30])  # k-th lands in the second tie block
        np.testing.assert_array_equal(want[4, 0], [10, 10, 0])  # radius caps below the k-th distance
        np.testing.assert_array_equal(want[1, 1], [10, 10, 30])  # missing feature: everything ties at 0

    def test_oov_never_matches_and_missing_ignored(self):
        counts = np.array([3, 3, 3])
        ref = np.array([[0, 1, 2], [2, 1, 0], [1, 1, 1]])
        labels = np.array([0, 1, 1])
        q = np.array([[0, 1, 3], [0, -1, 99], [-1, -1, 7], [-1, -1, -1]])
        configs = [(1, 0), (1, 1), (3, 3), (1, 2), (2, 1)]
        want = self.check(ref, counts, labels, q, configs, 2)
        np.testing.assert_array_equal(want[0, 0], [0, 0])  # OOV: no row at distance 0
        np.testing.assert_array_equal(want[1, 0], [1, 0])
        np.testing.assert_array_equal(want[2, 2], [1, 2])  # single OOV feature: all rows at distance 1
        np.testing.assert_array_equal(want[:, 3], 0)

    def test_empty_results_and_empty_inputs(self):
        counts = np.array([4, 4])
        ref = np.array([[0, 0], [1, 1]])
        labels = np.array([0, 1])
        q = np.array([[2, 2], [3, 3]])
        want = self.check(ref, counts, labels, q, [(1, 0), (1, 1), (2, -1), (1, 2)], 2)
        np.testing.assert_array_equal(want[:3], 0)  # nothing within radius
        for encoding, strategy in ARMS:
            index = faiss_knn.FaissKnnIndex(np.zeros((0, 2), int), counts, np.zeros(0, int), 2, encoding, strategy)
            np.testing.assert_array_equal(index.retrieve_many(q, [(1, 2)]), np.zeros((1, 2, 2)))
            index = faiss_knn.FaissKnnIndex(ref, counts, labels, 2, encoding, strategy)
            self.assertEqual(index.retrieve_many(np.zeros((0, 2), int), [(1, 1)]).shape, (1, 0, 2))

    def test_many_classes_and_unused_classes(self):
        rng = np.random.default_rng(7)
        counts = np.full(6, 3)
        ref = rng.integers(0, 3, (90, 6))
        labels = rng.integers(0, 9, 90) * 2  # odd classes never occur
        q = rng.integers(-1, 5, (25, 6))
        self.check(ref, counts, labels, q, grid(6, 90), 20)

    def test_bins_beyond_nibble_and_byte_padding(self):
        rng = np.random.default_rng(11)
        counts = np.array([1, 17, 40, 2, 300, 9, 3])  # 372 one-hot bits; not a multiple of 64
        ref = rng.integers(0, counts, (150, 7))
        ref[50:100] = ref[:50]
        labels = rng.integers(0, 4, 150)
        q = rng.integers(-1, counts + 2, (30, 7))
        self.check(ref, counts, labels, q, grid(7, 150), 4)

    def test_validation_matches_contract(self):
        counts = np.array([2, 2])
        ref = np.array([[0, 1], [1, 0]])
        labels = np.array([0, 1])
        for encoding, strategy in ARMS:
            index = faiss_knn.FaissKnnIndex(ref, counts, labels, None, encoding, strategy)
            q = np.array([[0, 1]])
            for bad in ([(0, 1)], [(-3, 1)], [(2**32, 1)], []):
                with self.assertRaises(ValueError):
                    index.retrieve_many(q, bad)
            with self.assertRaises(ValueError):
                index.retrieve_many(np.array([[0, -2]]), [(1, 1)])
            with self.assertRaises(ValueError):
                index.retrieve_many(np.array([[0, 1, 1]]), [(1, 1)])
            with self.assertRaises(ValueError):
                index.retrieve_many(np.array([[0.0, 1.0]]), [(1, 1)])
            for bad_ref, bad_labels, classes in ((np.array([[0, -1], [1, 0]]), labels, None),
                                                 (np.array([[0, 2], [1, 0]]), labels, None),
                                                 (ref, np.array([0, -1]), None),
                                                 (ref, np.array([0, 2]), 2),
                                                 (ref, np.array([0]), None)):
                with self.assertRaises(ValueError):
                    faiss_knn.FaissKnnIndex(bad_ref, counts, bad_labels, classes, encoding, strategy)
        with self.assertRaises(ValueError):
            faiss_knn.FaissKnnIndex(ref, counts, labels, encoding='ivf')

    def test_persistent_bytes(self):
        counts = np.array([3, 10])
        ref = np.zeros((5, 2), int)
        labels = np.zeros(5, int)
        self.assertEqual(faiss_knn.FaissKnnIndex(ref, counts, labels).persistent_bytes(), 5 * 2 + 5)
        self.assertEqual(faiss_knn.FaissKnnIndex(ref, counts, labels, encoding='flat-ip').persistent_bytes(),
                         5 * 13 * 4 + 5)


class FaissOptional(unittest.TestCase):
    def test_module_imports_without_faiss(self):
        self.assertIn('binary', faiss_knn.ENCODINGS)
        self.assertIsInstance(faiss_knn.available(), bool)


if __name__ == '__main__':
    unittest.main()
