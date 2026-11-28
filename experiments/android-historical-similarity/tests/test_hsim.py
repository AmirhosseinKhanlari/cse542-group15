"""Tests 1-17 of the offline historical-similarity proposal, on synthetic fixtures (no real data).

Run from the repository root:
    python -m unittest discover -s experiments/android-historical-similarity/tests
Rust-backed tests (6b, 15, 17b) need HSIM_RUST_BIN pointing at a built `mantis_bench` (skipped otherwise).
"""
import itertools
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hsim import pipeline as pl  # noqa: E402
from hsim.data import Flows  # noqa: E402
from hsim.folds import nested_folds, sample_queries  # noqa: E402
from hsim.lift import hits, lift, lift_features, lift_from_hits, permute_labels, support  # noqa: E402
from hsim.reference import build_reference, cap_rule, distinct_vectors, select_capped  # noqa: E402
from hsim.similarity import RustBackend, global_max, per_app_max_numpy, scores_from_counts  # noqa: E402

RUST = os.environ.get('HSIM_RUST_BIN')


def brute_scores(ref, bounds, q):
    """Pure-Python reference implementation of s_a(q) = max_x M/V (NaN if no valid comparison)."""
    out = np.full((len(q), len(bounds) - 1), np.nan)
    for i, qr in enumerate(q):
        for a in range(len(bounds) - 1):
            best = None
            for r in range(bounds[a], bounds[a + 1]):
                pairs = [(x, y) for x, y in zip(qr, ref[r]) if x >= 0 and y >= 0]
                if pairs:
                    s = sum(x == y for x, y in pairs) / len(pairs)
                    best = s if best is None else max(best, s)
            if best is not None:
                out[i, a] = best
    return out


def random_case(seed, rows=120, d=7, apps=9, missing=0.1, bins=5):
    rng = np.random.default_rng(seed)
    ref = rng.integers(0, bins, size=(rows, d)).astype(np.int8)
    ref[rng.random(ref.shape) < missing] = -1
    q = rng.integers(0, bins, size=(25, d)).astype(np.int8)
    q[rng.random(q.shape) < missing] = -1
    q[0] = ref[3]
    q[1] = -1
    cuts = np.sort(rng.choice(np.arange(1, rows), apps - 1, replace=False))
    bounds = np.r_[0, cuts, rows].astype(np.int64)
    return ref, bounds, q


def synthetic_flows(seed=0, n_apps=40, n_adware=10):
    """Apps with app-specific vector pools; adware apps share family pools so retrieval has signal."""
    rng = np.random.default_rng(seed)
    X, y, app, = [], [], []
    ids = [f'01_01_2017-{"ad-fam" + str(a % 3) if a < n_adware else "be-2016"}-pkg{a:03d}' for a in range(n_apps)]
    ids = sorted(ids)
    labels = np.array([1 if '-ad-' in a else 0 for a in ids], dtype=np.int8)
    fam_pool = {f: rng.normal(size=(6, 57)) * 3 + 10 * f for f in range(3)}
    for a, name in enumerate(ids):
        n = int(rng.integers(25, 70))
        base = fam_pool[int(name.split('fam')[1][0])] if labels[a] else rng.normal(size=(6, 57)) * 3
        rows = base[rng.integers(0, len(base), n)] + rng.normal(scale=0.3, size=(n, 57)) * (rng.random((n, 57)) < 0.2)
        rows[: n // 4] = rows[0]                  # exact duplicates inside the app
        X.append(rows)
        y.append(np.full(n, labels[a]))
        app.append(np.full(n, a))
    X = np.vstack(X).astype(np.float32)
    app = np.concatenate(app).astype(np.int32)
    perm = rng.permutation(len(app))              # interleave apps like a time-sorted file
    X, app = X[perm], app[perm]
    y = labels[app]
    return Flows(X, y.astype(np.int8), app, np.arange(len(app), dtype=np.int64) * 3 + 7, ids, labels,
                 ['fam' if l else '' for l in labels], [i.rsplit('-', 1)[1] for i in ids])


class Similarity(unittest.TestCase):
    def test_01_exact_categorical_similarity(self):
        ref = np.array([[0, 1, 2, 3], [0, 1, 0, 0], [1, 1, 1, 1]], dtype=np.int8)
        bounds = np.array([0, 2, 3])
        q = np.array([[0, 1, 2, 0], [1, 1, 1, 1]], dtype=np.int8)
        S = per_app_max_numpy(ref, bounds, q)
        # q0 vs app 0: row 0 matches f0-f2 (3/4); vs app 1 (1,1,1,1): f1 only (1/4).
        # q1 = (1,1,1,1) vs app 0: one match per row (1/4); vs app 1: twin (1).
        np.testing.assert_array_equal(S, [[3 / 4, 1 / 4], [1 / 4, 1.0]])

    def test_02_missing_values(self):
        ref = np.array([[0, -1, 2], [-1, -1, -1], [1, 1, -1]], dtype=np.int8)
        bounds = np.array([0, 1, 2, 3])
        q = np.array([[0, 5, 2], [-1, -1, -1], [-1, 1, 0]], dtype=np.int8)
        S = per_app_max_numpy(ref, bounds, q)
        self.assertEqual(S[0, 0], 1.0)               # V = 2 (feature 1 missing in x), M = 2
        self.assertTrue(np.isnan(S[0, 1]))           # all-missing reference row: no valid comparison
        self.assertEqual(S[0, 2], 0.0)               # V = 2, M = 0
        self.assertTrue(np.isnan(S[1]).all())        # all-missing query
        self.assertEqual(S[2, 0], 0.0)               # query valid {1,2}, x valid {0,2}: V = 1 (f2), M = 0
        self.assertEqual(S[2, 2], 1.0)               # V = 1 (feature 1), M = 1

    def test_06_per_app_max_vs_brute_force(self):
        for seed in range(5):
            ref, bounds, q = random_case(seed)
            S = per_app_max_numpy(ref, bounds, q, block=7)
            np.testing.assert_array_equal(np.isnan(S), np.isnan(brute_scores(ref, bounds, q)))
            np.testing.assert_allclose(np.nan_to_num(S), np.nan_to_num(brute_scores(ref, bounds, q)), rtol=0, atol=0)

    @unittest.skipUnless(RUST, 'HSIM_RUST_BIN not set')
    def test_06b_rust_per_app_max_vs_brute_force(self):
        from hsim.reference import Reference
        for seed in range(3):
            ref, bounds, q = random_case(seed, missing=0.0)
            q[2, 1] = -1
            r = Reference(ref, bounds, np.arange(len(bounds) - 1), np.zeros(len(bounds) - 1, np.int8),
                          np.ones(len(bounds) - 1, bool), np.zeros(len(bounds) - 1, np.int64), 0)
            with tempfile.TemporaryDirectory() as d:
                be = RustBackend(RUST, d, batch=3)
                built = be.build(r, [5] * ref.shape[1], 't')
                mx, valid, _ = be.query(built, q, 't')
            np.testing.assert_array_equal(np.nan_to_num(scores_from_counts(mx, valid, np.diff(bounds)), nan=-1),
                                          np.nan_to_num(brute_scores(ref, bounds, q), nan=-1))

    def test_07_global_max_vs_brute_force(self):
        ref, bounds, q = random_case(11)
        S = per_app_max_numpy(ref, bounds, q)
        el = np.array([True, False] * 4 + [True])
        g = global_max(S, el)
        for i in range(len(q)):
            vals = [S[i, a] for a in range(S.shape[1]) if el[a] and not np.isnan(S[i, a])]
            if vals:
                self.assertEqual(g[i], max(vals))
            else:
                self.assertTrue(np.isnan(g[i]))


class Reference_(unittest.TestCase):
    def test_03_exact_dedup(self):
        bins = np.array([[1, 2], [1, 2], [0, 0], [1, 2], [0, 0]], dtype=np.int8)
        app = np.array([0, 0, 0, 1, 1])
        apps, groups = distinct_vectors(bins, app)
        self.assertEqual(apps.tolist(), [0, 1])
        self.assertEqual([g.tolist() for g in groups], [[[0, 0], [1, 2]], [[0, 0], [1, 2]]])
        perm = np.array([4, 2, 0, 3, 1])
        apps2, groups2 = distinct_vectors(bins[perm], app[perm])
        self.assertEqual([g.tolist() for g in groups], [g.tolist() for g in groups2])

    def test_04_deterministic_per_app_sampling(self):
        rng = np.random.default_rng(1)
        v = np.unique(rng.integers(0, 9, size=(50, 4)).astype(np.int8), axis=0)
        a = select_capped(v, 'app-x', 10)
        b = select_capped(v[::-1].copy(), 'app-x', 10)
        np.testing.assert_array_equal(a, b)                       # independent of input order
        self.assertEqual(len(np.unique(a, axis=0)), 10)
        self.assertFalse(np.array_equal(a, select_capped(v, 'app-y', 10)))   # app-specific keys
        self.assertFalse(np.array_equal(a, select_capped(v, 'app-x', 10, seed=7)))

    def test_05_cap_behaviour(self):
        self.assertEqual(cap_rule([1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]), 10)
        self.assertEqual(cap_rule([3]), 3)
        self.assertEqual(cap_rule([0, 0, 5]), 1)
        rng = np.random.default_rng(2)
        sizes = [3, 12, 40, 7, 25]
        bins = np.vstack([np.column_stack([np.arange(n), np.full(n, a)]) for a, n in enumerate(sizes)]).astype(np.int8)
        app = np.repeat(np.arange(5), sizes)
        ids = [f'a{i}' for i in range(5)]
        ref = build_reference(bins, app, np.array([0, 1, 0, 1, 0]), ids, cap=7)
        self.assertEqual(ref.eligible.tolist(), [False, True, True, True, True])
        self.assertEqual(np.diff(ref.bounds).tolist(), [0, 7, 7, 7, 7])
        self.assertEqual(ref.distinct.tolist(), sizes)
        unc = build_reference(bins, app, np.array([0, 1, 0, 1, 0]), ids, capped=False)
        self.assertEqual(np.diff(unc.bounds).tolist(), sizes)
        self.assertTrue(unc.eligible.all())
        auto = build_reference(bins, app, np.array([0, 1, 0, 1, 0]), ids)
        self.assertEqual(auto.cap, int(np.floor(np.quantile(sizes, 0.1))))
        del rng


class Lift(unittest.TestCase):
    def test_08_support_counts(self):
        S = np.array([[1.0, 0.9, np.nan, 0.95, 0.2], [0.1, 0.1, 0.1, 0.1, 0.1]])
        labels = np.array([1, 0, 1, 0, 1])
        el = np.array([True, True, True, False, True])
        k_a, k_b = support(S, labels, el, 0.9)
        self.assertEqual(k_a.tolist(), [1, 0])
        self.assertEqual(k_b.tolist(), [1, 0])
        S2 = np.array([[19 / 20]])
        self.assertEqual(support(S2, np.array([1]), np.array([True]), 0.95)[0].tolist(), [1])  # exact ratio

    def test_09_lift_calculation(self):
        n_a, n_b = 10, 30
        pi = 0.25
        L = lift(np.array([3]), np.array([1]), n_a, n_b, alpha=1.0)
        p = (3 + pi) / (4 + 1)
        self.assertAlmostEqual(L[0], np.log(p / (1 - p)) - np.log(pi / (1 - pi)), places=12)
        self.assertGreater(L[0], 0)
        self.assertLess(lift(np.array([0]), np.array([5]), n_a, n_b)[0], 0)

    def test_10_zero_match_lift_is_exactly_zero(self):
        for n_a, n_b in ((1, 1), (3, 571), (32, 547), (7, 2)):
            L = lift(np.zeros(4, int), np.zeros(4, int), n_a, n_b)
            self.assertTrue((L == 0.0).all())
        S = np.full((3, 4), 0.1)
        f = lift_features(S, np.array([1, 0, 0, 1]), np.ones(4, bool), 0.5)
        self.assertTrue((f['L'] == 0.0).all())

    def test_11_prior_adjustment(self):
        # Matches in exactly the prior proportion carry no evidence: L == 0 (up to rounding).
        for n_a, n_b, c in ((10, 30, 2), (5, 45, 3), (32, 544, 1)):
            L = lift(np.array([n_a * c]), np.array([n_b * c]), n_a, n_b)
            self.assertAlmostEqual(L[0], 0.0, places=12)
        # The same counts are stronger evidence under a rarer prior.
        self.assertGreater(lift(np.array([2]), np.array([2]), 5, 95)[0], lift(np.array([2]), np.array([2]), 50, 50)[0])

    def test_14_permutation_control(self):
        rng = np.random.default_rng([5, 0])
        labels = np.array([1, 0, 0, 1, 0, 0, 1, 0], dtype=np.int8)
        el = np.array([True, True, True, True, False, True, True, True])
        p = permute_labels(labels, el, rng)
        self.assertEqual(p[el].sum(), labels[el].sum())
        self.assertEqual(p[~el].tolist(), labels[~el].tolist())
        np.testing.assert_array_equal(p, permute_labels(labels, el, np.random.default_rng([5, 0])))
        S = np.random.default_rng(3).random((20, 8))
        H = hits(S, el)
        for t in (0.5, 0.75, 1.0):
            np.testing.assert_array_equal(lift_from_hits(H[t], p, el), lift_features(S, p, el, t)['L'])


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pl.guard = lambda *a, **k: None          # synthetic data: skip the host memory admission check
        cls.flows = synthetic_flows()

    def specs(self):
        specs, outer, inner = pl.fold_specs(self.flows, 60, 30, k_outer=3, k_inner=2)
        return specs, outer, inner

    def test_12_reference_app_exclusion(self):
        specs, outer, inner = self.specs()
        for s in specs:
            q_apps = set(np.unique(self.flows.app[s.query_rows]).tolist())
            self.assertFalse(q_apps & set(s.train_apps.tolist()), s.name)
            self.assertFalse({self.flows.app_package[a] for a in q_apps} & {self.flows.app_package[a] for a in s.train_apps}, s.name)
        bad = specs[0]
        bad_ref = np.r_[bad.train_apps, bad.query_apps[:1]]
        with self.assertRaises(AssertionError):
            pl.check_isolation(self.flows, bad, bad_ref)

    def test_13_fold_rf_reference_identity(self):
        specs, outer, inner = self.specs()
        s = specs[-1]
        arrays, info = pl.run_fold(self.flows, s, None, n_jobs=1)
        for v in ('capped', 'uncapped'):
            self.assertEqual(set(arrays[f'{v}_ref_apps'].tolist()), set(s.train_apps.tolist()))
        self.assertEqual(info['train_flows'], int(np.isin(self.flows.app, s.train_apps).sum()))
        with self.assertRaises(AssertionError):
            pl.check_isolation(self.flows, s, s.train_apps[1:])
        # Outer fold: RF / reference apps = all apps outside the outer fold; inner folds partition them.
        o = s.outer
        inner_specs = [x for x in specs if x.outer == o and x.inner >= 0]
        self.assertEqual(sorted(np.concatenate([x.query_apps for x in inner_specs]).tolist()), sorted(s.train_apps.tolist()))

    def test_16_stable_flow_id_joins(self):
        f = self.flows
        apps = np.arange(0, 40, 2)
        rows, w = sample_queries(f.app, f.y, f.flow_id, f.app_label, apps, 120, 1, 't')
        self.assertTrue((np.diff(rows) > 0).all())                 # file order
        perm = np.random.default_rng(0).permutation(len(f.app))
        rows2, w2 = sample_queries(f.app[perm], f.y[perm], f.flow_id[perm], f.app_label, apps, 120, 1, 't')
        self.assertEqual(sorted(f.flow_id[rows].tolist()), sorted(f.flow_id[perm][rows2].tolist()))
        # Design weights reproduce app flow counts.
        sizes = np.bincount(f.app, minlength=len(f.app_ids))
        for a in np.unique(f.app[rows]):
            self.assertAlmostEqual(w[f.app[rows] == a].sum(), sizes[a])
        specs, _, _ = self.specs()
        arrays, _ = pl.run_fold(f, specs[0], None, fit=False)
        np.testing.assert_array_equal(arrays['flow_id'], f.flow_id[specs[0].query_rows])
        np.testing.assert_array_equal(arrays['y'], f.y[specs[0].query_rows])

    def test_17_deterministic_batch_output(self):
        specs, _, _ = self.specs()
        a1, _ = pl.run_fold(self.flows, specs[1], None, n_jobs=1)
        a2, _ = pl.run_fold(self.flows, specs[1], None, n_jobs=2)
        self.assertEqual(sorted(a1), sorted(a2))
        for k in a1:
            np.testing.assert_array_equal(a1[k], a2[k], err_msg=k)

    @unittest.skipUnless(RUST, 'HSIM_RUST_BIN not set')
    def test_15_compressed_vs_uncompressed_and_17b_batches(self):
        specs, _, _ = self.specs()
        s = specs[-1]
        with tempfile.TemporaryDirectory() as d:
            plain = RustBackend(RUST, Path(d) / 'p', 'plain', 'tokens', batch=1)
            rrr = RustBackend(RUST, Path(d) / 'c', 'rrr', 'classes', batch=8)
            arrays, info = pl.run_fold(self.flows, s, plain, fit=False, compressed=rrr, oracle_check=10_000)
            ref_np, _ = pl.run_fold(self.flows, s, None, fit=False)
        for v in ('capped', 'uncapped'):
            self.assertTrue(info[v]['compressed']['maxima_equal'], v)
            self.assertTrue(info[v]['compressed']['valid_equal'], v)
            self.assertTrue(info[v]['oracle_check']['equal'], v)
            S = scores_from_counts(arrays[f'{v}_max'], arrays[f'{v}_valid'], arrays[f'{v}_rows'])
            np.testing.assert_array_equal(S, ref_np[f'{v}_S'])
            el, lab = arrays[f'{v}_eligible'], arrays[f'{v}_ref_labels']
            for t in (0.6, 0.9, 1.0):
                np.testing.assert_array_equal(lift_features(S, lab, el, t)['L'], lift_features(ref_np[f'{v}_S'], lab, el, t)['L'])


class Folds(unittest.TestCase):
    def test_folds_are_package_grouped_and_stratified(self):
        pkgs = ['p0', 'p0', 'p1', 'p2', 'p3', 'p3', 'p4', 'p5', 'p6', 'p7']
        labels = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0])
        outer, inner = nested_folds(pkgs, labels, 2, 2, seed=3)
        for p in set(pkgs):
            idx = [i for i, x in enumerate(pkgs) if x == p]
            self.assertEqual(len(set(outer[idx].tolist())), 1)
        for o in range(2):
            self.assertTrue(((inner[o] >= 0) == (outer != o)).all())
        self.assertEqual(sorted(itertools.chain.from_iterable([[0, 1]])), [0, 1])


if __name__ == '__main__':
    unittest.main()


class AnalysisSmoke(unittest.TestCase):
    def test_end_to_end_analysis_on_synthetic_folds(self):
        from hsim.analysis import analyze
        pl.guard = lambda *a, **k: None
        f = synthetic_flows(seed=4, n_apps=60, n_adware=15)
        specs, _, _ = pl.fold_specs(f, 80, 40)
        folds = {s.name: pl.run_fold(f, s, None, n_jobs=2, weighted_control=s.inner < 0)[0] for s in specs}
        r = analyze(folds, 'capped', permutations=3, bootstrap=20)
        r2 = analyze(folds, 'capped', permutations=3, bootstrap=20)
        self.assertEqual(r['observed_deltas'], r2['observed_deltas'])
        self.assertEqual(r['permutation'], r2['permutation'])
        for k in ('RF', 'RF_app_weighted', 'M0', 'M1', 'M2'):
            self.assertIn(k, r['flow'])
        self.assertTrue(all(t in [round(x, 2) for x in np.arange(0.5, 1.001, 0.05)] for t in r['tau']))
        self.assertIn('lift', r['rescue'])
        analyze(folds, 'uncapped', permutations=0, bootstrap=5)
