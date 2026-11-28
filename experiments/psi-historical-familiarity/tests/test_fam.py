"""Focused tests of the familiarity layer, its PSI bridge, scenarios, roles and metrics (synthetic data only).

Run from the repository root:
    python -m unittest discover -s experiments/psi-historical-familiarity/tests
Rust-backed tests need FAM_RUST_BIN pointing at a built `mantis_bench` (skipped otherwise). The Rust-side
exactness tests are `rust/flow_index/tests/familiarity_d1.rs`.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'scripts'))
import fam  # noqa: F401,E402
from drift_detection import drift_psi  # noqa: E402
from fam import data, familiarity as F, metrics as M, psi_bridge as P, scenarios as S  # noqa: E402

RUST = os.environ.get('FAM_RUST_BIN')


def brute_d1(ref, queries):
    """Pure-Python d1: missing query values skipped, any other differing bin is a mismatch."""
    out = []
    for q in queries:
        valid = [j for j, v in enumerate(q) if v >= 0]
        if not valid:
            out.append(F.NO_VALID)
            continue
        out.append(min(sum(1 for j in valid if row[j] != q[j]) for row in ref))
    return np.array(out, dtype=np.int16)


def random_case(rng, rows=300, d=7, nq=40):
    counts = rng.integers(2, 10, size=d)
    pool = np.stack([rng.integers(0, c, size=rows // 5 + 1) for c in counts], axis=1)
    ref = pool[rng.integers(0, len(pool), size=rows)].astype(np.int8)       # duplicate-heavy
    q = np.stack([rng.integers(0, c, size=nq) for c in counts], axis=1).astype(np.int8)
    q[rng.random(q.shape) < 0.15] = -1                                       # missing
    oov = rng.random(q.shape) < 0.05
    q[oov] = (counts[np.nonzero(oov)[1]] + 1).astype(np.int8)                # out of vocabulary
    q[0] = ref[3]                                                            # exact twin
    q[1] = -1                                                                # no valid feature
    return ref, counts, q


class D1Semantics(unittest.TestCase):
    def test_d1_from_appmax(self):
        np.testing.assert_array_equal(F.d1_from_appmax(np.array([[3], [0], [5]], np.uint16), np.array([5, 0, 5])),
                                      [2, F.NO_VALID, 0])
        with self.assertRaises(ValueError):
            F.d1_from_appmax(np.array([[6]]), np.array([5]))
        with self.assertRaises(ValueError):
            F.d1_from_appmax(np.zeros((2, 2)), np.array([1, 1]))

    def test_radius_boundary_and_statuses(self):
        d1 = np.array([0, 2, 3, F.NO_VALID])
        np.testing.assert_array_equal(F.apply_radius(d1, 2), [0, 2, F.NO_NEIGHBOR, F.NO_VALID])
        np.testing.assert_array_equal(F.apply_radius(d1, 3), d1)

    def test_oracle_matches_brute_force(self):
        rng = np.random.default_rng(1)
        ref, _, q = random_case(rng)
        np.testing.assert_array_equal(F.d1_oracle(ref, q), brute_d1(ref, q))

    def test_hand_cases(self):
        ref = np.array([[0, 0, 0], [0, 0, 0], [1, 1, 1], [2, 2, 2]], np.int8)
        q = np.array([[0, 0, 0],      # identical (duplicate rows)
                      [0, 0, 1],      # one mismatch
                      [2, 1, 0],      # three-way tie at distance 2
                      [-1, 1, -1],    # missing values: one valid feature, matches row 2
                      [7, 0, 0],      # unseen valid category
                      [-1, -1, -1]], np.int8)
        np.testing.assert_array_equal(F.d1_oracle(ref, q), [0, 1, 2, 0, 1, F.NO_VALID])


class Thresholds(unittest.TestCase):
    def test_bands(self):
        np.testing.assert_array_equal(F.length_band([3, 5, 6, 9, 10, 19, 20, 29, 30, 2]), [0, 0, 1, 1, 2, 2, 3, 3, 4, -1])

    def test_tau_boundary(self):
        d1 = np.array([4, 5, 6, F.NO_VALID, F.NO_NEIGHBOR])
        tau = np.full(5, 5.0)
        np.testing.assert_array_equal(F.unfamiliar(d1, tau, radius=5), [False, False, True, False, True])
        with self.assertRaises(ValueError):
            F.unfamiliar(d1, tau, radius=4)
        self.assertFalse(F.unfamiliar(np.array([9]), np.array([np.nan]))[0])

    def test_band_thresholds(self):
        d1 = np.array([0, 1, 2, 3, 10, 0, 0, F.NO_VALID])
        bands = np.array([0, 0, 0, 0, 0, 2, 2, 2])
        tau = F.band_thresholds(d1, bands, 0.9)
        self.assertEqual(tau[0], 10)
        self.assertEqual(tau[2], 0)
        self.assertTrue(np.isnan(tau[1]))

    def test_batch_summary(self):
        d1 = np.array([0, 2, 4, 8, F.NO_VALID, F.NO_NEIGHBOR])
        s = F.summarize_batch(d1, np.full(6, 3.0), radius=8)
        self.assertEqual((s['flows'], s['flows_with_valid_features'], s['no_valid_features'], s['no_neighbor_within_radius']), (6, 5, 1, 1))
        self.assertEqual(s['unfamiliar'], 3)                      # 4, 8 and the no-neighbour flow
        self.assertAlmostEqual(s['unfamiliar_fraction'], 3 / 5)
        self.assertEqual((s['mean_d1'], s['median_d1'], s['max_d1']), (3.5, 3.0, 8))
        self.assertFalse(s['distance_stats_cover_all_valid_flows'])


class PsiBridge(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.names = ['a', 'b', 'c']
        self.raw = pd.DataFrame({'a': rng.lognormal(size=4000), 'b': rng.integers(0, 50, 4000).astype(float),
                                 'c': rng.normal(size=4000)})
        self.fit = drift_psi.fit_reference(self.raw, self.names)
        self.bins = drift_psi.bin_indices(self.fit, self.raw).astype(np.int8)

    def test_expected_equals_fit_reference(self):
        ref = P.psi_reference(self.names, self.fit, self.bins)
        for n in self.names:
            self.assertEqual(ref[n]['expected'], self.fit[n]['expected'])

    def test_batch_psi_equals_score_window(self):
        ref = P.psi_reference(self.names, self.fit, self.bins)
        window = self.raw.iloc[:500] * 1.3
        got = P.batch_psi(ref, drift_psi.bin_indices(ref, window))
        np.testing.assert_allclose(got, drift_psi.score_window(ref, window).to_numpy(), rtol=0, atol=1e-12)

    def test_same_batch_feeds_psi_and_knn(self):
        """One int8 batch, unchanged, is the input of both detectors; column order is the PSI feature order."""
        ref = P.psi_reference(self.names, self.fit, self.bins[:3000])
        batch = self.bins[3000:3500]
        self.assertEqual(list(ref), self.names)
        psi = P.batch_psi(ref, batch)
        d1 = F.d1_oracle(self.bins[:3000], batch)
        self.assertEqual(psi.shape, (3,))
        self.assertEqual(d1.shape, (500,))
        self.assertTrue((d1 >= 0).all())

    def test_calibration_is_the_deployed_rule(self):
        ref = P.psi_reference(self.names, self.fit, self.bins)
        rng = np.random.default_rng(3)
        null = [P.batch_psi(ref, self.bins[rng.integers(0, 4000, 500)]) for _ in range(60)]
        thr = P.calibrate(ref, null, 500)
        direct = drift_psi.calibrate(ref, [drift_psi.WindowStats(p, 0., 0., np.nan, np.nan, 500) for p in null], alpha=.05, q_feat=.99)
        self.assertEqual(thr.psi_m, direct.psi_m)
        self.assertEqual(thr.psi_feat, direct.psi_feat)


class Scenarios(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.names = [f'f{j}' for j in range(6)]
        raw = pd.DataFrame({n: rng.gamma(2, size=3000) for n in self.names})
        self.ref = P.psi_reference(self.names, drift_psi.fit_reference(raw, self.names),
                                   drift_psi.bin_indices(drift_psi.fit_reference(raw, self.names), raw).astype(np.int8))
        self.batch = drift_psi.bin_indices(self.ref, raw.iloc[:500]).astype(np.int8)

    def test_column_shuffle_keeps_psi_bit_identical(self):
        for p in (0.1, 0.5, 1.0):
            new, rows, sources = S.column_shuffle(self.batch, p, np.random.default_rng(5))
            self.assertEqual(P.batch_psi(self.ref, self.batch).tobytes(), P.batch_psi(self.ref, new).tobytes())
            untouched = np.setdiff1d(np.arange(500), rows)
            np.testing.assert_array_equal(new[untouched], self.batch[untouched])
            for j in range(6):
                np.testing.assert_array_equal(new[rows, j], self.batch[sources[j], j])
        self.assertGreater((new != self.batch).any(axis=1).sum(), 300)

    def test_ppi_block_shuffle_respects_length(self):
        rng = np.random.default_rng(6)
        L = rng.integers(3, 6, 500)
        new, rows = S.ppi_block_shuffle(self.batch, [3, 4, 5], L, 1.0, rng)
        np.testing.assert_array_equal(new[:, :3], self.batch[:, :3])
        self.assertEqual(P.batch_psi(self.ref, self.batch).tobytes(), P.batch_psi(self.ref, new).tobytes())
        for length in np.unique(L):   # PPI blocks only move among rows of the same length
            g = L == length
            self.assertEqual(sorted(map(tuple, new[g][:, 3:])), sorted(map(tuple, self.batch[g][:, 3:])))

    def test_tempered_sample_and_injection(self):
        rng = np.random.default_rng(7)
        cats = np.array([0] * 900 + [1] * 100)
        idx = S.tempered_sample(cats, 20000, rng, exponent=0.5)
        self.assertAlmostEqual((cats[idx] == 1).mean(), 0.25, delta=0.02)     # sqrt shares: 0.3 / (0.3 + 0.95)
        idx, flag = S.inject(np.arange(100), np.arange(100, 110), 500, 0.1, rng)
        self.assertEqual(flag.sum(), 50)
        self.assertTrue(((idx >= 100) == flag).all())


class Roles(unittest.TestCase):
    def test_holdout_is_stratified_and_deterministic(self):
        app = np.repeat(np.arange(30), 10)
        cat = np.repeat(np.arange(30) % 3, 10)
        u1, _ = data.holdout_apps(app, cat)
        u2, _ = data.holdout_apps(app, cat)
        np.testing.assert_array_equal(u1, u2)
        self.assertEqual(len(u1), 6)                                   # floor(0.2 * 10 + 0.5) = 2 per category
        self.assertEqual(sorted(np.bincount(np.arange(30)[u1] % 3)), [2, 2, 2])

    def test_temporal_separation_and_holdout_exclusion(self):
        n = 1_400_000
        rng = np.random.default_rng(8)
        days = np.array(list(data.H_DAYS) + [data.C1_DAY, data.C2_DAY])
        day = days[rng.integers(0, len(days), n)]
        app = rng.integers(0, 50, n)
        U = np.array([1, 2, 3])
        edge, roles = data.assign_roles(np.arange(n), day, app, U, 50_000)
        sets = [set(v.tolist()) for v in roles.values()] + [set(np.flatnonzero(edge).tolist())]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                self.assertFalse(sets[i] & sets[j])
        self.assertTrue(np.isin(day[roles['H']], data.H_DAYS).all() and np.isin(day[edge], data.H_DAYS).all())
        self.assertTrue((day[roles['C1']] == data.C1_DAY).all() and (day[roles['C2']] == data.C2_DAY).all())
        for idx in list(roles.values()) + [np.flatnonzero(edge)]:
            self.assertFalse(np.isin(app[idx], U).any())
        self.assertTrue((roles['H'] < 1_000_000).all() and (roles['C1'] >= 1_100_000).all())
        self.assertEqual(len(roles['H']), 50_000)
        self.assertLess(max(data.H_DAYS), data.C1_DAY)
        self.assertLess(data.C1_DAY, data.C2_DAY)
        self.assertLess(data.C2_DAY, min(data.prep.TEST_DAYS))


class Metrics(unittest.TestCase):
    def test_auroc_ties_and_sklearn(self):
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(9)
        s, y = rng.integers(0, 4, 400).astype(float), rng.random(400) < 0.3
        self.assertAlmostEqual(M.auroc(s, y), roc_auc_score(y, s), places=12)
        self.assertEqual(M.auroc(np.ones(10), np.arange(10) < 3), 0.5)
        self.assertTrue(np.isnan(M.auroc([1, 2], [True, True])))

    def test_threshold_at_rate(self):
        x = np.arange(100.0)
        t = M.threshold_at_rate(x, 0.05)
        self.assertLessEqual((x > t).mean(), 0.05)
        self.assertGreater((x > t - 1).mean(), 0.05)
        self.assertEqual(M.threshold_at_rate(np.zeros(10), 0.05), 0.0)

    def test_bootstrap_resamples_apps(self):
        y = np.array([1] * 20 + [0] * 20, bool)
        s = np.where(y, 1.0, 0.0)
        boot = M.cluster_bootstrap_auroc({'s': s}, y, np.repeat(np.arange(8), 5), n=20)
        self.assertTrue((boot['s'] == 1.0).all())


class LengthBaseline(unittest.TestCase):
    def test_rarity_and_residual(self):
        import run_pilot as R
        h = np.array([10] * 90 + [30] * 10)
        r = R.length_rarity(h, np.array([10, 30, 5]))
        self.assertLess(r[0], r[1])
        self.assertLess(r[1], r[2])
        c1_len = np.array([10] * 40 + [30] * 40)
        c1_d1 = np.array([1] * 40 + [10] * 40)
        table = R.residual_model(c1_d1, c1_len)
        np.testing.assert_allclose(R.residualize([1, 10], [10, 30], table), [0, 0])


@unittest.skipUnless(RUST, 'FAM_RUST_BIN not set')
class RustBacked(unittest.TestCase):
    def test_appmax_d1_equals_oracle(self):
        rng = np.random.default_rng(10)
        ref, counts, q = random_case(rng, rows=2000, d=9, nq=60)
        with tempfile.TemporaryDirectory() as tmp:
            index = F.Familiarity(RUST, tmp, ref, counts, 't')
            got = index.d1(q, 'q')
            np.testing.assert_array_equal(got, F.d1_oracle(ref, q))
            # Multiple query batches: two calls equal one call; an index can be reused.
            again = F.Familiarity(RUST, tmp, built=index.built)
            np.testing.assert_array_equal(np.concatenate([again.d1(q[:25], 'a'), again.d1(q[25:], 'b')]), got)

    def test_multi_chunk_reference(self):
        rng = np.random.default_rng(11)
        ref, counts, q = random_case(rng, rows=64_512 + 900, d=5, nq=20)
        q[2] = ref[-1]                                                   # twin in the second chunk
        with tempfile.TemporaryDirectory() as tmp:
            got = F.Familiarity(RUST, tmp, ref, counts, 'm', batch=3).d1(q, 'q')
        np.testing.assert_array_equal(got, F.d1_oracle(ref, q))
        self.assertEqual(got[2], 0)


if __name__ == '__main__':
    unittest.main()
