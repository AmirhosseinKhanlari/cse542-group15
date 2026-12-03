import math
import unittest

import numpy as np

from experiments.selective_familiarity import counterexamples, metrics, models


class CounterexampleTest(unittest.TestCase):
    def test_covariate_shift_has_zero_distance(self):
        out = counterexamples.covariate_shift_without_unfamiliarity()
        self.assertEqual(out['d1'], [0, 0])
        self.assertEqual(out['error_rate'], 0.0)

    def test_irrelevant_feature_distance_counts_features(self):
        for m in (1, 5, 10):
            out = counterexamples.irrelevant_feature_distance(m)
            self.assertEqual(out['d1'], [m, m])
            self.assertEqual(out['accuracy'], 1.0)

    def test_weak_tail_exact_population_values(self):
        out = counterexamples.weak_tail_population()
        self.assertAlmostEqual(out['pi'], 0.1045, places=12)
        self.assertAlmostEqual(out['enrichment'], 2000 / 209, places=12)
        self.assertAlmostEqual(out['capture'], 10 / 209, places=12)
        self.assertAlmostEqual(out['auroc'], 219 / 418, places=12)
        self.assertAlmostEqual(out['auprc'], 0.16587792167413284, places=12)
        self.assertAlmostEqual(out['enrichment'], 9.56937799043062, places=12)
        self.assertAlmostEqual(out['capture'], 0.04784688995215311, places=12)
        self.assertAlmostEqual(out['auroc'], 0.5239234449760765, places=12)

    def test_weak_tail_simulation_is_close_but_labelled(self):
        out = counterexamples.weak_tail_simulation(n=200_000, seed=7)
        self.assertEqual(out['n'], 200_000)
        self.assertAlmostEqual(out['pi'], 0.1045, delta=0.003)
        self.assertAlmostEqual(out['auroc'], 219 / 418, delta=0.01)
        self.assertIn('finite-sample', out['note'].lower())

    def test_conditional_independence_population(self):
        out = counterexamples.conditional_independence_population()
        self.assertAlmostEqual(out['pi'], 0.26, places=12)
        self.assertAlmostEqual(out['auroc_s'], 0.8182, places=4)
        self.assertAlmostEqual(out['auroc_u'], 0.8326, places=4)
        self.assertEqual(out['auroc_s_within_u0'], 0.5)
        self.assertEqual(out['auroc_s_within_u1'], 0.5)
        self.assertEqual(out['cmi'], 0.0)

    def test_randomized_selection_example(self):
        out = counterexamples.randomized_selection_example()
        coverages = {v['coverage'] for v in out['deterministic'].values()}
        self.assertNotIn(out['budget'], coverages)
        self.assertAlmostEqual(out['randomized']['coverage'], 0.25)
        self.assertAlmostEqual(out['randomized']['selected_error'], 0.9)

    def test_ratio_bias_sign(self):
        self.assertGreater(counterexamples.ratio_bias_approx(0.3, 0.1, 100, 1000), 0.0)
        self.assertLess(counterexamples.ratio_bias_approx(0.1, 0.3, 100, 1000), 0.0)


class SelectionTest(unittest.TestCase):
    def test_select_threshold_is_strict(self):
        score = np.array([0.0, 1.0, 1.0, 2.0])
        self.assertEqual(metrics.select_threshold(score, 1.0, 'high').tolist(), [False, False, False, True])
        self.assertEqual(metrics.select_threshold(score, 1.0, 'low').tolist(), [True, False, False, False])

    def test_attainable_coverages_and_threshold_diagnostics(self):
        score = np.array([0.0, 0.0, 0.0, 1.0, 2.0])
        self.assertEqual(metrics.attainable_coverages(score, 'high').tolist(), [0.0, 0.2, 0.4, 1.0])
        diag = metrics.threshold_diagnostics(score, 0.5, 'high')
        self.assertEqual(diag['selected'], 2)
        self.assertAlmostEqual(diag['coverage'], 0.4)
        self.assertEqual(diag['boundary_atom'], 0)
        diag0 = metrics.threshold_diagnostics(score, 0.0, 'high')
        self.assertEqual(diag0['selected'], 2)
        self.assertEqual(diag0['boundary_atom'], 3)
        self.assertEqual(diag0['boundary_selected'], 0)

    def test_threshold_from_validation(self):
        score = np.array([0.0, 0.0, 0.0, 1.0, 2.0])
        tau = metrics.threshold_from_validation(score, 0.4, 'high')
        self.assertAlmostEqual(tau, 0.0)
        self.assertAlmostEqual(metrics.select_threshold(score, tau, 'high').mean(), 0.4)
        tau_low = metrics.threshold_from_validation(score, 0.6, 'low')
        self.assertAlmostEqual(metrics.select_threshold(score, tau_low, 'low').mean(), 0.6)

    def test_tie_key_is_order_invariant(self):
        rng = np.random.default_rng(3)
        uid = rng.integers(0, 1000, size=200, dtype=np.uint32)
        key = metrics.tie_key(uid, 20261203)
        perm = rng.permutation(len(uid))
        key_perm = metrics.tie_key(uid[perm], 20261203)
        np.testing.assert_array_equal(key[perm], key_perm)

    def test_fixed_budget_selection_is_order_invariant(self):
        rng = np.random.default_rng(4)
        uid = rng.integers(0, 1000, size=200, dtype=np.uint32)
        score = rng.integers(0, 4, size=200).astype(float)
        selected = metrics.select_fraction(score, uid, 0.25, 'high', 20261203)
        self.assertEqual(int(selected.sum()), 50)
        perm = rng.permutation(len(uid))
        selected_perm = metrics.select_fraction(score[perm], uid[perm], 0.25, 'high', 20261203)
        np.testing.assert_array_equal(selected[perm], selected_perm)

    def test_fixed_budget_splits_atom_deterministically(self):
        score = np.array([0.0, 0.0, 1.0, 1.0, 2.0])
        uid = np.arange(5, dtype=np.uint32)
        selected = metrics.select_fraction(score, uid, 0.4, 'high', 20261203)
        self.assertEqual(int(selected.sum()), 2)
        diag = metrics.fixed_budget_diagnostics(score, selected, 'high')
        self.assertEqual(diag['boundary_atom'], 2)
        self.assertEqual(diag['boundary_selected'], 1)
        self.assertAlmostEqual(diag['boundary_fraction_selected'], 0.5)

    def test_selection_stats(self):
        error = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
        selected = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
        stats = metrics.selection_stats(error, selected, min_selected=1, min_errors=1)
        self.assertEqual(stats.n_population, 10)
        self.assertEqual(stats.n_selected, 2)
        self.assertAlmostEqual(stats.error_population, 0.2)
        self.assertAlmostEqual(stats.error_selected, 0.5)
        self.assertAlmostEqual(stats.enrichment, 2.5)
        self.assertAlmostEqual(stats.captured, 0.5)
        self.assertTrue(stats.sufficient)

    def test_holm(self):
        adjusted = metrics.holm([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adjusted[0], 0.03)
        self.assertAlmostEqual(adjusted[1], 0.06)
        self.assertAlmostEqual(adjusted[2], 0.06)

    def test_stratified_mi_independence_and_dependence(self):
        rng = np.random.default_rng(5)
        n = 20_000
        u = rng.integers(0, 10, size=n)
        s_ind = rng.integers(0, 5, size=n)
        e_ind = rng.random(n) < 0.2
        ind = metrics.stratified_mi(e_ind, s_ind, u, min_rows=100, min_errors=10)
        self.assertIsNotNone(ind['cmi_nats'])
        self.assertLess(ind['cmi_nats'], 0.01)

        e_dep = rng.random(n) < np.where(u < 5, 0.1, 0.5)
        s_dep = np.where(e_dep, rng.integers(2, 5, size=n), rng.integers(0, 3, size=n))
        dep = metrics.stratified_mi(e_dep, s_dep, u, min_rows=100, min_errors=10)
        self.assertIsNotNone(dep['cmi_nats'])
        self.assertGreater(dep['cmi_nats'], ind['cmi_nats'] + 0.01)

    def test_permutation_pvalue_range(self):
        rng = np.random.default_rng(6)
        n = 5_000
        u = rng.integers(0, 5, size=n)
        s = rng.integers(0, 4, size=n)
        e = rng.random(n) < 0.2
        observed = metrics.stratified_mi(e, s, u, min_rows=100, min_errors=10)['cmi_nats']
        p = metrics.permutation_cmi_pvalue(e, s, u, observed, n_perm=20, seed=20261203,
                                           min_rows=100, min_errors=10)
        self.assertIsNotNone(p)
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p, 1.0)


class RankingMetricTest(unittest.TestCase):
    def test_insufficient_selected_set_has_no_bootstrap_interval(self):
        error = np.ones(100, dtype=bool)
        selected = np.arange(100) < 27
        clusters = np.arange(100) // 10
        for metric in (metrics.bootstrap_enrichment, metrics.bootstrap_capture):
            result = metric(error, selected, clusters, 100, 7)
            self.assertIsNone(result['ci95_lo'])
            self.assertEqual(result['n_boot'], 0)

    def test_coarsening_conditioning_variable_can_increase_cmi(self):
        # E=S=U has zero conditional MI given U, but one bit when U is hidden.
        e = np.tile([False, True], 500)
        s = e.astype(int)
        u = s.copy()
        fine = metrics.stratified_mi(e, s, u, min_rows=1, min_errors=0)
        coarse = metrics.stratified_mi(e, s, np.zeros(len(e)), min_rows=1,
                                       min_errors=0, correction='none')
        self.assertIsNone(fine['cmi_nats'])  # strata have constant S and E
        self.assertAlmostEqual(coarse['cmi_nats'], math.log(2))

    def test_weighted_metrics_match_duplicated_rows(self):
        from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
        rng = np.random.default_rng(11)
        for n in (80, 800):
            y = rng.random(n) < 0.3
            score = np.round(rng.random(n), 1)
            p = rng.random(n)
            weight = rng.integers(0, 4, n).astype(float)
            ix = np.repeat(np.arange(n), weight.astype(int))
            with self.subTest(n=n):
                self.assertAlmostEqual(metrics.roc_auc(y, score, weight), roc_auc_score(y[ix], score[ix]),
                                       places=12)
                self.assertAlmostEqual(metrics.average_precision(y, score, weight),
                                       average_precision_score(y[ix], score[ix]), places=12)
                self.assertAlmostEqual(metrics.log_loss(y, p, sample_weight=weight), log_loss(y[ix], p[ix]),
                                       places=12)
                self.assertAlmostEqual(metrics.brier(y, p, sample_weight=weight),
                                       brier_score_loss(y[ix], p[ix]), places=12)

    def test_bootstrap_weighting_matches_row_duplication(self):
        rng = np.random.default_rng(12)
        n = 150
        clusters = rng.integers(0, 7, size=n)
        y = rng.random(n) < 0.3
        score = np.round(rng.random(n), 2)
        boot = metrics.bootstrap_metric(y, score, clusters, metrics.roc_auc, 40, 99)
        inv, groups = metrics.cluster_index(clusters)
        g = len(groups)
        replay = np.random.default_rng(99)
        vals = []
        for _ in range(40):
            pick = replay.integers(0, g, size=g)
            ix = np.concatenate([groups[i] for i in pick])
            vals.append(metrics.roc_auc(y[ix], score[ix]))
        self.assertAlmostEqual(boot['ci95_lo'], float(np.quantile(vals, 0.025)), places=12)
        self.assertAlmostEqual(boot['ci95_hi'], float(np.quantile(vals, 0.975)), places=12)

    def test_bootstrap_is_reproducible(self):
        rng = np.random.default_rng(13)
        y = rng.random(200) < 0.4
        score = rng.random(200)
        clusters = rng.integers(0, 10, size=200)
        first = metrics.bootstrap_metric(y, score, clusters, metrics.average_precision, 20, 5)
        second = metrics.bootstrap_metric(y, score, clusters, metrics.average_precision, 20, 5)
        self.assertEqual(first, second)


class SplineModelTest(unittest.TestCase):
    def test_discrete_score_keeps_stated_capacity(self):
        x = np.concatenate([np.zeros(500), np.arange(1, 50).repeat(10)])
        spline = models.NaturalCubicSpline(10).fit(x)
        self.assertEqual(len(spline.knots_), 11)
        self.assertEqual(len(np.unique(spline.knots_)), 11)
        basis = spline.transform(x)
        self.assertEqual(basis.shape, (len(x), 10))
        self.assertTrue(np.isfinite(basis).all())

    def test_natural_boundary_is_linear(self):
        rng = np.random.default_rng(14)
        x = rng.beta(2, 5, size=2000)
        spline = models.NaturalCubicSpline(6).fit(x)
        for bound in (x.min(), x.max()):
            h = 1e-5
            second = (spline.transform(np.array([bound + h])) - 2 * spline.transform(np.array([bound])) +
                      spline.transform(np.array([bound - h]))) / h ** 2
            self.assertLess(float(np.abs(second).max()), 1e-3)

    def test_model_capacity_matches_preregistration(self):
        rng = np.random.default_rng(15)
        u = rng.random(2000)
        s = np.log1p(rng.poisson(12, size=2000))
        y = rng.random(2000) < (0.1 + 0.6 * u)
        expected = {'U10': 11, 'U5': 6, 'linear': 2, 'S10': 11, 'US5+5': 11}
        for kind, coefficients in expected.items():
            model = models.ErrorModel(kind).fit(u, s, y)
            self.assertEqual(model.n_coefficients, coefficients)
        self.assertEqual(models.ErrorModel('U10').fit(u, s, y).n_spline_columns, 10)
        self.assertEqual(models.ErrorModel('US5+5').fit(u, s, y).n_spline_columns, 10)


if __name__ == '__main__':
    unittest.main()
