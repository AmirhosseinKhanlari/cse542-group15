import unittest

import numpy as np

from experiments.mse_evaluation import (
    bootstrap_day_indices,
    compare_pair,
    fit_oof,
    fit_predict_fold,
    interaction_design,
    scores,
    standardize,
)


class MseEvaluationTests(unittest.TestCase):
    def test_interactions_are_pairwise_main_effects_only(self):
        x = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
        design = interaction_design(x)
        self.assertEqual(design.shape, (2, 6))
        np.testing.assert_array_equal(design[:, :3], x)
        np.testing.assert_array_equal(design[:, 3:], np.array([[2.0, 3.0, 6.0], [6.0, 8.0, 12.0]]))
        np.testing.assert_array_equal(interaction_design(x[:, :1]), x[:, :1])

    def test_standardization_uses_training_rows_only_and_zero_scale_one(self):
        train = np.array([[1.0, 7.0], [3.0, 7.0], [5.0, 7.0]])
        test = np.array([[100.0, -50.0]])
        z_train, z_test, mean, scale = standardize(train, test)
        np.testing.assert_allclose(mean, [3.0, 7.0])
        np.testing.assert_allclose(scale, [np.sqrt(8 / 3), 1.0])
        np.testing.assert_allclose(z_test, [[97 / np.sqrt(8 / 3), -57]])
        self.assertFalse(np.isnan(z_train).any())

    def test_lodo_predictions_never_train_on_the_held_out_day(self):
        day = np.repeat(['d1', 'd2', 'd3'], 5).astype(object)
        x = np.column_stack((np.arange(15, dtype=float), np.sin(np.arange(15))))
        y = 0.1 + 0.02 * x[:, 0] + np.array([0, .01, -.01, .02, -.02] * 3)
        prediction, folds, _ = fit_oof(x, y, day, 'ols')
        changed = y.copy()
        changed[day == 'd2'] = 100.0
        prediction_changed, _, _ = fit_oof(x, changed, day, 'ols')
        np.testing.assert_allclose(prediction[day == 'd2'], prediction_changed[day == 'd2'])
        self.assertEqual({f['held_out_day'] for f in folds}, {'d1', 'd2', 'd3'})
        self.assertEqual(sum(f['test_batches'] for f in folds), len(y))

    def test_shallow_forest_is_bounded_and_seeded(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(240, 4))
        y = (x[:, 0] > 0).astype(float) * .5 + x[:, 1] * .03
        a, meta_a, fit_a, pred_a, bytes_a = fit_predict_fold(x[:180], y[:180], x[180:], 'shallow_rf')
        b, meta_b, _, _, bytes_b = fit_predict_fold(x[:180], y[:180], x[180:], 'shallow_rf')
        np.testing.assert_array_equal(a, b)
        self.assertLessEqual(max(meta_a['tree_depths']), 3)
        self.assertEqual(meta_a['min_samples_leaf'], 32)
        self.assertEqual(meta_a['random_state'], 42)
        self.assertEqual(bytes_a, bytes_b)
        self.assertGreaterEqual(fit_a, 0)
        self.assertGreaterEqual(pred_a, 0)

    def test_metrics_and_clipping_sensitivity(self):
        y = np.array([0.0, 0.5, 1.0])
        target = np.array([False, True, True])
        raw = np.array([-0.5, 0.25, 1.5])
        raw_metrics = scores(y, raw, target)
        clipped_metrics = scores(y, np.clip(raw, 0, 1), target)
        self.assertAlmostEqual(raw_metrics['mse'], (0.25 + 0.0625 + 0.25) / 3)
        self.assertAlmostEqual(raw_metrics['rmse'], np.sqrt(raw_metrics['mse']))
        self.assertAlmostEqual(raw_metrics['mae'], (0.5 + 0.25 + 0.5) / 3)
        self.assertAlmostEqual(raw_metrics['auroc'], 1.0)
        self.assertLess(clipped_metrics['mse'], raw_metrics['mse'])

    def test_single_class_auroc_is_undefined(self):
        result = scores(np.array([0.0, .2]), np.array([.1, .2]), np.array([False, False]))
        self.assertIsNone(result['auroc'])

    def test_paired_day_bootstrap_is_deterministic(self):
        day = np.repeat(['d1', 'd2', 'd3', 'd4'], 4).astype(object)
        y = np.linspace(0, 1, len(day))
        target = np.tile([False, True], len(day) // 2)
        first = y + .1
        second = y + .2
        draws_a, choices_a, _ = bootstrap_day_indices(day, 100, 0)
        draws_b, choices_b, _ = bootstrap_day_indices(day, 100, 0)
        np.testing.assert_array_equal(choices_a, choices_b)
        np.testing.assert_array_equal(draws_a[0], draws_b[0])
        rows_a = compare_pair(y, target, {'first': first, 'second': second}, draws_a, 'first', 'second')
        rows_b = compare_pair(y, target, {'first': first, 'second': second}, draws_b, 'first', 'second')
        self.assertEqual(rows_a, rows_b)
        mse = next(r for r in rows_a if r['metric'] == 'mse')
        self.assertLess(mse['delta_first_minus_second'], 0)
        self.assertEqual(mse['valid_bootstrap_draws'], 100)


if __name__ == '__main__':
    unittest.main()
