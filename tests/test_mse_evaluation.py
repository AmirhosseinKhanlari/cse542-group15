import unittest
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import yaml

from experiments.mse_evaluation import (
    bootstrap_day_indices,
    compare_pair,
    dataset_from_cell,
    fit_oof,
    fit_predict_fold,
    interaction_design,
    scores,
    standardize,
    verify_inputs,
)


def fixture_dataset(root: Path, *, bad_order=False, duplicate=False, short_d1=False, no_valid_d1=False, zero_eval=False):
    root.mkdir(parents=True, exist_ok=True)
    t = np.arange(14, dtype=int)
    day = [f'D202110{11 + i // 2}' for i in range(14)]
    events = [{'t': int(i), 'segment': day[i]} for i in range(14)]
    batch_t = t.copy()
    if bad_order:
        events[1]['t'] = 2
    if duplicate:
        events[1]['t'] = 0
        batch_t[1] = 0
    (root / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
    evaluation_rows = np.ones(14, dtype=int)
    evaluation_correct = np.ones(14, dtype=int)
    if zero_eval:
        evaluation_rows[0] = 0
        evaluation_correct[0] = 0
    np.savez(root / 'evaluation_batches.npz', t=batch_t, rows=np.full(14, 10),
             evaluation_rows=evaluation_rows, evaluation_correct=evaluation_correct)
    np.save(root / 'familiarity_d1.npy', np.ones(139 if short_d1 else 140, dtype=np.int16))
    result = {'error': [None if zero_eval and i == 0 else 0.1 for i in range(14)],
              'eval_rows': [0 if zero_eval and i == 0 else 1 for i in range(14)],
              'day': day, 'uncertain': [0.2] * 14, 'psi_k': [0] * 14,
              'psi_mean': [0.01] * 14, 'psi_max': [0.02] * 14,
              'knn_d1_mean': [1.0] * 14, 'knn_d1_p90': [2.0] * 14,
              'd1_share_above_cal_q99': [None if no_valid_d1 else 0.1] * 14}
    run = {'cell': {'cell_id': 'Rk-test'}}
    return root, result, run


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

    def test_all_seven_days_are_held_out_once(self):
        day = np.repeat([f'd{i}' for i in range(7)], 3).astype(object)
        x = np.arange(21, dtype=float).reshape(-1, 1)
        y = 0.2 + 0.01 * x[:, 0] + np.tile([0.0, .01, -.01], 7)
        prediction, folds, _ = fit_oof(x, y, day, 'ols')
        self.assertEqual({f['held_out_day'] for f in folds}, set(day))
        self.assertEqual(sum(f['test_batches'] for f in folds), 21)
        self.assertTrue(np.isfinite(prediction).all())

    def test_dataset_rejects_missing_cal_q99_before_reading_files(self):
        with self.assertRaisesRegex(ValueError, 'missing CAL d1 q99'):
            dataset_from_cell('S0', 'w0', Path('/does/not/exist'), {}, {})

    def test_zero_evaluation_rows_are_excluded_but_other_days_remain(self):
        with TemporaryDirectory() as td:
            cell, table, run = fixture_dataset(Path(td), zero_eval=True)
            with patch('experiments.mse_evaluation.batch_table', return_value=table):
                dataset = dataset_from_cell('S0', 'w0', cell, run, {'cal_all_flows': {'d1_q99': 5}})
            self.assertEqual(dataset['excluded_batches'], 1)
            self.assertEqual(len(dataset['y']), 13)
            self.assertEqual(len(dataset['days']), 7)

    def test_no_valid_d1_batches_fail_closed(self):
        with TemporaryDirectory() as td:
            cell, table, run = fixture_dataset(Path(td), no_valid_d1=True)
            with patch('experiments.mse_evaluation.batch_table', return_value=table):
                with self.assertRaisesRegex(ValueError, 'no eligible batch rows'):
                    dataset_from_cell('S0', 'w0', cell, run, {'cal_all_flows': {'d1_q99': 5}})

    def test_shuffled_or_duplicate_batches_are_rejected(self):
        for kwargs, message in (({'bad_order': True}, 'order mismatch'), ({'duplicate': True}, 'duplicate batch')):
            with self.subTest(kwargs=kwargs), TemporaryDirectory() as td:
                cell, table, run = fixture_dataset(Path(td), **kwargs)
                with patch('experiments.mse_evaluation.batch_table', return_value=table):
                    with self.assertRaisesRegex(ValueError, message):
                        dataset_from_cell('S0', 'w0', cell, run, {'cal_all_flows': {'d1_q99': 5}})

    def test_d1_length_mismatch_is_rejected(self):
        with TemporaryDirectory() as td:
            cell, table, run = fixture_dataset(Path(td), short_d1=True)
            with patch('experiments.mse_evaluation.batch_table', return_value=table):
                with self.assertRaisesRegex(ValueError, 'does not cover every stream row'):
                    dataset_from_cell('S0', 'w0', cell, run, {'cal_all_flows': {'d1_q99': 5}})

    def test_hash_verification_rejects_tampered_calibration_artifact(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            collected, cal_root = root / 'collection', root / 'cal'
            attempt = collected / 'run' / 'attempts' / 'Rk-test' / '1'
            cell = attempt / 'results' / 'Rk-test'
            cell.mkdir(parents=True)
            cal_root.mkdir()
            run = {'cell': {'cell_id': 'Rk-test', 'matrix': 'e4-retrieval', 'axes': {'run.repeat': 0}},
                   'reproducibility': {'workload': {'workload_id': 'w0'}}}
            (cell / 'run.json').write_text(json.dumps(run))
            (cell / 'events.jsonl').write_text('{}\n')
            for name in ('evaluation_batches.npz', 'familiarity_d1.npy'):
                (cell / name).write_bytes(b'fixture')
            files = ['run.json', 'events.jsonl', 'evaluation_batches.npz', 'familiarity_d1.npy']
            sums = '\n'.join(f'{hashlib.sha256((cell/n).read_bytes()).hexdigest()}  results/Rk-test/{n}' for n in files) + '\n'
            (attempt / 'SHA256SUMS').write_text(sums)
            col = collected / 'run' / 'collection.json'
            col.write_text(json.dumps({'jobs': {'Rk-test': {'attempt': 1, 'cell_id': 'Rk-test', 'outcome': 'verified'}}}))
            (cal_root / 'w0.json').write_text(json.dumps({'cal_all_flows': {'d1_q99': 5}}))
            frozen = {name: hashlib.sha256((cell/name).read_bytes()).hexdigest() for name in files}
            frozen['cal_d1.json'] = hashlib.sha256((cal_root/'w0.json').read_bytes()).hexdigest()
            expected_manifest = hashlib.sha256((attempt/'SHA256SUMS').read_bytes()).hexdigest()
            config = {'inputs': {'cells': [{'scenario': 'S0', 'workload_id': 'w0', 'cell_id': 'Rk-test',
                                              'attempt_manifest_sha256': expected_manifest, 'sha256': frozen}]}}
            config_path = root / 'config.yaml'
            config_path.write_text(yaml.safe_dump(config))
            verify_inputs(config_path, collected, cal_root)
            bad = yaml.safe_load(config_path.read_text())
            bad['inputs']['cells'][0]['sha256']['events.jsonl'] = '0' * 64
            config_path.write_text(yaml.safe_dump(bad))
            with self.assertRaisesRegex(ValueError, 'input hash mismatch'):
                verify_inputs(config_path, collected, cal_root)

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
