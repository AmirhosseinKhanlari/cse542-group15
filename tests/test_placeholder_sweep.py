import unittest

from experiments.placeholder_sweep import DEFAULT_SWEEP, apply_overrides, load_sweep, paired_rows, report_rows
from pipeline.experiment_config import DEFAULT_CONFIG, load_config


class PlaceholderSweepTest(unittest.TestCase):
    def setUp(self):
        self.base = load_config(DEFAULT_CONFIG)

    def test_overrides_change_only_the_named_setting(self):
        config = apply_overrides(self.base, {'windows.size': 500})
        self.assertEqual(config['windows']['size'], 500)
        self.assertEqual(self.base['windows']['size'], 1000)
        self.assertEqual(config['windows']['adware_share'], self.base['windows']['adware_share'])

    def test_bad_overrides_are_rejected(self):
        with self.assertRaises(KeyError):
            apply_overrides(self.base, {'windows.no_such_setting': 1})
        with self.assertRaises(ValueError):
            apply_overrides(self.base, {'windows.size': 0})
        with self.assertRaisesRegex(ValueError, 'changes scoring'):
            apply_overrides(self.base, {'reference.benign_flows': 10})

    def test_committed_sweep_loads(self):
        base, variants = load_sweep(DEFAULT_SWEEP)
        self.assertEqual(variants[0][0], 'base')
        self.assertEqual(variants[0][2], base)
        self.assertEqual(len({name for name, _, _ in variants}), len(variants))

    def test_report_table_has_one_row_per_variant(self):
        far = {'test_batches': 10, 'any_alarms': 1, 'any_rate_upper_bound': 0.39, 'meets_target': False}
        replay = {'stopped_early': True, 'before_unseen': {'batches': 5, 'any_alarms': 0, 'recall': 0.7},
                  'with_unseen': {'batches': 3, 'any_alarms': 3, 'recall': 0.6}}
        row = {'name': 'v', 'window_size': 500, 'adware_share': [0.05, 0.3],
               'schedule': [{'batches': 5, 'unseen_fraction': 0.0}, {'batches': 5, 'unseen_fraction': 0.25}],
               'false_alarm_check': far, 'replay': replay}
        table = report_rows([row, {**row, 'name': 'w'}])
        self.assertEqual(len(table.strip().splitlines()), 4)
        self.assertIn('3/3 (100%) (pool ran out)', table)
        paired = {'unseen_fraction': 0.5, 'mean_actual_unseen_share': 0.15, 'pairs': 60, 'control_alarms': 3,
                  'unseen_alarms': 5, 'alarm_only_with_unseen': 4, 'alarm_only_in_control': 2, 'mcnemar_p': 0.69,
                  'recall_control': 0.7, 'recall_with_unseen': 0.66, 'delta_f1': -0.01, 'delta_f1_ci': [-0.02, 0.0]}
        rows = paired_rows([{**row, 'paired_check': [paired]}])
        self.assertEqual(len(rows.strip().splitlines()), 3)
        self.assertIn('-0.010 [-0.020, +0.000]', rows)


if __name__ == '__main__':
    unittest.main()
