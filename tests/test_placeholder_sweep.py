import unittest

from experiments.placeholder_sweep import (DEFAULT_SWEEP, apply_overrides, load_sweep, normal_rows, paired_rows,
                                           replay_rows)
from pipeline.experiment_config import DEFAULT_CONFIG, load_config


def fake_result(name):
    group = lambda: [{'fold': 0, 'batches': 5, 'alarms': 1}, {'fold': 1, 'batches': 5, 'alarms': 0}]
    far = {'batches': 10, 'any_alarms': 1, 'any_rate_upper_bound': 0.39, 'meets_acceptance': False,
           'by_group': group()}
    paired = {'fraction': 0.5, 'requested_pairs': 40, 'pairs': 30, 'exhausted_pool': 'substitute',
              'mean_substituted_share': 0.08, 'control_alarms': 3, 'treated_alarms': 5, 'alarm_only_treated': 4,
              'alarm_only_control': 2, 'mcnemar_p': 0.69, 'recall_control_pooled': 0.7,
              'recall_treated_pooled': 0.66, 'recall_drop_mean': 0.04, 'recall_drop_ci': [0.02, 0.06],
              'benign_flag_rate_control_pooled': 0.3, 'benign_flag_rate_treated_pooled': 0.3,
              'benign_flag_rate_rise_mean': 0.0, 'benign_flag_rate_rise_ci': [0.0, 0.0], 'degraded_batches': 12,
              'alarms_when_degraded': 2, 'not_degraded_batches': 18, 'alarms_when_not_degraded': 3}
    replay = {'stopped_early': False, 'before_unseen': {'batches': 5, 'any_alarms': 0, 'recall': 0.7},
              'with_unseen': {'batches': 3, 'any_alarms': 1, 'recall': 0.6},
              'first_post_onset_alarm': {'delay_windows': 2}}
    return {'name': name, 'window_size': 500, 'adware_share': [0.05, 0.3],
            'schedule': [{'batches': 5, 'unseen_fraction': 0.0}, {'batches': 5, 'unseen_fraction': 0.25}],
            'false_alarm_check': far, 'frozen_normal_check': dict(far), 'paired_check': [paired],
            'benign_shift_check': [dict(paired, pairs=0)], 'replay': replay}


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
        with self.assertRaisesRegex(ValueError, 'changes scoring'):
            apply_overrides(self.base, {'inputs.app_groups': 'splits/app_groups.json'})

    def test_committed_sweep_loads(self):
        base, variants = load_sweep(DEFAULT_SWEEP)
        self.assertEqual(variants[0][0], 'base')
        self.assertEqual(variants[0][2], base)
        self.assertEqual(len({name for name, _, _ in variants}), len(variants))

    def test_report_tables(self):
        results = [fake_result('v'), fake_result('w')]
        normal = normal_rows(results)
        self.assertEqual(len(normal.strip().splitlines()), 4)
        self.assertIn('1/5, 0/5', normal)
        paired = paired_rows(results)
        self.assertIn('30 (of 40; substitute ran out)', paired)
        self.assertIn('+0.040 [+0.020, +0.060]', paired)
        self.assertIn('2/12 (17%)', paired)
        benign = paired_rows(results, 'benign_shift_check')
        self.assertIn('Benign flagged', benign)
        self.assertEqual(benign.count('| 0 |'), 2)                  # zero pairs reported, no crash
        self.assertIn('| 2 |', replay_rows(results))


if __name__ == '__main__':
    unittest.main()
