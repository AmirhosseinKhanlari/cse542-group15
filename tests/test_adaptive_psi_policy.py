import unittest

from experiments.adaptive_psi_policy import attribution, simulate_policy


def events(flags, segments=None):
    if segments is None:
        segments = ['D1'] * len(flags)
    return [{'t': i, 'segment': segments[i], 'signals': {
        'alarm': bool(flag), 'alarm_psi': bool(flag), 'alarm_uncertain': False, 'alarm_flag': False,
    }} for i, flag in enumerate(flags)]


class AdaptivePsiPolicyTests(unittest.TestCase):
    def test_alarm_attribution_keeps_union_and_mutually_exclusive_bits(self):
        trace = events([True, True, False])
        trace[0]['signals'].update(alarm_uncertain=True)
        rows, episodes = attribution(trace, 'S0', 'w0', 'B1-test')
        total = rows[0]
        self.assertEqual(total['alarm_psi'], 2)
        self.assertEqual(total['alarm_uncertain'], 1)
        self.assertEqual(total['alarm_union'], 2)
        self.assertIn('psi_and_uncertainty', total['mutually_exclusive_bits'])
        union = next(r for r in episodes if r['signal'] == 'union')
        self.assertEqual(union['episode_count'], 1)
        self.assertEqual(union['max_consecutive_batches'], 2)

    def test_no_label_skip_does_not_restart_cooldown(self):
        trace = events([True] * 9)
        sim = simulate_policy(trace, [0, 0, 0, 1, 0, 0, 1, 0, 0], gap=3, floor=1, rule='current_alarm')
        self.assertEqual(sim['fit_batches'], [3, 6])

    def test_rolling_window_requires_full_window_and_resets_after_fit(self):
        trace = events([True, False, True, True, False, True, True, False, True, True, True])
        sim = simulate_policy(trace, [1] * len(trace), gap=100, floor=1,
                              rule='rolling_3_of_5', window=5, required=3)
        self.assertEqual(sim['fit_batches'], [4])

    def test_label_floor_counts_unique_release_rows_without_model_labels(self):
        trace = events([True] * 8)
        sim = simulate_policy(trace, [1000, 1000, 1000, 1000, 1000, 0, 0, 0], gap=1,
                              floor=5000, rule='current_alarm')
        self.assertEqual(sim['fit_batches'], [4])

    def test_refused_admission_blocks_fit_requests_but_not_raw_alarm_trace(self):
        trace = events([True] * 8)
        sim = simulate_policy(trace, [1] * 8, gap=1, floor=1, rule='current_alarm', admission_allowed=False)
        self.assertEqual(sum(bool(e['signals']['alarm']) for e in trace), 8)
        self.assertEqual(sim['eligible_count'], 0)
        self.assertGreater(sim['reasons']['admission_refused'], 0)

    def test_last_batch_is_not_a_fit_opportunity(self):
        trace = events([False, True])
        sim = simulate_policy(trace, [1, 1], gap=1, floor=1, rule='current_alarm')
        self.assertEqual(sim['fit_batches'], [])
        self.assertEqual(sim['reasons']['last_batch_no_future'], 1)


if __name__ == '__main__':
    unittest.main()
