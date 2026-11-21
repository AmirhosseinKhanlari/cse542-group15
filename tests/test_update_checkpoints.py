"""Tests for the checkpoint comparison helpers."""
import unittest

from pipeline.update_checkpoints import StopUpdatingAfter, first_update_using
from pipeline.update_strategies import ScheduledPolicy, make_strategy, run_strategy

try:                                    # `unittest discover -s tests` puts tests/ on sys.path
    import test_update_strategies as step1_tests
except ImportError:                     # `python3 -m unittest tests.test_update_checkpoints`
    from tests import test_update_strategies as step1_tests

# Import the module, not the class: a TestCase class in this namespace would be collected and run again.


class CheckpointTest(step1_tests.UpdateStrategyTest):
    """Reuses the synthetic replay from the step-1 tests (but not their test methods)."""

    def test_stop_updating_after_freezes_the_model_and_keeps_earlier_batches_identical(self):
        def replay(policy):
            strategy = make_strategy('incremental', self.model(), new_trees=3, n_jobs=1)
            rows, log, _ = run_strategy(strategy, self.plan, self.replay, self.train.X, self.train.y,
                                        threshold=0.5, policy=policy)
            return strategy, rows, log
        _, continuing, log = replay(ScheduledPolicy(4))
        stop = first_update_using(log, 6)                    # the 'unseen' phase starts at batch 6
        self.assertEqual(stop, 11)                           # opportunities after 3, 7, 11, 15; delay 2
        frozen_strategy, frozen, frozen_log = replay(StopUpdatingAfter(ScheduledPolicy(4), stop))
        self.assertEqual([u['after_batch'] for u in frozen_log], [3, 7])
        self.assertEqual([r['confusion_matrix'] for r in continuing[:stop + 1]],
                         [r['confusion_matrix'] for r in frozen[:stop + 1]])
        self.assertEqual({r['trees'] for r in frozen[stop + 1:]}, {frozen_strategy.trees})
        self.assertGreater(continuing[-1]['trees'], frozen[-1]['trees'])
        self.assertIsNone(first_update_using(log, 100))


# Do not re-run the inherited step-1 tests from this module.
for _name in [n for n in dir(step1_tests.UpdateStrategyTest) if n.startswith('test_')]:
    setattr(CheckpointTest, _name, None)


if __name__ == '__main__':
    unittest.main()
