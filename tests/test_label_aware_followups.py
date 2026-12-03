import unittest

import numpy as np

from experiments.label_aware_followups import (
    SameBatchLabelStore, SelectionStore, WaitAfterOnset, hours_to_batches,
)
from pipeline.kernel.adapters import MemorySink
from pipeline.kernel.contracts import Batch, Output, Release
from pipeline.kernel.coordinator import Coordinator
from pipeline.kernel.labels import LabelFlow, LabelStore


class FollowupSemanticsTest(unittest.TestCase):
    def test_synthetic_hour_conversion_matches_mean_batches_per_day(self):
        schedule = np.zeros((83, 5), dtype=np.int64)
        schedule[:, 1] = np.repeat(np.arange(7), [12, 12, 12, 12, 12, 12, 11])
        self.assertEqual([hours_to_batches(h, schedule) for h in (0, 3, 6, 12)], [0, 1, 3, 6])

    def test_zero_delay_admits_current_batch_only_after_its_prediction(self):
        class Source:
            def planned_rows(self, t):
                return np.array([t], dtype=np.int64)

            def release(self, t):
                rows = self.planned_rows(t)
                return Release(t, t, rows, rows.astype(np.uint32), np.array([7], dtype=np.int16),
                               np.array([t], dtype=np.int64))

        class Model:
            version = 0

            def predict(self, batch):
                return Output(np.array([self.version], dtype=np.int16), np.array([1.0]))

            def digest(self, output):
                return '00'

            def state(self):
                return {}

            def version_info(self):
                return {'version': self.version}

        class Policy:
            name = 'after_same_batch_release'

            def opportunity(self, t, signals):
                return t == 0

            def done(self, t, performed):
                pass

        class Updater:
            def update(self, ctx):
                view = ctx.store.available()
                np.testing.assert_array_equal(view.groups, [0])
                self_count = len(view)
                ctx.model.version += 1
                return {'action': 'refit', 'training_rows': self_count, 'consumed': True}

        store = SameBatchLabelStore(0)
        source = [Batch(t, 'day', np.array([t]), np.array([t], dtype=np.uint32), np.array([[1.0]]))
                  for t in range(2)]
        sink = MemorySink()
        result = Coordinator(source, Model(), sink=sink, labels=LabelFlow(Source(), store), policy=Policy(),
                             updater=Updater()).run()
        self.assertEqual([int(output.prediction[0]) for output in sink.outputs], [0, 1])
        self.assertEqual(result['model_versions'][1]['from_batch'], 1)
        self.assertEqual(store.releases, [(0, 0, 1), (1, 1, 1)])

    def test_wait_policy_counts_only_released_origins_at_or_after_onset(self):
        store = LabelStore(3)
        policy = WaitAfterOnset(store, onset_batch=5, threshold=2)
        def admit(release_t, origin, n):
            rows = np.arange(n) + release_t * 100
            store.admit(Release(release_t, origin, rows, rows.astype(np.uint32), np.ones(n, np.int16),
                                np.full(n, origin, np.int64)), None)
        admit(5, 2, 20)
        self.assertFalse(policy.opportunity(5, None))
        admit(6, 3, 20)
        self.assertFalse(policy.opportunity(6, None))
        admit(7, 4, 20)
        self.assertFalse(policy.opportunity(7, None))
        admit(8, 5, 1)
        self.assertFalse(policy.opportunity(8, None))
        admit(9, 6, 1)
        self.assertTrue(policy.opportunity(9, None))
        self.assertEqual(policy.ready_batch, 9)
        self.assertFalse(policy.opportunity(10, {'alarm': True}))

    def test_matched_recency_subsets_are_disjoint_and_exact_size(self):
        store = LabelStore(1)
        origin = np.repeat(np.arange(10), 2)
        rows = np.arange(len(origin))
        store.admit(Release(10, 9, rows, rows.astype(np.uint32), rows.astype(np.int16), origin),
                    np.column_stack([rows, rows]).astype(np.float32))
        pre = SelectionStore(store, 'pre', 5, onset=5).available()
        post = SelectionStore(store, 'post', 5, onset=5).available()
        base = SelectionStore(store, 'base', 0, onset=5).available()
        self.assertEqual(len(pre), len(post))
        self.assertTrue(np.all(pre.groups < 5))
        self.assertTrue(np.all(post.groups >= 5))
        self.assertEqual(len(np.intersect1d(pre.row_uid, post.row_uid)), 0)
        self.assertEqual(len(base), 0)


if __name__ == '__main__':
    unittest.main()
