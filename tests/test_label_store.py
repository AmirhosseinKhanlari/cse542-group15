"""Label store and label flow: delayed release, leakage prevention, partitions, consumption and bounded backends."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.kernel.contracts import Batch, ContractError, LeakageError, Release
from pipeline.kernel.labels import HistoricalReference, LabelFlow, LabelStore


def release(t, origin, rows, width=3):
    rows = np.asarray(rows, dtype=np.int64)
    return Release(t, origin, rows, rows.astype(np.uint32) + 1000, rows % 4), np.tile(rows[:, None], (1, width)).astype(np.float32)


class Plan:
    """A toy label source: planned rows per batch, released `delay` batches later."""

    def __init__(self, planned, delay):
        self.planned, self.delay = planned, delay

    def planned_rows(self, t):
        return np.asarray(self.planned.get(t, []), dtype=np.int64)

    def release(self, t):
        rows = self.planned_rows(t - self.delay) if t >= self.delay else np.empty(0, np.int64)
        return Release(t, t - self.delay, rows, rows.astype(np.uint32) + 1000, rows % 4)


class LabelStoreTests(unittest.TestCase):
    def test_future_and_out_of_order_releases_are_refused(self):
        store = LabelStore(delay=2)
        with self.assertRaises(LeakageError):
            store.admit(*release(3, 2, [1, 2]))                   # origin later than t - delay
        store.admit(*release(3, 1, [1, 2]))
        with self.assertRaises(LeakageError):
            store.admit(*release(3, 1, [5]))                      # not strictly after the previous release
        with self.assertRaises(ContractError):
            store.admit(Release(4, 2, np.arange(2), np.arange(3, dtype=np.uint32), np.zeros(2)), None)

    def test_partitions_are_disjoint_and_cover_available(self):
        store = LabelStore(delay=1, partition=lambda uid, rows: uid % 3 == 0)
        for t in range(1, 6):
            store.admit(*release(t, t - 1, range(10 * t, 10 * t + 7)))
        everything, train, val = store.available(), store.training(), store.validation()
        self.assertEqual(len(everything), 35)
        self.assertFalse(set(train.row_uid) & set(val.row_uid))
        self.assertEqual(sorted(set(train.row_uid) | set(val.row_uid)), sorted(everything.row_uid))
        self.assertTrue((val.row_uid % 3 == 0).all())
        np.testing.assert_array_equal(train.X[:, 0], train.rows)    # features stay aligned with their rows

    def test_consumption_cursor_matches_existing_semantics(self):
        store = LabelStore(delay=1)
        store.admit(*release(1, 0, [1, 2]))
        self.assertEqual(len(store.unconsumed()), 2)
        store.mark_consumed()
        self.assertEqual(len(store.unconsumed()), 0)
        store.admit(*release(2, 1, [3]))
        np.testing.assert_array_equal(store.unconsumed().rows, [3])
        np.testing.assert_array_equal(store.available().rows, [1, 2, 3])

    def test_disk_backend_equals_memory_backend_and_bounds_ram(self):
        with tempfile.TemporaryDirectory() as d:
            mem = LabelStore(delay=1, partition=lambda u, r: u % 2 == 0)
            disk = LabelStore(delay=1, partition=lambda u, r: u % 2 == 0, backend='disk', directory=Path(d), chunk_rows=16)
            for t in range(1, 30):
                rel, X = release(t, t - 1, range(5 * t, 5 * t + 5), width=8)
                mem.admit(rel, X)
                disk.admit(rel, X)
            for view in ('available', 'training', 'validation', 'unconsumed'):
                a, b = getattr(mem, view)(), getattr(disk, view)()
                for name in ('rows', 'row_uid', 'y', 'X'):
                    np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=f'{view} {name}')
            self.assertLess(disk.peak_memory_bytes, mem.peak_memory_bytes)
            self.assertLessEqual(disk.memory_bytes(), 16 * (8 * 4 + 8 + 4 + 8 + 1) + 5 * 100)
            self.assertGreater(disk.disk_bytes(), 0)
            self.assertEqual(disk.stats()['rows'], mem.stats()['rows'])

    def test_disk_backend_refuses_object_groups(self):
        with tempfile.TemporaryDirectory() as d:
            store = LabelStore(delay=1, backend='disk', directory=Path(d), chunk_rows=1)
            rows = np.arange(2)
            with self.assertRaises(ContractError):
                store.admit(Release(1, 0, rows, rows.astype(np.uint32), rows, np.array(['a', 'b'], dtype=object)),
                            np.zeros((2, 1), np.float32))


class LabelFlowTests(unittest.TestCase):
    def batches(self, n, size):
        for t in range(n):
            rows = np.arange(t * size, (t + 1) * size, dtype=np.int64)
            yield Batch(t, 'd', rows, rows.astype(np.uint32), np.tile(rows[:, None], (1, 2)).astype(np.float32))

    def test_captured_features_are_released_after_the_delay_only(self):
        planned = {t: [t * 10 + 1, t * 10 + 7] for t in range(8)}
        flow = LabelFlow(Plan(planned, delay=3), LabelStore(delay=3))
        for batch in self.batches(8, 10):
            flow.capture(batch)
            released = flow.release(batch.t)
            if batch.t < 3:
                self.assertEqual(len(released.rows), 0)
            else:
                np.testing.assert_array_equal(released.rows, planned[batch.t - 3])
            self.assertLessEqual(len(flow.pending), 4)               # bounded: at most delay + 1 batches
        view = flow.store.available()
        np.testing.assert_array_equal(view.X[:, 0], view.rows)          # features captured at prediction time
        self.assertEqual(len(view), 2 * 5)

    def test_disk_spill_boundaries_preserve_delay_eligibility_and_isolation(self):
        planned = {t: list(range(t * 10, t * 10 + 7)) for t in range(40)}
        part = lambda uid, rows: uid % 3 == 0
        with tempfile.TemporaryDirectory() as d:
            flows = {'memory': LabelFlow(Plan(planned, delay=4), LabelStore(delay=4, partition=part)),
                     'disk': LabelFlow(Plan(planned, delay=4),
                                       LabelStore(delay=4, partition=part, backend='disk', directory=Path(d), chunk_rows=10))}
            for batch in self.batches(40, 10):
                for name, flow in flows.items():
                    flow.capture(batch)
                    flow.release(batch.t)
                    expected = np.array([r for o in range(batch.t - 3) for r in planned[o]], dtype=np.int64)
                    view = flow.store.available()
                    np.testing.assert_array_equal(view.rows, expected, err_msg=f'{name} t={batch.t}')  # nothing early
                    train, val = flow.store.training(), flow.store.validation()
                    self.assertFalse(set(train.row_uid) & set(val.row_uid))
                    np.testing.assert_array_equal(np.sort(np.r_[train.rows, val.rows]), np.sort(view.rows))
                    if len(view):
                        np.testing.assert_array_equal(view.X[:, 0], view.rows)
            self.assertGreater(flows['disk'].store.stats()['segments'], 10)                 # many spill boundaries
            self.assertGreater(flows['disk'].store.disk_bytes(), 0)
            self.assertEqual(flows['disk'].store.digests(), flows['memory'].store.digests())

    def test_planned_rows_outside_the_batch_are_leakage(self):
        flow = LabelFlow(Plan({0: [99]}, delay=1), LabelStore(delay=1))
        with self.assertRaises(LeakageError):
            flow.capture(next(self.batches(1, 10)))

    def test_release_without_captured_features_is_refused(self):
        flow = LabelFlow(Plan({0: [1]}, delay=1), LabelStore(delay=1))
        flow.release(0)
        with self.assertRaises(LeakageError):
            flow.release(1)                                           # batch 0 was never captured

    def test_history_loads_nothing_until_asked(self):
        calls = []
        history = HistoricalReference(lambda kind: calls.append(kind) or (np.zeros((1, 1)), np.zeros(1)))
        self.assertEqual(calls, [])
        history.base()
        history.base()
        self.assertEqual(calls, ['base'])


if __name__ == '__main__':
    unittest.main()
