"""Workload consumers: features-only replay, delayed label release with ReplayPlan semantics, evaluation alignment."""
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.workload import generate
from pipeline.workload.reader import EvaluationLabels, LabelOracle, StreamReader, Workload, WorkloadError
from pipeline.workload.source import HDF5DaySource
from tests.test_workload_generator import small_spec, write_fixture


@unittest.skipUnless(importlib.util.find_spec('tables'), 'PyTables not installed')
class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        write_fixture(cls.tmp / 'x.h5')
        cls.spec = small_spec()
        with HDF5DaySource(cls.tmp / 'x.h5') as src:
            generate.build(cls.spec, src, cls.tmp / 'w')
        cls.w = Workload(cls.tmp / 'w')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_stream_order_and_features_only(self):
        columns = self.w.feature_columns('B')
        batches = list(StreamReader(self.w, columns))
        self.assertEqual([b.t for b in batches], list(range(len(self.w.schedule))))
        self.assertEqual(sum(len(b.row_uid) for b in batches), self.w.manifest['stream']['rows'])
        days = [b.day for b in batches]
        self.assertEqual(days, sorted(days))                       # day order; batches never mix days
        with self.assertRaises(WorkloadError):
            StreamReader(self.w, columns + ['APP'])
        with self.assertRaises(WorkloadError):
            self.w.feature_columns('Z')

    def test_online_replay_works_without_any_label_file(self):
        copy = self.tmp / 'no_labels'
        shutil.copytree(self.tmp / 'w', copy)
        shutil.rmtree(copy / 'labels')
        w = Workload(copy, verify=False)
        rows = sum(len(b.row_uid) for b in StreamReader(w, w.feature_columns('A')))
        self.assertEqual(rows, self.w.manifest['stream']['rows'])
        with self.assertRaises(FileNotFoundError):
            EvaluationLabels(w, 'CATEGORY')

    def test_label_release_follows_replay_plan(self):
        oracle = LabelOracle(self.w, 'CATEGORY')
        delay = self.spec['labels']['delay_batches']
        plan_batch = np.load(self.tmp / 'w' / 'stream' / 'label_plan_batch.npy')
        seen = []
        for t in range(len(self.w.schedule)):
            pos, uid, y = oracle.release(t)
            if t < delay:
                self.assertEqual(len(pos), 0)
            else:
                np.testing.assert_array_equal(np.sort(pos), np.sort(oracle.positions[plan_batch == t - delay]))
            seen.append(pos)
        released = np.concatenate(seen)
        late = plan_batch >= len(self.w.schedule) - delay
        self.assertEqual(len(released), int((~late).sum()))       # the last `delay` batches are never released
        ev = EvaluationLabels(self.w, 'CATEGORY')
        self.assertTrue(ev.eligible[released].all())
        np.testing.assert_array_equal(ev.row_uid[released], oracle._uid[~late])

    def test_offline_role_respects_rank_and_split(self):
        uid, X, y = self.w.offline_role('TRAIN', self.w.feature_columns('B'), 'APP', max_rank=100)
        self.assertEqual(len(uid), 100)
        self.assertEqual(X.shape, (100, len(self.w.feature_columns('B'))))
        _, _, y_sel = self.w.offline_role('HOLD', self.w.feature_columns('B'), 'APP', where=('is_null', False))
        _, _, y_null = self.w.offline_role('HOLD', self.w.feature_columns('B'), 'APP', where=('is_null', True))
        self.assertEqual(len(y_sel) + len(y_null), self.w.manifest['roles']['HOLD']['rows'])


if __name__ == '__main__':
    unittest.main()
