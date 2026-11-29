"""Ingestion strategies: identical batches from materialized shards and from the raw source, streamed or preloaded."""
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.workload import generate
from pipeline.workload.ingest import STRATEGIES, open_stream
from pipeline.workload.reader import Workload, WorkloadError
from pipeline.workload.source import HDF5DaySource
from tests.test_workload_generator import small_spec, write_fixture


@unittest.skipUnless(importlib.util.find_spec('tables'), 'PyTables not installed')
class IngestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.h5 = cls.tmp / 'x.h5'
        write_fixture(cls.h5)
        cls.workloads = {}
        for order in ('keyed_permutation', 'source_order'):
            with HDF5DaySource(cls.h5) as src:
                generate.build(small_spec(order=order), src, cls.tmp / order)
            cls.workloads[order] = Workload(cls.tmp / order)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def batches(self, w, strategy, columns, **kw):
        stream = open_stream(w, columns, strategy, source=f'h5:{self.h5}', **kw)
        out = list(stream)
        if hasattr(stream, 'close'):
            stream.close()
        self.assertEqual(stream.stats['rows'], sum(len(b.row_uid) for b in out))
        return out

    def test_all_strategies_yield_identical_batches(self):
        for order, w in self.workloads.items():
            columns = w.feature_columns('B')
            reference = self.batches(w, 'materialized_stream', columns)
            for strategy in STRATEGIES[1:]:
                got = self.batches(w, strategy, columns)
                self.assertEqual(len(got), len(reference), (order, strategy))
                for a, b in zip(reference, got):
                    self.assertEqual((a.t, a.day, a.offset), (b.t, b.day, b.offset))
                    np.testing.assert_array_equal(a.row_uid, b.row_uid)
                    self.assertEqual(a.X.dtype, b.X.dtype)
                    np.testing.assert_array_equal(a.X, b.X, err_msg=f'{order} {strategy} batch {a.t}')

    def test_raw_strategies_need_no_feature_shards_and_the_same_source(self):
        copy = self.tmp / 'no_shards'
        shutil.copytree(self.tmp / 'keyed_permutation', copy)
        shutil.rmtree(copy / 'features')
        w = Workload(copy, verify=False)
        self.assertEqual(sum(len(b.row_uid) for b in self.batches(w, 'raw_stream', ['BYTES'], max_batches=4)),
                         int(w.schedule[:4, 3].sum()))
        other = self.tmp / 'other.h5'
        write_fixture(other, rows_per_day=401)
        with self.assertRaises(ValueError):
            open_stream(self.workloads['keyed_permutation'], ['BYTES'], 'raw_stream', source=f'h5:{other}')
        with self.assertRaises(WorkloadError):
            open_stream(self.workloads['keyed_permutation'], ['BYTES'], 'raw_stream')
        with self.assertRaises(WorkloadError):
            open_stream(self.workloads['keyed_permutation'], ['BYTES'], 'nope')


if __name__ == '__main__':
    unittest.main()
