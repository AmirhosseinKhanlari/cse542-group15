"""Tests for the reserved final-test guard (pipeline.reserve)."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline import reserve
from pipeline.app_partitioning import app_batches
from pipeline.parquet_replay import ParquetPartitions
from pipeline.partitioning import load_timestamp_partitions
from pipeline.reserve import ALLOW_ENV, ReservedDataError, check_not_reserved, reserved_captures

try:                                    # `unittest discover -s tests` puts tests/ on sys.path
    from test_app_groups import make_sorted_parquet
except ImportError:                     # `python3 -m unittest tests.test_reserve`
    from tests.test_app_groups import make_sorted_parquet

RESERVED = frozenset({'benign-3', 'alpha-2'})


class ReserveTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = make_sorted_parquet(Path(temp.name))
        patcher = patch.object(reserve, 'reserved_captures', return_value=RESERVED)
        patcher.start()
        self.addCleanup(patcher.stop)
        env = patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(ALLOW_ENV, None)

    def test_check_blocks_reserved_ids_unless_allowed(self):
        check_not_reserved({'benign-0', 'alpha-1'})
        with self.assertRaisesRegex(ReservedDataError, 'reserved final-test'):
            check_not_reserved({'benign-0', 'benign-3'})
        check_not_reserved({'benign-3'}, allow=True)
        os.environ[ALLOW_ENV] = '1'
        check_not_reserved({'benign-3'})

    def test_app_batches_fails_before_reading(self):
        with self.assertRaises(ReservedDataError):
            app_batches(self.data, {'benign-1', 'alpha-2'})                  # raised at call time
        batches = list(app_batches(self.data, {'benign-1', 'alpha-2'}, 7, allow_reserved=True))
        self.assertEqual({a for b in batches for a in b.metadata.app_id}, {'benign-1', 'alpha-2'})
        self.assertTrue(list(app_batches(self.data, {'benign-1'}, 7)))

    def test_global_timestamp_replay_is_guarded(self):
        with self.assertRaises(ReservedDataError):           # benign-3's first flow is in the first 30%
            list(ParquetPartitions(self.data).training_batches(7))
        with self.assertRaises(ReservedDataError):
            list(ParquetPartitions(self.data).replay_batches(7))
        rows = sum(len(b.labels) for b in ParquetPartitions(self.data, allow_reserved=True).replay_batches(7))
        self.assertGreater(rows, 0)

    def test_legacy_csv_loader_is_guarded(self):
        import pandas as pd
        csv = self.data.with_suffix('.csv')
        pd.read_parquet(self.data).to_csv(csv, index=False)
        with self.assertRaises(ReservedDataError):
            load_timestamp_partitions(csv)
        self.assertGreater(len(load_timestamp_partitions(csv, allow_reserved=True).training.labels), 0)


class ReserveManifestTest(unittest.TestCase):
    def test_missing_manifest_fails_closed(self):
        with patch.object(reserve, 'RESERVE_MANIFEST', Path('/nonexistent/app_groups_v3.json')), \
                patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ALLOW_ENV, None)
            with self.assertRaisesRegex(ReservedDataError, 'missing'):
                check_not_reserved({'any-capture'})
            check_not_reserved({'any-capture'}, allow=True)          # explicit opt-in still works
            os.environ[ALLOW_ENV] = '1'
            check_not_reserved({'any-capture'})

    def test_current_reserve_is_the_v3_final_test(self):
        data = json.loads(reserve.RESERVE_MANIFEST.read_text())
        self.assertEqual(reserved_captures(), frozenset(data['groups']['final_test']))
        self.assertEqual(len(reserved_captures()), 310)


if __name__ == '__main__':
    unittest.main()
