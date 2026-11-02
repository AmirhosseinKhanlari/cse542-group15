import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.parquet_replay import ParquetPartitions, sort_parquet
from pipeline.partitioning import FEATURE_COLUMNS, METADATA_COLUMNS


class ParquetReplayTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rows = []
        for i, second in enumerate([3, 1, 2, 1, 3, 0, 2, 1, 3, 0, 2, 0, 3, 1, 2, 3, 0]):
            row = {name: float(i + j) for j, name in enumerate(FEATURE_COLUMNS)}
            row.update(timestamp=pd.Timestamp('2020-01-01') + pd.Timedelta(seconds=second),
                       app_id=f'app-{i}', category='Benign', family='Benign',
                       benign_set='', is_routine=False, y=i % 2, extra=f'extra-{i}')
            rows.append(row)
        self.original = pd.DataFrame(rows)
        self.source = self.root / 'source.parquet'
        self.output = self.root / 'sorted.parquet'
        self.original.to_parquet(self.source, index=False, row_group_size=3)

    def sort(self):
        sort_parquet(self.source, self.output, chunk_rows=3, merge_fan_in=2, merge_read_rows=2)

    def test_sort_preserves_stable_order_and_rows(self):
        source_bytes = self.source.read_bytes()
        self.sort()
        result = pd.read_parquet(self.output)
        expected = self.original.sort_values('timestamp', kind='stable').reset_index(drop=True)
        pd.testing.assert_frame_equal(result, expected)
        self.assertEqual(self.source.read_bytes(), source_bytes)
        with self.assertRaises(FileExistsError):
            self.sort()
        second = self.root / 'second.parquet'
        sort_parquet(self.source, second, chunk_rows=4, merge_fan_in=3, merge_read_rows=2)
        pd.testing.assert_frame_equal(result, pd.read_parquet(second))

    def test_partition_and_lazy_iteration(self):
        self.sort()
        partitions = ParquetPartitions(self.output)
        self.assertEqual((partitions.train_count, partitions.total_count), (5, 17))
        # Constructing an iterator does not read any record batches.
        with patch.object(pq.ParquetFile, 'iter_batches', side_effect=AssertionError('read too early')):
            batches = partitions.replay_batches(5)
        training = list(partitions.training_batches(3))
        replay = list(batches)
        self.assertEqual([len(x.labels) for x in training], [3, 2])
        self.assertEqual([len(x.labels) for x in replay], [5, 5, 2])
        self.assertEqual([x.batch_id for x in replay], [0, 1, 2])
        all_batches = training + replay
        ids = pd.concat([b.metadata.app_id for b in all_batches], ignore_index=True)
        expected = self.original.sort_values('timestamp', kind='stable').reset_index(drop=True)
        self.assertEqual(ids.tolist(), expected.app_id.tolist())
        self.assertEqual(pd.concat([b.labels for b in all_batches], ignore_index=True).tolist(), expected.y.tolist())
        self.assertEqual(list(replay[0].features.columns), list(FEATURE_COLUMNS))
        self.assertEqual(list(replay[0].metadata.columns), list(METADATA_COLUMNS))
        self.assertTrue(pd.concat([b.metadata.timestamp for b in all_batches]).is_monotonic_increasing)
        with self.assertRaises(ValueError):
            list(partitions.replay_batches(0))
        with self.assertRaises(ValueError):
            ParquetPartitions(self.source)

    def test_invalid_timestamps_and_same_path(self):
        frame = self.original.copy()
        frame.loc[0, 'timestamp'] = pd.NaT
        frame.to_parquet(self.source, index=False)
        with self.assertRaisesRegex(ValueError, 'null'):
            self.sort()
        self.assertFalse(self.output.exists())
        with self.assertRaises(ValueError):
            sort_parquet(self.source, self.source)

    def test_varying_row_group_sizes_across_split(self):
        self.sort()
        table = pq.read_table(self.output)
        varied = self.root / 'varying.parquet'
        with pq.ParquetWriter(varied, table.schema) as writer:
            for start, size in [(0, 9), (9, 2), (11, 2), (13, 4)]:
                writer.write_table(table.slice(start, size))
        batches = list(ParquetPartitions(varied).replay_batches(3))
        actual = pd.concat([b.metadata.app_id for b in batches], ignore_index=True)
        self.assertEqual(actual.tolist(), table.column('app_id').to_pylist()[5:])

    def test_categorical_columns_round_trip(self):
        frame = self.original.copy()
        for column in ['app_id', 'category', 'family', 'benign_set']:
            frame[column] = frame[column].astype('category')
        frame.to_parquet(self.source, index=False, row_group_size=3)
        self.sort()
        expected = frame.sort_values('timestamp', kind='stable').reset_index(drop=True)
        pd.testing.assert_frame_equal(pd.read_parquet(self.output), expected)
        result = list(ParquetPartitions(self.output).replay_batches(5))
        self.assertEqual(sum(len(batch.labels) for batch in result), 12)

    def test_empty_file(self):
        self.original.iloc[:0].to_parquet(self.source, index=False)
        self.sort()
        partitions = ParquetPartitions(self.output)
        self.assertEqual(list(partitions.training_batches()), [])
        self.assertEqual(list(partitions.replay_batches()), [])


if __name__ == '__main__':
    unittest.main()
