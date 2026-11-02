import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pipeline.partitioning import FEATURE_COLUMNS, load_timestamp_partitions


class TimestampPartitionTest(unittest.TestCase):
    def make_csv(self, directory):
        # Ties retain input order, including when a tie crosses the split.
        order = [8, 2, 3, 0, 4, 1, 5, 9, 6, 7]
        rows = []
        for row_id in order:
            row = {name: row_id + i for i, name in enumerate(FEATURE_COLUMNS)}
            row.update(timestamp=f"2020-01-01 00:00:{row_id // 2:02d}",
                       app_id=f"app-{row_id}", family="example", category="Benign",
                       benign_set="set", is_routine=False, y=row_id % 2,
                       extra_metadata="ignored")
            rows.append(row)
        path = Path(directory) / "flows.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def test_order_integrity_and_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_csv(tmp)
            partitions = load_timestamp_partitions(path)
            train = partitions.training
            batches = list(partitions.replay_batches(4))
            self.assertEqual(partitions.train_count, 3)
            self.assertEqual([len(b.labels) for b in batches], [4, 3])
            self.assertEqual([b.batch_id for b in batches], [0, 1])
            all_parts = [train, *batches]
            metadata = pd.concat([b.metadata for b in all_parts], ignore_index=True)
            self.assertEqual(metadata.app_id.tolist(), ['app-0', 'app-1', 'app-2', 'app-3', 'app-4', 'app-5', 'app-6', 'app-7', 'app-8', 'app-9'])
            self.assertTrue(metadata.timestamp.is_monotonic_increasing)
            self.assertEqual(list(train.features.columns), list(FEATURE_COLUMNS))
            self.assertNotIn('extra_metadata', train.features)
            self.assertEqual(pd.concat([b.labels for b in all_parts]).tolist(), [i % 2 for i in range(10)])
            self.assertEqual(pd.concat([b.features for b in all_parts])[FEATURE_COLUMNS[0]].tolist(), list(range(10)))
            self.assertEqual(list(load_timestamp_partitions(path).replay_batches(4))[0].metadata.app_id.tolist(), batches[0].metadata.app_id.tolist())

    def test_ties_and_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_csv(tmp)
            df = pd.read_csv(path)
            df['timestamp'] = '2020-01-01'
            df.to_csv(path, index=False)
            partitions = load_timestamp_partitions(path)
            self.assertEqual(partitions.training.metadata.app_id.tolist(), df.app_id.iloc[:3].tolist())
            with self.assertRaises(ValueError):
                list(partitions.replay_batches(0))
            df.loc[0, 'timestamp'] = 'invalid'
            df.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_timestamp_partitions(path)
            df = df.drop(columns=[FEATURE_COLUMNS[0]])
            df.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'Missing required columns'):
                load_timestamp_partitions(path)


if __name__ == '__main__':
    unittest.main()
