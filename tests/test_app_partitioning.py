"""Behavioral tests for app-disjoint replay using small sorted Parquet files."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pyarrow.parquet as pq

from experiments.random_forest_baseline import run_experiment
from pipeline.app_partitioning import AppDisjointPartitions
from pipeline.parquet_replay import sort_parquet
from pipeline.partitioning import FEATURE_COLUMNS, METADATA_COLUMNS


class AppDisjointPartitionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # Each app has several flows interleaved by timestamp with other apps.
        apps = [('benign-' + str(i), 0, 'Benign') for i in range(4)]
        apps += [('alpha-' + str(i), 1, 'Alpha') for i in range(3)]
        apps += [('bravo-' + str(i), 1, 'Bravo') for i in range(3)]
        rows = []
        for app_no, (app_id, label, family) in enumerate(apps):
            for occurrence in range(3):
                row_id = app_no * 3 + occurrence
                row = {feature: float(row_id * 100 + column)
                       for column, feature in enumerate(FEATURE_COLUMNS)}
                row.update(timestamp=pd.Timestamp('2020-01-01') + pd.Timedelta(seconds=occurrence * 10 + app_no),
                           app_id=app_id, category='Adware' if label else 'Benign',
                           family=family, benign_set='' if label else 'Benign2017',
                           is_routine=False, y=label)
                rows.append(row)
        self.frame = pd.DataFrame(rows)
        self.path = self._sorted(self.frame, 'main')

    def _sorted(self, frame, name):
        source = self.root / (name + '-raw.parquet')
        dest = self.root / (name + '-sorted.parquet')
        frame.to_parquet(source, index=False, row_group_size=4)
        sort_parquet(source, dest, chunk_rows=8, merge_read_rows=3, merge_fan_in=2)
        return dest

    def test_disjoint_balanced_complete_ordered_and_metadata(self):
        parts = AppDisjointPartitions(self.path, seed=42)
        self.assertEqual(parts.total_count, len(self.frame))
        self.assertTrue(parts.training_apps.isdisjoint(parts.replay_apps))
        self.assertEqual(parts.training_apps | parts.replay_apps, set(self.frame.app_id))
        training = list(parts.training_batches(4))
        replay = list(parts.replay_batches(4))
        self.assertEqual(sum(len(b.labels) for b in training), parts.train_count)
        self.assertEqual(sum(len(b.labels) for b in replay), parts.total_count - parts.train_count)
        for batches, expected_apps in [(training, parts.training_apps), (replay, parts.replay_apps)]:
            self.assertEqual([b.batch_id for b in batches], list(range(len(batches))))
            self.assertTrue(all(len(b.labels) == 4 for b in batches[:-1]))
            self.assertGreater(len(batches[-1].labels), 0)
            self.assertLessEqual(len(batches[-1].labels), 4)
            self.assertEqual(set(pd.concat([b.labels for b in batches])), {0, 1})
            metadata = pd.concat([b.metadata for b in batches], ignore_index=True)
            self.assertTrue(metadata.timestamp.is_monotonic_increasing)
            self.assertEqual(set(metadata.app_id), expected_apps)
            self.assertEqual(list(batches[0].metadata.columns), list(METADATA_COLUMNS))
            self.assertEqual(list(batches[0].features.columns), list(FEATURE_COLUMNS))
            self.assertTrue(set(metadata.family).issubset({'Benign', 'Alpha', 'Bravo'}))
        actual_ids = pd.concat([b.features.iloc[:, 0] for b in training + replay], ignore_index=True)
        self.assertCountEqual(actual_ids.tolist(), self.frame[FEATURE_COLUMNS[0]].tolist())
        # Verify the features, labels and metadata remain aligned for every row.
        for b in training + replay:
            for i, row in b.metadata.iterrows():
                app_index = int(b.features.iloc[i, 0]) // 300
                self.assertEqual(row.app_id, self.frame.iloc[app_index * 3].app_id)
                self.assertEqual(b.labels.iloc[i], self.frame.iloc[app_index * 3].y)

    def test_seed_and_lazy_batches(self):
        first = AppDisjointPartitions(self.path, seed=123)
        second = AppDisjointPartitions(self.path, seed=123)
        self.assertEqual(first.training_apps, second.training_apps)
        self.assertEqual(first.replay_apps, second.replay_apps)
        with patch.object(pq.ParquetFile, 'iter_batches', side_effect=AssertionError('iterator read too early')):
            iterator = first.replay_batches(5)
        self.assertGreater(len(next(iterator).features), 0)
        with self.assertRaises(ValueError):
            list(first.replay_batches(0))

    def test_unseen_family_holdout_and_infeasible_requests(self):
        parts = AppDisjointPartitions(self.path, seed=1, unseen_families=('Bravo',))
        train = pd.concat([b.metadata for b in parts.training_batches(10)])
        replay = pd.concat([b.metadata for b in parts.replay_batches(10)])
        self.assertNotIn('Bravo', set(train.family))
        self.assertIn('Bravo', set(replay.family))
        self.assertEqual(set(pd.concat([b.labels for b in parts.training_batches(10)])), {0, 1})
        self.assertEqual(set(pd.concat([b.labels for b in parts.replay_batches(10)])), {0, 1})
        with self.assertRaises(ValueError):
            AppDisjointPartitions(self.path, unseen_families=('Unknown',))
        with self.assertRaises(ValueError):
            AppDisjointPartitions(self.path, unseen_families=('Alpha', 'Bravo'))

    def test_baseline_integration_model_reuse_and_provenance(self):
        model_path = self.root / 'app-model.joblib'
        result = run_experiment(self.path, strategy='app_disjoint', partition_seed=123,
                                batch_size=4, n_estimators=5, model_out=model_path)
        self.assertEqual(result['partition_strategy'], 'app_disjoint')
        self.assertEqual(result['partition_seed'], 123)
        self.assertEqual(result['model_source'], 'trained')
        self.assertEqual(sum(b['flows'] for b in result['batches']),
                         result['dataset_total_rows'] - result['dataset_training_rows'])
        original_bytes = model_path.read_bytes()
        loaded = run_experiment(self.path, strategy='app_disjoint', partition_seed=123,
                                batch_size=4, model_in=model_path)
        self.assertEqual(loaded['model_source'], 'loaded')
        with self.assertRaises(ValueError):
            run_experiment(self.path, strategy='global_timestamp',
                           batch_size=4, model_in=model_path)
        self.assertEqual([b['confusion_matrix'] for b in loaded['batches']],
                         [b['confusion_matrix'] for b in result['batches']])
        training_metadata = pd.concat([b.metadata for b in AppDisjointPartitions(
            self.path, seed=123).training_batches(4)])
        training_family = next(f for f in sorted(set(training_metadata.family)) if f != 'Benign')
        with self.assertRaises(ValueError):
            run_experiment(self.path, strategy='app_disjoint', partition_seed=123,
                           unseen_families=(training_family,), batch_size=4, model_in=model_path)
        with self.assertRaises(FileExistsError):
            run_experiment(self.path, strategy='app_disjoint', partition_seed=123,
                           batch_size=4, n_estimators=5, model_out=model_path)
        self.assertEqual(model_path.read_bytes(), original_bytes)

    def test_single_app_class_and_inconsistent_app_metadata_rejected(self):
        small = self.frame[(self.frame.y == 0) | (self.frame.app_id == 'alpha-0')]
        with self.assertRaises(ValueError):
            AppDisjointPartitions(self._sorted(small, 'one-positive'))
        inconsistent = self.frame.copy()
        inconsistent.loc[inconsistent.index[0], 'y'] = 1
        with self.assertRaises(ValueError):
            AppDisjointPartitions(self._sorted(inconsistent, 'inconsistent'))


if __name__ == '__main__':
    unittest.main()
