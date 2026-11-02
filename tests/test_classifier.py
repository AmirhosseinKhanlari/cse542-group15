import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.random_forest_baseline import evaluate_batch, run_experiment
from pipeline.classifier import BaselineClassifier
from pipeline.interfaces import Batch
from pipeline.parquet_replay import sort_parquet
from pipeline.partitioning import FEATURE_COLUMNS


class ClassifierTest(unittest.TestCase):
    def setUp(self):
        self.features = pd.DataFrame({'a': [0., 1., 0., 1., 0., 1.], 'b': [1., 0., 1., 0., 1., 0.]})
        self.labels = pd.Series([0, 1, 0, 1, 0, 1])
        self.batch = Batch(0, self.features, self.labels)

    def test_fit_order_and_persistence(self):
        model = BaselineClassifier(n_estimators=10, random_state=7)
        model.fit_batches(iter([self.batch]), 6)
        expected = model.predict(self.features)
        self.assertEqual(expected.tolist(), self.labels.tolist())
        self.assertEqual(model.predict(self.features[['b', 'a']]).tolist(), expected.tolist())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.joblib'
            model.save(path)
            loaded = BaselineClassifier.load(path)
            self.assertEqual(loaded.feature_names, ('a', 'b'))
            self.assertEqual(loaded.predict(self.features).tolist(), expected.tolist())
            self.assertEqual(loaded.training_rows, 6)

    def test_invalid_inputs(self):
        model = BaselineClassifier(n_estimators=3).fit_batches([self.batch], 6)
        for frame in [self.features.drop(columns='a'), self.features.assign(c=2),
                      self.features.assign(a=np.nan), self.features.assign(a=np.inf),
                      self.features.assign(a='bad')]:
            with self.subTest(frame=frame):
                with self.assertRaises(ValueError):
                    model.predict(frame)
        with self.assertRaisesRegex(ValueError, 'both benign and adware'):
            BaselineClassifier().fit_batches([Batch(0, self.features, pd.Series([0] * 6))], 6)
        with self.assertRaises(ValueError):
            BaselineClassifier().fit_batches([self.batch], 7)

    def test_metrics(self):
        class Fixed:
            def predict(self, features):
                return pd.Series([0, 1, 0, 1])
        result = evaluate_batch(Fixed(), Batch(3, pd.DataFrame({'a': [1, 2, 3, 4]}), pd.Series([0, 0, 1, 1])))
        self.assertEqual(result['confusion_matrix'], [[1, 1], [1, 1]])
        for metric in ['accuracy', 'precision', 'recall', 'f1']:
            self.assertEqual(result[metric], 0.5)
        self.assertGreaterEqual(result['inference_seconds'], 0)

    def test_parquet_experiment_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n = 40
            rows = {name: np.asarray([(i % 2) + j for i in range(n)], dtype='float32')
                    for j, name in enumerate(FEATURE_COLUMNS)}
            rows.update(y=[i % 2 for i in range(n)], timestamp=pd.date_range('2020-01-01', periods=n, freq='s'),
                        app_id=['app'] * n, category=['Benign'] * n, family=['Benign'] * n,
                        benign_set=['set'] * n, is_routine=[False] * n)
            source, sorted_path, model_path = root / 'input.parquet', root / 'sorted.parquet', root / 'model.joblib'
            pd.DataFrame(rows).to_parquet(source, index=False)
            sort_parquet(source, sorted_path, chunk_rows=10, merge_fan_in=2, merge_read_rows=5)
            report = run_experiment(sorted_path, batch_size=7, model_out=model_path, n_estimators=5)
            self.assertEqual(report['model_training_rows'], 12)
            self.assertEqual([b['flows'] for b in report['batches']], [7, 7, 7, 7])
            loaded = run_experiment(sorted_path, batch_size=7, model_in=model_path)
            self.assertEqual(loaded['model_source'], 'loaded')
            self.assertEqual([b['confusion_matrix'] for b in report['batches']],
                             [b['confusion_matrix'] for b in loaded['batches']])
            output = root / 'results.json'
            cli_model = root / 'cli.joblib'
            subprocess.run([sys.executable, '-m', 'experiments.random_forest_baseline', str(sorted_path),
                            '--model-out', str(cli_model), '--n-estimators', '5', '--output', str(output)],
                           check=True, capture_output=True)
            self.assertEqual(json.loads(output.read_text())['model_source'], 'trained')
            loaded_output = root / 'loaded-results.json'
            subprocess.run([sys.executable, '-m', 'experiments.random_forest_baseline', str(sorted_path),
                            '--model-in', str(model_path), '--output', str(loaded_output)], check=True, capture_output=True)
            self.assertEqual(json.loads(loaded_output.read_text())['model_source'], 'loaded')


if __name__ == '__main__':
    unittest.main()
