import unittest

import pandas as pd

from pipeline.interfaces import Batch
from pipeline.mocks import MockClassifier, MockDecisionEngine, MockDriftDetector
from pipeline.orchestrator import run
from pipeline.replay import replay


class PipelineTest(unittest.TestCase):
    def test_replay_and_orchestration(self):
        features = pd.DataFrame({"signal": [0.1, 0.7, 0.2, 0.8, 0.9]})
        labels = pd.Series([0, 1, 0, 1, 0])
        result = run(replay(features, labels, 2), MockClassifier(), MockDriftDetector(1), MockDecisionEngine())
        self.assertEqual(result["flows"].tolist(), [2, 2, 1])
        self.assertEqual(result["action"].tolist(), ["keep", "incremental_update", "incremental_update"])
        self.assertEqual(result["accuracy"].tolist(), [1.0, 1.0, 0.0])

    def test_rejects_misaligned_batch_before_prediction(self):
        batch = Batch(0, pd.DataFrame({"signal": [0.1, 0.2]}), pd.Series([0]))
        with self.assertRaisesRegex(ValueError, "features and labels"):
            run([batch], MockClassifier(), MockDriftDetector(1), MockDecisionEngine())
        batch = Batch(0, pd.DataFrame({"signal": [0.1, 0.2]}), pd.Series([0, 1]),
                      pd.DataFrame({"app_id": ["one"]}))
        with self.assertRaisesRegex(ValueError, "metadata and features"):
            run([batch], MockClassifier(), MockDriftDetector(1), MockDecisionEngine())

    def test_invalid_replay_inputs(self):
        with self.assertRaises(ValueError):
            list(replay(pd.DataFrame({"x": [1]}), pd.Series([1]), 0))
        with self.assertRaises(ValueError):
            list(replay(pd.DataFrame({"x": [1]}), pd.Series(dtype=int), 1))


if __name__ == "__main__":
    unittest.main()
