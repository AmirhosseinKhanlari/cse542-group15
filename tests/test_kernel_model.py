"""MulticlassForest: differential tests against the existing BaselineClassifier and sklearn (no algorithm change)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.classifier import BaselineClassifier
from pipeline.interfaces import Batch
from pipeline.kernel.model import ModelBudgetError, MulticlassForest
from pipeline.update_strategies import forest_probability


def frame(rng, n, classes):
    y = rng.choice(classes, size=n)
    X = pd.DataFrame({f'f{i}': rng.normal(y * (i + 1) * 0.3, 1.0) for i in range(4)})
    return X, y


class MulticlassForestTests(unittest.TestCase):
    def test_binary_equals_baseline_classifier(self):
        rng = np.random.default_rng(0)
        X, y = frame(rng, 600, [0, 1])
        base = BaselineClassifier(random_state=3, n_estimators=7).fit_batches([Batch(0, X, pd.Series(y))], len(X))
        mine = MulticlassForest([0, 1], random_state=3, n_estimators=7).fit_frame(X, y)
        Xq, _ = frame(rng, 300, [0, 1])
        np.testing.assert_array_equal(mine.predict_proba_global(Xq)[:, 1], base.predict_adware_probability(Xq).to_numpy())
        np.testing.assert_array_equal(mine.predict(Xq).to_numpy(), base.predict(Xq).to_numpy())

    def test_multiclass_matches_sklearn_and_global_space(self):
        rng = np.random.default_rng(1)
        X, y = frame(rng, 900, [2, 5, 9])
        m = MulticlassForest([1, 2, 5, 7, 9], random_state=0, n_estimators=9, max_leaf_nodes=16).fit_frame(X, y)
        Xq, _ = frame(rng, 400, [2, 5, 9])
        proba = m.predict_proba_global(Xq)
        np.testing.assert_allclose(proba[:, [1, 2, 4]], m.model.predict_proba(Xq.to_numpy(np.float32)), rtol=0, atol=1e-12)
        np.testing.assert_array_equal(proba[:, [0, 3]], 0.0)              # untrained global classes
        pred, maxp = m.predict_global(Xq)
        np.testing.assert_array_equal(pred, m.model.predict(Xq.to_numpy(np.float32)))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        np.testing.assert_array_equal(maxp, proba.max(axis=1))
        np.testing.assert_array_equal(
            forest_probability(m.model, Xq.to_numpy(np.float32)), proba[:, [1, 2, 4]])
        self.assertEqual(m.trained_classes, (2, 5, 9))
        self.assertLessEqual(max(t.tree_.n_leaves for t in m.model.estimators_), 16)

    def test_budget_labels_and_persistence(self):
        rng = np.random.default_rng(2)
        X, y = frame(rng, 300, [0, 1, 2])
        m = MulticlassForest([0, 1, 2], n_estimators=3).fit_frame(X, y)
        info = m.check_budget(None)
        self.assertGreater(info['tree_array_bytes'], 0)
        with self.assertRaises(ModelBudgetError):
            m.check_budget(info['pickle_bytes'] - 1)
        with self.assertRaises(ValueError):
            MulticlassForest([0, 1], n_estimators=2).fit_frame(X, y)       # label 2 outside the space
        with self.assertRaises(ValueError):
            MulticlassForest([0, 1], bogus=1)
        with tempfile.TemporaryDirectory() as d:
            m.save(Path(d) / 'm.joblib')
            loaded = MulticlassForest.load(Path(d) / 'm.joblib')
            np.testing.assert_array_equal(loaded.predict_proba_global(X), m.predict_proba_global(X))


if __name__ == '__main__':
    unittest.main()
