"""Multi-class Random Forest over a fixed global label space.

Architectural change only: `MulticlassForest` subclasses the existing `pipeline.classifier.BaselineClassifier`
(feature-name validation, finite-value checks, save/load are inherited unchanged) and replaces only the binary label
check of `fit_batches`. Probabilities come from the existing deterministic `forest_probability`. No tree algorithm,
splitting rule or probability computation is changed. Differential tests (tests/test_kernel_model.py) require:
- on binary labels, the same probabilities and predictions as `BaselineClassifier` with the same settings;
- on multi-class labels, `predict_global` equal to sklearn's `predict`.

Probabilities are scattered into the global label space (a column per label value of the whole source), so a model
that never saw a class has a zero column for it. This makes closed-set behaviour explicit under injected unseen-app
drift: the frozen model can never predict a novel class.
"""
import pickle
import time

import numpy as np
import pandas as pd

from pipeline.classifier import BaselineClassifier
from pipeline.update_strategies import forest_probability

FOREST_PARAMS = ('max_depth', 'max_leaf_nodes', 'min_samples_leaf', 'min_samples_split', 'max_features',
                 'max_samples', 'bootstrap', 'criterion', 'class_weight')


class ModelBudgetError(RuntimeError):
    pass


class MulticlassForest(BaselineClassifier):
    def __init__(self, classes, *, random_state=42, n_estimators=100, n_jobs=1, **forest_params):
        unknown = set(forest_params) - set(FOREST_PARAMS)
        if unknown:
            raise ValueError(f'unsupported forest parameters {sorted(unknown)}')
        super().__init__(random_state=random_state, n_estimators=n_estimators, n_jobs=n_jobs)
        self.model.set_params(**forest_params)
        classes = [int(c) for c in classes]
        if classes != sorted(set(classes)) or len(classes) < 2:
            raise ValueError('classes must be a sorted list of at least two distinct label values')
        self.classes = tuple(classes)
        self._column = None

    def fit_batches(self, batches, total_rows):
        """Fit once from Batch-like objects (features DataFrame, labels Series) over the global label space."""
        if not isinstance(total_rows, int) or isinstance(total_rows, bool) or total_rows <= 0:
            raise ValueError('total_rows must be a positive integer')
        if self.training_seconds is not None:
            raise ValueError('classifier is already fitted')
        matrix, labels, offset = None, np.empty(total_rows, dtype=np.int64), 0
        for batch in batches:
            values = self._features(batch.features)
            count = len(values)
            if len(batch.labels) != count or offset + count > total_rows:
                raise ValueError('training batches do not match total_rows or label counts')
            y = pd.Series(batch.labels).to_numpy(dtype=np.int64)
            if not np.isin(y, self.classes).all():
                raise ValueError('labels outside the global label space')
            if matrix is None:
                matrix = np.empty((total_rows, values.shape[1]), dtype=np.float32)
            matrix[offset:offset + count] = values
            labels[offset:offset + count] = y
            offset += count
        if offset != total_rows or matrix is None:
            raise ValueError('training batches do not match total_rows')
        if len(np.unique(labels)) < 2:
            raise ValueError('training data must contain at least two classes')
        start = time.perf_counter()
        self.model.fit(matrix, labels)
        self.training_seconds = time.perf_counter() - start
        self.training_rows = total_rows
        self._column = np.searchsorted(self.classes, self.model.classes_)
        return self

    def fit_frame(self, features, labels):
        """Convenience: one in-memory DataFrame and label array."""
        from pipeline.interfaces import Batch
        return self.fit_batches([Batch(0, features, pd.Series(labels))], len(features))

    @property
    def trained_classes(self):
        return tuple(int(c) for c in self.model.classes_)

    def predict_proba_global(self, features, n_jobs=1):
        """float64 [rows, len(classes)] in the global label order; zero columns for untrained classes."""
        if self.training_seconds is None:
            raise ValueError('classifier has not been fitted')
        local = forest_probability(self.model, self._features(features), n_jobs)
        out = np.zeros((len(local), len(self.classes)), dtype=np.float64)
        out[:, self._column] = local
        return out

    def predict_global(self, features, n_jobs=1):
        """(predicted label values int16, max probability float64). Ties resolve to the smallest label value, as
        sklearn's argmax over its sorted classes_ does."""
        proba = self.predict_proba_global(features, n_jobs)
        return np.asarray(self.classes, dtype=np.int16)[proba.argmax(axis=1)], proba.max(axis=1)

    def memory(self):
        """Model size: tree array bytes (node arrays + per-class value arrays) and pickled bytes."""
        trees = self.model.estimators_
        node_bytes = sum(t.tree_.__getstate__()['nodes'].nbytes for t in trees)
        value_bytes = sum(t.tree_.value.nbytes for t in trees)
        return {'trees': len(trees), 'nodes': int(sum(t.tree_.node_count for t in trees)),
                'tree_node_bytes': int(node_bytes), 'tree_value_bytes': int(value_bytes),
                'tree_array_bytes': int(node_bytes + value_bytes),
                'pickle_bytes': len(pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL)),
                'trained_classes': len(self.trained_classes), 'global_classes': len(self.classes)}

    def check_budget(self, max_model_bytes):
        """Refuse a model whose pickled size exceeds the configured budget (None = no budget)."""
        info = self.memory()
        if max_model_bytes is not None and info['pickle_bytes'] > max_model_bytes:
            raise ModelBudgetError(f'model is {info["pickle_bytes"]} bytes, budget {max_model_bytes}')
        return info
