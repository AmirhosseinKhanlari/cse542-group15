"""Local Random Forest classifier, independent of data storage and replay."""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


class BaselineClassifier:
    """Fit on labeled batches; reject non-finite values and align features by name."""

    def __init__(self, *, random_state=42, n_estimators=100, n_jobs=1):
        self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state,
                                            n_jobs=n_jobs)
        self.feature_names = None
        self.training_seconds = None
        self.training_rows = None

    def _features(self, features):
        if not isinstance(features, pd.DataFrame) or not features.columns.is_unique:
            raise ValueError('features must be a DataFrame with unique column names')
        if not all(isinstance(c, str) for c in features.columns):
            raise ValueError('feature names must be strings')
        if self.feature_names is None:
            if len(features.columns) == 0:
                raise ValueError('at least one feature is required')
            self.feature_names = tuple(features.columns)
        missing = set(self.feature_names) - set(features.columns)
        extra = set(features.columns) - set(self.feature_names)
        if missing or extra:
            raise ValueError(f'feature schema mismatch; missing={sorted(missing)}, extra={sorted(extra)}')
        try:
            values = features.loc[:, list(self.feature_names)].to_numpy(dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('features must be finite numeric values') from exc
        if not np.isfinite(values).all():
            raise ValueError('features must be finite numeric values')
        return values

    def fit_batches(self, batches, total_rows):
        """Fit once from an iterable of Batch objects, allocating one training matrix."""
        if not isinstance(total_rows, int) or isinstance(total_rows, bool) or total_rows <= 0:
            raise ValueError('total_rows must be a positive integer')
        if self.training_seconds is not None:
            raise ValueError('classifier is already fitted')
        matrix = None
        labels = np.empty(total_rows, dtype=np.int8)
        offset = 0
        for batch in batches:
            values = self._features(batch.features)
            count = len(values)
            if len(batch.labels) != count or offset + count > total_rows:
                raise ValueError('training batches do not match total_rows or label counts')
            y = pd.Series(batch.labels)
            if not y.isin([0, 1]).all():
                raise ValueError('labels must be 0 (benign) or 1 (adware)')
            if matrix is None:
                matrix = np.empty((total_rows, values.shape[1]), dtype=np.float32)
            matrix[offset:offset + count] = values
            labels[offset:offset + count] = y.to_numpy(dtype=np.int8)
            offset += count
        if offset != total_rows or matrix is None:
            raise ValueError('training batches do not match total_rows')
        if len(np.unique(labels)) != 2:
            raise ValueError('training partition must contain both benign and adware labels')
        start = time.perf_counter()
        self.model.fit(matrix, labels)
        self.training_seconds = time.perf_counter() - start
        self.training_rows = total_rows
        return self

    def predict(self, features):
        if self.training_seconds is None:
            raise ValueError('classifier has not been fitted')
        return pd.Series(self.model.predict(self._features(features)), index=features.index)

    def predict_adware_probability(self, features):
        """Return P(y=1) using the same feature validation as predict."""
        if self.training_seconds is None:
            raise ValueError('classifier has not been fitted')
        classes = list(self.model.classes_)
        if 1 not in classes:
            raise ValueError('classifier has no adware class')
        return pd.Series(self.model.predict_proba(self._features(features))[:, classes.index(1)],
                         index=features.index)

    def save(self, path):
        if self.training_seconds is None:
            raise ValueError('classifier has not been fitted')
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        model = joblib.load(path)
        if not isinstance(model, cls) or model.training_seconds is None:
            raise ValueError('file does not contain a fitted baseline classifier')
        return model


class ThresholdClassifier:
    """Apply a fixed probability threshold without changing the fitted model."""

    def __init__(self, classifier, threshold=0.2):
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('threshold must be finite and between 0 and 1')
        self.classifier = classifier
        self.threshold = float(threshold)

    def predict_adware_probability(self, features):
        return self.classifier.predict_adware_probability(features)

    def predict(self, features):
        return (self.predict_adware_probability(features) > self.threshold).astype(int)
