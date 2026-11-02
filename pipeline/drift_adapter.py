"""Adapt the teammate's calibrated label-free drift signals to the pipeline."""
from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

from drift_detection.drift_psi import (
    ID_COLS,
    META_COLS,
    Thresholds,
    WindowStats,
    alarms,
    score_window,
)

from .interfaces import DriftResult


_RESERVED_COLUMNS = ID_COLS | META_COLS


def _validate_features(reference: Mapping, features: pd.DataFrame) -> None:
    """Reject identity and labels before invoking any detector callback."""
    if not isinstance(features, pd.DataFrame) or not features.columns.is_unique:
        raise ValueError("features must be a DataFrame with unique column names")
    forbidden = _RESERVED_COLUMNS.intersection(features.columns) | _RESERVED_COLUMNS.intersection(reference)
    if forbidden:
        raise ValueError(f"identity, label and metadata columns are not features: {sorted(forbidden)}")
    missing = set(reference) - set(features.columns)
    if missing:
        raise ValueError(f"missing reference features: {sorted(missing)}")


def measure_window(
    reference: Mapping,
    features: pd.DataFrame,
    predictions,
    probabilities,
    confidence: float = 0.8,
) -> WindowStats:
    """Build upstream WindowStats without labels; F1 and recall are evaluation-only."""
    if not 0 < confidence <= 1:
        raise ValueError("confidence must be in (0, 1]")
    if not reference or len(features) == 0:
        raise ValueError("reference and window must be nonempty")
    _validate_features(reference, features)
    preds = np.asarray(predictions)
    probs = np.asarray(probabilities, dtype=float)
    if (
        preds.ndim != 1
        or probs.ndim != 1
        or len(preds) != len(features)
        or len(probs) != len(features)
    ):
        raise ValueError("predictions and probabilities must contain one value per flow")
    if not np.isin(preds, [0, 1]).all():
        raise ValueError("predictions must be 0 or 1")
    if not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
        raise ValueError("adware probabilities must be finite and between 0 and 1")
    psi = score_window(reference, features).to_numpy()
    if not np.isfinite(psi).all():
        raise ValueError("each reference feature must have a finite PSI score")
    return WindowStats(
        psi,
        float(np.mean(preds)),
        float(np.mean(np.maximum(probs, 1 - probs) < confidence)),
        float("nan"),
        float("nan"),
        len(features),
    )


class CalibratedDriftAdapter:
    """Use externally fitted reference/thresholds and classifier probabilities."""

    def __init__(
        self,
        reference: Mapping,
        thresholds: Thresholds,
        probability_fn: Callable,
        *,
        confidence: float = 0.8,
        retain_history: bool = True,
    ):
        if not reference or list(reference) != list(thresholds.psi_feat):
            raise ValueError("reference and calibrated PSI thresholds must have matching feature order")
        if _RESERVED_COLUMNS.intersection(reference):
            raise ValueError("reference must not contain identity, label or metadata columns")
        if not 0 < confidence <= 1 or not callable(probability_fn):
            raise ValueError("valid confidence and probability function required")
        self.reference = reference
        self.thresholds = thresholds
        self.probability_fn = probability_fn
        self.confidence = confidence
        self.retain_history = retain_history
        self.history: list[dict] = []

    def check(self, batch_id: int, features: pd.DataFrame, predictions: pd.Series) -> DriftResult:
        _validate_features(self.reference, features)
        stats = measure_window(
            self.reference, features, predictions,
            self.probability_fn(features), self.confidence,
        )
        fired = alarms(stats, self.thresholds)
        measures = {
            "psi_mean": float(np.mean(stats.psi)),
            "flag_rate": stats.flag_rate,
            "uncertain_rate": stats.uncertain,
            "psi_exceed_count": float(fired["k"]),
            "alarm_psi": float(fired["psi"]),
            "alarm_flag": float(fired["flag"]),
            "alarm_uncertain": float(fired["uncertain"]),
        }
        measures.update(
            {f"psi:{name}": float(value) for name, value in zip(self.reference, stats.psi)}
        )
        if self.retain_history:
            self.history.append({"batch_id": batch_id, "detected": bool(fired["any"]), **measures})
        return DriftResult(bool(fired["any"]), measures)
