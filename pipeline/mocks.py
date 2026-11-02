"""Predictable stand-ins for exercising integration, not real algorithms."""
import pandas as pd

from .interfaces import Decision, DriftResult


class MockClassifier:
    def predict(self, features: pd.DataFrame) -> pd.Series:
        return (features["signal"] >= 0.5).astype(int).reset_index(drop=True)


class MockDriftDetector:
    def __init__(self, trigger_batch: int):
        self.trigger_batch = trigger_batch

    def check(self, batch_id: int, features: pd.DataFrame, predictions: pd.Series) -> DriftResult:
        return DriftResult(batch_id >= self.trigger_batch, {"flag_rate": float(predictions.mean())})


class MockDecisionEngine:
    def decide(self, drift: DriftResult) -> Decision:
        if drift.detected:
            return Decision("incremental_update", "Mock drift signal", 1.0)
        return Decision("keep", "No mock drift signal")
