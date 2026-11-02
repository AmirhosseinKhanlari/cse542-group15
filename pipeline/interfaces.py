"""Small contracts for components supplied by the project team."""
from dataclasses import dataclass
from typing import Protocol

import pandas as pd


@dataclass
class Batch:
    batch_id: int
    features: pd.DataFrame
    labels: pd.Series  # Evaluation only; not passed to the classifier or detector.
    metadata: pd.DataFrame | None = None


@dataclass
class DriftResult:
    detected: bool
    measurements: dict[str, float]


@dataclass
class Decision:
    action: str
    reason: str
    estimated_cost: float = 0.0


class Classifier(Protocol):
    def predict(self, features: pd.DataFrame) -> pd.Series: ...


class DriftDetector(Protocol):
    def check(self, batch_id: int, features: pd.DataFrame, predictions: pd.Series) -> DriftResult: ...


class DecisionEngine(Protocol):
    def decide(self, drift: DriftResult) -> Decision: ...
