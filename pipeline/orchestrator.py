"""Connect replay and components; decisions are recorded, not executed yet."""
from collections.abc import Iterable

import pandas as pd

from .interfaces import Batch, Classifier, DecisionEngine, DriftDetector


def run(batches: Iterable[Batch], classifier: Classifier, detector: DriftDetector,
        decision_engine: DecisionEngine) -> pd.DataFrame:
    records = []
    for batch in batches:
        if len(batch.features) != len(batch.labels):
            raise ValueError("batch features and labels must have equal lengths")
        if batch.metadata is not None and len(batch.metadata) != len(batch.features):
            raise ValueError("batch metadata and features must have equal lengths")
        predictions = classifier.predict(batch.features)
        if len(predictions) != len(batch.labels):
            raise ValueError("classifier must return one prediction per row")
        predictions = predictions.reset_index(drop=True)
        drift = detector.check(batch.batch_id, batch.features, predictions)
        decision = decision_engine.decide(drift)
        records.append({"batch_id": batch.batch_id, "flows": len(batch.labels),
                        "accuracy": float((predictions == batch.labels.reset_index(drop=True)).mean()),
                        "drift_detected": drift.detected, "flag_rate": drift.measurements.get("flag_rate"),
                        "action": decision.action, "reason": decision.reason,
                        "estimated_cost": decision.estimated_cost})
    return pd.DataFrame(records, columns=["batch_id", "flows", "accuracy", "drift_detected",
                                          "flag_rate", "action", "reason", "estimated_cost"])
