"""Deterministic, in-memory batch replay."""
from collections.abc import Iterator

import pandas as pd

from .interfaces import Batch


def replay(features: pd.DataFrame, labels: pd.Series, batch_size: int) -> Iterator[Batch]:
    """Yield input rows in their supplied order, including the final partial batch."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if len(features) != len(labels):
        raise ValueError("features and labels must have equal lengths")
    for batch_id, start in enumerate(range(0, len(features), batch_size)):
        yield Batch(batch_id, features.iloc[start:start + batch_size].reset_index(drop=True),
                    labels.iloc[start:start + batch_size].reset_index(drop=True))
