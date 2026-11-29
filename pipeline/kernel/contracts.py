"""Component contracts of the shared coordinator (docs/developer/coordinator.md).

The coordinator only orders calls and records what happened; every algorithm lives behind one of these interfaces.
A disabled component is `None`: it is never constructed, imported, called or allocated, and no other component is
substituted for it.

| Slot | Interface (duck-typed) | M2 implementations |
| --- | --- | --- |
| source | `__iter__ -> Batch`, `__len__` | `WorkloadSource` (CESNET, any ingestion strategy), `ReplayPlanSource` (Android reference) |
| model | `predict(batch) -> Output`, `state() -> dict`, `version_info() -> dict` | `FrozenForest` (CESNET), `StrategyModel` (Android reference) |
| sink | `write(batch, output)`, `close()` | `PredictionFiles` (CESNET), `MemorySink` |
| labels | `LabelFlow` = label source + `LabelStore` | `WorkloadLabelSource`, `ReplayPlanLabelSource` |
| monitor | `start(model)`, `observe(batch, output, context) -> signals or None`, `model_changed(model)` | `DetectorMonitorAdapter` (Android reference); CESNET monitor is M3 |
| policy | `name`, `opportunity(t, signals) -> bool`, `done(t, performed)` | existing `ScheduledPolicy`, `AlarmPolicy` unchanged |
| updater | `update(context) -> info dict` (see `UpdateContext`) | `StrategyUpdater` (Android reference); CESNET retraining is M4 |
| retrieval | `pipeline.kernel.retrieval.RetrievalBackend` | none (integration boundary only) |
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Batch:
    t: int
    segment: str                 # day (CESNET) or replay phase (Android)
    rows: np.ndarray             # positions in the source's row space (stream offsets or plan row indices)
    row_uid: np.ndarray          # dataset row identities (CESNET ID; Android: the positions)
    X: np.ndarray                # float32 [rows, features]


@dataclass(frozen=True)
class Output:
    prediction: np.ndarray       # hard prediction per row (class value, or bool for a binary detector)
    score: np.ndarray            # one score per row (max class probability, or P(positive))
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Release:
    """Labels that become available at the end of batch `t` (planned at batch `origin`)."""
    t: int
    origin: int
    rows: np.ndarray
    row_uid: np.ndarray
    y: np.ndarray
    groups: np.ndarray | None = None


@dataclass
class UpdateContext:
    """What an updater may see at an opportunity: released labels only, through the label store's views."""
    t: int
    store: object                # LabelStore
    history: object | None       # HistoricalReference (base training data), or None
    model: object                # the model adapter (updaters change it in place)


class ContractError(ValueError):
    pass


class LeakageError(RuntimeError):
    """A label would become visible earlier than its release, or cross a partition boundary."""
