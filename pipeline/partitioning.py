"""Load cleaned flow CSVs and partition them in global timestamp order."""
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .interfaces import Batch
from .reserve import check_not_reserved

# Explicit allowlist avoids accidentally feeding labels or new metadata to a model.
FEATURE_COLUMNS = (
    'Protocol',
    'Flow Duration',
    'Total Fwd Packets',
    'Total Backward Packets',
    'Total Length of Fwd Packets',
    'Total Length of Bwd Packets',
    'Fwd Packet Length Max',
    'Fwd Packet Length Min',
    'Fwd Packet Length Mean',
    'Fwd Packet Length Std',
    'Bwd Packet Length Max',
    'Bwd Packet Length Min',
    'Bwd Packet Length Mean',
    'Bwd Packet Length Std',
    'Flow Bytes/s',
    'Flow Packets/s',
    'Flow IAT Mean',
    'Flow IAT Std',
    'Flow IAT Max',
    'Flow IAT Min',
    'Fwd IAT Total',
    'Fwd IAT Mean',
    'Fwd IAT Std',
    'Fwd IAT Max',
    'Fwd IAT Min',
    'Bwd IAT Total',
    'Bwd IAT Mean',
    'Bwd IAT Std',
    'Bwd IAT Max',
    'Bwd IAT Min',
    'Fwd Header Length',
    'Bwd Header Length',
    'Fwd Packets/s',
    'Bwd Packets/s',
    'Min Packet Length',
    'Max Packet Length',
    'Packet Length Mean',
    'Packet Length Std',
    'FIN Flag Count',
    'SYN Flag Count',
    'PSH Flag Count',
    'ACK Flag Count',
    'URG Flag Count',
    'Down/Up Ratio',
    'Average Packet Size',
    'Init_Win_bytes_forward',
    'Init_Win_bytes_backward',
    'act_data_pkt_fwd',
    'min_seg_size_forward',
    'Active Mean',
    'Active Std',
    'Active Max',
    'Active Min',
    'Idle Mean',
    'Idle Std',
    'Idle Max',
    'Idle Min',
)
METADATA_COLUMNS = ("timestamp", "app_id", "category", "family", "benign_set", "is_routine")
LABEL_COLUMN = "y"


def _as_batch(rows: pd.DataFrame, batch_id: int) -> Batch:
    return Batch(batch_id, rows.loc[:, FEATURE_COLUMNS].reset_index(drop=True),
                 rows[LABEL_COLUMN].reset_index(drop=True),
                 rows.loc[:, METADATA_COLUMNS].reset_index(drop=True))


@dataclass
class TimePartitions:
    """Sorted flows and their row-count split; batches are materialized on iteration."""
    _flows: pd.DataFrame
    train_count: int

    @property
    def training(self) -> Batch:
        return _as_batch(self._flows.iloc[:self.train_count], -1)

    def replay_batches(self, batch_size: int) -> Iterator[Batch]:
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        for batch_id, start in enumerate(range(self.train_count, len(self._flows), batch_size)):
            yield _as_batch(self._flows.iloc[start:start + batch_size], batch_id)


def load_timestamp_partitions(csv_path: str | Path, *, allow_reserved: bool = False) -> TimePartitions:
    """Read a cleaned CSV, validate it, and reserve floor(30% of rows) for training.

    Equal timestamps retain CSV row order, including at the train/replay boundary.
    All rows are loaded and sorted in memory; only batch creation is lazy.
    Raises `ReservedDataError` if the CSV contains reserved final-test captures,
    unless `allow_reserved` (see `pipeline.reserve`).
    """
    flows = pd.read_csv(csv_path)
    required = set(FEATURE_COLUMNS) | set(METADATA_COLUMNS) | {LABEL_COLUMN}
    missing = required - set(flows.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    check_not_reserved(set(flows["app_id"].astype(str)), allow=allow_reserved,
                       context="load_timestamp_partitions (legacy CSV)")
    # Ignore unrecognized columns rather than risk incorporating metadata as features.
    flows = flows.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN, *METADATA_COLUMNS]].copy()
    flows["timestamp"] = pd.to_datetime(flows["timestamp"], errors="raise")
    if flows["timestamp"].isna().any():
        raise ValueError("timestamp must not be missing")
    for column in FEATURE_COLUMNS:
        flows[column] = pd.to_numeric(flows[column], errors="raise")
    if not np.isfinite(flows.loc[:, FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("features must be finite numeric values")
    flows[LABEL_COLUMN] = pd.to_numeric(flows[LABEL_COLUMN], errors="raise")
    if not flows[LABEL_COLUMN].isin([0, 1]).all():
        raise ValueError("y must contain only 0 (benign) or 1 (adware)")
    flows = flows.sort_values("timestamp", kind="stable").reset_index(drop=True)
    return TimePartitions(flows, len(flows) * 3 // 10)
