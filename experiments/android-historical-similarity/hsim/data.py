"""Guarded loading of app groups, in the order the baseline used (file order filtered by app).

`pipeline.app_partitioning.app_batches` streams `flows_sorted.parquet` and keeps rows of the selected apps in
file order; the baseline then converts features to float32. This loader does the same, adds the row position
in the file as a stable flow ID, and refuses reserved final-test captures through `pipeline.reserve`.
"""
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import ROOT  # noqa: F401  (puts the repository on sys.path)
from pipeline.app_groups import AppGroups, package_id
from pipeline.partitioning import FEATURE_COLUMNS, LABEL_COLUMN
from pipeline.reserve import check_not_reserved


@dataclass
class Flows:
    X: np.ndarray          # float32 (n, 57), FEATURE_COLUMNS order
    y: np.ndarray          # int8 (n,)
    app: np.ndarray        # int32 (n,) index into app_ids
    flow_id: np.ndarray    # int64 (n,) row position in the parquet file
    app_ids: list          # capture IDs, sorted
    app_label: np.ndarray  # int8 per app
    app_family: list       # family per app ('' for benign)
    app_package: list      # package identity per app

    def __len__(self):
        return len(self.y)


def load_flows(data, app_ids, *, batch_size=10000):
    """Rows of `app_ids` from `data`, in file order. Raises ReservedDataError for reserved captures."""
    app_ids = sorted(set(app_ids))
    check_not_reserved(app_ids, context='android-historical-similarity load_flows')
    value_set = pa.array(app_ids, type=pa.string())
    columns = [*FEATURE_COLUMNS, LABEL_COLUMN, 'app_id', 'family']
    parts, offset = [], 0
    for raw in pq.ParquetFile(data).iter_batches(batch_size=batch_size, columns=columns, use_threads=False):
        app = pc.cast(raw.column(raw.schema.get_field_index('app_id')), pa.string())
        mask = pc.is_in(app, value_set=value_set).to_numpy(zero_copy_only=False)
        if mask.any():
            idx = np.flatnonzero(mask)
            sub = raw.filter(pa.array(mask))
            X = np.column_stack([sub.column(c).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                                 for c in FEATURE_COLUMNS])
            y = sub.column(LABEL_COLUMN).to_numpy(zero_copy_only=False).astype(np.int8)
            names = pc.cast(sub.column('app_id'), pa.string()).to_pylist()
            fam = pc.cast(sub.column('family'), pa.string()).to_pylist()
            parts.append((X, y, names, fam, offset + idx))
        offset += raw.num_rows
    if not parts:
        raise ValueError('no rows for the requested apps')
    X = np.ascontiguousarray(np.concatenate([p[0] for p in parts]))
    y = np.concatenate([p[1] for p in parts])
    names = [n for p in parts for n in p[2]]
    fams = [f for p in parts for f in p[3]]
    flow_id = np.concatenate([p[4] for p in parts]).astype(np.int64)
    code = {a: i for i, a in enumerate(app_ids)}
    app = np.fromiter((code[n] for n in names), dtype=np.int32, count=len(names))
    missing = set(app_ids) - set(names)
    if missing:
        raise ValueError(f'{len(missing)} requested apps have no rows, e.g. {sorted(missing)[0]}')
    if not np.isin(y, (0, 1)).all():
        raise ValueError('labels must be 0 or 1')
    app_label = np.full(len(app_ids), -1, dtype=np.int8)
    app_family = [''] * len(app_ids)
    for a in range(len(app_ids)):
        labels = np.unique(y[app == a])
        if len(labels) != 1:
            raise ValueError(f'app {app_ids[a]} mixes labels')
        app_label[a] = labels[0]
    first = {}
    for i, (a, f) in enumerate(zip(app, fams)):
        first.setdefault(int(a), f or '')
    for a, f in first.items():
        app_family[a] = f if app_label[a] == 1 else ''
    return Flows(X, y, app, flow_id, app_ids, app_label, app_family, [package_id(a) for a in app_ids])


def load_group(data, groups_path, name):
    groups = AppGroups.load(groups_path)
    return load_flows(data, groups.group(name)), groups
