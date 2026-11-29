"""Consumers of a workload, separated by what they may see.

- `Workload`: opens and (by default) verifies a workload; offline role access *with* labels (training, calibration).
- `StreamReader`: online replay, one batch per Parquet row group, **features only**. It never opens `labels/`, so the
  online path cannot see a label by construction (tests run it with the label directory removed).
- `LabelOracle`: coordinator-only delayed label release, implemented with the existing
  `pipeline.update_strategies.ReplayPlan` so release semantics equal the Android adaptive runner's.
- `EvaluationLabels`: post-hoc evaluation access to STREAM labels and their eligible / eval-only split.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from pipeline.update_strategies import ReplayPlan
from pipeline.workload import manifest as mf
from pipeline.workload.generate import FORBIDDEN_FEATURES, KEY
from pipeline.workload.spec import TASKS


class WorkloadError(ValueError):
    pass


@dataclass(frozen=True)
class StreamBatch:
    t: int
    day: str
    offset: int                 # position of the batch's first row in the whole stream
    row_uid: np.ndarray         # uint32
    X: np.ndarray               # float32 [rows, features], columns in the requested order


def _matrix(table, columns):
    return np.column_stack([table[c].to_numpy().astype(np.float32, copy=False) for c in columns]) \
        if table.num_rows else np.empty((0, len(columns)), np.float32)


class Workload:
    def __init__(self, path, *, verify=True):
        self.path = Path(path)
        self.manifest = mf.verify(self.path) if verify else mf.load(self.path)
        self.schema = json.loads((self.path / 'schema.json').read_text())
        if self.schema['schema_id'] != self.manifest['schema']['schema_id']:
            raise WorkloadError('schema.json does not match the manifest schema_id')
        self.spec = self.manifest['spec']
        self.schedule = np.load(self.path / 'stream' / 'schedule.npy')

    @property
    def workload_id(self):
        return self.manifest['workload_id']

    @property
    def schema_id(self):
        return self.schema['schema_id']

    def feature_columns(self, feature_set):
        if feature_set not in self.schema['feature_sets']:
            raise WorkloadError(f'unknown feature set {feature_set!r}')
        columns = list(self.schema['feature_sets'][feature_set])
        if FORBIDDEN_FEATURES & set(columns):
            raise WorkloadError('feature set contains a label, key or metadata column')
        return columns

    def label_space(self, task):
        if task not in TASKS:
            raise WorkloadError(f'task must be one of {TASKS}')
        return list(self.schema['label_space'][task])

    def days(self, role):
        return list(self.spec['roles'][role]['days'])

    def offline_role(self, role, columns, task, *, max_rank=None, where=None):
        """Labeled offline access (training / calibration). Returns (row_uid, X float32, y int16), concatenated
        in day then replay order, keeping rows with rank < max_rank and, optionally, a sidecar boolean column
        `where` = (name, value)."""
        uids, xs, ys = [], [], []
        for day in self.days(role):
            feats = pq.ParquetFile(self.path / 'features' / role / f'{day}.parquet')
            labs = pq.ParquetFile(self.path / 'labels' / role / f'{day}.parquet')
            for g in range(feats.num_row_groups):
                lab = labs.read_row_group(g)
                keep = np.ones(lab.num_rows, bool)
                if max_rank is not None:
                    keep &= lab['rank'].to_numpy() < max_rank
                if where is not None:
                    keep &= lab[where[0]].to_numpy() == where[1]
                if not keep.any():
                    continue
                table = feats.read_row_group(g, columns=[KEY] + columns)
                if not np.array_equal(table[KEY].to_numpy(), lab['row_uid'].to_numpy()):
                    raise WorkloadError(f'{role} {day} row group {g}: features and labels are not aligned')
                uids.append(table[KEY].to_numpy()[keep])
                xs.append(_matrix(table, columns)[keep])
                ys.append(lab[task].to_numpy()[keep])
        if not uids:
            return np.empty(0, np.uint32), np.empty((0, len(columns)), np.float32), np.empty(0, np.int16)
        return np.concatenate(uids), np.concatenate(xs), np.concatenate(ys)


class StreamReader:
    """Replay the STREAM in schedule order. Opens only `features/STREAM/*.parquet` and `stream/schedule.npy`."""

    def __init__(self, workload, columns, *, max_batches=None):
        self.workload, self.columns = workload, list(columns)
        self.max_batches = max_batches
        if FORBIDDEN_FEATURES & set(self.columns):
            raise WorkloadError('requested columns include a label, key or metadata column')
        self._files = {}
        for day in workload.days('STREAM'):
            pf = pq.ParquetFile(workload.path / 'features' / 'STREAM' / f'{day}.parquet')
            names = pf.schema_arrow.names
            if names[0] != KEY or FORBIDDEN_FEATURES & set(names):
                raise WorkloadError(f'STREAM {day}: feature shard has forbidden columns')
            self._files[day] = pf

    def __len__(self):
        n = len(self.workload.schedule)
        return n if self.max_batches is None else min(n, self.max_batches)

    def __iter__(self):
        days = self.workload.days('STREAM')
        for t, day_index, group, rows, offset in self.workload.schedule[:len(self)]:
            day = days[day_index]
            table = self._files[day].read_row_group(int(group), columns=[KEY] + self.columns, use_threads=False)
            if table.num_rows != rows:
                raise WorkloadError(f'batch {t}: {table.num_rows} rows, schedule says {rows}')
            yield StreamBatch(int(t), day, int(offset), table[KEY].to_numpy(), _matrix(table, self.columns))


def _stream_labels(workload, columns):
    parts = [pq.read_table(workload.path / 'labels' / 'STREAM' / f'{d}.parquet', columns=columns)
             for d in workload.days('STREAM')]
    return {c: np.concatenate([p[c].to_numpy() for p in parts]) for c in columns}


class LabelOracle:
    """Delayed label release for the coordinator. `release(t)` returns the labels that become available at the end
    of batch t: those planned for batch t - delay (ReplayPlan semantics)."""

    def __init__(self, workload, task, delay=None):
        """`delay` overrides the workload's `labels.delay_batches` (M5: `labels.delay_days` converted per workload);
        which rows are labelled (the plan) never changes."""
        self.task = task
        stream = workload.path / 'stream'
        plan_batch = np.load(stream / 'label_plan_batch.npy')
        self.positions = np.load(stream / 'label_plan_position.npy')
        plan_uid = np.load(stream / 'label_plan_row_uid.npy')
        labels = _stream_labels(workload, ['row_uid', task, 'eligible'])
        if not np.array_equal(labels['row_uid'][self.positions], plan_uid):
            raise WorkloadError('label plan does not match the STREAM order')
        if not labels['eligible'][self.positions].all():
            raise WorkloadError('label plan contains an evaluation-only row')
        self._uid, self._y = labels['row_uid'][self.positions], labels[task][self.positions]
        del labels
        schedule = workload.schedule
        index = {}
        for i, b in enumerate(plan_batch):
            index.setdefault(int(b), []).append(i)
        days = workload.days('STREAM')
        self.plan = ReplayPlan(
            batches=[np.arange(o, o + r, dtype=np.int64) for _, _, _, r, o in schedule],
            phases=[days[d] for d in schedule[:, 1]],
            labelled=[np.array(index.get(t, []), dtype=np.int64) for t in range(len(schedule))],   # plan indices
            delay=workload.spec['labels']['delay_batches'] if delay is None else int(delay))

    def release(self, t):
        """(stream positions, row_uid, y) released after batch t."""
        idx = self.plan.released_after(t)
        return self.positions[idx], self._uid[idx], self._y[idx]


class EvaluationLabels:
    """Post-hoc evaluation: STREAM labels in stream order with the eligible flag, and per-row day index."""

    def __init__(self, workload, task):
        labels = _stream_labels(workload, ['row_uid', task, 'eligible'])
        self.row_uid, self.y, self.eligible = labels['row_uid'], labels[task], labels['eligible']
        days = workload.days('STREAM')
        self.day = np.repeat(np.array(days, dtype=object)[workload.schedule[:, 1]], workload.schedule[:, 3])
        self.days = days
