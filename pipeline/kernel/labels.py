"""Label flow for the shared coordinator: delayed release, a partitioned label store and historical reference data.

Separation of label populations (docs/developer/coordinator.md, "Label store"):

| Population | Where it lives | Who may read it |
| --- | --- | --- |
| Ground truth for evaluation | the workload's label sidecar (`pipeline.workload.reader.EvaluationLabels`) | the post-hoc evaluator only; never the coordinator |
| Planned labels not yet released | the label source (`LabelOracle` / the replay plan) | nobody before release |
| Online-available labels | `LabelStore.available()` | updaters and monitors, from their release on |
| Retraining-eligible labels | `LabelStore.training()` = available and not validation | updaters (candidate fitting) |
| Validation labels | `LabelStore.validation()` = available and validation | gates only; disjoint from training by construction |
| Historical reference data | `HistoricalReference` (TRAIN role: base training data, REF ranks) | updaters and monitors, offline data loaded only on request |

Release semantics are those of `pipeline.update_strategies.ReplayPlan.released_after`: the labels planned at batch
`t - delay` are released at the end of batch `t`. The store refuses any release whose origin is later than that
(`LeakageError`). Features of labelled rows are either captured while their batch is processed (streaming
workloads: a pending buffer of at most `delay + 1` batches) or looked up by position (in-memory reference data).

Memory: the `memory` backend keeps released labels and their features in RAM; the `disk` backend keeps at most
`chunk_rows` rows in RAM and appends `.npy` segments to a directory. Views materialize the requested rows (an
update-time allocation proportional to the labels used, as in the existing runner).
"""
import shutil
import tempfile
from pathlib import Path

import numpy as np

from pipeline.kernel.contracts import ContractError, LeakageError, Release

FIELDS = ('rows', 'row_uid', 'y', 'validation', 'X')


def days_to_batches(days, schedule):
    """A duration in synthetic stream days as whole batches: days x the workload's mean batches per STREAM day
    (at least 1). Within-day order is synthetic, so a "day" is a share of the replay, not wall-clock time."""
    import numpy as np
    n_days = len(np.unique(np.asarray(schedule)[:, 1]))
    return max(1, int(round(float(days) * len(schedule) / n_days)))


class LabelView:
    """Materialized rows of the store, in release order."""

    def __init__(self, rows, row_uid, y, X, groups):
        self.rows, self.row_uid, self.y, self.X, self.groups = rows, row_uid, y, X, groups

    def __len__(self):
        return len(self.rows)


class LabelStore:
    def __init__(self, delay, *, partition=None, backend='memory', directory=None, chunk_rows=8192, width=None):
        if delay < 1:
            raise ContractError('delay must be at least 1 batch')
        if backend not in ('memory', 'disk'):
            raise ContractError("backend must be 'memory' or 'disk'")
        self.delay, self.partition, self.backend, self.chunk_rows = delay, partition, backend, chunk_rows
        self.width = width
        self._buffer = {name: [] for name in FIELDS}
        self._groups = []
        self._segments = []                  # disk: list of {field: path}; memory: list of {field: array}
        self._buffered = 0
        self.rows_total = 0
        self.consumed_until = 0
        self.last_release_t = -1
        self.releases = []                   # (t, origin, rows released)
        self._own_dir = None
        if backend == 'disk':
            if directory is None:
                directory = self._own_dir = Path(tempfile.mkdtemp(prefix='label-store-'))
            self.directory = Path(directory)
            self.directory.mkdir(parents=True, exist_ok=True)
        self.peak_memory_bytes = 0

    # ------------------------------------------------------------------ admission

    def admit(self, release, X):
        """Append one release (in release order). X: features of the released rows, in the same order."""
        if not isinstance(release, Release):
            raise ContractError('admit() takes a Release')
        if release.t <= self.last_release_t:
            raise LeakageError(f'release at batch {release.t} after a release at batch {self.last_release_t}')
        if release.origin > release.t - self.delay:
            raise LeakageError(f'labels of batch {release.origin} released at batch {release.t}, '
                               f'before the delay of {self.delay} batches')
        n = len(release.rows)
        if len(release.y) != n or len(release.row_uid) != n or (X is not None and len(X) != n):
            raise ContractError('release arrays have different lengths')
        self.last_release_t = release.t
        self.releases.append((release.t, release.origin, n))
        if not n:
            return
        validation = (np.asarray(self.partition(release.row_uid, release.rows), dtype=bool)
                      if self.partition is not None else np.zeros(n, bool))
        if X is not None and self.width is None:
            self.width = X.shape[1]
        for name, value in zip(FIELDS, (release.rows, release.row_uid, release.y, validation, X)):
            self._buffer[name].append(None if value is None else np.asarray(value))
        self._groups.append(None if release.groups is None else np.asarray(release.groups))
        self._buffered += n
        self.rows_total += n
        if self.backend == 'disk' and self._buffered >= self.chunk_rows:
            self._flush()
        self.peak_memory_bytes = max(self.peak_memory_bytes, self.memory_bytes())

    def _flush(self):
        if not self._buffered:
            return
        if any(g is not None and g.dtype == object for g in self._groups):
            raise ContractError('the disk backend needs numeric groups (object groups cannot be saved without pickle)')
        k = len(self._segments)
        segment = {}
        for name in FIELDS:
            parts = self._buffer[name]
            if parts[0] is None:
                segment[name] = None
                continue
            path = self.directory / f'seg-{k:06d}-{name}.npy'
            np.save(path, np.concatenate(parts), allow_pickle=False)
            segment[name] = path
        if self._groups[0] is not None:
            path = self.directory / f'seg-{k:06d}-groups.npy'
            np.save(path, np.concatenate(self._groups), allow_pickle=False)
            segment['groups'] = path
        else:
            segment['groups'] = None
        self._segments.append(segment)
        self._buffer = {name: [] for name in FIELDS}
        self._groups = []
        self._buffered = 0

    # ------------------------------------------------------------------ views

    def _column(self, name):
        parts = []
        for segment in self._segments:
            value = segment.get(name)
            parts.append(None if value is None else np.load(value, mmap_mode='r'))
        source = self._groups if name == 'groups' else self._buffer[name]
        parts += source
        parts = [p for p in parts if p is not None]
        return np.concatenate(parts) if parts else None

    def _view(self, mask=None, start=0):
        rows = self._column('rows')
        if rows is None:
            empty = np.empty(0, np.int64)
            return LabelView(empty, empty.astype(np.uint32), empty, None, None)
        columns = {name: self._column(name) for name in ('row_uid', 'y', 'X', 'groups')}
        select = np.arange(len(rows)) >= start
        if mask is not None:
            select &= mask
        pick = (lambda a: None if a is None else np.ascontiguousarray(a[select]))
        return LabelView(pick(rows), pick(columns['row_uid']), pick(columns['y']), pick(columns['X']),
                         pick(columns['groups']))

    def available(self):
        """Every label released so far (online-available), in release order."""
        return self._view()

    def training(self):
        """Released labels eligible for retraining: never a validation row."""
        val = self._column('validation')
        return self._view(None if val is None else ~val)

    def validation(self):
        """Released validation labels: never a training row."""
        val = self._column('validation')
        return self._view(None if val is None else val)

    def unconsumed(self):
        """Labels released since the last update that consumed labels (existing runner semantics)."""
        return self._view(start=self.consumed_until)

    def unconsumed_count(self):
        return self.rows_total - self.consumed_until

    def mark_consumed(self):
        self.consumed_until = self.rows_total

    # ------------------------------------------------------------------ accounting

    def memory_bytes(self):
        total = sum(a.nbytes for parts in self._buffer.values() for a in parts if a is not None)
        total += sum(g.nbytes for g in self._groups if g is not None and g.dtype != object)
        return int(total)

    def disk_bytes(self):
        return int(sum(p.stat().st_size for seg in self._segments for p in seg.values() if p is not None))

    def stats(self):
        return {'backend': self.backend, 'rows': self.rows_total, 'releases': len(self.releases),
                'consumed_until': self.consumed_until, 'memory_bytes': self.memory_bytes(),
                'peak_memory_bytes': self.peak_memory_bytes, 'disk_bytes': self.disk_bytes(),
                'segments': len(self._segments), 'chunk_rows': self.chunk_rows,
                'validation_rows': int(self._column('validation').sum()) if self.rows_total else 0}

    def digests(self):
        """SHA-256 of the available, training and validation views (rows, IDs, labels, features): equal for every
        backend holding the same labels."""
        import hashlib
        out = {}
        for name in ('available', 'training', 'validation'):
            view = getattr(self, name)()
            h = hashlib.sha256()
            for part in (view.rows, view.row_uid, view.y, view.X):
                if part is not None:
                    h.update(np.ascontiguousarray(part).tobytes())
            out[name] = h.hexdigest()
        return out

    def close(self):
        if self._own_dir is not None:
            shutil.rmtree(self._own_dir, ignore_errors=True)


class LabelFlow:
    """A label source plus the store. `capture(batch)` keeps the features of the batch's planned rows (streaming
    sources); `release(t)` moves the labels planned at t - delay into the store."""

    def __init__(self, source, store, *, lookup=None):
        self.source, self.store, self.lookup = source, store, lookup
        self.pending = {}
        self.max_pending = 0

    def capture(self, batch):
        if self.lookup is not None:
            return
        planned = self.source.planned_rows(batch.t)
        if not len(planned):
            return
        index = np.searchsorted(batch.rows, planned)
        if (index >= len(batch.rows)).any() or not np.array_equal(batch.rows[np.minimum(index, len(batch.rows) - 1)],
                                                                  planned):
            raise LeakageError(f'batch {batch.t}: planned label rows are not in the batch')
        self.pending[batch.t] = (planned, np.ascontiguousarray(batch.X[index]))
        self.max_pending = max(self.max_pending, len(self.pending))

    def release(self, t):
        release = self.source.release(t)
        if self.lookup is not None:
            X = self.lookup(release.rows) if len(release.rows) else None
        else:
            stored = self.pending.pop(release.origin, None)
            if stored is None:
                if len(release.rows):
                    raise LeakageError(f'labels of batch {release.origin} were released without captured features')
                X = None
            else:
                order = np.searchsorted(stored[0], release.rows)
                if not np.array_equal(stored[0][order], release.rows):
                    raise LeakageError(f'release at {t} does not match the rows planned at batch {release.origin}')
                X = stored[1][order]
            for origin in [o for o in self.pending if o < t - self.store.delay]:
                del self.pending[origin]                # planned rows of batches whose release time has passed
        self.store.admit(release, X)
        return release

    def pending_bytes(self):
        return int(sum(rows.nbytes + X.nbytes for rows, X in self.pending.values()))


class HistoricalReference:
    """Offline reference data (base training data, REF ranks). Nothing is loaded until a method is called."""

    def __init__(self, loader):
        self._loader, self._cache = loader, {}

    @classmethod
    def from_arrays(cls, X, y):
        return cls(lambda kind: (X, y) if kind == 'base' else (_ for _ in ()).throw(ContractError(kind)))

    @classmethod
    def from_workload(cls, workload, columns, task, *, base_rows=None):
        def load(kind):
            if kind == 'base':
                _, X, y = workload.offline_role('TRAIN', columns, task, max_rank=base_rows)
                return X, y
            if kind == 'reference':
                _, X, _ = workload.offline_role('TRAIN', columns, task,
                                                max_rank=workload.manifest['roles']['TRAIN']['subroles']['REF']['rows'])
                return X
            raise ContractError(kind)
        return cls(load)

    def base(self):
        if 'base' not in self._cache:
            self._cache['base'] = self._loader('base')
        return self._cache['base']

    def reference(self):
        if 'reference' not in self._cache:
            self._cache['reference'] = self._loader('reference')
        return self._cache['reference']

    def release(self, kind):
        """Drop a loaded array (bounded steady-state memory between updates; it is reloaded on the next call)."""
        self._cache.pop(kind, None)

    def loaded(self):
        return sorted(self._cache)
