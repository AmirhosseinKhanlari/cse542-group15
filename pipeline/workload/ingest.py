"""Online ingestion strategies over one common batch interface.

Every strategy yields the same `StreamBatch` sequence (t, day, offset, row_uid, float32 features in the requested
column order) for a workload, so experiments can attribute cost to *where features come from* and *when they are
loaded* without changing any downstream result:

| strategy              | features come from                         | loading                                   |
| --------------------- | ------------------------------------------ | ----------------------------------------- |
| `materialized_stream` | the workload's Parquet shards (offline)    | one row group (= batch) per step          |
| `materialized_memory` | the workload's Parquet shards (offline)    | whole STREAM preloaded before replay      |
| `raw_stream`          | the raw source (HDF5), projected online    | point reads of each batch's rows per step |
| `raw_memory`          | the raw source (HDF5), projected online    | whole STREAM read and projected first     |

Raw strategies use only the workload's key arrays (`stream/source_position.npy`, `stream/row_uid.npy`) and schedule,
never labels; they check every row's ID against the workload. Projection is the unchanged
`cesnet_tls22_prepare.project`, so values are identical to the materialized shards (tests/test_workload_ingest.py).
Preloading is part of the load phase (P5), streaming reads are part of the per-batch `read` span.
"""
import time

import numpy as np

from experiments import cesnet_tls22_prepare as prep
from pipeline.workload.reader import StreamBatch, StreamReader, WorkloadError
from pipeline.workload.source import open_source

STRATEGIES = ('materialized_stream', 'materialized_memory', 'raw_stream', 'raw_memory')


class _Batches:
    """Common wrapper: iterate batches and count what was read."""

    def __init__(self, workload, columns, max_batches):
        self.workload, self.columns = workload, list(columns)
        n = len(workload.schedule)
        self.batches = n if max_batches is None else min(n, max_batches)
        self.stats = {'rows': 0, 'batches': 0, 'preload_seconds': 0.0}

    def __len__(self):
        return self.batches


class _Materialized(_Batches):
    def __init__(self, workload, columns, max_batches, preload):
        super().__init__(workload, columns, max_batches)
        self.reader = StreamReader(workload, columns, max_batches=max_batches)
        files = {d: workload.path / 'features' / 'STREAM' / f'{d}.parquet' for d in workload.days('STREAM')}
        days = workload.days('STREAM')
        self.stats['bytes_read'] = int(sum(
            self.reader._files[days[d]].metadata.row_group(int(g)).total_byte_size
            for _, d, g, _, _ in workload.schedule[:self.batches]))
        self.stats['bytes_read_note'] = 'uncompressed column-chunk bytes of the row groups read (Parquet metadata)'
        self.stats['artifact_bytes'] = int(sum(f.stat().st_size for f in files.values()))
        self._cached = None
        if preload:
            t = time.perf_counter()
            self._cached = list(self.reader)
            self.stats['preload_seconds'] = time.perf_counter() - t
            self.stats['preloaded_bytes'] = int(sum(b.X.nbytes + b.row_uid.nbytes for b in self._cached))

    def __iter__(self):
        for batch in (self._cached if self._cached is not None else self.reader):
            self.stats['rows'] += len(batch.row_uid)
            self.stats['batches'] += 1
            yield batch


class _Raw(_Batches):
    def __init__(self, workload, columns, max_batches, preload, source):
        super().__init__(workload, columns, max_batches)
        if source is None:
            raise WorkloadError('raw ingestion needs the raw source (workload.source)')
        expected = workload.manifest['source']['sha256']
        self.source = open_source(source, expected)                    # refuses a different file
        self.positions = np.load(workload.path / 'stream' / 'source_position.npy')
        self.row_uid = np.load(workload.path / 'stream' / 'row_uid.npy')
        names = [n for n, *_ in prep.feature_columns()]
        unknown = set(self.columns) - set(names)
        if unknown:
            raise WorkloadError(f'columns not in the raw projection: {sorted(unknown)}')
        self.stats['bytes_read'] = None
        self.stats['bytes_read_note'] = 'HDF5 chunk bytes are not attributed per read; see decoded_record_bytes'
        self.stats['decoded_record_bytes'] = 0
        self._cached = None
        if preload:
            t = time.perf_counter()
            self._cached = list(self._generate())
            self.stats['preload_seconds'] = time.perf_counter() - t
            self.stats['preloaded_bytes'] = int(sum(b.X.nbytes + b.row_uid.nbytes for b in self._cached))

    def _generate(self):
        days = self.workload.days('STREAM')
        for t, d, _, rows, offset in self.workload.schedule[:self.batches]:
            pos = self.positions[offset:offset + rows]
            rec = self.source.read_rows(days[d], pos)
            self.stats['decoded_record_bytes'] += int(rec.nbytes)
            if not np.array_equal(rec['ID'].astype(np.uint32), self.row_uid[offset:offset + rows]):
                raise WorkloadError(f'batch {t}: raw source rows do not match the workload row IDs')
            feats = prep.project(rec)
            X = np.column_stack([feats[c].astype(np.float32, copy=False) for c in self.columns]) if rows else \
                np.empty((0, len(self.columns)), np.float32)
            yield StreamBatch(int(t), days[d], int(offset), rec['ID'].astype(np.uint32), X)

    def __iter__(self):
        for batch in (self._cached if self._cached is not None else self._generate()):
            self.stats['rows'] += len(batch.row_uid)
            self.stats['batches'] += 1
            yield batch

    def close(self):
        self.source.close()


def open_stream(workload, columns, strategy='materialized_stream', *, source=None, max_batches=None):
    """A batch iterable with `.stats`; `len()` is the number of batches it will yield."""
    if strategy not in STRATEGIES:
        raise WorkloadError(f'ingestion strategy must be one of {STRATEGIES}')
    if strategy.startswith('materialized'):
        return _Materialized(workload, columns, max_batches, preload=strategy.endswith('memory'))
    return _Raw(workload, columns, max_batches, preload=strategy.endswith('memory'), source=source)
