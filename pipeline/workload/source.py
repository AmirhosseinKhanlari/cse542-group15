"""Raw-record sources for the workload generator.

A `DaySource` exposes day tables of structured records with the CESNET-TLS22 HDF5 dtype. Reads are bounded row
ranges; nothing loads a whole table. The generator only depends on this interface, so tests can use an in-memory
source and a future source (another dataset variant) can be added without touching the generator.

Projection and day-table discovery reuse `experiments.cesnet_tls22_prepare` unchanged, so workload feature values are
byte-identical to the M2 staged samples (checked by tests/test_workload_generator.py).
"""
import hashlib
from pathlib import Path

import numpy as np

from experiments import cesnet_tls22_prepare as prep
from pipeline.provenance import file_sha256


class DaySource:
    """Interface. `days()` -> [(day name, rows)] in chronological order; `read(day, start, stop, field=None)`."""

    def describe(self):
        raise NotImplementedError

    def days(self):
        raise NotImplementedError

    def read(self, day, start, stop, field=None):
        raise NotImplementedError

    def read_rows(self, day, positions):
        """Records at arbitrary row positions of one day, returned in the given order (generic fallback: one bounded
        range read spanning them; sources override with a point read)."""
        positions = np.asarray(positions, dtype=np.int64)
        if not len(positions):
            return self.read(day, 0, 0)
        lo, hi = int(positions.min()), int(positions.max()) + 1
        return self.read(day, lo, hi)[positions - lo]

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class HDF5DaySource(DaySource):
    """The official datazoo HDF5 file (`/flows/DYYYYMMDD` tables). Requires PyTables.

    Bounded memory: PyTables keeps per-table chunk caches and I/O buffers until the file is closed (measured about
    390 MiB after scanning the label columns of all 14 XS tables with one open handle). Both generator passes read
    day tables sequentially, so the file is reopened per day and only the current day's table is open. Day-table
    discovery and blosc threading reuse `cesnet_tls22_prepare._open` / `_day_tables` unchanged.
    """

    def __init__(self, path, expected_sha256=None):
        self.path = Path(path)
        self.sha256 = file_sha256(self.path)
        if expected_sha256 is not None and self.sha256 != expected_sha256:
            raise ValueError(f'source SHA-256 {self.sha256} != expected {expected_sha256}')
        h5 = prep._open(self.path)
        try:
            self._days = [(t._v_pathname.rsplit('/', 1)[1], int(t.nrows)) for t in prep._day_tables(h5)]
            self._paths = {t._v_pathname.rsplit('/', 1)[1]: t._v_pathname for t in prep._day_tables(h5)}
        finally:
            h5.close()
        self._h5, self._day, self._table = None, None, None
        self.reopens = 0

    def describe(self):
        return {'kind': 'hdf5', 'file': self.path.name, 'bytes': self.path.stat().st_size, 'sha256': self.sha256}

    def days(self):
        return sorted(self._days)

    def _get(self, day):
        if day != self._day:
            self.close()
            self._h5 = prep._open(self.path)
            self._table = self._h5.get_node(self._paths[day])
            self._day = day
            self.reopens += 1
        return self._table

    def read(self, day, start, stop, field=None):
        table = self._get(day)
        return table.read(start, stop, field=field) if field else table.read(start, stop)

    def read_rows(self, day, positions):
        positions = np.asarray(positions, dtype=np.int64)
        order = np.argsort(positions, kind='stable')
        rec = self._get(day).read_coordinates(positions[order])       # sorted point read (HDF5 chunks of 50 rows)
        out = np.empty_like(rec)
        out[order] = rec
        return out

    def close(self):
        if self._h5 is not None:
            self._h5.close()
        self._h5, self._day, self._table = None, None, None


class ArrayDaySource(DaySource):
    """In-memory day tables: {day: structured array}. For tests and small fixtures."""

    def __init__(self, tables):
        self._tables = {day: np.asarray(rec) for day, rec in sorted(tables.items())}
        digest = hashlib.sha256()
        for day, rec in self._tables.items():
            digest.update(day.encode())
            digest.update(np.ascontiguousarray(rec).tobytes())
        self.sha256 = digest.hexdigest()

    def describe(self):
        return {'kind': 'array', 'sha256': self.sha256}

    def days(self):
        return [(day, len(rec)) for day, rec in self._tables.items()]

    def read(self, day, start, stop, field=None):
        rec = self._tables[day][start:stop]
        return rec[field].copy() if field else rec.copy()


def _hdf5(path, expected_sha256):
    return HDF5DaySource(path, expected_sha256)


# Source kinds: 'kind:PATH'. Days are the source's partitions; a future Android Parquet source (partitions = its
# chronological shards) implements the same three methods (days, read, read_rows) and registers a kind here.
SOURCE_KINDS = {'h5': _hdf5}


def open_source(text, expected_sha256=None):
    """'h5:PATH' (a bare *.h5 / *.hdf5 path is accepted) -> a DaySource."""
    text = str(text)
    kind, sep, path = text.partition(':')
    if not sep or kind not in SOURCE_KINDS:
        if text.endswith(('.h5', '.hdf5')):
            kind, path = 'h5', text
        else:
            raise ValueError(f'unsupported source {text!r}; use one of {sorted(SOURCE_KINDS)} as KIND:PATH')
    return SOURCE_KINDS[kind](Path(path).expanduser(), expected_sha256)
