"""Disk-backed chronological Parquet sorting and bounded-memory batch replay."""
import argparse
import heapq
import os
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .interfaces import Batch
from .partitioning import FEATURE_COLUMNS, LABEL_COLUMN, METADATA_COLUMNS
from .reserve import check_not_reserved

_SORTED_KEY = b"cse542.global_timestamp_sort"
_SORTED_VALUE = b"stable-input-order-v1"


def _positive(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _merge(paths, destination, schema, read_rows, write_rows):
    """Merge stable sorted runs in original run order using bounded Arrow batches."""
    streams = [iter(pq.ParquetFile(path).iter_batches(batch_size=read_rows, use_threads=False))
               for path in paths]
    current = [None] * len(paths)
    positions = [0] * len(paths)
    times = [None] * len(paths)
    heap = []

    def advance(run):
        if current[run] is None or positions[run] == current[run].num_rows:
            current[run] = next(streams[run], None)
            positions[run] = 0
            if current[run] is None:
                return
            times[run] = current[run].column(current[run].schema.get_field_index('timestamp')).to_pylist()
        heapq.heappush(heap, (times[run][positions[run]], run))

    for run in range(len(paths)):
        advance(run)
    slices = []
    count = 0
    with pq.ParquetWriter(destination, schema) as writer:
        while heap:
            _, run = heapq.heappop(heap)
            pos = positions[run]
            # Retain slices, not individual row objects, until the next output group.
            if slices and slices[-1][0] == run and slices[-1][1] is current[run] and slices[-1][2] + slices[-1][3] == pos:
                old_run, batch, start, length = slices[-1]
                slices[-1] = (old_run, batch, start, length + 1)
            else:
                slices.append((run, current[run], pos, 1))
            count += 1
            positions[run] += 1
            advance(run)
            # Bound fragmentation when rows alternate between input runs.
            if count == write_rows or len(slices) >= 256 or not heap:
                table = pa.Table.from_batches([batch.slice(start, length) for _, batch, start, length in slices], schema=schema)
                writer.write_table(table, row_group_size=write_rows)
                slices = []
                count = 0


def sort_parquet(source, destination, *, chunk_rows=50000, merge_fan_in=8, merge_read_rows=2048):
    """Externally sort once, preserving every column and input order for equal timestamps.

    Destination must not exist. Temporary files are created beside it and cleaned up.
    """
    _positive(chunk_rows, 'chunk_rows')
    _positive(merge_read_rows, 'merge_read_rows')
    if not isinstance(merge_fan_in, int) or isinstance(merge_fan_in, bool) or merge_fan_in < 2:
        raise ValueError('merge_fan_in must be an integer of at least 2')
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError('source and destination must differ')
    if destination.exists():
        raise FileExistsError(destination)
    parquet = pq.ParquetFile(source)
    schema = parquet.schema_arrow
    if 'timestamp' not in schema.names or not pa.types.is_timestamp(schema.field('timestamp').type):
        raise ValueError('timestamp must be an Arrow timestamp column')
    metadata = dict(schema.metadata or {})
    metadata.pop(_SORTED_KEY, None)
    schema = schema.with_metadata(metadata)
    with tempfile.TemporaryDirectory(prefix='.parquet-sort-', dir=destination.parent) as temp:
        temp = Path(temp)
        runs = []
        for index, record in enumerate(parquet.iter_batches(batch_size=chunk_rows, use_threads=False)):
            table = pa.Table.from_batches([record], schema=schema)
            if table['timestamp'].null_count:
                raise ValueError('timestamp must not contain nulls')
            order = pc.sort_indices(table, sort_keys=[('timestamp', 'ascending')])
            run = temp / f'initial-{index}.parquet'
            pq.write_table(table.take(order), run, row_group_size=merge_read_rows)
            runs.append(run)
        generation = 0
        while len(runs) > 1:
            merged = []
            for offset in range(0, len(runs), merge_fan_in):
                group = runs[offset:offset + merge_fan_in]
                path = temp / f'merge-{generation}-{offset}.parquet'
                _merge(group, path, schema, merge_read_rows, chunk_rows)
                merged.append(path)
                for old in group:
                    old.unlink()
            runs = merged
            generation += 1
        final_schema = schema.with_metadata({**metadata, _SORTED_KEY: _SORTED_VALUE})
        final = temp / 'final.parquet'
        with pq.ParquetWriter(final, final_schema) as writer:
            if runs:
                for batch in pq.ParquetFile(runs[0]).iter_batches(batch_size=chunk_rows, use_threads=False):
                    writer.write_batch(batch, row_group_size=merge_read_rows)
        # Hard-link publication refuses to overwrite a concurrently created output.
        os.link(final, destination)


class ParquetPartitions:
    """Replay an output from sort_parquet; each iterator reads its own file stream."""
    def __init__(self, path, *, allow_reserved=False):
        self.path = Path(path)
        self.allow_reserved = allow_reserved  # see pipeline.reserve
        parquet = pq.ParquetFile(self.path)
        schema = parquet.schema_arrow
        if (schema.metadata or {}).get(_SORTED_KEY) != _SORTED_VALUE:
            raise ValueError('Parquet file is not marked as globally sorted by sort_parquet')
        required = set(FEATURE_COLUMNS) | {LABEL_COLUMN} | set(METADATA_COLUMNS)
        missing = required - set(schema.names)
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        self.total_count = parquet.metadata.num_rows
        self.train_count = self.total_count * 3 // 10

    def _batches(self, start, stop, batch_size):
        _positive(batch_size, 'batch_size')
        columns = [*FEATURE_COLUMNS, LABEL_COLUMN, *METADATA_COLUMNS]
        parquet = pq.ParquetFile(self.path)
        # Use metadata to skip full row groups without reading their data.
        groups, offset, first_offset = [], 0, None
        for i in range(parquet.num_row_groups):
            end = offset + parquet.metadata.row_group(i).num_rows
            if end > start and offset < stop:
                if first_offset is None:
                    first_offset = offset
                groups.append(i)
            offset = end
        if not groups:
            return
        skip = start - first_offset
        remaining = stop - start
        pending = []
        pending_count = 0
        batch_id = 0
        for record in parquet.iter_batches(batch_size=batch_size, row_groups=groups, columns=columns, use_threads=False):
            if skip:
                amount = min(skip, record.num_rows)
                record = record.slice(amount)
                skip -= amount
            if not record.num_rows:
                continue
            record = record.slice(0, min(record.num_rows, remaining))
            remaining -= record.num_rows
            pending.append(record)
            pending_count += record.num_rows
            while pending_count >= batch_size or (remaining == 0 and pending_count):
                size = min(batch_size, pending_count)
                buffered = pa.Table.from_batches(pending)
                table = buffered.slice(0, size)
                rest = buffered.slice(size)
                pending = rest.to_batches()
                pending_count -= size
                frame = table.to_pandas()
                # Time-ordered reads are not filtered by app, so check each batch for reserved captures.
                check_not_reserved(set(frame['app_id'].astype(str)), allow=self.allow_reserved,
                                   context='ParquetPartitions (global timestamp split)')
                yield Batch(batch_id, frame.loc[:, FEATURE_COLUMNS].reset_index(drop=True),
                            frame[LABEL_COLUMN].reset_index(drop=True),
                            frame.loc[:, METADATA_COLUMNS].reset_index(drop=True))
                batch_id += 1
            if remaining == 0:
                break

    def training_batches(self, batch_size=10000):
        return self._batches(0, self.train_count, batch_size)

    def replay_batches(self, batch_size=10000):
        return self._batches(self.train_count, self.total_count, batch_size)


def main():
    parser = argparse.ArgumentParser(description='Create a globally sorted Parquet file once.')
    parser.add_argument('source')
    parser.add_argument('destination')
    parser.add_argument('--chunk-rows', type=int, default=50000)
    parser.add_argument('--merge-fan-in', type=int, default=8)
    parser.add_argument('--merge-read-rows', type=int, default=2048)
    args = parser.parse_args()
    sort_parquet(args.source, args.destination, chunk_rows=args.chunk_rows,
                 merge_fan_in=args.merge_fan_in, merge_read_rows=args.merge_read_rows)


if __name__ == '__main__':
    main()
