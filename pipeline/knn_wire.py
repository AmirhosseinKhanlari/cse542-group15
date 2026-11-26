"""Little-endian in-process wire format for one reference shard and one ordered query block."""
from dataclasses import dataclass
from struct import Struct

import numpy as np


HEADER = Struct('<4sIIIIi')  # version/arm, queries, classes, local rows, k (0 for histogram), radius


def uint_for(maximum):
    for size in (1, 2, 4, 8):
        if maximum < 1 << (size * 8):
            return np.dtype(f'<u{size}')
    raise ValueError('wire field too large')


@dataclass(frozen=True)
class Frame:
    queries: int
    classes: int
    rows: int
    k: int
    radius: int

    @property
    def header(self):
        return HEADER.pack(b'TOP1' if self.k else b'HST1', self.queries, self.classes,
                           self.rows, self.k, self.radius)

    def _check(self, packet):
        if packet[:HEADER.size] != self.header:
            raise ValueError('unexpected shard summary header')

    def pack_hist(self, counts):
        buf = bytearray(self.header)
        count = uint_for(self.rows)
        for row in counts:
            cells = row.size
            cell, length = uint_for(cells - 1), uint_for(cells).itemsize
            nnz = int(np.count_nonzero(row))
            sparse = length + nnz * (cell.itemsize + count.itemsize) < cells * count.itemsize
            buf.append(sparse)
            if sparse:
                nz = np.flatnonzero(row)
                buf.extend(nnz.to_bytes(length, 'little'))
                buf.extend(nz.astype(cell).tobytes())
                buf.extend(row.ravel()[nz].astype(count).tobytes())
            else:
                buf.extend(row.astype(count, copy=False).tobytes())
        return bytes(buf)

    def unpack_hist(self, packet):
        self._check(packet)
        counts = np.zeros((self.queries, self.classes, self.radius + 1), np.int64)
        cells = self.classes * (self.radius + 1)
        count, cell, length = uint_for(self.rows), uint_for(cells - 1), uint_for(cells).itemsize
        pos = HEADER.size
        for row in counts:
            if packet[pos:pos+1] == b'\x00':
                row.flat[:] = np.frombuffer(packet, count, cells, pos + 1)
                pos += 1 + cells * count.itemsize
            elif packet[pos:pos+1] == b'\x01':
                n = int.from_bytes(packet[pos + 1:pos + 1 + length], 'little')
                pos += 1 + length
                ids = np.frombuffer(packet, cell, n, pos)
                pos += n * cell.itemsize
                if n and (ids[-1] >= cells or np.any(ids[1:] <= ids[:-1])):
                    raise ValueError('bad sparse histogram offsets')
                row.ravel()[ids] = np.frombuffer(packet, count, n, pos)
                pos += n * count.itemsize
            else:
                raise ValueError('invalid histogram encoding')
            if row.sum() > self.rows:
                raise ValueError('histogram exceeds shard population')
        if pos != len(packet):
            raise ValueError('invalid histogram frame length')
        return counts

    def pack_top(self, summaries):
        length = uint_for(min(self.k, self.rows)).itemsize
        symbol = uint_for(max(0, (self.radius + 1) * self.classes - 1))
        count, boundary = uint_for(self.rows), uint_for(self.radius).itemsize
        buf = bytearray(self.header)
        for top in summaries:
            n = len(top.d)
            buf.extend(n.to_bytes(length, 'little'))
            d, y = top.d, top.y
            counts = None
            if n == self.k:
                tag = int(bool(top.overflow.any()))
                tied = d == top.limit
                strict = n - int(tied.sum())
                grouped = length + boundary + strict * symbol.itemsize + self.classes * count.itemsize
                if grouped < n * symbol.itemsize + tag * self.classes * count.itemsize:
                    tag = 2
                buf.append(tag)
                if tag == 1:
                    counts = top.overflow
                elif tag == 2:
                    buf.extend(strict.to_bytes(length, 'little'))
                    buf.extend(top.limit.to_bytes(boundary, 'little'))
                    counts = top.overflow + np.bincount(y[tied].astype(np.intp), minlength=self.classes)
                    d, y = d[~tied], y[~tied]
            # 58 distances x 2 labels fits in ONE byte, not two words.
            tokens = d.astype(np.uint64) * self.classes + y.astype(np.uint64)
            buf.extend(tokens.astype(symbol, copy=False).tobytes())
            if counts is not None:
                buf.extend(counts.astype(count).tobytes())
        return bytes(buf)

    def unpack_top(self, packet, make_summary):
        self._check(packet)
        pos = HEADER.size
        capacity = min(self.k, self.rows)
        length = uint_for(capacity).itemsize
        max_symbol = (self.radius + 1) * self.classes - 1
        symbol = uint_for(max(0, max_symbol))
        result = []
        for _ in range(self.queries):
            if pos + length > len(packet):
                raise ValueError('missing record count')
            n = int.from_bytes(packet[pos:pos + length], 'little')
            pos += length
            if n > capacity:
                raise ValueError('too many retained records')
            tag, records, t = 0, n, None
            if n == self.k:
                if pos >= len(packet) or packet[pos] > 2:
                    raise ValueError('invalid boundary tag')
                tag = packet[pos]
                pos += 1
                if tag == 2:
                    records = int.from_bytes(packet[pos:pos + length], 'little')
                    pos += length
                    width = uint_for(self.radius).itemsize
                    t = int.from_bytes(packet[pos:pos + width], 'little')
                    pos += width
                    if records >= n or t > self.radius:
                        raise ValueError('invalid grouped boundary')
            tokens = np.frombuffer(packet, symbol, records, pos).astype(np.uint64)
            pos += symbol.itemsize * records
            if records and int(tokens.max()) > max_symbol:
                raise ValueError('record outside requested radius')
            d, y = np.divmod(tokens, np.uint64(self.classes))
            overflow = np.zeros(self.classes, np.int64)
            if tag:
                count = uint_for(self.rows)
                overflow[:] = np.frombuffer(packet, count, self.classes, pos)
                pos += count.itemsize * self.classes
                if records + int(overflow.sum()) > self.rows:
                    raise ValueError('boundary counts exceed shard population')
                if tag == 2:
                    # Reconstitute any k representatives, never expand the possibly huge tied set.
                    need = n - records
                    if overflow.sum() < need or (records and int(d.max()) >= t):
                        raise ValueError('inconsistent grouped ties')
                    kept = np.diff(np.minimum(need, overflow.cumsum()), prepend=0)
                    d = np.concatenate((d, np.full(need, t, np.uint64)))
                    y = np.concatenate((y, np.repeat(np.arange(self.classes, dtype=np.uint64), kept)))
                    overflow -= kept
            result.append(make_summary(self.k, self.radius, d.astype(uint_for(self.radius)),
                                       y.astype(uint_for(self.classes - 1)), overflow))
        if pos != len(packet):
            raise ValueError('trailing bytes in neighbor summary')
        return result
