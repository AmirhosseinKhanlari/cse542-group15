"""Socket-level correctness (build flow_distributed --release first)."""
import io
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
from threading import Thread
import unittest

import numpy as np

from experiments.rust_distributed_check import BIN, command, coordinate, run, workers
from experiments.rust_native_stage import knn_oracle

HEADER = struct.Struct('<4sHBBQIIQII')


def receive(reader):
    header = reader.read(HEADER.size)
    fields = HEADER.unpack(header)
    body = reader.read(fields[-1])
    assert len(body) == fields[-1]
    return fields, body


def packet(fields, payload, **changes):
    magic, version, _, flags, epoch, shard, count, _, _, _ = fields
    return HEADER.pack(magic, version, changes['kind'], flags, epoch, shard, count,
                       changes['batch'], changes['items'], len(payload)) + payload


@unittest.skipUnless(BIN.exists(), 'build flow_distributed --release for socket tests')
class DistributedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rng = np.random.default_rng(542)

    def stage(self, n, w, queries=38, copies=1):
        ref = self.rng.integers(0, 3, (n, 5), dtype=np.int16)
        ref[:n//2] = 0  # Large equal boundary; the other rows displace it for other queries.
        y = (np.arange(n) % 3).astype('uint8')
        q = self.rng.integers(-1, 5, (queries, 5), dtype=np.int16)
        q[:1] = -1
        q[1:2] = 0
        q[2:3] = 9  # all rows equally distant
        src = {}
        for key, value in [('reference', ref), ('labels', y), ('queries', q), ('counts', [3]*5)]:
            src[key] = self.root/f'{key}.npy'
            np.save(src[key], value)
        stage = self.root/f'stage-{n}-{w}-{queries}-{copies}'
        run('stage', **src, workers=w, copies=copies, out=stage)
        ids = []
        for i in range(w):
            shard = stage/f'worker-{i:04d}'
            positions = np.load(shard/'positions.npy')
            ids.extend(positions.tolist())
            selected = positions % max(1, n)
            for name, source in [('reference', ref), ('labels', y)]:
                arr = np.load(shard/f'{name}.npy')
                self.assertEqual(arr.dtype, source.dtype)
                np.testing.assert_array_equal(arr, source[selected])
        self.assertEqual(sorted(ids), list(range(n*copies)))
        return stage, np.tile(ref, (copies, 1)), np.tile(y, copies), q

    def test_four_arms_global_votes(self):
        for n, w, copies in [(129, 1, 1), (63, 2, 1), (65, 4, 2), (1, 8, 1),
                             (0, 2, 1), (64, 4, 1), (1025, 4, 1)]:
            stage, ref, y, q = self.stage(n, w, copies=copies)
            classes = int(max(y, default=0))+1
            for grid in [[(2, 5), (1, 0), (1, -3)], [(9000, 7), (2, 3)], [(1, -1)]]:
                expected = knn_oracle(ref, y, q, grid, classes)
                for arm in 'ABCD':
                    with self.subTest(n=n, w=w, arm=arm, grid=grid):
                        work = stage/f'{arm}-{grid[0][0]}'
                        votes = coordinate(stage, arm, work, w, ','.join(f'{k}:{r}' for k,r in grid), 35)
                        self.assertEqual(votes.dtype, np.dtype('<i8'))
                        np.testing.assert_array_equal(votes, expected)

    def test_empty_query_membership(self):
        stage, *_ = self.stage(1, 4, queries=0)
        for arm in 'ABCD':
            self.assertEqual(coordinate(stage, arm, stage/arm, 4, '3:5', 7).shape, (1, 0, 1))

    def test_local_histogram_wire(self):
        stage, ref, y, q = self.stage(129, 2)
        # Use a Python TCP client and form the expected canonical HST1 bytes
        # directly from independent feature comparisons. Both encodings fit u8 here.
        for arm in 'BCD':
            work = stage/arm
            work.mkdir()
            with workers(stage, arm, work, 2) as endpoints:
                for i, endpoint in enumerate(endpoints):
                    ids = np.load(stage/f'worker-{i:04d}/positions.npy')
                    with socket.create_connection(('127.0.0.1', int(endpoint.split(':')[1]))) as s, s.makefile('rb') as r:
                        fields, ready = receive(r)
                        self.assertIn(b'pid ', ready)
                        for batch, queries in enumerate((q[:0], q[:1], q[1:]), 1):
                            buf = io.BytesIO()
                            np.save(buf, queries)
                            payload = struct.pack('<IqqI', 1, 3, 5, buf.tell()) + buf.getvalue()
                            s.sendall(packet(fields, payload, kind=2, batch=batch, items=len(queries)))
                            reply, data = receive(r)
                            self.assertEqual(reply[2], 3)
                            length, = struct.unpack_from('<I', data)
                            expected = bytearray(struct.pack('<4sIIIIi', b'HST1', len(queries), 3, len(ids), 0, 5))
                            for query in queries:
                                cells = np.zeros((3,6), np.uint8)
                                valid = query >= 0
                                if valid.any():
                                    d = ((ref[ids] != query) & valid).sum(axis=1)
                                    np.add.at(cells, (y[ids], d), 1)
                                flat = cells.ravel()
                                nz = np.flatnonzero(flat).astype('uint8')
                                if 1 + 2*len(nz) < flat.size:
                                    expected.extend(bytes([1, len(nz)]) + nz.tobytes() + flat[nz].tobytes())
                                else:
                                    expected.extend(b'\0' + flat.tobytes())
                            self.assertEqual(data[4:4+length], expected)
                        s.sendall(packet(fields, b'', kind=5, batch=4, items=0))
                        self.assertEqual(receive(r)[0][2], 5)

    def test_incomplete_conflicting_and_late_responses(self):
        stage, *_ = self.stage(65, 1)
        for fault in ['disconnect', 'timeout', 'length', 'stale', 'duplicate', 'inner', 'wrong-shard']:
            work = stage/fault
            work.mkdir()
            with workers(stage, 'B', work, 1, expect_ok=False) as endpoints, socket.socket() as listener:
                listener.bind(('127.0.0.1', 0))
                listener.listen()
                port = int(endpoints[0].split(':')[1])
                # Proxy a genuine READY and a successful first batch. Corrupt
                # only the second completion; no earlier votes may be published.
                def proxy():
                    with socket.create_connection(('127.0.0.1', port)) as upstream, upstream.makefile('rb') as u, \
                         listener.accept()[0] as downstream, downstream.makefile('rb') as d:
                        f, b = receive(u)
                        downstream.sendall(HEADER.pack(*f)+b)
                        for _ in range(2):
                            req, body = receive(d)
                            upstream.sendall(HEADER.pack(*req)+body)
                            f, b = receive(u)
                            if req[7] == 1:
                                downstream.sendall(HEADER.pack(*f)+b)
                        if fault == 'disconnect':
                            return
                        if fault == 'timeout':
                            d.read(1)  # coordinator deadline closes the connection
                            return
                        f = list(f)
                        if fault == 'length':
                            f[-1] = 0xffffffff
                        elif fault == 'inner':
                            b = struct.pack('<I', len(b)+20) + b[4:]
                        elif fault == 'wrong-shard':
                            f[5] += 1
                        elif fault == 'stale':
                            f[7] -= 1
                        msg = HEADER.pack(*f)+b
                        downstream.sendall(msg*2 if fault == 'duplicate' else msg)
                t = Thread(target=proxy, daemon=True)
                t.start()
                p = subprocess.run(command('coordinate', manifest=stage/'manifest.txt', queries=stage/'queries.npy',
                    endpoints=f'127.0.0.1:{listener.getsockname()[1]}', backend='B', configs='1:5',
                    batch_size=19, read_timeout_ms=500, out=work/'out.npy'), capture_output=True, timeout=5)
                t.join(2)
                self.assertFalse(t.is_alive())
                self.assertNotEqual(p.returncode, 0, fault)
                self.assertNotIn(b'panicked', p.stderr)
                self.assertFalse((work/'out.npy').exists())

    def test_startup_hash_mismatch(self):
        stage, *_ = self.stage(1, 2)
        path = stage/'worker-0001/labels.npy'
        path.write_bytes(path.read_bytes()+b'x')
        p = subprocess.run(command('worker', manifest=stage/'manifest.txt', shard_root=stage,
            shard_id=1, backend='D'), capture_output=True, timeout=3)
        self.assertIn(b'SHA-256 mismatch', p.stderr)

    def test_worker_rejects_invalid_request(self):
        stage, *_ = self.stage(64, 1)
        for i, fault in enumerate(['skipped-batch', 'wrong-run', 'malformed-npy', 'k-overflow']):
            work = stage/str(i)
            work.mkdir()
            with workers(stage, 'A', work, 1, expect_ok=False) as endpoints:
                with socket.create_connection(('127.0.0.1', int(endpoints[0].split(':')[1]))) as s, s.makefile('rb') as r:
                    fields, _ = receive(r)
                    fields = list(fields)
                    if fault == 'wrong-run':
                        fields[4] += 1
                    data = struct.pack('<IqqI', 1, 2**32 if fault == 'k-overflow' else 1, 0, 0)
                    s.sendall(packet(fields, data, kind=2, batch=2 if fault == 'skipped-batch' else 1, items=1))
                    self.assertEqual(receive(r)[0][2], 4)
