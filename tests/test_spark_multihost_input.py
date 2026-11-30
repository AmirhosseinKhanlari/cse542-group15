"""Regression: multi-host B1d executors must not depend on the primary's local disk (final-spark-202611300428 failed
with FileNotFoundError on every remote executor). The prepared psi_dev store is staged to S3 and read there."""
import base64
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.kernel import aggregation as agg  # noqa: E402

FEATURES = ['f0', 'f1', 'f2']


class FakeS3:
    """put_object / head_object over a local directory, honouring If-None-Match and ChecksumSHA256."""

    class Error(Exception):
        def __init__(self, code):
            super().__init__(code)
            self.response = {'Error': {'Code': code}}

    def __init__(self, root):
        self.root, self.puts = Path(root), 0

    def _path(self, bucket, key):
        return self.root / bucket / key

    def put_object(self, Bucket, Key, Body, ChecksumSHA256, IfNoneMatch):
        assert IfNoneMatch == '*'
        if base64.b64encode(hashlib.sha256(Body).digest()).decode() != ChecksumSHA256:
            raise self.Error('BadDigest')
        path = self._path(Bucket, Key)
        if path.exists():
            raise self.Error('PreconditionFailed')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Body)
        self.puts += 1

    def head_object(self, Bucket, Key, ChecksumMode):
        data = self._path(Bucket, Key).read_bytes()
        return {'ChecksumSHA256': base64.b64encode(hashlib.sha256(data).digest()).decode()}


def make_store(out, batches=3, rows=40, partitions=2):
    """A small psi_dev store in export_store's layout (worker files, sidecars, manifest)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    dev = agg.psi_dev()
    rng = np.random.default_rng(0)
    entries = []
    for t in range(batches):
        ids = np.arange(t * rows, (t + 1) * rows, dtype=np.int64)
        X = rng.random((rows, len(FEATURES)), dtype=np.float32)
        bounds = agg.partition_bounds(rows, partitions)
        worker = out / f'{t:06d}.parquet'
        table = pa.table({'id': pa.array(ids), 'x': pa.array([r.tobytes() for r in X], pa.binary())})
        with pq.ParquetWriter(worker, table.schema) as writer:
            for o, r in bounds:
                writer.write_table(table.slice(o, r))
        sidecar = out / f'{t:06d}.ids.parquet'
        pq.write_table(pa.table({'id': pa.array(ids)}), sidecar)
        entries.append({'batch_id': t, 'worker_file': worker.name, 'worker_sha256': agg.file_sha256(worker),
                        'sidecar_file': sidecar.name, 'sidecar_sha256': agg.file_sha256(sidecar),
                        'parts': [{'part': k, 'offset': o, 'rows': r, 'row_hash': dev.row_digest(ids[o:o + r])}
                                  for k, (o, r) in enumerate(bounds)]})
    (out / 'manifest.json').write_text(json.dumps({'schema': FEATURES, 'partitions': partitions, 'batches': entries}))
    return entries


def reference():
    return json.dumps({f: {'edges': [0.25, 0.5, 0.75], 'expected': [0.25] * 4} for f in FEATURES}).encode()


class MultiHostInputTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.prepared = self.tmp / 'primary-disk' / 'psi_prepared' / 'key123'
        self.prepared.mkdir(parents=True)
        self.entries = make_store(self.prepared)
        self.s3 = FakeS3(self.tmp / 's3')
        self.env = {'CSE542_RUNNER_STORE': 's3://bucket/results/pipeline_runner/run-x',
                    'CSE542_RUNNER_JOB': 'B1d-abc.123', 'CSE542_RUNNER_ATTEMPT': '1'}

    def test_local_topology_keeps_the_driver_path(self):
        self.assertEqual(agg.executor_store('local', self.prepared, self.env, 'r', client=self.s3),
                         (str(self.prepared), 'local', None))
        self.assertEqual(self.s3.puts, 0)

    def test_standalone_stages_every_worker_file_and_reports_cost(self):
        store, source, rec = agg.executor_store('standalone', self.prepared, self.env, 'r', client=self.s3)
        self.assertEqual(source, 's3')
        self.assertEqual(store, 's3://bucket/results/pipeline_runner/run-x/distributed-inputs/B1d-abc.123/1/key123')
        staged = self.tmp / 's3' / 'bucket' / store.split('bucket/', 1)[1]
        for e in self.entries:
            self.assertEqual(agg.file_sha256(staged / e['worker_file']), e['worker_sha256'])
        self.assertTrue((staged / 'manifest.json').exists())
        self.assertEqual((rec['files'], rec['put_requests'], rec['created']), (len(self.entries) + 1,) * 3)
        self.assertGreater(rec['bytes'], 0)
        self.assertAlmostEqual(rec['put_cost_usd_estimate'], rec['put_requests'] / 1000 * agg.S3_PUT_USD_PER_1000)
        # a retry of the same attempt accepts identical objects and never overwrites
        _, _, again = agg.executor_store('standalone', self.prepared, self.env, 'r', client=self.s3)
        self.assertEqual(again['created'], 0)

    def test_standalone_without_run_store_fails_closed(self):
        with self.assertRaises(RuntimeError):
            agg.executor_store('standalone', self.prepared, {}, 'r', client=self.s3)

    def test_corrupt_prepared_file_is_never_staged(self):
        (self.prepared / self.entries[0]['worker_file']).write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            agg.executor_store('standalone', self.prepared, self.env, 'r', client=self.s3)

    def test_remote_executor_reads_without_the_primary_disk(self):
        """An executor on another host: the primary's prepared directory does not exist there."""
        dev = agg.psi_dev()
        import psi_spark
        import pyarrow.fs as pafs
        ref = reference()
        thr_sha = 'thr'
        feat_sha = agg.sha_bytes(json.dumps(FEATURES).encode())
        tasks = [dev.Task(dev.WIRE, 'run/v0', 0, e['batch_id'], p['part'], e['worker_file'], p['offset'], p['rows'],
                          p['row_hash'], feat_sha, agg.sha_bytes(ref), thr_sha)
                 for e in self.entries for p in e['parts']]
        local = [dev.count_shard(t, str(self.prepared), 'local', ref, thr_sha, FEATURES) for t in tasks]
        store, source, _ = agg.executor_store('standalone', self.prepared, self.env, 'r', client=self.s3)
        shutil.rmtree(self.tmp / 'primary-disk')                          # not on the executor's host
        root = self.tmp / 's3'

        def fake_fs(uri):                                               # s3://bucket/key -> the fake object store
            if uri.startswith('s3://'):
                return pafs.LocalFileSystem(), str(root / uri[len('s3://'):])
            return pafs.LocalFileSystem(), uri
        with mock.patch.object(psi_spark, '_fs_and_path', fake_fs), mock.patch.object(dev, 'ps', psi_spark, create=True):
            remote = [dev.count_shard(t, store, source, ref, thr_sha, FEATURES) for t in tasks]
        for a, b in zip(local, remote):                                 # identical counts, rows and identities
            self.assertTrue(all(np.array_equal(x, y) for x, y in zip(a['counts'], b['counts'])))
            self.assertEqual((a['rows'], a['row_hash'], a['valid']), (b['rows'], b['row_hash'], b['valid']))
        self.assertGreater(sum(int(c.sum()) for r in remote for c in r['counts']), 0)
        self.assertTrue(all(r['source'] == 's3' for r in remote))
        with self.assertRaises(Exception):                              # the old broadcast fails on that host
            dev.count_shard(tasks[0], str(self.prepared), 'local', ref, thr_sha, FEATURES)


if __name__ == '__main__':
    unittest.main()
