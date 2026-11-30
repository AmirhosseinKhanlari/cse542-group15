"""M5: mergeable PSI aggregation (arm B1m; preparation for B1d) on the shared coordinator.

Reuses the existing distributed PSI code instead of reimplementing it:
- **tasks, worker and reducer** are those of `spark/psi_dev.py` (the PSI-only MapReduce run on EC2 with Spark):
  `psi_dev.Task` (versioned wire format with feature-order, reference and threshold hashes), `psi_dev.count_shard`
  (the worker: `drift_psi.bin_indices`, int64 `bincount` per feature, valid-row totals) and `psi_dev.reduce_window`
  (the coordinator: membership, identity, order, duplicate and stale-result checks, then **sums the integer counts
  and applies `drift_psi._smooth` + `drift_psi.psi` once**; never an average of partition PSI);
- the **counting rule** is the one of `experiments/bounded_replay.merged_psi` and `pipeline/parallel_replay.map_partition`;
- the **store layout** written by `export_store` is the `psi_dev` / `parallel_replay_store` format (one Parquet worker
  file per batch with `id` and `x`, one row group per partition, an id-only sidecar, a manifest), so the same store
  is consumed by the local process pool here and by `spark/psi_dev.py run` on a Spark cluster (B1d), unchanged.

Sources of the rows a worker counts (`psi_aggregation.source`):
- `memory`: the coordinator sends each partition's features with the task (pickled to process workers; measured);
- `store`: the worker reads its row group from the prepared store (`psi_dev.count_shard`, unchanged);
- `bins`: the worker reads pre-computed int8 bin indices (offline binning with the same `bin_indices` and schema
  edges) from a memory-mapped file and only counts.

Model-version semantics: workers never hold a model. The only model-dependent statistic (the uncertainty share) is
computed by the coordinator from the active model's output, and every task carries the model version that predicted
its batch in `run_id`, so `reduce_window` rejects results issued for another version. The PSI threshold digest the
workers verify covers only the PSI part (per-feature T_f and m), which recalibration never changes (asserted).
"""
import hashlib
import json
import os
import pickle
import sys
import time
from array import array
from concurrent.futures import ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from drift_detection import drift_psi
from pipeline.kernel.monitor import PsiMonitor
from pipeline.kernel.recalibrate import AdaptivePsiMonitor
from pipeline.provenance import REPO, file_sha256
from pipeline.workload.spec import sha256_json

MODES = ('sequential', 'mergeable', 'distributed')
EXECUTORS = ('inline', 'process', 'spark')
SOURCES = ('memory', 'store', 'bins')
AGGREGATION_CODE = ('pipeline/kernel/aggregation.py', 'spark/psi_dev.py', 'spark/psi_spark.py',
                    'drift_detection/drift_psi.py')


def psi_dev():
    """`spark/psi_dev.py` imported as the top-level module `psi_dev`, as its own entry point does (tasks then pickle
    as `psi_dev.Task`; spawned workers inherit this sys.path)."""
    for p in (REPO / 'spark', REPO / 'drift_detection'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import psi_dev as module
    return module


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


# S3 Standard request prices, us-east-2 (AWS price list, 2026-11): PUT/LIST per 1,000 and GET per 1,000 requests.
# Same-region EC2 <-> S3 transfer is free. Used only to report the staging cost next to the run's other costs.
S3_PUT_USD_PER_1000, S3_GET_USD_PER_1000 = 0.005, 0.0004
DISTRIBUTED_INPUT_DIR = 'distributed-inputs'


def stage_store_to_s3(prepared, store_uri, job, attempt, region=None, client=None, threads=16):
    """Multi-host B1d input: copy the prepared psi_dev store's worker files and manifest to a run-scoped S3 prefix so
    every remote executor reads its shard through `psi_dev.count_shard`'s existing S3 path (the primary's local disk
    is not shared). Create-only (If-None-Match), with an S3-verified SHA-256 per object, every worker file checked
    against the manifest digest first. Returns the store URI for the broadcast plus a staging record (files, bytes,
    seconds, PUT requests, estimated request cost)."""
    from concurrent.futures import ThreadPoolExecutor
    import base64
    if not store_uri or not str(store_uri).startswith('s3://'):
        raise RuntimeError('multi-host Spark needs CSE542_RUNNER_STORE (the run store, s3://...) to stage the PSI '
                           'store for remote executors')
    prepared = Path(prepared)
    manifest = json.loads((prepared / 'manifest.json').read_text())
    bucket, _, root = str(store_uri)[len('s3://'):].partition('/')
    prefix = '/'.join(x for x in (root.strip('/'), DISTRIBUTED_INPUT_DIR, job, str(attempt), prepared.name) if x)
    if client is None:
        from pipeline.optional import require
        boto3 = require('boto3', 'aws', 'multi-host Spark staging to S3')
        client = boto3.client('s3', region_name=region)
    files = [(b['worker_file'], b['worker_sha256']) for b in manifest['batches']]
    files.append(('manifest.json', file_sha256(prepared / 'manifest.json')))

    def put(item):
        name, digest = item
        data = (prepared / name).read_bytes()
        if sha_bytes(data) != digest:
            raise ValueError(f'prepared store {name}: bytes do not match the manifest digest')
        b64 = base64.b64encode(bytes.fromhex(digest)).decode()
        try:
            client.put_object(Bucket=bucket, Key=f'{prefix}/{name}', Body=data, ChecksumSHA256=b64, IfNoneMatch='*')
            created = True
        except Exception as exc:                                   # an earlier try of this attempt staged it
            code = getattr(exc, 'response', {}).get('Error', {}).get('Code')
            if code not in ('PreconditionFailed', 'ConditionalRequestConflict'):
                raise
            head = client.head_object(Bucket=bucket, Key=f'{prefix}/{name}', ChecksumMode='ENABLED')
            if head.get('ChecksumSHA256') != b64:
                raise ValueError(f's3://{bucket}/{prefix}/{name} exists with different bytes')
            created = False
        return len(data), created

    started = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        done = list(pool.map(put, files))
    seconds = time.perf_counter() - started
    puts = len(files)
    record = {'uri': f's3://{bucket}/{prefix}', 'files': len(files), 'bytes': sum(n for n, _ in done),
              'created': sum(1 for _, c in done if c), 'seconds': seconds, 'put_requests': puts,
              'put_cost_usd_estimate': puts / 1000 * S3_PUT_USD_PER_1000, 'threads': threads,
              'manifest_sha256': files[-1][1], 'verification': 'manifest SHA-256 per worker file; S3-verified '
                                                               'x-amz-checksum-sha256; create-only',
              'definition': 'offline staging for multi-host executors (the primary-local store is not shared); '
                            'executors then read shards from S3 during the online phase (psi_dev S3 path)'}
    return record['uri'], record


def executor_store(topology, prepared, env, run_id, region=None, client=None):
    """(store, source, staging record) that Spark executors read shards from. Local mode shares the driver's disk;
    a standalone cluster spans hosts, so the prepared store is staged to the run store on S3 first."""
    if topology != 'standalone':
        return str(prepared), 'local', None
    uri, record = stage_store_to_s3(prepared, env.get('CSE542_RUNNER_STORE'), env.get('CSE542_RUNNER_JOB', run_id),
                                    env.get('CSE542_RUNNER_ATTEMPT', '0'), region=region, client=client)
    return uri, 's3', record


def psi_thresholds_digest(thresholds):
    """Digest of the PSI part of the thresholds (T_f, m). Unchanged by uncertainty recalibration."""
    return sha_bytes(json.dumps({'psi_feat': thresholds.psi_feat, 'psi_m': thresholds.psi_m}, sort_keys=True).encode())


def partition_bounds(rows, partitions):
    """[(offset, rows)] of `partitions` contiguous parts (np.array_split sizes; empty parts dropped)."""
    out, offset = [], 0
    for size in (len(p) for p in np.array_split(np.arange(rows), partitions)):
        if size:
            out.append((offset, size))
            offset += size
    return out


# --------------------------------------------------------------------------------------------- offline preparation

def preparation_key(workload, names, reference_sha256, cfg):
    code = {n: file_sha256(REPO / n) for n in AGGREGATION_CODE}
    return sha256_json({'content_id': workload.manifest['content_id'], 'schema_id': workload.schema_id,
                        'features': list(names), 'reference_sha256': reference_sha256, 'source': cfg['source'],
                        'partitions': cfg['partitions'] if cfg['source'] == 'store' else None, 'code': code})


def prepare(workload, names, monitor_dir, cfg, artifacts_root):
    """Offline (phase P4) preparation for `store` or `bins`; reused by key. Never reads a label."""
    from pipeline.bench.measure import PhaseMeter
    from pipeline.workload.ingest import open_stream
    ref_bytes = (Path(monitor_dir) / 'reference.json').read_bytes()
    reference = json.loads(ref_bytes)
    key = preparation_key(workload, names, sha_bytes(ref_bytes), cfg)
    final = Path(artifacts_root) / 'psi_prepared' / key
    if (final / 'prepared.json').exists():
        return {**json.loads((final / 'prepared.json').read_text()), 'reused': True, 'path': str(final)}
    import shutil
    import tempfile
    final.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'.{key}.partial-', dir=final.parent))
    with PhaseMeter('P4_prepare') as phase:
        started = time.perf_counter()
        if cfg['source'] == 'store':
            manifest = export_store(workload, names, cfg['partitions'], work)
            detail = {'batches': len(manifest['batches']), 'manifest_sha256': file_sha256(work / 'manifest.json')}
        elif cfg['source'] == 'bins':
            rows = int(workload.schedule[:, 3].sum())
            out = np.lib.format.open_memmap(work / 'stream_bins.npy', mode='w+', dtype=np.int8, shape=(rows, len(names)))
            for b in open_stream(workload, names):
                out[b.offset:b.offset + len(b.row_uid)] = drift_psi.bin_indices(reference, _frame(b.X, names))
            out.flush()
            del out
            detail = {'rows': rows, 'dtype': 'int8', 'bins_sha256': file_sha256(work / 'stream_bins.npy')}
        else:
            raise ValueError(f"source {cfg['source']!r} needs no preparation")
        seconds = time.perf_counter() - started
    record = {'record_kind': 'psi_preparation', 'key': key, 'source': cfg['source'],
              'partitions': cfg['partitions'] if cfg['source'] == 'store' else None, 'features': list(names),
              'reference_sha256': sha_bytes(ref_bytes), 'workload_id': workload.workload_id,
              'content_id': workload.manifest['content_id'], **detail, 'seconds': seconds,
              'bytes': sum(p.stat().st_size for p in work.rglob('*') if p.is_file()), 'phase': phase.record}
    (work / 'reference.json').write_bytes(ref_bytes)
    (work / 'prepared.json').write_text(json.dumps(record, indent=1, allow_nan=False) + '\n')
    os.chmod(work, 0o755)
    if final.exists():
        shutil.rmtree(work)
        return prepare(workload, names, monitor_dir, cfg, artifacts_root)
    os.rename(work, final)
    return {**record, 'reused': False, 'path': str(final)}


def export_store(workload, names, partitions, out):
    """The STREAM as a `psi_dev` store: per batch a worker file (`id`, `x` float32 row bytes; one row group per
    partition) and an id-only sidecar; `manifest.json` with `schema` and `batches` (the fields `psi_dev` reads)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pipeline.workload.ingest import open_stream
    dev = psi_dev()
    out = Path(out)
    batches = []
    for b in open_stream(workload, names):
        ids = np.asarray(b.row_uid, dtype=np.int64)
        X = np.ascontiguousarray(b.X, dtype=np.float32)
        bounds = partition_bounds(len(ids), partitions)
        worker = out / f'{b.t:06d}.parquet'
        table = pa.table({'id': pa.array(ids), 'x': pa.array([row.tobytes() for row in X], pa.binary())})
        with pq.ParquetWriter(worker, table.schema) as writer:
            for offset, rows in bounds:
                writer.write_table(table.slice(offset, rows))
        sidecar = out / f'{b.t:06d}.ids.parquet'
        pq.write_table(pa.table({'id': pa.array(ids)}), sidecar)
        batches.append({'batch_id': int(b.t), 'worker_file': worker.name, 'worker_sha256': file_sha256(worker),
                        'sidecar_file': sidecar.name, 'sidecar_sha256': file_sha256(sidecar),
                        'parts': [{'part': k, 'offset': int(o), 'rows': int(r), 'row_hash': dev.row_digest(ids[o:o + r])}
                                  for k, (o, r) in enumerate(bounds)]})
    manifest = {'store_kind': 'cesnet psi_dev store', 'workload_id': workload.workload_id,
                'content_id': workload.manifest['content_id'], 'schema': list(names), 'partitions': partitions,
                'batches': batches}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    return manifest


def _frame(X, names):
    import pandas as pd
    return pd.DataFrame(X, columns=names)


# --------------------------------------------------------------------------------------------- worker side

_STATE = {}


def _worker_init(ref_bytes, names, bins_path, uid_path):
    """Process-worker state: parsed reference, feature order and (for `bins`) memory-mapped inputs."""
    psi_dev()
    _STATE.update(ref=json.loads(ref_bytes), ref_sha=sha_bytes(ref_bytes), names=list(names),
                  features_sha=sha_bytes(json.dumps(list(names)).encode()),
                  bins=np.load(bins_path, mmap_mode='r') if bins_path else None,
                  uid=np.load(uid_path, mmap_mode='r') if uid_path else None)


def _ping():
    import pandas  # noqa: F401  (pays the import during start-up, not in the first batch)
    return os.getpid()


def _check(task):
    if task.reference_sha256 != _STATE['ref_sha'] or task.features_sha256 != _STATE['features_sha']:
        raise ValueError('worker reference or feature-order version mismatch')


def _result(task, ids, counts, valid, read_s, bin_s):
    dev = psi_dev()
    result = {'task': task, 'rows': len(ids), 'row_hash': dev.row_digest(ids), 'counts': counts, 'valid': valid,
              'read_s': read_s, 'bin_s': bin_s, 'bytes_read': None, 'source': None, 'host': None, 'pid': os.getpid()}
    result['payload_bytes'] = len(pickle.dumps(result, protocol=5))       # as psi_dev.count_shard
    return result


def count_memory(task, X, ids):
    """`psi_dev.count_shard` with the partition's features sent in memory: same binning and counting."""
    _check(task)
    t0 = time.perf_counter()
    bins = drift_psi.bin_indices(_STATE['ref'], _frame(X, _STATE['names']))
    counts = [np.bincount(bins[bins[:, j] >= 0, j], minlength=len(r['expected'])).astype(np.int64)
              for j, r in enumerate(_STATE['ref'].values())]
    valid = [int((bins[:, j] >= 0).sum()) for j in range(len(_STATE['ref']))]
    return _result(task, ids, counts, valid, 0.0, time.perf_counter() - t0)


def count_bins(task, start):
    """Counting only: pre-computed int8 bin indices of rows [start, start + rows) of the stream."""
    _check(task)
    t0 = time.perf_counter()
    bins = np.asarray(_STATE['bins'][start:start + task.rows])
    ids = np.asarray(_STATE['uid'][start:start + task.rows])
    read_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    counts = [np.bincount(bins[bins[:, j] >= 0, j], minlength=len(r['expected'])).astype(np.int64)
              for j, r in enumerate(_STATE['ref'].values())]
    valid = [int((bins[:, j] >= 0).sum()) for j in range(len(_STATE['ref']))]
    return _result(task, ids, counts, valid, read_s, time.perf_counter() - t0)


# --------------------------------------------------------------------------------------------- coordinator side

class MergeableEngine:
    """Map (partition counts) and reduce for one batch; inline or on a spawn process pool of `workers`."""

    def __init__(self, cfg, names, ref_bytes, thresholds, prepared=None, workload=None, batches=0, run_id='run'):
        if cfg['executor'] not in ('inline', 'process'):
            raise ValueError("local mergeable aggregation runs 'inline' or on a 'process' pool (spark: B1d)")
        self.cfg, self.names, self.ref_bytes = cfg, list(names), ref_bytes
        self.reference = json.loads(ref_bytes)
        self.dev = psi_dev()
        self.psi_thr = thresholds
        self.thr_sha = psi_thresholds_digest(thresholds)
        self.features_sha = sha_bytes(json.dumps(self.names).encode())
        self.ref_sha = sha_bytes(ref_bytes)
        self.source, self.partitions, self.run_id = cfg['source'], cfg['partitions'], run_id
        self.prepared = Path(prepared) if prepared else None
        self.store_manifest = None
        bins_path = uid_path = None
        if self.source == 'store':
            self.store_manifest = {b['batch_id']: b for b in
                                   json.loads((self.prepared / 'manifest.json').read_text())['batches']}
        elif self.source == 'bins':
            bins_path, uid_path = str(self.prepared / 'stream_bins.npy'), str(workload.path / 'stream' / 'row_uid.npy')
        self.pool, self.worker_pids, self.worker_cpu_seconds = None, [], None
        started = time.perf_counter()
        if cfg['executor'] == 'process':
            self.pool = ProcessPoolExecutor(cfg['workers'], mp_context=get_context('spawn'), initializer=_worker_init,
                                            initargs=(ref_bytes, self.names, bins_path, uid_path))
            for f in [self.pool.submit(_ping) for _ in range(cfg['workers'] * 2)]:
                f.result()
            self.worker_pids = sorted(self.pool._processes)            # every pool process (CPython executor table)
            if len(self.worker_pids) != cfg['workers']:
                raise RuntimeError(f"process pool has {len(self.worker_pids)} processes, configured {cfg['workers']}")
        else:
            _worker_init(ref_bytes, self.names, bins_path, uid_path)
        self.startup_seconds = time.perf_counter() - started
        series = ('map_wall', 'worker_compute_sum', 'worker_compute_max', 'reduce', 'task_bytes', 'result_bytes',
                  'task_pickle')
        self.series = {k: array('d') for k in series}
        self.sampled = 0
        self.rows_by_worker, self.messages, self.message_bytes = {}, 0, 0

    def tasks(self, batch, version):
        ids = np.asarray(batch.row_uid, dtype=np.int64)
        run = f'{self.run_id}/v{version}'
        if self.source == 'store':
            entry = self.store_manifest[batch.t]
            parts = [(p['offset'], p['rows'], p['row_hash']) for p in entry['parts']]
            if sum(r for _, r, _ in parts) != len(ids):
                raise ValueError(f'batch {batch.t}: the prepared store does not cover the batch rows')
            for o, r, h in parts:
                if self.dev.row_digest(ids[o:o + r]) != h:
                    raise ValueError(f'batch {batch.t}: the prepared store rows differ from the stream batch')
            file = entry['worker_file']
        else:
            parts = [(o, r, self.dev.row_digest(ids[o:o + r])) for o, r in partition_bounds(len(ids), self.partitions)]
            file = ''
        return [self.dev.Task(self.dev.WIRE, run, 0, int(batch.t), k, file, int(o), int(r), h, self.features_sha,
                              self.ref_sha, self.thr_sha) for k, (o, r, h) in enumerate(parts)]

    def _calls(self, batch, tasks):
        ids = np.asarray(batch.row_uid, dtype=np.int64)
        start = int(batch.rows[0]) if len(batch.rows) else 0
        for t in tasks:
            if self.source == 'memory':
                yield count_memory, (t, np.ascontiguousarray(batch.X[t.offset:t.offset + t.rows]),
                                     ids[t.offset:t.offset + t.rows])
            elif self.source == 'bins':
                yield count_bins, (t, start + t.offset)
            else:
                yield self.dev.count_shard, (t, str(self.prepared), 'local', self.ref_bytes, self.thr_sha, self.names)

    def counts(self, batch, version, thresholds):
        tasks = self.tasks(batch, version)
        calls = list(self._calls(batch, tasks))
        if self.sampled < 20 or batch.t % 50 == 0:                       # payload sizes on a sample of batches
            t0 = time.perf_counter()
            self.series['task_bytes'].append(sum(len(pickle.dumps(args, protocol=5)) for _, args in calls))
            self.series['task_pickle'].append(time.perf_counter() - t0)
            self.sampled += 1
        t0 = time.perf_counter()
        results = self._map(batch, tasks, calls)
        t1 = time.perf_counter()
        window = self.dev.reduce_window(tasks, results, self.reference, thresholds)
        t2 = time.perf_counter()
        compute = [r['read_s'] + r['bin_s'] for r in results]
        self.series['map_wall'].append(t1 - t0)
        self.series['worker_compute_sum'].append(sum(compute))
        self.series['worker_compute_max'].append(max(compute))
        self.series['reduce'].append(t2 - t1)
        self.series['result_bytes'].append(sum(r['payload_bytes'] for r in results))
        for r in results:
            self.rows_by_worker[r['pid']] = self.rows_by_worker.get(r['pid'], 0) + r['rows']
        self.messages += 2 * len(tasks)                                 # one task and one result per partition
        return window

    @property
    def remote(self):
        """Partitions run outside the coordinator process (communication and synchronization exist)."""
        return self.pool is not None

    def _map(self, batch, tasks, calls):
        if self.pool is None:
            return [fn(*args) for fn, args in calls]
        futures = [self.pool.submit(fn, *args) for fn, args in calls]
        wait(futures)
        return [f.result() for f in futures]

    def close(self):
        cpu = None
        if self.pool is not None:
            import psutil
            cpu = 0.0
            for pid in self.worker_pids:
                try:
                    times = psutil.Process(pid).cpu_times()
                    cpu += times.user + times.system
                except psutil.Error:
                    pass
            self.pool.shutdown(wait=True)
        self.worker_cpu_seconds = cpu

    def describe(self, steady_from=0):
        def stat(name, start=steady_from):
            a = np.asarray(self.series[name][start:] if name not in ('task_bytes', 'task_pickle') else self.series[name])
            return {'mean': float(a.mean()), 'p50': float(np.median(a)), 'p95': float(np.percentile(a, 95)),
                    'total': float(a.sum())} if len(a) else None
        map_wall, compute_max = (np.asarray(self.series[k][steady_from:]) for k in ('map_wall', 'worker_compute_max'))
        return {'executor': self.cfg['executor'], 'workers': self.cfg['workers'] if self.pool else 0,
                'source': self.source, 'partitions': self.partitions, 'worker_pids': len(self.worker_pids),
                'startup_seconds': self.startup_seconds, 'worker_cpu_seconds': self.worker_cpu_seconds,
                'per_batch_seconds': {k: stat(k) for k in ('map_wall', 'worker_compute_sum', 'worker_compute_max',
                                                           'reduce')},
                'communication_and_sync_seconds': ({'mean': float((map_wall - compute_max).mean())} if len(map_wall)
                                                   and self.remote else
                                                   {'na': 'not_applicable',
                                                    'reason': 'inline: partitions run serially in the coordinator'}),
                'rows_by_worker': {str(k): v for k, v in sorted(self.rows_by_worker.items())},
                'application_messages': self.messages if self.pool is not None else 0,
                'task_payload_bytes': stat('task_bytes'), 'task_pickle_seconds': stat('task_pickle'),
                'result_payload_bytes': stat('result_bytes'),
                'definitions': {'map_wall': 'submit of all partition tasks to the last result (coordinator wait)',
                                'worker_compute': 'read + binning/counting inside the worker (psi_dev read_s + bin_s)',
                                'reduce': 'psi_dev.reduce_window: checks, integer sum, smoothing and PSI once',
                                'communication_and_sync': 'map_wall - slowest partition compute: IPC, (un)pickling, '
                                                          'scheduling and waiting',
                                'task_payload': 'pickled task arguments, sampled batches (first 20 and every 50th)'}}


# --------------------------------------------------------------------------------------------- B1d: Spark

SPARK_TOPOLOGIES = ('local', 'standalone')


class SparkEngine(MergeableEngine):
    """B1d: the same tasks, worker (`psi_dev.count_shard` over the exported store) and reducer
    (`psi_dev.reduce_window`) as B1m, with Spark as the transport: one Spark job per batch, one task per partition
    (the `psi_dev.run_spark` scheme 1x1). `topology: local` runs Spark local mode (`local[cores]`, one JVM, Python
    workers forked by PySpark) and is an engineering/correctness configuration only; `topology: standalone` attaches
    to the cluster named by the `SPARK_MASTER_URL` environment variable (AWS; not run from this repository)."""

    def __init__(self, cfg, names, ref_bytes, thresholds, prepared=None, workload=None, batches=0, run_id='run',
                 event_dir=None):
        spark_cfg = {'topology': 'local', 'cores': 2, 'workers': 1, 'cores_per_worker': 2, 'executor_memory': '1g',
                     'driver_memory': '1g', **(cfg.get('spark') or {})}
        if cfg['source'] != 'store':
            raise ValueError('Spark aggregation reads the exported psi_dev store (psi_aggregation.source: store)')
        if spark_cfg['topology'] not in SPARK_TOPOLOGIES:
            raise ValueError(f'spark.topology must be one of {SPARK_TOPOLOGIES}')
        self.spark_cfg = spark_cfg
        self.event_dir = event_dir
        super().__init__({**cfg, 'executor': 'inline'}, names, ref_bytes, thresholds, prepared=prepared,
                         workload=workload, batches=batches, run_id=run_id)
        self.cfg = cfg
        started = time.perf_counter()
        self._start_session()
        self.startup_seconds = time.perf_counter() - started

    def _start_session(self):
        import os
        from pipeline.optional import require
        SparkSession = require('pyspark.sql', 'spark', 'Spark aggregation (B1d)').SparkSession
        c = self.spark_cfg
        if c['topology'] == 'local':
            master = f"local[{int(c['cores'])}]"
            cores_max = int(c['cores'])
        else:
            master = os.environ.get('SPARK_MASTER_URL')
            if not master:
                raise RuntimeError('spark.topology standalone needs SPARK_MASTER_URL (a running cluster)')
            cores_max = int(c['workers']) * int(c['cores_per_worker'])
        conf = {'spark.master': master, 'spark.app.name': f'b1d-{self.run_id}',
                'spark.executor.processTreeMetrics.enabled': 'true', 'spark.executor.metrics.pollingInterval': '500ms',
                'spark.executor.memory': c['executor_memory'], 'spark.driver.memory': c['driver_memory'],
                'spark.pyspark.python': sys.executable, 'spark.ui.showConsoleProgress': 'false',
                'spark.speculation': 'false', 'spark.cores.max': str(cores_max),
                'spark.executor.cores': str(c['cores_per_worker']), 'spark.python.worker.reuse': 'true'}
        for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
            conf[f'spark.executorEnv.{k}'] = '1'
        self.region = os.environ.get('AWS_REGION') or os.environ.get('AWS_DEFAULT_REGION')
        self.distributed_input, self.store_source = None, 'local'
        if c['topology'] == 'standalone' and self.region:   # pyarrow's S3 client on every executor
            conf['spark.executorEnv.AWS_REGION'] = conf['spark.executorEnv.AWS_DEFAULT_REGION'] = self.region
        if c['topology'] == 'local':                   # one JVM on this host: never depend on hostname resolution
            conf['spark.driver.bindAddress'] = '127.0.0.1'
            conf['spark.driver.host'] = '127.0.0.1'
        if self.event_dir is not None:
            Path(self.event_dir).mkdir(parents=True, exist_ok=True)
            conf['spark.eventLog.enabled'] = 'true'
            conf['spark.eventLog.dir'] = Path(self.event_dir).resolve().as_uri()
        # Python workers must run this interpreter (the pinned environment), in local mode as on a cluster
        os.environ['PYSPARK_PYTHON'] = sys.executable
        os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable
        conf['spark.executorEnv.PYSPARK_PYTHON'] = sys.executable
        builder = SparkSession.builder
        for k, v in conf.items():
            builder = builder.config(k, v)
        self.spark = builder.getOrCreate()
        sc = self.spark.sparkContext
        for name in ('psi_dev.py', 'psi_spark.py'):
            sc.addPyFile(str(REPO / 'spark' / name))
        sc.addPyFile(str(REPO / 'drift_detection' / 'drift_psi.py'))
        sc.setJobGroup('b1d', 'PSI partition counts')
        store, source, self.distributed_input = executor_store(c['topology'], self.prepared, os.environ, self.run_id,
                                                               region=self.region)
        self.store_source = source
        self.broadcast = sc.broadcast((store, source, self.ref_bytes, self.thr_sha, self.names))
        self.resolved_conf = {k: v for k, v in sc.getConf().getAll()
                              if k.startswith('spark.') and 'secret' not in k.lower()}
        # warm-up: one empty job pays for the Python worker start before the first batch
        sc.parallelize([0], 1).map(lambda x: x).collect()

    @property
    def remote(self):
        return True

    def _map(self, batch, tasks, calls):
        dev, b = self.dev, self.broadcast
        groups = [[t] for t in tasks]
        results = self.spark.sparkContext.parallelize(groups, len(groups)).flatMap(
            lambda g: dev._count_group(g, b.value)).collect()
        reads = getattr(self, 'store_reads', None)
        if reads is None:
            reads = self.store_reads = {'tasks': 0, 'bytes': 0, 'read_seconds': 0.0, 'hosts': {}}
        for r in results:
            reads['tasks'] += 1
            reads['bytes'] += int(r.get('bytes_read') or 0)
            reads['read_seconds'] += float(r.get('read_s') or 0.0)
            host = str(r.get('host'))
            reads['hosts'][host] = reads['hosts'].get(host, 0) + 1
        return results

    def _rest(self, path):
        import urllib.request
        sc = self.spark.sparkContext
        with urllib.request.urlopen(f'{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/{path}', timeout=30) as fh:
            return json.load(fh)

    def close(self):
        metrics = {}
        try:
            import psi_spark
            executors = self._rest('allexecutors')
            metrics['executors'] = [{'id': e.get('id'), 'host': str(e.get('hostPort', '')).split(':')[0],
                                     'cores': e.get('totalCores'), 'tasks': e.get('totalTasks'),
                                     'duration_ms': e.get('totalDuration'), 'gc_ms': e.get('totalGCTime'),
                                     'max_memory_bytes': e.get('maxMemory'),
                                     'peak_memory_metrics': e.get('peakMemoryMetrics')} for e in executors]
            totals = psi_spark.stage_totals(self.spark, 'b1d')
            metrics['stage_totals'] = {k: getattr(totals, k) for k in totals.__dataclass_fields__}
            stages = self._rest('stages?status=complete')
            metrics['scheduler_delay_note'] = 'per-task scheduling and fetch delays are in the event log'
            metrics['jobs'] = len(self._rest('jobs'))
            metrics['stages'] = len(stages)
        except Exception as exc:                      # metrics are best effort; never hide the run
            metrics['error'] = repr(exc)
        self.spark_metrics = metrics
        started = time.perf_counter()
        self.broadcast.unpersist()
        self.spark.stop()
        self.teardown_seconds = time.perf_counter() - started
        self.worker_cpu_seconds = None

    def describe(self, steady_from=0):
        out = super().describe(steady_from)
        out.update(executor='spark', workers=self.spark_cfg['workers'] if self.spark_cfg['topology'] == 'standalone'
                   else self.spark_cfg['cores'], spark={'topology': self.spark_cfg['topology'],
                                                        'config': self.spark_cfg, 'resolved_conf': self.resolved_conf,
                                                        'metrics': getattr(self, 'spark_metrics', None),
                                                        'teardown_seconds': getattr(self, 'teardown_seconds', None),
                                                        'event_log_dir': str(self.event_dir) if self.event_dir else None})
        out['definitions']['map_wall'] = ('one Spark job per batch: parallelize + flatMap(count_shard) + collect '
                                          '(scheduling, Python worker IPC, store reads, binning)')
        reads = getattr(self, 'store_reads', None)
        staged = getattr(self, 'distributed_input', None)
        out['store_input'] = {
            'source': getattr(self, 'store_source', 'local'),
            'staging': staged,                       # None for local topology (the store is on the driver's disk)
            'reads': reads,
            # GET estimate: footer + row group per task (pyarrow ranged reads); reported, not billed data
            'get_requests_estimate': 2 * reads['tasks'] if reads and staged else None,
            'get_cost_usd_estimate': (2 * reads['tasks'] / 1000 * S3_GET_USD_PER_1000) if reads and staged else None,
            'end_to_end_note': 'staging seconds are offline (before the first batch); S3 reads are inside each '
                               "batch's map_wall and latency, as in the cold S3 runs of docs/developer/aws-spark.md"}
        return out


class MergeableMixin:
    """`observe` of the B1 monitor with merged partition counts in place of `bin_indices` + `psi_from_bins`. The
    uncertainty share, the alarm rule, the events and `psi.npy` are exactly those of `PsiMonitor.observe`."""

    def attach(self, engine):
        self.engine = engine
        if engine.thr_sha != psi_thresholds_digest(self.thresholds):
            raise ValueError('engine and monitor use different PSI thresholds')

    def observe(self, batch, output, context):
        version = context.versions.current if context is not None and hasattr(context, 'versions') else 0
        if psi_thresholds_digest(self.thresholds) != self.engine.thr_sha:
            raise RuntimeError('PSI thresholds changed: the PSI reference must stay fixed')
        window = self.engine.counts(batch, version, self.thresholds)
        stats = drift_psi.WindowStats(np.asarray(window['psi']), 0.0,
                                      float((np.asarray(output.score) < self.confidence).mean()),
                                      float('nan'), float('nan'), int(len(batch.X)))
        return self._signals(batch, stats)

    def _signals(self, batch, stats):
        fired = drift_psi.alarms(stats, self.thresholds)
        if self.psi is not None:
            self.psi[batch.t] = stats.psi
        over = [self.names[j] for j in np.flatnonzero(stats.psi > self.T)]
        for key in self.alarm_count:
            self.alarm_count[key] += bool(fired[key])
        if fired['any']:
            self.alarms.append({'t': batch.t, 'segment': batch.segment, 'psi_k': int(fired['k']),
                                'fired': [k for k in ('psi', 'flag', 'uncertain') if fired[k]]})
        return {'alarm': bool(fired['any']), 'alarm_psi': bool(fired['psi']), 'alarm_flag': bool(fired['flag']),
                'alarm_uncertain': bool(fired['uncertain']), 'psi_k': int(fired['k']), 'flag_rate': stats.flag_rate,
                'uncertain': stats.uncertain, 'psi_mean': float(np.nanmean(stats.psi)),
                'psi_max': float(np.nanmax(stats.psi)), 'features_over': over}

    def close(self):
        super().close()
        self.engine.close()


class MergeablePsiMonitor(MergeableMixin, PsiMonitor):
    """B1m: passive monitoring with mergeable aggregation."""


class AdaptiveMergeablePsiMonitor(MergeableMixin, AdaptivePsiMonitor):
    """Retraining arms with mergeable aggregation: recalibration as `AdaptivePsiMonitor` (uncertainty only)."""


def effective_mode(components, cfg):
    """The aggregation mode of a cell: the arm's `drift.aggregation` when it sets one (B1m, B1d), else
    `psi_aggregation.mode`; sequential when no monitor is enabled."""
    drift = components.get('drift') or {}
    if not drift.get('enabled'):
        return 'sequential'
    arm_mode = drift.get('aggregation')
    if arm_mode is not None and cfg.get('mode', 'sequential') not in ('sequential', arm_mode):
        raise ValueError(f"arm sets drift.aggregation={arm_mode}, configuration says psi_aggregation.mode={cfg['mode']}")
    return arm_mode or cfg.get('mode', 'sequential')
