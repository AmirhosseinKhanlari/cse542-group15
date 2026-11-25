"""Training-free local worker experiment. The adaptive coordinator is not implemented."""
# Set before importing NumPy, sklearn or Arrow, including in spawn children.
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import psutil
import pyarrow.parquet as pq
from threadpoolctl import threadpool_info

from drift_detection import drift_psi as psi
from experiments.bounded_replay import REFERENCE, REFERENCE_HASH, THRESHOLDS_HASH, digest
from pipeline.parallel_replay import Task, dispatch_batch, init_worker, reduce_batch, row_digest, sha
from pipeline.partitioning import FEATURE_COLUMNS
from pipeline.reserve import check_not_reserved
from pipeline.app_groups import AppGroups

MODEL = Path('results/app_disjoint.joblib')
MODEL_HASH = '1a668fc29a220387d59aeeb56e7f56c64c8fe1fb10702292e72f460ed2bec027'
BASELINE = Path('results/bounded_memory_profile_20261125/events.jsonl')
DATA_HASH = 'a104b8b592d869a2542a1e56eeba86c07d1815cb3509ee75a9850673a663e72c'
PLAN_HASH = '94eaae926fb196bd76c608b4c36272655e3c52a0357ee9ad82ba0204ddb775ab'


def run(store, out, workers):
    if os.environ.get('CSE542_ALLOW_FINAL_TEST'):
        raise ValueError('reserve override is not allowed')
    if workers not in (0,1,2,4,8):
        raise ValueError('worker count must be 0, 1, 2, 4 or 8')
    # Conservative preflight, not a proof of future available RAM. One model is ~1.2 GiB on disk;
    # reserve 1.7 GiB per loading process plus the separately approved 4 GiB OS reserve.
    available = psutil.virtual_memory().available
    required = (4 + 1.7 * max(1,workers)) * 2**30
    if available < required:
        raise RuntimeError(f'memory admission refused: available={available/2**30:.2f} GiB; required={required/2**30:.2f} GiB')
    store, out = Path(store), Path(out)
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads((store/'manifest.json').read_text())
    if (manifest['data_sha256'], manifest['plan_sha256'], manifest['schema']) != (DATA_HASH, PLAN_HASH, list(FEATURE_COLUMNS)):
        raise ValueError('store provenance mismatch')
    refpath, thrpath = REFERENCE/'reference.json', REFERENCE/'thresholds.json'
    if sha(MODEL)!=MODEL_HASH or sha(refpath)!=REFERENCE_HASH or sha(thrpath)!=THRESHOLDS_HASH:
        raise ValueError('model/reference/threshold hash mismatch')
    reference = json.loads(refpath.read_text())
    thresholds = psi.Thresholds(**json.loads(thrpath.read_text()))
    groups = AppGroups.load('splits/app_groups_v3.json')
    original = [json.loads(line) for line in BASELINE.open()]
    if len(original) != len(manifest['batches']):
        raise ValueError('baseline length mismatch')
    start = time.perf_counter()
    initargs = (str(MODEL), MODEL_HASH, str(refpath), REFERENCE_HASH, THRESHOLDS_HASH, tuple(FEATURE_COLUMNS))
    pool = None
    if workers:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'), initializer=init_worker, initargs=initargs)
    else:
        init_worker(*initargs)
    startup = time.perf_counter() - start
    timings = {'dispatch_and_wait_seconds': 0., 'reduce_seconds': 0., 'verify_seconds': 0.,
               'task_bytes': 0, 'result_bytes': 0, 'worker_read_seconds': 0.,
               'worker_inference_seconds': 0., 'worker_bin_seconds': 0.}
    max_worker_rss = 0; max_sum_rss = 0; count = 0; events = []
    start = time.perf_counter()
    try:
        for b in manifest['batches']:
            before = time.perf_counter()
            path, side = store / b['worker_file'], store / b['sidecar_file']
            if sha(path)!=b['worker_sha256'] or sha(side)!=b['sidecar_sha256']:
                raise ValueError('store shard checksum mismatch')
            metadata = pq.ParquetFile(side).read(columns=['id','cap'],use_threads=False)
            caps = metadata['cap'].to_pylist()
            check_not_reserved(caps)
            if not set(caps) <= groups.replay:
                raise ValueError('sidecar includes non-replay captures')
            ids = metadata['id'].to_numpy()
            tasks = [Task('original-development', b['batch_id'], v['part'], str(path), v['offset'], v['rows'],
                          v['row_hash'], b['worker_sha256'], MODEL_HASH, REFERENCE_HASH, THRESHOLDS_HASH)
                     for v in b['parts']]
            if row_digest(ids) != original[b['batch_id']]['row_ids']:
                raise ValueError('source plan identity mismatch')
            timings['verify_seconds'] += time.perf_counter() - before
            before = time.perf_counter()
            mapped, ipc = dispatch_batch(tasks, pool, max_outstanding=max(1, workers))
            timings['dispatch_and_wait_seconds'] += time.perf_counter() - before
            before = time.perf_counter()
            result = reduce_batch(tasks, mapped, reference, thresholds)
            timings['reduce_seconds'] += time.perf_counter() - before
            exp = original[b['batch_id']]; detector = exp['row']['detector']
            if (not np.array_equal(result['ids'], ids) or digest(result['probabilities']) != exp['probabilities'] or
                    digest(result['probabilities'] > .2) != exp['predictions'] or
                    not np.array_equal(result['psi'], np.asarray(detector['psi']), equal_nan=True) or
                    result['alarms']['any'] != detector['alarm'] or result['alarms']['psi'] != detector['psi_alarm'] or
                    result['alarms']['flag'] != detector['flag_alarm'] or result['alarms']['uncertain'] != detector['unc_alarm'] or
                    result['flag_rate'] != detector['flag_rate'] or result['uncertain'] != detector['uncertain']):
                raise AssertionError(f'behavioral mismatch in batch {b["batch_id"]}')
            events.append({'batch': b['batch_id'], 'row_ids': row_digest(result['ids']),
                           'probabilities': digest(result['probabilities']),
                           'predictions': digest(result['probabilities'] > .2),
                           'histograms': [digest(c) for c in result['counts']],
                           'psi': result['psi'].tolist(), 'alarms': result['alarms'],
                           'flag_rate': result['flag_rate'], 'uncertain': result['uncertain'],
                           'model_sha256': MODEL_HASH, 'reference_sha256': REFERENCE_HASH,
                           'thresholds_sha256': THRESHOLDS_HASH})
            count += len(ids)
            for k,v in ipc.items(): timings[k] += v
            for r in mapped:
                timings['worker_read_seconds'] += r.read_seconds
                timings['worker_inference_seconds'] += r.inference_seconds
                timings['worker_bin_seconds'] += r.bin_seconds
            rss = [p.memory_info().rss for p in psutil.Process().children(recursive=True) if p.is_running()]
            max_worker_rss = max([max_worker_rss] + rss)
            max_sum_rss = max(max_sum_rss, psutil.Process().memory_info().rss + sum(rss))
    finally:
        if pool: pool.shutdown(wait=True, cancel_futures=True)
    elapsed = time.perf_counter() - start
    summary = {'mode': 'direct' if not workers else 'spawn_pool', 'workers': workers, 'batches': len(manifest['batches']),
               'rows': count, 'wall_seconds': elapsed, 'pool_constructor_seconds': startup,
               'flows_per_second': count/elapsed, 'max_worker_rss': max_worker_rss, 'concurrent_sum_rss': max_sum_rss,
               'timings': timings, 'threadpools_parent': threadpool_info(), 'model_sha256': MODEL_HASH,
               'store_manifest_sha256': sha(store/'manifest.json'), 'baseline_sha256': sha(BASELINE),
               'limitations': ['training-free; no label-release or adaptive policy', 'RSS sampled at batch boundaries',
                               'pool constructor time excludes lazy worker startup; first-batch wall includes it',
                               'sum of RSS can double-count shared pages', 'IPC bytes are pickle payload sizes only']}
    out.mkdir(parents=True, exist_ok=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (out/'events.jsonl').open('x') as stream:
        for event in events:
            stream.write(json.dumps(event,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store',required=True); p.add_argument('--output',required=True); p.add_argument('--workers',type=int,default=0)
    args=p.parse_args(); run(args.store,args.output,args.workers)
