"""Local worker protocol and reducer. No policy decisions or labels are sent to workers."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
import pickle
from concurrent.futures import FIRST_COMPLETED, wait

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from drift_detection import drift_psi as psi
from pipeline.classifier import BaselineClassifier
from pipeline.update_strategies import forest_probability


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def row_digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest()


@dataclass(frozen=True)
class Task:
    run_id: str
    batch_id: int
    part: int
    path: str
    offset: int
    rows: int
    row_hash: str
    file_hash: str
    model_hash: str
    reference_hash: str
    thresholds_hash: str
    decision_threshold: float = .2
    confidence: float = .8
    model_path: str = ''
    model_version: int = 0


@dataclass
class Result:
    task: Task
    row_ids: np.ndarray
    probabilities: np.ndarray
    counts: list
    flagged: int
    uncertain: int
    read_seconds: float
    inference_seconds: float
    bin_seconds: float


_STATE = None


def init_worker(model_path, model_hash, reference_path, reference_hash, thresholds_hash, feature_names):
    """Spawn initializer: private model per worker, validated against immutable artifact hashes."""
    global _STATE
    threadpool_limits(limits=1)
    if sha(model_path) != model_hash or sha(reference_path) != reference_hash:
        raise ValueError('worker model/reference digest mismatch')
    ref = json.loads(Path(reference_path).read_text())
    _STATE = {'model': None, 'model_hash': None, 'model_version': 0, 'reference': ref,
              'reference_hash': reference_hash, 'thresholds_hash': thresholds_hash, 'features': tuple(feature_names)}
    _load_model(model_path, model_hash)


def _load_model(path, expected_hash):
    """Load an immutable, trusted coordinator-published classifier, or leave the prior version intact."""
    if not path or sha(path) != expected_hash:
        raise ValueError('worker model digest mismatch')
    classifier = BaselineClassifier.load(path)
    if tuple(classifier.feature_names) != _STATE['features']:
        raise ValueError('worker feature schema mismatch')
    model = classifier.model
    model.set_params(n_jobs=1)
    _STATE['model'], _STATE['model_hash'] = model, expected_hash


def map_partition(task):
    if _STATE is None:
        raise RuntimeError('worker has not been initialized')
    state = _STATE
    if (task.reference_hash, task.thresholds_hash) != (state['reference_hash'], state['thresholds_hash']):
        raise ValueError('worker version mismatch')
    if task.model_version < state['model_version']:
        raise ValueError('stale model version')
    if task.model_version == state['model_version'] and task.model_hash != state['model_hash']:
        raise ValueError('model hash changed without version increment')
    if task.model_version > state['model_version']:
        _load_model(task.model_path, task.model_hash)
        state['model_version'] = task.model_version
    start = time.perf_counter()
    if sha(task.path) != task.file_hash:
        raise ValueError('worker input file digest mismatch')
    table = pq.ParquetFile(task.path).read_row_group(task.part, columns=['id', 'x'], use_threads=False)
    ids = table['id'].to_numpy()
    if len(ids) != task.rows or row_digest(ids) != task.row_hash:
        raise ValueError('worker row identity mismatch')
    x = np.frombuffer(b''.join(table['x'].to_pylist()), dtype=np.float32).reshape(len(ids), len(state['features']))
    read = time.perf_counter() - start
    start = time.perf_counter()
    model = state['model']
    probabilities = forest_probability(model, x, n_jobs=1)[:, list(model.classes_).index(1)]
    inference = time.perf_counter() - start
    start = time.perf_counter()
    bins = psi.bin_indices(state['reference'], pd.DataFrame(x, columns=state['features']))
    counts = [np.bincount(bins[bins[:, j] >= 0, j], minlength=len(r['expected'])).astype(np.int64)
              for j, r in enumerate(state['reference'].values())]
    bin_time = time.perf_counter() - start
    return Result(task, ids, probabilities, counts, int((probabilities > task.decision_threshold).sum()),
                  int((np.maximum(probabilities, 1 - probabilities) < task.confidence).sum()), read, inference, bin_time)


def reduce_batch(tasks, results, reference, thresholds):
    """Reject malformed and stale results; restore ordinal order then finalize PSI exactly once."""
    if not tasks or len(results) != len(tasks):
        raise ValueError('missing partitions')
    by_id = {r.task.part: r for r in results}
    if len(by_id) != len(results) or set(by_id) != {t.part for t in tasks}:
        raise ValueError('duplicate or unexpected partitions')
    first = tasks[0]
    expected_offset = 0
    for task in tasks:
        if (task.run_id, task.batch_id, task.model_version, task.model_hash, task.reference_hash, task.thresholds_hash,
            task.decision_threshold, task.confidence) != (first.run_id, first.batch_id, first.model_version, first.model_hash,
            first.reference_hash, first.thresholds_hash, first.decision_threshold, first.confidence):
            raise ValueError('batch has inconsistent versions or parameters')
        r = by_id[task.part]
        if r.task != task or task.offset != expected_offset or len(r.row_ids) != task.rows or len(r.probabilities) != task.rows:
            raise ValueError('partition identity, order or length mismatch')
        if row_digest(r.row_ids) != task.row_hash:
            raise ValueError('result row identity mismatch')
        expected_offset += task.rows
    counts = [np.zeros(len(r['expected']), dtype=np.int64) for r in reference.values()]
    for task in tasks:
        r = by_id[task.part]
        if len(r.counts) != len(counts):
            raise ValueError('histogram feature count mismatch')
        for target, part in zip(counts, r.counts):
            if part.dtype != np.int64 or part.shape != target.shape or (part < 0).any():
                raise ValueError('invalid histogram')
            target += part
    values = np.array([psi.psi(np.asarray(r['expected']), psi._smooth(c)) if c.any() else np.nan
                       for c, r in zip(counts, reference.values())])
    ids = np.concatenate([by_id[t.part].row_ids for t in tasks])
    probs = np.concatenate([by_id[t.part].probabilities for t in tasks])
    if len(np.unique(ids)) != len(ids):
        raise ValueError('duplicate row identity across partitions')
    flags = sum(r.flagged for r in results); uncertain = sum(r.uncertain for r in results)
    if flags != int((probs > first.decision_threshold).sum()) or uncertain != int((np.maximum(probs,1-probs) < first.confidence).sum()):
        raise ValueError('prediction aggregate mismatch')
    stats = psi.WindowStats(values, flags / len(probs), uncertain / len(probs), np.nan, np.nan, len(probs))
    return {'ids': ids, 'probabilities': probs, 'counts': counts, 'psi': values, 'alarms': psi.alarms(stats, thresholds),
            'flag_rate': stats.flag_rate, 'uncertain': stats.uncertain}


def dispatch_batch(tasks, executor=None, max_outstanding=1):
    """One batch in flight; at most max_workers tasks outstanding. Return results and payload counts."""
    if executor is None:
        results = [map_partition(t) for t in tasks]
    else:
        if not isinstance(max_outstanding, int) or max_outstanding < 1:
            raise ValueError('max_outstanding must be a positive integer')
        # A bounded submit loop; never queues more than the pool's explicitly configured size.
        pending, results, remaining = {}, [], iter(tasks)
        for _ in range(max_outstanding):
            task = next(remaining, None)
            if task is not None:
                pending[executor.submit(map_partition, task)] = task
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                del pending[future]
                results.append(future.result())
                task = next(remaining, None)
                if task is not None:
                    pending[executor.submit(map_partition, task)] = task
    return results, {'task_bytes': sum(len(pickle.dumps(t, protocol=5)) for t in tasks),
                     'result_bytes': sum(len(pickle.dumps(r, protocol=5)) for r in results)}
