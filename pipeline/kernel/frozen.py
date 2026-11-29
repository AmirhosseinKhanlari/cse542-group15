"""B0: frozen-model inference over a workload, as three separately measured phases.

- `train` (offline, P2): fit a capacity-bounded `MulticlassForest` on TRAIN hash ranks < train_rows; refuse it if it
  exceeds the model budget; save it as an immutable, hash-named artifact shared by every arm that uses this model.
- `online` (P5 load, P6 warm-up, P7 steady state): replay the STREAM with `StreamReader` (features only), predict,
  stream predictions to disk. No label is opened.
- `evaluate` (P9, post-hoc): join predictions with STREAM labels; metrics on evaluation-only rows (primary), all
  rows and per day; closed-set known/novel breakdown; an in-week reference on HOLD-sel.

Task definition for injected unseen-app drift (docs/plans/pipeline-ablation-architecture.md section 6.7): B0 is
**closed-set classification** over the classes present in TRAIN. Flows of novel classes are always errors for a
frozen model; they are counted separately and excluded from the known-class metrics. Novel-class detection and
class-incremental retraining are separate tasks for later arms.
"""
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.bench.measure import PhaseMeter, cores_allotted
from pipeline.bench.record import na, unavailable
from pipeline.kernel.model import MulticlassForest
from pipeline.provenance import file_sha256
from pipeline.workload.ingest import open_stream
from pipeline.workload.reader import EvaluationLabels, Workload
from pipeline.workload.spec import sha256_json

MODEL_FILE, MODEL_RECORD = 'model.joblib', 'model.json'
MODEL_CODE = ('pipeline/kernel/model.py', 'pipeline/kernel/frozen.py', 'pipeline/classifier.py',
              'pipeline/update_strategies.py')


def model_key(workload, model_cfg):
    """Identity of a trained model: workload content, schema, model settings and the model code."""
    from pipeline.provenance import REPO
    code = {name: file_sha256(REPO / name) for name in MODEL_CODE}
    settings = {k: model_cfg[k] for k in ('task', 'feature_set', 'train_rows', 'seed', 'n_estimators', 'params')}
    return sha256_json({'content_id': workload.manifest['content_id'], 'schema_id': workload.schema_id,
                        'model': settings, 'code': code})


def train(workload_path, model_cfg, artifacts_root):
    """Returns the model record; reuses an existing artifact with the same key."""
    w = Workload(workload_path)
    key = model_key(w, model_cfg)
    final = Path(artifacts_root) / 'models' / key
    if (final / MODEL_RECORD).exists():
        record = json.loads((final / MODEL_RECORD).read_text())
        if file_sha256(final / MODEL_FILE) != record['sha256']:
            raise ValueError(f'model artifact {final} is corrupt')
        budget = model_cfg.get('max_model_bytes')         # the budget is a property of the run, not of the artifact
        if budget is not None and record['memory']['pickle_bytes'] > budget:
            from pipeline.kernel.model import ModelBudgetError
            raise ModelBudgetError(f"model is {record['memory']['pickle_bytes']} bytes, budget {budget}")
        return {**record, 'reused': True, 'path': str(final)}
    columns = w.feature_columns(model_cfg['feature_set'])
    classes = w.label_space(model_cfg['task'])
    with PhaseMeter('P2_train') as phase:
        t = time.perf_counter()
        _, X, y = w.offline_role('TRAIN', columns, model_cfg['task'], max_rank=model_cfg['train_rows'])
        read_seconds = time.perf_counter() - t
        model = MulticlassForest(classes, random_state=model_cfg['seed'], n_estimators=model_cfg['n_estimators'],
                                 n_jobs=model_cfg.get('n_jobs', 1), **model_cfg['params'])
        model.fit_frame(pd.DataFrame(X, columns=columns), y)
        fit_rows = len(y)
        del X, y
        memory = model.check_budget(model_cfg.get('max_model_bytes'))
    final.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'.{key}.partial-', dir=final.parent))
    model.save(work / MODEL_FILE)
    record = {'record_kind': 'model', 'schema_version': 1, 'model_key': key, 'sha256': file_sha256(work / MODEL_FILE),
              'workload_id': w.workload_id, 'content_id': w.manifest['content_id'], 'schema_id': w.schema_id,
              'settings': model_cfg, 'train_rows': fit_rows, 'trained_classes': list(model.trained_classes),
              'memory': memory, 'read_seconds': read_seconds, 'fit_seconds': model.training_seconds,
              'phase': phase.record}
    (work / MODEL_RECORD).write_text(json.dumps(record, indent=1, allow_nan=False) + '\n')
    os.chmod(work, 0o755)
    if final.exists():                       # another run finished it first: keep theirs, drop ours
        shutil.rmtree(work)
        return train(workload_path, model_cfg, artifacts_root)
    os.rename(work, final)
    return {**record, 'reused': False, 'path': str(final)}


def _load_model(model_dir, workload):
    record = json.loads((Path(model_dir) / MODEL_RECORD).read_text())
    if file_sha256(Path(model_dir) / MODEL_FILE) != record['sha256']:
        raise ValueError('model artifact hash mismatch')
    if record['schema_id'] != workload.schema_id or record['content_id'] != workload.manifest['content_id']:
        raise ValueError('model was trained on a different workload or feature schema')
    return MulticlassForest.load(Path(model_dir) / MODEL_FILE), record


def _percentiles(values_ms, min_for_p99=1000):
    if not values_ms:
        return {k: unavailable('no steady-state batches') for k in ('p50', 'p95', 'p99', 'max', 'mean')}
    a = np.asarray(values_ms)
    return {'p50': float(np.percentile(a, 50)), 'p95': float(np.percentile(a, 95)),
            'p99': float(np.percentile(a, 99)) if len(a) >= min_for_p99 else
            unavailable(f'{len(a)} steady-state batches; p99 needs >= {min_for_p99}'),
            'max': float(a.max()), 'mean': float(a.mean()), 'batches': int(len(a))}


def online(workload_path, model_dir, out_dir, run_cfg, source=None):
    """Replay the STREAM with the frozen model. Writes predictions.npy, max_probability.npy, row_uid.npy and
    events.jsonl into out_dir. Returns the online record. `run_cfg['ingestion']['strategy']` selects how features
    are obtained (pipeline.workload.ingest); `source` is the raw source for the raw_* strategies."""
    out_dir = Path(out_dir)
    t = time.perf_counter()
    w = Workload(workload_path)                          # verifies every file hash (correctness, not online)
    verify_seconds = time.perf_counter() - t
    with PhaseMeter('P5_load') as load:
        model, record = _load_model(model_dir, w)
        columns = w.feature_columns(record['settings']['feature_set'])
        strategy = (run_cfg.get('ingestion') or {}).get('strategy', 'materialized_stream')
        reader = open_stream(w, columns, strategy, source=source, max_batches=run_cfg.get('max_batches'))
    batches = len(reader)
    rows = int(w.schedule[:batches, 3].sum())
    preds = np.lib.format.open_memmap(out_dir / 'predictions.npy', mode='w+', dtype=np.int16, shape=(rows,))
    maxp = np.lib.format.open_memmap(out_dir / 'max_probability.npy', mode='w+', dtype=np.float32, shape=(rows,))
    uids = np.lib.format.open_memmap(out_dir / 'row_uid.npy', mode='w+', dtype=np.uint32, shape=(rows,))
    warmup = min(run_cfg.get('warmup_batches', 0), batches)
    spans = {'P6_warmup': {'read': 0.0, 'infer': 0.0, 'sink': 0.0}, 'P7_online': {'read': 0.0, 'infer': 0.0, 'sink': 0.0}}
    latency_ms, phases = [], {}
    digest = hashlib.sha256()
    iterator = iter(reader)
    with (out_dir / 'events.jsonl').open('x') as events:
        for name, count in (('P6_warmup', warmup), ('P7_online', batches - warmup)):
            with PhaseMeter(name) as meter:
                flows = 0
                for _ in range(count):
                    t0 = time.perf_counter()
                    batch = next(iterator)
                    t1 = time.perf_counter()
                    pred, prob = model.predict_global(pd.DataFrame(batch.X, columns=columns))
                    t2 = time.perf_counter()
                    end = batch.offset + len(pred)
                    preds[batch.offset:end], maxp[batch.offset:end], uids[batch.offset:end] = pred, prob, batch.row_uid
                    batch_digest = hashlib.sha256(pred.astype('<i2').tobytes()).hexdigest()
                    digest.update(bytes.fromhex(batch_digest))
                    events.write(json.dumps({'t': batch.t, 'day': batch.day, 'rows': len(pred), 'phase': name,
                                             'prediction_sha256': batch_digest,
                                             'seconds': {'read': t1 - t0, 'infer': t2 - t1}}) + '\n')
                    t3 = time.perf_counter()
                    spans[name]['read'] += t1 - t0
                    spans[name]['infer'] += t2 - t1
                    spans[name]['sink'] += t3 - t2
                    flows += len(pred)
                    if name == 'P7_online':
                        latency_ms.append((t3 - t0) * 1000)
                meter.extra.update(flows=flows, batches=count)
            phases[name] = meter.record
    for a in (preds, maxp, uids):
        a.flush()
    if hasattr(reader, 'close'):
        reader.close()
    read_seconds = spans['P6_warmup']['read'] + spans['P7_online']['read']
    steady = phases['P7_online']
    wall = steady['wall_seconds']
    critical = spans['P7_online']
    critical['other'] = max(0.0, wall - sum(critical.values()))
    return {
        'phases': {'P5_load': load.record, **phases},
        'verify_seconds': verify_seconds,
        'model': {'model_key': record['model_key'], 'sha256': record['sha256']},
        'trace': {'prediction_digest': digest.hexdigest(), 'batches': batches, 'rows': rows},
        'online': {
            'flows': int(steady['flows']), 'batches': int(steady['batches']), 'warmup_batches': warmup,
            'throughput_flows_per_second': steady['flows'] / wall if wall > 0 and steady['flows'] else
            unavailable('no steady-state flows'),
            'latency_ms': _percentiles(latency_ms),
            'critical_path_seconds': critical,
            'cpu_utilization': steady['cpu_seconds'] / (wall * cores_allotted()) if wall > 0 else unavailable('zero wall'),
            'arrival': 'closed_loop (synthetic; the workload defines no arrival times)',
            'end_to_end_seconds': load.record['wall_seconds'] + phases['P6_warmup']['wall_seconds'] + wall,
        },
        'ingestion': {
            'strategy': strategy, **reader.stats,
            'read_seconds_during_replay': read_seconds,
            'replay_read_throughput_flows_per_second': reader.stats['rows'] / read_seconds if read_seconds > 0 else
            unavailable('no read time'),
            'read_fraction_of_steady_wall': critical['read'] / wall if wall > 0 else unavailable('zero wall'),
            'note': 'preload (memory strategies) is inside P5_load; streaming reads are the per-batch read span',
        },
    }


def _metrics(y, pred, labels=None):
    from sklearn.metrics import precision_recall_fscore_support
    if len(y) == 0:
        return {k: na('no rows') for k in ('rows', 'accuracy', 'macro_precision', 'macro_recall', 'macro_f1')}
    labels = np.unique(y) if labels is None else labels
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, average='macro', zero_division=0)
    return {'rows': int(len(y)), 'accuracy': float((y == pred).mean()), 'macro_precision': float(p),
            'macro_recall': float(r), 'macro_f1': float(f), 'classes_in_truth': int(len(labels))}


def evaluate(workload_path, run_dir, model_dir):
    """Post-hoc quality. Returns the quality record (never computed in the online process)."""
    run_dir = Path(run_dir)
    w = Workload(workload_path, verify=False)            # verified by the online phase of this run
    model, record = _load_model(model_dir, w)
    task = record['settings']['task']
    with PhaseMeter('P9_evaluate') as phase:
        labels = EvaluationLabels(w, task)
        pred = np.load(run_dir / 'predictions.npy')
        uid = np.load(run_dir / 'row_uid.npy')
        n = len(pred)
        if not np.array_equal(uid, labels.row_uid[:n]):
            raise ValueError('predictions are not aligned with the STREAM label order')
        y, eligible, day = labels.y[:n], labels.eligible[:n], labels.day[:n]
        evaluation = ~eligible
        known = np.isin(y, record['trained_classes'])
        quality = {
            'task': task, 'task_definition': 'closed_set (classes present in TRAIN); novel classes always wrong',
            'primary_rows': 'STREAM evaluation-only rows (never label-eligible)',
            'evaluation_only': _metrics(y[evaluation], pred[evaluation]),
            'evaluation_only_known_classes': _metrics(y[evaluation & known], pred[evaluation & known]),
            'all_stream_rows': _metrics(y, pred),
            'novel_class': {'rows_evaluation_only': int((evaluation & ~known).sum()),
                            'share_evaluation_only': float((evaluation & ~known).mean() / max(evaluation.mean(), 1e-12))
                            if evaluation.any() else na('no evaluation rows'),
                            'classes': sorted(int(c) for c in np.unique(y[~known])),
                            'note': 'closed-set: a frozen model cannot predict a class absent from TRAIN'},
            'per_day': {d: _metrics(y[evaluation & (day == d)], pred[evaluation & (day == d)]) for d in labels.days},
        }
        if 'HOLD' in w.spec['roles']:
            _, Xh, yh = w.offline_role('HOLD', w.feature_columns(record['settings']['feature_set']), task,
                                       where=('is_null', False))
            if len(yh):
                ph, _ = model.predict_global(pd.DataFrame(Xh, columns=w.feature_columns(record['settings']['feature_set'])))
                quality['reference_hold_sel'] = {**_metrics(yh, ph),
                                                 'note': 'in-week reference (HOLD day, model-selection split), post-hoc'}
            else:
                quality['reference_hold_sel'] = na('HOLD-sel is empty')
        else:
            quality['reference_hold_sel'] = na('workload has no HOLD role')
    return {'quality': quality, 'phase': phase.record}
