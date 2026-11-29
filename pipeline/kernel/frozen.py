"""B0 / B0L: frozen-model inference over a workload, as separately measured phases.

- `train` (offline, P2): `pipeline.kernel.training` (moved there in M2): fit a capacity-bounded `MulticlassForest`, or
  adopt an existing artifact; refuse a model over the budget.
- `online` (P5 load, P6 warm-up, P7 steady state): the shared coordinator (`pipeline.kernel.coordinator`) replays the
  STREAM with features only. B0 enables no other component. B0L adds the label flow (delayed release into a label
  store that nothing consumes) to measure its cost; predictions must be identical to B0.
- `evaluate` (P9, post-hoc): join predictions with STREAM labels; metrics on evaluation-only rows (primary), all
  rows and per day; closed-set known/novel breakdown; an in-week reference on HOLD-sel.

Task definition for injected unseen-app drift (architecture section 0.3): B0 is **closed-set classification** over the
classes present in TRAIN. Flows of novel classes are always errors for a frozen model; they are counted separately and
excluded from the known-class metrics. Novel-class detection and class-incremental retraining are separate tasks.
"""
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.bench.measure import PhaseMeter, cores_allotted
from pipeline.bench.record import na, unavailable
from pipeline.kernel.adapters import FrozenForest, PredictionFiles, WorkloadLabelSource, WorkloadSource, hash_partition
from pipeline.kernel.coordinator import Coordinator
from pipeline.kernel.labels import LabelFlow, LabelStore
from pipeline.workload.ingest import open_stream
from pipeline.workload.reader import EvaluationLabels, LabelOracle, Workload

# Training and artifact adoption moved to pipeline/kernel/training.py in M2 (unchanged behaviour).
from pipeline.kernel.training import MODEL_FILE, MODEL_RECORD, adopt, load as _load_model, model_key, train  # noqa


def _percentiles(values_ms, min_for_p99=1000):
    if not values_ms:
        return {k: unavailable('no steady-state batches') for k in ('p50', 'p95', 'p99', 'max', 'mean')}
    a = np.asarray(values_ms)
    return {'p50': float(np.percentile(a, 50)), 'p95': float(np.percentile(a, 95)),
            'p99': float(np.percentile(a, 99)) if len(a) >= min_for_p99 else
            unavailable(f'{len(a)} steady-state batches; p99 needs >= {min_for_p99}'),
            'max': float(a.max()), 'mean': float(a.mean()), 'batches': int(len(a))}


def online(workload_path, model_dir, out_dir, run_cfg, source=None, components=None, labels_cfg=None):
    """Replay the STREAM with the frozen model on the shared coordinator. Writes predictions.npy,
    max_probability.npy, row_uid.npy and events.jsonl into out_dir; returns the online record.

    `run_cfg['ingestion']['strategy']` selects how features are obtained (pipeline.workload.ingest); `source` is the
    raw source for the raw_* strategies. With `components['labels']` (arm B0L) the label flow runs as well: planned
    labels are released into a `LabelStore` that nothing consumes, which measures its cost and must not change any
    prediction. Disabled components are never constructed.
    """
    components = components or {}
    labels_cfg = labels_cfg or {}
    out_dir = Path(out_dir)
    t = time.perf_counter()
    w = Workload(workload_path)                          # verifies every file hash (correctness, not online)
    verify_seconds = time.perf_counter() - t
    with PhaseMeter('P5_load') as load:
        model, record = _load_model(model_dir, w)
        columns = w.feature_columns(record['settings']['feature_set'])
        strategy = (run_cfg.get('ingestion') or {}).get('strategy', 'materialized_stream')
        stream = open_stream(w, columns, strategy, source=source, max_batches=run_cfg.get('max_batches'))
        batches = len(stream)
        rows = int(w.schedule[:batches, 3].sum())
        flow = None
        if components.get('labels'):
            store_dir = out_dir / 'label_store' if labels_cfg.get('backend') == 'disk' else None
            store = LabelStore(w.spec['labels']['delay_batches'],
                               partition=hash_partition(w.spec['labels']['seed'], labels_cfg.get('validation_fraction', 0.3)),
                               backend=labels_cfg.get('backend', 'memory'), directory=store_dir,
                               chunk_rows=labels_cfg.get('chunk_rows', 8192))
            flow = LabelFlow(WorkloadLabelSource(LabelOracle(w, record['settings']['task']), w), store)
        coordinator = Coordinator(WorkloadSource(stream), FrozenForest(model, record, columns),
                                  sink=PredictionFiles(out_dir, rows), labels=flow, events=out_dir / 'events.jsonl',
                                  batch_memory=run_cfg.get('batch_memory', True), retain_events=False)
    warmup = min(run_cfg.get('warmup_batches', 0), batches)
    result = coordinator.run(segments=[('P6_warmup', warmup), ('P7_online', batches - warmup)])
    if hasattr(stream, 'close'):
        stream.close()
    phases = result['phases']
    steady, spans = phases['P7_online'], result['spans']
    wall = steady['wall_seconds']
    critical = {k: spans['P7_online'][k] for k in ('read', 'infer', 'sink', 'labels')}
    critical['other'] = max(0.0, wall - sum(spans['P7_online'].values()))
    read_seconds = spans['P6_warmup']['read'] + spans['P7_online']['read']
    latency_ms = [v * 1000 for v in result['batch_seconds'][warmup:]]
    store_stats = None
    if flow is not None:
        store_stats = {**flow.store.stats(), 'digests': flow.store.digests(), 'pending_max_batches': flow.max_pending,
                       'pending_bytes_at_end': flow.pending_bytes(),
                       'validation_fraction': labels_cfg.get('validation_fraction', 0.3)}
        flow.store.close()
        if labels_cfg.get('backend') == 'disk':
            shutil.rmtree(out_dir / 'label_store', ignore_errors=True)       # derived; its size is recorded
    return {
        'phases': {'P5_load': load.record, **phases},
        'verify_seconds': verify_seconds,
        'model': {'model_key': record['model_key'], 'sha256': record['sha256']},
        'trace': {'prediction_digest': result['prediction_digest'], 'batches': batches, 'rows': rows},
        'online': {
            'flows': int(steady['flows']), 'batches': int(steady['batches']), 'warmup_batches': warmup,
            'throughput_flows_per_second': steady['flows'] / wall if wall > 0 and steady['flows'] else
            unavailable('no steady-state flows'),
            'latency_ms': _percentiles(latency_ms),
            'critical_path_seconds': critical,
            'cpu_utilization': steady['cpu_seconds'] / (wall * cores_allotted()) if wall > 0 else unavailable('zero wall'),
            'arrival': 'closed_loop (synthetic; the workload defines no arrival times)',
            'end_to_end_seconds': load.record['wall_seconds'] + phases['P6_warmup']['wall_seconds'] + wall,
            'memory_growth': _growth(result, warmup),
        },
        'ingestion': {
            'strategy': strategy, **stream.stats,
            'read_seconds_during_replay': read_seconds,
            'replay_read_throughput_flows_per_second': stream.stats['rows'] / read_seconds if read_seconds > 0 else
            unavailable('no read time'),
            'read_fraction_of_steady_wall': critical['read'] / wall if wall > 0 else unavailable('zero wall'),
            'note': 'preload (memory strategies) is inside P5_load; streaming reads are the per-batch read span',
        },
        'coordinator': {'components': result['components'], 'model_versions': result['model_versions'],
                        'updates': result['updates'], 'label_store': store_stats},
    }


def _growth(result, warmup):
    """Resident anonymous memory (Linux RssAnon; VmRSS elsewhere) from the first to the last steady-state batch, as a
    slope per batch and per 1,000 flows, plus the coordinator's own retained per-batch state."""
    series = result['batch_rss']
    if not series:
        return unavailable('per-batch memory sampling was off')
    key = 'RssAnon' if len(series['RssAnon']) and series['RssAnon'][0] >= 0 else 'VmRSS'
    values = np.asarray(series[key][warmup:], dtype=np.int64)
    rows = np.asarray(result['batch_rows'][warmup:], dtype=np.int64)
    if len(values) < 2:
        return unavailable('fewer than two steady-state batches')
    batches, flows = len(values) - 1, int(rows[1:].sum())
    delta = int(values[-1] - values[0])
    retained = sum(a.itemsize * len(a) for a in [result['batch_seconds'], result['batch_rows'], *series.values()])
    return {'metric': key, 'first_bytes': int(values[0]), 'last_bytes': int(values[-1]), 'max_bytes': int(values.max()),
            'delta_bytes': delta, 'slope_bytes_per_batch': delta / batches,
            'slope_bytes_per_1k_flows': delta / max(flows, 1) * 1000,
            'coordinator_retained_bytes': int(retained),
            'coordinator_retained_bytes_per_batch': int(retained / len(result['batch_rows']))}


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
