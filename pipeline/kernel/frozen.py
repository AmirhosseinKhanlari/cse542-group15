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


# Instrumentation levels (run.instrumentation). Workload semantics never change between levels; only what is sampled.
LEVELS = {'L0': {'batch_memory': False, 'meter_interval': 0.2,
                 'description': 'phase timing and resource accounting only (no per-batch /proc reads, 200 ms RSS '
                                'sampling)'},
          'L1': {'batch_memory': True, 'meter_interval': 0.02,
                 'description': 'standard: per-batch spans, resident memory and signals (default; M1-M5 behaviour)'},
          'L2': {'batch_memory': True, 'meter_interval': 0.02,
                 'description': 'L1 + diagnostic evidence files: consumed label IDs and gate validation predictions '
                                'per retraining attempt'}}


def _percentiles(values_ms, min_for_p99=1000):
    if not values_ms:
        return {k: unavailable('no steady-state batches') for k in ('p50', 'p95', 'p99', 'max', 'mean')}
    a = np.asarray(values_ms)
    return {'p50': float(np.percentile(a, 50)), 'p95': float(np.percentile(a, 95)),
            'p99': float(np.percentile(a, 99)) if len(a) >= min_for_p99 else
            unavailable(f'{len(a)} steady-state batches; p99 needs >= {min_for_p99}'),
            'max': float(a.max()), 'mean': float(a.mean()), 'batches': int(len(a))}


def online(workload_path, model_dir, out_dir, run_cfg, source=None, components=None, labels_cfg=None, monitor_dir=None,
           drift_cfg=None, retraining_cfg=None, validation_cfg=None, runtime=None, aggregation_cfg=None,
           prepared_dir=None, retrieval_cfg=None):
    """Replay the STREAM with the frozen model on the shared coordinator. Writes predictions.npy,
    max_probability.npy, row_uid.npy and events.jsonl into out_dir; returns the online record.

    `run_cfg['ingestion']['strategy']` selects how features are obtained (pipeline.workload.ingest); `source` is the
    raw source for the raw_* strategies. With `components['labels']` (arm B0L) the label flow runs as well: planned
    labels are released into a `LabelStore` that nothing consumes, which measures its cost and must not change any
    prediction. Disabled components are never constructed. With `components['retraining']` (M4: B2, B2r, B3, B4u,
    B4, B-orc) the policy, the full-refit updater (`pipeline.kernel.adapt`) and the base training data are attached,
    and the drift monitor recalibrates its uncertainty threshold after every deployed update.
    """
    components = components or {}
    labels_cfg = labels_cfg or {}
    out_dir = Path(out_dir)
    level = run_cfg.get('instrumentation', 'L1')                 # L0 minimal, L1 standard (default), L2 diagnostic
    if level not in LEVELS:
        raise ValueError(f'run.instrumentation must be one of {sorted(LEVELS)}')
    if level == 'L2' and (components.get('retraining') or {}).get('enabled'):
        retraining_cfg = {**(retraining_cfg or {}), 'evidence_dir': str(out_dir / 'retraining')}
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
        retraining = bool((components.get('retraining') or {}).get('enabled'))
        delay = w.spec['labels']['delay_batches']
        if labels_cfg.get('delay_days') is not None:                       # M5: delay in synthetic days
            from pipeline.kernel.labels import days_to_batches
            delay = days_to_batches(labels_cfg['delay_days'], w.schedule[:batches])
        if components.get('labels'):
            store_dir = out_dir / 'label_store' if labels_cfg.get('backend') == 'disk' else None
            store = LabelStore(delay,
                               partition=hash_partition(w.spec['labels']['seed'], labels_cfg.get('validation_fraction', 0.3)),
                               backend=labels_cfg.get('backend', 'memory'), directory=store_dir,
                               chunk_rows=labels_cfg.get('chunk_rows', 8192))
            flow = LabelFlow(WorkloadLabelSource(LabelOracle(w, record['settings']['task'], delay=delay), w,
                                                 origin_groups=retraining), store)
        psi = None
        if (components.get('drift') or {}).get('enabled'):
            from pipeline.kernel import monitor as psi_monitor       # imported only when the monitor is enabled
            reference, thresholds, calibration = psi_monitor.load(monitor_dir)
            if calibration['provenance']['model_sha256'] != record['sha256'] or \
                    calibration['provenance']['content_id'] != w.manifest['content_id']:
                raise ValueError('monitor calibration belongs to another model or workload')
            mode = 'sequential'
            if aggregation_cfg:
                from pipeline.kernel.aggregation import effective_mode
                mode = effective_mode(components, aggregation_cfg)
            if mode in ('mergeable', 'distributed'):
                from pipeline.kernel import aggregation           # imported only for mergeable aggregation (M5)
                from pipeline.kernel.recalibrate import AdaptivePsiMonitor, Recalibrator
                if retraining:
                    psi = aggregation.AdaptiveMergeablePsiMonitor(
                        reference, thresholds, columns, drift_cfg['confidence'],
                        Recalibrator(w, columns, reference, thresholds, drift_cfg,
                                     holdout_check=drift_cfg.get('recalibration_holdout_check', True)),
                        psi_file=out_dir / 'psi.npy', batches=batches)
                else:
                    psi = aggregation.MergeablePsiMonitor(reference, thresholds, columns, drift_cfg['confidence'],
                                                          psi_file=out_dir / 'psi.npy', batches=batches)
                engine_args = (aggregation_cfg, columns, (Path(monitor_dir) / 'reference.json').read_bytes(), thresholds)
                if mode == 'distributed':                                     # B1d: Spark (local mode or a cluster)
                    psi.attach(aggregation.SparkEngine(*engine_args, prepared=prepared_dir, workload=w,
                                                       batches=batches, run_id=out_dir.name,
                                                       event_dir=out_dir / 'spark-events'))
                else:
                    psi.attach(aggregation.MergeableEngine(*engine_args, prepared=prepared_dir, workload=w,
                                                           batches=batches, run_id=out_dir.name))
            elif retraining:
                from pipeline.kernel.recalibrate import AdaptivePsiMonitor, Recalibrator
                psi = AdaptivePsiMonitor(reference, thresholds, columns, drift_cfg['confidence'],
                                         Recalibrator(w, columns, reference, thresholds, drift_cfg,
                                                      holdout_check=drift_cfg.get('recalibration_holdout_check', True)),
                                         psi_file=out_dir / 'psi.npy', batches=batches)
            else:
                psi = psi_monitor.PsiMonitor(reference, thresholds, columns, drift_cfg['confidence'],
                                             psi_file=out_dir / 'psi.npy', batches=batches)
        backend = None
        if (components.get('retrieval') or {}).get('enabled'):
            backend, psi = _retrieval(w, columns, psi, retrieval_cfg or {}, out_dir, rows)   # M5/M6: Rk
        policy = updater = history = adaptation = None
        if retraining:
            from pipeline.kernel import adapt                        # imported only when retraining is enabled
            model_adapter = adapt.RetrainableForest(model, record, columns)
            policy, updater, history, adaptation = adapt.build(w, record, columns, batches, components,
                                                               retraining_cfg or {}, validation_cfg, runtime, out_dir,
                                                               delay=delay, monitor=psi)
        else:
            model_adapter = FrozenForest(model, record, columns)
        coordinator = Coordinator(WorkloadSource(stream), model_adapter,
                                  sink=PredictionFiles(out_dir, rows), labels=flow, monitor=psi,
                                  policy=policy, updater=updater, history=history, retrieval=backend,
                                  events=out_dir / 'events.jsonl',
                                  batch_memory=run_cfg.get('batch_memory', LEVELS[level]['batch_memory']),
                                  retain_events=False, meter_interval=LEVELS[level]['meter_interval'])
    warmup = min(run_cfg.get('warmup_batches', 0), batches)
    result = coordinator.run(segments=[('P6_warmup', warmup), ('P7_online', batches - warmup)])
    if hasattr(stream, 'close'):
        stream.close()
    phases = result['phases']
    steady, spans = phases['P7_online'], result['spans']
    wall = steady['wall_seconds']
    critical = {k: spans['P7_online'][k] for k in ('read', 'infer', 'sink', 'monitor', 'labels')}
    if retraining:
        critical['update'] = spans['P7_online']['update']
    drift = None
    if psi is not None:
        psi.close()
        with (out_dir / 'drift_events.jsonl').open('x') as f:
            for event in psi.alarms:
                f.write(json.dumps(event) + '\n')
        steady_monitor = spans['P7_online']['monitor']
        drift = {'alarms': psi.alarm_count, 'alarm_batches': [e['t'] for e in psi.alarms],
                 'events_file': 'drift_events.jsonl', 'psi_file': 'psi.npy', 'psi_sha256': psi.digest(),
                 'features': len(columns), 'monitor_seconds_steady': steady_monitor,
                 'monitor_ms_per_batch': steady_monitor / max(steady['batches'], 1) * 1000,
                 'monitor_share_of_steady_wall': steady_monitor / wall if wall > 0 else unavailable('zero wall'),
                 'calibration': {k: calibration[k] for k in ('monitor_key', 'reference_sha256', 'thresholds_sha256',
                                                             'thresholds_summary', 'provenance')},
                 'signals': 'psi (>= m features over T_f) or uncertainty (share of max probability < confidence); '
                            'flag rate held at 0 (no multi-class meaning)',
                 'aggregation': psi.engine.describe(steady_from=warmup) if hasattr(psi, 'engine') else
                 {'mode': 'sequential', 'implementation': 'drift_psi.bin_indices + psi_from_bins (B1, M3)'}}
        if hasattr(psi, 'engine'):
            drift['aggregation']['mode'] = 'distributed' if drift['aggregation']['executor'] == 'spark' else 'mergeable'
    critical['other'] = max(0.0, wall - sum(spans['P7_online'].values()))
    read_seconds = spans['P6_warmup']['read'] + spans['P7_online']['read']
    latency_ms = [v * 1000 for v in result['batch_seconds'][warmup:]]
    store_stats = None
    if flow is not None:
        store_stats = {**flow.store.stats(), 'digests': flow.store.digests(), 'pending_max_batches': flow.max_pending,
                       'pending_bytes_at_end': flow.pending_bytes(),
                       'validation_fraction': labels_cfg.get('validation_fraction', 0.3),
                       'delay_batches': delay, 'delay_days': labels_cfg.get('delay_days')}
        flow.store.close()
        if labels_cfg.get('backend') == 'disk':
            shutil.rmtree(out_dir / 'label_store', ignore_errors=True)       # derived; its size is recorded
    if retraining:
        if hasattr(policy, 'describe_suspension'):
            adaptation['suspension'] = policy.describe_suspension()
        adaptation = {**adaptation, 'summary': adapt.summarize(result['updates']), 'published': updater.published,
                      'recalibrations': getattr(psi, 'recalibrations', None) if psi is not None else None,
                      'base_history_loaded_at_end': history.loaded()}
        update_seconds = spans['P7_online']['update']
        adaptation['throughput'] = {
            'steady_flows_per_second_including_updates': steady['flows'] / wall if wall > 0 else None,
            'steady_flows_per_second_excluding_update_stalls':
                steady['flows'] / (wall - update_seconds) if wall - update_seconds > 0 else None,
            'update_stall_seconds': update_seconds,
            'update_share_of_steady_wall': update_seconds / wall if wall > 0 else None,
            'during_update_flows_per_second': 0.0,
            'note': 'retraining is synchronous: no flow is classified while a candidate is fitted, validated or '
                    'published (asynchronous retraining is not implemented)'}
        if not (retraining_cfg or {}).get('keep_published', False):
            adaptation['published_bytes_removed'] = adapt.remove_published(out_dir / 'models')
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
            'instrumentation': {'level': level, **LEVELS[level], 'replay_origin_utc': result['origin_utc'],
                                'latency_definition': 'closed-loop replay: batch service latency = end_s - start_s; '
                                                      'queueing latency is 0 by construction (no arrival process)'},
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
        'drift': drift,
        **({'adaptation': adaptation} if retraining else {}),
        **({'retrieval': {'backend': result['retrieval'], 'familiarity': psi.describe(steady_from=warmup),
                          'd1_file': 'familiarity_d1.npy'}} if backend is not None else {}),
    }


def _retrieval(w, columns, psi, cfg, out_dir, rows):
    """Arm Rk: the configured retrieval backend over the workload's REF rows (TRAIN ranks < reference rows, features
    only, binned with the schema edges), and the familiarity recorder around the drift monitor. The backend is opened
    (built and exactness-checked against the oracle) by the coordinator before the first batch."""
    import pandas as pd
    from drift_detection import drift_psi
    from pipeline.kernel import monitor as psi_monitor
    from pipeline.kernel import retrieval_backends
    from pipeline.kernel.familiarity import FamiliarityRecorder
    if psi is None:
        raise ValueError('retrieval needs the drift monitor (familiarity recording wraps it)')
    edges = w.schema['binning']['edges']
    ref_edges = {n: {'edges': list(edges[n])} for n in columns}
    ref_rows = w.manifest['roles']['TRAIN']['subroles']['REF']['rows']
    X_ref, _ = psi_monitor.features_only(w, 'TRAIN', columns, max_rank=ref_rows)
    reference = drift_psi.bin_indices(ref_edges, pd.DataFrame(X_ref, columns=columns)).astype(np.int8)
    del X_ref
    if (reference < 0).any():
        raise ValueError('REF rows have missing feature values: exact retrieval backends need a complete reference')
    counts = np.array([len(edges[n]) + 1 for n in columns], dtype=np.int64)
    n_check = int(cfg.get('exactness_queries', 64))
    check = None
    if n_check:
        X_cal, _ = psi_monitor.features_only(w, 'CAL', columns)
        check = drift_psi.bin_indices(ref_edges, pd.DataFrame(X_cal[:n_check], columns=columns)).astype(np.int8)
    options = dict(cfg.get(cfg.get('backend', 'faiss')) or {})
    backend = retrieval_backends.make(cfg.get('backend', 'faiss'), reference, counts, exactness_queries=check, **options)
    configs = [tuple(c) for c in cfg.get('configs', [[1, None]])]
    return backend, FamiliarityRecorder(psi, edges, columns, configs, d1_file=out_dir / 'familiarity_d1.npy', rows=rows)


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


def drift_summary(workload, run_dir):
    """Post-hoc alarm statistics from events.jsonl and workload metadata (no labels): alarms per day, per signal, and
    for injected drift (S1) the alarms before onset and the first alarm at or after onset. Within-day order is
    synthetic, so delays are in batches of the synthetic replay, not real time."""
    from drift_detection.drift_psi import cp_upper
    events = [json.loads(line) for line in (Path(run_dir) / 'events.jsonl').read_text().splitlines()]
    alarm = np.array([bool(e['signals']['alarm']) for e in events])
    days = np.array([e['segment'] for e in events], dtype=object)
    out = {'batches': len(events), 'alarms': int(alarm.sum()), 'alarm_rate': float(alarm.mean()) if len(alarm) else None,
           'by_day': {d: {'batches': int((days == d).sum()), 'alarms': int(alarm[days == d].sum())}
                      for d in workload.days('STREAM')},
           'by_signal': {s: int(sum(bool(e['signals'][f'alarm_{s}']) for e in events)) for s in ('psi', 'flag', 'uncertain')},
           'psi_k_max': int(max(e['signals']['psi_k'] for e in events)) if events else None}
    scenario = workload.manifest['scenario']
    if scenario['kind'] == 'app_holdout':
        onset = np.array([d >= scenario['onset_day'] for d in days])
        pre, post = alarm[~onset], alarm[onset]
        first = int(np.flatnonzero(onset & alarm)[0]) if (onset & alarm).any() else None
        out['injected'] = {'onset_day': scenario['onset_day'], 'batches_before_onset': int((~onset).sum()),
                           'alarms_before_onset': int(pre.sum()), 'alarm_rate_before_onset': float(pre.mean()) if len(pre) else None,
                           'cp_upper_95_before_onset': cp_upper(int(pre.sum()), int(len(pre))) if len(pre) else None,
                           'alarm_rate_after_onset': float(post.mean()) if len(post) else None,
                           'first_alarm_batch_at_or_after_onset': first,
                           'delay_batches': first - int(np.flatnonzero(onset)[0]) if first is not None else None,
                           'note': 'artificial unseen-app arrival; delays count synthetic-order batches'}
    else:
        out['note'] = ('natural day-to-day change: alarms are not false alarms by definition; the calibrated null '
                       'check is offline.monitor_calibration.holdout_null_check')
    return out


def adaptation_quality(w, run_dir, model, record, y, pred, evaluation, day):
    """Adaptive arms (post-hoc): quality per model version on evaluation-only rows, and the paired difference to the
    frozen initial model on exactly the same flows (its predictions are recomputed here, batch by batch; on the same
    platform they equal B0's). Labels are read only here, after the run."""
    events = [json.loads(line) for line in (Path(run_dir) / 'events.jsonl').read_text().splitlines()]
    version = np.repeat(np.array([e['model_version'] for e in events]), [e['rows'] for e in events])
    columns = w.feature_columns(record['settings']['feature_set'])
    frozen = np.concatenate([model.predict_global(pd.DataFrame(b.X, columns=columns))[0]
                             for b in open_stream(w, columns, max_batches=len(events))])
    if len(frozen) != len(pred):
        raise ValueError('frozen reference predictions do not cover the run')
    by_version = {}
    for v in np.unique(version):
        rows = evaluation & (version == v)
        by_version[int(v)] = {**_metrics(y[rows], pred[rows]),
                              'first_batch': int(next(e['t'] for e in events if e['model_version'] == v))}
    mine, ref = _metrics(y[evaluation], pred[evaluation]), _metrics(y[evaluation], frozen[evaluation])
    changed = evaluation & (pred != frozen)
    out = {'by_model_version': by_version,
           'vs_frozen': {'accuracy_difference': mine['accuracy'] - ref['accuracy'] if evaluation.any() else na('no rows'),
                         'macro_f1_difference': mine['macro_f1'] - ref['macro_f1'] if evaluation.any() else na('no rows'),
                         'frozen_evaluation_only': ref,
                         'flows_with_changed_prediction': int(changed.sum()),
                         'changed_now_correct': int((changed & (pred == y)).sum()),
                         'changed_now_wrong': int((changed & (frozen == y)).sum()),
                         'per_day_accuracy_difference': {d: float((pred[evaluation & (day == d)] == y[evaluation & (day == d)]).mean()
                                                                  - (frozen[evaluation & (day == d)] == y[evaluation & (day == d)]).mean())
                                                         for d in np.unique(day) if (evaluation & (day == d)).any()},
                         'note': 'paired by flow on STREAM evaluation-only rows; frozen = the initial artifact'}}
    return out


def _batch_records(w, run_dir, y, pred, evaluation, known):
    """Compact per-batch evidence (evaluation-only correctness, model version, timings) for offline analysis."""
    events = [json.loads(line) for line in (Path(run_dir) / 'events.jsonl').read_text().splitlines()]
    sizes = np.array([e['rows'] for e in events])
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    correct = (y == pred)
    fields = {'t': [], 'rows': [], 'evaluation_rows': [], 'evaluation_correct': [], 'evaluation_known_rows': [],
              'evaluation_known_correct': [], 'model_version': [], 'start_s': [], 'end_s': [], 'batch_seconds': []}
    for e, lo, hi in zip(events, bounds[:-1], bounds[1:]):
        ev = evaluation[lo:hi]
        fields['t'].append(e['t'])
        fields['rows'].append(e['rows'])
        fields['evaluation_rows'].append(int(ev.sum()))
        fields['evaluation_correct'].append(int((correct[lo:hi] & ev).sum()))
        fields['evaluation_known_rows'].append(int((ev & known[lo:hi]).sum()))
        fields['evaluation_known_correct'].append(int((correct[lo:hi] & ev & known[lo:hi]).sum()))
        fields['model_version'].append(e['model_version'])
        fields['start_s'].append(e.get('start_s', np.nan))
        fields['end_s'].append(e.get('end_s', np.nan))
        fields['batch_seconds'].append(e['batch_seconds'])
    np.savez_compressed(Path(run_dir) / 'evaluation_batches.npz', **{k: np.asarray(v) for k, v in fields.items()})
    return {'file': 'evaluation_batches.npz', 'fields': sorted(fields), 'batches': len(events)}


def evaluate(workload_path, run_dir, model_dir, drift=False, adaptive=False):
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
        if adaptive:
            quality['adaptation'] = adaptation_quality(w, run_dir, model, record, y, pred, evaluation, day)
        quality['per_batch_file'] = _batch_records(w, run_dir, y, pred, evaluation, known)
        classes = np.asarray(w.label_space(task))
        yi, pi = np.searchsorted(classes, y[evaluation]), np.searchsorted(classes, pred[evaluation])
        confusion = np.zeros((len(classes), len(classes)), np.int64)
        np.add.at(confusion, (yi, pi), 1)
        np.save(run_dir / 'confusion_evaluation_only.npy', confusion)
        quality['confusion_file'] = {'file': 'confusion_evaluation_only.npy', 'rows': 'true class (label_space order)',
                                     'columns': 'predicted class', 'labels': classes.tolist()}
    return {'quality': quality, 'phase': phase.record, 'drift': drift_summary(w, run_dir) if drift else None}
