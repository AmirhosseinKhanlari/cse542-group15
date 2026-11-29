"""Aggregate run records into comparison tables without modifying them.

Inputs are raw `run.json` records (and their directories, which keep every raw measurement file). Outputs, written to
a new directory: `runs.csv` (one row per run, every key metric, missing markers kept as `NA:<kind>`), repeated-trial
summaries by configuration and across seeds, a per-component overhead breakdown, throughput/memory/accuracy
trade-offs, scaling tables for numeric axes, a failures report, and `aggregate.json` with the source record
hashes. Correctness is reported separately from performance: within a group that shares a workload and a model, the
prediction trace digest must be identical across repeats (a correctness property); timings may differ. Retraining
arms (M4) change their predictions by design, so their traces are grouped additionally by the adaptation identity
(arm components and the retraining, validation, label and drift settings).
"""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from pipeline.bench import record as rec
from pipeline.provenance import file_sha256

METRICS = [
    ('accuracy', 'quality.evaluation_only.accuracy'),
    ('macro_f1', 'quality.evaluation_only.macro_f1'),
    ('macro_precision', 'quality.evaluation_only.macro_precision'),
    ('macro_recall', 'quality.evaluation_only.macro_recall'),
    ('known_macro_f1', 'quality.evaluation_only_known_classes.macro_f1'),
    ('novel_share', 'quality.novel_class.share_evaluation_only'),
    ('hold_accuracy', 'quality.reference_hold_sel.accuracy'),
    ('throughput_fps', 'online.throughput_flows_per_second'),
    ('latency_p50_ms', 'online.latency_ms.p50'),
    ('latency_p95_ms', 'online.latency_ms.p95'),
    ('latency_p99_ms', 'online.latency_ms.p99'),
    ('cpu_utilization', 'online.cpu_utilization'),
    ('online_steady_rss_mib', 'memory.online.steady_state_rss_bytes'),
    ('pipeline_peak_mib', 'memory.total_pipeline_peak_bytes'),
    ('online_cgroup_peak_mib', 'memory.online.cgroup_peak_bytes'),
    ('online_cgroup_anon_mib', 'memory.online.cgroup_anon_bytes_at_exit'),
    ('classifier_mib', 'memory.classifier.pickle_bytes'),
    ('training_peak_mib', 'memory.training.phase_sampled_peak_rss_bytes'),
    ('retrieval_mib', 'memory.retrieval'),
    ('train_fit_s', 'offline.model_train.fit_seconds'),
    ('workload_build_s', 'offline.workload_build.wall_seconds'),
    ('index_build_s', 'offline.index_build'),
    ('ingestion', 'ingestion.strategy'),
    ('preload_s', 'ingestion.preload_seconds'),
    ('replay_read_s', 'ingestion.read_seconds_during_replay'),
    ('read_fraction', 'ingestion.read_fraction_of_steady_wall'),
    ('ingest_fps', 'ingestion.replay_read_throughput_flows_per_second'),
    ('bytes_read_mib', 'ingestion.bytes_read'),
    ('artifact_mib', 'offline.workload_build.artifact_bytes'),
    ('end_to_end_s', 'online.end_to_end_seconds'),
    ('load_s', 'online.load_seconds'),
    ('labels_consumed', 'adaptation.labels_consumed'),
    ('labels_released', 'adaptation.labels_released'),
    ('label_store_mem_mib', 'memory.label_store.peak_memory_bytes'),
    ('label_store_disk_mib', 'memory.label_store.disk_bytes'),
    ('rss_growth_bytes_per_1k_flows', 'online.memory_growth.slope_bytes_per_1k_flows'),
    ('rss_growth_bytes_per_batch', 'online.memory_growth.slope_bytes_per_batch'),
    ('coordinator_state_bytes', 'online.memory_growth.coordinator_retained_bytes'),
    ('drift_alarms', 'adaptation.drift_alarms'),
    ('monitor_ms_per_batch', 'adaptation.drift.monitor_ms_per_batch'),
    ('monitor_share', 'adaptation.drift.monitor_share_of_steady_wall'),
    ('alarm_rate', 'adaptation.drift_evaluation.alarm_rate'),
    ('null_check_rate', 'offline.monitor_calibration.holdout_null_check.rate'),
    ('updates_accepted', 'adaptation.updates_accepted'),
    # M4 retraining arms (not applicable elsewhere)
    ('updates_attempted', 'adaptation.update_opportunities.updates_attempted'),
    ('candidates_fitted', 'adaptation.update_opportunities.candidates_fitted'),
    ('updates_rejected', 'adaptation.updates_rejected'),
    ('retraining_wall_s', 'adaptation.retraining_seconds.update_wall_seconds'),
    ('retraining_fit_s', 'adaptation.retraining_seconds.fit_seconds'),
    ('retraining_materialize_s', 'adaptation.retraining_seconds.materialize_seconds'),
    ('retraining_validation_s', 'adaptation.retraining_seconds.validation_seconds'),
    ('retraining_publish_s', 'adaptation.retraining_seconds.publish_seconds'),
    ('update_stall_share', 'adaptation.throughput_during_retraining.update_share_of_steady_wall'),
    ('fps_excluding_update_stalls', 'adaptation.throughput_during_retraining.steady_flows_per_second_excluding_update_stalls'),
    ('peak_update_rss_mib', 'memory.retraining.peak_update_rss_bytes'),
    ('max_training_matrix_mib', 'memory.retraining.max_training_matrix_bytes'),
    ('vs_frozen_accuracy', 'adaptation.quality.vs_frozen.accuracy_difference'),
    ('vs_frozen_macro_f1', 'adaptation.quality.vs_frozen.macro_f1_difference'),
    ('drift_admission_passed', 'adaptation.drift_admission.passed'),
    # M5 PSI aggregation (B1m; sequential B1 reports mode only)
    ('psi_mode', 'adaptation.drift.aggregation.mode'),
    ('psi_source', 'adaptation.drift.aggregation.source'),
    ('psi_workers', 'adaptation.drift.aggregation.workers'),
    ('psi_map_wall_s_p50', 'adaptation.drift.aggregation.per_batch_seconds.map_wall.p50'),
    ('psi_worker_compute_max_s_p50', 'adaptation.drift.aggregation.per_batch_seconds.worker_compute_max.p50'),
    ('psi_reduce_s_p50', 'adaptation.drift.aggregation.per_batch_seconds.reduce.p50'),
    ('psi_comm_sync_s_mean', 'adaptation.drift.aggregation.communication_and_sync_seconds.mean'),
    ('psi_task_payload_bytes_mean', 'adaptation.drift.aggregation.task_payload_bytes.mean'),
    ('psi_task_pickle_s_mean', 'adaptation.drift.aggregation.task_pickle_seconds.mean'),
    ('psi_worker_startup_s', 'adaptation.drift.aggregation.startup_seconds'),
    ('psi_worker_cpu_s', 'adaptation.drift.aggregation.worker_cpu_seconds'),
    ('steady_cpu_s', 'online.steady.cpu_seconds'),
    ('steady_cgroup_cpu_s', 'online.steady.cgroup_cpu_seconds'),
    ('steady_wall_s', 'online.steady.wall_seconds'),
    ('psi_prepare_s', 'offline.psi_preparation.seconds'),
    ('psi_prepare_bytes', 'offline.psi_preparation.bytes'),
    ('online_sampled_peak_mib', 'memory.online.sampled_peak_rss_bytes'),
]
COMPONENTS = ('read', 'infer', 'sink', 'monitor', 'labels', 'update', 'other')
MIB = 2**20


def _get(record, dotted):
    value = record
    for part in dotted.split('.'):
        if not isinstance(value, dict) or rec.is_missing(value):
            return value if rec.is_missing(value) else rec.unavailable(f'{dotted} not recorded')
        if part not in value:
            return rec.unavailable(f'{dotted} not recorded')
        value = value[part]
    if dotted.endswith(('_bytes', 'bytes_read')) and isinstance(value, (int, float)) and not isinstance(value, bool):
        return value / MIB
    return value


def _adaptation_key(record):
    """None for arms whose model never changes (B0, B0L, B1: one trace per workload and model); otherwise a digest of
    what determines the adaptive trace."""
    components = (record.get('cell') or {}).get('components') or {}
    if not (components.get('retraining') or {}).get('enabled'):
        return None
    config = (record.get('reproducibility') or {}).get('config') or {}
    import hashlib
    key = {'components': components, **{k: config.get(k) for k in ('retraining', 'validation', 'labels', 'drift')}}
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()


def flatten(path, record):
    cell, status = record.get('cell', {}), record.get('status', {})
    row = {'run': str(path.parent), 'matrix': cell.get('matrix'), 'cell_id': cell.get('cell_id'),
           'family': cell.get('family'), 'arm': cell.get('arm'), 'state': status.get('state'),
           'verified': status.get('verified'), 'error': status.get('error'),
           'workload_id': (record.get('reproducibility', {}).get('workload') or {}).get('workload_id'),
           'model_sha256': (record.get('reproducibility', {}).get('model') or {}).get('sha256'),
           'trace_digest': ((record.get('correctness') or {}).get('trace') or {}).get('prediction_digest'),
           'adaptation_key': _adaptation_key(record),
           'host': ((record.get('reproducibility', {}).get('host') or {}).get('platform')),
           'executor': (record.get('reproducibility', {}).get('executor') or {}).get('kind')}
    for k, v in sorted(cell.get('axes', {}).items()):
        row[f'axis:{k}'] = v if not isinstance(v, (dict, list)) else json.dumps(v, sort_keys=True)
    for name, dotted in METRICS:
        row[name] = _get(record, dotted)
    crit = _get(record, 'online.critical_path_seconds')
    for c in COMPONENTS:
        row[f'seconds:{c}'] = crit.get(c, rec.unavailable('not recorded')) if isinstance(crit, dict) and not rec.is_missing(crit) else crit
    return row


def _fmt(v, digits=4):
    if rec.is_missing(v):
        return 'n/a' if v['na'] == 'not_applicable' else '—'
    if isinstance(v, float):
        return f'{v:.{digits}g}'
    return '' if v is None else str(v)


def _csv_value(v):
    return f"NA:{v['na']}" if rec.is_missing(v) else v


def _stats(values):
    nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(v)]
    missing = [v for v in values if rec.is_missing(v)]
    if not nums:
        kind = missing[0] if missing else rec.unavailable('no values')
        return {'n': 0, 'mean': kind, 'sd': kind, 'min': kind, 'max': kind, 'missing': len(missing)}
    return {'n': len(nums), 'mean': statistics.fmean(nums), 'sd': statistics.stdev(nums) if len(nums) > 1 else 0.0,
            'min': min(nums), 'max': max(nums), 'missing': len(missing)}


def _group(rows, drop):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(sorted((k, row[k]) for k in row if k.startswith('axis:') and k[5:] not in drop
                           and not any(k[5:].endswith(d) for d in drop))) + (('matrix', row['matrix']),)
        groups[key].append(row)
    return groups


def _table(header, lines):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(_fmt(c) for c in line) + ' |' for line in lines]
    return '\n'.join(out)


def _summary(groups, metrics):
    lines, data = [], []
    for key, rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
        label = ', '.join(f'{k[5:]}={v}' for k, v in key if k.startswith('axis:'))
        stats = {m: _stats([r[m] for r in rows]) for m in metrics}
        digests = {r['trace_digest'] for r in rows if r['trace_digest']}
        models = {r['model_sha256'] for r in rows}
        consistent = (len(digests) <= 1) if len(models) == 1 else 'n/a (different models)'
        data.append({'group': label, 'runs': len(rows), 'stats': stats, 'trace_consistent': consistent})
        lines.append([label, len(rows), consistent] + [
            stats[m]['mean'] if stats[m]['n'] == 0 else
            f"{_fmt(stats[m]['mean'])} ± {_fmt(stats[m]['sd'], 2)} (n={stats[m]['n']})" for m in metrics])
    return lines, data


def aggregate(roots, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows, sources, failures = [], [], []
    for path, record in rec.read_runs(*roots):
        sources.append({'path': str(path), 'sha256': file_sha256(path)})
        if record.get('record_kind') != 'run':
            failures.append({'run': str(path.parent), 'state': 'unreadable', 'error': record.get('error')})
            continue
        problems = rec.validate(record)
        row = flatten(path, record)
        rows.append(row)
        if problems or row['state'] != 'complete' or not row['verified']:
            failures.append({'run': row['run'], 'cell_id': row['cell_id'], 'state': row['state'],
                             'verified': row['verified'], 'error': row['error'], 'schema_problems': problems})
    for base in roots:
        for partial in sorted(Path(base).rglob('.*.partial-*')):
            failures.append({'run': str(partial), 'state': 'interrupted', 'error': 'partial directory (never resumed)'})
    complete = [r for r in rows if r['state'] == 'complete' and r['verified']]
    columns = sorted({k for r in rows for k in r}, key=lambda k: (not k in ('run', 'matrix', 'cell_id', 'arm'), k))
    with (out / 'runs.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: _csv_value(r.get(k)) for k in columns})
    names = [m for m, _ in METRICS]
    quality = ['accuracy', 'macro_f1', 'macro_precision', 'macro_recall', 'known_macro_f1', 'novel_share']
    systems = ['throughput_fps', 'latency_p50_ms', 'latency_p95_ms', 'latency_p99_ms', 'cpu_utilization',
               'online_steady_rss_mib', 'pipeline_peak_mib', 'classifier_mib', 'training_peak_mib', 'train_fit_s',
               'workload_build_s', 'retrieval_mib', 'labels_consumed', 'drift_alarms', 'monitor_ms_per_batch',
               'alarm_rate', 'null_check_rate']
    by_config, by_config_data = _summary(_group(complete, {'run.repeat'}), names)
    across, across_data = _summary(_group(complete, {'run.repeat', 'seed'}), names)
    report = ['# Aggregate report', '',
              f'{len(rows)} run records ({len(complete)} complete and verified); {len(failures)} failed, refused, '
              'incomplete or invalid entries (see failures.md). `n/a` = not applicable to the arm, `—` = unavailable.',
              '', '## Quality by configuration (repeats pooled)', '',
              _table(['configuration', 'runs', 'trace consistent'] + quality,
                     [l[:3] + [l[3 + names.index(m)] for m in quality] for l in by_config]),
              '', '## Systems by configuration (repeats pooled)', '',
              _table(['configuration', 'runs', 'trace consistent'] + systems,
                     [l[:3] + [l[3 + names.index(m)] for m in systems] for l in by_config]),
              '', '## Across seeds (repeats and seeds pooled)', '',
              _table(['configuration', 'runs', 'trace consistent'] + quality + ['throughput_fps', 'pipeline_peak_mib'],
                     [l[:3] + [l[3 + names.index(m)] for m in quality + ['throughput_fps', 'pipeline_peak_mib']]
                      for l in across])]
    comp_lines = []
    for key, grp in sorted(_group(complete, {'run.repeat'}).items(), key=lambda kv: str(kv[0])):
        totals = {c: _stats([r[f'seconds:{c}'] for r in grp]) for c in COMPONENTS}
        whole = sum(t['mean'] for t in totals.values() if t['n'])
        comp_lines.append([', '.join(f'{k[5:]}={v}' for k, v in key if k.startswith('axis:'))] + [
            f"{_fmt(totals[c]['mean'])} s ({100 * totals[c]['mean'] / whole:.1f}%)" if totals[c]['n'] and whole else
            totals[c]['mean'] for c in COMPONENTS])
    report += ['', '## Per-component online critical path (P7, mean over repeats)', '',
               _table(['configuration'] + list(COMPONENTS), comp_lines)]
    trade = [[r['cell_id'], r['arm'], r['throughput_fps'], r['pipeline_peak_mib'], r['classifier_mib'], r['macro_f1'],
              r['train_fit_s']] for r in complete]
    report += ['', '## Throughput, memory and accuracy trade-offs (per run)', '',
               _table(['cell', 'arm', 'flows/s', 'pipeline peak MiB', 'classifier MiB', 'macro-F1', 'fit s'], trade)]
    numeric_axes = sorted({k for r in complete for k, v in r.items() if k.startswith('axis:')
                           and isinstance(v, (int, float)) and not isinstance(v, bool)
                           and not k.endswith(('repeat', 'seed'))})
    for axis in numeric_axes:
        values = sorted({r[axis] for r in complete if isinstance(r.get(axis), (int, float))})
        if len(values) < 2:
            continue
        lines = []
        for v in values:
            grp = [r for r in complete if r.get(axis) == v]
            lines.append([v, len(grp)] + [_stats([r[m] for r in grp])['mean'] for m in
                                         ('throughput_fps', 'pipeline_peak_mib', 'classifier_mib', 'macro_f1', 'train_fit_s')])
        report += ['', f'## Scaling over {axis[5:]}', '',
                   _table([axis[5:], 'runs', 'flows/s', 'pipeline peak MiB', 'classifier MiB', 'macro-F1', 'fit s'], lines)]
    ingest = [[r['cell_id'], r['ingestion'], r['workload_build_s'], r['artifact_mib'], r['load_s'], r['preload_s'],
               r['replay_read_s'], r['read_fraction'], r['ingest_fps'], r['bytes_read_mib'], r['end_to_end_s'],
               r['pipeline_peak_mib'], r['online_cgroup_peak_mib']] for r in complete]
    report += ['', '## Ingestion and offline preprocessing (per run)', '',
               _table(['cell', 'strategy', 'workload build s (offline)', 'artifact MiB', 'load s', 'preload s',
                       'replay read s', 'read share', 'read flows/s', 'bytes read MiB', 'end-to-end s',
                       'process peak MiB', 'cgroup peak MiB (incl. page cache)'],
                      ingest)]
    traces = defaultdict(lambda: defaultdict(list))
    for r in complete:
        traces[(r['workload_id'], r['model_sha256'], r.get('adaptation_key'))][r['trace_digest']].append(r['cell_id'])
    trace_lines = [[(w or '')[:12], (m or '')[:12], (a or 'frozen')[:12], len(d),
                    '; '.join(f"{k[:12]}: {len(v)} runs" for k, v in d.items())]
                   for (w, m, a), d in sorted(traces.items(), key=lambda kv: str(kv[0]))]
    report += ['', '## Correctness: prediction traces by workload, model and adaptation', '',
               'Runs sharing a workload, a model and an adaptation identity (frozen for B0 / B0L / B1) must produce '
               'one trace digest, whatever the repeat, ingestion strategy, memory cap or executor (more than one '
               'digest is a correctness failure).', '',
               _table(['workload', 'model', 'adaptation', 'distinct digests', 'digests'], trace_lines)]
    (out / 'report.md').write_text('\n'.join(report) + '\n')
    fail_lines = [[f.get('cell_id') or f['run'], f['state'], f.get('verified'), (f.get('error') or '')[:160]]
                  for f in failures]
    (out / 'failures.md').write_text('# Failed, refused, incomplete or invalid runs\n\n'
                                     + (_table(['cell / path', 'state', 'verified', 'error'], fail_lines)
                                        if fail_lines else 'None.') + '\n')
    (out / 'aggregate.json').write_text(json.dumps({
        'sources': sources, 'summary_by_configuration': by_config_data, 'summary_across_seeds': across_data,
        'failures': failures, 'runs': len(rows), 'complete_verified': len(complete),
        'trace_groups': [{'workload_id': w, 'model_sha256': m, 'adaptation_key': a, 'digests': {k: v for k, v in d.items()}}
                         for (w, m, a), d in traces.items()],
        'trace_consistent': all(len(d) == 1 for d in traces.values())},
        indent=1, default=str, allow_nan=False) + '\n')
    return {'runs': len(rows), 'complete_verified': len(complete), 'failures': len(failures),
            'trace_consistent': all(len(d) == 1 for d in traces.values()), 'out': str(out)}
