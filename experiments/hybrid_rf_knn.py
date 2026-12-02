"""Feasibility experiment: selective kNN correction of a Random Forest on CESNET-TLS22 S1.

This module is deliberately isolated from ``pipeline.bench`` and from the registered experiment families. It
replays the workload's STREAM once to obtain the binned features, takes the *saved* predictions and confidences of
the frozen (A) or daily-retrained (B) Random Forest from existing pipeline run directories, and applies an exact
tie-inclusive categorical kNN only where the RF confidence is below a threshold:

    A  frozen RF
    B  daily-retrained RF
    C  frozen RF + selective kNN over the original TRAIN reference rows
    D  frozen RF + selective kNN over all labels released so far
    E  daily-retrained RF + selective kNN over all labels released so far

Delayed-label timing follows ``pipeline.kernel.labels``: labels planned for batch ``o`` are released at the end
of batch ``o + delay`` and are therefore available to the predictor at batch ``t`` only when
``o + delay < t``. Evaluation labels are used only after the hybrid predictions are fixed, and metrics are
reported on STREAM evaluation-only rows (never label-eligible).

The kNN part reuses ``drift_detection.drift_psi.bin_indices`` for binning, the mismatch distance and packed
scanner of ``pipeline/flow_retrieval.py`` / ``pipeline/class_distance_knn.py``, and ``pipeline.kernel.frozen._metrics``
for macro-F1. Retrieval is exact and brute force; no index optimization is attempted.

Commands
--------
    python -m experiments.hybrid_rf_knn base --workload DIR --model-dir DIR --policy A|B --out DIR
    python -m experiments.hybrid_rf_knn analyze --workload DIR --model-dir DIR --policy C|D|E --out FILE
    python -m experiments.hybrid_rf_knn diagnose --workload DIR --model-dir DIR --policy C|D|E --out FILE
    python -m experiments.hybrid_rf_knn report --runs-dir DIR --hybrid-dir DIR --out PREFIX

``base`` reproduces A and B with the existing coordinator; ``diagnose`` measures always-on kNN accuracy inside
RF-confidence bands (it is a diagnostic, not one of the selective policies). See
``docs/experiment-results/hybrid-rf-knn.md`` for the protocol, results and limitations.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import resource
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from drift_detection import drift_psi
from pipeline.class_distance_knn import ClassDistanceHistogram, PackedMismatchScanner
from pipeline.kernel.frozen import _metrics
from pipeline.kernel.training import load as load_model
from pipeline.workload.reader import EvaluationLabels, StreamReader, Workload

POLICY_SPECS = {
    'C': {'base': 'A-frozen-v2', 'reference': 'fixed_train'},
    'D': {'base': 'A-frozen-v2', 'reference': 'released'},
    'E': {'base': 'B-daily-d0', 'reference': 'released'},
}
DEFAULT_THRESHOLDS = (0.6, 0.8, 0.9)
DEFAULT_KS = (1, 5, 10)


# --------------------------------------------------------------------------------------------- data loading


@dataclass
class StreamData:
    """Binned STREAM rows and the delayed label plan, in replay order."""

    bins: np.ndarray                 # (rows, features) int16, -1 = missing
    row_uid: np.ndarray              # (rows,) uint32
    day_codes: np.ndarray            # (rows,) int, index into ``days``
    days: list[str]
    batch_offsets: np.ndarray        # (batches + 1,) int
    plan_bins: np.ndarray            # (planned rows, features) int16, features captured at arrival
    plan_y: np.ndarray               # (planned rows,) int16
    plan_origin: np.ndarray          # (planned rows,) int, batch whose arrival produced the row
    plan_assignment: np.ndarray      # (planned rows,) int, original position in the plan arrays (diagnostics)
    labels: EvaluationLabels
    task: str
    delay: int


def _edges(workload, columns):
    edges = workload.schema['binning']['edges']
    return {name: {'edges': list(edges[name])} for name in columns}


def bin_matrix(workload, columns, X):
    """Bin a float feature matrix with the workload's fitted edges (same function as the PSI monitor)."""
    return drift_psi.bin_indices(_edges(workload, columns), pd.DataFrame(X, columns=columns))


def load_stream(workload, task, columns, *, max_batches=None):
    """Read the STREAM once, bin every batch with ``columns``, and attach the delayed label plan."""
    labels = EvaluationLabels(workload, task)
    stream = StreamReader(workload, columns, max_batches=max_batches)
    parts, uids = [], []
    for batch in stream:
        parts.append(bin_matrix(workload, columns, batch.X))
        uids.append(batch.row_uid)
    if not parts:
        raise ValueError('the STREAM is empty')
    bins = np.concatenate(parts)
    row_uid = np.concatenate(uids)
    if not np.array_equal(row_uid, labels.row_uid[:len(row_uid)]):
        raise ValueError('STREAM rows are not aligned with the label sidecar')
    n_batches = len(parts)
    offsets = np.concatenate([[0], np.cumsum([len(p) for p in parts])])
    day_codes = np.repeat(workload.schedule[:n_batches, 1].astype(int), workload.schedule[:n_batches, 3])
    days = workload.days('STREAM')

    stream_dir = workload.path / 'stream'
    positions = np.load(stream_dir / 'label_plan_position.npy')
    origin = np.load(stream_dir / 'label_plan_batch.npy')
    plan_uid = np.load(stream_dir / 'label_plan_row_uid.npy')
    if max_batches is not None:
        keep = origin < n_batches
        positions, origin, plan_uid = positions[keep], origin[keep], plan_uid[keep]
    if not np.array_equal(labels.row_uid[positions], plan_uid):
        raise ValueError('the label plan is not aligned with the STREAM')
    if not labels.eligible[positions].all():
        raise ValueError('the label plan contains an evaluation-only row')
    if np.any(origin[1:] < origin[:-1]):
        raise ValueError('the label plan is not ordered by origin batch')
    return StreamData(bins=bins, row_uid=row_uid, day_codes=day_codes, days=days, batch_offsets=offsets,
                      plan_bins=bins[positions], plan_y=labels.y[positions], plan_origin=origin,
                      plan_assignment=positions, labels=labels, task=task,
                      delay=workload.spec['labels']['delay_batches'])


def train_reference(workload, task, columns, rows, classes):
    """Original TRAIN reference rows (the workload's REF subrole when ``rows`` is the manifest's REF size)."""
    uids, X, y = workload.offline_role('TRAIN', columns, task, max_rank=int(rows))
    if len(y) != int(rows):
        raise ValueError(f'TRAIN reference asked for {rows} rows, found {len(y)}')
    classes = np.asarray(classes)
    y_index = np.searchsorted(classes, y)
    if len(y_index) and (y_index.min() < 0 or y_index.max() >= len(classes)
                         or not np.array_equal(classes[y_index], y)):
        raise ValueError('TRAIN labels are outside the shared label space')
    return Reference(bins=bin_matrix(workload, columns, X), y=y_index.astype(np.int16), kind='fixed_train',
                     detail={'max_rank': int(rows), 'row_uid_sha256': _sha256_u32(uids)})


@dataclass
class Reference:
    bins: np.ndarray
    y: np.ndarray
    kind: str
    detail: dict


def _sha256_u32(a):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a, dtype='<u4').tobytes()).hexdigest()


def available_reference_mask(origin_batches, delay, t):
    """Labels available at prediction batch ``t``: origins with ``origin + delay < t``.

    Release happens at the end of batch ``origin + delay``; the next batch is the first one that can use it.
    """
    origin = np.asarray(origin_batches, dtype=np.int64)
    return origin + int(delay) < int(t)


def released_prefix(plan_origin, delay, t):
    """Length of the available prefix of a plan sorted by origin (no per-batch boolean mask)."""
    origin = np.asarray(plan_origin, dtype=np.int64)
    n = int(np.searchsorted(origin, int(t) - int(delay), side='left'))
    if n and origin[n - 1] >= int(t) - int(delay):
        raise AssertionError('released-prefix boundary is not a strict prefix')
    return n


# --------------------------------------------------------------------------------------------- retrieval


def knn_counts(reference_bins, reference_y, queries, classes, feature_bin_counts, ks, stats=None):
    """Exact tie-inclusive class counts for every k in ``ks`` from one packed scan.

    ``reference_y`` are 0-based indices into ``classes`` (the histogram vocabulary), not the labels themselves.
    """
    queries = np.asarray(queries, dtype=np.int16)
    reference_bins = np.asarray(reference_bins, dtype=np.int16)
    reference_y = np.asarray(reference_y, dtype=np.int64)
    classes = np.asarray(classes)
    ks = tuple(int(k) for k in ks)
    if not ks or any(k < 1 for k in ks):
        raise ValueError('ks must contain positive integers')
    if len(reference_y) != len(reference_bins):
        raise ValueError('reference features and labels have different lengths')
    if len(reference_y) and (reference_y.min() < 0 or reference_y.max() >= len(classes)):
        raise ValueError('reference labels must be indices into the shared class vocabulary')
    out = {k: np.zeros((len(queries), len(classes)), np.int64) for k in ks}
    if len(queries) == 0 or len(reference_bins) == 0:
        return out
    if (reference_bins < 0).any():
        raise ValueError('packed retrieval needs a complete reference (no missing bins)')
    scanner = PackedMismatchScanner(reference_bins, feature_bin_counts, query_block=64, ref_chunk=2048,
                                    build_chunk=4096)
    if stats is not None:
        stats['scanner_bytes'] = max(int(stats.get('scanner_bytes', 0)),
                                     int(scanner.data.nbytes + scanner.scratch_bytes()))
    histogram = ClassDistanceHistogram.empty(len(queries), len(classes), len(feature_bin_counts))
    for i, j, nq, nr, distances, valid in scanner.mismatch_chunks(queries):
        histogram.update(i, distances, reference_y[j:j + nr], valid)
    for k in ks:
        out[k] = histogram.knn_counts(k, len(feature_bin_counts))
    return out


def knn_prediction(counts, classes):
    """Class with the most tie-inclusive votes; np.argmax breaks a vote tie toward the first label-space class."""
    counts = np.asarray(counts)
    has_vote = counts.sum(axis=1) > 0
    prediction = np.full(len(counts), -1, dtype=np.int16)
    if has_vote.any():
        prediction[has_vote] = np.asarray(classes, dtype=np.int16)[counts[has_vote].argmax(axis=1)]
    return prediction, has_vote


def apply_selective(base_prediction, confidence, knn_pred, has_vote, threshold):
    """Override only rows with ``confidence < threshold`` and at least one kNN neighbor."""
    base_prediction = np.asarray(base_prediction)
    confidence = np.asarray(confidence)
    knn_pred = np.asarray(knn_pred)
    invoked = confidence < float(threshold)
    override = invoked & np.asarray(has_vote, dtype=bool)
    prediction = base_prediction.copy()
    prediction[override] = knn_pred[override]
    return prediction, invoked, override


# --------------------------------------------------------------------------------------------- metrics


def _safe_div(a, b):
    return float(a) / float(b) if b else None


def mcnemar_test(corrected, harmed):
    """Two-sided McNemar test for paired correctness changes (continuity-corrected chi-square, 1 df)."""
    corrected, harmed = int(corrected), int(harmed)
    discordant = corrected + harmed
    if not discordant:
        return {'chi2': 0.0, 'p_value': 1.0, 'discordant': 0}
    statistic = max(0.0, abs(corrected - harmed) - 1.0) ** 2 / discordant
    return {'chi2': statistic, 'p_value': math.erfc(math.sqrt(statistic / 2.0)), 'discordant': discordant}


def correction_stats(y, base_prediction, hybrid_prediction, evaluation, invoked):
    """Correction accounting on evaluation-only rows."""
    y = np.asarray(y)
    base_prediction = np.asarray(base_prediction)
    hybrid_prediction = np.asarray(hybrid_prediction)
    evaluation = np.asarray(evaluation, dtype=bool)
    invoked = np.asarray(invoked, dtype=bool) & evaluation
    base_correct = base_prediction == y
    hybrid_correct = hybrid_prediction == y
    overridden = evaluation & (base_prediction != hybrid_prediction)
    corrected = evaluation & ~base_correct & hybrid_correct
    harmed = evaluation & base_correct & ~hybrid_correct
    base_errors = evaluation & ~base_correct
    test = mcnemar_test(corrected.sum(), harmed.sum())
    return {
        'evaluation_rows': int(evaluation.sum()),
        'invoked_rows': int(invoked.sum()),
        'overridden_rows': int(overridden.sum()),
        'base_error_rows': int(base_errors.sum()),
        'corrected_rows': int(corrected.sum()),
        'harmed_rows': int(harmed.sum()),
        'unchanged_error_rows': int((evaluation & ~base_correct & ~hybrid_correct).sum()),
        'unchanged_correct_rows': int((evaluation & base_correct & hybrid_correct).sum()),
        'correction_rate_of_base_errors': _safe_div(corrected.sum(), base_errors.sum()),
        'correction_rate_of_invoked_base_errors': _safe_div(corrected.sum(), (base_errors & invoked).sum()),
        'override_rate_of_evaluation_rows': _safe_div(overridden.sum(), evaluation.sum()),
        'override_precision': _safe_div(corrected.sum(), overridden.sum()),
        'incorrect_override_rate': _safe_div(harmed.sum(), overridden.sum()),
        'net_accuracy_gain': _safe_div(corrected.sum() - harmed.sum(), evaluation.sum()),
        'mcnemar_chi2': test['chi2'],
        'mcnemar_p_value': test['p_value'],
        'discordant_pairs': test['discordant'],
    }


def daily_metrics(y, prediction, evaluation, day_codes, days):
    out = {}
    for index, name in enumerate(days):
        rows = evaluation & (day_codes == index)
        if rows.any():
            out[name] = _metrics(np.asarray(y)[rows], np.asarray(prediction)[rows])
    return out


def recovery_summary(y, base_prediction, hybrid_prediction, evaluation, day_codes, days, onset_day):
    """Per-day deltas and pre/post-onset aggregates (post-drift recovery, not a wall-clock recovery time)."""
    if onset_day not in days:
        return {'onset_day': onset_day, 'available': False, 'reason': 'onset day is not a STREAM day'}
    onset = days.index(onset_day)
    y = np.asarray(y)
    base_prediction = np.asarray(base_prediction)
    hybrid_prediction = np.asarray(hybrid_prediction)
    evaluation = np.asarray(evaluation, dtype=bool)
    pre = evaluation & (day_codes < onset)
    post = evaluation & (day_codes >= onset)
    base_pre = _metrics(y[pre], base_prediction[pre]) if pre.any() else None
    base_post = _metrics(y[post], base_prediction[post]) if post.any() else None
    hybrid_pre = _metrics(y[pre], hybrid_prediction[pre]) if pre.any() else None
    hybrid_post = _metrics(y[post], hybrid_prediction[post]) if post.any() else None
    per_day = {}
    first_positive = None
    for index, name in enumerate(days):
        rows = evaluation & (day_codes == index)
        if not rows.any():
            continue
        base_accuracy = float((base_prediction[rows] == y[rows]).mean())
        hybrid_accuracy = float((hybrid_prediction[rows] == y[rows]).mean())
        base_f1 = _metrics(y[rows], base_prediction[rows])['macro_f1']
        hybrid_f1 = _metrics(y[rows], hybrid_prediction[rows])['macro_f1']
        per_day[name] = {
            'rows': int(rows.sum()),
            'base_accuracy': base_accuracy,
            'hybrid_accuracy': hybrid_accuracy,
            'accuracy_delta_vs_base': hybrid_accuracy - base_accuracy,
            'base_macro_f1': base_f1,
            'hybrid_macro_f1': hybrid_f1,
            'macro_f1_delta_vs_base': hybrid_f1 - base_f1,
        }
        if index >= onset and hybrid_accuracy > base_accuracy and first_positive is None:
            first_positive = name
    return {
        'onset_day': onset_day,
        'available': True,
        'pre_onset_days': days[:onset],
        'post_onset_days': days[onset:],
        'base_pre_onset': base_pre,
        'base_post_onset': base_post,
        'hybrid_pre_onset': hybrid_pre,
        'hybrid_post_onset': hybrid_post,
        'post_onset_accuracy_delta_vs_base': (
            hybrid_post['accuracy'] - base_post['accuracy'] if hybrid_post and base_post else None),
        'post_onset_macro_f1_delta_vs_base': (
            hybrid_post['macro_f1'] - base_post['macro_f1'] if hybrid_post and base_post else None),
        'post_onset_accuracy_minus_pre_onset_base_accuracy': (
            hybrid_post['accuracy'] - base_pre['accuracy'] if hybrid_post and base_pre else None),
        'first_post_onset_day_with_positive_accuracy_delta': first_positive,
        'per_day': per_day,
    }


def peak_rss_bytes():
    """Process peak RSS. getrusage returns bytes on macOS and KiB on Linux."""
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if platform.system() == 'Darwin' else value * 1024


def current_rss_bytes():
    import psutil
    return int(psutil.Process().memory_info().rss)


# --------------------------------------------------------------------------------------------- base runs


@dataclass
class BaseRun:
    name: str
    prediction: np.ndarray
    confidence: np.ndarray
    row_uid: np.ndarray
    record: dict
    quality: dict


def load_base_run(run_dir, workload, task):
    run_dir = Path(run_dir)
    record = json.loads((run_dir / 'run.json').read_text())
    prediction = np.load(run_dir / 'predictions.npy')
    confidence = np.load(run_dir / 'max_probability.npy')
    row_uid = np.load(run_dir / 'row_uid.npy')
    labels = EvaluationLabels(workload, task)
    if len(prediction) != len(confidence) or len(prediction) != len(row_uid):
        raise ValueError(f'{run_dir}: base arrays have different lengths')
    if not np.array_equal(row_uid, labels.row_uid[:len(row_uid)]):
        raise ValueError(f'{run_dir}: base predictions are not aligned with the STREAM')
    quality_file = run_dir / 'quality.json'
    quality = json.loads(quality_file.read_text()) if quality_file.exists() else None
    return BaseRun(run_dir.name, prediction, confidence, row_uid, record, quality)


# --------------------------------------------------------------------------------------------- base runs (reproduction)


def run_base(workload_path, model_dir, policy, out_dir, max_batches=None):
    """Run policy A or B with the existing coordinator and write ``run.json`` and ``quality.json``.

    A is the frozen artifact. B is a full refit after the last batch of every STREAM day, trained on the base
    TRAIN rows plus every label released by that point (no validation gate, matching the D/E label population).
    """
    if policy not in ('A', 'B'):
        raise ValueError("base policy must be 'A' or 'B'")
    from pipeline.kernel import frozen
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'events.jsonl').exists():
        raise FileExistsError(f'{out}/events.jsonl exists; choose a new output directory')
    run_cfg = {'instrumentation': 'L1', 'warmup_batches': 0,
               'ingestion': {'strategy': 'materialized_stream'}, 'max_batches': max_batches}
    components = ({'labels': True,
                   'retraining': {'enabled': True, 'trigger': 'schedule', 'withhold_validation': False}}
                  if policy == 'B' else {})
    retraining_cfg = ({'kind': 'full_refit', 'schedule': {'interval_batches': None}, 'cooldown_batches': 0,
                       'cooldown_after': 'deployed',
                       'selection': {'kind': 'base_plus_released', 'max_released_rows': None},
                       'cache_base': False, 'keep_published': False} if policy == 'B' else None)
    started = time.perf_counter()
    record = frozen.online(workload_path, model_dir, out, run_cfg, components=components,
                           retraining_cfg=retraining_cfg)
    record['driver_wall_seconds'] = time.perf_counter() - started
    (out / 'run.json').write_text(json.dumps(record, indent=1) + '\n')
    quality = frozen.evaluate(workload_path, out, model_dir, drift=False, adaptive=policy == 'B')
    (out / 'quality.json').write_text(json.dumps(quality, indent=1) + '\n')
    return {'run': str(out), 'policy': policy, 'driver_wall_seconds': record['driver_wall_seconds'],
            'evaluation_only': quality['quality']['evaluation_only']}


# --------------------------------------------------------------------------------------------- analysis


@dataclass
class Context:
    policy: str
    spec: dict
    workload: Workload
    model_record: dict
    task: str
    columns: list
    feature_bin_counts: np.ndarray
    classes: np.ndarray
    stream: StreamData
    rows: int
    base: BaseRun
    y: np.ndarray
    evaluation: np.ndarray
    initialized: np.ndarray
    day_codes: np.ndarray
    reference: Reference


def prepare(workload_path, model_dir, policy, *, runs_dir, base_run, reference_rows, max_batches):
    """Load the workload, binned STREAM, base predictions and reference set shared by analyze/diagnose."""
    if policy not in POLICY_SPECS:
        raise ValueError(f'policy must be one of {sorted(POLICY_SPECS)}')
    spec = POLICY_SPECS[policy]
    workload = Workload(workload_path)
    _, model_record = load_model(model_dir, workload)
    task = model_record['settings']['task']
    columns = workload.feature_columns(model_record['settings']['feature_set'])
    feature_bin_counts = np.array([len(workload.schema['binning']['edges'][name]) + 1 for name in columns],
                                  dtype=np.int64)
    classes = np.asarray(workload.label_space(task), dtype=np.int16)
    stream = load_stream(workload, task, columns, max_batches=max_batches)
    rows = len(stream.bins)
    base = load_base_run(Path(runs_dir) / (base_run or spec['base']), workload, task)
    if len(base.prediction) < rows:
        raise ValueError(f'base run has {len(base.prediction)} predictions, expected at least {rows}')
    if len(base.prediction) > rows:                      # --max-batches smoke runs
        base = BaseRun(base.name, base.prediction[:rows], base.confidence[:rows], base.row_uid[:rows],
                       base.record, base.quality)
    initialized = np.isin(stream.labels.y[:rows], model_record['trained_classes'])
    evaluation = ~stream.labels.eligible[:rows]
    y = stream.labels.y[:rows]
    day_codes = stream.day_codes[:rows]

    if spec['reference'] == 'fixed_train':
        reference = train_reference(workload, task, columns, reference_rows, classes)
    else:
        plan_index = np.searchsorted(classes, stream.plan_y)
        if not np.array_equal(classes[plan_index], stream.plan_y):
            raise ValueError('released labels are outside the shared label space')
        reference = Reference(bins=stream.plan_bins, y=plan_index.astype(np.int16), kind='released',
                              detail={'population': 'all labels released so far', 'delay_batches': stream.delay})
    return Context(policy, spec, workload, model_record, task, columns, feature_bin_counts, classes, stream, rows,
                   base, y, evaluation, initialized, day_codes, reference)


def analyze(workload_path, model_dir, policy, *, runs_dir='results/hybrid-rf-knn/runs', base_run=None,
            thresholds=DEFAULT_THRESHOLDS, ks=DEFAULT_KS, reference_rows=20000, max_batches=None):
    context = prepare(workload_path, model_dir, policy, runs_dir=runs_dir, base_run=base_run,
                      reference_rows=reference_rows, max_batches=max_batches)
    workload, model_record, task, columns = (context.workload, context.model_record, context.task, context.columns)
    feature_bin_counts, classes, stream, rows = (context.feature_bin_counts, context.classes, context.stream,
                                                 context.rows)
    base, y, evaluation, initialized = context.base, context.y, context.evaluation, context.initialized
    day_codes, reference = context.day_codes, context.reference

    baseline_rss = current_rss_bytes()
    reference_bytes_max = 0
    histogram_bytes_max = 0
    scanner_bytes_max = 0
    max_reference_rows = 0
    leakage_checks = 0
    configs = []
    base_wall_seconds = float(base.record.get('driver_wall_seconds') or
                              base.record.get('online', {}).get('end_to_end_seconds') or 0.0)

    for threshold in thresholds:
        started = time.perf_counter()
        invoked_all = base.confidence < float(threshold)
        hybrid = {int(k): base.prediction.copy() for k in ks}
        invoked_rows = 0
        vote_rows = {int(k): 0 for k in ks}
        retrieval_seconds = 0.0
        quads = 0
        for t in range(len(stream.batch_offsets) - 1):
            lo, hi = int(stream.batch_offsets[t]), int(stream.batch_offsets[t + 1])
            query_mask = invoked_all[lo:hi]
            invoked_rows += int(query_mask.sum())
            if not query_mask.any():
                continue
            if reference.kind == 'fixed_train':
                ref_bins, ref_y = reference.bins, reference.y
                row_count = len(ref_y)
            else:
                row_count = released_prefix(stream.plan_origin, stream.delay, t)
                ref_bins, ref_y = reference.bins[:row_count], reference.y[:row_count]
                if row_count:
                    if int(stream.plan_origin[row_count - 1]) >= t - stream.delay:
                        raise AssertionError(f'batch {t}: a reference label originates after t - delay')
                    if int(stream.plan_assignment[row_count - 1]) >= lo:
                        raise AssertionError(f'batch {t}: a reference row is not from an earlier batch')
                leakage_checks += 1
            max_reference_rows = max(max_reference_rows, row_count)
            reference_bytes_max = max(reference_bytes_max, ref_bins.nbytes + ref_y.nbytes)
            queries = stream.bins[lo:hi][query_mask]
            histogram_bytes_max = max(histogram_bytes_max,
                                      queries.shape[0] * len(classes) * (len(columns) + 1) * 8)
            scan_stats = {}
            scan_started = time.perf_counter()
            counts = knn_counts(ref_bins, ref_y, queries, classes, feature_bin_counts, ks, stats=scan_stats)
            retrieval_seconds += time.perf_counter() - scan_started
            scanner_bytes_max = max(scanner_bytes_max, int(scan_stats.get('scanner_bytes', 0)))
            quads += len(queries)
            query_positions = np.flatnonzero(query_mask) + lo
            for k in ks:
                knn_pred, has_vote = knn_prediction(counts[int(k)], classes)
                target = hybrid[int(k)]
                target[query_positions[has_vote]] = knn_pred[has_vote]
                vote_rows[int(k)] += int(has_vote.sum())
            del counts
        elapsed = time.perf_counter() - started
        for k in ks:
            prediction = hybrid[int(k)]
            invoked_eval = invoked_all & evaluation
            metrics = _metrics(y[evaluation], prediction[evaluation])
            known = evaluation & initialized
            known_metrics = _metrics(y[known], prediction[known])
            corrections = correction_stats(y, base.prediction, prediction, evaluation, invoked_all)
            per_day = daily_metrics(y, prediction, evaluation, day_codes, stream.days)
            base_per_day = daily_metrics(y, base.prediction, evaluation, day_codes, stream.days)
            for day, values in per_day.items():
                base_values = base_per_day[day]
                values['base_accuracy'] = base_values['accuracy']
                values['accuracy_delta_vs_base'] = values['accuracy'] - base_values['accuracy']
                values['base_macro_f1'] = base_values['macro_f1']
                values['macro_f1_delta_vs_base'] = values['macro_f1'] - base_values['macro_f1']
                rows_day = evaluation & (day_codes == stream.days.index(day))
                values['corrected_rows'] = int(((base.prediction != y) & (prediction == y) & rows_day).sum())
                values['harmed_rows'] = int(((base.prediction == y) & (prediction != y) & rows_day).sum())
                values['mcnemar_p_value'] = mcnemar_test(values['corrected_rows'], values['harmed_rows'])['p_value']
            onset = workload.manifest.get('scenario', {}).get('onset_day')
            recovery = (recovery_summary(y, base.prediction, prediction, evaluation, day_codes, stream.days, onset)
                        if onset else {'available': False, 'reason': 'scenario has no onset day'})
            base_metrics = _metrics(y[evaluation], base.prediction[evaluation])
            configs.append({
                'policy': policy,
                'threshold': float(threshold),
                'k': int(k),
                'accuracy': metrics['accuracy'],
                'macro_f1': metrics['macro_f1'],
                'macro_precision': metrics['macro_precision'],
                'macro_recall': metrics['macro_recall'],
                'evaluation_rows': metrics['rows'],
                'classes_in_truth': metrics['classes_in_truth'],
                'known_class_accuracy': known_metrics['accuracy'],
                'known_class_macro_f1': known_metrics['macro_f1'],
                'known_class_rows': known_metrics['rows'],
                'base_accuracy': base_metrics['accuracy'],
                'base_macro_f1': base_metrics['macro_f1'],
                'accuracy_delta_vs_base': metrics['accuracy'] - base_metrics['accuracy'],
                'macro_f1_delta_vs_base': metrics['macro_f1'] - base_metrics['macro_f1'],
                'invocation_rate_all': _safe_div(invoked_rows, rows),
                'invocation_rate_evaluation': _safe_div(int(invoked_eval.sum()), int(evaluation.sum())),
                'vote_coverage_all': _safe_div(vote_rows[int(k)], invoked_rows),
                **corrections,
                'per_day': per_day,
                'recovery': recovery,
                'cost': {
                    'threshold_scan_seconds': retrieval_seconds,
                    'threshold_config_seconds': elapsed,
                    'retrieval_queries': quads,
                    'retrieval_queries_per_second': _safe_div(quads, retrieval_seconds),
                    'base_online_wall_seconds': base_wall_seconds,
                    'base_online_throughput_flows_per_second': base.record.get('online', {}).get(
                        'throughput_flows_per_second'),
                    'amortized_flows_per_second': _safe_div(rows, base_wall_seconds + retrieval_seconds),
                    'note': 'retrieval_seconds is one exact scan shared by every k at this threshold; base online '
                            'wall is the saved pipeline run for the corresponding policy A or B',
                },
            })
        del hybrid

    peaks = peak_rss_bytes()
    return {
        'experiment': 'hybrid-rf-knn',
        'policy': policy,
        'policy_definition': {
            'C': 'frozen RF + selective kNN over original TRAIN reference rows',
            'D': 'frozen RF + selective kNN over all labels released so far',
            'E': 'daily-retrained RF + selective kNN over all labels released so far',
        }[policy],
        'workload': {
            'path': str(workload_path),
            'workload_id': workload.workload_id,
            'content_id': workload.manifest['content_id'],
            'task': task,
            'feature_set': model_record['settings']['feature_set'],
            'features': len(columns),
            'rows': rows,
            'batches': len(stream.batch_offsets) - 1,
            'delay_batches': stream.delay,
            'scenario': workload.manifest.get('scenario'),
        },
        'model': {'model_key': model_record['model_key'], 'sha256': model_record['sha256'],
                  'trained_classes': list(model_record['trained_classes']),
                  'n_estimators': model_record['settings']['n_estimators']},
        'base': {'run': base.name, 'model_key': base.record.get('model', {}).get('model_key'),
                 'sha256': base.record.get('model', {}).get('sha256'),
                 'components': base.record.get('coordinator', {}).get('components'),
                 'evaluation_only': (base.quality or {}).get('quality', {}).get('evaluation_only'),
                 'per_day': (base.quality or {}).get('quality', {}).get('per_day')},
        'reference': {**reference.detail, 'kind': reference.kind, 'rows': len(reference.y)},
        'protocol': {
            'thresholds': [float(t) for t in thresholds],
            'ks': [int(k) for k in ks],
            'invocation': 'kNN is invoked iff RF max-probability < threshold',
            'override': 'replace the RF label with the kNN plurality label; no-vote rows keep the RF label',
            'tie_break': 'tie-inclusive kth-distance votes, np.argmax toward the first label-space class',
            'distance': 'mismatch count over valid binned features (repo categorical distance)',
            'index': 'exact packed brute force; no approximate index',
            'reference_leakage': {
                'rule': ('fixed pre-deployment TRAIN rows; no delayed labels' if reference.kind == 'fixed_train'
                         else 'a label released from origin o is used only at prediction batches t with o + delay < t'),
                'delayed_release_checks': leakage_checks,
            },
            'note': 'post-hoc hybrid layer over saved RF predictions; labels are used only at their release time',
        },
        'cost': {
            'peak_rss_bytes': peaks,
            'baseline_rss_bytes': baseline_rss,
            'peak_minus_baseline_bytes': max(0, peaks - baseline_rss),
            'reference_bytes_max': int(reference_bytes_max),
            'histogram_bytes_max': int(histogram_bytes_max),
            'scanner_bytes_max': int(scanner_bytes_max),
            'max_reference_rows': int(max_reference_rows),
            'platform': platform.platform(),
            'rss_units': 'bytes on macOS, converted from KiB on Linux',
        },
        'configs': configs,
    }


def diagnose(workload_path, model_dir, policy, *, runs_dir='results/hybrid-rf-knn/runs', base_run=None,
             reference_rows=20000, max_batches=None, k=1,
             bands=((0.0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.000001))):
    """Always-on kNN diagnostic: base vs kNN accuracy inside each RF-confidence band.

    This is not policy C/D/E; it asks whether any confidence band exists in which the kNN vote is better than the
    RF prediction. That is a necessary condition for selective correction to help. One exact scan per batch.
    """
    context = prepare(workload_path, model_dir, policy, runs_dir=runs_dir, base_run=base_run,
                      reference_rows=reference_rows, max_batches=max_batches)
    workload, model_record, task, columns = (context.workload, context.model_record, context.task, context.columns)
    feature_bin_counts, classes, stream, rows = (context.feature_bin_counts, context.classes, context.stream,
                                                 context.rows)
    base, y, evaluation, reference = context.base, context.y, context.evaluation, context.reference
    prediction = np.full(rows, -1, dtype=np.int16)
    has_vote = np.zeros(rows, dtype=bool)
    baseline_rss = current_rss_bytes()
    retrieval_seconds, scanned_rows = 0.0, 0
    for t in range(len(stream.batch_offsets) - 1):
        lo, hi = int(stream.batch_offsets[t]), int(stream.batch_offsets[t + 1])
        if reference.kind == 'fixed_train':
            ref_bins, ref_y = reference.bins, reference.y
        else:
            n = released_prefix(stream.plan_origin, stream.delay, t)
            if not n:
                continue
            ref_bins, ref_y = reference.bins[:n], reference.y[:n]
        started = time.perf_counter()
        counts = knn_counts(ref_bins, ref_y, stream.bins[lo:hi], classes, feature_bin_counts, [int(k)])
        retrieval_seconds += time.perf_counter() - started
        scanned_rows += hi - lo
        knn_pred, vote = knn_prediction(counts[int(k)], classes)
        prediction[lo:hi], has_vote[lo:hi] = knn_pred, vote
    table = []
    for lo, hi in bands:
        mask = evaluation & has_vote & (base.confidence >= lo) & (base.confidence < hi)
        if not mask.any():
            continue
        table.append({
            'confidence_low': float(lo), 'confidence_high': float(hi), 'rows': int(mask.sum()),
            'base_accuracy': float((base.prediction[mask] == y[mask]).mean()),
            'knn_accuracy': float((prediction[mask] == y[mask]).mean()),
            'accuracy_delta_vs_base': float((prediction[mask] == y[mask]).mean()
                                            - (base.prediction[mask] == y[mask]).mean()),
        })
    all_rows = evaluation & has_vote
    return {
        'experiment': 'hybrid-rf-knn',
        'analysis': 'confidence-band diagnostic (always-on kNN, not a selective policy)',
        'policy': policy,
        'k': int(k),
        'workload': {'path': str(workload_path), 'workload_id': workload.workload_id,
                     'content_id': workload.manifest['content_id'], 'task': task,
                     'rows': rows, 'feature_set': model_record['settings']['feature_set'],
                     'features': len(columns), 'delay_batches': stream.delay},
        'base': {'run': base.name},
        'reference': {**reference.detail, 'kind': reference.kind, 'rows': len(reference.y)},
        'all_evaluation_rows': {
            'rows_with_vote': int(all_rows.sum()), 'evaluation_rows': int(evaluation.sum()),
            'vote_coverage': _safe_div(all_rows.sum(), evaluation.sum()),
            'base_accuracy': float((base.prediction[all_rows] == y[all_rows]).mean()) if all_rows.any() else None,
            'knn_accuracy': float((prediction[all_rows] == y[all_rows]).mean()) if all_rows.any() else None,
        },
        'bands': table,
        'cost': {'retrieval_seconds': retrieval_seconds, 'scanned_rows': scanned_rows,
                 'retrieval_queries_per_second': _safe_div(scanned_rows, retrieval_seconds),
                 'peak_rss_bytes': peak_rss_bytes(), 'baseline_rss_bytes': baseline_rss,
                 'platform': platform.platform()},
    }


# --------------------------------------------------------------------------------------------- report


def _fmt(value, digits=4):
    if value is None:
        return '—'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def _fmt_p(value):
    return '—' if value is None else f'{value:.3g}'


def _post_onset_accuracy(quality, onset_day):
    if not quality:
        return None
    per_day = quality['quality']['per_day']
    days = list(per_day)
    if onset_day not in days:
        return None
    rows = [per_day[day] for day in days[days.index(onset_day):] if per_day[day]['rows']]
    if not rows:
        return None
    return sum(r['accuracy'] * r['rows'] for r in rows) / sum(r['rows'] for r in rows)


def report(runs_dir, hybrid_dir, out_prefix):
    runs_dir, hybrid_dir = Path(runs_dir), Path(hybrid_dir)
    rows, cost_rows = [], []
    quality, records = {}, {}
    for name in ('A-frozen-v2', 'B-daily-d0'):
        path = runs_dir / name / 'quality.json'
        if path.exists():
            quality[name] = json.loads(path.read_text())
        path = runs_dir / name / 'run.json'
        if path.exists():
            records[name] = json.loads(path.read_text())
    hybrid_data = {}
    for policy in ('C', 'D', 'E'):
        path = hybrid_dir / f'{policy}.json'
        if path.exists():
            hybrid_data[policy] = json.loads(path.read_text())
    onset_day = next((data['workload']['scenario']['onset_day'] for data in hybrid_data.values()
                      if data['workload'].get('scenario', {}).get('onset_day')), None)
    frozen_post = (_post_onset_accuracy(quality['A-frozen-v2'], onset_day)
                   if onset_day and 'A-frozen-v2' in quality else None)
    for name, label in (('A-frozen-v2', 'A frozen RF'), ('B-daily-d0', 'B daily RF')):
        if name not in quality:
            continue
        q = quality[name]['quality']
        post = _post_onset_accuracy(quality[name], onset_day)
        rows.append({'policy': label, 'base': 'A', 'threshold': None, 'k': None,
                     'accuracy': q['evaluation_only']['accuracy'],
                     'macro_f1': q['evaluation_only']['macro_f1'],
                     'invocation_rate_evaluation': 0.0, 'overridden_rows': 0,
                     'corrected_rows': 0, 'harmed_rows': 0, 'mcnemar_p_value': None,
                     'post_onset_accuracy_delta_vs_base': (
                         None if post is None or frozen_post is None else post - frozen_post)})
        record = records.get(name, {})
        rss = record.get('phases', {}).get('P7_online', {}).get('rss', {}) or {}
        cost_rows.append({
            'policy': label, 'base': 'A', 'reference_rows': 0, 'max_reference_rows': 0,
            'retrieval_seconds_at_0.6_k1': 0.0, 'retrieval_queries_at_0.6_k1': 0,
            'retrieval_queries_per_second_at_0.6_k1': None,
            'base_online_seconds': record.get('driver_wall_seconds'),
            'amortized_flows_per_second_at_0.6_k1': record.get('online', {}).get('throughput_flows_per_second'),
            'observed_peak_rss_mib': (rss.get('sampled_peak_bytes') or 0) / 2 ** 20 or None,
        })
    for policy, data in hybrid_data.items():
        base_label = 'A' if policy in ('C', 'D') else 'B'
        for config in data['configs']:
            rows.append({
                'policy': policy, 'base': base_label, 'threshold': config['threshold'], 'k': config['k'],
                'accuracy': config['accuracy'], 'macro_f1': config['macro_f1'],
                'invocation_rate_evaluation': config['invocation_rate_evaluation'],
                'overridden_rows': config['overridden_rows'],
                'corrected_rows': config['corrected_rows'],
                'harmed_rows': config['harmed_rows'],
                'mcnemar_p_value': config['mcnemar_p_value'],
                'post_onset_accuracy_delta_vs_base':
                    config['recovery'].get('post_onset_accuracy_delta_vs_base'),
            })
        config = next((c for c in data['configs'] if c['threshold'] == 0.6 and c['k'] == 1), data['configs'][0])
        cost_rows.append({
            'policy': policy, 'base': base_label, 'reference_rows': data['reference']['rows'],
            'max_reference_rows': data['cost']['max_reference_rows'],
            'retrieval_seconds_at_0.6_k1': config['cost']['threshold_scan_seconds'],
            'retrieval_queries_at_0.6_k1': config['cost']['retrieval_queries'],
            'retrieval_queries_per_second_at_0.6_k1': config['cost']['retrieval_queries_per_second'],
            'base_online_seconds': config['cost']['base_online_wall_seconds'],
            'amortized_flows_per_second_at_0.6_k1': config['cost']['amortized_flows_per_second'],
            'observed_peak_rss_mib': data['cost']['peak_rss_bytes'] / 2 ** 20,
        })
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv = out_prefix.with_suffix('.csv')
    header = ['policy', 'base', 'threshold', 'k', 'accuracy', 'macro_f1', 'invocation_rate_evaluation',
              'overridden_rows', 'corrected_rows', 'harmed_rows', 'mcnemar_p_value',
              'post_onset_accuracy_delta_vs_base']
    with csv.open('w') as f:
        f.write(','.join(header) + '\n')
        for row in rows:
            f.write(','.join('' if row[key] is None else str(row[key]) for key in header) + '\n')
    md = out_prefix.with_suffix('.md')
    with md.open('w') as f:
        f.write('# Hybrid RF + selective kNN: feasibility matrix\n\n')
        f.write('S1 fold 0, CESNET-TLS22 XS 100K workload. Metrics are on STREAM evaluation-only rows. '
                'Deltas and McNemar tests compare every row with its `base` column: A for A, B, C and D; '
                'B for E.\n\n')
        f.write('| Policy | Base | Threshold | k | Accuracy | Macro-F1 | Invocation | Overridden | Corrected | Harmed | McNemar p | Post-onset Δacc |\n')
        f.write('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n')
        for row in rows:
            f.write('| ' + ' | '.join([
                str(row['policy']), str(row['base']), _fmt(row['threshold'], 1), _fmt(row['k']),
                _fmt(row['accuracy']), _fmt(row['macro_f1']), _fmt(row['invocation_rate_evaluation']),
                str(row['overridden_rows']), str(row['corrected_rows']), str(row['harmed_rows']),
                _fmt_p(row['mcnemar_p_value']), _fmt(row['post_onset_accuracy_delta_vs_base']),
            ]) + ' |\n')
        f.write('\n## Cost at threshold 0.6, k = 1\n\n')
        f.write('Retrieval seconds are one exact packed scan shared by k = 1, 5 and 10. Base online seconds come '
                'from the saved A or B pipeline run. C/D/E peak RSS was measured in a separate analysis process '
                'that loads the binned STREAM, the saved predictions and the reference; it does not include the '
                'base RF or B refit memory and is not additive with the base run peak.\n\n')
        f.write('| Policy | Base | Reference rows | Max released rows | Retrieval s | Queries/s | Base online s | Amortized flows/s | Observed peak RSS MiB |\n')
        f.write('| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n')
        for row in cost_rows:
            f.write('| ' + ' | '.join([
                str(row['policy']), str(row['base']), str(row['reference_rows']), str(row['max_reference_rows']),
                _fmt(row['retrieval_seconds_at_0.6_k1'], 2),
                _fmt(row['retrieval_queries_per_second_at_0.6_k1'], 1),
                _fmt(row['base_online_seconds'], 2),
                _fmt(row['amortized_flows_per_second_at_0.6_k1'], 1),
                _fmt(row['observed_peak_rss_mib'], 1),
            ]) + ' |\n')
    return {'csv': str(csv), 'md': str(md), 'rows': len(rows), 'cost_rows': len(cost_rows)}


# --------------------------------------------------------------------------------------------- CLI


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m experiments.hybrid_rf_knn', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('base', help='reproduce base run A (frozen) or B (daily full refit)')
    b.add_argument('--workload', required=True)
    b.add_argument('--model-dir', required=True)
    b.add_argument('--policy', choices=('A', 'B'), required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--max-batches', type=int, default=None, help='diagnostic only; the experiment used all batches')
    a = sub.add_parser('analyze', help='run one hybrid policy over saved base predictions')
    a.add_argument('--workload', required=True)
    a.add_argument('--model-dir', required=True)
    a.add_argument('--policy', choices=sorted(POLICY_SPECS), required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--runs-dir', default='results/hybrid-rf-knn/runs')
    a.add_argument('--base-run', default=None)
    a.add_argument('--thresholds', nargs='+', type=float, default=list(DEFAULT_THRESHOLDS))
    a.add_argument('--ks', nargs='+', type=int, default=list(DEFAULT_KS))
    a.add_argument('--reference-rows', type=int, default=20000)
    a.add_argument('--max-batches', type=int, default=None)
    d = sub.add_parser('diagnose', help='always-on kNN accuracy inside RF-confidence bands (not a policy)')
    d.add_argument('--workload', required=True)
    d.add_argument('--model-dir', required=True)
    d.add_argument('--policy', choices=sorted(POLICY_SPECS), required=True)
    d.add_argument('--out', required=True)
    d.add_argument('--runs-dir', default='results/hybrid-rf-knn/runs')
    d.add_argument('--base-run', default=None)
    d.add_argument('--reference-rows', type=int, default=20000)
    d.add_argument('--max-batches', type=int, default=None)
    d.add_argument('--k', type=int, default=1)
    r = sub.add_parser('report', help='assemble A/B/C/D/E tables')
    r.add_argument('--runs-dir', default='results/hybrid-rf-knn/runs')
    r.add_argument('--hybrid-dir', default='results/hybrid-rf-knn/hybrid')
    r.add_argument('--out', default='results/hybrid-rf-knn/summary')
    args = parser.parse_args(argv)
    if args.command == 'base':
        print(json.dumps(run_base(args.workload, args.model_dir, args.policy, args.out,
                                  max_batches=args.max_batches), default=str))
    elif args.command == 'analyze':
        result = analyze(args.workload, args.model_dir, args.policy, runs_dir=args.runs_dir,
                         base_run=args.base_run, thresholds=args.thresholds, ks=args.ks,
                         reference_rows=args.reference_rows, max_batches=args.max_batches)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1, default=str) + '\n')
        print(json.dumps({'out': str(out), 'policy': result['policy'],
                          'configs': len(result['configs']),
                          'peak_rss_bytes': result['cost']['peak_rss_bytes']}))
    elif args.command == 'diagnose':
        result = diagnose(args.workload, args.model_dir, args.policy, runs_dir=args.runs_dir,
                          base_run=args.base_run, reference_rows=args.reference_rows,
                          max_batches=args.max_batches, k=args.k)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1, default=str) + '\n')
        print(json.dumps({'out': str(out), 'policy': result['policy'], 'k': result['k'],
                          'bands': len(result['bands']),
                          'peak_rss_bytes': result['cost']['peak_rss_bytes']}))
    else:
        print(json.dumps(report(args.runs_dir, args.hybrid_dir, args.out)))


if __name__ == '__main__':
    main()
