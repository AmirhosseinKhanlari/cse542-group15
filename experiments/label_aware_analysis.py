"""Post-hoc tables for the local label-timing experiment; no evaluator is attached to a serving policy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.final_tables import N_BOOT, _class_counts, _macro_f1
from pipeline.kernel.frozen import _metrics
from pipeline.workload.reader import EvaluationLabels, Workload


def batch_weights(day_codes, selected):
    """Observed, day-stratified bootstrap, then leave-one-day-out weights; shared by both arms of every pair."""
    rng = np.random.default_rng(0)
    days = np.unique(day_codes[selected])
    weights = np.zeros((N_BOOT + 1 + (len(days) if len(days) > 1 else 0), len(day_codes)))
    weights[0] = selected
    for i, day in enumerate(days):
        indices = np.flatnonzero(selected & (day_codes == day))
        n = len(indices)
        weights[1:N_BOOT + 1, indices] = rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT)
        if len(days) > 1:
            weights[N_BOOT + 1 + i] = selected & (day_codes != day)
    return weights


def scores(counts, weights):
    tp, fp, fn = (weights @ by_batch for by_batch in counts)
    accuracy = tp.sum(axis=1) / (tp + fn).sum(axis=1)
    macro_f1 = [_macro_f1(a, b, c) for a, b, c in zip(tp, fp, fn)]
    return np.column_stack([accuracy, macro_f1])


def fit_events(record, events, onset, origins, planned_uids):
    """Audit the exact training UID digest before joining onset metadata to the already completed run."""
    rows = []
    policy = record['policy']
    previous = -1
    release_batch = origins + record['delay_batches']
    for entry in record['updates']:
        if not entry['training_rows']:
            continue
        t = entry['after_batch']
        released = release_batch <= t
        newly_released = released & (release_batch > previous)
        uid_digest = hashlib.sha256(np.ascontiguousarray(planned_uids[released]).tobytes()).hexdigest()
        if (uid_digest != entry['costs']['released_row_uid_sha256']
                or released.sum() != entry['costs']['training_rows']['released']
                or newly_released.sum() != entry['new_labels']):
            raise ValueError(f"{record['name']} batch {t}: refit does not match the released plan")

        alarm = wait_from = ready = None
        if policy == 'C':
            alarm = wait_from = ready = t
        elif policy.startswith('E-'):
            alarm = wait_from = record['anchors'][str(t)]
            ready = release_batch[released & (origins >= alarm)][int(policy.split('-')[1]) - 1]
        elif policy.startswith('O-'):
            wait_from = onset
            variant = policy.split('-')[1]
            if variant == 'now':
                ready = onset
            else:
                n = 1 if variant == 'first' else int(variant)
                ready = release_batch[released & (origins >= onset)][n - 1]
        elif policy.startswith('D-'):
            wait_from = max(0, previous)
            n = int(policy.split('-')[1])
            ready = release_batch[newly_released][n - 1]

        wait_seconds = None
        if wait_from is not None:
            start = events[wait_from]['end_s']
            if policy.startswith('D-') and previous == -1:
                start = events[0]['start_s']
            wait_seconds = 0.0 if wait_from == t else entry['stall_start_s'] - start
        rows.append({
            'cell': record['name'], 'after_batch': t, 'first_prediction_batch': t + 1 if entry['deployed'] else None,
            'day': events[t]['segment'], 'new_labels': entry['new_labels'], 'released_labels': int(released.sum()),
            'post_onset_labels': int((released & (origins >= onset)).sum()),
            'new_post_onset_labels': int((newly_released & (origins >= onset)).sum()),
            'alarm_batch': alarm,
            'post_alarm_labels': int((released & (origins >= alarm)).sum()) if alarm is not None else None,
            'wait_from_batch': wait_from, 'threshold_met_batch': ready,
            'wait_batches': t - wait_from if wait_from is not None else None,
            'wait_replay_seconds': wait_seconds, 'batches_after_threshold': t - ready if ready is not None else None,
            'fit_seconds': entry['seconds'], 'update_wall_seconds': entry['wall_seconds'],
            'peak_fit_rss_mib': entry['memory']['sampled_peak_rss_bytes'] / 2**20,
        })
        previous = t
    return rows


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, destination):
    protocol = json.loads((root / 'protocol.json').read_text())
    w = Workload(protocol['workload'])
    if w.workload_id != protocol['workload_id'] or w.manifest['content_id'] != protocol['content_id']:
        raise ValueError('evaluation workload differs from the protocol')
    labels = EvaluationLabels(w, protocol['model_settings']['task'])
    evaluate = ~labels.eligible
    schedule = w.schedule
    day_codes = schedule[:, 1]
    onset_day = w.manifest['scenario']['onset_day']
    onset = int(np.flatnonzero(day_codes == labels.days.index(onset_day))[0])
    batch = np.repeat(np.arange(len(schedule)), schedule[:, 3])
    records = {name: json.loads((root / name / 'run.json').read_text()) for name in protocol['cells']}
    oracles = [r for r in records.values() if r['policy'].startswith('O-')]
    if any(len(r['versions']) != 2 or r['refitting']['candidates_fitted'] != 1 for r in oracles):
        raise ValueError('the single-refit comparison needs exactly one deployed fit per oracle')
    common_start = max(r['versions'][1]['from_batch'] for r in oracles)
    periods = {'overall': np.ones(len(schedule), bool), 'post_onset': np.arange(len(schedule)) >= onset}
    oracle_suffix = 'common_oracle_suffix'
    periods[oracle_suffix] = np.arange(len(schedule)) >= common_start
    weights = {p: batch_weights(day_codes, mask) for p, mask in periods.items()}
    plan = w.path / 'stream'
    origins = np.load(plan / 'label_plan_batch.npy').astype(np.int64)
    planned_uids = np.load(plan / 'label_plan_row_uid.npy')
    positions = np.load(plan / 'label_plan_position.npy')
    if (np.any(np.diff(origins) < 0) or not np.array_equal(origins, batch[positions])
            or not np.array_equal(planned_uids, labels.row_uid[positions]) or evaluate[positions].any()):
        raise ValueError('label plan disagrees with arrival order, row identity or evaluation partition')

    summary, daily, fits, pairs = [], [], [], []
    samples, fit_counts = {}, {}
    releases = None
    for name, record in records.items():
        run = root / name
        if any(record[k] != protocol[k] for k in ('workload_id', 'content_id', 'model_sha256')):
            raise ValueError(f'{name}: experiment identity mismatch')
        row = {'cell': name, 'status': record['status']}
        summary.append(row)
        if row['status'] == 'refused':
            row.update(hold_null_rate=record['admission'].get('holdout_null_rate'),
                       hold_limit=record['admission'].get('limit'))
            continue
        if releases is None:
            releases = record['label_digests']
        if releases != record['label_digests'] or not np.array_equal(np.load(run / 'row_uid.npy'), labels.row_uid):
            raise ValueError(f'{name}: unpaired row IDs or differing label budget')
        pred = np.load(run / 'predictions.npy')
        counts = _class_counts(labels.y, pred, evaluate, batch, len(schedule), np.unique(labels.y[evaluate]))
        for period, mask in periods.items():
            if period == oracle_suffix and not name.startswith('O-'):
                continue
            sample = scores(counts, weights[period])
            samples[name, period] = sample
            included = evaluate & mask[batch]
            metrics = _metrics(labels.y[included], pred[included])
            if not np.allclose(sample[0], [metrics['accuracy'], metrics['macro_f1']]):
                raise ValueError(f'{name}: bootstrap point estimate disagrees with the evaluator')
            row.update({f'{period}_{k}': metrics[k] for k in ('rows', 'accuracy', 'macro_f1')})
        for day in labels.days:
            selected = evaluate & (labels.day == day)
            metrics = _metrics(labels.y[selected], pred[selected])
            daily.append({'cell': name, 'day': day, **{k: metrics[k] for k in ('rows', 'accuracy', 'macro_f1')}})

        events = [json.loads(line) for line in (run / 'events.jsonl').read_text().splitlines()]
        for event, (_, _, _, size, offset) in zip(events, schedule, strict=True):
            digest = hashlib.sha256(pred[offset:offset + size].astype('<i2').tobytes()).hexdigest()
            if digest != event['prediction_sha256']:
                raise ValueError(f"{name} batch {event['t']}: saved predictions differ from serving trace")
        fits.extend(fit_events(record, events, onset, origins, planned_uids))
        phase = record['phase']
        stats = record['refitting']
        fit_counts[name] = stats['candidates_fitted']
        row.update(fits=fit_counts[name], deployed=stats['updates_deployed'], fit_seconds=stats['fit_seconds'],
                   update_wall_seconds=stats['update_wall_seconds'], replay_seconds=phase['wall_seconds'],
                   flows_per_second=phase['flows'] / phase['wall_seconds'],
                   replay_peak_rss_mib=phase['rss']['sampled_peak_bytes'] / 2**20,
                   process_peak_rss_mib=phase['rss']['ru_maxrss_self_bytes'] / 2**20)

    pre_day = labels.days[labels.days.index(onset_day) - 1]
    target = next(d for d in daily if d['cell'] == 'A' and d['day'] == pre_day)
    for row in summary:
        if row['status'] == 'completed':
            post = [d for d in daily if d['cell'] == row['cell'] and d['day'] >= onset_day]
            for metric in ('accuracy', 'macro_f1'):
                crossing = (d['day'] for d in post if d[metric] >= target[metric])
                row[f'first_day_recovering_{metric}'] = next(crossing, None)
    for left, right, design in protocol['comparisons']:
        for period in periods:
            if period == oracle_suffix and not (left.startswith('O-') and right.startswith('O-')):
                continue
            pair = {'cell': left, 'baseline': right, 'design': design, 'period': period}
            pairs.append(pair)
            if (left, period) not in samples or (right, period) not in samples:
                pair['status'] = 'not estimable: HOLD refusal'
                continue
            if design.startswith('matched fits') and fit_counts[left] != fit_counts[right]:
                raise ValueError(f'{left} vs {right}: purported matched control differs in refit count')
            pair.update(status='measured', cell_fits=fit_counts[left], baseline_fits=fit_counts[right])
            delta = samples[left, period] - samples[right, period]
            for i, metric in enumerate(('accuracy', 'macro_f1')):
                lo, hi = np.quantile(delta[1:N_BOOT + 1, i], [.025, .975])
                omit_day = delta[N_BOOT + 1:, i]
                pair.update({f'delta_{metric}': delta[0, i], f'{metric}_lo95': lo, f'{metric}_hi95': hi,
                             f'{metric}_omit_day_min': omit_day.min() if len(omit_day) else None,
                             f'{metric}_omit_day_max': omit_day.max() if len(omit_day) else None})
    destination.mkdir(parents=True, exist_ok=True)
    for table, data in [('summary', summary), ('per_day', daily), ('refits', fits), ('paired', pairs)]:
        write_table(destination / f'{table}.csv', data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root, args.out)
