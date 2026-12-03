"""Controlled local follow-ups for the label-timing feasibility pilot.

The onset-targeted cells are oracle diagnostics, never deployable policies. No detector thresholds are changed.
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from pipeline.kernel import adapt, training
from pipeline.kernel.adapters import PredictionFiles, WorkloadLabelSource, WorkloadSource, hash_partition
from pipeline.kernel.contracts import UpdateContext
from pipeline.kernel.coordinator import Coordinator
from pipeline.kernel.labels import HistoricalReference, LabelFlow, LabelStore, LabelView
from pipeline.workload.ingest import open_stream
from pipeline.workload.reader import EvaluationLabels, LabelOracle, Workload

ROOT = Path(__file__).resolve().parents[1]
BASE_CFG = ROOT / 'configs/bench/final/base.yaml'
BOOTSTRAPS = 1000
BLOCK_LENGTH = 2


class SameBatchLabelStore(LabelStore):
    """Experiment-local store extension: delay zero means end-of-current-batch, still after its prediction."""
    def __init__(self, delay, **kwargs):
        if delay < 0:
            raise ValueError('delay must be nonnegative')
        if delay == 0:
            self.delay = delay
            self.partition = kwargs.pop('partition', None)
            self.backend = kwargs.pop('backend', 'memory')
            if self.backend != 'memory':
                raise ValueError('zero-delay follow-up supports the local memory store only')
            self.chunk_rows = kwargs.pop('chunk_rows', 8192)
            self.width = kwargs.pop('width', None)
            if kwargs:
                raise TypeError(f'unexpected store args: {sorted(kwargs)}')
            self._buffer = {name: [] for name in ('rows', 'row_uid', 'y', 'validation', 'X')}
            self._groups, self._segments = [], []
            self._buffered = self.rows_total = self.consumed_until = 0
            self.last_release_t = -1
            self.releases = []
            self._own_dir = None
            self.peak_memory_bytes = 0
        else:
            super().__init__(delay, **kwargs)


class OneOpportunity:
    name = 'one_refit'

    def __init__(self, batch):
        self.batch = int(batch)
        self.used = False

    def opportunity(self, t, signals):
        if not self.used and t == self.batch:
            self.used = True
            return True
        return False

    def done(self, t, performed):
        pass


class WaitAfterOnset:
    """Oracle-only: anchor at onset and fire at first eligible batch with N released onset-origin labels."""
    name = 'oracle_wait_post_onset_labels'

    def __init__(self, store, onset_batch, threshold):
        self.store, self.onset_batch, self.threshold = store, int(onset_batch), int(threshold)
        self.pending = False
        self.fired = False
        self.ready_batch = None

    def opportunity(self, t, signals):
        if self.fired:
            return False
        if t == self.onset_batch:
            self.pending = True
        if not self.pending:
            return False
        n = sum(rows for release_t, origin, rows in self.store.releases
                if release_t <= t and origin >= self.onset_batch)
        if n >= self.threshold:
            self.fired, self.ready_batch = True, t
            return True
        return False

    def done(self, t, performed):
        pass


class SelectionStore:
    """Present a controlled, fixed-size subset to the existing full-refit updater."""
    def __init__(self, store, mode, n, onset):
        self.store, self.mode, self.n, self.onset = store, mode, int(n), int(onset)

    def unconsumed_count(self):
        return self.store.unconsumed_count()

    def mark_consumed(self):
        return self.store.mark_consumed()

    def available(self):
        view = self.store.available()
        if self.mode == 'base':
            index = np.empty(0, dtype=np.int64)
        else:
            origins = np.asarray(view.groups)
            mask = origins < self.onset if self.mode == 'pre' else origins >= self.onset
            candidates = np.flatnonzero(mask)
            if len(candidates) < self.n:
                raise ValueError(f'{self.mode}: need {self.n} released labels, found {len(candidates)}')
            index = candidates[-self.n:] if self.mode == 'pre' else candidates[:self.n]
        take = lambda value: None if value is None else np.ascontiguousarray(value[index])
        return LabelView(take(view.rows), take(view.row_uid), take(view.y), take(view.X), take(view.groups))

    def training(self):
        return self.available()

    def validation(self):
        return self.store.validation()


class FilteredRefit:
    """Delegate all model fitting, checks and publication to RefitUpdater with a selected label view."""
    def __init__(self, updater, selector):
        self.updater, self.selector = updater, selector
        self.decisions = updater.decisions

    def update(self, context):
        before = len(context.store.available())
        view = self.selector.available()
        info = self.updater.update(UpdateContext(context.t, self.selector, context.history, context.model))
        info['selected_labels'] = len(view)
        info['released_available_before_refit'] = before
        info['selected_uid_sha256'] = hashlib.sha256(np.ascontiguousarray(view.row_uid).tobytes()).hexdigest()
        return info


def onset_batch(workload):
    onset_day = workload.manifest['scenario']['onset_day']
    index = workload.days('STREAM').index(onset_day)
    return int(np.flatnonzero(workload.schedule[:, 1] == index)[0])


def hours_to_batches(hours, schedule):
    if hours < 0:
        raise ValueError('synthetic delay hours must be nonnegative')
    if hours == 0:
        return 0
    day_count = len(np.unique(np.asarray(schedule)[:, 1]))
    return max(1, int(round((hours / 24) * len(schedule) / day_count)))


def fit_cell(out, workload_dir, model_dir, *, name, delay, policy, selector=None, threshold=500):
    out.mkdir()
    workload = Workload(workload_dir)
    forest, model = training.load(model_dir, workload)
    columns = workload.feature_columns(model['settings']['feature_set'])
    task = model['settings']['task']
    partition = hash_partition(workload.spec['labels']['seed'], 0.3)
    store = SameBatchLabelStore(delay, partition=partition)
    flow = LabelFlow(WorkloadLabelSource(LabelOracle(workload, task, delay=delay), workload, origin_groups=True), store)
    batch_source = WorkloadSource(open_stream(workload, columns))
    start = onset_batch(workload)
    if policy == 'immediate':
        trigger = OneOpportunity(start)
        trigger_name = 'oracle_immediate_onset'
    elif policy == 'wait':
        trigger = WaitAfterOnset(store, start, threshold)
        trigger_name = 'oracle_wait_post_onset_labels'
    elif policy == 'fixed':
        trigger = OneOpportunity(selector['fit_batch'])
        trigger_name = 'oracle_fixed_time_subset'
    else:
        raise ValueError(policy)
    deployed = adapt.RetrainableForest(forest, model, columns)
    updater = adapt.RefitUpdater(model_record=model, classes=workload.label_space(task), columns=columns,
                                 cfg={}, withhold_validation=False, delay=delay, publish_dir=out / 'models')
    if selector is not None:
        selector_store = SelectionStore(store, selector['mode'], selector['n'], start)
        updater = FilteredRefit(updater, selector_store)
    history = HistoricalReference.from_workload(workload, columns, task, base_rows=model['settings']['train_rows'])
    sink = PredictionFiles(out, int(workload.schedule[:, 3].sum()))
    coordinator = Coordinator(batch_source, deployed, sink=sink, labels=flow, policy=trigger,
                              updater=updater, history=history, events=out / 'events.jsonl', retain_events=False)
    result = coordinator.run()
    batch_source.close()
    record = {
        'cell': name, 'policy': policy, 'trigger': trigger_name, 'selector': selector, 'delay_batches': delay,
        'delay_hours_nominal': None, 'threshold_post_onset': threshold if policy == 'wait' else None,
        'onset_batch': start, 'ready_batch': getattr(trigger, 'ready_batch', None),
        'pending_at_end': getattr(trigger, 'pending', None), 'workload_id': workload.workload_id,
        'content_id': workload.manifest['content_id'], 'model_sha256': model['sha256'],
        'trained_classes': list(model['trained_classes']),
        'updates': result['updates'], 'versions': result['model_versions'],
        'prediction_digest': result['prediction_digest'], 'phase': result['phases']['replay'],
        'release_ledger': store.releases, 'label_digests': store.digests(),
        'recalibrations': [], 'platform': platform.platform(),
    }
    (out / 'run.json').write_text(json.dumps(record, indent=1) + '\n')
    adapt.remove_published(out / 'models')
    store.close()
    print(f"{name}: fits={adapt.summarize(result['updates'])['candidates_fitted']} wall={result['phases']['replay']['wall_seconds']:.2f}s", flush=True)
    return record


def metric_counts(y, pred, evaluation, batch_ids, batch_count, classes):
    index = {int(label): i for i, label in enumerate(classes)}
    selected = evaluation
    yi = np.array([index[int(v)] for v in y[selected]], dtype=np.int64)
    pi = np.array([index.get(int(v), -1) for v in pred[selected]], dtype=np.int64)
    b = batch_ids[selected]
    k = len(classes)
    counts = [np.zeros((batch_count, k), dtype=np.int64) for _ in range(3)]
    hit = yi == pi
    np.add.at(counts[0], (b[hit], yi[hit]), 1)
    np.add.at(counts[2], (b[~hit], yi[~hit]), 1)
    wrong_prediction_exists = ~hit & (pi >= 0)
    np.add.at(counts[1], (b[wrong_prediction_exists], pi[wrong_prediction_exists]), 1)
    return counts


def bootstrap_weights(day_codes, selected_batches, *, seed=0, repetitions=BOOTSTRAPS, block_length=BLOCK_LENGTH):
    """Circular moving-block bootstrap of whole batches within each day, paired across the compared arms."""
    rng = np.random.default_rng(seed)
    days = np.unique(day_codes[selected_batches])
    out = np.zeros((repetitions + 1, len(day_codes)), dtype=np.int16)
    out[0] = selected_batches
    for day in days:
        ix = np.flatnonzero(selected_batches & (day_codes == day))
        if len(ix) == 0:
            continue
        for r in range(repetitions):
            pick = []
            while len(pick) < len(ix):
                start = int(rng.integers(0, len(ix)))
                pick.extend(ix[(start + np.arange(block_length)) % len(ix)].tolist())
            for b in pick[:len(ix)]:
                out[r + 1, b] += 1
    return out


def metric_draws(counts, weights):
    tp, fp, fn = (weights @ matrix for matrix in counts)
    accuracy = tp.sum(axis=1) / (tp + fn).sum(axis=1)
    denominator = 2 * tp + fp + fn
    per_class = np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1), 0)
    truth_present = (tp + fn) > 0
    macro_f1 = (per_class * truth_present).sum(axis=1) / truth_present.sum(axis=1)
    return {'accuracy': accuracy, 'macro_f1': macro_f1}


def _one_day_weights(day_codes, day_index):
    return (np.asarray(day_codes) == day_index).astype(np.int16)[None, :]


def _refit_rows(record, updates, events, origins, plan_uids, plan_y, plan_apps, holdout_apps, onset):
    output, previous = [], -1
    release_batch = origins + int(record['delay_batches'])
    for update in updates:
        t = int(update['after_batch'])
        available = release_batch <= t
        selector = record.get('selector')
        if selector:
            mode, n = selector['mode'], int(selector['n'])
            if mode == 'base':
                index = np.empty(0, dtype=np.int64)
            else:
                candidates = np.flatnonzero(available & ((origins < onset) if mode == 'pre' else (origins >= onset)))
                index = candidates[-n:] if mode == 'pre' else candidates[:n]
            selected_digest = hashlib.sha256(np.ascontiguousarray(plan_uids[index]).tobytes()).hexdigest()
            if selected_digest != update.get('selected_uid_sha256') or len(index) != update.get('selected_labels'):
                raise ValueError(f"{record['cell']} batch {t}: recency sample did not match the predeclared rows")
        else:
            index = np.flatnonzero(available)
            if len(index) != update['costs']['training_rows']['released']:
                raise ValueError(f"{record['cell']} batch {t}: update uses labels not released by this decision")
            expected = hashlib.sha256(np.ascontiguousarray(plan_uids[available]).tobytes()).hexdigest()
            if update['costs']['released_row_uid_sha256'] != expected:
                raise ValueError(f"{record['cell']} batch {t}: released-label digest mismatch")
        selected_apps = plan_apps[index]
        selected_y = plan_y[index]
        newly = available & (release_batch > previous)
        total_post = int((available & (origins >= onset)).sum())
        new_post = int((newly & (origins >= onset)).sum())
        event = events[t]
        policy_id = record['policy']
        ready = record.get('ready_batch')
        anchor = None
        wait_from = None
        threshold = None
        if policy_id == 'immediate':
            ready = onset
        elif policy_id == 'fixed':
            ready = t
        elif policy_id == 'wait':
            threshold = int(record['threshold_post_onset'])
            anchor = wait_from = onset
            qualifying = available & (origins >= anchor)
            if int(qualifying.sum()) < threshold:
                raise ValueError(f"{record['cell']} fit before the post-onset threshold was released")
            ready = release_batch[qualifying][threshold - 1]
        elif policy_id.startswith('E-'):
            threshold = int(policy_id.split('-')[1])
            anchor = wait_from = int(record['anchors'][str(t)])
            qualifying = available & (origins >= anchor)
            if int(qualifying.sum()) < threshold:
                raise ValueError(f"{record['cell']} fit before the post-alarm threshold was released")
            ready = release_batch[qualifying][threshold - 1]
        elif policy_id.startswith('D-'):
            threshold = int(policy_id.split('-')[1])
            ready = release_batch[newly][threshold - 1]
            wait_from = max(0, previous + 1)
        elif policy_id == 'C':
            alarm_batches = [i for i, e in enumerate(events[:t + 1]) if e.get('signals', {}).get('alarm')]
            anchor = alarm_batches[-1] if alarm_batches else t
            wait_from = anchor
        output.append({
            'cell': record.get('cell', record.get('name')), 'fit_after_batch': t, 'first_serving_batch': t + 1,
            'day': event['segment'], 'delay_batches': record['delay_batches'],
            'released_total': int(available.sum()), 'new_released_since_previous_fit': int(newly.sum()),
            'post_onset_total': total_post, 'new_post_onset_since_previous_fit': new_post,
            'selected_training_labels': update.get('selected_labels', update['costs']['training_rows']['released']),
            'selected_heldout_app_labels': int(np.isin(selected_apps, list(holdout_apps)).sum()),
            'selected_novel_category_15_labels': int((selected_y == 15).sum()),
            'label_threshold': threshold, 'pending_anchor_batch': anchor,
            'post_anchor_labels': int((available & (origins >= anchor)).sum()) if anchor is not None else None,
            'wait_batches_from_anchor': t - wait_from if wait_from is not None else None,
            'batches_after_threshold': t - ready if ready is not None else None,
            'wait_replay_seconds': (update['stall_start_s'] - events[wait_from]['end_s'])
            if wait_from is not None and t > wait_from else 0.0,
            'fit_seconds': update['seconds'], 'update_wall_seconds': update['wall_seconds'],
            'peak_fit_rss_mib': update['memory']['sampled_peak_rss_bytes'] / 2**20,
        })
        previous = t
    return output


def analyze_pairs(root, workload_dir, comparisons, out_csv):
    workload = Workload(workload_dir)
    labels = EvaluationLabels(workload, 'CATEGORY')
    evaluation = ~labels.eligible
    day_codes = workload.schedule[:, 1]
    batch_ids = np.repeat(np.arange(len(day_codes)), workload.schedule[:, 3])
    onset = onset_batch(workload)
    n_rows = len(labels.y)
    table, summaries, daily, refits = [], [], [], []
    metrics, metadata, predictions = {}, {}, {}
    import pyarrow.parquet as pq
    train_labels = np.concatenate([pq.read_table(workload.path / 'labels' / 'TRAIN' / f'{day}.parquet',
                                                 columns=['CATEGORY'])['CATEGORY'].to_numpy()
                                   for day in workload.days('TRAIN')])
    known_classes = np.unique(train_labels)
    known_evaluation = evaluation & np.isin(labels.y, known_classes)
    periods = {'overall': evaluation, 'post_onset': evaluation & (batch_ids >= onset),
               'post_onset_known_classes': known_evaluation & (batch_ids >= onset)}
    plan_rows = np.load(workload.path / 'stream' / 'label_plan_position.npy')
    plan_origins = np.load(workload.path / 'stream' / 'label_plan_batch.npy')
    plan_uids = labels.row_uid[plan_rows]
    import pyarrow.parquet as pq
    plan_apps = np.concatenate([pq.read_table(workload.path / 'labels' / 'STREAM' / f'{day}.parquet',
                                              columns=['APP'])['APP'].to_numpy()
                                for day in workload.days('STREAM')])[plan_rows]
    plan_y = labels.y[plan_rows]
    holdout_apps = set(workload.manifest['scenario']['holdout_apps'])
    if evaluation[plan_rows].any():
        raise ValueError('the planned label set contains evaluation-only rows')
    for folder in root.iterdir():
        if not folder.is_dir() or not (folder / 'run.json').exists():
            continue
        record = json.loads((folder / 'run.json').read_text())
        if record.get('status') == 'refused' or not (folder / 'predictions.npy').exists():
            continue
        if record['workload_id'] != workload.workload_id or record['content_id'] != workload.manifest['content_id']:
            raise ValueError(f'{folder.name}: workload identity mismatch')
        pred = np.load(folder / 'predictions.npy')[:n_rows]
        predictions[folder.name] = pred
        uids = np.load(folder / 'row_uid.npy')[:n_rows]
        if not np.array_equal(uids, labels.row_uid[:n_rows]):
            raise ValueError(f'{folder.name}: unpaired evaluation row IDs')
        events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines()]
        for event, (_, _, _, size, offset) in zip(events, workload.schedule, strict=True):
            digest = hashlib.sha256(pred[offset:offset + size].astype('<i2').tobytes()).hexdigest()
            if digest != event['prediction_sha256']:
                raise ValueError(f'{folder.name} batch {event["t"]}: output differs from coordinator trace')
        daily_stats = []
        for day_index, day in enumerate(labels.days):
            mask = evaluation & (labels.day == day)
            classes = np.unique(labels.y[mask])
            counts_day = metric_counts(labels.y, pred, mask, batch_ids, len(day_codes), classes)
            draw = metric_draws(counts_day, _one_day_weights(day_codes, day_index))
            daily_stats.append({'cell': folder.name, 'day': day, 'rows': int(mask.sum()),
                                'accuracy': float(draw['accuracy'][0]), 'macro_f1': float(draw['macro_f1'][0])})
            daily.append(daily_stats[-1])
        base_pre = next(d for d in daily_stats if d['day'] == labels.days[labels.days.index(
            workload.manifest['scenario']['onset_day']) - 1])
        post_daily = [d for d in daily_stats if d['day'] >= workload.manifest['scenario']['onset_day']]
        record_updates = [u for u in record['updates'] if u.get('training_rows', 0)]
        refits.extend(_refit_rows(record, record_updates, events, plan_origins, plan_uids, plan_y, plan_apps,
                                  holdout_apps, onset))
        alarm_events = [e for e in events if e.get('signals') and e['signals'].get('alarm')]
        summary = {'cell': folder.name, 'delay_batches': record['delay_batches'],
                   'fits': len(record_updates), 'fit_batches': json.dumps([u['after_batch'] for u in record_updates]),
                   'fit_seconds': sum(u['seconds'] for u in record_updates),
                   'update_wall_seconds': sum(u['wall_seconds'] for u in record_updates),
                   'replay_seconds': record['phase']['wall_seconds'],
                   'flows_per_second': record['phase']['flows'] / record['phase']['wall_seconds'],
                   'peak_rss_mib': record['phase']['rss']['sampled_peak_bytes'] / 2**20,
                   'alarm_count': len(alarm_events),
                   'alarm_batches': json.dumps([e['t'] for e in alarm_events]),
                   'alarm_psi_count': sum(bool(e['signals'].get('alarm_psi')) for e in alarm_events),
                   'alarm_uncertain_count': sum(bool(e['signals'].get('alarm_uncertain')) for e in alarm_events),
                   'pending_alarm_at_end': record.get('pending_at_end'),
                   'suspended_at_batch': (record.get('suspension') or {}).get('suspended_from_batch'),
                   'holdout_null_rate': (record.get('admission') or {}).get('holdout_null_rate'),
                   'post_onset_recovery_accuracy_day': next((d['day'] for d in post_daily
                                                               if d['accuracy'] >= base_pre['accuracy']), None),
                   'post_onset_recovery_macro_f1_day': next((d['day'] for d in post_daily
                                                               if d['macro_f1'] >= base_pre['macro_f1']), None)}
        for period in periods:
            row_mask = periods[period]
            selected_batches = np.ones(len(day_codes), dtype=bool) if period == 'overall' else \
                np.arange(len(day_codes)) >= onset
            weights = bootstrap_weights(day_codes, selected_batches)
            counts = metric_counts(labels.y, pred, row_mask, batch_ids, len(day_codes),
                                   np.unique(labels.y[row_mask]))
            metrics[folder.name, period] = metric_draws(counts, weights)
            summary[f'{period}_rows'] = int(row_mask.sum())
            summary[f'{period}_accuracy'] = float(metrics[folder.name, period]['accuracy'][0])
            summary[f'{period}_macro_f1'] = float(metrics[folder.name, period]['macro_f1'][0])
        summaries.append(summary)
        metadata[folder.name] = record
    for left, right, note in comparisons:
        for period in periods:
            if (left, period) not in metrics or (right, period) not in metrics:
                continue
            row = {'left': left, 'right': right, 'period': period, 'comparison': note}
            l, r = metrics[left, period], metrics[right, period]
            for metric in ('accuracy', 'macro_f1'):
                delta = l[metric] - r[metric]
                row[f'delta_{metric}'] = float(delta[0])
                row[f'{metric}_ci95_low'] = float(np.quantile(delta[1:], 0.025))
                row[f'{metric}_ci95_high'] = float(np.quantile(delta[1:], 0.975))
            for key, record in [('left', metadata[left]), ('right', metadata[right])]:
                updates = [u for u in record['updates'] if u.get('training_rows', 0)]
                row[f'{key}_fit_count'] = len(updates)
                row[f'{key}_fit_batches'] = json.dumps([u['after_batch'] for u in updates])
                row[f'{key}_flows_per_second'] = record['phase']['flows'] / record['phase']['wall_seconds']
                row[f'{key}_peak_rss_mib'] = record['phase']['rss']['sampled_peak_bytes'] / 2**20
            table.append(row)
        last_left = [u['after_batch'] for u in metadata[left]['updates'] if u.get('training_rows', 0)]
        last_right = [u['after_batch'] for u in metadata[right]['updates'] if u.get('training_rows', 0)]
        common_batch = max(max(last_left, default=-1), max(last_right, default=-1)) + 1
        common_rows = evaluation & (batch_ids >= common_batch)
        common_weights = bootstrap_weights(day_codes, np.arange(len(day_codes)) >= common_batch)
        classes = np.unique(labels.y[evaluation])
        ldraw = metric_draws(metric_counts(labels.y, predictions[left], common_rows, batch_ids,
                                           len(day_codes), classes), common_weights)
        rdraw = metric_draws(metric_counts(labels.y, predictions[right], common_rows, batch_ids,
                                           len(day_codes), classes), common_weights)
        row = {'left': left, 'right': right, 'period': 'common_after_final_refit', 'comparison': note,
               'common_first_batch': common_batch, 'common_eval_rows': int(common_rows.sum())}
        for metric in ('accuracy', 'macro_f1'):
            delta = ldraw[metric] - rdraw[metric]
            row[f'delta_{metric}'] = float(delta[0])
            row[f'{metric}_ci95_low'] = float(np.quantile(delta[1:], 0.025))
            row[f'{metric}_ci95_high'] = float(np.quantile(delta[1:], 0.975))
        table.append(row)
    def write_rows(path, rows):
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    write_rows(out_csv, table)
    write_rows(out_csv.with_name('summary.csv'), summaries)
    write_rows(out_csv.with_name('per_day.csv'), daily)
    write_rows(out_csv.with_name('refits.csv'), refits)


def run_recency(root, workload_dir, model_dir, *, fit_batch=54, sizes=(100, 250, 500)):
    root.mkdir(parents=True, exist_ok=False)
    cells = []
    for n in sizes:
        for mode in ('base', 'pre', 'post'):
            name = f'{mode}-{n}'
            selector = {'mode': mode, 'n': n, 'fit_batch': fit_batch}
            if mode == 'base':
                selector['n'] = 0
            cells.append(name)
            fit_cell(root / name, workload_dir, model_dir, name=name, delay=10,
                     policy='fixed', selector=selector)
    compare = [(f'post-{n}', f'pre-{n}', f'matched N={n}: post versus pre') for n in sizes]
    compare += [(f'post-{n}', f'base-{n}', f'N={n}: post versus TRAIN only') for n in sizes]
    compare += [(f'pre-{n}', f'base-{n}', f'N={n}: pre versus TRAIN only') for n in sizes]
    compare += [('post-250', 'post-100', 'post-onset dose: 250 versus 100'),
                ('post-500', 'post-250', 'post-onset dose: 500 versus 250'),
                ('pre-250', 'pre-100', 'pre-onset dose: 250 versus 100'),
                ('pre-500', 'pre-250', 'pre-onset dose: 500 versus 250')]
    analyze_pairs(root, workload_dir, compare, root / 'paired.csv')


def analyze_psi_suite(root, workload_dir):
    """Independent block-bootstrap contrasts from a completed, admission-checked PSI suite."""
    root = Path(root)
    protocol = json.loads((root / 'protocol.json').read_text())
    comparisons = list(protocol['comparisons'])
    comparisons += [
        ['C-cap6', 'D-100-cap6', 'matched six refits: immediate monitor vs labels'],
        ['C-cap3', 'D-250-cap3', 'matched three refits: immediate monitor vs labels'],
        ['C-cap2', 'D-500-cap2', 'matched two refits: immediate monitor vs labels'],
    ]
    analyze_pairs(root, workload_dir, comparisons, root / 'paired-block2.csv')


def run_delay(root, workload_dir, model_dir, hours=(0, 3, 6, 12), threshold=500):
    root.mkdir(parents=True, exist_ok=False)
    workload = Workload(workload_dir)
    batches = {h: hours_to_batches(h, workload.schedule) for h in hours}
    mapping = {}
    for h, delay in batches.items():
        for policy in ('immediate', 'wait'):
            name = f'{policy}-{h}h-d{delay}'
            mapping[h, policy] = name
            fit_cell(root / name, workload_dir, model_dir, name=name, delay=delay,
                     policy=policy, threshold=threshold)
            record = json.loads((root / name / 'run.json').read_text())
            record['delay_hours_nominal'] = h
            (root / name / 'run.json').write_text(json.dumps(record, indent=1) + '\n')
    pairs = [(mapping[h, 'wait'], mapping[h, 'immediate'], f'{h} synthetic h, matched one refit') for h in hours]
    pairs += [(mapping[h, 'wait'], mapping[0, 'wait'],
               f'wait-label-delay effect: {h}h versus 0h, identical post-onset label threshold')
              for h in hours if h != 0]
    pairs += [(mapping[h, 'immediate'], mapping[0, 'immediate'],
               f'immediate-label-delay effect: {h}h versus 0h')
              for h in hours if h != 0]
    analyze_pairs(root, workload_dir, pairs, root / 'paired.csv')
    (root / 'delay_map.json').write_text(json.dumps({str(h): n for h, n in batches.items()}, indent=1) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('recency', 'delay'):
        p = sub.add_parser(command)
        p.add_argument('--workload', type=Path, required=True)
        p.add_argument('--model-dir', type=Path, required=True)
        p.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'recency':
        run_recency(args.out, args.workload, args.model_dir)
    else:
        run_delay(args.out, args.workload, args.model_dir)


if __name__ == '__main__':
    main()
