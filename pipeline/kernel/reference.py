"""Reference adapters: the existing Android adaptive-replay components behind the coordinator contracts.

They wrap `Strategy` (keep, incremental, full_retrain, retune_threshold, gated_retrain), `ScheduledPolicy`,
`AlarmPolicy`, `DetectorMonitor`, `ReplayPlan` and `GroupData` unchanged, so the coordinator can be checked against
`pipeline.update_strategies.run_strategy` on identical inputs (tests/test_coordinator_differential.py).
`run_strategy_rows` and `run_strategy_log` rebuild run_strategy's per-batch rows and update log from the coordinator
result; quality is computed post-hoc from the predictions, as the coordinator never sees evaluation labels.
"""
import hashlib

import numpy as np

from pipeline.kernel.contracts import Batch, Output, Release
from pipeline.update_strategies import _by_app, _metrics


class ReplayPlanSource:
    def __init__(self, plan, data):
        self.plan, self.data = plan, data

    def __len__(self):
        return len(self.plan.batches)

    def __iter__(self):
        for t, rows in enumerate(self.plan.batches):
            yield Batch(t, self.plan.phases[t], rows, rows, self.data.X[rows])


class StrategyModel:
    def __init__(self, strategy, threshold):
        self.strategy = strategy
        if strategy.threshold is None:
            strategy.threshold = threshold

    def predict(self, batch):
        probability = self.strategy.adware_probability(batch.X)
        return Output(probability > self.strategy.threshold, probability)

    def state(self):
        return {'trees': self.strategy.trees, 'threshold': self.strategy.threshold}

    def version_info(self):
        return {'trees': self.strategy.trees, 'threshold': self.strategy.threshold}

    @staticmethod
    def digest(output):
        return hashlib.sha256(np.ascontiguousarray(output.score, dtype='<f8').tobytes()).hexdigest()


class ReplayPlanLabelSource:
    def __init__(self, plan, data):
        self.plan, self.data = plan, data

    def planned_rows(self, t):
        return self.plan.labelled[t]

    def release(self, t):
        rows = self.plan.released_after(t)
        return Release(t, t - self.plan.delay, rows, rows, self.data.y[rows], self.data.identity[rows])


class StrategyUpdater:
    """Calls the strategy's own `update` with the store's views, exactly as run_strategy passes them."""

    def __init__(self, strategy):
        self.strategy = strategy

    def update(self, context):
        everything, new = context.store.available(), context.store.unconsumed()
        train_X, train_y = context.history.base()
        loading = self.strategy.materialize_seconds
        extra = {'all_groups': everything.groups} if getattr(self.strategy, 'needs_groups', False) else {}
        info = self.strategy.update(new.X, new.y, train_X, train_y, everything.X, everything.y, **extra)
        info['materialize_seconds'] = self.strategy.materialize_seconds - loading
        return info


class DetectorMonitorAdapter:
    def __init__(self, monitor):
        self.monitor = monitor

    def start(self, model):
        self.monitor.start(model.strategy)

    def observe(self, batch, output, context):
        return self.monitor.check(batch.rows, output.score, context.model.strategy.threshold)

    def model_changed(self, model):
        self.monitor.model_changed(model.strategy)


def run_strategy_rows(result, outputs, plan, data, store):
    """run_strategy's per-batch rows from a coordinator result (post-hoc evaluation)."""
    released_by_t = {}
    offset = 0
    rows_all = store.available().rows
    for t, _, n in store.releases:
        released_by_t[t] = rows_all[offset:offset + n]
        offset += n
    labelled_apps, rows_out = set(), []
    for event, output in zip(result['events'], outputs):
        t = event['t']
        rows = plan.batches[t]
        y, apps, pred = data.y[rows], data.identity[rows], output.prediction
        seen = np.fromiter((app in labelled_apps for app in apps), dtype=bool, count=len(apps))
        row = {'batch': t, 'phase': plan.phases[t], 'update_opportunities_so_far': event['update_opportunities_so_far'],
               'trees': event['model_state']['trees'], 'threshold': event['model_state']['threshold'],
               'flows': int(len(rows)), 'confusion_matrix': _metrics(y, pred), 'by_app': _by_app(apps, y, pred, seen),
               'unseen_flows': plan.counts[t]['unseen'], 'benign_shift_flows': plan.counts[t]['benign_shift']}
        if event['signals'] is not None:
            row['detector'] = event['signals']
        rows_out.append(row)
        newly = released_by_t.get(t, ())
        if len(newly):
            labelled_apps.update(data.identity[newly].tolist())
    return rows_out


def run_strategy_log(result):
    """run_strategy's update log from a coordinator result (model state recorded as `trees_after`)."""
    out = []
    for entry in result['updates']:
        entry = dict(entry)
        entry['trees_after'] = entry.pop('model_state_after')['trees']
        for key in ('model_version_after', 'attempt', 'stall_start_s', 'stall_end_s'):   # coordinator-only provenance
            entry.pop(key, None)
        out.append(entry)
    return out
