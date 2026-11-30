"""M4: CESNET retraining on the shared coordinator (arms B2, B2r, B3, B4u, B4, B-orc).

**What "retraining" means here:** *incremental data collection followed by full model refitting*. Released labels
accumulate in the label store; at an update opportunity a **new** `MulticlassForest` is fitted from scratch on the
base training data (the initial model's TRAIN rows) plus the selected released labels, with the initial model's
hyperparameters and seed. No tree is added to or updated in an existing forest: *incremental model training*
(warm start, added trees, online learners) is not implemented for CESNET and is refused by configuration.

Components (coordinator contracts, `pipeline/kernel/contracts.py`):
- **policies** (`opportunity(t, signals)`, `done(t, performed)`): the existing `ScheduledPolicy` and `AlarmPolicy`
  unchanged, plus `BatchSetPolicy`, a fixed, precomputed set of opportunity batches used for the day-boundary
  schedule (B2), the random-matched timing control (B2r) and the oracle-onset control (B-orc). The oracle control
  reads the injected onset day from workload metadata: it is an **experimental control, not a deployable policy**.
- **model** `RetrainableForest`: `FrozenForest` whose active forest can be replaced between batches.
- **updater** `RefitUpdater`: selection, materialization, candidate fit, budget check, optional multi-class gate
  (`pipeline.kernel.gate`), publication and safe replacement. The structure (evidence precheck before fitting, then
  fit, then paired decision; every opportunity consumes; the deployed model changes only on acceptance) is that of
  `pipeline.validation_gate.GatedRetrain`.

Fairness: every arm uses the same initial artifact, workload, label plan, delay and validation partition (a hash of
the row identity, identical in every arm). Arms with `withhold_validation` (B4u, B4) train on the store's training
view, which never contains a validation row; the others (B2, B2r, B3, B-orc) have no gate and train on every released
label (architecture section 6.1). Evaluation-only STREAM rows are never released to any arm.
"""
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.bench.measure import PhaseMeter, linux_rss
from pipeline.kernel import gate as gate_mod
from pipeline.kernel.adapters import FrozenForest
from pipeline.kernel.contracts import ContractError, LeakageError
from pipeline.kernel.model import MulticlassForest
from pipeline.provenance import file_sha256
from pipeline.workload.spec import sha256_json

TRIGGERS = ('schedule', 'drift', 'random_matched', 'oracle_onset')


# --------------------------------------------------------------------------------------------- policies

class BatchSetPolicy:
    """An update opportunity after each batch in a fixed, precomputed set (deterministic; no state)."""

    def __init__(self, name, batches, description=None):
        self.name = name
        self.batches = sorted(int(t) for t in batches)
        self._set = set(self.batches)
        self.description = description

    def opportunity(self, t, signals):
        return t in self._set

    def done(self, t, performed):
        pass

    def describe(self):
        return {'policy': self.name, 'batches': self.batches, 'description': self.description}


class CooldownAfterAttempt:
    """Wraps the existing `AlarmPolicy` so that a fitted but rejected candidate also restarts the cooldown
    (`retraining.cooldown_after: attempt`). The default (`deployed`) is the existing semantics: only an effective
    update restarts it, so a gate that rejects can refit at every later alarm. A team decision (fairness of fit
    counts between B4 and B4u); the policy algorithm itself is unchanged."""

    def __init__(self, policy, updater):
        self.policy, self.updater = policy, updater
        self.name = policy.name

    def opportunity(self, t, signals):
        return self.policy.opportunity(t, signals)

    def done(self, t, performed):
        self.policy.done(t, performed or self.updater.last_fitted)


class SuspendOnFailedRecalibration:
    """Alarm-triggered retraining is suspended for the rest of the run once a post-update recalibration fails the
    HOLD-null check (`retraining.admission.on_recalibration_failure: suspend`): alarms are still recorded, but they
    open no further opportunity. The rule and the realized rates are recorded; nothing is re-tuned."""

    def __init__(self, policy, monitor, limit):
        self.policy, self.monitor, self.limit = policy, monitor, limit
        self.name = policy.name
        self.suspended_at, self.failed, self.suppressed_alarms, self.checked = None, None, 0, 0

    def _check(self, t):
        recalibrations = self.monitor.recalibrations
        while self.checked < len(recalibrations):
            check = recalibrations[self.checked].get('holdout_null_check') or {}
            self.checked += 1
            if 'rate' not in check:
                raise ContractError('suspension needs the post-update HOLD-null check (recalibration_holdout_check)')
            if self.suspended_at is None and check['rate'] > self.limit:
                self.suspended_at, self.failed = t, {'recalibration': self.checked - 1, 'rate': check['rate'],
                                                     'cp_upper_95': check.get('cp_upper_95')}

    def opportunity(self, t, signals):
        self._check(t)
        if self.suspended_at is not None:
            self.suppressed_alarms += bool(signals and signals.get('alarm'))
            return False
        return self.policy.opportunity(t, signals)

    def done(self, t, performed):
        self.policy.done(t, performed)

    def describe_suspension(self):
        return {'rule': f'suspend alarm-triggered updates when a post-update HOLD-null rate exceeds {self.limit:.4f}',
                'suspended_from_batch': self.suspended_at, 'failed_check': self.failed,
                'alarms_not_acted_on': self.suppressed_alarms}


def day_boundaries(schedule):
    """The last batch of every day except the final day (an update after it would affect no batch)."""
    day = np.asarray(schedule[:, 1])
    last = np.flatnonzero(day[1:] != day[:-1])
    return [int(t) for t in last]


def random_matched(count, lo, hi, min_gap, seed):
    """`count` opportunity batches drawn uniformly from all subsets of [lo, hi] whose consecutive members are at
    least `min_gap` batches apart (the B3 cooldown), seeded. Uniform over valid configurations: draw `count` sorted
    positions from a range shortened by the gaps, then spread them out again."""
    if count < 0 or min_gap < 1:
        raise ValueError('count must be >= 0 and min_gap >= 1')
    if count == 0:
        return []
    span = (hi - lo + 1) - (count - 1) * (min_gap - 1)
    if span < count:
        raise ValueError(f'{count} opportunities with gap {min_gap} do not fit in batches [{lo}, {hi}]')
    rng = np.random.default_rng(seed)
    base = np.sort(rng.choice(span, size=count, replace=False))
    return [int(lo + b + i * (min_gap - 1)) for i, b in enumerate(base)]


def oracle_onset(workload, batches, delay, lag=0):
    """The first batch at which labels of the injected onset are released (onset batch + delay + lag). Uses the
    workload's scenario metadata: an experimental upper-bound control, never a deployable trigger."""
    scenario = workload.manifest['scenario']
    if scenario['kind'] != 'app_holdout':
        raise ContractError('oracle_onset needs injected drift (scenario app_holdout); natural drift has no onset')
    days = workload.days('STREAM')
    onset_index = days.index(scenario['onset_day'])
    first = int(np.flatnonzero(workload.schedule[:batches, 1] >= onset_index)[0])
    t = first + delay + lag
    if t >= batches - 1:
        raise ContractError('the oracle opportunity falls after the last batch')
    return [t], first


# --------------------------------------------------------------------------------------------- model

class RetrainableForest(FrozenForest):
    """The deployed forest, replaceable between batches. Version 0 is the initial artifact; `deploy` installs an
    accepted candidate (already published) for the next batch onward and drops the reference to the old one."""

    def __init__(self, forest, record, columns):
        super().__init__(forest, record, columns)
        self.active = {'model_key': record['model_key'], 'sha256': record['sha256']}

    def deploy(self, forest, identity):
        self.forest = forest
        self.active = identity

    def version_info(self):
        return dict(self.active)


# --------------------------------------------------------------------------------------------- updater

def _bytes(*arrays):
    return int(sum(a.nbytes for a in arrays if a is not None))


class RefitUpdater:
    """Full refit on base + released labels; optional multi-class gate. Returns the coordinator's info dict."""

    def __init__(self, *, model_record, classes, columns, cfg, withhold_validation, criteria=None, publish_dir=None,
                 delay):
        if cfg.get('kind', 'full_refit') != 'full_refit':
            raise ContractError('only full_refit is implemented (incremental model training is not)')
        self.base_record, self.classes, self.columns = model_record, list(classes), list(columns)
        self.settings = model_record['settings']
        self.cfg, self.withhold, self.criteria = cfg, withhold_validation, criteria
        self.publish_dir = Path(publish_dir) if publish_dir is not None else None
        self.delay = delay
        self.version = 0
        self.decisions = []
        self.published = []
        self.training_ids = []
        self.last_fitted = False
        self.evidence_dir = Path(cfg['evidence_dir']) if cfg.get('evidence_dir') else None

    def _training_view(self, store):
        view = store.training() if self.withhold else store.available()
        cap = (self.cfg.get('selection') or {}).get('max_released_rows')
        if cap is not None and len(view) > cap:
            from pipeline.kernel.labels import LabelView
            keep = slice(len(view) - cap, None)                  # the most recent released labels
            view = LabelView(view.rows[keep], view.row_uid[keep], view.y[keep], view.X[keep],
                             None if view.groups is None else view.groups[keep])
        return view

    def _check_leakage(self, context, view):
        if view.groups is not None and len(view) and int(view.groups.max()) > context.t - self.delay:
            raise LeakageError(f'update at batch {context.t}: a training label originates after t - delay')
        if self.withhold and len(view):
            validation = context.store.validation()
            if len(validation) and np.isin(view.row_uid, validation.row_uid).any():
                raise LeakageError('a validation label entered the training view')

    def update(self, context):
        meter = PhaseMeter('update', interval=0.01)
        hwm_before = linux_rss().get('VmHWM')
        incumbent = context.model.version_info()
        cpu0 = time.process_time()
        with meter:
            info = self._update(context)
        info['cpu_seconds'] = time.process_time() - cpu0          # this process (fit is single-threaded by default)
        info['incumbent'] = incumbent
        info['candidate'] = context.model.version_info() if info.get('deployed') else (
            {'deployed': False, 'released_row_uid_sha256': info.get('costs', {}).get('released_row_uid_sha256')})
        info['memory'] = {'sampled_peak_rss_bytes': meter.record['rss']['sampled_peak_bytes'],
                          'rss_before_bytes': meter.record['rss']['baseline_bytes'],
                          'rss_after_bytes': meter.record['rss']['final_bytes'],
                          'sampled_peak_anon_bytes': meter.record['rss']['sampled_peak_anon_bytes'],
                          'vmhwm_before_bytes': hwm_before, 'vmhwm_after_bytes': linux_rss().get('VmHWM'),
                          'sampling': 'RSS sampled every 10 ms during the update (old and candidate models coexist)'}
        return info

    def _update(self, context):
        store, t = context.store, context.t
        costs = {}
        gate_view = None
        if self.criteria is not None:
            gate_view = store.validation()
            clusters = gate_mod.clusters_for(gate_view.groups if gate_view.groups is not None
                                             else np.zeros(len(gate_view)), self.criteria)
            precheck = gate_mod.evidence(gate_view.y, clusters, self.criteria)
            if 'reason' in precheck:
                decision = {'accepted': False, 'criteria': self._criteria(), **precheck}
                return self._result(decision, 0, None, costs, validation_rows=len(gate_view))
        started = time.perf_counter()
        view = self._training_view(store)
        self._check_leakage(context, view)
        base_X, base_y = context.history.base()
        X = np.concatenate([base_X, view.X]) if len(view) else base_X
        y = np.concatenate([base_y, view.y]) if len(view) else base_y
        costs['materialize_seconds'] = time.perf_counter() - started
        costs['training_rows'] = {'base': int(len(base_y)), 'released': int(len(view)), 'total': int(len(y))}
        costs['training_matrix_bytes'] = _bytes(X, y)
        costs['released_view_bytes'] = _bytes(view.X, view.y, view.rows, view.row_uid)
        training_digest = hashlib.sha256(np.ascontiguousarray(view.row_uid).tobytes()).hexdigest()
        costs['released_row_uid_sha256'] = training_digest
        costs['class_support'] = {'training': {int(c): int(n) for c, n in zip(*np.unique(y, return_counts=True))}}
        if self.evidence_dir is not None:                        # instrumentation L2: the consumed label IDs
            self.evidence_dir.mkdir(parents=True, exist_ok=True)
            np.save(self.evidence_dir / f'attempt-{len(self.decisions):04d}-training-row-uid.npy', view.row_uid)
        if self.cfg.get('keep_training_ids'):                    # tests and audits only (opt-in; O(released) memory)
            self.training_ids.append((t, view.row_uid.copy(), None if view.groups is None else view.groups.copy()))
        candidate = MulticlassForest(self.classes, random_state=self.settings['seed'],
                                     n_estimators=self.settings['n_estimators'],
                                     n_jobs=self.settings.get('n_jobs', 1), **self.settings['params'])
        candidate.fit_frame(pd.DataFrame(X, columns=self.columns), y)
        fit_seconds = candidate.training_seconds
        del X, y, base_X, base_y, view
        if not self.cfg.get('cache_base', False):
            context.history.release('base')
        gc.collect()
        t0 = time.perf_counter()
        size = candidate.memory()
        costs['budget_check_seconds'] = time.perf_counter() - t0
        costs['candidate_model'] = size
        budget = self.settings.get('max_model_bytes')
        if budget is not None and size['pickle_bytes'] > budget:
            decision = {'accepted': False, 'reason': f"rejected: candidate model is {size['pickle_bytes']} bytes, "
                                                     f"over the budget of {budget}"}
            return self._result(decision, costs['training_rows']['total'], fit_seconds, costs)
        if self.criteria is not None:
            t0 = time.perf_counter()
            frame = pd.DataFrame(gate_view.X, columns=self.columns)
            deployed_pred, _ = context.model.forest.predict_global(frame)
            candidate_pred, _ = candidate.predict_global(frame)
            decision = gate_mod.evaluate(candidate_pred, deployed_pred, gate_view.y, gate_view.groups, self.criteria)
            costs['validation_seconds'] = time.perf_counter() - t0
            costs['class_support']['validation'] = {int(c): int(n) for c, n in
                                                    zip(*np.unique(gate_view.y, return_counts=True))}
            if self.evidence_dir is not None:                    # L2: reproducible validation evidence
                np.savez_compressed(self.evidence_dir / f'attempt-{len(self.decisions):04d}-validation.npz',
                                    row_uid=gate_view.row_uid, y=gate_view.y, deployed=deployed_pred,
                                    candidate=candidate_pred, groups=gate_view.groups)
        else:
            decision = {'accepted': True, 'reason': 'deployed: no gate'}
        if decision['accepted']:
            identity, costs['publish_seconds'], costs['published_bytes'] = self._publish(candidate, training_digest, t)
            t0 = time.perf_counter()
            context.model.deploy(candidate, identity)
            costs['swap_seconds'] = time.perf_counter() - t0
        else:
            del candidate                                         # a rejected candidate never touches the model
        gc.collect()
        return self._result(decision, costs['training_rows']['total'], fit_seconds, costs,
                            validation_rows=len(gate_view) if gate_view is not None else None)

    def _criteria(self):
        from dataclasses import asdict
        return asdict(self.criteria) if self.criteria is not None else None

    def _publish(self, candidate, training_digest, t):
        """Write the accepted model as a versioned, hash-pinned artifact (the deploy step), then swap."""
        self.version += 1
        identity = {'model_key': sha256_json({'parent_model_key': self.base_record['model_key'],
                                              'version': self.version, 'after_batch': t,
                                              'released_row_uid_sha256': training_digest,
                                              'settings': {k: self.settings[k] for k in
                                                           ('task', 'feature_set', 'seed', 'n_estimators', 'params')}}),
                    'sha256': None, 'parent_model_key': self.base_record['model_key'],
                    'released_row_uid_sha256': training_digest}
        started = time.perf_counter()
        nbytes = None
        if self.publish_dir is not None:
            directory = self.publish_dir / f'v{self.version}'
            directory.mkdir(parents=True)
            candidate.save(directory / 'model.joblib')
            identity['sha256'] = file_sha256(directory / 'model.joblib')
            nbytes = (directory / 'model.joblib').stat().st_size
            (directory / 'model.json').write_text(json.dumps({**identity, 'version': self.version,
                                                              'trained_classes': list(candidate.trained_classes)},
                                                             indent=1) + '\n')
        seconds = time.perf_counter() - started
        self.published.append({'version': self.version, 'after_batch': t, **identity, 'bytes': nbytes})
        return identity, seconds, nbytes

    def _result(self, decision, training_rows, fit_seconds, costs, validation_rows=None):
        decision = {**decision, 'validation_rows': validation_rows}
        self.last_fitted = fit_seconds is not None
        self.decisions.append(decision)
        changed = bool(decision['accepted'])
        info = {'action': decision['reason'], 'training_rows': int(training_rows) if fit_seconds is not None else 0,
                'consumed': True, 'changed': changed, 'costs': costs, 'gate': decision if self.criteria else None,
                'deployed': changed}
        if fit_seconds is not None:
            info['fit_seconds'] = fit_seconds
        else:
            info['fit_seconds'] = 0.0
        return info


def summarize(log, warm_spans=None):
    """Per-run adaptation summary from the coordinator's update log."""
    attempted = [e for e in log if not str(e['action']).startswith('skipped')]
    fitted = [e for e in attempted if e.get('training_rows', 0) > 0]
    accepted = [e for e in attempted if e.get('deployed')]
    def total(key):
        return float(sum((e.get('costs') or {}).get(key, 0.0) for e in log))
    reasons = {}
    for e in attempted:
        reasons[e['action']] = reasons.get(e['action'], 0) + 1
    return {'opportunities': len(log), 'opportunities_skipped_no_new_labels': len(log) - len(attempted),
            'updates_attempted': len(attempted), 'candidates_fitted': len(fitted), 'updates_deployed': len(accepted),
            'updates_rejected': len(attempted) - len(accepted), 'decisions_by_reason': reasons,
            'fit_seconds': float(sum(e.get('seconds', 0.0) for e in fitted)),
            'materialize_seconds': total('materialize_seconds'), 'validation_seconds': total('validation_seconds'),
            'publish_seconds': total('publish_seconds'), 'swap_seconds': total('swap_seconds'),
            'update_wall_seconds': float(sum(e.get('wall_seconds', 0.0) for e in log)),
            'peak_update_rss_bytes': max([e['memory']['sampled_peak_rss_bytes'] for e in log if e.get('memory')],
                                         default=None),
            'max_training_matrix_bytes': max([(e.get('costs') or {}).get('training_matrix_bytes', 0) for e in log],
                                             default=0)}


def remove_published(directory):
    if directory is not None and Path(directory).exists():
        size = sum(p.stat().st_size for p in Path(directory).rglob('*') if p.is_file())
        shutil.rmtree(directory)
        return size
    return 0


__all__ = ['BatchSetPolicy', 'RefitUpdater', 'RetrainableForest', 'TRIGGERS', 'day_boundaries', 'oracle_onset',
           'random_matched', 'summarize', 'remove_published']


# --------------------------------------------------------------------------------------------- assembly

def build(workload, record, columns, batches, components, cfg, validation_cfg, runtime, out_dir, delay=None,
          monitor=None):
    """(policy, updater, history, description) for an arm with retraining. `cfg` is the run's `retraining` section,
    `runtime` holds values resolved by the runner (the B2r matched count). `delay` is the label delay in batches
    actually used by the label flow; `retraining.cooldown_days` (M5) is converted with the same day rule."""
    from pipeline.kernel.labels import days_to_batches
    from pipeline.kernel.labels import HistoricalReference
    from pipeline.update_policies import AlarmPolicy
    from pipeline.update_strategies import ScheduledPolicy
    retraining = components['retraining']
    trigger = retraining['trigger']
    delay = workload.spec['labels']['delay_batches'] if delay is None else delay
    schedule = workload.schedule[:batches]
    if cfg.get('cooldown_days') is not None:
        cfg = {**cfg, 'cooldown_batches': days_to_batches(cfg['cooldown_days'], schedule)}
    description = {'trigger': trigger, 'kind': cfg.get('kind', 'full_refit'), 'delay_batches': delay,
                   'cooldown_days': cfg.get('cooldown_days'),
                   'withhold_validation': bool(retraining.get('withhold_validation')),
                   'gate': bool((components.get('validation') or {}).get('enabled')),
                   'deployable': trigger != 'oracle_onset'}
    if trigger == 'schedule':
        interval = (cfg.get('schedule') or {}).get('interval_batches')
        if interval:
            policy = ScheduledPolicy(interval)
            description['schedule'] = {'interval_batches': interval}
        else:
            policy = BatchSetPolicy('schedule_day_boundary', day_boundaries(schedule),
                                    'after the last batch of each STREAM day')
            description['schedule'] = policy.describe()
    elif trigger == 'drift':
        policy = AlarmPolicy(cfg['cooldown_batches'])                     # existing policy, unchanged
        description['cooldown_batches'] = cfg['cooldown_batches']
    elif trigger == 'random_matched':
        matched = cfg.get('random_matched') or {}
        count = matched.get('count')
        if count is None:
            count = ((runtime or {}).get('random_matched') or {}).get('count')
        if count is None:
            raise ContractError('random_matched needs retraining.random_matched.count or a completed matched arm')
        gap = matched.get('min_gap') or cfg['cooldown_batches']
        lo, hi = delay, batches - 2                     # labels exist from batch `delay`; the last batch has no future
        policy = BatchSetPolicy('random_matched', random_matched(int(count), lo, hi, gap, matched.get('seed', 0)),
                                f'{count} uniform positions in [{lo}, {hi}] with gap >= {gap}')
        description['random_matched'] = {**policy.describe(), 'count': int(count), 'min_gap': gap,
                                          'seed': matched.get('seed', 0),
                                          'matched_from': ((runtime or {}).get('random_matched') or {}).get('matched_from')}
    elif trigger == 'oracle_onset':
        lag = (cfg.get('oracle') or {}).get('lag_batches', 0)
        opportunities, onset_batch = oracle_onset(workload, batches, delay, lag)
        policy = BatchSetPolicy('oracle_onset', opportunities, 'experimental control: first batch at which labels '
                                'of the injected onset are released (not deployable)')
        description['oracle'] = {**policy.describe(), 'onset_batch': onset_batch, 'lag_batches': lag}
    else:
        raise ContractError(f'unknown retraining trigger {trigger!r}')
    criteria = None
    if (components.get('validation') or {}).get('enabled'):
        criteria = gate_mod.MulticlassGateCriteria.from_config((validation_cfg or {}).get('criteria'))
    publish = Path(out_dir) / 'models'
    updater = RefitUpdater(model_record=record, classes=workload.label_space(record['settings']['task']),
                           columns=columns, cfg=cfg, withhold_validation=bool(retraining.get('withhold_validation')),
                           criteria=criteria, publish_dir=publish, delay=delay)
    after = cfg.get('cooldown_after', 'deployed')
    if after not in ('deployed', 'attempt'):
        raise ContractError("retraining.cooldown_after must be 'deployed' or 'attempt'")
    description['cooldown_after'] = after
    if after == 'attempt' and trigger == 'drift':
        policy = CooldownAfterAttempt(policy, updater)
    on_failure = (cfg.get('admission') or {}).get('on_recalibration_failure', 'continue')
    if on_failure not in ('continue', 'suspend'):
        raise ContractError("retraining.admission.on_recalibration_failure must be 'continue' or 'suspend'")
    description['on_recalibration_failure'] = on_failure
    if on_failure == 'suspend' and trigger == 'drift':
        if monitor is None or not hasattr(monitor, 'recalibrations'):
            raise ContractError('suspension needs the recalibrating drift monitor')
        policy = SuspendOnFailedRecalibration(policy, monitor, cfg['admission']['holdout_null_max_factor']
                                              * monitor.thresholds.alpha)
    history = HistoricalReference.from_workload(workload, columns, record['settings']['task'],
                                                base_rows=record['settings']['train_rows'])
    return policy, updater, history, description
