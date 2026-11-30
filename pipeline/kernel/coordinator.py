"""The shared coordinator: one ordered replay loop for every arm.

Per batch t, in this order (the order of `pipeline.update_strategies.run_strategy`, which the differential tests
check field by field):
1. read the batch from the source (span `read`);
2. predict with the current model version (span `infer`); write outputs to the sink (span `sink`);
3. optional monitor observes the batch and the model output (span `monitor`);
4. record the batch event: model state and version at prediction time, opportunities so far, signals, spans;
5. optional label flow: capture planned rows' features, release the labels planned at t - delay (span `labels`);
6. optional policy + updater: if more batches follow and the policy opens an opportunity, update from the
   store's unconsumed labels (an opportunity without new labels is skipped for every updater); after an
   effective update the model version increments and the monitor is told (span `update`).

The coordinator contains no algorithm: inference, monitoring, triggering, label selection, fitting and validation are
components (`pipeline.kernel.contracts`). Disabled components are `None` and cost nothing. Retrieval backends are
opened and closed here (lifecycle only); monitors query them through the context.
"""
import hashlib
import json
import time
from array import array

from pipeline.bench.measure import PhaseMeter, linux_rss
from pipeline.kernel.contracts import ContractError, UpdateContext

SPANS = ('read', 'infer', 'sink', 'monitor', 'labels', 'update')


class ModelVersions:
    """Model provenance: version 0 is the deployed artifact; every effective update adds a version."""

    def __init__(self, model):
        self.versions = [{'version': 0, 'from_batch': 0, 'reason': 'initial artifact', **model.version_info()}]

    @property
    def current(self):
        return self.versions[-1]['version']

    def bump(self, t, model, info):
        self.versions.append({'version': self.current + 1, 'from_batch': t + 1, 'reason': info.get('action'),
                              **model.version_info()})


class Coordinator:
    def __init__(self, source, model, *, sink=None, labels=None, monitor=None, policy=None, updater=None,
                 retrieval=None, history=None, events=None, batch_memory=False, retain_events=True,
                 meter_interval=0.02):
        if policy is not None and updater is None:
            raise ContractError('a policy needs an updater (nothing would act on its opportunities)')
        if updater is not None and policy is None:
            raise ContractError('an updater needs a policy (nothing would open opportunities)')
        if updater is not None and labels is None:
            raise ContractError('an updater needs the label flow')
        self.source, self.model, self.sink, self.labels = source, model, sink, labels
        self.monitor, self.policy, self.updater, self.retrieval, self.history = monitor, policy, updater, retrieval, history
        self.events_file = events
        self.batch_memory = batch_memory
        self.meter_interval = meter_interval        # PhaseMeter RSS sampling period (instrumentation level)
        self.origin = None                          # perf_counter at the start of run(): event offsets are relative
        # retain_events=False keeps no event dicts in RAM (they are in events.jsonl); only compact per-batch arrays
        # (8 bytes per batch per series: latency, rows, resident memory) remain, so state grows per batch, not per flow.
        if not retain_events and events is None:
            raise ContractError('retain_events=False needs an events file (otherwise events would be lost)')
        self.retain_events = retain_events
        self.batch_seconds, self.batch_rows = array('d'), array('q')
        self.batch_rss = {'VmRSS': array('q'), 'RssAnon': array('q'), 'RssFile': array('q')}
        self.versions = ModelVersions(model)
        self.events, self.log = [], []
        self.spans = {}
        self.digest = hashlib.sha256()

    def components(self):
        """Which slots are enabled (for the run record)."""
        return {name: getattr(self, name) is not None
                for name in ('sink', 'labels', 'monitor', 'policy', 'updater', 'retrieval', 'history')}

    def run(self, segments=None):
        """Replay every batch. `segments`: [(phase name, batch count)] measured with one PhaseMeter each (counts
        are clipped to the batches available; None = one segment 'replay'). Returns the result dict."""
        total = len(self.source)
        if segments is None:
            segments = [('replay', total)]
        phases, iterator, remaining = {}, iter(self.source), total
        import datetime
        self.origin = time.perf_counter()
        origin_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if self.retrieval is not None:
            self.retrieval.open()
        if self.monitor is not None:
            self.monitor.start(self.model)
        out = self.events_file.open('x') if self.events_file is not None else None
        try:
            for name, count in segments:
                count = min(count, remaining)
                remaining -= count
                spans = {s: 0.0 for s in SPANS}
                with PhaseMeter(name, interval=self.meter_interval) as meter:
                    flows = 0
                    for _ in range(count):
                        flows += self._step(iterator, total, spans, out, name)
                    meter.extra.update(flows=flows, batches=count)
                phases[name] = meter.record
                self.spans[name] = spans
        finally:
            if out is not None:
                out.close()
            if self.retrieval is not None:
                self.retrieval.close()
            if self.sink is not None:
                self.sink.close()
        return {'origin_utc': origin_utc, 'phases': phases, 'spans': self.spans, 'events': self.events if self.retain_events else None,
                'batch_seconds': self.batch_seconds, 'batch_rows': self.batch_rows,
                'batch_rss': self.batch_rss if self.batch_memory else None,
                'retrieval': self.retrieval.describe() if self.retrieval is not None else None,
                'updates': self.log,
                'model_versions': self.versions.versions, 'prediction_digest': self.digest.hexdigest(),
                'batches': total, 'components': self.components(),
                'label_store': self.labels.store.stats() if self.labels is not None else None,
                'label_pending_max_batches': self.labels.max_pending if self.labels is not None else None}

    def _step(self, iterator, total, spans, out, phase):
        t0 = time.perf_counter()
        batch = next(iterator)
        t1 = time.perf_counter()
        state = self.model.state()
        output = self.model.predict(batch)
        t2 = time.perf_counter()
        if self.sink is not None:
            self.sink.write(batch, output)
        batch_digest = self.model.digest(output)
        self.digest.update(bytes.fromhex(batch_digest))
        t3 = time.perf_counter()
        signals = self.monitor.observe(batch, output, self) if self.monitor is not None else None
        t4 = time.perf_counter()
        event = {'t': batch.t, 'segment': batch.segment, 'phase': phase, 'rows': int(len(batch.rows)),
                 'model_version': self.versions.current, 'model_state': state,
                 'update_opportunities_so_far': len(self.log), 'prediction_sha256': batch_digest,
                 'signals': signals}
        if self.labels is not None:
            self.labels.capture(batch)
            release = self.labels.release(batch.t)
            event['labels_released'] = int(len(release.rows))
        t5 = time.perf_counter()
        update = None
        if self.policy is not None and batch.t + 1 < total and self.policy.opportunity(batch.t, signals):
            update = self._update(batch.t)
        t6 = time.perf_counter()
        seconds = {'read': t1 - t0, 'infer': t2 - t1, 'sink': t3 - t2, 'monitor': t4 - t3, 'labels': t5 - t4,
                   'update': t6 - t5}
        for k, v in seconds.items():
            spans[k] += v
        event['seconds'] = seconds
        event['batch_seconds'] = t6 - t0
        event['start_s'], event['end_s'] = t0 - self.origin, t6 - self.origin     # monotonic, since run start
        if update is not None:
            event['update'] = len(self.log) - 1
        self.batch_seconds.append(t6 - t0)
        self.batch_rows.append(len(batch.rows))
        if self.batch_memory:
            event['memory'] = linux_rss()
            for key, series in self.batch_rss.items():
                series.append(event['memory'].get(key, -1))
        if self.retain_events:
            self.events.append(event)
        if out is not None:
            out.write(json.dumps(event, sort_keys=True, default=_plain) + '\n')
        return len(batch.rows)

    def _update(self, t):
        store = self.labels.store
        new = store.unconsumed_count()
        stall_start = time.perf_counter() - self.origin if self.origin is not None else None
        if not new:
            info, seconds, wall = {'action': 'skipped: no new labels', 'training_rows': 0, 'consumed': False}, 0.0, 0.0
        else:
            started = time.perf_counter()
            info = self.updater.update(UpdateContext(t, store, self.history, self.model))
            wall = time.perf_counter() - started
            fit = info.pop('fit_seconds', None)
            seconds = fit if fit is not None else wall - info.pop('materialize_seconds', 0.0)
        if info['consumed']:
            store.mark_consumed()
        # An update that trained but left predictions unchanged neither restarts the cooldown nor recalibrates.
        effective = info['training_rows'] > 0 and info.get('changed', True)
        self.policy.done(t, effective)
        if effective:
            self.versions.bump(t, self.model, info)
            if self.monitor is not None:
                self.monitor.model_changed(self.model)
        entry = {'attempt': len(self.log), 'after_batch': t, 'trigger': self.policy.name, 'seconds': seconds,
                 'wall_seconds': wall, 'stall_start_s': stall_start,
                 'stall_end_s': time.perf_counter() - self.origin if self.origin is not None else None,
                 'labels_released': store.rows_total, 'new_labels': new, 'newest_labelled_batch': t - store.delay,
                 'model_state_after': self.model.state(), 'model_version_after': self.versions.current, **info}
        self.log.append(entry)
        return entry


def _plain(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    return str(value)
