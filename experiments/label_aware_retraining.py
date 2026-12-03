"""One local S1 replay study: schedule full RF refits using only labels released by the coordinator.

python -m experiments.label_aware_retraining --workload DIR --model-dir DIR --out NEW_DIR
"""
import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from pipeline.bench.runner import drift_admission
from pipeline.kernel import adapt, monitor, training
from pipeline.kernel.adapters import FrozenForest, PredictionFiles, WorkloadLabelSource, WorkloadSource, hash_partition
from pipeline.kernel.coordinator import Coordinator
from pipeline.kernel.labels import HistoricalReference, LabelFlow, LabelStore, days_to_batches
from pipeline.kernel.recalibrate import AdaptivePsiMonitor, Recalibrator
from pipeline.update_policies import AlarmPolicy
from pipeline.workload.ingest import open_stream
from pipeline.workload.reader import LabelOracle, Workload


FINAL_SETTINGS = Path(__file__).resolve().parents[1] / 'configs/bench/final/base.yaml'
THRESHOLDS = (100, 250, 500)
PRIMARY = ['A', 'B', 'C', *(f'D-{n}' for n in THRESHOLDS), *(f'E-{n}' for n in THRESHOLDS)]
ORACLES = ['O-now', 'O-first', *(f'O-{n}' for n in THRESHOLDS)]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n')


class LabelCount(AlarmPolicy):
    """D: use the coordinator's consumption cursor. Releases during cooldown count toward the next fit."""
    name = 'released_label_count'

    def __init__(self, store, threshold, cooldown):
        super().__init__(cooldown)
        self.store, self.threshold = store, threshold

    def opportunity(self, t, signals):
        enough = self.store.unconsumed_count() >= self.threshold
        return super().opportunity(t, {'alarm': enough})


class PendingAlarm(AlarmPolicy):
    """E: keep the first eligible alarm; a later release of a pre-alarm flow never contributes."""
    name = 'wait_for_post_alarm_labels'

    def __init__(self, store, threshold, cooldown):
        super().__init__(cooldown)
        self.store, self.threshold = store, threshold
        self.pending = None
        self.anchors = {}  # decision batch -> original alarm, for the event audit

    def opportunity(self, t, signals):
        if self.pending is None:
            if not super().opportunity(t, signals):
                return False
            self.pending = t
        # The ledger contains only admitted releases. In these ungated arms every release is used in training.
        count = sum(n for at, origin, n in self.store.releases if at <= t and origin >= self.pending)
        return count >= self.threshold

    def done(self, t, performed):
        if performed:
            self.anchors[t] = self.pending
            self.pending = None
        super().done(t, performed)


class OnsetAlarm:
    """Oracle-only adapter: inject exactly one signal at the known onset instead of observing PSI."""
    name = 'wait_for_post_onset_labels'

    def __init__(self, policy, onset):
        self.policy, self.onset = policy, onset

    def opportunity(self, t, signals):
        return self.policy.opportunity(t, {'alarm': t == self.onset})

    def done(self, t, performed):
        self.policy.done(t, performed)


class FitCap:
    """Matched-budget control: serve the last incumbent through the end of the same stream."""

    def __init__(self, policy, updater, cap):
        self.policy, self.updater, self.cap = policy, updater, cap
        self.name = policy.name

    def opportunity(self, t, signals):
        # Each ungated updater decision is an actual fit; skipped (no new label) opportunities never reach it.
        return len(self.updater.decisions) < self.cap and self.policy.opportunity(t, signals)

    def done(self, t, performed):
        self.policy.done(t, performed)


def run_cell(root, workload_dir, model_dir, monitor_dir, policy_id, cap=None):
    """One fresh process and output directory per cell; no STREAM evaluation labels in this entry point."""
    name = policy_id if cap is None else f'{policy_id}-cap{cap}'
    out = root / name
    out.mkdir()
    cfg = yaml.safe_load(FINAL_SETTINGS.read_text())
    w = Workload(workload_dir)
    forest, model = training.load(model_dir, w)
    columns = w.feature_columns(model['settings']['feature_set'])
    task = model['settings']['task']
    delay = w.spec['labels']['delay_batches']  # use the original workload delay, including in the oracle
    cooldown = days_to_batches(cfg['retraining']['cooldown_days'], w.schedule)
    family, _, variant = policy_id.partition('-')
    drift = cfg['drift']
    record = {'name': name, 'policy': policy_id, 'fit_cap': cap, 'workload_id': w.workload_id,
              'content_id': w.manifest['content_id'], 'model_sha256': model['sha256'],
              'delay_batches': delay, 'cooldown_batches': cooldown}
    psi = None
    if family in ('C', 'E'):
        reference, thresholds, calibration = monitor.load(monitor_dir)
        provenance = calibration['provenance']
        if (provenance['model_sha256'] != model['sha256'] or provenance['content_id'] != record['content_id']
                or calibration['config'] != drift):
            raise ValueError('different monitor settings, model or workload')
        verdict = drift_admission({**cfg, 'components': {'retraining': {'trigger': 'drift'}}}, calibration)
        record.update(admission=verdict, monitor_key=calibration['monitor_key'])
        if not verdict['passed']:
            save_json(out / 'run.json', {**record, 'status': 'refused'})
            return None
        psi = AdaptivePsiMonitor(reference, thresholds, columns, drift['confidence'],
                                 Recalibrator(w, columns, reference, thresholds, drift, holdout_check=True))

    # As in the existing ungated daily and alarm arms: the validation tag is deterministic but no rows
    # are withheld for a gate. The frozen control collects the same releases, without consuming them.
    partition = hash_partition(w.spec['labels']['seed'], cfg['labels']['validation_fraction'])
    store = LabelStore(delay, partition=partition)
    flow = LabelFlow(WorkloadLabelSource(LabelOracle(w, task, delay=delay), w, origin_groups=True), store)
    source = WorkloadSource(open_stream(w, columns))
    policy = updater = history = waiting = suspension = None
    if family == 'A':
        deployed = FrozenForest(forest, model, columns)
    else:
        deployed = adapt.RetrainableForest(forest, model, columns)
        history = HistoricalReference.from_workload(w, columns, task, base_rows=model['settings']['train_rows'])
        updater = adapt.RefitUpdater(model_record=model, classes=w.label_space(task), columns=columns, cfg={},
                                     withhold_validation=False, delay=delay, publish_dir=out / 'models')
        if family == 'B':
            boundaries = adapt.day_boundaries(w.schedule)
            if variant.startswith('spread'):
                # End of each of K consecutive groups of calendar opportunities (no label counts or quality).
                budget = int(variant.removeprefix('spread'))
                boundaries = [group[-1] for group in np.array_split(boundaries, budget)]
            policy = adapt.BatchSetPolicy('daily' if not variant else 'spread_day_boundaries', boundaries)
        elif family == 'C':
            policy = AlarmPolicy(cooldown)
        elif family == 'D':
            policy = LabelCount(store, int(variant), cooldown)
        elif family == 'E':
            waiting = policy = PendingAlarm(store, int(variant), cooldown)
        elif family == 'O':
            first_label, onset = adapt.oracle_onset(w, len(source), delay)
            if variant == 'now':
                policy = adapt.BatchSetPolicy('oracle_at_onset', [onset])
            elif variant == 'first':
                policy = adapt.BatchSetPolicy('oracle_onset', first_label)
            else:
                waiting = PendingAlarm(store, int(variant), cooldown)
                policy = OnsetAlarm(waiting, onset)
        else:
            raise ValueError(f'unknown policy: {policy_id}')
        if family in ('C', 'D', 'E'):
            policy = adapt.CooldownAfterAttempt(policy, updater)
        if psi is not None:
            # Outside the wait policy: a failed check also blocks a pending decision from firing.
            suspension = policy = adapt.SuspendOnFailedRecalibration(policy, psi, record['admission']['limit'])
        if cap is not None:
            policy = FitCap(policy, updater, cap)
    del forest  # the adapter owns the incumbent; do not retain version zero through later refits
    sink = PredictionFiles(out, int(w.schedule[:, 3].sum()))
    coordinator = Coordinator(source, deployed, sink=sink, labels=flow, monitor=psi, updater=updater,
                              history=history, policy=policy, events=out / 'events.jsonl', retain_events=False)
    result = coordinator.run()
    source.close()
    if psi is not None:
        psi.close()
        record.update(suspension=suspension.describe_suspension(), recalibrations=psi.recalibrations)
    if waiting is not None:
        record.update(anchors=waiting.anchors, pending_at_end=waiting.pending)
    phase = result['phases']['replay']
    updates = result['updates']
    summary = adapt.summarize(updates)
    record.update(status='completed', phase=phase, prediction_digest=result['prediction_digest'],
                  versions=result['model_versions'], updates=updates, refitting=summary,
                  releases=store.releases, label_digests=store.digests(), components=result['components'])
    save_json(out / 'run.json', record)
    adapt.remove_published(out / 'models')
    store.close()
    print(f"{name}: {summary['candidates_fitted']} fits in {phase['wall_seconds']:.2f}s", flush=True)
    return summary['candidates_fitted']


def run_suite(workload_dir, model_dir, root):
    root.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load(FINAL_SETTINGS.read_text())
    w = Workload(workload_dir)
    forest, record = training.load(model_dir, w)
    cal = monitor.calibrate(w, forest, record, cfg['drift'], root / 'artifacts')
    del forest
    protocol = {'workload': str(workload_dir.resolve()), 'model': str(model_dir.resolve()),
                'workload_id': w.workload_id, 'content_id': w.manifest['content_id'], 'model_sha256': record['sha256'],
                'model_settings': record['settings'], 'label_plan': w.spec['labels'], 'platform': platform.platform(),
                'calibration': cal, 'comparisons': []}
    save_json(root / 'protocol.json', protocol)
    natural, capped = {}, {}

    def isolated(policy, cap=None):
        command = [sys.executable, '-m', 'experiments.label_aware_retraining', '--workload', str(workload_dir),
                   '--model-dir', str(model_dir), '--out', str(root), '--monitor-dir', cal['path'],
                   '--cell-policy', policy]
        if cap is not None:
            command += ['--fit-cap', str(cap)]
        subprocess.run(command, check=True)
        name = policy if cap is None else f'{policy}-cap{cap}'
        result = json.loads((root / name / 'run.json').read_text())
        return None if result['status'] == 'refused' else result['refitting']['candidates_fitted']

    # One fresh Python process per cell; prevents allocator peaks or saved prediction maps from leaking across arms.
    for policy in PRIMARY + ORACLES:
        natural[policy] = isolated(policy)
    pairs = [(p, 'A') for p in PRIMARY + ORACLES if p != 'A']
    pairs += [(p, 'B') for p in PRIMARY + ORACLES if p not in ('A', 'B')]
    pairs += [(f'E-{n}', b) for n in THRESHOLDS for b in ('C', f'D-{n}')]
    pairs += [('O-first', 'O-now')]
    pairs += [(f'O-{n}', b) for n in THRESHOLDS for b in ('O-now', 'O-first')]
    for left, right in pairs:
        protocol['comparisons'].append([left, right, 'natural'])
        # Operational timing contrasts only. Preserve the two actual schedules up to their common budget.
        if (right == 'A' or left.startswith('O-') or None in (natural[left], natural[right])
                or natural[left] == natural[right] or min(natural[left], natural[right]) == 0):
            continue
        budget = min(natural[left], natural[right])
        longer = left if natural[left] > budget else right
        key = (longer, budget)
        if key not in capped:
            if isolated(longer, budget) != budget:
                raise RuntimeError(f'{key}: matched control did not reach its budget')
            capped[key] = f'{longer}-cap{budget}'
        protocol['comparisons'].append([capped.get((left, budget), left), capped.get((right, budget), right),
                                        'matched fits'])
    # The first-K cap can leave the last several days without an update. Compare D-500 against an
    # equal number of calendar opportunities distributed across the week as well.
    budget = natural['D-500']
    if 0 < budget < natural['B']:
        calendar = f'B-spread{budget}'
        natural[calendar] = isolated(calendar)
        if natural[calendar] != budget:
            raise RuntimeError('spread calendar control did not reach the matched fit count')
        protocol['comparisons'].append(['D-500', calendar, 'matched fits: spread calendar'])
    protocol['cells'] = [*natural, *capped.values()]
    save_json(root / 'protocol.json', protocol)
    from experiments.label_aware_analysis import analyze
    analyze(root, root / 'tables')
    from experiments.label_aware_followups import analyze_psi_suite
    analyze_psi_suite(root, workload_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workload', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='fresh local output directory')
    parser.add_argument('--monitor-dir', type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--cell-policy', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--fit-cap', type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cell_policy is None:
        run_suite(args.workload, args.model_dir, args.out)
    else:
        if args.fit_cap is not None and args.fit_cap < 1:
            parser.error('--fit-cap must be positive')
        args.out.mkdir(parents=True, exist_ok=True)
        run_cell(args.out, args.workload, args.model_dir, args.monitor_dir, args.cell_policy, args.fit_cap)
