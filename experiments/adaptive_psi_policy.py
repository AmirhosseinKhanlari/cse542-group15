"""Approved passive alarm attribution and offline fit-opportunity replay. Never fits a model or launches AWS."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from pipeline.kernel.labels import days_to_batches


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def locate_cell(collection_root: Path, cell_id: str):
    found = []
    for collection_file in collection_root.glob('*/collection.json'):
        collection = json.loads(collection_file.read_text())
        for job_id, rec in collection.get('jobs', {}).items():
            if rec.get('cell_id') == cell_id:
                attempt = collection_file.parent / 'attempts' / job_id / str(int(rec['attempt']))
                found.append((collection_file.parent.name, job_id, rec, attempt))
    if len(found) != 1:
        raise ValueError(f'expected exactly one final collected record for {cell_id}, found {len(found)}')
    return found[0]


def load_registered(spec: dict, collection_root: Path) -> dict:
    run_id, job_id, rec, attempt = locate_cell(collection_root, spec['cell_id'])
    if spec.get('run_id') and run_id != spec['run_id']:
        raise ValueError(f'run identity mismatch for {spec["cell_id"]}')
    if spec.get('job_id') and job_id != spec['job_id']:
        raise ValueError(f'job identity mismatch for {spec["cell_id"]}')
    if rec.get('outcome') not in ('verified', 'envelope_verified'):
        raise ValueError(f'{spec["cell_id"]} is not a completed verified record: {rec.get("outcome")}')
    manifest_path = attempt / 'SHA256SUMS'
    if sha256(manifest_path) != spec['attempt_manifest_sha256']:
        raise ValueError(f'attempt manifest digest mismatch for {spec["cell_id"]}')
    cell_path = attempt / 'results' / spec['cell_id']
    run_path, events_path = cell_path / 'run.json', cell_path / 'events.jsonl'
    for name, path in (('run.json', run_path), ('events.jsonl', events_path)):
        expected = spec.get('sha256', {}).get(name, spec.get('run_sha256' if name == 'run.json' else 'events_sha256'))
        if expected is None or sha256(path) != expected:
            raise ValueError(f'{name} digest mismatch for {spec["cell_id"]}')
    entries = {line.split('  ', 1)[1]: line.split('  ', 1)[0]
               for line in manifest_path.read_text().splitlines() if '  ' in line}
    for name, path in (('run.json', run_path), ('events.jsonl', events_path)):
        if entries.get(f'results/{spec["cell_id"]}/{name}') != sha256(path):
            raise ValueError(f'{name} is not covered by its attempt manifest')
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    if not events or [int(e['t']) for e in events] != list(range(len(events))):
        raise ValueError(f'event batches are missing, reordered or duplicated for {spec["cell_id"]}')
    return {'spec': spec, 'run_id': run_id, 'job_id': job_id, 'attempt': str(attempt),
            'cell_path': cell_path, 'run': json.loads(run_path.read_text()), 'events': events,
            'manifest_sha256': sha256(manifest_path), 'run_sha256': sha256(run_path),
            'events_sha256': sha256(events_path)}


def attribution(events: list[dict], scenario: str, workload_id: str, cell_id: str) -> tuple[list[dict], list[dict]]:
    daily = defaultdict(Counter)
    global_counts = Counter()
    signal_sequences = {s: [] for s in ('psi', 'uncertain', 'flag', 'union')}
    mask_counts = Counter()
    for event in events:
        sig = event.get('signals') or {}
        values = {s: bool(sig.get(f'alarm_{s}', False)) for s in ('psi', 'uncertain', 'flag')}
        union = bool(sig.get('alarm', False))
        if union != any(values.values()):
            global_counts['union_disagrees_with_signal_bits'] += 1
        active = [s for s, value in values.items() if value]
        key = '+'.join(active) if active else 'none'
        mask_counts[key] += 1
        for name, value in {**values, 'union': union}.items():
            global_counts[name] += int(value)
            daily[event['segment']][name] += int(value)
            signal_sequences[name].append((int(event['t']), value))
    only = {
        'psi_only': mask_counts['psi'], 'uncertainty_only': mask_counts['uncertain'],
        'flag_only': mask_counts['flag'], 'psi_and_uncertainty': mask_counts['psi+uncertain'],
        'psi_and_flag': mask_counts['psi+flag'], 'uncertainty_and_flag': mask_counts['uncertain+flag'],
        'all_three': mask_counts['psi+uncertain+flag'], 'none': mask_counts['none'],
    }
    alarm_union = global_counts['union']
    rows = [{'scenario': scenario, 'workload_id': workload_id, 'cell_id': cell_id,
             'scope': 'all_days', 'segment': 'ALL', 'batches': len(events),
             'alarm_psi': global_counts['psi'], 'alarm_uncertain': global_counts['uncertain'],
             'alarm_flag': global_counts['flag'], 'alarm_union': alarm_union,
             'alarm_union_rate': alarm_union / len(events),
             'psi_only_share_of_union': only['psi_only'] / alarm_union if alarm_union else None,
             'mutually_exclusive_bits': json.dumps(only, sort_keys=True),
             'union_bit_disagreements': global_counts['union_disagrees_with_signal_bits']}]
    for segment in sorted(daily):
        n = sum(int(e['segment'] == segment) for e in events)
        rows.append({'scenario': scenario, 'workload_id': workload_id, 'cell_id': cell_id,
                     'scope': 'day', 'segment': segment, 'batches': n,
                     'alarm_psi': daily[segment]['psi'], 'alarm_uncertain': daily[segment]['uncertain'],
                     'alarm_flag': daily[segment]['flag'], 'alarm_union': daily[segment]['union'],
                     'alarm_union_rate': daily[segment]['union'] / n if n else None,
                     'mutually_exclusive_bits': '', 'union_bit_disagreements': 0})
    episode_rows = []
    for signal, seq in signal_sequences.items():
        ts = [t for t, fired in seq if fired]
        episodes, current = [], []
        for t in ts:
            if current and t != current[-1] + 1:
                episodes.append(current)
                current = []
            current.append(t)
        if current:
            episodes.append(current)
        gaps = [b - a for a, b in zip(ts, ts[1:])]
        episode_rows.append({'scenario': scenario, 'workload_id': workload_id, 'cell_id': cell_id,
                             'signal': signal, 'alarm_batches': len(ts), 'episode_count': len(episodes),
                             'max_consecutive_batches': max(map(len, episodes), default=0),
                             'median_interalarm_gap_batches': float(np.median(gaps)) if gaps else None,
                             'first_alarm_batch': ts[0] if ts else None, 'last_alarm_batch': ts[-1] if ts else None,
                             'episode_lengths': json.dumps([len(e) for e in episodes])})
    return rows, episode_rows


def policy_matches(flags: list[bool], rule: str, window: int, required: int) -> bool:
    if rule == 'current_alarm':
        return bool(flags[-1])
    if len(flags) < window:
        return False
    current = flags[-window:]
    if rule == 'last_3_all_alarm':
        return len(current) == 3 and all(current)
    if rule in ('rolling_3_of_5', 'rolling_5_of_5', 'rolling_8_of_10'):
        return sum(current) >= required
    raise ValueError(f'unknown policy evidence rule: {rule}')


def simulate_policy(events: list[dict], labels: list[int], gap: int, floor: int,
                    rule: str, window: int = 1, required: int = 1,
                    admission_allowed: bool = True) -> dict:
    if len(events) != len(labels):
        raise ValueError('alarm trace and label-release schedule differ in length')
    flags = [bool((event.get('signals') or {}).get('alarm', False)) for event in events]
    fit_batches, reasons = [], Counter()
    history, released_since_fit, last_fit = [], 0, None
    eligible_bitmap = []
    for t, (event, count) in enumerate(zip(events, labels)):
        released_since_fit += int(count)
        history.append(flags[t])
        evidence = policy_matches(history, rule, window, required)
        gap_ok = last_fit is None or t - last_fit >= gap
        labels_ok = released_since_fit >= floor
        in_horizon = t < len(events) - 1
        eligible = evidence and gap_ok and labels_ok and in_horizon and admission_allowed
        eligible_bitmap.append(eligible)
        if not admission_allowed:
            reasons['admission_refused'] += int(evidence and gap_ok and labels_ok and in_horizon)
        elif not in_horizon:
            reasons['last_batch_no_future'] += int(evidence and gap_ok and labels_ok)
        elif not evidence:
            reasons['evidence_not_met'] += 1
        elif not gap_ok:
            reasons['cooldown_blocked'] += 1
        elif not labels_ok:
            reasons['label_floor_blocked'] += 1
        if eligible:
            fit_batches.append(t)
            last_fit = t
            released_since_fit = 0
            history = []
            reasons['eligible_fit_request'] += 1
    cumulative = np.cumsum(np.asarray(labels, dtype=int))
    max_fits, prev = [], None
    for t in range(len(events) - 1):
        newly = int(cumulative[t] if prev is None else cumulative[t] - cumulative[prev])
        if (prev is None or t - prev >= gap) and newly >= floor:
            max_fits.append(t)
            prev = t
    return {'fit_batches': fit_batches, 'eligible_count': len(fit_batches), 'max_feasible_fit_count': len(max_fits),
            'occupancy': len(fit_batches) / len(max_fits) if max_fits else None,
            'max_feasible_batches': max_fits, 'reasons': dict(reasons), 'eligible_bitmap': eligible_bitmap}


def cooldown_for(policy: dict, schedule: np.ndarray) -> int:
    if 'minimum_gap_batches' in policy:
        return int(policy['minimum_gap_batches'])
    return days_to_batches(float(policy.get('cooldown_days', 0.0)), schedule) if policy.get('cooldown_days') else 1


def write_csv(path: Path, rows: list[dict]):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, restval='NA')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def peak_rss_bytes() -> int:
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(v if sys.platform == 'darwin' else v * 1024)


def run(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default='configs/research/adaptive-psi/trace-screen.yaml')
    ap.add_argument('--collection', required=True)
    ap.add_argument('--workloads', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    start = time.perf_counter()
    config_path, collection, workload_root = map(lambda x: Path(x).resolve(),
                                                  (a.config, a.collection, a.workloads))
    cfg = yaml.safe_load(config_path.read_text())
    if cfg['no_monitor_algorithm_changes'] is not True or cfg['no_model_fits'] is not True or cfg['no_aws'] is not True:
        raise ValueError('trace scope not frozen to offline analysis only')
    out = Path(a.out).resolve()
    if out.exists():
        raise FileExistsError(f'refusing to overwrite: {out}')
    out.mkdir(parents=True)
    loaded = {}
    for spec in cfg['inputs']['passive'] + cfg['inputs']['policy_and_label_sources']['s0_b3'] + cfg['inputs']['policy_and_label_sources']['s1_b3_label_release_only']:
        loaded[spec['cell_id']] = load_registered(spec, collection)
    input_verify = [{'cell_id': cid, 'run_id': r['run_id'], 'job_id': r['job_id'],
                     'attempt_manifest_sha256': r['manifest_sha256'], 'run_sha256': r['run_sha256'],
                     'events_sha256': r['events_sha256'], 'status': 'verified'} for cid, r in loaded.items()]
    passive_specs = cfg['inputs']['passive']
    passive_ids = {s['cell_id'] for s in passive_specs}
    passive_by_workload = {}
    for spec in passive_specs:
        record = loaded[spec['cell_id']]
        run = record['run']
        wid = spec.get('workload_id') or run['reproducibility']['workload']['workload_id']
        passive_by_workload[wid] = record
    b3_s0 = [loaded[s['cell_id']] for s in cfg['inputs']['policy_and_label_sources']['s0_b3']]
    b3_s1 = {s['workload_id']: loaded[s['cell_id']] for s in cfg['inputs']['policy_and_label_sources']['s1_b3_label_release_only']}
    policy_specs = [(name, policy) for item in cfg['policy_replay']['policies'] for name, policy in item.items()]
    attribution_rows, episode_rows, active_rows, active_signal_rows, replay_rows, response_rows = [], [], [], [], [], []
    trace_meta = {}

    for wid, record in passive_by_workload.items():
        spec = record['spec']
        scenario = 'S0' if spec['cell_id'].startswith('B1-') else 'S1'
        rows, episodes = attribution(record['events'], scenario, wid, spec['cell_id'])
        attribution_rows.extend(rows)
        episode_rows.extend(episodes)

    workload_specs = {r['workload_id']: r for r in cfg['inputs']['workload_inputs']}
    for wid, spec in workload_specs.items():
        base = workload_root / wid
        if sha256(base / 'manifest.json') != spec['manifest_sha256']:
            raise ValueError(f'workload manifest digest mismatch for {wid}')
        if sha256(base / 'stream' / 'schedule.npy') != spec['schedule_sha256']:
            raise ValueError(f'workload schedule digest mismatch for {wid}')
        if sha256(base / 'stream' / 'label_plan_batch.npy') != spec['label_plan_batch_sha256']:
            raise ValueError(f'label-plan digest mismatch for {wid}')
        input_verify.append({'workload_id': wid, 'manifest_sha256': spec['manifest_sha256'],
                             'schedule_sha256': spec['schedule_sha256'],
                             'label_plan_batch_sha256': spec['label_plan_batch_sha256'], 'status': 'verified'})

    def schedule_for(wid, expected_batches):
        schedule_path = workload_root / wid / 'stream' / 'schedule.npy'
        schedule = np.load(schedule_path, mmap_mode='r')
        if len(schedule) != expected_batches:
            raise ValueError(f'schedule length mismatch for {wid}: {len(schedule)} != {expected_batches}')
        return schedule

    def label_release_for(wid, n_batches):
        origins = np.load(workload_root / wid / 'stream' / 'label_plan_batch.npy', mmap_mode='r')
        planned_per_origin_batch = np.bincount(np.asarray(origins, dtype=int), minlength=n_batches)
        delay = int(cfg['policy_replay']['label_delay_batches'])
        release = np.zeros(n_batches, dtype=int)
        for t in range(n_batches):
            origin = t - delay
            if 0 <= origin < n_batches:
                release[t] = int(planned_per_origin_batch[origin])
        return release

    def update_summary(record):
        adaptation = record['run'].get('adaptation') or {}
        policy = adaptation.get('policy') or {}
        suspension = policy.get('suspension') or {}
        actual = adaptation.get('published_models') or []
        grouped = defaultdict(Counter)
        for event in record['events']:
            t = int(event['t'])
            phase = ('not_suspended' if suspension.get('suspended_from_batch') is None else
                     'before_suspension' if t < int(suspension['suspended_from_batch']) else 'after_suspension')
            key = (str(event.get('segment')), int(event.get('model_version', 0)), phase)
            sig = event.get('signals') or {}
            for name in ('psi', 'uncertain', 'flag', 'alarm'):
                grouped[key][name] += int(bool(sig.get('alarm' if name == 'alarm' else f'alarm_{name}', False)))
        for (segment, version, phase), counts in grouped.items():
            active_signal_rows.append({'cell_id': record['spec']['cell_id'], 'run_id': record['run_id'],
                                       'segment': segment, 'model_version': version, 'suspension_phase': phase,
                                       'batches': sum(int(str(e.get('segment')) == segment and
                                                               int(e.get('model_version', 0)) == version and
                                                               (('not_suspended' if suspension.get('suspended_from_batch') is None else
                                                                 'before_suspension' if int(e['t']) < int(suspension['suspended_from_batch']) else
                                                                 'after_suspension') == phase)) for e in record['events']),
                                       'alarm_psi': counts['psi'], 'alarm_uncertain': counts['uncertain'],
                                       'alarm_flag': counts['flag'], 'alarm_union': counts['alarm'],
                                       'interpretation': 'active B3 context only; post-suspension model is not counterfactual'})
        return {'cell_id': record['spec']['cell_id'], 'run_id': record['run_id'],
                'actual_fit_batches': [int(v['after_batch']) for v in actual if 'after_batch' in v],
                'actual_alarm_batches': int(adaptation.get('drift_alarms', 0)),
                'suspended_from_batch': suspension.get('suspended_from_batch'),
                'alarms_not_acted_on': suspension.get('alarms_not_acted_on', 0),
                'suspension_rule': suspension.get('rule'),
                'note': 'observed active B3; post-suspension signal path is model-stale, not counterfactual'}

    for record in b3_s0:
        update = update_summary(record)
        run = record['run']
        wid = run['reproducibility']['workload']['workload_id']
        seed = int(record['spec']['seed'])
        update.update({'scenario': 'S0', 'workload_id': wid, 'seed': seed})
        active_rows.append(update)
        events = record['events']
        labels = [int(e.get('labels_released', 0)) for e in events]
        label_plan = label_release_for(wid, len(events))
        if labels != label_plan.tolist():
            raise ValueError(f'B3 S0 label releases differ from pinned workload plan for seed {seed}')
        schedule = schedule_for(wid, len(events))
        for p_index, (pname, policy) in enumerate(policy_specs):
            gap = cooldown_for(policy, schedule)
            rule = policy['rule']
            window, required = 1, 1
            if rule == 'last_3_all_alarm':
                window, required = 3, 3
            elif rule == 'rolling_3_of_5':
                window, required = 5, 3
            elif rule == 'rolling_5_of_5':
                window, required = 5, 5
            elif rule == 'rolling_8_of_10':
                window, required = 10, 8
            simulation = simulate_policy(events, labels, gap, int(policy['label_floor']), rule, window, required)
            row = {'scenario': 'S0', 'workload_id': wid, 'seed': seed, 'policy': pname,
                   'rule': rule, 'gap_batches': gap, 'label_floor_rows': int(policy['label_floor']),
                   'eligible_requests': simulation['eligible_count'],
                   'max_feasible_fits': simulation['max_feasible_fit_count'], 'occupancy': simulation['occupancy'],
                   'fit_batches': simulation['fit_batches'], 'max_feasible_batches': simulation['max_feasible_batches'],
                   'reasons': simulation['reasons'], 'operational_only': bool(policy.get('operational_only', False))}
            replay_rows.append(row)
            trace_meta[f'S0:{wid}:seed{seed}:{pname}'] = simulation

    # S1 signals are passive Rk (version 0); use matched B3 label release counts only, never B3's active signals.
    for wid, passive in passive_by_workload.items():
        if not passive['spec']['cell_id'].startswith('Rk-'):
            continue
        label_record = b3_s1.get(wid)
        events = passive['events']
        if label_record is not None:
            label_events = label_record['events']
            if len(events) != len(label_events) or any(a['t'] != b['t'] or a['segment'] != b['segment'] for a, b in zip(events, label_events)):
                raise ValueError(f'passive Rk and matched B3 label stream are not batch/day aligned: {wid}')
        labels = label_release_for(wid, len(events)).tolist()
        if label_record is not None:
            observed_release = [int(e.get('labels_released', 0)) for e in label_record['events']]
            if labels != observed_release:
                raise ValueError(f'B3 label releases differ from pinned workload plan for {wid}')
        schedule = schedule_for(wid, len(events))
        run = passive['run']
        spec_path = run['reproducibility']['config']['workload']['spec']
        from pipeline.workload import spec as spec_module
        onset_day = spec_module.load(spec_path)['scenario']['onset_day']
        onset_batches = [int(e['t']) for e in events if str(e['segment']) >= str(onset_day)]
        if not onset_batches:
            raise ValueError(f'no S1 onset day in passive trace {wid}')
        onset_batch = min(onset_batches)
        fold = next(int(s['fold']) for s in passive_specs if s['cell_id'] == passive['spec']['cell_id'])
        admitted = fold in cfg['policy_replay']['s1']['admission_folds']
        base_policy = next(p for name, p in policy_specs if name == 'original_b3')
        base_gap = cooldown_for(base_policy, schedule)
        base_rule = base_policy['rule']
        base_sim = simulate_policy(events, labels, base_gap, int(base_policy['label_floor']), base_rule,
                                   admission_allowed=admitted)
        first_detection = next((int(e['t']) for e in events
                                if int(e['t']) >= onset_batch and bool((e.get('signals') or {}).get('alarm', False))), None)
        detection_delay = first_detection - onset_batch if first_detection is not None else None
        response_floor = onset_batch + int(cfg['policy_replay']['s1']['useful_fit_earliest_batch'].rsplit('_', 1)[-1])
        base_response = next((t for t in base_sim['fit_batches'] if t >= response_floor), None)

        if label_record is not None:
            update = update_summary(label_record)
            update.update({'scenario': 'S1', 'fold': fold, 'workload_id': wid,
                           'admitted_for_active_arms': admitted, 'active_trace_status': 'recorded',
                           'passive_signal_cell': passive['spec']['cell_id']})
        else:
            update = {'scenario': 'S1', 'fold': fold, 'workload_id': wid,
                      'admitted_for_active_arms': admitted, 'active_trace_status': 'B3_refused_at_admission',
                      'passive_signal_cell': passive['spec']['cell_id'],
                      'note': 'no B3 active event trace; labels derived from hash-pinned workload plan'}
        active_rows.append(update)
        for p_index, (pname, policy) in enumerate(policy_specs):
            gap = cooldown_for(policy, schedule)
            rule = policy['rule']
            window, required = 1, 1
            if rule == 'last_3_all_alarm':
                window, required = 3, 3
            elif rule == 'rolling_3_of_5':
                window, required = 5, 3
            elif rule == 'rolling_5_of_5':
                window, required = 5, 5
            elif rule == 'rolling_8_of_10':
                window, required = 10, 8
            simulation = simulate_policy(events, labels, gap, int(policy['label_floor']), rule, window, required,
                                         admission_allowed=admitted)
            first_response = next((t for t in simulation['fit_batches'] if t >= response_floor), None)
            delay_from_b3 = (first_response - base_response) if first_response is not None and base_response is not None else None
            response_rows.append({'scenario': 'S1', 'fold': fold, 'workload_id': wid,
                                  'admitted_for_active_arms': admitted, 'passive_signal_cell': passive['spec']['cell_id'],
                                  'policy': pname, 'onset_day': onset_day, 'onset_batch': onset_batch,
                                  'first_raw_combined_alarm_at_or_after_onset': first_detection,
                                  'detection_delay_batches': detection_delay,
                                  'alarm_within_72_batches': detection_delay is not None and detection_delay <= 72,
                                  'label_delay_batches': 72, 'first_batch_with_post_onset_labels': response_floor,
                                  'first_eligible_fit_at_or_after_label_availability': first_response,
                                  'unsuspended_b3_policy_replay_first_fit_after_label_availability': base_response,
                                  'delay_vs_unsuspended_b3_batches': delay_from_b3,
                                  'within_72_batches_of_unsuspended_b3': delay_from_b3 is not None and delay_from_b3 <= 72,
                                  'eligible_fit_batches_all': simulation['fit_batches'],
                                  'note': 'opportunity replay on passive Rk v0 signals; not model quality or executed retraining'})
            replay_rows.append({'scenario': 'S1', 'fold': fold, 'workload_id': wid, 'policy': pname,
                                'rule': rule, 'gap_batches': gap, 'label_floor_rows': int(policy['label_floor']),
                                'eligible_requests': simulation['eligible_count'],
                                'max_feasible_fits': simulation['max_feasible_fit_count'],
                                'occupancy': simulation['occupancy'], 'fit_batches': simulation['fit_batches'],
                                'max_feasible_batches': simulation['max_feasible_batches'],
                                'reasons': simulation['reasons'], 'admitted_for_active_arms': admitted,
                                'operational_only': bool(policy.get('operational_only', False))})
            trace_meta[f'S1:{wid}:{pname}'] = simulation

    # Two S0 screening gates apply to every seed before candidate ranking.
    excluded = set(cfg['policy_replay']['screen']['exclude_from_timing_shortlist'])
    candidate_names = [name for name, policy in policy_specs
                       if name not in excluded and not policy.get('operational_only', False)]
    baseline_counts = {int(r['seed']): int(r['eligible_requests']) for r in replay_rows
                       if r['scenario'] == 'S0' and r['policy'] == 'original_b3'}
    if set(baseline_counts) != {42, 43, 44} or any(v != 14 for v in baseline_counts.values()):
        raise ValueError(f'B3 S0 replay did not reproduce 14 eligible fit requests per seed: {baseline_counts}')
    screening = []
    for name in candidate_names:
        s0 = [r for r in replay_rows if r['scenario'] == 'S0' and r['policy'] == name]
        per_seed = []
        s0_passed = len(s0) == 3
        for row in sorted(s0, key=lambda x: int(x['seed'])):
            baseline = baseline_counts[int(row['seed'])]
            reduction = 1 - int(row['eligible_requests']) / baseline if baseline else None
            occupancy_ok = row['occupancy'] is not None and row['occupancy'] <= 0.75
            reduction_ok = reduction is not None and reduction >= 0.30
            s0_passed = s0_passed and reduction_ok and occupancy_ok
            per_seed.append({'seed': int(row['seed']), 'requests': row['eligible_requests'],
                             'baseline_requests': baseline, 'reduction': reduction,
                             'max_feasible': row['max_feasible_fits'], 'occupancy': row['occupancy'],
                             'reduction_gate': reduction_ok, 'occupancy_gate': occupancy_ok})
        admitted_response = [r for r in response_rows if r['policy'] == name and r['admitted_for_active_arms']]
        response_passed = len(admitted_response) == 4 and all(r['within_72_batches_of_unsuspended_b3'] for r in admitted_response)
        detection_successes = sum(bool(r['alarm_within_72_batches']) for r in admitted_response)
        screening.append({'policy': name, 's0_gates_pass': bool(s0_passed),
                          's1_useful_response_pass_all_admitted_folds': bool(response_passed),
                          's1_admitted_folds_with_alarm_within_72': detection_successes,
                          's1_admitted_folds_with_response_within_72_of_b3': sum(bool(r['within_72_batches_of_unsuspended_b3']) for r in admitted_response),
                          'per_seed': per_seed,
                          'max_occupancy': max((x['occupancy'] for x in per_seed if x['occupancy'] is not None), default=None),
                          'median_requests': float(np.median([x['requests'] for x in per_seed])) if per_seed else None})
    passing = [r for r in screening if r['s0_gates_pass'] and r['s1_useful_response_pass_all_admitted_folds']]
    shortlist = sorted(passing, key=lambda x: (x['max_occupancy'], x['median_requests'], candidate_names.index(x['policy'])))
    for row in response_rows:
        row['timing_shortlist_policy'] = shortlist[0]['policy'] if shortlist else None
        row['timing_shortlist_exists'] = bool(shortlist)
        row['timing_shortlist_gate_pass'] = row['policy'] == (shortlist[0]['policy'] if shortlist else None)
        if not row['admitted_for_active_arms']:
            row['note'] += '; fold refused for active B3 and excluded from admitted-fold response acceptance'

    elapsed = time.perf_counter() - start
    if elapsed > 7200 or peak_rss_bytes() > 4 * 1024**3:
        raise RuntimeError('trace analysis exceeded frozen resource limits')
    write_csv(out / 'input_verification.csv', input_verify)
    write_csv(out / 'signal_attribution.csv', attribution_rows)
    write_csv(out / 'signal_episodes.csv', episode_rows)
    write_csv(out / 'observed_b3_updates.csv', active_rows)
    write_csv(out / 'active_b3_signal_context.csv', active_signal_rows)
    write_csv(out / 'policy_replay.csv', replay_rows)
    write_csv(out / 's1_onset_response.csv', response_rows)
    manifest = {'schema_version': 1, 'config_path': str(config_path), 'config_sha256': sha256(config_path),
                'config_commit': subprocess.check_output(
                    ['git', 'log', '-1', '--format=%H', '--', str(config_path.relative_to(config_path.parents[2]))],
                    cwd=config_path.parents[2], text=True).strip(),
                'execution_commit': os.popen('git rev-parse HEAD').read().strip(),
                'workload_ids': sorted(passive_by_workload.keys()),
                'inputs_verified': input_verify, 'screening': screening,
                'shortlisted_policy': shortlist[0]['policy'] if shortlist else None,
                'stop_timing_claim': not bool(shortlist), 'observed_trace_counts': trace_meta,
                'resources': {'wall_seconds': elapsed, 'peak_rss_bytes': peak_rss_bytes(),
                              'rss_limit_bytes': 4*1024**3, 'wall_limit_seconds': 7200,
                              'model_fit': False, 'refit': False, 'aws': False},
                'environment': {'platform': platform.platform(), 'python': sys.version, 'numpy': np.__version__},
                'interpretation': 'alarms and fit requests are trace-derived opportunities; no counterfactual quality',
                'outputs': ['input_verification.csv', 'signal_attribution.csv', 'signal_episodes.csv',
                            'observed_b3_updates.csv', 'active_b3_signal_context.csv', 'policy_replay.csv',
                            's1_onset_response.csv']}
    (out / 'trace_run_manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    checks = [f'{sha256(f)}  {f.name}' for f in sorted(out.iterdir()) if f.is_file() and f.name != 'SHA256SUMS']
    (out / 'SHA256SUMS').write_text('\n'.join(checks) + '\n')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default='configs/research/adaptive-psi/trace-screen.yaml')
    ap.add_argument('--collection', required=True)
    ap.add_argument('--workloads', required=True)
    ap.add_argument('--out', required=True)
    print(run(argv))


if __name__ == '__main__':
    main()
