"""Coordinator: assigns queued jobs to a static set of workers, verifies their evidence, publishes terminal manifests.

Decisions are derived from the store on every loop (queue, assignments, reports, verdicts, imports, heartbeats);
``control/state.json`` is only a human-readable summary. A restarted coordinator therefore resumes exactly where the
previous one stopped: verified jobs stay verified, running attempts keep running, nothing is re-executed.

Topology is static: the deployment record lists the workers (``deployment/settings.json`` ``workers``). Each worker
runs one job at a time. A job with ``nodes: N`` > 1 (a distributed experiment) is a gang: N idle workers are
reserved together for its whole execution (one primary, N - 1 members) and nothing else runs on them meanwhile.

Per attempt: assignment -> worker report -> verdict (create-only). Verification re-reads every uploaded file and
checks it against ``SHA256SUMS`` and the report, then (bench jobs) runs ``pipeline.bench verify`` with the pinned
pipeline. Retries follow the job's policy with identical settings; every attempt stays as evidence.
"""
import csv
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from scheduler import deployment, envs, protocol as p
from scheduler.store import open_store

TERMINAL_FAILURES = (p.FAILED, p.REFUSED, p.OOM, p.TIMEOUT, p.CRASHED, p.INFRASTRUCTURE, p.CORRUPT, p.LOST)
BLOCKED, DEADLINE, CANCELLED = 'blocked', 'not_run_deadline', 'not_run_cancelled'
MEMBER_REPORT_GRACE = 300


class TestFault(SystemExit):
    pass


def member_report_key(job, attempt, worker):
    return f'reports/{job}/{attempt}.member-{worker}.json'


class Coordinator:
    def __init__(self, store, *, workdir, python=None, base_python=None, log_stream=None, poll_seconds=None,
                 sleep=time.sleep, clock=time.time, envs_root=None):
        self.store = store
        self.workdir = Path(workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.envs_root = Path(envs_root) if envs_root else self.workdir / 'envs'
        self.python_override, self.base_python = python, base_python or sys.executable
        self.log_stream = log_stream or sys.stdout
        self.log_path = self.workdir / 'coordinator.log'
        self.poll_override, self.sleep, self.clock = poll_seconds, sleep, clock
        self.cache = {}                      # immutable records by key
        self.hb_seen = {}                    # worker -> ((incarnation, counter), first seen at that value)
        self.verified_this_incarnation = 0
        self.contexts = {}

    # ------------------------------------------------------------------ helpers
    def log(self, message):
        line = f'{p.utc_iso()} coordinator: {message}'
        with self.log_path.open('a') as out:
            out.write(line + '\n')
        print(line, file=self.log_stream, flush=True)

    def _get_cached(self, key):
        if key not in self.cache:
            value = self.store.get_json(key)
            if value is None:
                return None
            self.cache[key] = value
        return self.cache[key]

    def _upload_log(self):
        self.store.put_file(f'logs/coordinator-{self.incarnation}.log', self.log_path)

    def _register(self):
        existing = self.store.list(p.INCARNATIONS)
        n = len(existing) + 1
        record = {'incarnation': n, 'started_at': p.utc_iso(), 'started_epoch': self.clock()}
        while not self.store.put_json(f'{p.INCARNATIONS}{n:04d}.json', {**record, 'incarnation': n},
                                      create_only=True):
            n += 1
        first = self.store.get_json(f'{p.INCARNATIONS}0001.json') or record
        return n, first['started_epoch']

    def _heartbeat(self, state):
        self.hb_counter += 1
        self.store.put_json(p.HEARTBEAT, {'incarnation': self.incarnation, 'counter': self.hb_counter,
                                          'at': p.utc_iso(), 'epoch': self.clock(), 'state': state})

    # ------------------------------------------------------------------ view of the store
    def _snapshot(self):
        queue = deployment.queue(self.store)
        jobs, order = {}, []
        for seq, entry, plan in queue:
            for job in plan['jobs']:
                if job['job_id'] in jobs:
                    jobs[job['job_id']]['plans'].append(entry['plan_sha256'])
                    continue
                jobs[job['job_id']] = {'job': job, 'plan': plan, 'entry': entry, 'plans': [entry['plan_sha256']]}
                order.append(job['job_id'])
        attempts = {}
        worker_keys = self.store.list('workers/')
        inbox = {}
        for key in worker_keys:
            parts = key.split('/')
            if len(parts) == 4 and parts[2] == 'inbox':
                assignment = self._get_cached(key)
                inbox.setdefault(parts[1], {})[assignment['seq']] = assignment
                slot = attempts.setdefault(assignment['job_id'], {}).setdefault(assignment['attempt'],
                                                                                 {'primary': None, 'members': {}})
                if assignment.get('role', 'primary') == 'primary':
                    slot['primary'] = assignment
                else:
                    slot['members'][assignment['worker_id']] = assignment
        reports = set(self.store.list('reports/'))
        verdicts = {}
        for key in self.store.list('verdicts/'):
            verdict = self._get_cached(key)
            verdicts[(verdict['job_id'], verdict['attempt'])] = verdict
        imports = {}
        for key in self.store.list('imports/'):
            record = self._get_cached(key)
            imports[record['job_id']] = record
        workers = {}
        for w in self.static_workers:
            hello = self.store.get_json(f'workers/{w}/hello.json')
            hb = self.store.get_json(f'workers/{w}/heartbeat.json')
            bye = f'workers/{w}/bye.json' in worker_keys
            hb_key = ((hb or {}).get('incarnation'), (hb or {}).get('counter'))
            prev = self.hb_seen.get(w)
            if prev is None or prev[0] != hb_key:
                self.hb_seen[w] = (hb_key, self.clock())
            stale = hello is not None and self.clock() - self.hb_seen[w][1] > self.settings['worker_stale_seconds']
            if bye and hello and (self.store.get_json(f'workers/{w}/bye.json') or {}).get('incarnation') != \
                    hello.get('incarnation'):
                bye = False                            # an older incarnation's bye; the worker restarted
            workers[w] = {'hello': hello, 'hb': hb, 'bye': bye, 'stale': stale,
                          'alive': hello is not None and not stale and not bye, 'inbox': inbox.get(w, {})}
        return {'queue': queue, 'jobs': jobs, 'order': order, 'attempts': attempts, 'reports': reports,
                'verdicts': verdicts, 'imports': imports, 'workers': workers}

    def _job_state(self, snap, job_id):
        if job_id in snap['imports']:
            return p.IMPORTED
        job = snap['jobs'][job_id]['job']
        atts = snap['attempts'].get(job_id, {})
        verdicts = {k: snap['verdicts'][(job_id, k)]['verdict'] for k in atts if (job_id, k) in snap['verdicts']}
        if p.VERIFIED in verdicts.values():
            return p.VERIFIED
        if any(k not in verdicts for k in atts):
            return p.RUNNING
        if not atts:
            return p.PENDING
        last = verdicts[max(atts)]
        if last in job['retry']['retry_on'] and len(atts) < job['retry']['max_attempts']:
            return p.PENDING
        return last

    def _states(self, snap):
        states = {j: self._job_state(snap, j) for j in snap['order']}
        done = {p.VERIFIED, p.IMPORTED}
        changed = True
        while changed:                                   # a dependency that can never verify blocks its dependents
            changed = False
            for j in snap['order']:
                if states[j] == p.PENDING:
                    needs = snap['jobs'][j]['job']['needs']
                    if any(states[n] not in done and states[n] not in (p.PENDING, p.RUNNING) for n in needs):
                        states[j] = BLOCKED
                        changed = True
        return states

    def _busy(self, snap, worker):
        return any((a['job_id'], a['attempt']) not in snap['verdicts'] for a in snap['workers'][worker]['inbox'].values())

    # ------------------------------------------------------------------ verification
    def _download_attempt(self, store, prefix, local, expected_sha=None):
        """Download and check every file of one attempt (or node) prefix; returns (ok, problem, files)."""
        sums = store.get(prefix + p.SUMS)
        if sums is None:
            return False, 'SHA256SUMS missing', 0
        if expected_sha and p.sha256_bytes(sums) != expected_sha:
            return False, 'SHA256SUMS differs from the reported manifest', 0
        listed = p.parse_sums(sums.decode())
        present = {k[len(prefix + 'files/'):] for k in store.list(prefix + 'files/')}
        if set(listed) != present:
            return False, f'files differ from SHA256SUMS (missing {sorted(set(listed) - present)[:3]}, ' \
                          f'extra {sorted(present - set(listed))[:3]})', 0
        local = Path(local)
        if local.exists():
            shutil.rmtree(local)
        for name, digest in listed.items():
            target = local / name
            if not store.get_file(prefix + 'files/' + name, target) or p.sha256_file(target) != digest:
                return False, f'{name}: checksum mismatch', 0
        local.mkdir(parents=True, exist_ok=True)            # an attempt may legitimately have no files
        (local / p.SUMS).write_bytes(sums)
        return True, None, len(listed)

    def _context(self, plan, entry):
        """Pinned pipeline checkout and interpreter for verification and aggregation of a plan's results."""
        code = entry['code']
        env_key = 'override:' + self.python_override if self.python_override else plan['environment']['key']
        key = (code['commit'], code['sha256'], env_key)
        if key not in self.contexts:
            bundle = self.workdir / 'bundles' / f"{code['commit']}.tar.gz"
            if not bundle.exists() or p.sha256_file(bundle) != code['sha256']:
                self.store.get_file(code['key'], bundle)
            repo = envs.checkout(bundle, code['sha256'], code['commit'], self.workdir / 'code')
            python = self.python_override or envs.ensure_env(
                self.envs_root, plan['environment']['packages'], self.base_python, log=self.log,
                system_packages=plan['environment'].get('system_packages') or ())[0]
            self.contexts[key] = (repo, python)
        return self.contexts[key]

    def _verify(self, snap, job_id, attempt, now):
        info = snap['jobs'][job_id]
        job, slot = info['job'], snap['attempts'][job_id][attempt]
        assignment = slot['primary']
        report = self.store.get_json(p.report_key(job_id, attempt))
        verdict = {'schema': p.PROTOCOL, 'job_id': job_id, 'attempt': attempt, 'cell_id': job['cell_id'],
                   'label': job['label'], 'worker_id': assignment['worker_id'], 'report_status': report['status'],
                   'coordinator_incarnation': self.incarnation, 'decided_at': p.utc_iso(now), 'decided_epoch': now,
                   'manifest_sha256': report['manifest']['sha256'], 'nodes': {}}
        problems = []
        if (report['job_id'], report['attempt'], report['worker_id']) != (job_id, attempt, assignment['worker_id']):
            problems.append('report does not match its assignment')
        local = self.workdir / 'evidence' / job_id / str(attempt)
        ok, problem, count = self._download_attempt(self.store, p.attempt_prefix(job_id, attempt), local,
                                                    report['manifest']['sha256'])
        verdict['files_verified'] = count
        if not ok:
            problems.append(problem)
        for worker, member in sorted(slot['members'].items()):
            mreport = self.store.get_json(member_report_key(job_id, attempt, worker))
            if mreport is None:
                problems.append(f'member {worker}: no node report')
                continue
            ok, problem, count = self._download_attempt(
                self.store, f'{p.attempt_prefix(job_id, attempt)}nodes/{worker}/', local / 'nodes' / worker,
                mreport['manifest']['sha256'])
            verdict['nodes'][worker] = {'files_verified': count, 'status': mreport['status'], 'problem': problem}
            if not ok:
                problems.append(f'member {worker}: {problem}')
        status = report['status']
        if problems:
            verdict.update(verdict=p.CORRUPT, reason='; '.join(problems))
        elif status == p.COMPLETE and job.get('kind', 'bench') == 'bench':
            repo, python = self._context(info['plan'], info['entry'])
            cell_dir = local / 'results' / job['cell_id']
            cmd = [part.format(python=python, cell_dir=cell_dir) for part in job['verify_command']]
            res = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
            verdict['bench_verify'] = {'exit_code': res.returncode, 'stdout': res.stdout[-2000:]}
            verdict.update(verdict=p.VERIFIED if res.returncode == 0 else p.CORRUPT,
                           reason=None if res.returncode == 0 else 'pipeline.bench verify failed on the coordinator')
        elif status == p.COMPLETE:
            ok = (report.get('verify') or {}).get('exit_code') == 0
            verdict.update(verdict=p.VERIFIED if ok else p.FAILED,
                           reason=None if ok else 'the job verification command did not pass')
        else:
            verdict.update(verdict=status, reason=report.get('error'))
        expected = job['expect'] or (p.REFUSED if job.get('expected_disposition') == 'refused' else p.VERIFIED)
        verdict['expectation'] = {'expected': expected, 'met': verdict['verdict'] == expected}
        return verdict

    def _write_verdict(self, verdict):
        if self.store.put_json(p.verdict_key(verdict['job_id'], verdict['attempt']), verdict, create_only=True):
            self.log(f"verdict {verdict['job_id']}#{verdict['attempt']}: {verdict['verdict']}"
                     + (f" ({verdict['reason']})" if verdict.get('reason') else '')
                     + ('' if verdict['expectation']['met'] else f" [expected {verdict['expectation']['expected']}]"))
            if verdict['verdict'] == p.VERIFIED:
                self.verified_this_incarnation += 1
            return True
        return False

    def _resolve(self, snap, now):
        """Verify new reports and declare lost attempts. Returns True if anything changed."""
        changed = False
        for job_id, atts in snap['attempts'].items():
            if job_id not in snap['jobs']:
                continue
            for attempt, slot in atts.items():
                if (job_id, attempt) in snap['verdicts'] or slot['primary'] is None:
                    continue
                nodes = [slot['primary']['worker_id']] + sorted(slot['members'])
                has_report = p.report_key(job_id, attempt) in snap['reports']
                members_done = all(member_report_key(job_id, attempt, w) in snap['reports'] for w in slot['members'])
                if has_report and (members_done or now - self._report_seen(job_id, attempt, now) >
                                   MEMBER_REPORT_GRACE):
                    changed |= self._write_verdict(self._verify(snap, job_id, attempt, now))
                    self._fault_check(snap)
                    continue
                if has_report:
                    continue
                reason = None
                deadline = slot['primary']['deadline_epoch'] + self.settings['worker_stale_seconds']
                for w in nodes:
                    state = snap['workers'].get(w)
                    if state is None or state['stale']:
                        reason = f'worker {w} stopped sending heartbeats'
                    elif state['bye']:
                        reason = f'worker {w} exited with the attempt open'
                if now > deadline:
                    reason = reason or 'no report before the attempt deadline'
                if reason:
                    job = snap['jobs'][job_id]['job']
                    verdict = {'schema': p.PROTOCOL, 'job_id': job_id, 'attempt': attempt, 'cell_id': job['cell_id'],
                               'label': job['label'], 'worker_id': slot['primary']['worker_id'], 'verdict': p.LOST,
                               'reason': reason, 'report_status': None, 'coordinator_incarnation': self.incarnation,
                               'decided_at': p.utc_iso(now), 'decided_epoch': now, 'manifest_sha256': None,
                               'expectation': {'expected': job['expect'] or p.VERIFIED, 'met': False}}
                    changed |= self._write_verdict(verdict)
        return changed

    def _report_seen(self, job_id, attempt, now):
        return self.cache.setdefault(('report-seen', job_id, attempt), now)

    def _fault_check(self, snap):
        faults = {}
        for _, _, plan in snap['queue']:
            faults.update(plan.get('test_faults') or {})
        limit = faults.get('coordinator_exit_after_verified')
        if limit and self.incarnation == 1 and self.verified_this_incarnation >= limit:
            self.log(f'TEST FAULT: coordinator exits after {limit} verified jobs (incarnation 1)')
            self._upload_log()
            raise TestFault(75)

    # ------------------------------------------------------------------ imports (resume from earlier runs)
    def _imports(self, snap):
        for _, entry, plan in snap['queue']:
            for uri in plan.get('resume_from') or []:
                source = open_store(uri)
                hardware = self._hardware(source.get_json(p.DEPLOYMENT) or {})
                if hardware != self._hardware(self.deployment):
                    self.log(f'not importing from {uri}: worker hardware {hardware} differs from this deployment\'s '
                             f'{self._hardware(self.deployment)} (performance results do not transfer)')
                    continue
                verdicts = {}
                for key in source.list('verdicts/'):
                    v = source.get_json(key)
                    if v.get('verdict') == p.VERIFIED:
                        verdicts[v['job_id']] = v
                for job in plan['jobs']:
                    jid = job['job_id']
                    if jid in snap['imports'] or jid not in verdicts or self._job_state(snap, jid) != p.PENDING:
                        continue
                    v = verdicts[jid]
                    ok, problem, count = self._download_attempt(
                        source, p.attempt_prefix(jid, v['attempt']), self.workdir / 'evidence' / jid / 'imported',
                        v['manifest_sha256'])
                    if not ok:
                        self.log(f'not importing {jid} from {uri}: {problem}')
                        continue
                    record = {'job_id': jid, 'source': source.uri, 'attempt': v['attempt'],
                              'manifest_sha256': v['manifest_sha256'], 'files_verified': count,
                              'source_verdict': v, 'imported_at': p.utc_iso()}
                    if self.store.put_json(p.import_key(jid), record, create_only=True):
                        self.log(f'imported verified {jid} from {uri} (not re-executed)')
                        snap['imports'][jid] = record

    @staticmethod
    def _hardware(record):
        return sorted({(w.get('instance_type') if isinstance(w, dict) else None) for w in record.get('workers') or []},
                      key=str)

    # ------------------------------------------------------------------ assignment
    def _fits(self, job, now):
        need = job['limits']['runtime_seconds'] + self.settings['attempt_allowance_seconds']
        return now + need <= self.deadline - self.settings['finalize_reserve_seconds']

    def _needs(self, snap, job):
        out = []
        for dep in job['needs']:
            if dep in snap['imports']:
                imp = snap['imports'][dep]
                out.append({'job_id': dep, 'cell_id': snap['jobs'][dep]['job']['cell_id'], 'store': imp['source'],
                            'prefix': p.attempt_prefix(dep, imp['attempt']), 'manifest_sha256': imp['manifest_sha256']})
                continue
            verdict = next(v for (j, k), v in snap['verdicts'].items() if j == dep and v['verdict'] == p.VERIFIED)
            out.append({'job_id': dep, 'cell_id': snap['jobs'][dep]['job']['cell_id'], 'store': self.store.uri,
                        'prefix': p.attempt_prefix(dep, verdict['attempt']), 'manifest_sha256': verdict['manifest_sha256']})
        return out

    def _assign(self, snap, states, now):
        idle = [w for w in self.static_workers if snap['workers'][w]['alive'] and not self._busy(snap, w)]
        reserved = set()
        for job_id in snap['order']:
            if states[job_id] != p.PENDING or not idle:
                continue
            info = snap['jobs'][job_id]
            job = info['job']
            if any(states[d] not in (p.VERIFIED, p.IMPORTED) for d in job['needs']):
                continue
            if not self._fits(job, now):
                continue
            allowed = [w for w in idle if w not in reserved and (not job.get('workers') or w in job['workers'])]
            nodes = job.get('nodes', 1)
            if len(allowed) < nodes:
                # Gang jobs keep their place: hold the eligible idle workers so later jobs cannot starve them.
                if nodes > 1:
                    reserved.update(allowed)
                continue
            chosen = allowed[:nodes]
            attempt = max(snap['attempts'].get(job_id, {}), default=0) + 1
            node_info = [{'worker_id': w, 'private_ip': ((snap['workers'][w]['hello'] or {}).get('host') or {})
                          .get('private_ip')} for w in chosen]
            for rank, w in enumerate(chosen):
                seq = max(snap['workers'][w]['inbox'], default=0) + 1
                assignment = {'schema': p.PROTOCOL, 'plan_sha256': info['entry']['plan_sha256'],
                              'code': info['entry']['code'], 'worker_id': w, 'seq': seq, 'job_id': job_id,
                              'attempt': attempt, 'role': 'primary' if rank == 0 else 'member', 'rank': rank,
                              'nodes': node_info, 'assigned_at': p.utc_iso(now), 'assigned_epoch': now,
                              'deadline_epoch': now + job['limits']['runtime_seconds']
                              + self.settings['attempt_allowance_seconds'],
                              'job': job, 'inputs': {n: info['plan']['inputs'][n] for n in job['inputs']},
                              'needs': self._needs(snap, job) if rank == 0 else [],
                              'coordinator_incarnation': self.incarnation}
                if not self.store.put_json(p.inbox_key(w, seq), assignment, create_only=True):
                    self.log(f'inbox {w}/{seq} already exists; re-reading the store')
                    return
                snap['workers'][w]['inbox'][seq] = assignment
                snap['attempts'].setdefault(job_id, {}).setdefault(attempt, {'primary': None, 'members': {}})
                if rank == 0:
                    snap['attempts'][job_id][attempt]['primary'] = assignment
                else:
                    snap['attempts'][job_id][attempt]['members'][w] = assignment
                idle.remove(w)
            states[job_id] = p.RUNNING
            self.log(f"assigned {job_id} attempt {attempt} to {chosen}")

    # ------------------------------------------------------------------ finalization
    def _final_attempt(self, snap, job_id):
        atts = sorted(snap['attempts'].get(job_id, {}))
        verdicts = [snap['verdicts'].get((job_id, k)) for k in atts]
        for v in verdicts:
            if v and v['verdict'] == p.VERIFIED:
                return v
        return verdicts[-1] if verdicts else None

    def _job_row(self, snap, job_id, state):
        info = snap['jobs'][job_id]
        job = info['job']
        verdict = self._final_attempt(snap, job_id)
        report = self.store.get_json(p.report_key(job_id, verdict['attempt'])) if verdict and \
            verdict.get('report_status') else None
        t = (report or {}).get('timings') or {}
        env = (report or {}).get('envelope') or {}
        run = None
        if job.get('kind', 'bench') == 'bench' and (verdict or job_id in snap['imports']):
            where = 'imported' if job_id in snap['imports'] else str(verdict['attempt'])
            path = self.workdir / 'evidence' / job_id / where / 'results' / job['cell_id'] / 'run.json'
            if path.exists():
                run = json.loads(path.read_text())

        def get(obj, dotted):
            for part in dotted.split('.'):
                if not isinstance(obj, dict) or part not in obj:
                    return None
                obj = obj[part]
            if isinstance(obj, dict) and 'na' in obj:
                return f"NA:{obj['na']}"
            return obj
        phases = (run or {}).get('phase_processes') or {}
        price = (self.pricing.get('workers') or {}).get(verdict['worker_id']) if verdict else None
        busy = (t.get('finished_epoch') - t.get('picked_up_epoch')) if t.get('finished_epoch') and \
            t.get('picked_up_epoch') else None
        row = {'job_id': job_id, 'cell_id': job['cell_id'], 'kind': job.get('kind', 'bench'), 'arm': job.get('arm'),
               'group': job['group'], 'label': job['label'], 'state': state,
               'attempts': len(snap['attempts'].get(job_id, {})),
               'final_attempt': verdict['attempt'] if verdict else None,
               'worker': verdict['worker_id'] if verdict else None,
               'nodes': job.get('nodes', 1), 'expected': (verdict or {}).get('expectation', {}).get('expected'),
               'expectation_met': (verdict or {}).get('expectation', {}).get('met'),
               'reason': (verdict or {}).get('reason'),
               'memory_limit_mib': job['limits']['memory_mib'], 'cpus': job['limits'].get('cpus'),
               'runtime_limit_s': job['limits']['runtime_seconds'], 'backend': (report or {}).get('backend'),
               'termination': env.get('termination'), 'exit_code': env.get('exit_code'), 'signal': env.get('signal'),
               'job_peak_memory_bytes': env.get('peak_memory_bytes'), 'job_peak_memory_source': env.get('peak_memory_source'),
               'job_cpu_seconds': env.get('cpu_seconds'), 'cpu_throttled_usec': (env.get('cpu') or {}).get('throttled_usec'),
               'dispatch_latency_s': (t['picked_up_epoch'] - t['assigned_epoch']) if 'picked_up_epoch' in t else None,
               'environment_s': t.get('environment_seconds'), 'staging_s': t.get('staging_seconds'),
               'hydrate_s': t.get('hydrate_seconds'), 'execution_s': t.get('execution_seconds'),
               'upload_s': t.get('upload_seconds'),
               'verification_latency_s': (verdict['decided_epoch'] - t['finished_epoch'])
               if verdict and 'finished_epoch' in t else None,
               **{f'phase_{name}_s': (phases.get(name) or {}).get('wall_seconds')
                  for name in ('workload', 'train', 'calibrate', 'online', 'evaluate')},
               'online_steady_s': get(run, 'online.steady.wall_seconds'),
               'throughput_fps': get(run, 'online.throughput_flows_per_second'),
               'latency_p50_ms': get(run, 'online.latency_ms.p50'), 'latency_p95_ms': get(run, 'online.latency_ms.p95'),
               'accuracy': get(run, 'quality.evaluation_only.accuracy'),
               'macro_f1': get(run, 'quality.evaluation_only.macro_f1'),
               'pipeline_peak_bytes': get(run, 'memory.total_pipeline_peak_bytes'),
               'monitor_ms_per_batch': get(run, 'adaptation.drift.monitor_ms_per_batch'),
               'updates_attempted': get(run, 'adaptation.update_opportunities.updates_attempted'),
               'updates_accepted': get(run, 'adaptation.updates_accepted'),
               'updates_rejected': get(run, 'adaptation.updates_rejected'),
               'retraining_wall_s': get(run, 'adaptation.retraining_seconds.update_wall_seconds'),
               'labels_consumed': get(run, 'adaptation.labels_consumed'),
               'instance_type': ((((report or {}).get('provenance') or {}).get('host') or {}).get('ec2') or {})
               .get('instanceType'),
               'worker_busy_s': busy,
               'est_worker_usd': (busy * price['usd_per_hour'] * job.get('nodes', 1) / 3600)
               if busy and price else None}
        if job.get('nodes', 1) > 1 and price is None:
            row['est_worker_usd'] = None
        return row, verdict

    def _finalize_plan(self, snap, states, entry, plan, reason):
        sha = entry['plan_sha256']
        out_prefix = p.plan_output(sha)
        if self.store.exists(out_prefix + 'terminal.json'):
            return
        out = self.workdir / 'output' / sha
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        rows, roots, terminal_jobs = [], [], {}
        for job in plan['jobs']:
            jid = job['job_id']
            state = states[jid]
            row, verdict = self._job_row(snap, jid, state)
            rows.append(row)
            terminal_jobs[jid] = {'state': state, 'attempt': row['final_attempt'],
                                  'verdict_key': p.verdict_key(jid, verdict['attempt']) if verdict else None,
                                  'imported_from': snap['imports'][jid]['source'] if jid in snap['imports'] else None,
                                  'expectation_met': row['expectation_met']}
            if job.get('kind', 'bench') != 'bench':
                continue
            if state == p.IMPORTED:
                root = self.workdir / 'evidence' / jid / 'imported' / 'results'
            elif verdict and verdict.get('report_status'):
                root = self.workdir / 'evidence' / jid / str(verdict['attempt']) / 'results'
                if not root.exists():
                    self._download_attempt(self.store, p.attempt_prefix(jid, verdict['attempt']), root.parent)
            else:
                continue
            if root.exists():
                roots.append(str(root))
        aggregate = {'roots': len(roots)}
        if roots:
            try:
                repo, python = self._context(plan, entry)
                res = subprocess.run([python, '-m', 'pipeline.bench', 'aggregate', *roots, '--out',
                                      str(out / 'aggregate')], cwd=repo, capture_output=True, text=True)
                aggregate.update(exit_code=res.returncode, stderr=res.stderr[-2000:])
            except Exception as exc:                      # noqa: BLE001 - aggregation failure is recorded
                aggregate.update(exit_code=None, error=repr(exc))
        columns = list(rows[0]) if rows else []
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ('' if v is None else v) for k, v in row.items()})
        (out / 'jobs.csv').write_text(buf.getvalue())
        counts = {}
        for row in rows:
            counts[row['state']] = counts.get(row['state'], 0) + 1
        unmet = [r['job_id'] for r in rows if r['expectation_met'] is False or r['state'] in (BLOCKED, DEADLINE,
                                                                                                CANCELLED)]
        status = ('cancelled' if reason == 'cancelled' else
                  'deadline' if any(r['state'] == DEADLINE for r in rows) else
                  'completed' if not unmet else 'completed_with_failures')
        summary = {'plan_sha256': sha, 'plan_name': plan['name'], 'queue_seq': entry['seq'], 'status': status,
                   'counts': counts, 'unmet_expectations': unmet, 'aggregate': aggregate,
                   'pipeline': plan['pipeline'], 'code': entry['code'], 'environment': plan['environment'],
                   'finalized_at': p.utc_iso(), 'coordinator_incarnation': self.incarnation,
                   'totals': {k: sum(r[k] for r in rows if isinstance(r.get(k), (int, float)))
                              for k in ('dispatch_latency_s', 'environment_s', 'staging_s', 'hydrate_s', 'execution_s',
                                        'upload_s', 'verification_latency_s', 'worker_busy_s', 'est_worker_usd')},
                   'definitions': {
                       'scheduler_overhead': 'dispatch_latency_s + upload_s + verification_latency_s',
                       'preparation': 'environment_s + staging_s + hydrate_s (dataset download and verification)',
                       'offline_pipeline': 'phase_workload_s + phase_train_s + phase_calibrate_s (inside execution_s)',
                       'benchmark': 'phase_online_s (steady-state replay: online_steady_s) + phase_evaluate_s',
                       'est_worker_usd': 'configured price x (finish - pickup) x nodes; an estimate, not a bill'}}
        (out / 'summary.json').write_bytes(p.dumps(summary))
        lines = [f"# Plan {plan['name']} ({sha[:12]}): {status}", '',
                 f"Pipeline commit `{plan['pipeline']['commit']}`; {len(rows)} jobs: "
                 + ', '.join(f'{k} {v}' for k, v in sorted(counts.items())), '',
                 '| job | state | attempts | expected | met | worker | exec s | peak MiB | reason |',
                 '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for r in rows:
            peak = r['job_peak_memory_bytes']
            lines.append(f"| {r['job_id']} | {r['state']} | {r['attempts']} | {r['expected']} | {r['expectation_met']} "
                         f"| {r['worker']} | {r['execution_s'] and round(r['execution_s'], 1)} | "
                         f"{peak and round(peak / 2**20, 1)} | {(r['reason'] or '')[:80]} |")
        (out / 'report.md').write_text('\n'.join(lines) + '\n')
        sums = {}
        for path in sorted(out.rglob('*')):
            if path.is_file():
                rel = path.relative_to(out).as_posix()
                sums[rel] = p.sha256_file(path)
                self.store.put_file(out_prefix + rel, path)
        sums_bytes = p.format_sums(sums)
        self.store.put(out_prefix + p.SUMS, sums_bytes)
        terminal = {'schema': p.PROTOCOL, 'plan_sha256': sha, 'status': status, 'reason': reason, 'counts': counts,
                    'manifest_sha256': p.sha256_bytes(sums_bytes), 'jobs': terminal_jobs, 'finalized_at': p.utc_iso()}
        self.store.put_json(out_prefix + 'terminal.json', terminal, create_only=True)
        self.log(f"plan {plan['name']} ({sha[:12]}) finalized: {status} {counts}")

    def _plan_done(self, states, plan):
        return all(states[j['job_id']] not in (p.PENDING, p.RUNNING) for j in plan['jobs'])

    # ------------------------------------------------------------------ main loop
    def run(self):
        self.deployment = deployment.load(self.store)
        self.settings = self.deployment['settings']
        self.pricing = self.deployment.get('pricing') or {}
        self.static_workers = [w['id'] if isinstance(w, dict) else w for w in self.deployment['workers']]
        if not self.static_workers:
            raise RuntimeError('the deployment lists no workers (static topology)')
        poll = self.poll_override or self.settings['poll_seconds']
        self.incarnation, first_start = self._register()
        self.deadline = deployment.deadline(self.deployment, first_start)
        self.hb_counter = 0
        self.log(f'incarnation {self.incarnation}; workers {self.static_workers}; '
                 f'deadline {p.utc_iso(self.deadline)}')
        last_log = 0.0
        drained_since = None
        reason = None
        try:
            while True:
                now = self.clock()
                self._heartbeat('running')
                if self.store.exists(p.TERMINAL):
                    reason = 'terminal manifest already published'
                    break
                snap = self._snapshot()
                self._imports(snap)
                if self._resolve(snap, now):
                    snap = self._snapshot()
                states = self._states(snap)
                cancelled = self.store.exists(p.CANCEL)
                running = any(s == p.RUNNING for s in states.values())
                for j, s in states.items():          # time only shrinks: a job that cannot fit now never will
                    if s == p.PENDING and cancelled:
                        states[j] = CANCELLED
                    elif s == p.PENDING and not self._fits(snap['jobs'][j]['job'], now):
                        states[j] = DEADLINE
                for seq, entry, plan in snap['queue']:
                    if self._plan_done(states, plan):
                        self._finalize_plan(snap, states, entry, plan,
                                            'cancelled' if cancelled else 'all jobs terminal')
                if not cancelled:
                    self._assign(snap, states, now)
                active = any(s in (p.PENDING, p.RUNNING) for s in states.values())
                if cancelled and not running:
                    reason = 'cancelled by the operator'
                elif not active and now >= self.deadline - self.settings['finalize_reserve_seconds']:
                    reason = 'deployment deadline reached'
                elif not active:
                    drained_since = drained_since or now
                    if now - drained_since >= self.settings['idle_shutdown_seconds']:
                        reason = 'queue drained'
                else:
                    drained_since = None
                self.store.put_json(p.STATE, {
                    'at': p.utc_iso(now), 'incarnation': self.incarnation, 'deadline': p.utc_iso(self.deadline),
                    'plans': [{'seq': s, 'name': pl['name'], 'sha256': e['plan_sha256']} for s, e, pl in snap['queue']],
                    'jobs': states, 'workers': {w: {k: v[k] for k in ('alive', 'stale', 'bye')} | {
                        'busy': self._busy(snap, w), 'state': (v['hb'] or {}).get('state')}
                        for w, v in snap['workers'].items()}})
                if now - last_log >= self.settings['log_upload_seconds']:
                    self._upload_log()
                    last_log = now
                if reason:
                    break
                self.sleep(poll)
            self._finish(reason)
        except TestFault:
            raise
        return 0

    def _finish(self, reason):
        snap = self._snapshot()
        states = self._states(snap)
        for seq, entry, plan in snap['queue']:          # any plan not finalized yet (deadline / cancel)
            for j in plan['jobs']:
                if states[j['job_id']] in (p.PENDING,):
                    states[j['job_id']] = CANCELLED if 'cancel' in reason else DEADLINE
            if self._plan_done(states, plan):
                self._finalize_plan(snap, states, entry, plan, reason)
        plans = []
        for seq, entry, plan in snap['queue']:
            terminal = self.store.get_json(p.plan_output(entry['plan_sha256']) + 'terminal.json')
            plans.append({'seq': seq, 'plan_sha256': entry['plan_sha256'], 'name': plan['name'],
                          'status': (terminal or {}).get('status', 'not_finalized'),
                          'terminal_key': p.plan_output(entry['plan_sha256']) + 'terminal.json'})
        running = [j for j, s in states.items() if s == p.RUNNING]
        status = 'completed' if all(pl['status'] == 'completed' for pl in plans) and not running else \
            'cancelled' if 'cancel' in reason else 'deadline' if 'deadline' in reason else 'completed_with_failures'
        if not self.store.exists(p.TERMINAL):
            self.store.put_json(p.TERMINAL, {'schema': p.PROTOCOL, 'run_id': self.deployment['run_id'],
                                             'status': status, 'reason': reason, 'plans': plans,
                                             'open_attempts_at_finish': running, 'finished_at': p.utc_iso(),
                                             'coordinator_incarnation': self.incarnation,
                                             'deadline': p.utc_iso(self.deadline)}, create_only=True)
        self.store.put_json(p.STOP, {'at': p.utc_iso(), 'reason': reason}, create_only=True)
        self.log(f'deployment finished ({status}: {reason}); stop published; waiting for worker byes')
        waited_from = self.clock()
        while self.clock() - waited_from < self.settings['stop_wait_seconds']:
            self._heartbeat('stopping')
            byes = {w: self.store.exists(f'workers/{w}/bye.json') or
                    self.store.get_json(f'workers/{w}/hello.json') is None for w in self.static_workers}
            if all(byes.values()):
                break
            self.sleep(min(5, self.settings['poll_seconds']))
        byes = sorted(w for w in self.static_workers if self.store.exists(f'workers/{w}/bye.json'))
        self.store.put_json(f'control/coordinator-exit-{self.incarnation}.json',
                            {'at': p.utc_iso(), 'worker_byes': byes, 'reason': reason})
        self._heartbeat('exited')
        self.log(f'worker byes: {byes}; exiting')
        self._upload_log()
