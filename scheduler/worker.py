"""Worker: executes assigned jobs sequentially through their pinned pipeline and publishes verified evidence.

For each assignment (``workers/<id>/inbox/<seq>.json``, in order):

1. prepare the plan's pipeline: the verified code bundle of its commit (one checkout per commit) and a virtual
   environment with its pinned packages (one per package set), unless an interpreter override is configured;
2. stage the job's manifest-pinned inputs (``scheduler.inputs``) and the verified results of its dependencies;
3. run the job command (``python -m pipeline.bench matrix ... --only CELL --results DIR``) inside its CPU, memory and
   runtime envelope (``scheduler.limits``);
4. classify the outcome from the envelope, the pipeline's own ``run.json`` and ``pipeline.bench verify``;
5. upload every file of the attempt, then ``SHA256SUMS``, then the report (create-only, written last).

Nothing is retried here and no setting is changed: retries are the coordinator's decision under the plan's policy,
with identical limits. A worker restarted while an attempt was running reports that attempt as ``infrastructure``
(with whatever partial evidence exists) instead of guessing its outcome.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from scheduler import deployment, envs, hostinfo, inputs, limits, protocol as p
from scheduler import plan as plan_mod
from scheduler.store import open_store


def substitute(template, **values):
    return [str(part).format(**values) for part in template]


def node_values(assignment):
    """Placeholders describing the static gang of an attempt (a single node for ordinary jobs)."""
    nodes = assignment.get('nodes') or [{'worker_id': assignment['worker_id'], 'private_ip': None}]
    ips = [n.get('private_ip') or '127.0.0.1' for n in nodes]
    return {'primary_host': ips[0], 'rank': assignment.get('rank', 0), 'worker_id': assignment['worker_id'],
            'node_count': len(nodes), 'nodes_csv': ','.join(ips)}


def classify(outcome, run, verify_ok):
    """Attempt status from the envelope outcome and the pipeline's run record."""
    if outcome['termination'] == 'timeout':
        return p.TIMEOUT
    if outcome['termination'] == 'oom':
        return p.OOM
    if run is None:
        return p.CRASHED
    status = run.get('status', {})
    if any((ph or {}).get('oom_killed') for ph in (status.get('phases') or {}).values()):
        return p.OOM                              # the pipeline's own container executor hit its budget
    if status.get('state') == 'complete' and status.get('verified') and verify_ok:
        return p.COMPLETE
    if status.get('state') == 'refused':
        return p.REFUSED
    return p.FAILED


def scheduler_code():
    root = Path(__file__).resolve().parents[1]
    def git(*args):
        return subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True).stdout.strip()
    return {'commit': git('rev-parse', 'HEAD') or None, 'dirty': bool(git('status', '--porcelain'))}


class Worker:
    def __init__(self, store, worker_id, *, workdir, python=None, base_python=None, backend=None, log_stream=None,
                 poll_seconds=None, sleep=time.sleep, envs_root=None):
        if not worker_id.replace('-', '').replace('_', '').isalnum():
            raise ValueError('worker id: letters, digits, dash and underscore only')
        self.store, self.id = store, worker_id
        self.python_override, self.base_python = python, base_python or sys.executable
        self.workdir = Path(workdir).resolve()
        self.backend = backend or limits.detect_backend()
        self.poll_override, self.sleep = poll_seconds, sleep
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.envs_root = Path(envs_root) if envs_root else self.workdir / 'envs'
        self.log_path = self.workdir / f'worker-{worker_id}.log'
        self.log_stream = log_stream or sys.stdout
        self.state = {'state': 'starting', 'current': None}
        self.counter, self.jobs_done = 0, 0
        self.stop_event = threading.Event()
        self.plans, self.contexts, self.hosts = {}, {}, {}

    # ------------------------------------------------------------------ infrastructure
    def log(self, message):
        line = f'{p.utc_iso()} worker {self.id}: {message}'
        with self.log_path.open('a') as out:
            out.write(line + '\n')
        print(line, file=self.log_stream, flush=True)

    def _heartbeat(self):
        self.counter += 1
        self.store.put_json(f'workers/{self.id}/heartbeat.json', {
            'worker_id': self.id, 'incarnation': self.incarnation, 'counter': self.counter, 'at': p.utc_iso(),
            'epoch': time.time(), **self.state})

    def _upload_log(self):
        self.store.put_file(f'logs/worker-{self.id}-{self.incarnation}.log', self.log_path)

    def _background(self):
        last_log = 0.0
        while not self.stop_event.wait(self.settings['heartbeat_seconds']):
            try:
                self._heartbeat()
                if time.time() - last_log >= self.settings['log_upload_seconds']:
                    self._upload_log()
                    last_log = time.time()
            except Exception as exc:                  # noqa: BLE001 - liveness must not kill the worker
                self.log(f'heartbeat failed: {exc!r}')

    def _coordinator_silent(self):
        hb = self.store.get_json(p.HEARTBEAT)
        key = (hb or {}).get('incarnation'), (hb or {}).get('counter')
        now = time.time()
        if key != getattr(self, '_coord_key', None):
            self._coord_key, self._coord_seen = key, now
        return now - self._coord_seen > self.settings['coordinator_lost_seconds']

    # ------------------------------------------------------------------ main loop
    def run(self):
        self.deployment = deployment.load(self.store)
        self.settings = self.deployment['settings']
        poll = self.poll_override or self.settings['poll_seconds']
        hello_prev = self.store.get_json(f'workers/{self.id}/hello.json')
        self.incarnation = (hello_prev or {}).get('incarnation', 0) + 1
        self.host = hostinfo.describe(self.python_override or self.base_python)
        self.store.put_json(f'workers/{self.id}/hello.json', {
            'worker_id': self.id, 'incarnation': self.incarnation, 'started_at': p.utc_iso(),
            'started_epoch': time.time(), 'scheduler_code': scheduler_code(), 'backend': self.backend, 'slots': 1,
            'python_override': self.python_override, 'host': self.host})
        self.log(f'incarnation {self.incarnation}; limits backend {self.backend}')
        self.state = {'state': 'idle', 'current': None}
        self._heartbeat()
        thread = threading.Thread(target=self._background, daemon=True)
        thread.start()
        deadline = self.deployment.get('deadline_epoch')
        reason = None
        try:
            self._recover()
            while reason is None:
                if self.store.exists(p.STOP):
                    reason = 'stop published by the coordinator'
                    break
                if deadline and time.time() > deadline:
                    reason = 'deployment deadline passed'
                    break
                ran = False
                for seq, key in self._pending():
                    self._process(seq, key)
                    ran = True
                    if self.store.exists(p.STOP):
                        break
                if not ran and self._coordinator_silent():
                    reason = 'coordinator silent; exiting to avoid an orphaned instance'
                    break
                if not ran:
                    self.sleep(poll)
        finally:
            self.stop_event.set()
            self.state = {'state': 'exiting', 'current': None, 'reason': reason}
            try:
                self._heartbeat()
                self.store.put_json(f'workers/{self.id}/bye.json', {
                    'worker_id': self.id, 'incarnation': self.incarnation, 'at': p.utc_iso(), 'reason': reason,
                    'jobs_done_this_incarnation': self.jobs_done})
                self.log(f'exit: {reason}')
                self._upload_log()
            except Exception as exc:                  # noqa: BLE001
                print(f'worker {self.id}: final publication failed: {exc!r}', file=sys.stderr)
        return 0

    def _resolved(self, assignment):
        job, attempt = assignment['job_id'], assignment['attempt']
        return self.store.exists(p.report_key(job, attempt)) or self.store.exists(p.verdict_key(job, attempt))

    def _pending(self):
        """Unprocessed assignments in sequence order (resolved ones are remembered locally)."""
        done = self.workdir / 'done'
        done.mkdir(exist_ok=True)
        out = []
        for key in self.store.list(f'workers/{self.id}/inbox/'):
            seq = int(Path(key).stem)
            if (done / str(seq)).exists():
                continue
            if self._resolved(self.store.get_json(key)):
                (done / str(seq)).touch()
                continue
            out.append((seq, key))
        return sorted(out)

    def _recover(self):
        """An attempt this worker had started (local marker) without a report is reported as infrastructure."""
        for marker in sorted(self.workdir.glob('attempts/*/*/STARTED')):
            info = json.loads(marker.read_text())
            assignment = self.store.get_json(p.inbox_key(self.id, info['seq']))
            if assignment is None or self._resolved(assignment):
                continue
            self.log(f"recovering interrupted attempt {assignment['job_id']}#{assignment['attempt']}")
            error = (f'worker restarted (incarnation {self.incarnation}) while the attempt was running; partial '
                     'evidence attached')
            if assignment.get('role') == 'member':
                self._member(assignment, marker.parent, None, p.INFRASTRUCTURE, error, {'recovered_at': p.utc_iso()})
            else:
                self._publish(assignment, marker.parent, p.INFRASTRUCTURE, error=error,
                              timings={'recovered_at': p.utc_iso()}, staging=[], hydrated=[], outcome=None, run=None,
                              verify=None, context=None)
            (self.workdir / 'done' / str(info['seq'])).touch()

    # ------------------------------------------------------------------ pipeline context
    def _plan(self, sha):
        if sha not in self.plans:
            self.plans[sha] = plan_mod.load(self.store.get(p.plan_key(sha)), sha)
        return self.plans[sha]

    def _context(self, assignment):
        """(repo, python, record) for the assignment's pinned pipeline commit and environment."""
        code = assignment['code']
        plan = self._plan(assignment['plan_sha256'])
        if code['commit'] != plan['pipeline']['commit']:
            raise envs.EnvError('assignment code pin differs from the plan commit')
        env_key = 'override:' + self.python_override if self.python_override else plan['environment']['key']
        key = (code['commit'], code['sha256'], env_key)          # code identity and environment identity
        if key not in self.contexts:
            started = time.perf_counter()
            bundle = self.workdir / 'bundles' / f"{code['commit']}.tar.gz"
            if not bundle.exists() or p.sha256_file(bundle) != code['sha256']:
                if not self.store.get_file(code['key'], bundle):
                    raise envs.EnvError(f"code bundle {code['key']} missing")
            repo = envs.checkout(bundle, code['sha256'], code['commit'], self.workdir / 'code')
            if self.python_override:
                python, built = self.python_override, False
            else:
                python, built_key, built = envs.ensure_env(
                    self.envs_root, plan['environment']['packages'], self.base_python, log=self.log,
                    system_packages=plan['environment'].get('system_packages') or ())
                if built_key != env_key:
                    raise envs.EnvError(f"interpreter {self.base_python} gives environment {built_key}, the plan "
                                        f"pins {env_key} (Python {plan['environment']['python']})")
            system = envs.ensure_system_packages(plan['environment'].get('system_packages') or [], log=self.log)
            if python not in self.hosts:
                self.hosts[python] = hostinfo.software(python)
            self.contexts[key] = {'repo': repo, 'python': python, 'record': {
                'commit': code['commit'], 'bundle_sha256': code['sha256'], 'environment': env_key,
                'environment_built': built, 'python_override': bool(self.python_override),
                'environment_freeze': None if self.python_override else envs.env_freeze(python),
                'environment_lock_sha256': plan['environment'].get('lock_sha256'),
                'system_packages': system,
                'seconds': time.perf_counter() - started}}
        else:
            self.contexts[key]['record'] = {**self.contexts[key]['record'], 'reused': True, 'seconds': 0.0}
        return self.contexts[key]

    # ------------------------------------------------------------------ one attempt
    def _hydrate(self, needs, results):
        records, names = [], []
        for dep in needs:
            started = time.perf_counter()
            src = open_store(dep['store'])
            sums = src.get(dep['prefix'] + p.SUMS)
            if sums is None or p.sha256_bytes(sums) != dep['manifest_sha256']:
                raise inputs.StagingError(f"dependency {dep['job_id']}: SHA256SUMS missing or not the verified one")
            prefix = f"results/{dep['cell_id']}/"
            count = 0
            for name, digest in p.parse_sums(sums.decode()).items():
                if not name.startswith(prefix):
                    continue
                target = results / name[len('results/'):]
                if not src.get_file(dep['prefix'] + 'files/' + name, target) or p.sha256_file(target) != digest:
                    raise inputs.StagingError(f"dependency {dep['job_id']}: {name} failed verification")
                count += 1
            if not count:
                raise inputs.StagingError(f"dependency {dep['job_id']}: no files of cell {dep['cell_id']}")
            names.append(dep['cell_id'])
            records.append({'job_id': dep['job_id'], 'cell_id': dep['cell_id'], 'files': count,
                            'source': dep['store'], 'prefix': dep['prefix'], 'seconds': time.perf_counter() - started})
        return records, names

    def _process(self, seq, key):
        assignment = self.store.get_json(key)
        job, attempt = assignment['job'], assignment['attempt']
        if assignment['worker_id'] != self.id or assignment['seq'] != seq:
            raise RuntimeError(f'assignment {key} is not addressed to this worker and sequence number')
        adir = self.workdir / 'attempts' / job['job_id'] / str(attempt)
        if adir.exists():
            shutil.rmtree(adir)                       # never reported (checked above): stale local leftovers
        (adir / 'logs').mkdir(parents=True)
        (adir / 'results').mkdir()
        (adir / 'scratch').mkdir()                   # large intermediates: never uploaded, deleted afterwards
        (adir / 'STARTED').write_text(json.dumps({'seq': seq, 'incarnation': self.incarnation}))
        timings = {'assigned_at': assignment['assigned_at'], 'assigned_epoch': assignment['assigned_epoch'],
                   'picked_up_at': p.utc_iso(), 'picked_up_epoch': time.time(), 'picked_up_monotonic': time.monotonic()}
        role = assignment.get('role', 'primary')
        self.state = {'state': 'preparing', 'current': {'job_id': job['job_id'], 'attempt': attempt, 'seq': seq,
                                                        'role': role}}
        self.log(f"seq {seq}: {job['job_id']} attempt {attempt} as {role} (limits {job['limits']})")
        staging, hydrated, outcome, run, verify, status, error, context = [], [], None, None, None, None, None, None
        try:
            context = self._context(assignment)
            timings['environment_seconds'] = context['record']['seconds']
            faults = self._plan(assignment['plan_sha256']).get('test_faults') or {}
            if self.incarnation == 1 and faults.get('worker_exit_after_jobs') == self.jobs_done:
                self.log(f'TEST FAULT: exiting while attempt {job["job_id"]}#{attempt} is running')
                os._exit(75)
            started = time.perf_counter()
            staging = [inputs.stage(name, assignment['inputs'][name], context['repo']) for name in job['inputs']]
            timings['staging_seconds'] = time.perf_counter() - started
            started = time.perf_counter()
            hydrated, names = self._hydrate(assignment['needs'], adir / 'results')
            timings['hydrate_seconds'] = time.perf_counter() - started
            (adir / 'hydrated.json').write_text(json.dumps(names))
            if role == 'primary' and len(assignment['nodes']) > 1:
                started = time.perf_counter()
                self._wait_members(assignment)
                timings['gang_wait_seconds'] = time.perf_counter() - started
        except Exception as exc:                      # noqa: BLE001 - recorded as infrastructure, never retried here
            status, error = p.INFRASTRUCTURE, f'preparation failed: {exc!r}'
            (adir / 'logs' / 'preparation-error.txt').write_text(traceback.format_exc())
        if role == 'member':
            self._member(assignment, adir, context, status, error, timings)
        else:
            if status is None:
                outcome, run, verify, status = self._execute(assignment, adir, context, timings)
            self._publish(assignment, adir, status, error=error, timings=timings, staging=staging,
                          hydrated=hydrated, outcome=outcome, run=run, verify=verify, context=context)
        (self.workdir / 'done' / str(seq)).touch()
        self.jobs_done += 1
        self.state = {'state': 'idle', 'current': None}

    def _env(self, assignment):
        job = assignment['job']
        return {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'HOME': os.environ.get('HOME', '/root'),
                'LANG': os.environ.get('LANG', 'C.UTF-8'), 'PYTHONDONTWRITEBYTECODE': '1',
                'PYTHONPATH': str(Path(__file__).resolve().parents[1]),     # scheduler.jobexec (envelope wrapper)
                'CSE542_RUNNER_JOB': job['job_id'], 'CSE542_RUNNER_ATTEMPT': str(assignment['attempt']),
                'CSE542_RUNNER_RANK': str(assignment.get('rank', 0)),
                'CSE542_RUNNER_NODES': json.dumps(assignment.get('nodes') or []),
                'CSE542_RUNNER_PRIMARY_HOST': str(node_values(assignment)['primary_host']),
                'CSE542_RUNNER_SAMPLE_SECONDS': str(plan_mod.INSTRUMENTATION[job.get('instrumentation', 'L1')]
                                                    ['sample_seconds']),
                'CSE542_RUNNER_PSS_EVERY': str(plan_mod.INSTRUMENTATION[job.get('instrumentation', 'L1')]['pss_every']),
                # the run store (multi-host B1d stages its PSI store there for remote executors) and the region
                'CSE542_RUNNER_STORE': str(getattr(self.store, 'uri', '')),
                **{k: os.environ[k] for k in ('AWS_REGION', 'AWS_DEFAULT_REGION') if os.environ.get(k)}}

    def _live(self, assignment, adir, stop):
        """Unverified progress copies (logs, resource samples) while a long job runs; the verified record is the
        final upload. Overwritten in place under attempts/<job>/<k>/live/."""
        prefix = p.attempt_prefix(assignment['job_id'], assignment['attempt']) + 'live/'
        if assignment.get('role') == 'member':
            prefix += f'{self.id}/'
        while not stop.wait(self.settings.get('checkpoint_seconds', 60)):
            for path in list((adir / 'logs').glob('*')):
                if path.is_file():
                    try:
                        self.store.put_file(prefix + path.name, path)
                    except Exception as exc:          # noqa: BLE001 - progress copies are best effort
                        self.log(f'live checkpoint failed: {exc!r}')

    def _unit(self, assignment, name):
        return 'cse542-job-' + p.sha256_bytes(f"{assignment['job_id']}/{assignment['attempt']}/{self.id}/{name}"
                                              .encode())[:16]

    def _slice(self, assignment, name):
        return limits.slice_for(self._unit(assignment, name)) if self.backend == 'systemd' else ''

    def _run(self, assignment, adir, context, argv, name, stop_event=None):
        job = assignment['job']
        stop_live = threading.Event()
        live = threading.Thread(target=self._live, args=(assignment, adir, stop_live), daemon=True)
        live.start()
        try:
            unit = self._unit(assignment, name)
            return limits.run_limited(argv, backend=self.backend, unit=unit, cwd=str(context['repo']),
                                      env=self._env(assignment), log_path=str(adir / 'logs' / f'{name}.log'),
                                      sidecar_path=str(adir / 'logs' / f'{name}-envelope.json'),
                                      limits=job['limits'], python=context['python'], stop_event=stop_event)
        finally:
            stop_live.set()

    def _execute(self, assignment, adir, context, timings):
        job = assignment['job']
        python, results = context['python'], adir / 'results'
        self.state['state'] = 'running'
        argv = substitute(job['command'], python=python, results=results, scratch=adir / 'scratch',
                          slice=self._slice(assignment, 'job'), **node_values(assignment))
        timings['execution_started_at'] = p.utc_iso()
        outcome = self._run(assignment, adir, context, argv, 'job')
        timings['execution_seconds'] = outcome['wall_seconds']
        timings['execution_finished_at'] = p.utc_iso()
        (adir / 'logs' / 'job-outcome.json').write_text(p.dumps(outcome).decode())
        run, verify = None, None
        if job.get('kind', 'bench') == 'bench':
            cell_dir = results / job['cell_id']
            run_path = cell_dir / 'run.json'
            run = json.loads(run_path.read_text()) if run_path.exists() else None
            if run and run.get('status', {}).get('state') == 'complete':
                verify = self._verify_cmd(job, context, cell_dir=cell_dir, results=results, **node_values(assignment))
            return outcome, run, verify, classify(outcome, run, bool(verify and verify['exit_code'] == 0))
        if outcome['termination'] in ('timeout', 'oom'):
            return outcome, None, None, p.TIMEOUT if outcome['termination'] == 'timeout' else p.OOM
        if outcome['exit_code'] != 0:
            return outcome, None, None, p.FAILED
        verify = self._verify_cmd(job, context, results=results, scratch=adir / 'scratch', **node_values(assignment))
        return outcome, None, verify, p.COMPLETE if verify['exit_code'] == 0 else p.FAILED

    def _verify_cmd(self, job, context, **values):
        res = subprocess.run(substitute(job['verify_command'], python=context['python'], **values),
                             cwd=context['repo'], capture_output=True, text=True, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        return {'exit_code': res.returncode, 'stdout': res.stdout[-4000:], 'stderr': res.stderr[-2000:]}

    # ------------------------------------------------------------------ gang (distributed experiment) roles
    def _node_prefix(self, assignment, worker):
        return f"{p.attempt_prefix(assignment['job_id'], assignment['attempt'])}nodes/{worker}/"

    def _wait_members(self, assignment):
        members = [n['worker_id'] for n in assignment['nodes'][1:]]
        limit = time.time() + self.settings['attempt_allowance_seconds']
        while time.time() < limit:
            if all(self.store.exists(self._node_prefix(assignment, w) + 'ready.json') for w in members):
                return
            if any(self.store.exists(self._node_prefix(assignment, w) + 'failed.json') for w in members):
                raise RuntimeError('a gang member could not prepare')
            self.sleep(min(2, self.settings['poll_seconds']))
        raise RuntimeError(f'gang members {members} were not ready in time')

    def _member(self, assignment, adir, context, status, error, timings):
        """Hold this node for the primary's whole execution; run the member command (if any) until released."""
        job, prefix = assignment['job'], self._node_prefix(assignment, self.id)
        release = threading.Event()
        outcome = None
        if status is None:
            self.state['state'] = 'member'
            holder = {}
            if job.get('member_command'):
                argv = substitute(job['member_command'], python=context['python'], results=adir / 'results',
                                  scratch=adir / 'scratch', slice=self._slice(assignment, 'member'),
                                  **node_values(assignment))
                thread = threading.Thread(target=lambda: holder.update(
                    outcome=self._run(assignment, adir, context, argv, 'member', stop_event=release)), daemon=True)
                thread.start()
            self.store.put_json(prefix + 'ready.json', {'worker_id': self.id, 'at': p.utc_iso()})
            primary = p.report_key(assignment['job_id'], assignment['attempt'])
            limit = assignment['deadline_epoch'] + self.settings['worker_stale_seconds']
            while not (self.store.exists(primary) or self.store.exists(
                    p.verdict_key(assignment['job_id'], assignment['attempt'])) or time.time() > limit):
                if job.get('member_command') and not thread.is_alive():
                    break                                # the member command ended by itself (recorded)
                self.sleep(min(2, self.settings['poll_seconds']))
            release.set()
            if job.get('member_command'):
                thread.join()
                outcome = holder.get('outcome')
            status = p.COMPLETE if outcome is None or outcome['termination'] == 'stopped' else (
                p.OOM if outcome['termination'] == 'oom' else p.FAILED)
        else:
            self.store.put_json(prefix + 'failed.json', {'worker_id': self.id, 'at': p.utc_iso(), 'error': error})
        files = {path.relative_to(adir).as_posix(): path for path in sorted(adir.rglob('*'))
                 if path.is_file() and path.name not in ('STARTED', 'hydrated.json')
                 and not path.relative_to(adir).as_posix().startswith('scratch/')}
        sums = {}
        for rel, path in files.items():
            sums[rel] = p.sha256_file(path)
            self.store.put_file(prefix + 'files/' + rel, path)
        sums_bytes = p.format_sums(sums)
        self.store.put(prefix + p.SUMS, sums_bytes)
        timings.update(finished_at=p.utc_iso(), finished_epoch=time.time())
        self.store.put_json(f"reports/{assignment['job_id']}/{assignment['attempt']}.member-{self.id}.json", {
            'schema': p.PROTOCOL, 'job_id': assignment['job_id'], 'attempt': assignment['attempt'],
            'worker_id': self.id, 'role': 'member', 'status': status, 'error': error, 'envelope': outcome,
            'timings': timings, 'provenance': {'host': {k: self.host[k] for k in ('ec2', 'cpu', 'hostname_hash')},
                                               'pipeline': (context or {}).get('record')},
            'manifest': {'sha256': p.sha256_bytes(sums_bytes), 'files': len(sums)}}, create_only=True)
        self.log(f"member of {assignment['job_id']}#{assignment['attempt']}: {status}")

    def _publish(self, assignment, adir, status, *, error, timings, staging, hydrated, outcome, run, verify, context):
        job, attempt = assignment['job'], assignment['attempt']
        self.state['state'] = 'uploading'
        prefix = p.attempt_prefix(job['job_id'], attempt)
        hydrated_names = set(json.loads((adir / 'hydrated.json').read_text())) if (adir / 'hydrated.json').exists() \
            else set()
        files = {}
        for path in sorted(adir.rglob('*')):
            rel = path.relative_to(adir).as_posix()
            if not path.is_file() or rel in ('STARTED', 'hydrated.json') or rel.startswith('scratch/'):
                continue
            if rel.startswith('results/') and rel.split('/')[1] in hydrated_names:
                continue                              # dependency inputs are evidence of another job
            files[rel] = path
        started = time.perf_counter()
        sums = {}
        for rel, path in files.items():
            sums[rel] = p.sha256_file(path)
            self.store.put_file(prefix + 'files/' + rel, path)
        sums_bytes = p.format_sums(sums)
        self.store.put(prefix + p.SUMS, sums_bytes)
        timings['upload_seconds'] = time.perf_counter() - started
        timings['finished_at'] = p.utc_iso()
        timings['finished_epoch'] = time.time()
        bench = None
        if run:
            st = run.get('status', {})
            bench = {'state': st.get('state'), 'verified': st.get('verified'), 'error': st.get('error'),
                     'refused_reasons': st.get('refused_reasons'), 'git': run.get('reproducibility', {}).get('git'),
                     'config_sha256': run.get('reproducibility', {}).get('config_sha256'), 'verify': verify}
        python = (context or {}).get('python')
        software = {k: v for k, v in (self.hosts.get(python) or self.host['software']).items() if k != 'packages'}
        report = {'schema': p.PROTOCOL, 'plan_sha256': assignment['plan_sha256'], 'job_id': job['job_id'],
                  'attempt': attempt, 'seq': assignment['seq'], 'worker_id': self.id,
                  'worker_incarnation': self.incarnation, 'cell_id': job['cell_id'], 'label': job['label'],
                  'status': status, 'error': error, 'bench': bench, 'verify': verify, 'envelope': outcome, 'limits': job['limits'],
                  'backend': self.backend, 'timings': timings, 'inputs': staging, 'dependencies': hydrated,
                  'provenance': {'pipeline': (context or {}).get('record'),
                                 'host': {k: self.host[k] for k in ('ec2', 'cpu', 'hostname_hash')},
                                 'software': software, 'command': job['command']},
                  'manifest': {'key': prefix + p.SUMS, 'sha256': p.sha256_bytes(sums_bytes), 'files': len(sums),
                               'bytes': sum(path.stat().st_size for path in files.values())}}
        if not self.store.put_json(p.report_key(job['job_id'], attempt), report, create_only=True):
            self.log(f"report for {job['job_id']}#{attempt} already exists; kept the first")
        shutil.rmtree(adir / 'scratch', ignore_errors=True)
        self.log(f"{job['job_id']} attempt {attempt}: {status}" + (f' ({error})' if error else ''))
