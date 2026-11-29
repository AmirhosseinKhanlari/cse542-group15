"""Experiment scheduler (scheduler/): protocol, plans, limits and complete local deployments.

Fast and data-free: end-to-end tests run real coordinator and worker processes against a directory store, on a
throwaway Git repository whose jobs are tiny `command` jobs (sleep, allocate, fail, ...). The pipeline-backed smoke
(`configs/runner/smoke-plan.yaml`) is run separately (docs/developer/aws-scheduler.md#local-verification).
Requires numpy-free Python with PyYAML and psutil (the runner venv).
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scheduler import deployment, envs, limits, plan as plan_mod, protocol as p  # noqa: E402
from scheduler.store import LocalStore, S3Store  # noqa: E402
from scheduler.worker import classify  # noqa: E402

FAST = {'poll_seconds': 0.2, 'heartbeat_seconds': 0.5, 'worker_stale_seconds': 4, 'coordinator_lost_seconds': 20,
        'attempt_allowance_seconds': 30, 'finalize_reserve_seconds': 1, 'stop_wait_seconds': 5,
        'idle_shutdown_seconds': 0, 'log_upload_seconds': 2, 'checkpoint_seconds': 1, 'sample_seconds': 0.2,
        'max_runtime_seconds': 600}

TOOL = '''
import json, os, sys, time
mode, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
if mode == 'ok':
    open(os.path.join(out, 'result.json'), 'w').write(json.dumps({'nodes': json.loads(os.environ['CSE542_RUNNER_NODES']),
                                                                 'args': sys.argv[3:]}))
elif mode == 'scratch':
    open(os.path.join(sys.argv[3], 'big.bin'), 'wb').write(b'x' * 1000)
    open(os.path.join(out, 'result.json'), 'w').write('{}')
elif mode == 'fail':
    sys.exit(3)
elif mode == 'sleep':
    time.sleep(float(sys.argv[3])); open(os.path.join(out, 'result.json'), 'w').write('{}')
elif mode == 'alloc':
    block = bytearray(int(sys.argv[3]) * 2**20)
    for i in range(0, len(block), 4096):
        block[i] = 1
    time.sleep(1.5)
    open(os.path.join(out, 'result.json'), 'w').write('{}')
elif mode == 'member':
    open(os.path.join(out, 'member.txt'), 'w').write(os.environ['CSE542_RUNNER_RANK'])
    while True:
        time.sleep(0.2)
'''
CHECK = '''
import os, sys
sys.exit(0 if os.path.exists(os.path.join(sys.argv[1], 'result.json')) else 1)
'''


def make_repo(root):
    """A Git repository with the toy tool, a pinned requirements file and a clean first commit."""
    repo = Path(root) / 'repo'
    (repo / 'configs').mkdir(parents=True)
    (repo / 'tool.py').write_text(TOOL)
    (repo / 'check.py').write_text(CHECK)
    (repo / 'configs' / 'requirements.txt').write_text('PyYAML==6.0.2\n')
    (repo / '.gitignore').write_text('results/\n')
    for args in (['init', '-q'], ['add', '-A'], ['-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'toy']):
        subprocess.run(['git', '-C', str(repo), *args], check=True)
    return repo


def group(name, mode, *extra, **fields):
    return {'name': name, 'id': name, 'command': ['{python}', 'tool.py', mode, '{results}/out', *extra],
            'verify': ['{python}', 'check.py', '{results}/out'], **fields}


def submission(root, groups, **top):
    sub = {'schema': 1, 'name': top.pop('name', 'toy'), 'groups': groups,
           'environment': {'requirements': 'configs/requirements.txt',
                           'python': '%d.%d' % sys.version_info[:2]},
           'defaults': {'limits': {'memory_mib': 512, 'cpus': 1, 'runtime_seconds': 60}}, **top}
    path = Path(root) / f"{sub['name']}.yaml"
    import yaml
    path.write_text(yaml.safe_dump(sub))
    return path


class Deployment:
    """Coordinator + workers as supervised subprocesses on a directory store."""

    def __init__(self, root, repo, workers=('w1',), settings=None, deadline_epoch=None):
        self.root, self.repo = Path(root), repo
        self.store = LocalStore(self.root / 'store')
        self.workers = list(workers)
        deployment.create(self.store, run_id='t', settings={**FAST, **(settings or {})},
                          deadline_epoch=deadline_epoch, workers=[{'id': w} for w in self.workers],
                          pricing={'workers': {w: {'usd_per_hour': 0.1} for w in self.workers}})
        self.procs = {}

    def submit(self, sub_path, **kwargs):
        plan = plan_mod.build(sub_path, repo=self.repo, **kwargs)
        data = p.dumps(plan)
        return deployment.submit(self.store, data, repo=self.repo), plan

    def start(self, role, worker=None, restarts=3):
        cmd = [sys.executable, '-m', 'scheduler', 'supervise', '--max-restarts', str(restarts), '--delay', '0.2',
               '--', role, '--store', str(self.store.root), '--workdir', str(self.root / (worker or 'coord')),
               '--python', sys.executable]
        if worker:
            cmd += ['--id', worker, '--backend', 'watchdog']
        log = (self.root / f'{worker or "coord"}.out').open('a')
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.procs[worker or 'coordinator'] = proc
        return proc

    def run(self, workers=None, timeout=120):
        self.start('coordinator')
        for w in (self.workers if workers is None else workers):
            self.start('worker', w)
        deadline = time.time() + timeout
        for name, proc in self.procs.items():
            proc.wait(timeout=max(1, deadline - time.time()))
        return self.store.get_json(p.TERMINAL)

    def plan_terminal(self, entry):
        return self.store.get_json(p.plan_output(entry['plan_sha256']) + 'terminal.json')

    def report(self, job_id, attempt=1):
        return self.store.get_json(p.report_key(job_id, attempt))

    def verdicts(self, job_id):
        return [self.store.get_json(k) for k in self.store.list(f'verdicts/{job_id}/')]


class TmpCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='sched-test-')
        self.tmp = Path(self._tmp.name)
        self.repo = make_repo(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()


# ------------------------------------------------------------------------------------------- unit tests

class StoreTest(TmpCase):
    def test_local_store_create_only_and_listing(self):
        store = LocalStore(self.tmp / 's')
        self.assertTrue(store.put('a/b.json', b'1', create_only=True))
        self.assertFalse(store.put('a/b.json', b'2', create_only=True))
        self.assertEqual(store.get('a/b.json'), b'1')
        store.put('a/b.json', b'3')
        self.assertEqual(store.get('a/b.json'), b'3')
        self.assertEqual(store.list('a/'), ['a/b.json'])
        self.assertIsNone(store.get('missing'))
        with self.assertRaises(ValueError):
            store.put('../escape', b'x')

    def test_s3_store_conditional_write_and_checksum(self):
        from botocore.exceptions import ClientError

        class Fake:
            def __init__(self):
                self.objects, self.calls = {}, []

            def get_paginator(self, name):
                fake = self

                class Pages:
                    def paginate(self, Bucket, Prefix):
                        fake.calls.append({'list': Prefix})
                        yield {'Contents': [{'Key': k} for k in sorted(fake.objects) if k.startswith(Prefix)]}
                return Pages()

            def put_object(self, **kw):
                self.calls.append(kw)
                if kw.get('IfNoneMatch') == '*' and kw['Key'] in self.objects:
                    raise ClientError({'Error': {'Code': 'PreconditionFailed'},
                                       'ResponseMetadata': {'HTTPStatusCode': 412}}, 'PutObject')
                self.objects[kw['Key']] = kw['Body']

        fake = Fake()
        store = S3Store('bucket', 'runs/r1', client=fake)
        self.assertTrue(store.put('x.json', b'abc', create_only=True))
        self.assertFalse(store.put('x.json', b'abd', create_only=True))
        self.assertEqual(fake.calls[0]['Key'], 'runs/r1/x.json')
        import base64
        import hashlib
        self.assertEqual(fake.calls[0]['ChecksumSHA256'], base64.b64encode(hashlib.sha256(b'abc').digest()).decode())
        store.put('queue/000001.json', b'{}')
        self.assertEqual(store.list('queue/'), ['queue/000001.json'])          # prefixes end with '/'
        self.assertEqual(store.list(''), ['queue/000001.json', 'x.json'])
        with self.assertRaises(ValueError):
            store.list('../other/')


class PlanTest(TmpCase):
    def build(self, groups, **top):
        return plan_mod.build(submission(self.tmp, groups, **top), repo=self.repo)

    def test_deterministic_and_tamper_evident(self):
        sub = submission(self.tmp, [group('a', 'ok')])
        one, two = plan_mod.build(sub, repo=self.repo), plan_mod.build(sub, repo=self.repo)
        self.assertEqual(p.dumps(one), p.dumps(two))
        data = p.dumps(one)
        plan_mod.load(data, p.sha256_bytes(data))
        with self.assertRaises(plan_mod.PlanError):
            plan_mod.load(data, '0' * 64)
        tampered = json.loads(data)
        tampered['jobs'][0]['limits']['memory_mib'] = 9999
        with self.assertRaises(plan_mod.PlanError):
            plan_mod.load(p.dumps(tampered))

    def test_identity_covers_limits_inputs_environment_and_repeats(self):
        base = self.build([group('a', 'ok')])['jobs'][0]['job_id']
        more_memory = self.build([group('a', 'ok', limits={'memory_mib': 1024})])['jobs'][0]['job_id']
        self.assertNotEqual(base, more_memory)
        spec = {'kind': 'object', 'uri': 's3://b/k', 'sha256': 'a' * 64, 'dest': 'results/x'}
        with_input = self.build([group('a', 'ok', inputs=['d'])], inputs={'d': spec})['jobs'][0]['job_id']
        other_input = self.build([group('a', 'ok', inputs=['d'])],
                                 inputs={'d': {**spec, 'sha256': 'b' * 64}})['jobs'][0]['job_id']
        self.assertEqual(len({base, with_input, other_input}), 3)
        (self.repo / 'configs' / 'requirements.txt').write_text('PyYAML==6.0.1\n')
        subprocess.run(['git', '-C', str(self.repo), '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qam',
                        'env'], check=True)
        new_env = self.build([group('a', 'ok')])['jobs'][0]
        self.assertNotEqual(new_env['job_id'].split('.')[1], base.split('.')[1])
        levels = {self.build([group('a', 'ok', instrumentation=lvl)])['jobs'][0]['job_id'] for lvl in ('L0', 'L1', 'L2')}
        self.assertEqual(len(levels), 3)
        self.assertIn(new_env['job_id'], levels)                          # L1 is the default
        repeats = self.build([group('a', 'ok', '{repeat}', repeats=3)])['jobs']
        self.assertEqual([j['cell_id'] for j in repeats], ['a-r0', 'a-r1', 'a-r2'])
        self.assertEqual(len({j['job_id'] for j in repeats}), 3)

    def test_explicit_failures(self):
        with self.assertRaisesRegex(plan_mod.PlanError, 'retry_on'):
            self.build([group('a', 'ok')], defaults={'retry': {True: ['lost']}})
        with self.assertRaisesRegex(plan_mod.PlanError, 'deployment'):
            self.build([group('a', 'ok')], settings={'poll_seconds': 1})
        with self.assertRaisesRegex(plan_mod.PlanError, 'unknown input'):
            self.build([group('a', 'ok', inputs=['nope'])])
        with self.assertRaisesRegex(plan_mod.PlanError, 'not pinned'):
            (self.repo / 'configs' / 'requirements.txt').write_text('PyYAML>=6\n')
            subprocess.run(['git', '-C', str(self.repo), '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qam',
                            'unpinned'], check=True)
            self.build([group('a', 'ok')])

    def test_dirty_tree_refused(self):
        (self.repo / 'tool.py').write_text(TOOL + '\n# change\n')
        with self.assertRaisesRegex(plan_mod.PlanError, 'dirty'):
            self.build([group('a', 'ok')])

    def test_interleave_is_seeded_and_respects_dependencies(self):
        groups = [{**group('a', 'ok', '{repeat}', repeats=4), 'waves': [['a']]},
                  {**group('b', 'ok', '{repeat}', repeats=4)}]
        first = self.build(groups, order={'mode': 'interleave', 'seed': 1})
        again = self.build(groups, order={'mode': 'interleave', 'seed': 1})
        other = self.build(groups, order={'mode': 'interleave', 'seed': 2})
        ids = lambda pl: [j['job_id'] for j in pl['jobs']]       # noqa: E731
        self.assertEqual(ids(first), ids(again))
        self.assertNotEqual(ids(first), ids(other))
        self.assertNotEqual(ids(first), ids(self.build(groups)))
        plan_mod.load(p.dumps(first))                            # dependencies before dependents


class LimitsTest(TmpCase):
    def run_limited(self, argv, **lim):
        sidecar = self.tmp / f'side-{time.time_ns()}.json'
        return limits.run_limited(argv, backend='watchdog', unit='u', cwd=str(self.tmp), env={**os.environ,
                                  'PYTHONPATH': str(ROOT)}, log_path=str(self.tmp / 'log'), sidecar_path=str(sidecar),
                                  limits={'memory_mib': 200, 'cpus': 1, 'runtime_seconds': 30, **lim},
                                  python=sys.executable)

    def test_exit_codes_timeout_and_memory(self):
        tool = str(self.repo / 'tool.py')
        ok = self.run_limited([sys.executable, tool, 'sleep', str(self.tmp / 'o'), '0.2'])
        self.assertEqual((ok['termination'], ok['exit_code']), ('exited', 0))
        failed = self.run_limited([sys.executable, tool, 'fail', str(self.tmp / 'o')])
        self.assertEqual((failed['termination'], failed['exit_code']), ('exited', 3))
        slow = self.run_limited([sys.executable, tool, 'sleep', str(self.tmp / 'o'), '30'], runtime_seconds=1)
        self.assertEqual(slow['termination'], 'timeout')
        self.assertLess(slow['wall_seconds'], 15)
        big = self.run_limited([sys.executable, tool, 'alloc', str(self.tmp / 'o'), '400'], memory_mib=150)
        self.assertEqual(big['termination'], 'oom')
        self.assertTrue(big['killed'])
        stop = threading.Event()
        threading.Timer(0.5, stop.set).start()
        sidecar = self.tmp / 'stop.json'
        stopped = limits.run_limited([sys.executable, tool, 'sleep', str(self.tmp / 'o'), '30'], backend='watchdog',
                                     unit='u', cwd=str(self.tmp), env={**os.environ, 'PYTHONPATH': str(ROOT)},
                                     log_path=str(self.tmp / 'log'), sidecar_path=str(sidecar),
                                     limits={'memory_mib': 200, 'runtime_seconds': 30}, python=sys.executable,
                                     stop_event=stop)
        self.assertEqual(stopped['termination'], 'stopped')

    def test_resource_counters_known_allocation_and_cpu(self):
        """Known allocation shows up in the (sampled) peak; a busy loop consumes ~its wall time of CPU, a sleep
        almost none."""
        tool = str(self.repo / 'tool.py')
        alloc = self.run_limited([sys.executable, tool, 'alloc', str(self.tmp / 'o'), '120'], memory_mib=1024)
        self.assertGreater(alloc['peak_memory_bytes'], 120 * 2**20)
        self.assertLess(alloc['peak_memory_bytes'], 400 * 2**20)
        busy = self.run_limited([sys.executable, '-c', 'import time\nt=time.time()\nwhile time.time()-t<1.5: pass'])
        idle = self.run_limited([sys.executable, '-c', 'import time; time.sleep(1.5)'])
        self.assertGreater(busy['cpu_seconds'], 1.0)
        self.assertLess(idle['cpu_seconds'], 0.5)
        self.assertTrue(busy['sampler_final'])

    def test_instrumentation_level_zero_takes_no_samples(self):
        os.environ['CSE542_RUNNER_SAMPLE_SECONDS'] = '0'
        try:
            out = self.run_limited([sys.executable, '-c', 'import time; time.sleep(1.2)'])
        finally:
            del os.environ['CSE542_RUNNER_SAMPLE_SECONDS']
        self.assertEqual(out['termination'], 'exited')
        self.assertTrue(out['sampler_final'])

    def test_nested_phase_oom_under_its_own_cap_is_not_a_job_oom(self):
        f = limits.envelope_oom_kills
        # retrieval R3: an arm's scope (MemoryMax below the slice) was killed; the slice's own limit never fired
        self.assertEqual(f({'oom': 1, 'oom_kill': 1}, {'oom': 0, 'oom_kill': 0}, 'success'), (0, 1))
        # the job slice's own MemoryMax fired (a process in the service or in an uncapped nested scope was killed)
        self.assertEqual(f({'oom': 1, 'oom_kill': 1}, {'oom': 1, 'oom_kill': 0}, 'success'), (1, 0))
        self.assertEqual(f({'oom': 2, 'oom_kill': 2}, {'oom': 1, 'oom_kill': 0}, 'success'), (2, 0))
        self.assertEqual(f({}, {}, 'oom-kill'), (1, 0))                    # systemd: the job service itself
        self.assertEqual(f({'oom_kill': 1}, None, 'success'), (1, 0))      # no memory.events.local: old behaviour
        self.assertEqual(f({'oom_kill': 0}, {'oom': 0}, 'success'), (0, 0))

    def test_systemd_summary_parser(self):
        text = ('Running as unit: x.service; invocation ID: 1\nFinished with result: oom-kill\n'
                'Main processes terminated with: code=killed/status=KILL\nService runtime: 29ms\n'
                'CPU time consumed: 29ms\nMemory peak: 1.0M\n')
        parsed = limits.parse_systemd_summary(text)
        self.assertEqual((parsed['result'], parsed['main_code'], parsed['main_status']), ('oom-kill', 'killed', 'KILL'))
        cmd = limits.systemd_command(['x'], unit='u', cwd='/r', env={'A': '1'}, log_path='/l', sidecar_path='/s',
                                     limits={'memory_mib': 256, 'cpus': 2, 'runtime_seconds': 60,
                                             'allowed_cpus': '0-1'}, python='py')
        for prop in ('OOMPolicy=continue', 'RuntimeMaxSec=60', '--slice=u.slice'):
            self.assertIn(prop, cmd)
        envelope = limits.slice_file({'memory_mib': 256, 'cpus': 2, 'runtime_seconds': 60, 'allowed_cpus': '0-1'})
        for prop in ('MemoryMax=256M', 'MemorySwapMax=0', 'CPUQuota=200%', 'AllowedCPUs=0-1'):
            self.assertIn(prop, envelope)
        self.assertEqual(limits.slice_for('cse542-job-ab12'), 'cse542jobab12.slice')

    def test_classify(self):
        out = {'termination': 'exited'}
        run = {'status': {'state': 'complete', 'verified': True, 'phases': {}}}
        self.assertEqual(classify(out, run, True), p.COMPLETE)
        self.assertEqual(classify(out, run, False), p.FAILED)
        self.assertEqual(classify({'termination': 'oom'}, run, True), p.OOM)
        self.assertEqual(classify({'termination': 'timeout'}, None, False), p.TIMEOUT)
        self.assertEqual(classify(out, None, False), p.CRASHED)
        self.assertEqual(classify(out, {'status': {'state': 'refused', 'phases': {}}}, False), p.REFUSED)
        self.assertEqual(classify(out, {'status': {'state': 'failed', 'phases': {'online': {'oom_killed': True}}}},
                                  False), p.OOM)


class EnvTest(TmpCase):
    def test_bundle_checkout_and_env_key(self):
        commit = subprocess.run(['git', '-C', str(self.repo), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                                check=True).stdout.strip()
        bundle = self.tmp / 'b.tar.gz'
        sha = envs.bundle(self.repo, commit, bundle)
        repo = envs.checkout(bundle, sha, commit, self.tmp / 'code')
        self.assertTrue((repo / 'tool.py').exists())
        with self.assertRaises(envs.EnvError):
            envs.checkout(bundle, '0' * 64, 'f' * 40, self.tmp / 'code2')
        self.assertNotEqual(envs.env_key(['a==1']), envs.env_key(['a==2']))
        self.assertNotEqual(envs.env_key(['a==1'], '3.11'), envs.env_key(['a==1'], '3.12'))
        self.assertNotEqual(envs.env_key(['a==1'], '3.12'), envs.env_key(['a==1'], '3.12', ['openjdk-17-jre-headless']))
        self.assertEqual(envs.env_key(['a==1'], '3.12'), envs.env_key(['a==1'], '3.12', []))
        with self.assertRaises(envs.EnvError):
            envs.validate_system_packages(['-o bad'])


# ------------------------------------------------------------------------------------------- deployments

class DeploymentTest(TmpCase):
    def test_success_failure_timeout_oom_and_retry_isolation(self):
        dep = Deployment(self.tmp, self.repo)
        entry, plan = dep.submit(submission(self.tmp, [
            group('good', 'ok'), group('bad', 'fail'), group('scr', 'scratch', '{scratch}'),
            group('slow', 'sleep', '30', limits={'runtime_seconds': 1}),
            group('big', 'alloc', '600', limits={'memory_mib': 200})]))
        terminal = dep.run()
        self.assertEqual(terminal['status'], 'completed_with_failures')
        states = dep.plan_terminal(entry)['jobs']
        by_cell = {j['cell_id']: states[j['job_id']]['state'] for j in plan['jobs']}
        self.assertEqual(by_cell, {'good': p.VERIFIED, 'bad': p.FAILED, 'slow': p.TIMEOUT, 'big': p.OOM,
                                   'scr': p.VERIFIED})
        scr = next(j for j in plan['jobs'] if j['cell_id'] == 'scr')
        self.assertFalse([k for k in dep.store.list(p.attempt_prefix(scr['job_id'], 1)) if 'scratch' in k])
        for job in plan['jobs']:                     # deterministic failures are not retried by default
            self.assertEqual(len(dep.verdicts(job['job_id'])), 1)
        bad = next(j for j in plan['jobs'] if j['cell_id'] == 'bad')
        self.assertTrue(dep.store.list(p.attempt_prefix(bad['job_id'], 1) + 'files/logs/'))    # evidence kept
        self.assertTrue(dep.store.exists(p.STOP))
        self.assertTrue(dep.store.exists('workers/w1/bye.json'))
        from scheduler.__main__ import collect
        report = collect(dep.store, self.tmp / 'collected', full=True)
        self.assertTrue(report['ok'], report['problems'])

    def test_worker_restart_reports_infrastructure_then_retry_verifies(self):
        dep = Deployment(self.tmp, self.repo)
        entry, plan = dep.submit(submission(self.tmp, [group('a', 'ok'), group('b', 'ok')],
                                            test_faults={'worker_exit_after_jobs': 1}))
        terminal = dep.run()
        self.assertEqual(terminal['status'], 'completed')
        b = next(j for j in plan['jobs'] if j['cell_id'] == 'b')
        verdicts = sorted(dep.verdicts(b['job_id']), key=lambda v: v['attempt'])
        self.assertEqual([v['verdict'] for v in verdicts], [p.INFRASTRUCTURE, p.VERIFIED])
        self.assertEqual(dep.store.get_json('workers/w1/hello.json')['incarnation'], 2)

    def test_lost_worker_is_detected_and_job_moves_to_another_worker(self):
        dep = Deployment(self.tmp, self.repo, workers=('w1', 'w2'))
        entry, plan = dep.submit(submission(self.tmp, [group('slow', 'sleep', '6')]))
        dep.start('coordinator')
        w1 = dep.start('worker', 'w1', restarts=0)
        job = plan['jobs'][0]['job_id']
        for _ in range(200):
            if dep.store.exists(p.inbox_key('w1', 1)):
                break
            time.sleep(0.1)
        time.sleep(1.0)
        os.killpg(w1.pid, 9)                         # instance loss: no report, no bye, heartbeats stop
        dep.start('worker', 'w2')
        for proc in dep.procs.values():
            proc.wait(timeout=120)
        verdicts = sorted(dep.verdicts(job), key=lambda v: v['attempt'])
        self.assertEqual([v['verdict'] for v in verdicts], [p.LOST, p.VERIFIED])
        self.assertEqual(verdicts[1]['worker_id'], 'w2')

    def test_dependencies_gang_and_static_pinning(self):
        dep = Deployment(self.tmp, self.repo, workers=('w1', 'w2', 'w3'))
        member = ['{python}', 'tool.py', 'member', '{results}/out']
        entry, plan = dep.submit(submission(self.tmp, [
            {**group('first', 'ok'), 'workers': ['w3']},
            {**group('gang', 'ok', '{primary_host}', '{rank}', '{node_count}'), 'nodes': 3, 'member_command': member}]))
        dep.run()
        jobs = {j['cell_id']: j['job_id'] for j in plan['jobs']}
        self.assertEqual(dep.report(jobs['first'])['worker_id'], 'w3')
        report = dep.report(jobs['gang'])
        self.assertEqual(report['status'], p.COMPLETE)
        nodes = json.loads(dep.store.get(p.attempt_prefix(jobs['gang'], 1) + 'files/results/out/result.json'))['nodes']
        self.assertEqual(sorted(n['worker_id'] for n in nodes), ['w1', 'w2', 'w3'])
        args = json.loads(dep.store.get(p.attempt_prefix(jobs['gang'], 1) + 'files/results/out/result.json'))['args']
        self.assertEqual(args, [nodes[0]['private_ip'], '0', '3'])      # {primary_host} {rank} {node_count}
        verdict = dep.verdicts(jobs['gang'])[0]
        self.assertEqual(verdict['verdict'], p.VERIFIED)
        self.assertEqual(len(verdict['nodes']), 2)
        for w in verdict['nodes']:
            self.assertEqual(dep.store.get_json(f"reports/{jobs['gang']}/1.member-{w}.json")['envelope']['termination'],
                             'stopped')

    def test_cancel_and_deadline(self):
        dep = Deployment(self.tmp, self.repo)
        entry, plan = dep.submit(submission(self.tmp, [group(f'j{i}', 'sleep', '1') for i in range(5)]))
        dep.start('coordinator')
        dep.start('worker', 'w1')
        for _ in range(300):
            if dep.store.list('verdicts/'):
                break
            time.sleep(0.1)
        subprocess.run([sys.executable, '-m', 'scheduler', 'cancel', '--store', str(dep.store.root)], cwd=ROOT,
                       check=True, capture_output=True)
        for proc in dep.procs.values():
            proc.wait(timeout=60)
        terminal = dep.store.get_json(p.TERMINAL)
        self.assertEqual(terminal['status'], 'cancelled')
        states = [j['state'] for j in dep.plan_terminal(entry)['jobs'].values()]
        self.assertIn('not_run_cancelled', states)
        self.assertIn(p.VERIFIED, states)
        # Deadline: a job that cannot finish before (deadline - reserve) is never started.
        dep2 = Deployment(self.tmp / 'd2', self.repo, deadline_epoch=time.time() + 20,
                          settings={'attempt_allowance_seconds': 5})
        entry2, _ = dep2.submit(submission(self.tmp, [group('short', 'ok', limits={'runtime_seconds': 5}),
                                                     group('long', 'ok', limits={'runtime_seconds': 600})],
                                           name='d2'))
        terminal2 = dep2.run()
        states2 = {k.split('.')[0]: v['state'] for k, v in dep2.plan_terminal(entry2)['jobs'].items()}
        self.assertEqual(states2, {'short': p.VERIFIED, 'long': 'not_run_deadline'})
        self.assertEqual(terminal2['status'], 'completed_with_failures')

    def test_resume_imports_verified_jobs_and_second_submission(self):
        first = Deployment(self.tmp / 'r1', self.repo)
        sub = submission(self.tmp, [group('a', 'ok'), group('b', 'fail')], name='base')
        first.submit(sub)
        first.run()
        second = Deployment(self.tmp / 'r2', self.repo, settings={'idle_shutdown_seconds': 3})
        entry, plan = second.submit(submission(self.tmp, [group('a', 'ok'), group('b', 'fail')], name='resume',
                                               resume_from=[str(first.store.root)]))
        second.start('coordinator')
        second.start('worker', 'w1')
        time.sleep(1.0)                              # a second plan queued into the running deployment
        entry2, plan2 = second.submit(submission(self.tmp, [group('c', 'ok')], name='later'))
        for proc in second.procs.values():
            proc.wait(timeout=120)
        jobs = second.plan_terminal(entry)['jobs']
        a = next(j['job_id'] for j in plan['jobs'] if j['cell_id'] == 'a')
        b = next(j['job_id'] for j in plan['jobs'] if j['cell_id'] == 'b')
        self.assertEqual(jobs[a]['state'], p.IMPORTED)
        self.assertFalse(second.store.list(f'attempts/{a}/'))       # not re-executed
        self.assertEqual(jobs[b]['state'], p.FAILED)                # failures are not imported: rerun, recorded
        self.assertEqual(second.plan_terminal(entry2)['status'], 'completed')
        self.assertEqual(len(second.store.get_json(p.TERMINAL)['plans']), 2)
        # Results measured on other hardware are never imported.
        third = Deployment(self.tmp / 'r3', self.repo)
        third.store.put_json(p.DEPLOYMENT, {**third.store.get_json(p.DEPLOYMENT),
                                            'workers': [{'id': 'w1', 'instance_type': 'c7i.4xlarge'}]})
        entry3, plan3 = third.submit(submission(self.tmp, [group('a', 'ok')], name='otherhw',
                                                resume_from=[str(first.store.root)]))
        third.run()
        a3 = plan3['jobs'][0]['job_id']
        self.assertEqual(third.plan_terminal(entry3)['jobs'][a3]['state'], p.VERIFIED)   # re-executed
        self.assertTrue(third.store.list(f'attempts/{a3}/'))
        # A plan cannot carry deployment settings, so it cannot extend the deadline.
        with self.assertRaises(plan_mod.PlanError):
            submission_path = submission(self.tmp, [group('d', 'ok')], name='x', settings={'max_runtime_seconds': 1e9})
            plan_mod.build(submission_path, repo=self.repo)


if __name__ == '__main__':
    unittest.main()
