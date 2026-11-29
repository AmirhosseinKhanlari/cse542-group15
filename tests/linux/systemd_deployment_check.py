"""Linux-only end-to-end check: a toy deployment whose worker uses the systemd backend (run as root).

    sudo python3 tests/linux/systemd_deployment_check.py

Runs a coordinator and one worker on a directory store under /var/tmp with jobs that succeed, exceed their memory
limit, exceed their runtime and run under a CPU quota; asserts verdicts and that job memory comes from the cgroup.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
import test_scheduler as t  # noqa: E402
from scheduler import protocol as p  # noqa: E402


def main():
    tmp = Path(tempfile.mkdtemp(prefix='cse542-systemd-e2e-', dir='/var/tmp'))
    repo = t.make_repo(tmp)
    dep = t.Deployment(tmp, repo)
    entry, plan = dep.submit(t.submission(tmp, [
        t.group('good', 'ok'), t.group('big', 'alloc', '600', limits={'memory_mib': 200}),
        t.group('slow', 'sleep', '60', limits={'runtime_seconds': 2}),
        t.group('quota', 'alloc', '50', limits={'cpus': 0.5, 'allowed_cpus': '0'})]))
    for role, worker in (('coordinator', None), ('worker', 'w1')):
        cmd = [sys.executable, '-m', 'scheduler', 'supervise', '--max-restarts', '1', '--delay', '0.2', '--', role,
               '--store', str(dep.store.root), '--workdir', str(tmp / (worker or 'coord')), '--python', sys.executable]
        if worker:
            cmd += ['--id', worker, '--backend', 'systemd']
        dep.procs[role] = subprocess.Popen(cmd, cwd=ROOT, stdout=(tmp / f'{role}.out').open('w'),
                                           stderr=subprocess.STDOUT)
    for proc in dep.procs.values():
        proc.wait(timeout=300)
    states = dep.plan_terminal(entry)['jobs']
    ok = True
    for job in plan['jobs']:
        report = dep.report(job['job_id'])
        env = report['envelope'] or {}
        line = {'cell': job['cell_id'], 'state': states[job['job_id']]['state'], 'backend': report['backend'],
                'termination': env.get('termination'), 'peak_mib': (env.get('peak_memory_bytes') or 0) / 2**20,
                'peak_source': env.get('peak_memory_source'), 'cpuset': (env.get('cpu') or {}).get('cpuset_effective'),
                'cpu_limit': (env.get('cpu') or {}).get('limit')}
        print(json.dumps(line))
        expected = {'good': p.VERIFIED, 'big': p.OOM, 'slow': p.TIMEOUT, 'quota': p.VERIFIED}[job['cell_id']]
        ok &= line['state'] == expected and report['backend'] == 'systemd'
        ok &= job['cell_id'] in ('slow',) or 'cgroup' in str(line['peak_source'])
    terminal = dep.store.get_json(p.TERMINAL)
    print(json.dumps({'terminal': terminal['status'], 'byes': dep.store.list('workers/w1/bye.json'), 'dir': str(tmp)}))
    return 0 if ok and terminal['status'] == 'completed_with_failures' else 1


if __name__ == '__main__':
    sys.exit(main())
