"""Command line of the experiment scheduler (guide: docs/developer/aws-scheduler.md).

    python -m scheduler plan SUBMISSION.yaml --out PLAN.json            # deterministic, hash-pinned plan
    python -m scheduler deploy --store URI --run-id ID --workers w1[,w2] [--settings FILE] [--deadline-epoch T]
    python -m scheduler submit --store URI PLAN.json                     # queue a plan (code bundle uploaded once)
    python -m scheduler coordinator --store URI --workdir DIR [--python PY]
    python -m scheduler worker --store URI --id w1 --workdir DIR [--python PY] [--backend systemd|watchdog]
    python -m scheduler supervise --max-restarts N -- coordinator|worker ARGS...   # restart on crash, stop on exit 0
    python -m scheduler status --store URI
    python -m scheduler cancel --store URI [--reason TEXT]
    python -m scheduler collect --store URI --out DIR [--full]           # verify manifests and checksums, download
    python -m scheduler local SUBMISSION.yaml --root DIR --workers 1 [--python PY] [--settings FILE]
    python -m scheduler env --uv-groups aws --root DIR                   # build the locked environment (guest bootstrap)
    python -m scheduler pins --groups spark [--only]                     # print locked pins (bootstrap scripts)

URI: ``s3://bucket/prefix/<run id>`` or a local directory.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from scheduler import deployment, envs, protocol as p
from scheduler import plan as plan_mod
from scheduler.store import open_store

REPO = Path(__file__).resolve().parents[1]


def _settings(path):
    return yaml.safe_load(Path(path).read_text()) if path else None


def cmd_plan(args):
    plan = plan_mod.build(args.submission, python=args.python, allow_dirty=args.allow_dirty,
                          resume_from=args.resume_from or ())
    sha = plan_mod.write(plan, args.out)
    counts = {}
    for job in plan['jobs']:
        key = f"{job['group']}:{job['expected_disposition']}" + (f":{job['label']}" if job['label'] else '')
        counts[key] = counts.get(key, 0) + 1
    print(json.dumps({'plan': args.out, 'sha256': sha, 'commit': plan['pipeline']['commit'],
                      'environment': plan['environment']['key'], 'jobs': len(plan['jobs']), 'by_group': counts},
                     indent=1))
    return 0


def cmd_deploy(args):
    store = open_store(args.store)
    workers = [w for w in args.workers.split(',') if w]
    record = deployment.create(store, run_id=args.run_id, settings=_settings(args.settings),
                               deadline_epoch=args.deadline_epoch, workers=[{'id': w} for w in workers],
                               pricing=json.loads(args.pricing) if args.pricing else None)
    print(json.dumps(record, indent=1))
    return 0


def cmd_submit(args):
    store = open_store(args.store)
    entry = deployment.submit(store, Path(args.plan).read_bytes(), repo=REPO, note=args.note)
    print(json.dumps(entry, indent=1))
    return 0


def cmd_coordinator(args):
    from scheduler.coordinator import Coordinator, TestFault
    try:
        return Coordinator(open_store(args.store), workdir=args.workdir, python=args.python,
                           poll_seconds=args.poll, envs_root=args.envs_root).run()
    except TestFault as fault:
        return fault.code


def cmd_worker(args):
    from scheduler.worker import Worker
    return Worker(open_store(args.store), args.id, workdir=args.workdir, python=args.python, backend=args.backend,
                  poll_seconds=args.poll, envs_root=args.envs_root).run()


def cmd_supervise(args):
    """Run a role until it exits 0 (finished) or crashes more than --max-restarts times."""
    role_args = args.role_args[1:] if args.role_args[:1] == ['--'] else args.role_args
    for attempt in range(args.max_restarts + 1):
        code = subprocess.run([sys.executable, '-m', 'scheduler', *role_args]).returncode
        if code == 0:
            return 0
        print(f'supervise: {role_args[0]} exited {code} (run {attempt + 1}); '
              + ('restarting' if attempt < args.max_restarts else 'giving up'), file=sys.stderr, flush=True)
        if attempt < args.max_restarts:
            time.sleep(args.delay)
    return 1


def cmd_status(args):
    store = open_store(args.store)
    out = {'deployment': store.get_json(p.DEPLOYMENT), 'state': store.get_json(p.STATE),
           'heartbeat': store.get_json(p.HEARTBEAT), 'terminal': store.get_json(p.TERMINAL),
           'queue': [store.get_json(k) for k in store.list(p.QUEUE)],
           'cancel': store.get_json(p.CANCEL), 'stop': store.get_json(p.STOP)}
    if out['deployment']:
        out['deployment'] = {k: out['deployment'][k] for k in ('run_id', 'deadline_epoch', 'workers', 'settings')}
        if out['deployment']['deadline_epoch']:
            out['deployment']['deadline'] = p.utc_iso(out['deployment']['deadline_epoch'])
    print(json.dumps(out, indent=1, default=str))
    return 0


def cmd_cancel(args):
    store = open_store(args.store)
    created = store.put_json(p.CANCEL, {'at': p.utc_iso(), 'reason': args.reason}, create_only=True)
    print('cancel requested' if created else 'cancel was already requested')
    return 0


def collect(store, out, full=False):
    """Verify the deployment's terminal manifest, every plan manifest and every verified attempt; download outputs
    (and with `full`, every attempt). Returns a report dict with `ok`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    problems, plans = [], []
    terminal = store.get_json(p.TERMINAL)
    if terminal is None:
        problems.append('no terminal manifest (deployment still running, or interrupted before finishing)')
    for key in store.list(p.QUEUE):
        entry = store.get_json(key)
        sha = entry['plan_sha256']
        prefix = p.plan_output(sha)
        record = {'seq': entry['seq'], 'plan_sha256': sha, 'name': entry['plan_name']}
        plan_terminal = store.get_json(prefix + 'terminal.json')
        if plan_terminal is None:
            problems.append(f"plan {entry['plan_name']}: no terminal manifest")
            plans.append({**record, 'status': 'not_finalized'})
            continue
        sums = store.get(prefix + p.SUMS)
        if sums is None or p.sha256_bytes(sums) != plan_terminal['manifest_sha256']:
            problems.append(f"plan {entry['plan_name']}: output SHA256SUMS does not match its terminal manifest")
        else:
            for name, digest in p.parse_sums(sums.decode()).items():
                target = out / 'plans' / sha / name
                if not store.get_file(prefix + name, target) or p.sha256_file(target) != digest:
                    problems.append(f"plan {entry['plan_name']}: {name} failed verification")
            (out / 'plans' / sha / 'terminal.json').write_bytes(p.dumps(plan_terminal))
        checked = 0
        for job_id, job in plan_terminal['jobs'].items():
            if not job.get('verdict_key'):
                continue
            verdict = store.get_json(job['verdict_key'])
            if verdict and verdict['verdict'] == p.VERIFIED:
                attempt_prefix = p.attempt_prefix(job_id, verdict['attempt'])
                sums = store.get(attempt_prefix + p.SUMS)
                if sums is None or p.sha256_bytes(sums) != verdict['manifest_sha256']:
                    problems.append(f'{job_id}: verified attempt manifest changed or missing')
                    continue
                if full:
                    for name, digest in p.parse_sums(sums.decode()).items():
                        target = out / 'attempts' / job_id / str(verdict['attempt']) / name
                        if not store.get_file(attempt_prefix + 'files/' + name, target) or \
                                p.sha256_file(target) != digest:
                            problems.append(f'{job_id}: {name} failed verification')
                checked += 1
        plans.append({**record, 'status': plan_terminal['status'], 'counts': plan_terminal['counts'],
                      'verified_attempts_checked': checked})
    report = {'store': store.uri, 'terminal': terminal, 'plans': plans, 'problems': problems, 'ok': not problems,
              'collected_at': p.utc_iso(), 'full': full}
    (out / 'collected.json').write_bytes(p.dumps(report))
    return report


def cmd_collect(args):
    report = collect(open_store(args.store), args.out, full=args.full)
    print(json.dumps({k: report[k] for k in ('ok', 'problems', 'plans')}, indent=1, default=str))
    print(f"terminal: {(report['terminal'] or {}).get('status')}; report: {Path(args.out) / 'collected.json'}")
    return 0 if report['ok'] else 1


def cmd_local(args):
    """A complete local deployment: one store directory, a supervised coordinator and N worker processes."""
    root = Path(args.root).resolve()
    store_dir = root / 'store'
    if store_dir.exists():
        raise SystemExit(f'{store_dir} exists; use a new --root')
    plan_path = root / 'plan.json'
    root.mkdir(parents=True)
    plan = plan_mod.build(args.submission, python=args.python)
    sha = plan_mod.write(plan, plan_path)
    store = open_store(store_dir)
    workers = [f'w{i + 1}' for i in range(args.workers)]
    deployment.create(store, run_id=root.name, settings=_settings(args.settings), workers=[{'id': w} for w in workers])
    deployment.submit(store, plan_path.read_bytes(), repo=REPO)
    py = [sys.executable, '-m', 'scheduler']
    extra = ['--python', args.python] if args.python else []
    procs = [subprocess.Popen(py + ['supervise', '--max-restarts', '3', '--delay', '1', '--', 'coordinator',
                                    '--store', str(store_dir), '--workdir', str(root / 'coordinator')] + extra,
                              stdout=(root / 'coordinator.out').open('w'), stderr=subprocess.STDOUT)]
    for w in workers:
        procs.append(subprocess.Popen(py + ['supervise', '--max-restarts', '3', '--delay', '1', '--', 'worker',
                                            '--store', str(store_dir), '--id', w, '--workdir', str(root / w),
                                            '--backend', args.backend] + extra,
                                      stdout=(root / f'{w}.out').open('w'), stderr=subprocess.STDOUT))
    codes = [proc.wait() for proc in procs]
    print(json.dumps({'plan_sha256': sha, 'exit_codes': codes, 'terminal': store.get_json(p.TERMINAL)}, indent=1))
    return 0 if not any(codes) else 1


def cmd_pins(args):
    """Exact pins (one per line) of the core + groups, or only the groups, from uv.lock for the EC2 guest target."""
    groups = [g for g in args.groups.split(',') if g]
    print('\n'.join(envs.locked_requirements(args.repo, groups, only_groups=args.only, uv=args.uv)))
    return 0


def cmd_env(args):
    # stdout is exactly one JSON line (runner-guest.sh parses it); progress goes to stderr. The first EC2 smoke that
    # built an environment failed here: "building environment ..." preceded the JSON on stdout.
    if args.uv_groups is not None:       # canonical: core + groups of the repository's uv.lock (guest markers)
        packages = envs.locked_requirements(args.repo, [g for g in args.uv_groups.split(',') if g], uv=args.uv)
    else:                                # archived pinned file
        packages = envs.read_requirements(args.requirements)
    python, key, built = envs.ensure_env(args.root, packages, args.base_python,
                                         log=lambda message: print(message, file=sys.stderr, flush=True))
    print(json.dumps({'python': python, 'key': key, 'built': built}))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m scheduler', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    s = sub.add_parser('plan')
    s.add_argument('submission'), s.add_argument('--out', required=True), s.add_argument('--python')
    s.add_argument('--allow-dirty', action='store_true')
    s.add_argument('--resume-from', action='append', help='earlier run store URI: import its verified jobs')
    s = sub.add_parser('deploy')
    s.add_argument('--store', required=True), s.add_argument('--run-id', required=True)
    s.add_argument('--workers', required=True), s.add_argument('--settings'), s.add_argument('--pricing')
    s.add_argument('--deadline-epoch', type=float)
    s = sub.add_parser('submit')
    s.add_argument('plan'), s.add_argument('--store', required=True), s.add_argument('--note')
    for name in ('coordinator', 'worker'):
        s = sub.add_parser(name)
        s.add_argument('--store', required=True), s.add_argument('--workdir', required=True)
        s.add_argument('--python', help='interpreter override for every plan (local tests; recorded)')
        s.add_argument('--poll', type=float)
        s.add_argument('--envs-root', help='shared directory of pinned environments (default: WORKDIR/envs)')
        if name == 'worker':
            s.add_argument('--id', required=True)
            s.add_argument('--backend', choices=['systemd', 'watchdog', 'none'])
    s = sub.add_parser('supervise')
    s.add_argument('--max-restarts', type=int, default=5), s.add_argument('--delay', type=float, default=10)
    s.add_argument('role_args', nargs=argparse.REMAINDER)
    s = sub.add_parser('status')
    s.add_argument('--store', required=True)
    s = sub.add_parser('cancel')
    s.add_argument('--store', required=True), s.add_argument('--reason', default='operator request')
    s = sub.add_parser('collect')
    s.add_argument('--store', required=True), s.add_argument('--out', required=True)
    s.add_argument('--full', action='store_true')
    s = sub.add_parser('local')
    s.add_argument('submission'), s.add_argument('--root', required=True), s.add_argument('--workers', type=int,
                                                                                         default=1)
    s.add_argument('--python'), s.add_argument('--settings'), s.add_argument('--backend', default='watchdog')
    s = sub.add_parser('env')
    src = s.add_mutually_exclusive_group(required=True)
    src.add_argument('--uv-groups', help='comma-separated uv.lock dependency groups on top of the core ("" = core)')
    src.add_argument('--requirements', help='archived pinned requirements file')
    s.add_argument('--repo', default='.', help='repository holding uv.lock (with --uv-groups)')
    s.add_argument('--uv', default='uv', help='uv executable (with --uv-groups)')
    s.add_argument('--root', required=True)
    s = sub.add_parser('pins', help='print the locked pins of dependency groups (for bootstrap scripts)')
    s.add_argument('--groups', default='', help='comma-separated uv.lock dependency groups')
    s.add_argument('--only', action='store_true', help='only the groups, without the core dependencies')
    s.add_argument('--repo', default='.'), s.add_argument('--uv', default='uv')
    s.add_argument('--base-python')
    args = parser.parse_args(argv)
    handlers = {'plan': cmd_plan, 'deploy': cmd_deploy, 'submit': cmd_submit, 'coordinator': cmd_coordinator,
                'worker': cmd_worker, 'supervise': cmd_supervise, 'status': cmd_status, 'cancel': cmd_cancel,
                'collect': cmd_collect, 'local': cmd_local, 'env': cmd_env, 'pins': cmd_pins}
    try:
        return handlers[args.command](args)
    except (plan_mod.PlanError, deployment.DeploymentError, envs.EnvError) as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
