"""Run the config-driven C/Ck/Mt matrix on one Linux host.

The same host, frozen packages, query order and one-loopback-worker topology are used for every arm.
Each epoch is a fresh worker and coordinator; warm-ups are labelled and excluded from reported statistics.
The runner enforces an absolute deadline, writes every result before the next epoch, and (on EC2) syncs the
run directory to S3 after each verified epoch so an external termination cannot lose completed evidence.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.aws_mantis_integration_lib import (  # noqa: E402
    ConfigError, benchmark_settings, estimate_cost, expected_epoch_path, expected_epochs,
    load_config, matrix_cells, read_json, sha256_file, utc_iso, utc_stamp, verify_build_manifest,
    verify_package, write_json_atomic,
)


class BudgetExceeded(RuntimeError):
    pass


def _git(source_root: Path, *args: str) -> str:
    result = subprocess.run(['git', *args], cwd=source_root, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'git {" ".join(args)} failed: {result.stderr.strip()}')
    return result.stdout.strip()


def _curl(url: str, token: str | None = None, timeout: int = 3) -> str | None:
    command = ['curl', '--noproxy', '*', '-fsS', '--max-time', str(timeout)]
    if token:
        command += ['-H', f'X-aws-ec2-metadata-token: {token}']
    command.append(url)
    result = subprocess.run(command, capture_output=True, text=True)
    return result.stdout if result.returncode == 0 else None


def _imds_document() -> dict:
    # IMDSv2 token request needs PUT; keep the request explicit rather than hiding it in a helper.
    request = subprocess.run(
        ['curl', '--noproxy', '*', '-fsS', '--max-time', '2', '-X', 'PUT',
         '-H', 'X-aws-ec2-metadata-token-ttl-seconds: 60',
         'http://169.254.169.254/latest/api/token'],
        capture_output=True, text=True)
    if request.returncode != 0:
        return {}
    token = request.stdout.strip()
    document = _curl('http://169.254.169.254/latest/dynamic/instance-identity/document', token=token)
    if not document:
        return {}
    try:
        return json.loads(document)
    except json.JSONDecodeError:
        return {}


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.chmod(path, 0o600)


def collect_host(out: Path, config: dict, local_rehearsal: bool) -> dict:
    host = out / 'host'
    host.mkdir(parents=True, exist_ok=True)
    facts: dict = {
        'platform': platform.platform(),
        'machine': platform.machine(),
        'processor': platform.processor(),
        'python': platform.python_version(),
        'local_rehearsal': local_rehearsal,
        'collected_at_utc': utc_iso(),
    }
    for name, command in (
        ('lscpu.txt', ['lscpu']),
        ('kernel', ['uname', '-sr']),
        ('affinity.txt', ['taskset', '-pc', str(os.getpid())]),
        ('lsblk.txt', ['lsblk', '-o', 'NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT']),
        ('meminfo.txt', ['sh', '-c', 'cat /proc/meminfo']),
        ('cmdline.txt', ['sh', '-c', 'cat /proc/cmdline']),
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode == 0:
            _write_text(host / name, result.stdout)
            if name == 'lscpu.txt':
                facts['lscpu'] = result.stdout
    try:
        cpus = sorted(os.sched_getaffinity(0))
        facts['cpus'] = cpus
    except AttributeError:
        facts['cpus'] = list(range(os.cpu_count() or 1))
    facts['nproc'] = os.cpu_count()
    for cpu in facts['cpus']:
        governor = Path(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor')
        if governor.is_file():
            facts.setdefault('governors', {})[str(cpu)] = governor.read_text().strip()
    os_release = Path('/etc/os-release')
    if os_release.is_file():
        _write_text(host / 'os-release', os_release.read_text())
        facts['os_release'] = os_release.read_text()
    instance = {} if local_rehearsal else _imds_document()
    if not local_rehearsal and not instance:
        raise ConfigError('missing required EC2 identity document')
    if instance:
        _write_text(host / 'instance.json', json.dumps(instance, indent=2, sort_keys=True) + '\n')
        facts['instance'] = instance
        expected = {
            'architecture': 'x86_64',
            'instanceType': config['run']['instance_type'],
            'imageId': config['run']['ami'],
            'availabilityZone': config['run']['availability_zone'],
            'region': config['run']['region'],
        }
        for key, value in expected.items():
            if instance.get(key) != value:
                raise ConfigError(f'host {key} {instance.get(key)!r} != configured {value!r}')
    return facts


def _parse_package_args(values: list[str]) -> dict[str, Path]:
    packages = {}
    for value in values:
        name, separator, path = value.partition('=')
        if not separator or name not in ('A', 'B'):
            raise ConfigError(f'--package-dir must be A=PATH or B=PATH, got {value!r}')
        packages[name] = Path(path).resolve()
    return packages


def _sync(out: Path, s3_uri: str | None) -> None:
    if not s3_uri:
        return
    if shutil.which('aws') is None:
        raise RuntimeError('S3 collection requested but the AWS CLI is not installed')
    last = None
    for attempt in range(3):
        result = subprocess.run(['aws', 's3', 'sync', str(out), s3_uri, '--only-show-errors',
                                 '--exclude', 'SHA256SUMS', '--exclude', 'run.json', '--exclude', 'heartbeat.json'],
                                capture_output=True, text=True)
        if result.returncode == 0:
            # sync's size/time heuristic can miss same-size updates within a second.
            for name in ('run.json', 'heartbeat.json'):
                if (out / name).is_file():
                    result = subprocess.run(['aws', 's3', 'cp', str(out / name), f'{s3_uri}/{name}',
                                             '--only-show-errors'], capture_output=True, text=True)
                    if result.returncode:
                        break
        if result.returncode == 0:
            checksums = out / 'SHA256SUMS'
            lines = []
            for path in sorted(out.rglob('*')):
                if path.is_file() and path.name != 'SHA256SUMS':
                    lines.append(f'{sha256_file(path)}  {path.relative_to(out)}')
            _write_text(checksums, '\n'.join(lines) + '\n')
            uploaded = subprocess.run(['aws', 's3', 'cp', str(checksums), f'{s3_uri}/SHA256SUMS',
                                       '--only-show-errors'], capture_output=True, text=True)
            if uploaded.returncode == 0:
                record = read_json(out / 'run.json')
                if record['status'] != 'running':
                    marker = {'run_id': record['run_id'], 'status': record['status'],
                              'manifest_sha256': sha256_file(checksums)}
                    uploaded = subprocess.run(['aws', 's3', 'cp', '-', f'{s3_uri}/terminal.json'],
                                              input=json.dumps(marker), text=True, capture_output=True)
                if uploaded.returncode == 0:
                    return
            last = uploaded.stderr
        else:
            last = result.stderr
        time.sleep(2 ** attempt)
    raise RuntimeError(f'S3 sync failed after retries: {last}')


def _run_epoch(cmd: list[str], env: dict, timeout: float | None) -> None:
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    try:
        code = proc.wait(timeout=timeout)
    except BaseException as error:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        if isinstance(error, subprocess.TimeoutExpired):
            raise TimeoutError(f'epoch exceeded {timeout:.0f}s') from error
        raise
    if code:
        raise RuntimeError(f'epoch exited with status {code}')


def _check_package_unchanged(package: Path, expected_sha: str) -> None:
    if sha256_file(package / 'package.json') != expected_sha:
        raise RuntimeError(f'{package}/package.json changed during the run')
    leftovers = list((package / 'stage').glob('worker-*/mantis-*'))
    if leftovers:
        raise RuntimeError(f'index scratch was not removed: {leftovers}')


def run(args) -> dict:
    started = time.monotonic()
    source_root = Path(args.source_root or ROOT).resolve()
    config_path = Path(args.config).resolve() if args.config else source_root / 'configs/mantis-aws-ab.yaml'
    config = load_config(config_path)
    config_sha = sha256_file(config_path)
    commit = _git(source_root, 'rev-parse', 'HEAD')
    dirty = bool(_git(source_root, 'status', '--porcelain'))
    if dirty and not (args.local_rehearsal and args.allow_dirty):
        raise ConfigError('source tree is dirty; commit the benchmark implementation first')
    if args.expected_commit and commit != args.expected_commit:
        raise ConfigError(f'HEAD {commit} != expected {args.expected_commit}')

    packages = _parse_package_args(args.package_dir)
    feature_sets = config['benchmark']['feature_sets']
    for feature_set in feature_sets:
        if feature_set not in packages:
            raise ConfigError(f'--package-dir {feature_set}=PATH is required')
    pins = {}
    locks = {}
    for feature_set in feature_sets:
        expected = config['packages'][f'{feature_set}_sha256']
        checked = verify_package(packages[feature_set], expected, feature_set, config)
        pins[feature_set] = checked['package_sha256']
        locks[feature_set] = checked['package']

    binary = Path(args.binary).resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ConfigError(f'binary is missing or not executable: {binary}')
    binary_sha = sha256_file(binary)
    build = verify_build_manifest(args.build_manifest, expected_commit=commit,
                                  expected_binary_sha=args.expected_binary_sha,
                                  local_rehearsal=args.local_rehearsal)
    if build['executable_sha256'] != binary_sha:
        raise ConfigError(f'binary SHA {binary_sha} != build manifest {build["executable_sha256"]}')
    if not args.local_rehearsal:
        if os.getenv('MANTIS_LOCAL_BINFMT'):
            raise ConfigError('emulation is supported only for local rehearsals')
        if platform.system() != 'Linux' or platform.machine() != 'x86_64':
            raise ConfigError(f'benchmark host must be Linux/x86_64, got {platform.system()}/{platform.machine()}')
        if shutil.which('/usr/bin/time') is None:
            raise ConfigError('/usr/bin/time is required for per-process usage')

    settings = benchmark_settings(config)
    affinity = config['benchmark'].get('cpu_affinity') if not args.local_rehearsal else None
    worker_cpu = args.worker_cpu if args.worker_cpu is not None else (affinity or {}).get('worker')
    coordinator_cpu = (args.coordinator_cpu if args.coordinator_cpu is not None
                       else (affinity or {}).get('coordinator'))
    if (worker_cpu is None) != (coordinator_cpu is None):
        raise ConfigError('worker and coordinator CPU affinity must be set together')
    if worker_cpu is not None and worker_cpu == coordinator_cpu:
        raise ConfigError('worker and coordinator CPU affinity must differ')
    if not args.local_rehearsal and (worker_cpu, coordinator_cpu) != (affinity['worker'], affinity['coordinator']):
        raise ConfigError('production CPU pins must match the configuration')
    expected = expected_epochs(config)
    for epoch in expected:
        epoch['run_id'] = args.run_id
    cells = matrix_cells(config)
    cost = estimate_cost(config)
    if not cost['within_budget']:
        raise ConfigError(f'maximum runtime costs about ${cost["total_usd"]:.3f}, over the ${cost["max_cost_usd"]:.2f} budget')
    if args.dry_run:
        return {
            'run_id': args.run_id,
            'source_commit': commit,
            'config_sha256': config_sha,
            'binary_sha256': binary_sha,
            'packages': pins,
            'settings': settings,
            'cells': len(cells),
            'epochs': len(expected),
            'warmup_epochs': sum(1 for epoch in expected if epoch['phase'] == 'warmup'),
            'measured_epochs': sum(1 for epoch in expected if epoch['phase'] == 'measured'),
            'estimate': cost,
            'dry_run': True,
        }

    out = Path(args.out).resolve()
    if out.exists():
        raise ConfigError(f'{out} already exists; use a new run directory')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'epochs').mkdir()
    artifacts = out / 'artifacts'
    artifacts.mkdir()
    shutil.copy2(binary, artifacts / 'flow_distributed')
    shutil.copy2(Path(args.build_manifest), artifacts / 'build.json')
    if sha256_file(artifacts / 'flow_distributed') != binary_sha:
        raise RuntimeError('copied executable does not match the verified binary')
    shutil.copy2(config_path, out / 'config.yaml')
    host = collect_host(out, config, args.local_rehearsal)
    deadline = args.deadline_epoch or (time.time() + float(config['run']['max_runtime_minutes']) * 60)
    run_record = {
        'schema_version': 1,
        'run_id': args.run_id,
        'status': 'running',
        'created_at_utc': utc_iso(),
        'updated_at_utc': utc_iso(),
        'source_commit': commit,
        'source_dirty': dirty,
        'config_sha256': config_sha,
        'packages': pins,
        'package_locks': locks,
        'binary_sha256': binary_sha,
        'binary_path': str(binary),
        'binary_artifact': 'artifacts/flow_distributed',
        'build_manifest': build,
        'host': host,
        'settings': settings,
        'cells': cells,
        'expected_epochs': expected,
        'deadline_epoch': deadline,
        'deadline_utc': datetime.datetime.fromtimestamp(deadline, datetime.timezone.utc).isoformat(),
        's3_uri': args.s3_uri,
        'estimate': cost,
        'cpu_affinity': {'worker': worker_cpu, 'coordinator': coordinator_cpu},
        'argv': sys.argv,
    }
    write_json_atomic(out / 'run.json', run_record)
    done = 0
    measured_done = 0
    try:
        cgroup = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('0::')[-1].lstrip('/')
        if not args.local_rehearsal and int((cgroup / 'memory.max').read_text()) != config['benchmark']['memory_max_mib'] * 2**20:
            raise ConfigError('service memory cap differs from configuration')
        _sync(out, args.s3_uri)
        for epoch in expected:
            if time.time() >= deadline:
                raise BudgetExceeded(f'deadline {run_record["deadline_utc"]} reached before {epoch["epoch_id"]}')
            epoch_out = expected_epoch_path(out, epoch)
            if epoch_out.exists():
                raise RuntimeError(f'{epoch_out} already exists; refusing to overwrite')
            package = packages[epoch['feature_set']]
            cmd = [
                sys.executable, str(source_root / 'experiments/aws-mantis-integration/epoch.py'),
                str(package), pins[epoch['feature_set']], binary_sha, str(epoch_out),
                '--arm', epoch['arm'], '--k', str(epoch['k']), '--batch', str(epoch['batch']),
                '--mode', epoch['mode'], '--phase', epoch['phase'], '--rep', str(epoch['rep']),
                '--order', epoch['order'], '--order-position', str(epoch['order_position']),
                '--feature-set', epoch['feature_set'], '--run-id', args.run_id,
                '--config-sha256', config_sha, '--source-commit', commit,
                '--deadline-epoch', str(deadline),
                '--worker-timeout', str(config['benchmark']['worker_ready_timeout_seconds']),
                '--coordinator-timeout', str(config['benchmark']['coordinator_timeout_seconds']),
            ]
            if worker_cpu is not None:
                cmd += ['--worker-cpu', str(worker_cpu)]
            if coordinator_cpu is not None:
                cmd += ['--coordinator-cpu', str(coordinator_cpu)]
            env = os.environ.copy()
            env['PYTHONPATH'] = str(source_root) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
            env['FLOW_DISTRIBUTED_BIN'] = str(binary)
            timeout = min(float(config['benchmark']['max_epoch_seconds']), max(1.0, deadline - time.time()))
            _run_epoch(cmd, env, timeout)
            verified = read_json(epoch_out / 'verified.json')
            if verified.get('epoch_id') != epoch['epoch_id'] or verified.get('status') != 'verified':
                raise RuntimeError(f'{epoch_out}: verified.json does not match the expected epoch')
            if verified.get('binary_sha256') != binary_sha or verified.get('package_sha256') != pins[epoch['feature_set']]:
                raise RuntimeError(f'{epoch_out}: epoch pins do not match the run pins')
            if verified.get('worker_cpu') != worker_cpu or verified.get('coordinator_cpu') != coordinator_cpu:
                raise RuntimeError(f'{epoch_out}: CPU affinity does not match the run configuration')
            _check_package_unchanged(package, pins[epoch['feature_set']])
            done += 1
            if epoch['phase'] == 'measured':
                measured_done += 1
            heartbeat = {
                'run_id': args.run_id,
                'status': 'running',
                'updated_at_utc': utc_iso(),
                'epochs_total': len(expected),
                'epochs_done': done,
                'measured_done': measured_done,
                'last_epoch': epoch['epoch_id'],
                'deadline_epoch': deadline,
            }
            write_json_atomic(out / 'heartbeat.json', heartbeat)
            _sync(out, args.s3_uri)
        peak = cgroup / 'memory.peak'
        run_record.update({
            'status': 'completed',
            'benchmark_wall_s': time.monotonic() - started,
            'cgroup_peak_bytes': int(peak.read_text()) if peak.exists() else None,
            'updated_at_utc': utc_iso(),
            'epochs_done': done,
            'measured_done': measured_done,
            'summary': {
                'epochs': len(expected),
                'warmup': sum(1 for epoch in expected if epoch['phase'] == 'warmup'),
                'measured': sum(1 for epoch in expected if epoch['phase'] == 'measured'),
                'verified': done,
            },
        })
        write_json_atomic(out / 'run.json', run_record)
        _sync(out, args.s3_uri)
        return run_record
    except BaseException as error:
        status = 'budget_exceeded' if isinstance(error, BudgetExceeded) else (
            'interrupted' if isinstance(error, SystemExit) else 'failed')
        run_record.update({
            'status': status,
            'updated_at_utc': utc_iso(),
            'epochs_done': done,
            'measured_done': measured_done,
            'error': f'{type(error).__name__}: {error}',
            'traceback': traceback.format_exc(),
        })
        try:
            write_json_atomic(out / 'run.json', run_record)
            _sync(out, args.s3_uri)
        except Exception as upload_error:
            print(f'WARNING: could not upload failure record: {upload_error}', file=sys.stderr)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--package-dir', action='append', default=[], metavar='A=PATH')
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--build-manifest', type=Path, required=True)
    parser.add_argument('--run-id', default=f'mantis-single-{utc_stamp()}')
    parser.add_argument('--deadline-epoch', type=float, default=0.0)
    parser.add_argument('--s3-uri')
    parser.add_argument('--expected-commit')
    parser.add_argument('--expected-binary-sha')
    parser.add_argument('--worker-cpu', type=int)
    parser.add_argument('--coordinator-cpu', type=int)
    parser.add_argument('--local-rehearsal', action='store_true',
                        help='allow a non-EC2 host for a local correctness rehearsal; no AWS metadata is read')
    parser.add_argument('--allow-dirty', action='store_true',
                        help='with --local-rehearsal, allow an uncommitted worktree')
    parser.add_argument('--dry-run', action='store_true', help='validate pins and print the matrix without running')
    args = parser.parse_args()
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    for name in ('SIGTERM', 'SIGINT', 'SIGHUP'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), terminate)
    try:
        record = run(args)
    except BudgetExceeded as error:
        print(f'BUDGET: {error}', file=sys.stderr)
        return 3
    except (ConfigError, RuntimeError, TimeoutError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 2
    if args.dry_run:
        print(json.dumps(record, indent=2, sort_keys=True))
    else:
        print(f'completed {record["run_id"]}: {record["epochs_done"]} epochs in {record["updated_at_utc"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
