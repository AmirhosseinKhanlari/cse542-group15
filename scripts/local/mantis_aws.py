#!/usr/bin/env python3
"""Single safe entry point for the Mantis single-instance AWS benchmark.

Commands:
  preflight   validate config, clean tree, packages, AWS identity, S3 access and budget; no resources
  dry-run     run the EC2 RunInstances dry-run and record success (AWS returns 253 for a successful dry run)
  launch      launch one instance, arm the external watchdog, wait, collect and compare (fail-closed by default)
  status      describe the run's instance and S3 objects
  collect     download the run from S3, verify SHA256SUMS and run the comparator
  cleanup     terminate only instances tagged for the given run id, then wait and report volumes
  estimate    print the configured cost envelope

The committed configuration has ``run.launch_enabled: false``. ``launch`` therefore refuses until an owner
changes that flag and supplies the matching ``--authorized-run-id``. This keeps the reviewed implementation
fail-closed while still making the complete lifecycle testable with a fake AWS CLI.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.aws_mantis_integration_lib import (  # noqa: E402
    ConfigError, estimate_cost, load_config, read_json, sha256_file, utc_iso, utc_stamp,
    verify_build_manifest, verify_package, write_json_atomic, safe_relative,
)

from scripts.ec2.deadline_lambda import deployment_zip

DEFAULT_CONFIG = ROOT / 'configs/mantis-aws-ab.yaml'
USER_DATA_TEMPLATE = ROOT / 'scripts/ec2/mantis-user-data.sh.in'
TERMINAL_STATUSES = {'completed', 'failed', 'budget_exceeded', 'interrupted'}


def _aws_cli() -> str:
    return os.environ.get('MANTIS_AWS_CLI') or shutil.which('aws') or 'aws'


def _run(command: list[str], *, timeout: float | None = None, check: bool = False,
         capture: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(command, capture_output=capture, text=True, timeout=timeout)
    if check and result.returncode:
        raise RuntimeError(f'{" ".join(command)} failed ({result.returncode}): {result.stderr.strip()}')
    return result


def _aws(args: list[str], *, region: str, profile: str | None, timeout: float | None = 120,
         check: bool = False) -> subprocess.CompletedProcess:
    command = [_aws_cli()]
    if profile:
        command += ['--profile', profile]
    if region:
        command += ['--region', region]
    command += args
    return _run(command, timeout=timeout, check=check)


def _git(*args: str) -> str:
    result = _run(['git', '-C', str(ROOT), *args], check=True)
    return result.stdout.strip()


def _parse_packages(values: list[str]) -> dict[str, Path]:
    packages = {}
    for value in values:
        name, separator, path = value.partition('=')
        if not separator or name not in ('A', 'B'):
            raise ConfigError(f'--package-dir must be A=PATH or B=PATH, got {value!r}')
        packages[name] = Path(path).resolve()
    return packages


def _run_id(config: dict, requested: str | None) -> str:
    value = requested or f"aws-mantis-single-{utc_stamp()}"
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,62}', value):
        raise ConfigError('run id must be 1-63 characters of letters, digits, dot, underscore or dash')
    return value


def _client_token(run_id: str) -> str:
    return 'mantis-' + hashlib.sha256(run_id.encode()).hexdigest()[:32]


def _s3_uri(config: dict, run_id: str) -> str:
    prefix = config['run']['s3_prefix'].strip('/')
    return f"s3://{config['run']['s3_bucket']}/{prefix}/{run_id}"


def _ledger(run_id: str) -> Path:
    return ROOT / 'results' / f'aws-mantis-single-{run_id}'


def _deadlines(config: dict, launch_epoch: float | None = None) -> dict:
    now = time.time() if launch_epoch is None else launch_epoch
    runtime = float(config['run']['max_runtime_minutes']) * 60
    grace = float(config['run'].get('termination_grace_minutes', 2)) * 60
    return {
        'launch_epoch': now,
        'benchmark_deadline_epoch': now + runtime,
        'guest_deadline_epoch': now + runtime + min(60.0, grace),
        'watchdog_deadline_epoch': now + runtime + grace,
    }


def _profile(args) -> str | None:
    if getattr(args, 'profile', None) is not None:
        return args.profile or None
    return None


def preflight(args, config: dict) -> dict:
    config_path = Path(args.config).resolve()
    commit = _git('rev-parse', 'HEAD')
    branch = _git('rev-parse', '--abbrev-ref', 'HEAD')
    dirty = bool(_git('status', '--porcelain'))
    if args.command == 'launch' and (args.allow_dirty or args.skip_aws):
        raise ConfigError('no preflight overrides during launch')
    if dirty and not args.allow_dirty:
        raise ConfigError('source tree is dirty; commit the reviewed implementation first')
    packages = _parse_packages(args.package_dir)
    if _scalability(config):
        # Inputs are already-published dataset recipes; the guest fetches and SHA-checks them from S3.
        if packages:
            raise ConfigError('a scalability run takes dataset recipes from the config, not --package-dir')
        pins = {str(size): digest for size, digest in sorted(config['benchmark']['dataset']['recipes'].items())}
        if not args.skip_aws:
            verify_recipes(config, _profile(args))
    else:
        if set(packages) != set(config['benchmark']['feature_sets']):
            raise ConfigError('supply exactly the configured feature sets')
        pins = {}
        for feature_set, package in sorted(packages.items()):
            checked = verify_package(package, config['packages'][f'{feature_set}_sha256'], feature_set, config)
            pins[feature_set] = checked['package_sha256']
        for feature_set in config['benchmark']['feature_sets']:
            if feature_set not in pins:
                raise ConfigError(f'--package-dir {feature_set}=PATH is required')
    build = None
    if args.build_manifest:
        build = verify_build_manifest(args.build_manifest, expected_commit=commit,
                                      expected_binary_sha=args.expected_binary_sha)
        settings = config['build']
        for field, expected in [('base_image', settings['base_image']), ('rustflags', settings['rustflags']),
                                ('rustc_version', settings['toolchain']),
                                ('dockerfile_sha256', sha256_file(ROOT / settings['dockerfile']))]:
            if build.get(field) != expected:
                raise ConfigError(f'build manifest {field} differs from approved build settings')
        if build.get('executable', 'flow_distributed') != _binary(config):
            raise ConfigError(f'build manifest executable is not {_binary(config)}')
    cost = estimate_cost(config, float(config['run']['max_runtime_minutes']) +
                         float(config['run'].get('termination_grace_minutes', 2)))
    if not cost['within_budget']:
        raise ConfigError(f'estimated maximum ${cost["total_usd"]:.3f} exceeds the ${cost["max_cost_usd"]:.2f} budget')
    run_id = _run_id(config, args.run_id)
    record = {
        'schema_version': 1,
        'run_id': run_id,
        'config_path': str(config_path),
        'config_sha256': sha256_file(config_path),
        'source_commit': commit,
        'source_branch': branch,
        'source_dirty': dirty,
        'packages': pins,
        'build_manifest': build,
        'build_manifest_sha256': sha256_file(args.build_manifest) if build else None,
        'expected_binary_sha256': args.expected_binary_sha,
        's3_uri': _s3_uri(config, run_id),
        'estimate': cost,
        'deadlines': _deadlines(config),
        'region': config['run']['region'],
        'project_tag': config['run']['project_tag'],
        'profile': _profile(args),
        'checked_at_utc': utc_iso(),
    }
    if not args.skip_aws:
        identity = _aws(['sts', 'get-caller-identity', '--output', 'json'],
                        region=config['run']['region'], profile=_profile(args), check=True)
        record['caller_identity'] = json.loads(identity.stdout)
        _aws(['s3', 'ls', f"s3://{config['run']['s3_bucket']}/"], region=config['run']['region'],
             profile=_profile(args), check=True)
    return record


def _scalability(config: dict) -> bool:
    return config['benchmark'].get('kind') == 'scalability'


def _binary(config: dict) -> str:
    return config['build'].get('binary', 'flow_distributed')


def verify_recipes(config: dict, profile: str | None) -> None:
    """Every pinned recipe must exist under the dataset root and hash to its pin (the guest re-checks all files)."""
    dataset = config['benchmark']['dataset']
    for size, digest in sorted(dataset['recipes'].items()):
        key = f"s3://{config['run']['s3_bucket']}/{dataset['root']}/familiarity/fold0/{dataset['release']}/{size}/recipe.json"
        body = _aws(['s3', 'cp', key, '-', '--only-show-errors'], region=config['run']['region'], profile=profile,
                    check=True).stdout
        if hashlib.sha256(body.encode()).hexdigest() != digest:
            raise ConfigError(f'recipe {key} does not match its pinned SHA-256')


def _block_device_mappings(config: dict) -> str:
    run = config['run']
    mapping = {
        'DeviceName': '/dev/sda1',
        'Ebs': {
            'VolumeSize': int(run['root_volume_gib']),
            'VolumeType': run['root_volume_type'],
            'Iops': int(run['root_volume_iops']),
            'Throughput': int(run['root_volume_throughput_mib_s']),
            'Encrypted': bool(run['root_volume_encrypted']),
            'DeleteOnTermination': bool(run['delete_on_termination']),
        },
    }
    return json.dumps([mapping], separators=(',', ':'))


def _tag_spec(config: dict, resource: str, run_id: str) -> str:
    run = config['run']
    tags = [
        {'Key': 'RunId', 'Value': run_id},
        {'Key': 'Project', 'Value': run['project_tag']},
        {'Key': 'Role', 'Value': 'single-instance'},
    ]
    return json.dumps([{'ResourceType': resource, 'Tags': tags}], separators=(',', ':'))


def run_instances_command(args, config: dict, preflight_record: dict, user_data: Path,
                          *, dry_run: bool = False) -> list[str]:
    run = config['run']
    command = [
        'ec2', 'run-instances',
        '--client-token', _client_token(preflight_record['run_id']),
        '--count', '1',
        '--instance-type', run['instance_type'],
        '--image-id', run['ami'],
        '--subnet-id', run['subnet'],
        '--security-group-ids', run['security_group'],
        '--metadata-options', 'HttpTokens=required,HttpPutResponseHopLimit=2',
        '--instance-initiated-shutdown-behavior', 'terminate',
        '--block-device-mappings', _block_device_mappings(config),
        '--tag-specifications', json.dumps([json.loads(_tag_spec(config, kind, preflight_record['run_id']))[0]
                                            for kind in ('instance', 'volume')]),
        '--user-data', f'file://{user_data}',
        '--output', 'json',
    ]
    if run.get('key_name'):
        command += ['--key-name', run['key_name']]
    if run.get('iam_instance_profile'):
        command += ['--iam-instance-profile', f"Name={run['iam_instance_profile']}"]
    if dry_run:
        command.append('--dry-run')
    return command


def _write_user_data(preflight_record: dict, config: dict, path: Path) -> None:
    template = USER_DATA_TEMPLATE.read_text()
    values = {
        'RUN_ID': preflight_record['run_id'],
        'AWS_REGION': config['run']['region'],
        'S3_URI': preflight_record['s3_uri'],
        'CODE_URI': f"{preflight_record['s3_uri']}/code/repo.tar.gz",
        'COMMIT': preflight_record['source_commit'],
        'CONFIG_SHA': preflight_record['config_sha256'],
        'CODE_SHA': preflight_record.get('code_sha256', 'dry-run'),
        'INPUT_SHA': preflight_record.get('input_sha256', 'dry-run'),
        'BUILD_SHA': preflight_record.get('build_manifest_sha256') or 'dry-run',
        'EXPECTED_BINARY_SHA': preflight_record.get('expected_binary_sha256') or '',
        'DEADLINE_EPOCH': str(preflight_record['deadlines']['benchmark_deadline_epoch']),
        'GUEST_DEADLINE_EPOCH': str(preflight_record['deadlines']['guest_deadline_epoch']),
        'PROJECT_TAG': config['run']['project_tag'],
        'KEEP_ALIVE': '0',
    }
    for key, value in values.items():
        template = template.replace(f'@@{key}@@', shlex.quote(str(value)))
    path.write_text(template)
    os.chmod(path, 0o600)


def _upload(command: list[str], what: str) -> None:
    result = _run(command)
    if result.returncode:
        raise RuntimeError(f'{what} failed ({result.returncode}): {result.stderr.strip()}')


def upload_inputs(preflight_record: dict, config: dict, packages: dict[str, Path], config_path: Path,
                  build_manifest: Path | None) -> None:
    run_id = preflight_record['run_id']
    uri = preflight_record['s3_uri']
    profile, region = preflight_record['profile'], preflight_record['region']
    # Only this snapshot: older Git history may contain private raw archives.
    scratch = Path(preflight_record['_tmp'])
    checkout = scratch / 'repo'
    _run(['git', 'clone', '--depth=1', '--single-branch', '--no-tags', '--no-local',
          '--branch', preflight_record['source_branch'], str(ROOT), str(checkout)], check=True)
    if _run(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], check=True).stdout.strip() != preflight_record['source_commit']:
        raise RuntimeError('source branch changed during staging')
    bundle = scratch / 'repo.tar.gz'
    # A fresh Linux extraction must not inherit a controller-specific checkout path.
    _run(['git', '-C', str(checkout), 'remote', 'remove', 'origin'], check=True)
    _run(['tar', '-czf', str(bundle), '-C', str(scratch), 'repo'], check=True)
    preflight_record['code_sha256'] = sha256_file(bundle)
    for path, key in [(bundle, 'code/repo.tar.gz'), (config_path, 'config.yaml'),
                      (build_manifest, 'artifact/build.json'),
                      (build_manifest.parent / _binary(config), f'artifact/{_binary(config)}')]:
        _aws(['s3', 'cp', str(path), f'{uri}/{key}', '--only-show-errors', '--checksum-algorithm', 'SHA256'],
             region=region, profile=profile, check=True, timeout=600)
    # Packages: upload files, then the checksum manifest last.
    checksum_path = Path(preflight_record['_tmp']) / 'SHA256SUMS'
    lines = []
    if _scalability(config):
        # The recipes themselves stay in the dataset repository; the run pins their digests.
        pins_path = Path(preflight_record['_tmp']) / 'dataset-recipes.json'
        pins_path.write_text(json.dumps(preflight_record['packages'], indent=2, sort_keys=True) + '\n')
        packages = {}
        lines.append(f'{sha256_file(pins_path)}  dataset-recipes.json')
        _aws(['s3', 'cp', str(pins_path), f'{uri}/inputs/dataset-recipes.json', '--only-show-errors'],
             region=region, profile=profile, check=True)
    for feature_set, package in sorted(packages.items()):
        for path in sorted(package.rglob('*')):
            if path.is_file():
                relative = Path(f'pkg-{feature_set}') / path.relative_to(package)
                lines.append(f'{sha256_file(path)}  {relative.as_posix()}')
    checksum_path.write_text('\n'.join(lines) + '\n')
    preflight_record['input_sha256'] = sha256_file(checksum_path)
    for feature_set, package in sorted(packages.items()):
        _upload([_aws_cli(), *(['--profile', profile] if profile else []), '--region', region,
                 's3', 'cp', '--recursive', str(package), f'{uri}/inputs/pkg-{feature_set}',
                 '--only-show-errors'], f'package {feature_set} upload')
    _upload([_aws_cli(), *(['--profile', profile] if profile else []), '--region', region,
             's3', 'cp', str(checksum_path), f'{uri}/inputs/SHA256SUMS', '--only-show-errors'],
            'package checksum upload')
    readback = _aws(['s3', 'cp', f'{uri}/inputs/SHA256SUMS', '-', '--only-show-errors'],
                    region=region, profile=profile, check=True)
    if readback.stdout != checksum_path.read_text():
        raise RuntimeError('S3 checksum readback does not match the uploaded SHA256SUMS')


def _start_watchdog(preflight_record: dict, config: dict, ledger: Path) -> subprocess.Popen:
    command = [
        sys.executable, str(ROOT / 'scripts/local/mantis_watchdog.py'),
        '--run-id', preflight_record['run_id'],
        '--deadline-epoch', str(preflight_record['deadlines']['watchdog_deadline_epoch']),
        '--region', preflight_record['region'],
        '--project-tag', config['run']['project_tag'],
        '--log', str(ledger / 'watchdog.log'),
        '--cancel-file', str(ledger / 'watchdog.cancel'),
        '--result', str(ledger / 'watchdog.json'),
        '--poll-seconds', '15',
    ]
    if preflight_record['profile']:
        command += ['--profile', preflight_record['profile']]
    log = (ledger / 'watchdog.stdout').open('ab')
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True, close_fds=True)
    (ledger / 'watchdog.pid').write_text(f'{process.pid}\n')
    return process


def _stop_watchdog(ledger: Path) -> None:
    cancel = ledger / 'watchdog.cancel'
    cancel.write_text(f'{utc_iso()}\n')

def _describe_run(preflight_record: dict, states: str = 'pending,running,stopping,stopped') -> list[dict]:
    result = _aws([
        'ec2', 'describe-instances',
        '--filters', f"Name=tag:RunId,Values={preflight_record['run_id']}",
        f"Name=client-token,Values={_client_token(preflight_record['run_id'])}",
        f'Name=instance-state-name,Values={states}', '--output', 'json',
    ], region=preflight_record['region'], profile=preflight_record['profile'], check=True)
    payload = json.loads(result.stdout or '{}')
    return [instance for reservation in payload.get('Reservations', [])
            for instance in reservation.get('Instances', [])]


def launch_once(command, record, project, attempts=8):
    try:
        result = _run(command, timeout=180, check=True)
        return _parse_launch(result.stdout, record, project)
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        cause = error
    for attempt in range(attempts):
        try:
            instances = _describe_run(record, 'pending,running,stopping,stopped,shutting-down,terminated')
        except (RuntimeError, subprocess.TimeoutExpired, ValueError) as error:
            cause = error
        else:
            if len(instances) > 1:
                raise RuntimeError('multiple instances matched a single launch token')
            if instances:
                _validate_instance(instances[0], record, project)
                return {'Instances': instances, 'reconciled': True}
        if attempt + 1 < attempts:
            time.sleep(5)
    raise RuntimeError(f'launch unresolved; do not relaunch; cloud expiry remains armed: {cause}')


def expiry_target(record):
    region, profile = record['region'], record['profile']
    arn = os.environ.get('MANTIS_EXPIRY_LAMBDA', '')
    account = record['caller_identity']['Account']
    role = os.environ.get('MANTIS_SCHEDULER_ROLE', '')
    if not re.fullmatch(rf'arn:aws:lambda:{region}:{account}:function:[\w-]+:[1-9]\d*', arn) or not role.startswith(f'arn:aws:iam::{account}:role/'):
        raise ConfigError('owner-managed versioned MANTIS_EXPIRY_LAMBDA and MANTIS_SCHEDULER_ROLE required')
    function = json.loads(_aws(['lambda', 'get-function-configuration', '--function-name', arn],
                               region=region, profile=profile, check=True).stdout)
    expected_sha = base64.b64encode(hashlib.sha256(deployment_zip()).digest()).decode()
    if (function.get('CodeSha256') != expected_sha or function.get('Handler') != 'deadline_lambda.handler'
            or function.get('State') != 'Active'):
        raise RuntimeError('cloud expiry function does not match reviewed handler')
    return arn, role


def arm_cloud_deadline(record, config, target_arns):
    region, profile = record['region'], record['profile']
    arn, role = target_arns
    deadline = int(record['deadlines']['watchdog_deadline_epoch'])
    name = _client_token(record['run_id'])
    target = {'Arn': arn, 'RoleArn': role, 'Input': json.dumps({'run_id': record['run_id'],
              'project': config['run']['project_tag'], 'client_token': name, 'deadline': deadline}),
              'RetryPolicy': {'MaximumRetryAttempts': 10, 'MaximumEventAgeInSeconds': 3600}}
    # Start at the next whole minute: never invoke before the absolute deadline.
    when = datetime.datetime.fromtimestamp(((deadline + 59)//60)*60, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')
    expression = f'at({when})'
    _aws(['scheduler', 'create-schedule', '--name', name, '--schedule-expression', expression,
          '--schedule-expression-timezone', 'UTC', '--flexible-time-window', '{"Mode":"OFF"}',
          '--action-after-completion', 'DELETE', '--target', json.dumps(target)], region=region, profile=profile, check=True)
    schedule = json.loads(_aws(['scheduler', 'get-schedule', '--name', name], region=region,
                               profile=profile, check=True).stdout)
    if (schedule['State'] != 'ENABLED' or schedule['ScheduleExpression'] != expression or
            any(schedule['Target'].get(k) != v for k, v in target.items())):
        raise RuntimeError('could not confirm cloud deadline; no launch allowed')
    return schedule['Arn']


def _tags(instance: dict) -> dict[str, str]:
    return {tag.get('Key'): tag.get('Value') for tag in instance.get('Tags', [])}


def _validate_instance(instance: dict, preflight_record: dict, project_tag: str) -> None:
    tags = _tags(instance)
    if tags.get('RunId') != preflight_record['run_id'] or tags.get('Project') != project_tag:
        raise RuntimeError(f'refusing untagged instance {instance.get("InstanceId")}: {tags}')


def _parse_launch(payload: str, preflight_record: dict, project_tag: str) -> dict:
    response = json.loads(payload)
    instances = response.get('Instances') or []
    if len(instances) != 1:
        raise RuntimeError(f'expected exactly one instance, got {len(instances)}')
    _validate_instance(instances[0], preflight_record, project_tag)
    return response


def _wait_running(preflight_record: dict, instance_id: str, timeout: float) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        instances = _describe_run(preflight_record)
        match = next((item for item in instances if item.get('InstanceId') == instance_id), None)
        if match and match.get('State', {}).get('Name') == 'running':
            return match
        time.sleep(10)
    raise RuntimeError(f'instance {instance_id} did not reach running state')


def _s3_run_record(preflight_record: dict) -> dict | None:
    result = _aws(['s3', 'cp', f"{preflight_record['s3_uri']}/output/terminal.json", '-', '--only-show-errors'],
                  region=preflight_record['region'], profile=preflight_record['profile'])
    if result.returncode:
        return None
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return None


def _wait_completion(preflight_record: dict, instance_id: str, timeout: float) -> dict | None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        record = _s3_run_record(preflight_record)
        if record and record.get('status') in TERMINAL_STATUSES:
            return record
        try:
            instances = _describe_run(preflight_record, 'pending,running,stopping,stopped,shutting-down,terminated')
            match = next((item for item in instances if item.get('InstanceId') == instance_id), None)
            if match and match.get('State', {}).get('Name') == 'terminated':
                return record
        except Exception:
            pass
        time.sleep(15)
    raise RuntimeError('timed out waiting for the instance to finish and upload run.json')


def collect(preflight_record: dict, config: dict, *, allow_incomplete: bool = False,
            no_compare: bool = False) -> dict:
    ledger = Path(preflight_record['_ledger'])
    ledger.mkdir(parents=True, exist_ok=True)
    target = Path(tempfile.mkdtemp(prefix='collected-', dir=ledger))
    print(f'Collected evidence directory: {target}')
    _upload([_aws_cli(), *(['--profile', preflight_record['profile']] if preflight_record['profile'] else []),
             '--region', preflight_record['region'], 's3', 'sync', preflight_record['s3_uri'] + '/output', str(target),
             '--only-show-errors'], 'result download')
    checksums = target / 'SHA256SUMS'
    if not (target / 'terminal.json').is_file():
        raise RuntimeError(f'incomplete run: no final publication; partial evidence retained in {target}; '
                           f"see {preflight_record['s3_uri']}/logs/ and guest/bootstrap failure records")
    marker = read_json(target / 'terminal.json')
    if marker['run_id'] != preflight_record['run_id'] or marker['manifest_sha256'] != sha256_file(checksums):
        raise RuntimeError('invalid final evidence manifest')
    listed = set()
    for line in checksums.read_text().splitlines():
        if not line.strip():
            continue
        digest, _, relative = line.partition('  ')
        path = target / safe_relative(relative)
        listed.add(path)
        if not path.is_file():
            raise RuntimeError(f'collected file missing: {relative}')
        if sha256_file(path) != digest:
            raise RuntimeError(f'collected file hash mismatch: {relative}')
    files = {p for p in target.rglob('*') if p.is_file()} - {checksums, target / 'terminal.json'}
    if listed != files:
        raise RuntimeError('incomplete checksum coverage')
    run = read_json(target / 'run.json')
    for key in ('run_id', 'source_commit', 'config_sha256', 'packages'):
        if run[key] != preflight_record[key]:
            raise RuntimeError(f'collected {key} differs from launch ledger')
    if run['binary_sha256'] != preflight_record['expected_binary_sha256']:
        raise RuntimeError('collected binary differs from approved digest')
    if run['status'] != marker.get('status'):
        raise RuntimeError('terminal status differs from run record')
    if (run['status'] == 'completed' and
            (not preflight_record.get('instance_id') or
             run.get('host', {}).get('instance', {}).get('instanceId') != preflight_record['instance_id'])):
        raise RuntimeError('terminal status or instance identity differs from launch ledger')
    if run.get('status') != 'completed' and not allow_incomplete:
        raise RuntimeError(f"run status is {run.get('status')!r}; pass --allow-incomplete to audit partial evidence")
    if not no_compare and run['status'] == 'completed':
        comparator = (['experiments/cesnet-tls22/shared/scalability.py', 'summarize', str(target / 'cells')]
                      if _scalability(config) else ['experiments/aws-mantis-integration/compare.py', str(target)])
        if _scalability(config):
            comparator[-1:] = sorted({str(p.parent.parent) for p in (target / 'cells').rglob('record.json')})
            comparator += ['--json', str(target.parent / f'{target.name}-summary.json')]
        result = _run([sys.executable, str(ROOT / comparator[0]), *comparator[1:]], timeout=600)
        print(result.stdout, end='')
        if result.returncode:
            raise RuntimeError(f'comparator failed: {result.stderr.strip()}')
    return run


def cmd_preflight(args, config):
    record = preflight(args, config)
    record.pop('_tmp', None)
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


def cmd_dry_run(args, config):
    record = preflight(args, config)
    with tempfile.TemporaryDirectory(prefix='mantis-dry-') as tmp:
        user_data = Path(tmp) / 'user-data.sh'
        _write_user_data(record, config, user_data)
        command = [_aws_cli(), *(['--profile', record['profile']] if record['profile'] else []),
                   '--region', record['region'], *run_instances_command(args, config, record, user_data, dry_run=True)]
        result = _run(command, timeout=120)
    if 'DryRunOperation' not in (result.stdout + result.stderr) or result.returncode not in (253, 254, 255):
        raise RuntimeError(f'dry run failed ({result.returncode}): {result.stderr.strip()}')
    ledger = _ledger(record['run_id'])
    ledger.mkdir(parents=True, exist_ok=True)
    write_json_atomic(ledger / 'dry-run.json', {
        **{key: value for key, value in record.items() if not key.startswith('_')},
        'dry_run_ok': True,
        'finished_at_utc': utc_iso(),
    })
    print(f'DRY RUN OK: {record["run_id"]}; no instance was created')
    print(json.dumps(record['estimate'], indent=2, sort_keys=True))
    return 0


def cmd_launch(args, config):
    if not config['run'].get('launch_enabled'):
        raise ConfigError('FAIL CLOSED: run.launch_enabled is false; an owner must review and enable it')
    record = preflight(args, config)
    if not args.authorized_run_id or args.authorized_run_id != record['run_id']:
        raise ConfigError('FAIL CLOSED: --authorized-run-id must exactly match the run id')
    if args.allow_dirty or args.skip_aws or not args.build_manifest or not args.expected_binary_sha:
        raise ConfigError('launch requires clean source, AWS identity, build manifest and reviewed binary digest')
    if sha256_file(args.build_manifest.parent / 'flow_distributed') != args.expected_binary_sha:
        raise ConfigError('deployment binary digest mismatch')
    target_arns = expiry_target(record)
    ledger = _ledger(record['run_id'])
    ledger.mkdir(parents=True, exist_ok=True)
    (ledger / 'launch-intent').touch(exist_ok=False)
    record['_ledger'] = str(ledger)
    record['launch_started_at_utc'] = utc_iso()
    record['launch_enabled'] = True
    write_json_atomic(ledger / 'run.json', {key: value for key, value in record.items() if not key.startswith('_')})
    user_data = ledger / 'user-data.sh'
    prefix = config['run']['s3_prefix'].strip('/') + '/' + record['run_id'] + '/'
    bucket = config['run']['s3_bucket']
    existing = _aws(['s3api', 'list-objects-v2', '--bucket', bucket, '--prefix', prefix, '--max-keys', '1', '--no-paginate'],
                    region=record['region'], profile=record['profile'], check=True)
    if json.loads(existing.stdout)['KeyCount']:
        raise ConfigError('run prefix already contains objects')
    _aws(['s3api', 'put-object', '--bucket', bucket, '--key', prefix + 'reserved', '--if-none-match', '*'],
         region=record['region'], profile=record['profile'], check=True)
    packages = _parse_packages(args.package_dir)
    with tempfile.TemporaryDirectory(prefix='mantis-launch-') as scratch:
        record['_tmp'] = scratch
        upload_inputs(record, config, packages, Path(args.config).resolve(), args.build_manifest)
        del record['_tmp']
    record['deadlines'] = _deadlines(config)
    record['schedule_arn'] = arm_cloud_deadline(record, config, target_arns)
    _write_user_data(record, config, user_data)
    write_json_atomic(ledger / 'run.json', {k:v for k,v in record.items() if not k.startswith('_')})
    watchdog = _start_watchdog(record, config, ledger)
    command = [_aws_cli(), *(['--profile', record['profile']] if record['profile'] else []),
               '--region', record['region'], *run_instances_command(args, config, record, user_data)]
    instance_id = None
    try:
        if time.time() + 180 >= record['deadlines']['benchmark_deadline_epoch']:
            raise RuntimeError('not enough time remaining for a safe launch')
        payload = launch_once(command, record, config['run']['project_tag'])
        write_json_atomic(ledger / 'launch.json', payload)
        instance_id = payload['Instances'][0]['InstanceId']
        (ledger / 'instance-id.txt').write_text(instance_id + '\n')
        record['instance_id'] = instance_id
        record['status'] = 'launched'
        write_json_atomic(ledger / 'run.json', {key: value for key, value in record.items() if not key.startswith('_')})
        print(f'Launched {instance_id} for {record["run_id"]}; watchdog pid {watchdog.pid}')
        instance = _wait_running(record, instance_id, timeout=300)
        print(f'Instance running: {instance_id} '
              f"public={instance.get('PublicIpAddress')} private={instance.get('PrivateIpAddress')}")
        if args.no_wait:
            return 0
        final = _wait_completion(record, instance_id,
                                 timeout=max(600.0, record['deadlines']['watchdog_deadline_epoch'] - time.time() + 600))
        print(f"Instance finished with run status {final.get('status') if final else 'unknown'}")
        # Give the exit trap time to publish its log and power down before forcing cleanup.
        for _ in range(6):
            if not _describe_run(record, 'pending,running'):
                break
            time.sleep(5)
        args.instance_id = instance_id
        args.run_id = record['run_id']
        args.wait_timeout = 600
        cmd_cleanup(args, config)
        collect(record, config, allow_incomplete=args.allow_incomplete)
        return 0 if final and final.get('status') == 'completed' else 3
    except BaseException:
        print('launch failed; the external watchdog remains armed until its deadline', file=sys.stderr)
        raise


def saved_record(args):
    if not args.run_id:
        raise ConfigError('explicit --run-id required')
    record = read_json(_ledger(_run_id({}, args.run_id)) / 'run.json')
    if record['run_id'] != args.run_id:
        raise ConfigError('run ledger mismatch')
    return record


def cmd_status(args, config):
    record = saved_record(args)
    ledger = _ledger(record['run_id'])
    instances = _describe_run(record, 'pending,running,stopping,stopped,shutting-down,terminated')
    print(json.dumps({
        'run_id': record['run_id'],
        's3_uri': record['s3_uri'],
        'instances': [{
            'instance_id': item.get('InstanceId'),
            'state': item.get('State', {}).get('Name'),
            'type': item.get('InstanceType'),
            'public_ip': item.get('PublicIpAddress'),
            'private_ip': item.get('PrivateIpAddress'),
            'tags': _tags(item),
        } for item in instances],
        'ledger': str(ledger),
    }, indent=2, sort_keys=True))
    return 0


def cmd_collect(args, config):
    record = saved_record(args)
    record['_ledger'] = str(_ledger(record['run_id']))
    run = collect(record, config, allow_incomplete=args.allow_incomplete, no_compare=args.no_compare)
    print(f"Collected {record['run_id']}: {run.get('status')}")
    return 0


def cmd_cleanup(args, config):
    if not args.run_id:
        raise ConfigError('cleanup requires --run-id; there is no default run id')
    record = saved_record(args)
    ledger = _ledger(args.run_id)
    instances = _describe_run(record, 'pending,running,stopping,stopped')
    if args.instance_id:
        instances = [item for item in instances if item.get('InstanceId') == args.instance_id]
    for instance in instances:
        _validate_instance(instance, record, record['project_tag'])
    ids = [item['InstanceId'] for item in instances]
    if ids:
        print(f'Terminating tagged instances: {ids}')
        _aws(['ec2', 'terminate-instances', '--instance-ids', *ids, '--output', 'json'],
         region=record['region'], profile=record['profile'], check=True)
    deadline = time.time() + args.wait_timeout
    while time.time() < deadline:
        current = _describe_run(record, 'pending,running,stopping,stopped,shutting-down,terminated')
        states = {item['InstanceId']: item.get('State', {}).get('Name') for item in current}
        if states and all(state == 'terminated' for state in states.values()):
            break
        time.sleep(10)
    else:
        raise RuntimeError('termination not confirmed; watchdog remains armed')
    while True:
        volumes = _aws(['ec2', 'describe-volumes', '--filters', f'Name=tag:RunId,Values={args.run_id}',
                        '--query', 'Volumes[].[VolumeId,State,Attachments[0].InstanceId]', '--output', 'json'],
                       region=record['region'], profile=record['profile'], check=True)
        if not json.loads(volumes.stdout) or time.time() >= deadline:
            break
        time.sleep(5)
    report = {
        'run_id': args.run_id,
        'terminated': ids,
        'states': {item['InstanceId']: item.get('State', {}).get('Name') for item in current},
        'volumes': json.loads(volumes.stdout or '[]'),
        's3_uri': record['s3_uri'],
        'finished_at_utc': utc_iso(),
    }
    if 'launch_epoch' in record['deadlines']:
        minutes = (time.time() - record['deadlines']['launch_epoch']) / 60
        report['elapsed_cost_estimate'] = estimate_cost(config, minutes)
    write_json_atomic(ledger / 'cleanup.json', report)
    if report['volumes']:
        raise RuntimeError('tagged volumes remain; recheck cleanup')
    _stop_watchdog(ledger)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def cmd_estimate(args, config):
    print(json.dumps(estimate_cost(config), indent=2, sort_keys=True))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--profile', help='AWS profile (default: the standard AWS profile chain)')
    parser.add_argument('--run-id')
    parser.add_argument('--package-dir', action='append', default=[], metavar='A=PATH')
    parser.add_argument('--build-manifest', type=Path)
    parser.add_argument('--expected-binary-sha')
    parser.add_argument('--skip-aws', action='store_true', help='skip STS/S3 checks (local preflight only)')
    parser.add_argument('--allow-dirty', action='store_true')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('preflight')
    sub.add_parser('dry-run')
    launch = sub.add_parser('launch')
    launch.add_argument('--authorized-run-id', required=True)
    launch.add_argument('--no-wait', action='store_true')
    launch.add_argument('--allow-incomplete', action='store_true')
    sub.add_parser('status')
    collect_parser = sub.add_parser('collect')
    collect_parser.add_argument('--allow-incomplete', action='store_true')
    collect_parser.add_argument('--no-compare', action='store_true')
    cleanup = sub.add_parser('cleanup')
    cleanup.add_argument('--instance-id')
    cleanup.add_argument('--wait-timeout', type=float, default=600.0)
    sub.add_parser('estimate')
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        handlers = {
            'preflight': cmd_preflight,
            'dry-run': cmd_dry_run,
            'launch': cmd_launch,
            'status': cmd_status,
            'collect': cmd_collect,
            'cleanup': cmd_cleanup,
            'estimate': cmd_estimate,
        }
        return handlers[args.command](args, config)
    except (ConfigError, RuntimeError, OSError, subprocess.SubprocessError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
