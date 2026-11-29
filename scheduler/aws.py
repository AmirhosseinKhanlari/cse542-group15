"""AWS launcher for a static scheduler deployment (one coordinator + a fixed list of workers).

Reuses the verified mechanisms of the retrieval workstream's single-instance launcher
(experiment/aws-mantis-integration: scripts/local/mantis_aws.py): fail-closed launch, a unique S3 prefix reserved
with a conditional write, one RunInstances call per instance with a client token and reconciliation instead of
retries, an owner-reviewed expiry Lambda (scripts/ec2/deadline_lambda.py, byte-identical, so its CodeSha256 can
be checked) targeted by one-shot EventBridge Scheduler schedules that delete themselves after delivery, a guest
poweroff timer armed before network bootstrap, instance-initiated shutdown = terminate, and cleanup by exact run
tags and client tokens. Differences: one schedule **per instance** (the Lambda matches one client token per call),
run-scoped expiry roles that this launcher can create on request (``expiry-setup``) and delete (``expiry-teardown``),
and no local watchdog (the Mac may disconnect).

    python -m scheduler.aws --config CFG estimate
    python -m scheduler.aws --config CFG --run-id ID [--skip-aws] preflight
    python -m scheduler.aws --config CFG --run-id ID dry-run
    python -m scheduler.aws --config CFG --run-id ID expiry-setup --authorized-run-id ID    # IAM + Lambda (approval)
    python -m scheduler.aws --config CFG --run-id ID launch --authorized-run-id ID          # detached
    python -m scheduler.aws --config CFG --run-id ID submit PLAN_SUBMISSION.yaml            # queue more work
    python -m scheduler.aws --config CFG --run-id ID status | cancel | collect | cleanup [--expiry-teardown]

Nothing here grants authorization: ``run.launch_enabled`` is false in committed configurations; an owner enables it
in a reviewed copy and passes the matching ``--authorized-run-id``.
"""
import argparse
import base64
import datetime
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

from scheduler import deployment, envs, protocol as p
from scheduler import plan as plan_mod
from scheduler.store import open_store

REPO = Path(__file__).resolve().parents[1]
USER_DATA = REPO / 'scripts' / 'ec2' / 'runner-user-data.sh.in'
LEDGER_ROOT = REPO / 'results' / 'aws-runner'


class ConfigError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------- helpers

def aws_cli():
    return os.environ.get('CSE542_AWS_CLI') or shutil.which('aws') or 'aws'


def run(command, *, timeout=180, check=False):
    res = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if check and res.returncode:
        raise RuntimeError(f"{' '.join(command[:4])}... failed ({res.returncode}): {res.stderr.strip()[-1500:]}")
    return res


def awsj(cfg, args, *, check=True, timeout=180):
    command = [aws_cli()]
    if cfg.get('_profile'):
        command += ['--profile', cfg['_profile']]
    command += ['--region', cfg['run']['region'], *args, '--output', 'json']
    res = run(command, timeout=timeout, check=check)
    if res.returncode:
        return res
    return json.loads(res.stdout or '{}')


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg.get('schema') != 1:
        raise ConfigError('aws config: schema must be 1')
    ids = [w['id'] for w in cfg['workers']]
    if not ids or len(set(ids)) != len(ids):
        raise ConfigError('aws config: workers need unique ids')
    for key in ('region', 'availability_zone', 'ami', 'subnet', 'security_group', 'iam_instance_profile',
                'project_tag', 's3_bucket', 's3_prefix', 'max_runtime_minutes', 'termination_grace_minutes',
                'max_cost_usd', 'launch_enabled'):
        if key not in cfg['run']:
            raise ConfigError(f'aws config: run.{key} is required')
    return cfg


def check_run_id(run_id):
    if not run_id or not re.fullmatch(r'[a-z0-9][a-z0-9-]{2,40}', run_id):
        raise ConfigError('run id: 3-41 lowercase letters, digits and dashes (used in IAM, Lambda and tag names)')
    return run_id


def instances(cfg):
    """[(role, worker_id or '', spec)] in launch order: the coordinator first."""
    return [('coordinator', '', cfg['coordinator'])] + [('worker', w['id'], w) for w in cfg['workers']]


def client_token(run_id, role, worker):
    return 'runner-' + hashlib.sha256(f'{run_id}/{role}/{worker}'.encode()).hexdigest()[:32]


def store_uri(cfg, run_id):
    return f"s3://{cfg['run']['s3_bucket']}/{cfg['run']['s3_prefix'].strip('/')}/{run_id}"


def ledger(run_id):
    return LEDGER_ROOT / run_id


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(p.dumps(obj))
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def estimate(cfg, minutes=None):
    """Upper-bound cost of the configured cluster for the whole timebox (planning estimate, not a bill)."""
    run_cfg = cfg['run']
    minutes = minutes if minutes is not None else run_cfg['max_runtime_minutes'] + run_cfg['termination_grace_minutes']
    hours = minutes / 60
    vol_price = cfg['volume']['price_gib_month_usd'] / 730
    rows = []
    for role, worker, spec in instances(cfg):
        hourly = spec['hourly_price_usd'] + spec['root_volume_gib'] * vol_price + cfg['public_ipv4_usd_per_hour']
        rows.append({'role': role, 'worker_id': worker or None, 'instance_type': spec['instance_type'],
                     'hourly_usd': round(hourly, 5), 'usd': round(hourly * hours, 4),
                     'root_volume_gib': spec['root_volume_gib']})
    compute = sum(r['usd'] for r in rows)
    total = compute + run_cfg['ancillary_allowance_usd']
    return {'minutes': minutes, 'instances': rows, 'compute_storage_ipv4_usd': round(compute, 4),
            'ancillary_allowance_usd': run_cfg['ancillary_allowance_usd'], 'total_usd': round(total, 4),
            'max_cost_usd': run_cfg['max_cost_usd'], 'within_budget': total <= run_cfg['max_cost_usd'],
            'prices': {'source': cfg.get('price_source'), 'purchase_option': run_cfg.get('purchase_option',
                                                                                         'on-demand')}}


def git(*args):
    return run(['git', '-C', str(REPO), *args], check=True).stdout.strip()


# ------------------------------------------------------------------------------------------- preflight

def build_plans(cfg, python):
    plans = []
    for path in cfg.get('submissions') or []:
        plan = plan_mod.build(REPO / path, python=python, resume_from=cfg.get('_resume_from') or ())
        data = p.dumps(plan)
        plans.append({'submission': path, 'sha256': p.sha256_bytes(data), 'jobs': len(plan['jobs']),
                      'commit': plan['pipeline']['commit'], 'environment': plan['environment']['key'],
                      '_bytes': data, '_plan': plan})
    return plans


def preflight(args, cfg):
    run_id = check_run_id(args.run_id)
    commit, dirty = git('rev-parse', 'HEAD'), bool(git('status', '--porcelain'))
    if dirty:
        raise ConfigError('working tree is dirty; commit the reviewed implementation and configurations first')
    cost = estimate(cfg)
    if not cost['within_budget']:
        raise ConfigError(f"estimated maximum ${cost['total_usd']:.3f} exceeds the ${cost['max_cost_usd']:.2f} "
                          'authorization')
    plans = build_plans(cfg, args.python)
    for plan in plans:
        needed = max((j['limits']['memory_mib'] for j in plan['_plan']['jobs']), default=0)
        for _, worker, spec in instances(cfg)[1:]:
            if spec.get('memory_mib') and needed > spec['memory_mib']:
                raise ConfigError(f"plan {plan['submission']}: a job needs {needed} MiB but worker {worker} has "
                                  f"{spec['memory_mib']} MiB")
    record = {'run_id': run_id, 'infra_commit': commit, 'store': store_uri(cfg, run_id), 'estimate': cost,
              'plans': [{k: v for k, v in pl.items() if not k.startswith('_')} for pl in plans],
              'config_sha256': p.sha256_file(args.config), 'checked_at': p.utc_iso(),
              'instances': [{'role': r, 'worker_id': w or None, 'instance_type': s['instance_type'],
                             'client_token': client_token(run_id, r, w)} for r, w, s in instances(cfg)]}
    if not args.skip_aws:
        record['caller'] = awsj(cfg, ['sts', 'get-caller-identity'])
        image = awsj(cfg, ['ec2', 'describe-images', '--image-ids', cfg['run']['ami']])['Images'][0]
        if image['Architecture'] != 'x86_64':
            raise ConfigError('AMI is not x86_64 (native AMD64 deployment)')
        subnet = awsj(cfg, ['ec2', 'describe-subnets', '--subnet-ids', cfg['run']['subnet']])['Subnets'][0]
        if subnet['AvailabilityZone'] != cfg['run']['availability_zone']:
            raise ConfigError('subnet is not in the configured availability zone')
        types = sorted({s['instance_type'] for _, _, s in instances(cfg)})
        offered = {o['InstanceType'] for o in awsj(cfg, [
            'ec2', 'describe-instance-type-offerings', '--location-type', 'availability-zone', '--filters',
            f"Name=location,Values={cfg['run']['availability_zone']}",
            f"Name=instance-type,Values={','.join(types)}"])['InstanceTypeOfferings']}
        if set(types) - offered:
            raise ConfigError(f'instance types not offered in the AZ: {sorted(set(types) - offered)}')
        awsj(cfg, ['ec2', 'describe-security-groups', '--group-ids', cfg['run']['security_group']])
        run([aws_cli(), *(['--profile', cfg['_profile']] if cfg.get('_profile') else []), 'iam', 'get-instance-profile',
             '--instance-profile-name', cfg['run']['iam_instance_profile']], check=True)
        live = awsj(cfg, ['ec2', 'describe-instances', '--filters', f'Name=tag:RunId,Values={run_id}'])
        if any(i for r in live['Reservations'] for i in r['Instances']):
            raise ConfigError(f'instances tagged RunId={run_id} already exist; use a new run id')
        record['image'] = {k: image.get(k) for k in ('ImageId', 'Name', 'Architecture', 'CreationDate')}
    return record, plans


def tags(cfg, run_id, role, worker, resource):
    values = [{'Key': 'RunId', 'Value': run_id}, {'Key': 'Project', 'Value': cfg['run']['project_tag']},
              {'Key': 'Role', 'Value': role}, {'Key': 'Name', 'Value': f'{run_id}-{role}{"-" + worker if worker else ""}'}]
    if worker:
        values.append({'Key': 'WorkerId', 'Value': worker})
    return {'ResourceType': resource, 'Tags': values}


def user_data(cfg, run_id, role, worker, infra, deadlines, path):
    values = {'ROLE': role, 'WORKER_ID': worker, 'RUN_ID': run_id, 'AWS_REGION': cfg['run']['region'],
              'STORE': store_uri(cfg, run_id), 'INFRA_KEY': infra['key'], 'INFRA_SHA': infra['sha256'],
              'INFRA_COMMIT': infra['commit'], 'DEADLINE_EPOCH': str(int(deadlines['deadline_epoch'])),
              'GUEST_DEADLINE_EPOCH': str(int(deadlines['guest_deadline_epoch'])),
              'MAX_RESTARTS': str(cfg['run'].get('max_restarts', 5))}
    text = USER_DATA.read_text()
    for key, value in values.items():
        text = text.replace(f'@@{key}@@', shlex.quote(value) if value else "''")
    if re.search(r'@@[A-Z_]+@@', text):
        raise ConfigError('unsubstituted user-data placeholder')
    if len(text.encode()) > 16384:
        raise ConfigError('user data exceeds 16 KiB')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def run_instances_args(cfg, run_id, role, worker, spec, ud_path, dry_run=False):
    vol = cfg['volume']
    mapping = [{'DeviceName': '/dev/sda1', 'Ebs': {'VolumeSize': int(spec['root_volume_gib']), 'VolumeType': vol['type'],
                                                   'Iops': int(vol['iops']), 'Throughput': int(vol['throughput_mib_s']),
                                                   'Encrypted': bool(vol['encrypted']), 'DeleteOnTermination': True}}]
    args = ['ec2', 'run-instances', '--client-token', client_token(run_id, role, worker), '--count', '1',
            '--instance-type', spec['instance_type'], '--image-id', cfg['run']['ami'],
            '--subnet-id', cfg['run']['subnet'], '--security-group-ids', cfg['run']['security_group'],
            '--iam-instance-profile', f"Name={cfg['run']['iam_instance_profile']}",
            '--metadata-options', 'HttpTokens=required,HttpPutResponseHopLimit=2',
            '--instance-initiated-shutdown-behavior', 'terminate',
            '--block-device-mappings', json.dumps(mapping, separators=(',', ':')),
            '--tag-specifications', json.dumps([tags(cfg, run_id, role, worker, 'instance'),
                                                tags(cfg, run_id, role, worker, 'volume')], separators=(',', ':')),
            '--user-data', f'file://{ud_path}']
    if cfg['run'].get('key_name'):
        args += ['--key-name', cfg['run']['key_name']]
    if dry_run:
        args.append('--dry-run')
    return args


def deadlines(cfg, launch_epoch):
    run_cfg = cfg['run']
    deadline = launch_epoch + run_cfg['max_runtime_minutes'] * 60
    return {'launch_epoch': launch_epoch, 'deadline_epoch': deadline, 'guest_deadline_epoch': deadline + 60,
            'cloud_expiry_epoch': deadline + run_cfg['termination_grace_minutes'] * 60}


# ------------------------------------------------------------------------------------------- expiry

def expiry_names(run_id):
    return {'function': f'{run_id}-expiry', 'exec_role': f'{run_id}-expiry-exec',
            'scheduler_role': f'{run_id}-expiry-scheduler'}


def exec_policy(cfg, account, run_id):
    return {'Version': '2012-10-17', 'Statement': [
        {'Effect': 'Allow', 'Action': 'ec2:DescribeInstances', 'Resource': '*',
         'Condition': {'StringEquals': {'aws:RequestedRegion': cfg['run']['region']}}},
        {'Effect': 'Allow', 'Action': 'ec2:TerminateInstances',
         'Resource': f"arn:aws:ec2:{cfg['run']['region']}:{account}:instance/*",
         'Condition': {'StringEquals': {'ec2:ResourceTag/Project': cfg['run']['project_tag'],
                                        'ec2:ResourceTag/RunId': run_id},
                       'ForAnyValue:StringEquals': {'ec2:ResourceTag/Role': ['coordinator', 'worker']}}}]}


def expiry_setup(args, cfg):
    """Create the run-scoped expiry function and roles (new resources only; nothing existing is modified)."""
    run_id = check_run_id(args.run_id)
    if not cfg['run'].get('launch_enabled') or args.authorized_run_id != run_id:
        raise ConfigError('FAIL CLOSED: expiry-setup needs run.launch_enabled and a matching --authorized-run-id')
    from scripts.ec2.deadline_lambda import deployment_zip
    names = expiry_names(run_id)
    account = awsj(cfg, ['sts', 'get-caller-identity'])['Account']
    prof = ['--profile', cfg['_profile']] if cfg.get('_profile') else []
    lambda_trust = {'Version': '2012-10-17', 'Statement': [{'Effect': 'Allow', 'Principal': {
        'Service': 'lambda.amazonaws.com'}, 'Action': 'sts:AssumeRole'}]}
    sched_trust = {'Version': '2012-10-17', 'Statement': [{'Effect': 'Allow', 'Principal': {
        'Service': 'scheduler.amazonaws.com'}, 'Action': 'sts:AssumeRole', 'Condition': {'StringEquals': {
            'aws:SourceAccount': account,
            'aws:SourceArn': f"arn:aws:scheduler:{cfg['run']['region']}:{account}:schedule-group/default"}}}]}
    tag_args = ['--tags', f'Key=RunId,Value={run_id}', f"Key=Project,Value={cfg['run']['project_tag']}"]
    run([aws_cli(), *prof, 'iam', 'create-role', '--role-name', names['exec_role'], '--assume-role-policy-document',
         json.dumps(lambda_trust), *tag_args], check=True)
    run([aws_cli(), *prof, 'iam', 'put-role-policy', '--role-name', names['exec_role'], '--policy-name',
         'expire-only-this-run', '--policy-document', json.dumps(exec_policy(cfg, account, run_id))], check=True)
    run([aws_cli(), *prof, 'iam', 'create-role', '--role-name', names['scheduler_role'], '--assume-role-policy-document',
         json.dumps(sched_trust), *tag_args], check=True)
    time.sleep(float(os.environ.get("CSE542_IAM_WAIT_SECONDS", 12)))   # IAM propagation before Lambda uses the role
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / 'expiry.zip'
        zip_path.write_bytes(deployment_zip())
        for attempt in range(6):
            res = awsj(cfg, ['lambda', 'create-function', '--function-name', names['function'], '--runtime',
                             'python3.12', '--handler', 'deadline_lambda.handler', '--timeout', '60', '--role',
                             f"arn:aws:iam::{account}:role/{names['exec_role']}", '--zip-file', f'fileb://{zip_path}',
                             '--tags', f"RunId={run_id},Project={cfg['run']['project_tag']}"], check=False)
            if isinstance(res, dict):
                break
            time.sleep(10)
        else:
            raise RuntimeError(f'create-function failed: {res.stderr[-800:]}')
    awsj(cfg, ['lambda', 'wait', 'function-active-v2', '--function-name', names['function']], check=False)
    version = awsj(cfg, ['lambda', 'publish-version', '--function-name', names['function']])['Version']
    function_arn = f"arn:aws:lambda:{cfg['run']['region']}:{account}:function:{names['function']}:{version}"
    run([aws_cli(), *prof, 'iam', 'put-role-policy', '--role-name', names['scheduler_role'], '--policy-name',
         'invoke-this-run-expiry', '--policy-document', json.dumps({'Version': '2012-10-17', 'Statement': [
             {'Effect': 'Allow', 'Action': 'lambda:InvokeFunction', 'Resource': function_arn}]})], check=True)
    record = {'run_id': run_id, 'function_arn': function_arn,
              'scheduler_role_arn': f"arn:aws:iam::{account}:role/{names['scheduler_role']}",
              'exec_role_arn': f"arn:aws:iam::{account}:role/{names['exec_role']}", 'names': names,
              'created_at': p.utc_iso()}
    verify_expiry(cfg, record)
    write_json(ledger(run_id) / 'expiry.json', record)
    print(json.dumps(record, indent=1))
    return 0


def verify_expiry(cfg, record):
    from scripts.ec2.deadline_lambda import deployment_zip
    function = awsj(cfg, ['lambda', 'get-function-configuration', '--function-name', record['function_arn']])
    expected = base64.b64encode(hashlib.sha256(deployment_zip()).digest()).decode()
    if function.get('CodeSha256') != expected or function.get('Handler') != 'deadline_lambda.handler' or \
            function.get('State') != 'Active':
        raise RuntimeError('expiry function does not match the reviewed handler (CodeSha256/handler/state)')
    return function


def arm_schedule(cfg, run_id, role, worker, expiry, cloud_expiry_epoch):
    name = client_token(run_id, role, worker)
    deadline = int(cloud_expiry_epoch)
    target = {'Arn': expiry['function_arn'], 'RoleArn': expiry['scheduler_role_arn'],
              'Input': json.dumps({'run_id': run_id, 'project': cfg['run']['project_tag'], 'client_token': name,
                                   'deadline': deadline}),
              'RetryPolicy': {'MaximumRetryAttempts': 10, 'MaximumEventAgeInSeconds': 3600}}
    when = datetime.datetime.fromtimestamp(((deadline + 59) // 60) * 60, datetime.timezone.utc)
    expression = f"at({when.strftime('%Y-%m-%dT%H:%M:%S')})"
    awsj(cfg, ['scheduler', 'create-schedule', '--name', name, '--schedule-expression', expression,
               '--schedule-expression-timezone', 'UTC', '--flexible-time-window', '{"Mode":"OFF"}',
               '--action-after-completion', 'DELETE', '--target', json.dumps(target)])
    got = awsj(cfg, ['scheduler', 'get-schedule', '--name', name])
    if got['State'] != 'ENABLED' or got['ScheduleExpression'] != expression or \
            any(got['Target'].get(k) != v for k, v in target.items()):
        raise RuntimeError(f'could not confirm the expiry schedule {name}; no launch')
    return {'name': name, 'arn': got['Arn'], 'expression': expression, 'role': role, 'worker_id': worker or None}


# ------------------------------------------------------------------------------------------- lifecycle

def describe_run(cfg, run_id, states='pending,running,stopping,stopped,shutting-down,terminated'):
    out = awsj(cfg, ['ec2', 'describe-instances', '--filters', f'Name=tag:RunId,Values={run_id}',
                     f"Name=tag:Project,Values={cfg['run']['project_tag']}", f'Name=instance-state-name,Values={states}'])
    found = [i for r in out.get('Reservations', []) for i in r.get('Instances', [])]
    tokens = {client_token(run_id, r, w) for r, w, _ in instances(cfg)}
    for inst in found:
        if inst.get('ClientToken') not in tokens:
            raise RuntimeError(f"refusing instance {inst.get('InstanceId')}: tagged for this run but launched with "
                               'another client token')
    return found


def launch_one(cfg, run_id, role, worker, spec, ud_path):
    """One RunInstances call; on an ambiguous response, reconcile by client token (never relaunch)."""
    args = run_instances_args(cfg, run_id, role, worker, spec, ud_path)
    res = awsj(cfg, args, check=False, timeout=180)
    if isinstance(res, dict) and len(res.get('Instances', [])) == 1:
        return res['Instances'][0]
    token = client_token(run_id, role, worker)
    for _ in range(8):
        time.sleep(5)
        found = [i for i in describe_run(cfg, run_id) if i.get('ClientToken') == token]
        if len(found) == 1:
            return found[0]
    raise RuntimeError(f'launch of {role} {worker} unresolved; do not relaunch; cloud expiry remains armed')


def infra_pin(store, commit):
    return deployment.ensure_code(store, REPO, commit)


def cmd_launch(args, cfg):
    run_id = check_run_id(args.run_id)
    if not cfg['run'].get('launch_enabled'):
        raise ConfigError('FAIL CLOSED: run.launch_enabled is false; an owner must review and enable it in a copy')
    if args.authorized_run_id != run_id:
        raise ConfigError('FAIL CLOSED: --authorized-run-id must equal --run-id')
    if args.skip_aws:
        raise ConfigError('no --skip-aws during launch')
    record, plans = preflight(args, cfg)
    led = ledger(run_id)
    led.mkdir(parents=True, exist_ok=True)
    expiry = read_json(led / 'expiry.json') if (led / 'expiry.json').exists() else None
    if not expiry:
        raise ConfigError('no run-scoped expiry function: run expiry-setup (approved) first')
    verify_expiry(cfg, expiry)
    (led / 'launch-intent').touch(exist_ok=False)
    store = open_store(record['store'])
    if store.list(''):
        raise ConfigError(f"{record['store']} is not empty; use a new run id")
    if not store.put('reserved', p.utc_iso().encode(), create_only=True):
        raise ConfigError('run prefix reserved by someone else')
    launch_epoch = time.time()
    dl = deadlines(cfg, launch_epoch)
    pricing = {'workers': {w['id']: {'usd_per_hour': w['hourly_price_usd'], 'instance_type': w['instance_type']}
                           for w in cfg['workers']},
               'coordinator': {'usd_per_hour': cfg['coordinator']['hourly_price_usd'],
                               'instance_type': cfg['coordinator']['instance_type']},
               'volume': cfg['volume'], 'public_ipv4_usd_per_hour': cfg['public_ipv4_usd_per_hour'],
               'source': cfg.get('price_source'), 'purchase_option': cfg['run'].get('purchase_option', 'on-demand')}
    deployment.create(store, run_id=run_id, settings=cfg.get('deployment'), deadline_epoch=dl['deadline_epoch'],
                      pricing=pricing, workers=[{'id': w['id'], 'instance_type': w['instance_type']}
                                                for w in cfg['workers']],
                      extra={'authorization': {'max_cost_usd': cfg['run']['max_cost_usd'],
                                               'estimate': record['estimate'], 'deadlines': dl,
                                               'note': 'fixed at launch; submissions cannot change it'},
                             'infra_commit': record['infra_commit'], 'config_sha256': record['config_sha256']})
    for plan in plans:
        entry = deployment.submit(store, plan['_bytes'], repo=REPO, note=f"launch: {plan['submission']}")
        print(f"queued {plan['submission']} as #{entry['seq']} (plan {entry['plan_sha256'][:12]}, {plan['jobs']} jobs)")
    infra = infra_pin(store, record['infra_commit'])
    record.update(deadlines=dl, infra=infra, expiry=expiry, launch_started_at=p.utc_iso(launch_epoch))
    write_json(led / 'launch.json', record)
    schedules = []
    for role, worker, _ in instances(cfg):
        schedules.append(arm_schedule(cfg, run_id, role, worker, expiry, dl['cloud_expiry_epoch']))
    record['schedules'] = schedules
    write_json(led / 'launch.json', record)
    launched = []
    for role, worker, spec in instances(cfg):
        if time.time() + 180 >= dl['deadline_epoch']:
            raise RuntimeError('not enough time left for a safe launch')
        ud = user_data(cfg, run_id, role, worker, infra, dl, led / f'user-data-{role}{"-" + worker if worker else ""}.sh')
        inst = launch_one(cfg, run_id, role, worker, spec, ud)
        launched.append({'role': role, 'worker_id': worker or None, 'instance_id': inst['InstanceId'],
                         'instance_type': inst.get('InstanceType'), 'launch_time': str(inst.get('LaunchTime')),
                         'client_token': client_token(run_id, role, worker)})
        record['instances_launched'] = launched
        write_json(led / 'launch.json', record)
        print(f"launched {role} {worker} {inst['InstanceId']}")
    store.put_json('deployment/launch.json', {k: v for k, v in record.items() if k not in ('caller',)})
    print(f"Detached. The deployment runs without this machine until {p.utc_iso(dl['deadline_epoch'])}; "
          f"cloud expiry at {p.utc_iso(dl['cloud_expiry_epoch'])}.\n"
          f"Status:  python -m scheduler.aws --config {args.config} --run-id {run_id} status\n"
          f"Collect: python -m scheduler.aws --config {args.config} --run-id {run_id} collect")
    return 0


def cmd_dry_run(args, cfg):
    run_id = check_run_id(args.run_id)
    record, plans = preflight(args, cfg)
    led = ledger(run_id)
    dl = deadlines(cfg, time.time())
    infra = {'key': p.code_key(record['infra_commit']), 'sha256': '0' * 64, 'commit': record['infra_commit']}
    results = []
    for role, worker, spec in instances(cfg):
        ud = user_data(cfg, run_id, role, worker, infra, dl, led / f'dry-run-user-data-{role}{worker}.sh')
        res = awsj(cfg, run_instances_args(cfg, run_id, role, worker, spec, ud, dry_run=True), check=False)
        text = res.stderr if not isinstance(res, dict) else json.dumps(res)
        ok = 'DryRunOperation' in text
        results.append({'role': role, 'worker_id': worker or None, 'instance_type': spec['instance_type'],
                        'dry_run_ok': ok, 'detail': text.strip()[-300:]})
        if not ok:
            raise RuntimeError(f'dry run failed for {role} {worker}: {text.strip()[-500:]}')
    names = expiry_names(run_id)
    record.update(dry_run=results, expiry_plan={
        'creates': [f"IAM role {names['exec_role']} (terminate only instances tagged Project="
                    f"{cfg['run']['project_tag']}, RunId={run_id}, Role coordinator|worker)",
                    f"IAM role {names['scheduler_role']} (invoke only the published version of {names['function']})",
                    f"Lambda {names['function']} (scripts/ec2/deadline_lambda.py, reviewed CodeSha256)"],
        'schedules': [client_token(run_id, r, w) for r, w, _ in instances(cfg)],
        'modifies_existing': 'nothing'}, deadlines_if_launched_now={k: p.utc_iso(v) for k, v in dl.items()})
    write_json(led / 'dry-run.json', {k: v for k, v in record.items() if k != 'caller'})
    print(json.dumps({k: record[k] for k in ('run_id', 'estimate', 'plans', 'dry_run', 'expiry_plan')}, indent=1))
    print(f'DRY RUN OK: no instance, role, function or schedule was created (ledger {led})')
    return 0


def cmd_submit(args, cfg):
    run_id = check_run_id(args.run_id)
    store = open_store(store_uri(cfg, run_id))
    dep = deployment.load(store)
    if store.exists(p.TERMINAL) or store.exists(p.STOP):
        raise ConfigError('the deployment has finished; launch a new run')
    plan = plan_mod.build(REPO / args.submission, python=args.python, resume_from=args.resume_from or ())
    left = dep['deadline_epoch'] - time.time()
    longest = max(j['limits']['runtime_seconds'] for j in plan['jobs'])
    if longest + dep['settings']['attempt_allowance_seconds'] > left:
        print(f'warning: {left / 60:.0f} min remain before the fixed deadline; jobs that cannot finish are recorded '
              'as not_run_deadline (the deadline is never extended)', file=sys.stderr)
    entry = deployment.submit(store, p.dumps(plan), repo=REPO, note=args.note)
    print(json.dumps(entry, indent=1))
    return 0


def cmd_status(args, cfg):
    run_id = check_run_id(args.run_id)
    store = open_store(store_uri(cfg, run_id))
    out = {'run_id': run_id, 'store': store.uri}
    try:
        out['instances'] = [{'id': i['InstanceId'], 'state': i['State']['Name'], 'type': i.get('InstanceType'),
                             'role': next((t['Value'] for t in i.get('Tags', []) if t['Key'] == 'Role'), None),
                             'launch_time': i.get('LaunchTime'), 'reason': i.get('StateTransitionReason')}
                            for i in describe_run(cfg, run_id)]
    except RuntimeError as exc:
        out['instances'] = f'unavailable: {exc}'
    state = store.get_json(p.STATE) or {}
    jobs = state.get('jobs') or {}
    counts = {}
    for value in jobs.values():
        counts[value] = counts.get(value, 0) + 1
    out.update(heartbeat=store.get_json(p.HEARTBEAT), job_counts=counts, workers=state.get('workers'),
               terminal=store.get_json(p.TERMINAL), cancel=store.get_json(p.CANCEL))
    print(json.dumps(out, indent=1, default=str))
    return 0


def cmd_cancel(args, cfg):
    store = open_store(store_uri(cfg, check_run_id(args.run_id)))
    created = store.put_json(p.CANCEL, {'at': p.utc_iso(), 'reason': args.reason}, create_only=True)
    print('cancel requested: running jobs finish, nothing new starts, then the cluster terminates' if created
          else 'cancel was already requested')
    return 0


def cleanup_check(cfg, run_id):
    led = ledger(run_id)
    launch = read_json(led / 'launch.json') if (led / 'launch.json').exists() else {}
    inst = describe_run(cfg, run_id)
    volumes = awsj(cfg, ['ec2', 'describe-volumes', '--filters', f'Name=tag:RunId,Values={run_id}'])['Volumes']
    schedules = []
    for s in launch.get('schedules', []):
        res = awsj(cfg, ['scheduler', 'get-schedule', '--name', s['name']], check=False)
        schedules.append({'name': s['name'], 'present': isinstance(res, dict)})
    return {'instances': {i['InstanceId']: i['State']['Name'] for i in inst},
            'all_terminated': all(i['State']['Name'] == 'terminated' for i in inst),
            'volumes': [v['VolumeId'] for v in volumes], 'schedules': schedules, 'checked_at': p.utc_iso()}


def cmd_collect(args, cfg):
    from scheduler.__main__ import collect
    run_id = check_run_id(args.run_id)
    out = ledger(run_id) / f"collected-{time.strftime('%Y%m%dT%H%M%S')}"
    report = collect(open_store(store_uri(cfg, run_id)), out, full=args.full)
    if not args.skip_aws:
        report['cleanup_check'] = cleanup_check(cfg, run_id)
        write_json(out / 'cleanup-check.json', report['cleanup_check'])
    print(json.dumps({k: report.get(k) for k in ('ok', 'problems', 'plans', 'cleanup_check')}, indent=1, default=str))
    print(f'collected into {out}')
    return 0 if report['ok'] else 1


def cmd_cleanup(args, cfg):
    """Terminate only this run's instances (exact tags + client tokens), confirm volumes are gone, delete this run's
    schedules by exact name and, with --expiry-teardown, the run-scoped function and roles."""
    run_id = check_run_id(args.run_id)
    live = [i for i in describe_run(cfg, run_id, 'pending,running,stopping,stopped')]
    if live:
        ids = [i['InstanceId'] for i in live]
        print(f'terminating {ids}')
        awsj(cfg, ['ec2', 'terminate-instances', '--instance-ids', *ids])
    limit = time.time() + args.wait_timeout
    while time.time() < limit:
        check = cleanup_check(cfg, run_id)
        if check['all_terminated'] and not check['volumes']:
            break
        time.sleep(10)
    else:
        raise RuntimeError(f'termination or volume deletion not confirmed: {check}')
    for sched in check['schedules']:
        if sched['present']:
            awsj(cfg, ['scheduler', 'delete-schedule', '--name', sched['name']], check=False)
    if args.expiry_teardown:
        names = expiry_names(run_id)
        prof = ['--profile', cfg['_profile']] if cfg.get('_profile') else []
        awsj(cfg, ['lambda', 'delete-function', '--function-name', names['function']], check=False)
        for role, policies in ((names['exec_role'], ['expire-only-this-run']),
                               (names['scheduler_role'], ['invoke-this-run-expiry'])):
            for policy in policies:
                run([aws_cli(), *prof, 'iam', 'delete-role-policy', '--role-name', role, '--policy-name', policy])
            run([aws_cli(), *prof, 'iam', 'delete-role', '--role-name', role])
    final = cleanup_check(cfg, run_id)
    write_json(ledger(run_id) / 'cleanup.json', final)
    print(json.dumps(final, indent=1))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m scheduler.aws', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-id')
    parser.add_argument('--profile', default=os.environ.get('AWS_PROFILE'))
    parser.add_argument('--python', help='interpreter with the pipeline dependencies, for plan export')
    parser.add_argument('--skip-aws', action='store_true')
    parser.add_argument('--resume-from', action='append',
                        help='earlier run (s3://.../<run id>): its verified jobs are imported, not re-executed')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('estimate')
    sub.add_parser('preflight')
    sub.add_parser('dry-run')
    for name in ('expiry-setup', 'launch'):
        s = sub.add_parser(name)
        s.add_argument('--authorized-run-id', required=True)
    s = sub.add_parser('submit')
    s.add_argument('submission'), s.add_argument('--note')
    sub.add_parser('status')
    s = sub.add_parser('cancel')
    s.add_argument('--reason', default='operator request')
    s = sub.add_parser('collect')
    s.add_argument('--full', action='store_true')
    s = sub.add_parser('cleanup')
    s.add_argument('--wait-timeout', type=float, default=600), s.add_argument('--expiry-teardown', action='store_true')
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        cfg['_profile'] = args.profile
        cfg['_resume_from'] = args.resume_from or []
        if args.command == 'estimate':
            print(json.dumps(estimate(cfg), indent=1))
            return 0
        if args.command == 'preflight':
            record, _ = preflight(args, cfg)
            write_json(ledger(record['run_id']) / 'preflight.json', {k: v for k, v in record.items() if k != 'caller'})
            print(json.dumps({k: v for k, v in record.items() if k != 'caller'}, indent=1, default=str))
            return 0
        handlers = {'dry-run': cmd_dry_run, 'expiry-setup': expiry_setup, 'launch': cmd_launch, 'submit': cmd_submit,
                    'status': cmd_status, 'cancel': cmd_cancel, 'collect': cmd_collect, 'cleanup': cmd_cleanup}
        return handlers[args.command](args, cfg)
    except (ConfigError, RuntimeError, plan_mod.PlanError, deployment.DeploymentError, envs.EnvError) as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
