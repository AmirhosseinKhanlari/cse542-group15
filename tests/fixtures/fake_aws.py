#!/usr/bin/env python3
"""A stateful stand-in for the AWS CLI used by tests/test_scheduler_aws.py (EC2, IAM, Lambda, Scheduler, STS).
State and a call log live in $FAKE_AWS_STATE (JSON). Never contacts AWS."""
import base64
import hashlib
import json
import os
import sys

state_path = os.environ['FAKE_AWS_STATE']
state = json.load(open(state_path)) if os.path.exists(state_path) else {
    'instances': [], 'roles': {}, 'functions': {}, 'schedules': {}, 'calls': [], 'volumes': []}
argv = sys.argv[1:]
while argv and argv[0] in ('--profile', '--region', '--output'):
    argv = argv[2:]
argv = [a for i, a in enumerate(argv) if not (a == '--output' or (i and argv[i - 1] == '--output'))]
state['calls'].append(argv[:2])


def opt(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def done(obj=None, code=0, err=''):
    json.dump(state, open(state_path, 'w'))
    if obj is not None:
        print(json.dumps(obj))
    if err:
        print(err, file=sys.stderr)
    sys.exit(code)


svc, op = argv[0], argv[1]
if (svc, op) == ('sts', 'get-caller-identity'):
    done({'Account': '123456789012', 'Arn': 'arn:aws:iam::123456789012:user/test'})
if svc == 'ec2':
    if op == 'describe-images':
        done({'Images': [{'ImageId': opt('--image-ids'), 'Architecture': 'x86_64', 'Name': 'ubuntu-noble'}]})
    if op == 'describe-subnets':
        done({'Subnets': [{'AvailabilityZone': 'us-east-2a'}]})
    if op == 'describe-instance-type-offerings':
        types = [f.split('Values=', 1)[1] for f in argv if f.startswith('Name=instance-type')][0].split(',')
        done({'InstanceTypeOfferings': [{'InstanceType': t} for t in types]})
    if op == 'describe-security-groups':
        done({'SecurityGroups': [{'GroupId': opt('--group-ids')}]})
    if op == 'run-instances':
        if '--dry-run' in argv:
            done(code=254, err='An error occurred (DryRunOperation) when calling the RunInstances operation')
        tags = json.loads(opt('--tag-specifications'))[0]['Tags']
        inst = {'InstanceId': f"i-{len(state['instances']):04d}", 'InstanceType': opt('--instance-type'),
                'ClientToken': opt('--client-token'), 'State': {'Name': 'running'}, 'Tags': tags,
                'LaunchTime': '2026-11-29T00:00:00Z', 'UserData': open(opt('--user-data')[7:]).read(),
                'CallIndex': len(state['calls']),
                'Args': argv}
        state['instances'].append(inst)
        state['volumes'].append({'VolumeId': f"vol-{inst['InstanceId']}", 'Tags': tags, 'Instance': inst['InstanceId']})
        done({'Instances': [{k: v for k, v in inst.items() if k not in ('UserData', 'Args', 'CallIndex')}]})
    if op == 'describe-instances':
        filters = dict(f.split(',', 1) for f in argv if f.startswith('Name='))
        run_id = filters.get('Name=tag:RunId', 'Values=').split('=', 1)[1]
        states = filters.get('Name=instance-state-name', 'Values=' + 'running,terminated').split('=', 1)[1].split(',')
        out = [i for i in state['instances'] if {'Key': 'RunId', 'Value': run_id} in i['Tags']
               and i['State']['Name'] in states]
        done({'Reservations': [{'Instances': [{k: v for k, v in i.items() if k not in ('UserData', 'Args', 'CallIndex')}
                                               for i in out]}] if out else []})
    if op == 'terminate-instances':
        ids = argv[argv.index('--instance-ids') + 1:]
        for i in state['instances']:
            if i['InstanceId'] in ids:
                i['State']['Name'] = 'terminated'
        state['volumes'] = [v for v in state['volumes'] if v['Instance'] not in ids]
        done({'TerminatingInstances': [{'InstanceId': x} for x in ids]})
    if op == 'describe-volumes':
        run_id = [f for f in argv if f.startswith('Name=tag:RunId')][0].split('Values=')[1]
        done({'Volumes': [v for v in state['volumes'] if {'Key': 'RunId', 'Value': run_id} in v['Tags']]})
if svc == 'iam':
    if op == 'get-instance-profile':
        done({'InstanceProfile': {}})
    if op == 'create-role':
        state['roles'][opt('--role-name')] = {'trust': opt('--assume-role-policy-document'), 'policies': {}}
        done({})
    if op == 'put-role-policy':
        state['roles'][opt('--role-name')]['policies'][opt('--policy-name')] = opt('--policy-document')
        done({})
    if op == 'delete-role-policy':
        state['roles'][opt('--role-name')]['policies'].pop(opt('--policy-name'), None)
        done({})
    if op == 'delete-role':
        state['roles'].pop(opt('--role-name'), None)
        done({})
if svc == 'lambda':
    if op == 'create-function':
        data = open(opt('--zip-file')[8:], 'rb').read()
        state['functions'][opt('--function-name')] = {
            'CodeSha256': base64.b64encode(hashlib.sha256(data).digest()).decode(), 'Handler': opt('--handler'),
            'State': 'Active', 'Role': opt('--role'), 'versions': 0}
        done({})
    if op == 'wait':
        done({})
    if op == 'publish-version':
        fn = state['functions'][opt('--function-name')]
        fn['versions'] += 1
        done({'Version': str(fn['versions'])})
    if op == 'get-function-configuration':
        name = opt('--function-name').split(':')[6] if opt('--function-name').startswith('arn:') else opt('--function-name')
        fn = state['functions'].get(name)
        done({k: fn[k] for k in ('CodeSha256', 'Handler', 'State')} if fn else None, 0 if fn else 254)
    if op == 'delete-function':
        state['functions'].pop(opt('--function-name'), None)
        done({})
if svc == 'scheduler':
    if op == 'create-schedule':
        state['schedules'][opt('--name')] = {'Arn': 'arn:sched/' + opt('--name'), 'State': 'ENABLED',
                                            'ScheduleExpression': opt('--schedule-expression'),
                                            'Target': json.loads(opt('--target')), 'CallIndex': len(state['calls'])}
        done({'ScheduleArn': 'arn:sched/' + opt('--name')})
    if op == 'get-schedule':
        s = state['schedules'].get(opt('--name'))
        done({k: v for k, v in s.items() if k != 'CallIndex'} if s else None, 0 if s else 254,
             '' if s else 'ResourceNotFoundException')
    if op == 'delete-schedule':
        state['schedules'].pop(opt('--name'), None)
        done({})
done(code=2, err=f'fake aws: unsupported {argv[:2]}')
