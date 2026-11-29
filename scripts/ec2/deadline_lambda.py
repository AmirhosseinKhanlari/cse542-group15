"""Handler for the owner-managed, versioned Lambda targeted by the one-shot AWS Scheduler."""
import time
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo


def deployment_zip():
    """Stable bytes, so preflight can verify AWS Lambda's published CodeSha256."""
    output = BytesIO()
    with ZipFile(output, 'w') as archive:
        entry = ZipInfo('deadline_lambda.py')
        entry.create_system = 3
        archive.writestr(entry, Path(__file__).read_bytes())
    return output.getvalue()


def expire(ec2, event):
    if time.time() < event['deadline']:
        raise ValueError('deadline has not elapsed')
    filters = [{'Name': key, 'Values': [value]} for key, value in (
        ('client-token', event['client_token']), ('tag:Project', event['project']),
        ('tag:RunId', event['run_id']))]
    response = ec2.describe_instances(Filters=filters)
    ids = []
    for reservation in response['Reservations']:
        for instance in reservation['Instances']:
            tags = {tag['Key']: tag['Value'] for tag in instance.get('Tags', [])}
            if (instance.get('ClientToken') != event['client_token'] or tags.get('Project') != event['project']
                    or tags.get('RunId') != event['run_id']):
                raise ValueError('instance does not match approved expiry scope')
            if instance['State']['Name'] not in ('terminated', 'shutting-down'):
                ids.append(instance['InstanceId'])
    if ids:
        ec2.terminate_instances(InstanceIds=ids)
    return ids


def handler(event, context):
    import boto3
    return expire(boto3.client('ec2'), event)


if __name__ == '__main__':
    import sys
    with Path(sys.argv[1]).open('xb') as out:
        out.write(deployment_zip())
