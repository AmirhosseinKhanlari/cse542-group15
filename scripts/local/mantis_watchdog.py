#!/usr/bin/env python3
"""Controller-side, absolute-deadline termination watchdog for one Mantis EC2 run.

The launcher starts this process in a new session before ``run-instances``. It survives the launcher, waits
until the absolute deadline, re-reads the instance tags from EC2, and terminates only instances tagged for the
same run. A guest-side absolute timer is a second, independent backstop; this controller-side watchdog is
supplementary to the AWS-hosted expiry schedule; it requires an online controller.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def _utc(epoch: float) -> str:
    return datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc).replace(microsecond=0).isoformat()


def _aws(args: list[str], region: str, profile: str | None, timeout: float = 60) -> subprocess.CompletedProcess:
    command = [os.environ.get('MANTIS_AWS_CLI', 'aws')]
    if profile:
        command += ['--profile', profile]
    if region:
        command += ['--region', region]
    command += args
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout)


def _instances(run_id: str, region: str, profile: str | None, states: str) -> list[dict]:
    result = _aws([
        'ec2', 'describe-instances',
        '--filters', f'Name=tag:RunId,Values={run_id}', f'Name=instance-state-name,Values={states}',
        'Name=client-token,Values=mantis-' + hashlib.sha256(run_id.encode()).hexdigest()[:32],
        '--output', 'json',
    ], region, profile)
    if result.returncode:
        raise RuntimeError(f'describe-instances failed: {result.stderr.strip()}')
    payload = json.loads(result.stdout or '{}')
    return [instance for reservation in payload.get('Reservations', [])
            for instance in reservation.get('Instances', [])]


def _tags(instance: dict) -> dict[str, str]:
    return {tag.get('Key'): tag.get('Value') for tag in instance.get('Tags', [])}


def _validate(instances: list[dict], run_id: str, project_tag: str, instance_id: str | None) -> list[str]:
    ids = []
    for instance in instances:
        tags = _tags(instance)
        if tags.get('RunId') != run_id or tags.get('Project') != project_tag:
            raise RuntimeError(f'refusing untagged instance {instance.get("InstanceId")}: {tags}')
        if instance_id and instance.get('InstanceId') != instance_id:
            raise RuntimeError(f'refusing instance {instance.get("InstanceId")} != requested {instance_id}')
        ids.append(instance['InstanceId'])
    return ids


def _terminate(ids: list[str], region: str, profile: str | None) -> None:
    if not ids:
        return
    result = _aws(['ec2', 'terminate-instances', '--instance-ids', *ids, '--output', 'json'], region, profile)
    if result.returncode:
        raise RuntimeError(f'terminate-instances failed: {result.stderr.strip()}')


def _wait_terminated(ids: list[str], region: str, profile: str | None, timeout: float) -> None:
    deadline = time.time() + timeout
    states: dict[str, str] = {}
    while ids and time.time() < deadline:
        result = _aws(['ec2', 'describe-instances', '--instance-ids', *ids,
                       '--query', 'Reservations[].Instances[].[InstanceId,State.Name]',
                       '--output', 'json'], region, profile)
        if result.returncode == 0:
            states = dict(json.loads(result.stdout or '[]'))
            if all(states.get(instance) == 'terminated' for instance in ids):
                return
        time.sleep(10)
    remaining = [instance for instance in ids if states.get(instance) != 'terminated']
    raise RuntimeError(f'instances not terminated before watchdog timeout: {remaining}')


def run(args) -> dict:
    log = Path(args.log) if args.log else None
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.touch(mode=0o600, exist_ok=True)

    def emit(message: str) -> None:
        line = f'{_utc(time.time())} {message}'
        print(line, flush=True)
        if log:
            with log.open('a') as handle:
                handle.write(line + '\n')

    record = {
        'run_id': args.run_id,
        'deadline_epoch': args.deadline_epoch,
        'deadline_utc': _utc(args.deadline_epoch),
        'started_at_utc': _utc(time.time()),
        'instance_id': args.instance_id,
        'dry_run': args.dry_run,
    }
    emit(f'watchdog armed for {args.run_id} until {record["deadline_utc"]}')
    while True:
        if args.cancel_file and Path(args.cancel_file).exists():
            record.update({'action': 'cancelled', 'finished_at_utc': _utc(time.time())})
            emit('watchdog cancelled by launcher')
            return record
        now = time.time()
        if now >= args.deadline_epoch:
            break
        time.sleep(min(args.poll_seconds, max(0.1, args.deadline_epoch - now)))
    try:
        instances = _instances(args.run_id, args.region, args.profile,
                               'pending,running,stopping,stopped')
        ids = _validate(instances, args.run_id, args.project_tag, args.instance_id)
        record['instance_ids'] = ids
        if not ids:
            record.update({'action': 'nothing-to-do', 'finished_at_utc': _utc(time.time())})
            emit('deadline reached; no live instances tagged for this run')
            return record
        if args.dry_run:
            record.update({'action': 'would-terminate', 'finished_at_utc': _utc(time.time())})
            emit(f'dry run: would terminate {ids}')
            return record
        _terminate(ids, args.region, args.profile)
        emit(f'terminated {ids}; waiting for the terminated state')
        _wait_terminated(ids, args.region, args.profile, args.wait_timeout)
        record.update({'action': 'terminated', 'finished_at_utc': _utc(time.time())})
        emit('all watched instances are terminated')
        return record
    except Exception as error:
        record.update({'action': 'error', 'error': f'{type(error).__name__}: {error}',
                       'finished_at_utc': _utc(time.time())})
        emit(f'ERROR: {error}')
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--deadline-epoch', type=float, required=True)
    parser.add_argument('--region', required=True)
    parser.add_argument('--profile')
    parser.add_argument('--project-tag', required=True)
    parser.add_argument('--instance-id')
    parser.add_argument('--log')
    parser.add_argument('--cancel-file')
    parser.add_argument('--poll-seconds', type=float, default=30.0)
    parser.add_argument('--wait-timeout', type=float, default=600.0)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--result', help='write the watchdog record here')
    args = parser.parse_args()
    record = run(args)
    if args.result:
        Path(args.result).parent.mkdir(parents=True, exist_ok=True)
        Path(args.result).write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
        os.chmod(args.result, 0o600)
    return 1 if record.get('action') == 'error' else 0


if __name__ == '__main__':
    sys.exit(main())
