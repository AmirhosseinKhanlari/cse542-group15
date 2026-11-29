"""Deployment settings and the submission queue.

A deployment is created once (``deployment/settings.json``, create-only) and then accepts any number of submissions
while it runs (``queue/<seq>.json``). A submission uploads the plan under its own SHA-256 and the code bundle of the
plan's pinned commit (once per commit), then appends a queue entry. The coordinator processes queued plans in
order; with ``idle_shutdown_seconds`` > 0 the deployment waits that long for further submissions after the queue
drains, then shuts down. ``max_runtime_seconds`` / the launcher's deadline bound everything.
"""
import tempfile
import time
from pathlib import Path

from scheduler import envs, protocol as p
from scheduler import plan as plan_mod

SETTINGS = {
    'poll_seconds': 5, 'heartbeat_seconds': 15,
    'worker_stale_seconds': 240,          # no heartbeat change for this long: the worker's open attempt is lost
    'coordinator_lost_seconds': 1200,     # an idle worker exits when the coordinator is silent this long
    'attempt_allowance_seconds': 900,     # environment + staging + upload allowance on top of a job's runtime limit
    'finalize_reserve_seconds': 300,      # no new assignment unless it can finish this long before the deadline
    'stop_wait_seconds': 180,             # coordinator waits this long for worker byes after publishing stop
    'idle_shutdown_seconds': 0,           # after the queue drains, wait this long for new submissions, then stop
    'log_upload_seconds': 60,
    'checkpoint_seconds': 60,             # live (unverified) upload of logs and samples while a job runs
    'sample_seconds': 1.0,                # unused: sampling is per job (plan group `instrumentation`, L0/L1/L2)
    'max_runtime_seconds': 3600,          # deadline when the launcher gives none (local runs)
}


class DeploymentError(RuntimeError):
    pass


def create(store, *, run_id, settings=None, deadline_epoch=None, pricing=None, workers=None, extra=None):
    merged = {**SETTINGS, **(settings or {})}
    unknown = set(merged) - set(SETTINGS)
    if unknown:
        raise DeploymentError(f'unknown deployment settings {sorted(unknown)}')
    record = {'schema': p.PROTOCOL, 'run_id': run_id, 'created_at': p.utc_iso(), 'created_epoch': time.time(),
              'settings': merged, 'deadline_epoch': deadline_epoch, 'pricing': pricing or {},
              'workers': workers or [], **(extra or {})}
    if not store.put_json(p.DEPLOYMENT, record, create_only=True):
        raise DeploymentError(f'{store.uri} already holds a deployment; use a new run id')
    return record


def load(store):
    record = store.get_json(p.DEPLOYMENT)
    if record is None:
        raise DeploymentError(f'no deployment at {store.uri}')
    return record


def deadline(record, first_start_epoch):
    return record.get('deadline_epoch') or first_start_epoch + record['settings']['max_runtime_seconds']


def ensure_code(store, repo, commit):
    """Upload the bundle of `commit` once; return its pin {commit, key, sha256}."""
    key = p.code_key(commit)
    pin_key = f'code/{commit}.sha256'
    existing = store.get(pin_key)
    if existing is not None and store.exists(key):
        return {'commit': commit, 'key': key, 'sha256': existing.decode().strip()}
    with tempfile.TemporaryDirectory(prefix='runner-code-') as tmp:
        path = Path(tmp) / 'repo.tar.gz'
        sha = envs.bundle(repo, commit, path)
        store.put_file(key, path)
        if not store.put(pin_key, (sha + '\n').encode(), create_only=True):
            sha = store.get(pin_key).decode().strip()          # a concurrent submitter won; use its bundle pin
    return {'commit': commit, 'key': key, 'sha256': sha}


def submit(store, plan_bytes, *, repo, note=None):
    plan = plan_mod.load(plan_bytes)
    if plan['pipeline']['dirty']:
        raise DeploymentError('plan was built from a dirty tree; only committed pipeline versions can be submitted')
    load(store)
    sha = p.sha256_bytes(plan_bytes)
    if not store.put(p.plan_key(sha), plan_bytes, create_only=True) and store.get(p.plan_key(sha)) != plan_bytes:
        raise DeploymentError('stored plan bytes differ from their name')
    code = ensure_code(store, repo, plan['pipeline']['commit'])
    seq = len(store.list(p.QUEUE)) + 1
    entry = {'schema': p.PROTOCOL, 'plan_sha256': sha, 'plan_name': plan['name'], 'jobs': len(plan['jobs']),
             'code': code, 'submitted_at': p.utc_iso(), 'note': note}
    while not store.put_json(p.queue_key(seq), {**entry, 'seq': seq}, create_only=True):
        seq += 1
    return {**entry, 'seq': seq}


def queue(store):
    """[(seq, entry, plan)] with every plan checked against its pinned SHA-256."""
    out = []
    for key in store.list(p.QUEUE):
        entry = store.get_json(key)
        data = store.get(p.plan_key(entry['plan_sha256']))
        if data is None:
            raise DeploymentError(f"queue entry {entry['seq']}: plan {entry['plan_sha256']} missing")
        out.append((entry['seq'], entry, plan_mod.load(data, entry['plan_sha256'])))
    return sorted(out, key=lambda item: item[0])
