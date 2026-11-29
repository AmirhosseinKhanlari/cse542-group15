"""Store layout, record schemas and shared helpers of the coordinator/worker protocol (version 1).

A *deployment* (one coordinator, one or more workers) owns one store prefix (``s3://<bucket>/<prefix>/<run_id>/`` in
AWS). *Submissions* are queued into it while it runs: each names a hash-pinned plan and the code bundle of the
pipeline commit that plan pins, so new matrices or newer pipeline versions need no redeployment. Records that decide
state are written once (create-only); only heartbeats and ``control/state.json`` are overwritten.

    deployment/settings.json                liveness/timing settings, deadline, pricing (create-only, launcher)
    deployment/...                          launcher records (instances, schedules) for humans
    queue/<seq>.json                        submission: plan SHA-256 + code bundle pin (create-only, seq from 1)
    plans/<sha256>.json                     plan bytes; the name is their SHA-256
    code/<commit>.tar.gz                    shallow snapshot of a pinned pipeline commit
    control/heartbeat.json                  coordinator liveness (overwritten)
    control/state.json                      coordinator summary for humans (overwritten; never read for decisions)
    control/incarnations/<n>.json           one record per coordinator start (resume evidence)
    control/stop.json                       coordinator: deployment finished, workers may exit
    control/cancel.json                     operator: stop assigning, finalize what exists
    workers/<w>/hello.json                  worker registration (host, CPU topology, software)
    workers/<w>/heartbeat.json              worker liveness and current job (overwritten)
    workers/<w>/inbox/<seq>.json            coordinator -> worker assignment (create-only, seq from 1)
    workers/<w>/bye.json                    worker exit acknowledgement
    attempts/<job>/<k>/files/...            raw evidence of one attempt (bench cell directory, logs)
    attempts/<job>/<k>/SHA256SUMS           checksums of every file under files/
    reports/<job>/<k>.json                  worker report, written last (create-only)
    verdicts/<job>/<k>.json                 coordinator verification verdict (create-only)
    imports/<job>.json                      verified result imported from an earlier run (create-only)
    output/plans/<sha256>/...               per-plan aggregate, job table, summary, SHA256SUMS, terminal.json (last)
    output/terminal.json                    deployment terminal manifest, written last (create-only)
    logs/...                                coordinator, worker and bootstrap logs

Job ids contain the pinned commit, so a job that appears in two plans of a deployment (or of an earlier run listed
in ``resume_from``) runs once and its verified result is shared.
"""
import datetime
import hashlib
import json
import time

PROTOCOL = 'cse542.runner/1'
PLAN_SCHEMA = 'cse542.runner.plan/1'
PIPELINE_CONTRACT = 'pipeline.bench/1'

DEPLOYMENT = 'deployment/settings.json'
QUEUE = 'queue/'
HEARTBEAT = 'control/heartbeat.json'
STATE = 'control/state.json'
STOP = 'control/stop.json'
CANCEL = 'control/cancel.json'
INCARNATIONS = 'control/incarnations/'
TERMINAL = 'output/terminal.json'
SUMS = 'SHA256SUMS'

# Attempt outcomes (worker report `status` and coordinator verdict).
COMPLETE = 'complete'                # bench reports complete + verified (worker); coordinator turns it into VERIFIED
VERIFIED = 'verified'
FAILED = 'failed'                    # the pipeline recorded a failed cell
REFUSED = 'refused'                  # the pipeline refused the cell (planned arm, unmet pre-registration condition, ...)
OOM = 'oom'                          # the job's memory limit killed a process
TIMEOUT = 'timeout'                  # the job's runtime limit expired
CRASHED = 'crashed'                  # the bench process exited without a run record
INFRASTRUCTURE = 'infrastructure'    # staging, hydration, upload or worker restart; not the experiment
CORRUPT = 'corrupt'                  # coordinator: evidence missing or checksum mismatch
LOST = 'lost'                        # coordinator: no report before the attempt deadline / worker stale
OUTCOMES = (VERIFIED, FAILED, REFUSED, OOM, TIMEOUT, CRASHED, INFRASTRUCTURE, CORRUPT, LOST)
DEFAULT_RETRY_ON = (LOST, INFRASTRUCTURE, CORRUPT)   # never OOM / TIMEOUT / FAILED by default

# Job states derived by the coordinator.
PENDING, RUNNING, NOT_RUN, IMPORTED = 'pending', 'running', 'not_run', 'imported'


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def dumps(obj):
    return (json.dumps(obj, sort_keys=True, indent=1, allow_nan=False) + '\n').encode()


def loads(data):
    return json.loads(data.decode() if isinstance(data, bytes) else data)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def utc_iso(epoch=None):
    epoch = time.time() if epoch is None else epoch
    return datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


def job_id(cell_id, identity):
    """``<cell id>.<10 hex>``: the hash covers everything experimentally meaningful about the job (see
    ``scheduler.plan.identity``): resolved configuration, pinned code, environment, input pins, resource budget,
    node count, label and command. Attempts (retries) are not part of it; intentional repetitions are (the
    pipeline's ``run.repeat`` changes the cell id, a command job's ``repeat`` changes its id)."""
    return f'{cell_id}.{sha256_bytes(canonical(identity))[:10]}'


def plan_key(sha256):
    return f'plans/{sha256}.json'


def code_key(commit):
    return f'code/{commit}.tar.gz'


def queue_key(seq):
    return f'queue/{seq:06d}.json'


def plan_output(sha256):
    return f'output/plans/{sha256}/'


def inbox_key(worker, seq):
    return f'workers/{worker}/inbox/{seq:06d}.json'


def attempt_prefix(job, attempt):
    return f'attempts/{job}/{attempt}/'


def report_key(job, attempt):
    return f'reports/{job}/{attempt}.json'


def verdict_key(job, attempt):
    return f'verdicts/{job}/{attempt}.json'


def import_key(job):
    return f'imports/{job}.json'


def parse_sums(text):
    """{relative path: sha256} from a SHA256SUMS file (two-space separator, as written by `write_sums`)."""
    out = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        digest, sep, name = line.partition('  ')
        if not sep or len(digest) != 64 or not name or name.startswith('/') or '..' in name.split('/'):
            raise ValueError(f'malformed SHA256SUMS line: {line!r}')
        out[name] = digest
    return out


def format_sums(entries):
    return ''.join(f'{digest}  {name}\n' for name, digest in sorted(entries.items())).encode()


def safe_relative(name):
    parts = name.split('/')
    if not name or name.startswith('/') or any(p in ('', '.', '..') for p in parts):
        raise ValueError(f'unsafe relative path {name!r}')
    return name
