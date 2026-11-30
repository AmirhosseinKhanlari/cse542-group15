"""Offline recovery for the final evaluation: collect non-verified attempts and re-verify budget cells by envelope.

Why: `scheduler collect --full` downloads only verified attempts. The E2b OOM frontier, admission refusals and the
external-budget cells are results too. Under the scheduler's systemd backend, the in-process check
`memory_budget_enforced` (pipeline/bench/runner.py) reads `/sys/fs/cgroup/memory.max`. That path is the host root
cgroup, not the job's, so the check is always false and every completed budget cell is `failed`. The cap itself is
enforced on the job slice, and the scheduler's `job-outcome.json` records it from the slice: `memory.limit`
(memory.max), `swap_limit`, `enforced.memory` (MemoryMax / MemorySwapMax) and exact `memory.peak`.

Rule (`envelope_verified`; it replaces only that one check and never edits run.json):
  verdict failed, external budget, run.json state complete, every other correctness check true;
  slice memory.max == job limit == configured memory_budget_mib (bytes), swap limit 0, MemoryMax/MemorySwapMax=0
  enforced; termination exited, not timed out, no OOM or nested OOM kills, slice peak <= limit.

    python -m experiments.reverify_budget RUN_ID OUT_DIR     # downloads into OUT_DIR, writes reverification.json
"""
import hashlib
import json
import sys
from pathlib import Path

RULE = 'envelope_verified/1'


def reverify(job, verdict, outcome, run):
    """(envelope_verified: bool, reasons: list) for one external-budget job's final attempt."""
    ex = (job.get('config') or {}).get('execution') or {}
    mib = ex.get('memory_budget_mib')
    if ex.get('budget_enforcer') != 'external' or not mib:
        return False, ['not an external-budget cell']
    reasons = []
    if verdict.get('verdict') != 'failed':
        reasons.append(f"verdict is {verdict.get('verdict')}, not failed")
    if not run or (run.get('status') or {}).get('state') != 'complete':
        reasons.append('run.json missing or state not complete')
    checks = ((run or {}).get('correctness') or {}).get('checks') or {}
    bad = sorted(k for k, ok in checks.items() if not ok and k != 'memory_budget_enforced')
    if not checks or bad:
        reasons.append(f'other correctness checks failed: {bad}' if checks else 'no correctness checks')
    limit_bytes = str(mib * 2**20)
    mem = (outcome or {}).get('memory') or {}
    if job.get('limits', {}).get('memory_mib') != mib:
        reasons.append('job memory limit differs from memory_budget_mib')
    if mem.get('limit') != limit_bytes:
        reasons.append(f"slice memory.max {mem.get('limit')} != {limit_bytes}")
    if mem.get('swap_limit') != '0':
        reasons.append(f"swap limit {mem.get('swap_limit')} != 0")
    enforced = ((outcome or {}).get('enforced') or {}).get('memory') or ''
    if f'MemoryMax={mib}M' not in enforced or 'MemorySwapMax=0' not in enforced:
        reasons.append(f'enforcement record does not show MemoryMax={mib}M, MemorySwapMax=0')
    if (outcome or {}).get('termination') != 'exited' or (outcome or {}).get('timed_out'):
        reasons.append('job did not exit normally')
    if (outcome or {}).get('oom_kills') or (outcome or {}).get('nested_oom_kills'):
        reasons.append('OOM kills recorded')
    peak = (outcome or {}).get('peak_memory_bytes')
    if peak is None or peak > mib * 2**20:
        reasons.append('slice peak missing or above the limit')
    return not reasons, reasons


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def collect(store, out):
    """Download and hash-verify every non-verified final attempt; re-verify budget cells. Returns the report."""
    from scheduler import protocol as p
    out = Path(out)
    jobs = {}
    for key in store.list('plans/'):
        if key.endswith('.json'):
            for job in (store.get_json(key) or {}).get('jobs', []):
                jobs[job['job_id']] = job
    latest = {}
    for key in store.list('verdicts/'):
        job_id, attempt = key.split('/')[-2], int(key.split('/')[-1].split('.')[0])
        if attempt > latest.get(job_id, (0, None))[0]:
            latest[job_id] = (attempt, key)
    report = {'rule': RULE, 'store': store.uri, 'jobs': {}, 'problems': []}
    for job_id, (attempt, key) in sorted(latest.items()):
        verdict = store.get_json(key)
        if verdict['verdict'] == p.VERIFIED:
            continue
        prefix = p.attempt_prefix(job_id, attempt)
        sums = store.get(prefix + p.SUMS)
        entry = {'verdict': verdict['verdict'], 'attempt': attempt, 'worker': verdict.get('worker_id'), 'files': 0}
        if sums is None or (verdict.get('manifest_sha256') and _sha(sums) != verdict['manifest_sha256']):
            report['problems'].append(f'{job_id}: attempt SHA256SUMS missing or not the verdict manifest')
            entry['files_verified'] = False
            report['jobs'][job_id] = entry
            continue
        root = out / 'attempts' / job_id / str(attempt)
        ok = True
        for name, digest in p.parse_sums(sums.decode()).items():
            target = root / name
            if not store.get_file(prefix + 'files/' + name, target) or p.sha256_file(target) != digest:
                report['problems'].append(f'{job_id}: {name} failed verification')
                ok = False
            entry['files'] += 1
        (root / 'verdict.json').write_text(json.dumps(verdict, indent=1))
        entry['files_verified'] = ok
        job = jobs.get(job_id)
        if job and ((job.get('config') or {}).get('execution') or {}).get('budget_enforcer') == 'external':
            outcome_path = root / 'logs' / 'job-outcome.json'
            run_path = root / 'results' / job['cell_id'] / 'run.json'
            outcome = json.loads(outcome_path.read_text()) if outcome_path.exists() else None
            run = json.loads(run_path.read_text()) if run_path.exists() else None
            passed, reasons = reverify(job, verdict, outcome, run)
            entry.update(budget_mib=job['config']['execution']['memory_budget_mib'], envelope_verified=passed and ok,
                         reasons=reasons, slice_peak_bytes=(outcome or {}).get('peak_memory_bytes'),
                         oom_kills=(outcome or {}).get('oom_kills'))
        report['jobs'][job_id] = entry
    report['ok'] = not report['problems']
    out.mkdir(parents=True, exist_ok=True)
    (out / 'reverification.json').write_text(json.dumps(report, indent=1))
    return report


def main(argv):
    from scheduler.store import open_store
    run_id, out = argv[1], argv[2]
    report = collect(open_store(f's3://cse542-g15/results/pipeline_runner/{run_id}/'), out)
    counts = {}
    for entry in report['jobs'].values():
        tag = entry['verdict'] + ('+envelope_verified' if entry.get('envelope_verified') else '')
        counts[tag] = counts.get(tag, 0) + 1
    print(json.dumps({'ok': report['ok'], 'counts': counts, 'problems': report['problems'][:10]}, indent=1))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
