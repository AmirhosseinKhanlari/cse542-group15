"""Collect one final-evaluation deployment for offline analysis: every job's final attempt, hash-verified.

`scheduler collect --full` verifies terminal manifests but downloads verified attempts only. This collector also fetches
OOM, refused, failed and infrastructure attempts, so negative outcomes stay analysable. Every file is checked against
its attempt's SHA256SUMS, and that SHA256SUMS against the verdict's `manifest_sha256`. External-budget cells get the
envelope re-verification of `experiments.reverify_budget`.

Layout under OUT/<run id>/:
  plans/<sha>.json, plan-terminals/<sha>.json   plan bytes and per-plan terminal job tables (when finished)
  launch.json                                    instances and deadlines (copied from results/aws-runner/<run id>/)
  attempts/<job id>/<attempt>/...                attempt files + verdict.json
  collection.json                                one record per job: verdict, outcome, files, sha256, S3 prefix

    python -m experiments.final_collect RUN_ID [RUN_ID ...] --out results/final-evaluation/collected
Re-running skips attempts whose files already verify (incremental).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

from experiments.reverify_budget import reverify

BUCKET_PREFIX = 's3://cse542-g15/results/pipeline_runner'


def _final_verdicts(store):
    latest = {}
    for key in store.list('verdicts/'):
        job_id, attempt = key.split('/')[-2], int(key.split('/')[-1].split('.')[0])
        if attempt > latest.get(job_id, (0, None))[0]:
            latest[job_id] = (attempt, key)
    return latest


def _verified_locally(root, sums_text, p):
    names = p.parse_sums(sums_text)
    return all((root / n).is_file() and p.sha256_file(root / n) == d for n, d in names.items()), names


def collect_run(run_id, out, store=None, store_prefix=BUCKET_PREFIX):
    from scheduler import protocol as p
    from scheduler.store import open_store
    store = store or open_store(f'{store_prefix}/{run_id}/')
    base = Path(out) / run_id
    (base / 'plans').mkdir(parents=True, exist_ok=True)
    (base / 'plan-terminals').mkdir(parents=True, exist_ok=True)
    jobs, problems = {}, []
    for key in store.list('plans/'):
        if key.endswith('.json'):
            data = store.get(key)
            sha = key.split('/')[-1][:-5]
            if p.sha256_bytes(data) != sha:
                problems.append(f'{key}: plan bytes do not hash to their name')
            (base / 'plans' / f'{sha}.json').write_bytes(data)
            plan = json.loads(data)
            terminal = store.get_json(p.plan_output(sha) + 'terminal.json')
            if terminal is not None:
                (base / 'plan-terminals' / f'{sha}.json').write_text(json.dumps(terminal, indent=1, default=str))
            for job in plan['jobs']:
                jobs[job['job_id']] = {'job': job, 'plan_name': plan['name'], 'plan_sha256': sha,
                                       'plan_status': (terminal or {}).get('jobs', {}).get(job['job_id'], {})}
    launch = Path('results/aws-runner') / run_id / 'launch.json'
    if launch.exists():
        shutil.copyfile(launch, base / 'launch.json')
    deployment_terminal = store.get_json(p.TERMINAL)
    records = {}
    for job_id, (attempt, key) in sorted(_final_verdicts(store).items()):
        verdict = store.get_json(key)
        prefix = p.attempt_prefix(job_id, attempt)
        root = base / 'attempts' / job_id / str(attempt)
        rec = {'verdict': verdict['verdict'], 'attempt': attempt, 'worker_id': verdict.get('worker_id'),
               's3_prefix': f'{store.uri.rstrip("/")}/{prefix}', 'manifest_sha256': verdict.get('manifest_sha256'),
               'reason': verdict.get('reason')}
        sums = store.get(prefix + p.SUMS)
        if sums is None or (verdict.get('manifest_sha256') and p.sha256_bytes(sums) != verdict['manifest_sha256']):
            problems.append(f'{job_id}: attempt SHA256SUMS missing or not the verdict manifest')
            rec['files_verified'] = False
            records[job_id] = rec
            continue
        ok, names = _verified_locally(root, sums.decode(), p)
        if not ok:
            ok = True
            for name, digest in names.items():
                target = root / name
                if not store.get_file(prefix + 'files/' + name, target) or p.sha256_file(target) != digest:
                    problems.append(f'{job_id}: {name} failed verification')
                    ok = False
        root.mkdir(parents=True, exist_ok=True)
        (root / 'SHA256SUMS').write_bytes(sums)
        (root / 'verdict.json').write_text(json.dumps(verdict, indent=1))
        rec.update(files_verified=ok, files=len(names), bytes=sum((root / n).stat().st_size for n in names
                                                                  if (root / n).exists()))
        meta = jobs.get(job_id)
        rec['outcome'] = verdict['verdict']
        if meta and ((meta['job'].get('config') or {}).get('execution') or {}).get('budget_enforcer') == 'external':
            outcome = root / 'logs' / 'job-outcome.json'
            run = root / 'results' / meta['job']['cell_id'] / 'run.json'
            passed, reasons = reverify(meta['job'], verdict, json.loads(outcome.read_text()) if outcome.exists()
                                       else None, json.loads(run.read_text()) if run.exists() else None)
            rec['envelope_verified'] = passed and ok
            rec['envelope_reasons'] = reasons
            if rec['envelope_verified']:
                rec['outcome'] = 'envelope_verified'
        records[job_id] = rec
    for job_id, meta in jobs.items():                       # jobs that never produced a verdict
        if job_id not in records:
            status = meta['plan_status'].get('state') or ('blocked/pending' if deployment_terminal else 'pending')
            records[job_id] = {'verdict': None, 'outcome': status, 'attempt': None}
    for job_id, meta in jobs.items():
        records[job_id].update(plan_name=meta['plan_name'], plan_sha256=meta['plan_sha256'],
                               cell_id=meta['job']['cell_id'], expect=meta['job'].get('expect'),
                               label=meta['job'].get('label'))
    report = {'run_id': run_id, 'store': f'{store.uri.rstrip("/")}/',
              'deployment_terminal': deployment_terminal, 'complete': deployment_terminal is not None,
              'jobs': records, 'problems': problems, 'ok': not problems}
    (base / 'collection.json').write_text(json.dumps(report, indent=1, default=str))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_ids', nargs='+')
    ap.add_argument('--out', default='results/final-evaluation/collected')
    ap.add_argument('--prefix', default=BUCKET_PREFIX, help='store prefix holding the run ids (reproductions: s3://cse542-g15/results/reproducibility/run-00N)')
    a = ap.parse_args(argv)
    bad = 0
    for run_id in a.run_ids:
        r = collect_run(run_id, a.out, store_prefix=a.prefix.rstrip('/'))
        counts = {}
        for rec in r['jobs'].values():
            counts[rec['outcome']] = counts.get(rec['outcome'], 0) + 1
        print(json.dumps({'run_id': run_id, 'complete': r['complete'], 'ok': r['ok'], 'outcomes': counts,
                          'problems': r['problems'][:5]}))
        bad += not r['ok']
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
