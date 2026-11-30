"""Audit the complete final matrix against the collection: coverage, outcomes and validity (no AWS access needed).

Inputs: the frozen inventories (`configs/bench/final/inventory.json`, 349 pipeline cells;
`experiments/cesnet-tls22/shared/experiment-inventory.json`, 44 retrieval jobs) and an `experiments.final_collect`
collection. Superseded deployments are ignored for coverage.

Per inventory cell / job: where it ran (deployment, job id), its final outcome and a status:
  ok                      verified, or envelope_verified (budget cell; cap verified from the job slice)
  expected_negative       oom, refused (admission / model budget) or blocked behind a refused dependency
  deferred / not_run      final-aggregation (Free plan), native backends, Spark gangs outside P2-minimal, R7-perf
  MISSING                 scheduled nowhere, or no final verdict in a terminal deployment
  INVALID                 a verified record that fails a validity check below
  UNEXPECTED              failed / infrastructure / lost / corrupt after recovery
Validity checks on metric-bearing cells: files hash-verified; run.json verified (or envelope); flows reconcile with
events; workload id equals that of every other cell on the same spec; E1 strategies and E7 levels reproduce the
identical prediction trace; repeats of an Rk cell give byte-identical familiarity_d1; retrieval arms exact.

    python -m experiments.final_audit --collection results/final-evaluation/collected --out results/final-evaluation/tables
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUPERSEDED = {'final-retrieval-202611300247', 'final-spark-202611300428', 'run003-spark-202611301322'}
DEFERRED = {'e3-aggregation-baselines', 'e3-aggregation-inline', 'e3-aggregation-mergeable', 'e3-aggregation-spark-local'}
OK = {'verified', 'envelope_verified'}
# A job can appear in two deployments when one resumes the other (RESUME_FROM): keep its best final outcome.
OUTCOME_RANK = {'verified': 0, 'envelope_verified': 0, 'oom': 1, 'refused': 1, 'blocked': 1, 'failed': 2,
                'imported': 3, 'not_run_deadline': 4, 'infrastructure': 4, 'lost': 4, 'corrupt': 4, 'pending': 5}


def better(new, old):
    """True if outcome `new` should replace `old` for the same job across deployments."""
    return old is None or OUTCOME_RANK.get(new, 9) < OUTCOME_RANK.get(old, 9)

NEGATIVE = {'oom', 'refused', 'blocked'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(collection):
    jobs = {}
    for col in sorted(Path(collection).glob('*/collection.json')):
        rep = json.loads(col.read_text())
        if rep['run_id'] in SUPERSEDED:
            continue
        plans = {}
        for f in (col.parent / 'plans').glob('*.json'):
            for j in json.loads(f.read_text())['jobs']:
                plans[j['job_id']] = j
        for job_id, rec in rep['jobs'].items():
            if job_id in jobs and not better(rec.get('outcome'), jobs[job_id]['rec'].get('outcome')):
                continue                                    # a resumed deployment's imported / not-run duplicate
            jobs[job_id] = {'run_id': rep['run_id'], 'complete': rep['complete'], 'rec': rec,
                            'plan_job': plans.get(job_id, {}), 'base': col.parent}
    return jobs


def cell_dir(j):
    rec = j['rec']
    if not rec.get('attempt'):
        return None
    return j['base'] / 'attempts' / next(k for k in [j['plan_job'].get('job_id')] if k) / str(rec['attempt'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--collection', default='results/final-evaluation/collected')
    ap.add_argument('--out', default='results/final-evaluation/tables')
    a = ap.parse_args(argv)
    jobs = load(a.collection)
    by_cell = defaultdict(list)
    for job_id, j in jobs.items():
        by_cell[j['rec'].get('cell_id') or job_id.split('.')[0]].append((job_id, j))
    rows, digests, d1s, wl = [], defaultdict(set), defaultdict(set), defaultdict(set)
    inv = json.loads((REPO / 'configs/bench/final/inventory.json').read_text())
    for c in inv['cells']:
        row = {'kind': 'pipeline', 'matrix': c['matrix'], 'cell_id': c['cell_id'], 'arm': c['arm'],
               'axes': json.dumps(c.get('axes'), sort_keys=True), 'inventory_readiness': c['readiness']}
        found = by_cell.get(c['cell_id'], [])
        if not found:
            if c['matrix'] in DEFERRED:
                row.update(status='deferred', detail='final-aggregation deferred (AWS Free plan)')
            elif c['readiness'] == 'blocked_dependency':
                row.update(status='not_run', detail='native retrieval backends blocked by design')
            elif c['matrix'] == 'e3-aggregation-spark-cluster':
                row.update(status='not_run', detail='outside the P2-minimal gang subset')
            else:
                row.update(status='MISSING', detail='scheduled in no deployment')
            rows.append(row)
            continue
        for job_id, j in found:
            rec, problems = j['rec'], []
            r = dict(row, run_id=j['run_id'], job_id=job_id, outcome=rec.get('outcome'), label=rec.get('label'))
            out = rec.get('outcome')
            if out in OK:
                if not rec.get('files_verified'):
                    problems.append('files not hash-verified')
                cd = j['base'] / 'attempts' / job_id / str(rec['attempt']) / 'results' / c['cell_id']
                rj = cd / 'run.json'
                if not rj.exists():
                    problems.append('run.json missing')
                else:
                    run = json.loads(rj.read_text())
                    if out == 'verified' and not run['status'].get('verified'):
                        problems.append('run.json not verified')
                    flows = run.get('flows') or {}
                    if isinstance(flows, dict) and isinstance(flows.get('processed'), int) and \
                            flows['scheduled'] != flows['processed'] + flows['unfinished']:
                        problems.append('flows do not reconcile')
                    spec = run['reproducibility']['config']['workload']['spec']
                    wl[spec].add(run['reproducibility']['workload']['workload_id'])
                    r['workload_spec'] = spec
                    axes = {k: v for k, v in run['cell']['axes'].items() if k != 'arm'}
                    digest = run['correctness']['trace']['prediction_digest']
                    if c['matrix'] == 'e1-ingestion':
                        digests[('e1', spec, run['reproducibility']['config']['model']['seed'])].add(digest)
                    if c['matrix'].startswith('e7-diagnostics') and c['arm'] in ('B0', 'B1'):
                        digests[('e7', c['matrix'], c['arm'])].add(digest)
                    if c['arm'] == 'Rk' and (cd / 'familiarity_d1.npy').exists() and c['matrix'] == 'e4-retrieval':
                        d1s[(c['matrix'], spec, json.dumps({k: v for k, v in axes.items() if k != 'run.repeat'}))].add(
                            sha(cd / 'familiarity_d1.npy'))
                r['status'] = 'INVALID' if problems else 'ok'
            elif out in NEGATIVE:
                r['status'] = 'expected_negative'
            elif out in ('pending', 'running', 'blocked/pending', None) and not j['complete']:
                r['status'] = 'IN_PROGRESS'
            elif out in ('pending', None):
                r['status'] = 'MISSING'
                problems.append('no final verdict in a terminal deployment')
            else:
                r['status'] = 'UNEXPECTED'
                problems.append(f'outcome {out}: {(rec.get("reason") or "")[:120]}')
            r['detail'] = '; '.join(problems) or None
            rows.append(r)
    # cross-cell identity checks
    group_checks = []
    for spec, ids in wl.items():
        group_checks.append({'check': 'one workload id per spec', 'group': spec, 'values': len(ids), 'ok': len(ids) == 1})
    for key, ds in digests.items():
        group_checks.append({'check': 'identical prediction trace (E1 strategies / E7 levels)', 'group': json.dumps(key),
                             'values': len(ds), 'ok': len(ds) == 1})
    for key, ds in d1s.items():
        group_checks.append({'check': 'byte-identical familiarity_d1 across Rk repeats', 'group': json.dumps(key),
                             'values': len(ds), 'ok': len(ds) == 1})
    # retrieval jobs
    rinv = json.loads((REPO / 'experiments/cesnet-tls22/shared/experiment-inventory.json').read_text())
    for rj in rinv['jobs']:
        row = {'kind': 'retrieval', 'matrix': rj.get('block'), 'cell_id': rj['id'], 'arm': ','.join(rj.get('arms', [])),
               'inventory_readiness': rj.get('readiness')}
        found = [(k, j) for k, j in jobs.items() if k.split('.')[0] == rj['id']]
        if not found:
            row.update(status='not_run' if 'perf' in rj['id'].lower() else 'MISSING',
                       detail='R7-perf dropped (matrix README)' if 'perf' in rj['id'].lower() else 'scheduled nowhere')
            rows.append(row)
            continue
        for job_id, j in found:
            rec = j['rec']
            r = dict(row, run_id=j['run_id'], job_id=job_id, outcome=rec.get('outcome'))
            problems = []
            if rec.get('outcome') in OK:
                summ = j['base'] / 'attempts' / job_id / str(rec['attempt']) / 'results' / 'out' / 'summary.json'
                if not summ.exists():
                    problems.append('summary.json missing')
                else:
                    arms = json.loads(summ.read_text())
                    bad = [s['arm'] for s in arms if str(s.get('status', '')).startswith('ok') and s.get('exact') is False]
                    if bad:
                        problems.append(f'inexact arms {bad}')
                    r['arms_ok'] = sum(1 for s in arms if str(s.get('status', '')).startswith('ok'))
                    r['arms_total'] = len(arms)
                r['status'] = 'INVALID' if problems else 'ok'
            elif not j['complete']:
                r['status'] = 'IN_PROGRESS'
            elif rec.get('outcome') in NEGATIVE:
                r['status'] = 'expected_negative'
            else:
                r['status'] = 'UNEXPECTED'
                problems.append(f"outcome {rec.get('outcome')}")
            r['detail'] = '; '.join(problems) or None
            rows.append(r)
    # reverse coverage: scheduled jobs that are not inventory cells (e.g. the OOM probe, added B2r timing seeds)
    covered = {r.get('job_id') for r in rows if r.get('job_id')}
    for job_id, j in sorted(jobs.items()):
        if job_id in covered:
            continue
        out_ = j['rec'].get('outcome')
        status = ('ok' if out_ in OK else 'expected_negative' if out_ in NEGATIVE else
                  'IN_PROGRESS' if not j['complete'] else 'UNEXPECTED')
        rows.append({'kind': 'scheduled_not_in_inventory', 'matrix': j['plan_job'].get('group'),
                     'cell_id': j['rec'].get('cell_id'), 'arm': j['plan_job'].get('arm'), 'status': status,
                     'outcome': out_, 'run_id': j['run_id'], 'job_id': job_id, 'label': j['rec'].get('label'),
                     'detail': None if status != 'UNEXPECTED' else f'outcome {out_}'})
    out = Path(a.out)
    (out / 'manifests').mkdir(parents=True, exist_ok=True)
    keys = ['kind', 'matrix', 'cell_id', 'arm', 'status', 'outcome', 'run_id', 'job_id', 'detail', 'label', 'axes',
            'workload_spec', 'inventory_readiness', 'arms_ok', 'arms_total']
    with open(out / 'manifests' / 'matrix_audit.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval='NA', extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: 'NA' if r.get(k) is None else r[k] for k in keys})
    with open(out / 'manifests' / 'matrix_audit_checks.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['check', 'group', 'values', 'ok'])
        w.writeheader()
        w.writerows(group_checks)
    by = Counter((r['kind'], r['matrix'], r['status']) for r in rows)
    lines = ['# Final matrix audit', '', 'Status per inventory cell or retrieval job (see experiments/final_audit.py).', '',
             '| Kind | Matrix | Status | Jobs |', '|---|---|---|---|']
    lines += [f'| {k[0]} | {k[1]} | {k[2]} | {v} |' for k, v in sorted(by.items(), key=lambda kv: tuple(map(str, kv[0])))]
    failed_checks = [g for g in group_checks if not g['ok']]
    lines += ['', f'Cross-cell identity checks: {len(group_checks)} run, {len(failed_checks)} failed.']
    lines += [f'- FAILED: {g["check"]} for {g["group"]} ({g["values"]} distinct values)' for g in failed_checks]
    flagged = [r for r in rows if r['status'] in ('MISSING', 'INVALID', 'UNEXPECTED')]
    lines += ['', f'Flagged rows: {len(flagged)}.'] + [f'- {r["status"]}: {r["matrix"]} {r.get("job_id") or r["cell_id"]}: '
                                                       f'{r.get("detail")}' for r in flagged[:50]]
    (out / 'manifests' / 'matrix_audit.md').write_text('\n'.join(lines) + '\n')
    totals = Counter(r['status'] for r in rows)
    print(json.dumps({'rows': len(rows), 'status': dict(totals), 'identity_checks': len(group_checks),
                      'identity_failed': len(failed_checks), 'flagged': len(flagged)}, indent=1))
    return 1 if flagged or failed_checks else 0


if __name__ == '__main__':
    raise SystemExit(main())
