"""Publish the consolidated final-evaluation results to the private bucket (create-only, SHA-256 verified).

    python -m experiments.final_publish --tables results/final-evaluation/tables \
        --collection results/final-evaluation/collected --prefix s3://cse542-g15/results/final-evaluation/v1/ [--dry-run]

Layout under the prefix:
  tables/per-run/       per-job / per-arm measurements (CSV)
  tables/summary/       aggregated statistics, paired differences, PSI+kNN (CSV + compact MD)
  manifests/            inventory.csv (every job, outcome, S3 attempt prefix, manifest sha), collection-<run>.json,
                        provenance.json, SHA256SUMS (every published file)
  metadata/             columns.csv, hardware.json, preregistration.yaml, limitations.md, cal-d1/*.json, STATUS.json
  outcomes/             oom / refused / recovered (envelope_verified) / failed / infrastructure / not_run / deferred CSVs

Raw attempts stay in their deployment prefixes (s3://cse542-g15/results/pipeline_runner/<run id>/attempts/...); the
inventory points at them. Every object is written with If-None-Match: * (never overwrites) and an x-amz-checksum-sha256
that S3 verifies on receipt; each upload is re-read (HEAD, checksum mode) and compared. An existing object with the
same SHA-256 is accepted (idempotent re-run); a different one aborts. The bucket ACL and policy are never touched.
Refuses an INCOMPLETE table set unless --allow-incomplete (use a different prefix, e.g. .../v1-partial-<time>/).
"""
import argparse
import base64
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFERRED_MATRICES = {'e3-aggregation-baselines', 'e3-aggregation-inline', 'e3-aggregation-mergeable',
                     'e3-aggregation-spark-local'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows):
    keys = sorted({k for r in rows for k in r})
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval='NA')
        w.writeheader()
        for r in rows:
            w.writerow({k: 'NA' if r.get(k) is None else r[k] for k in keys})


def stage(tables, collection, out):
    """Build the publication tree locally under `out`."""
    tables, collection, out = Path(tables), Path(collection), Path(out)
    status = json.loads((tables / 'STATUS.json').read_text())
    for f in sorted((tables / 'manifests').glob('matrix_audit*')):     # final matrix audit (experiments.final_audit)
        (out / 'manifests').mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, out / 'manifests' / f.name)
    for sub in ('per-run', 'summary'):
        for f in sorted((tables / sub).glob('*')):
            if f.suffix in ('.csv', '.md'):
                (out / 'tables' / sub).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, out / 'tables' / sub / f.name)
    meta = out / 'metadata'
    meta.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tables / 'metadata' / 'columns.csv', meta / 'columns.csv')
    shutil.copyfile(tables / 'STATUS.json', meta / 'STATUS.json')
    shutil.copyfile(REPO / 'configs/bench/preregistration.yaml', meta / 'preregistration.yaml')
    cal = Path(tables).parent / 'cal-d1'
    for f in sorted(cal.glob('*.json')) if cal.exists() else []:
        (meta / 'cal-d1').mkdir(exist_ok=True)
        shutil.copyfile(f, meta / 'cal-d1' / f.name)
    handoff = (REPO / 'docs/plans/final-evaluation-handoff.md').read_text()
    start = handoff.find('## 7. Known limitations')
    end = handoff.find('\n## ', start + 5)
    (meta / 'limitations.md').write_text('# Known limitations (from docs/plans/final-evaluation-handoff.md §7)\n\n'
                                         + handoff[start:end].split('\n', 1)[1])
    man = out / 'manifests'
    man.mkdir(parents=True, exist_ok=True)
    inventory, hardware, runs = [], {}, []
    for col in sorted(collection.glob('*/collection.json')):
        rep = json.loads(col.read_text())
        shutil.copyfile(col, man / f"collection-{rep['run_id']}.json")
        launch = col.parent / 'launch.json'
        if launch.exists():
            l = json.loads(launch.read_text())
            hardware[rep['run_id']] = {'instances': [{k: i.get(k) for k in ('role', 'worker_id', 'instance_type')}
                                                     for i in l.get('instances', [])],
                                       'image': l.get('image'), 'region': 'us-east-2', 'infra_commit': l.get('infra_commit'),
                                       'deadlines': l.get('deadlines'), 'max_cost_usd': (l.get('estimate') or {}).get('max_cost_usd')}
        runs.append({'run_id': rep['run_id'], 'raw_prefix': rep['store'], 'complete': rep['complete'], 'ok': rep['ok']})
        for job_id, r in sorted(rep['jobs'].items()):
            inventory.append({'run_id': rep['run_id'], 'job_id': job_id, 'cell_id': r.get('cell_id'),
                              'plan': r.get('plan_name'), 'label': r.get('label'), 'outcome': r.get('outcome'),
                              'verdict': r.get('verdict'), 'attempt': r.get('attempt'), 'worker_id': r.get('worker_id'),
                              'files': r.get('files'), 'bytes': r.get('bytes'), 'files_verified': r.get('files_verified'),
                              'attempt_manifest_sha256': r.get('manifest_sha256'), 's3_attempt_prefix': r.get('s3_prefix')})
    (meta / 'hardware.json').write_text(json.dumps(hardware, indent=1, default=str))
    write_csv(man / 'inventory.csv', inventory)
    # outcomes, split by kind; plus not-run cells from the frozen inventory
    outcomes = list(csv.DictReader(open(tables / 'outcomes' / 'outcomes.csv')))
    od = out / 'outcomes'
    od.mkdir(parents=True, exist_ok=True)
    kinds = {'oom': {'oom'}, 'refused': {'refused'}, 'recovered': {'envelope_verified'}, 'failed': {'failed'},
             'infrastructure': {'infrastructure', 'lost', 'corrupt'}}
    for name, values in kinds.items():
        write_csv(od / f'{name}.csv', [o for o in outcomes if o['outcome'] in values])
    other = set().union(*kinds.values())
    write_csv(od / 'blocked_or_pending.csv', [o for o in outcomes if o['outcome'] not in other])
    inv = json.loads((REPO / 'configs/bench/final/inventory.json').read_text())
    deferred, not_run = [], []
    for c in inv['cells']:
        rec = {'matrix': c['matrix'], 'cell_id': c['cell_id'], 'arm': c['arm'], 'axes': json.dumps(c.get('axes')),
               'inventory_readiness': c['readiness'], 'refusal_reasons': json.dumps(c.get('refusal_reasons'))}
        if c['matrix'] in DEFERRED_MATRICES:
            deferred.append(dict(rec, status='deferred', reason='final-aggregation (E3) deferred: AWS Free plan has no '
                                                                 '>2-vCPU eligible type; owner decision 2026-11-30'))
        elif c['readiness'] == 'blocked_dependency':
            not_run.append(dict(rec, status='skipped by design', reason='native retrieval backends in the pipeline are '
                                                                        'blocked (per-batch subprocess)'))
    executed = {o['cell_id'] for o in inventory}
    for c in inv['cells']:
        if c['matrix'] == 'e3-aggregation-spark-cluster' and c['cell_id'] not in executed:
            not_run.append({'matrix': c['matrix'], 'cell_id': c['cell_id'], 'arm': c['arm'], 'axes': json.dumps(c.get('axes')),
                            'inventory_readiness': c['readiness'], 'status': 'not scheduled',
                            'reason': 'outside the P2-minimal Spark gang subset'})
    not_run.append({'matrix': 'B1k / B5 (registry arms)', 'status': 'not run', 'reason':
                    'retrieval_calibration not_run (pre-registration); outcome category (a) insufficient calibration'})
    write_csv(od / 'deferred.csv', deferred)
    write_csv(od / 'not_run.csv', not_run)
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
    (man / 'provenance.json').write_text(json.dumps({
        'status': status, 'analysis_commit': commit, 'launch_commit': '78cd3012e8be6f13cb939d3f79c588d4e4a1ae42',
        'launch_tag': 'final-evaluation-launch-r2', 'retrieval_relaunch_commit': '18fd13d',
        'deployments': runs, 'raw_input': {'uri': 's3://cse542-g15/datasets/cesnet-tls22/v1/raw/CESNET-TLS22-XS.h5',
                                           'sha256': 'b8292b4033a2f2a11945a8206e0cd9ccf8842e1ac07a6b95c334ca2eae570fdd'},
        'reproduce': 'docs/plans/final-results-handoff.md'}, indent=1))
    files = sorted(p for p in out.rglob('*') if p.is_file())
    (man / 'SHA256SUMS').write_text(''.join(f'{sha256(p)}  {p.relative_to(out).as_posix()}\n' for p in files))
    return status


def publish(out, prefix, dry_run):
    import boto3
    from botocore.exceptions import ClientError
    bucket, _, key_prefix = prefix[len('s3://'):].partition('/')
    s3 = boto3.client('s3')
    report = []
    for path in sorted(p for p in Path(out).rglob('*') if p.is_file()):
        rel = path.relative_to(out).as_posix()
        key = key_prefix + rel
        digest = hashlib.sha256(path.read_bytes()).digest()
        b64 = base64.b64encode(digest).decode()
        entry = {'key': key, 'sha256': digest.hex(), 'bytes': path.stat().st_size}
        if dry_run:
            report.append(dict(entry, action='dry-run'))
            continue
        try:
            s3.put_object(Bucket=bucket, Key=key, Body=path.read_bytes(), ChecksumSHA256=b64, IfNoneMatch='*',
                          ServerSideEncryption='AES256')
            entry['action'] = 'uploaded'
        except ClientError as e:
            if e.response['Error']['Code'] not in ('PreconditionFailed', 'ConditionalRequestConflict'):
                raise
            entry['action'] = 'exists'
        head = s3.head_object(Bucket=bucket, Key=key, ChecksumMode='ENABLED')
        remote = head.get('ChecksumSHA256')
        if remote != b64:
            body = s3.get_object(Bucket=bucket, Key=key)['Body'].read()
            if hashlib.sha256(body).digest() != digest:
                raise SystemExit(f'{key}: an existing object differs from the local file; refusing (never overwrite)')
        entry['verified'] = True
        report.append(entry)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tables', default='results/final-evaluation/tables')
    ap.add_argument('--collection', default='results/final-evaluation/collected')
    ap.add_argument('--prefix', default='s3://cse542-g15/results/final-evaluation/v2/')
    ap.add_argument('--stage', default=None, help='staging directory (default: a temporary directory)')
    ap.add_argument('--allow-incomplete', action='store_true')
    ap.add_argument('--supersedes', default=None, help='earlier version prefix this one replaces, and why (provenance)')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    if not a.prefix.startswith('s3://cse542-g15/results/final-evaluation/') or not a.prefix.endswith('/'):
        raise SystemExit('prefix must be under s3://cse542-g15/results/final-evaluation/ and end with /')
    out = Path(a.stage) if a.stage else Path(tempfile.mkdtemp(prefix='final-publish-'))
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty')
    status = stage(a.tables, a.collection, out)
    if a.supersedes:                                   # record it, then refresh the checksums that cover provenance
        prov = json.loads((out / 'manifests' / 'provenance.json').read_text())
        prov['supersedes'] = a.supersedes
        (out / 'manifests' / 'provenance.json').write_text(json.dumps(prov, indent=1))
        files = sorted(x for x in out.rglob('*') if x.is_file() and x.name != 'SHA256SUMS')
        (out / 'manifests' / 'SHA256SUMS').write_text(''.join(f'{sha256(x)}  {x.relative_to(out).as_posix()}\n' for x in files))
    if not status['complete'] and not a.allow_incomplete:
        raise SystemExit(f"tables are {status['label']}; publish to a partial prefix with --allow-incomplete")
    report = publish(out, a.prefix, a.dry_run)
    (out / 'publish-report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({'prefix': a.prefix, 'files': len(report), 'uploaded': sum(r['action'] == 'uploaded' for r in report),
                      'existing_identical': sum(r['action'] == 'exists' for r in report),
                      'verified': sum(bool(r.get('verified')) for r in report), 'stage': str(out),
                      'status': status['label']}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
