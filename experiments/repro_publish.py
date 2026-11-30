"""Stage and publish the three-campaign reproducibility comparison (create-only, SHA-256 verified).

    python -m experiments.repro_publish --compare results/reproducibility/compare-all \
        --run run2=results/reproducibility/run-002 --run run3=results/reproducibility/run-003 \
        --prefix s3://cse542-g15/results/reproducibility/comparison/ [--dry-run]

Layout under the prefix:
  tables/comparison/     tier A-E CSVs and summary.json (experiments.repro_compare)
  tables/runs/<run>/     each reproduction run's own analysis tables (same schema as final-evaluation/v2/tables)
  manifests/             provenance.json (commits, tag, lock, run ids, raw prefixes), collection records, audit, SHA256SUMS
  metadata/              protocol, environment (pyproject.toml, uv.lock), one guest pip freeze per environment
  outcomes/              per-run outcome counts
  report/                the reproducibility report (docs/results/10-reproducibility.md)
Run 1 is referenced, not copied: s3://cse542-g15/results/final-evaluation/v2/ stays unchanged.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def first_freeze(store_uri):
    """The guest pip freeze recorded in one job record of a deployment (environment key, lock sha, packages)."""
    from scheduler.store import open_store
    store = open_store(store_uri)
    for key in store.list('reports/'):
        rec = store.get_json(key) or {}
        pipe = ((rec.get('provenance') or {}).get('pipeline') or {})
        if pipe.get('environment_freeze'):
            return {'store': store_uri, 'job_record': key, 'environment': pipe.get('environment'),
                    'lock_sha256': pipe.get('environment_lock_sha256'), 'pip_freeze': pipe['environment_freeze']}
    return None


def stage(compare, runs, out):
    out = Path(out)
    for f in Path(compare).glob('*'):
        if f.is_file():
            (out / 'tables/comparison').mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out / 'tables/comparison' / f.name)
    prov = {'reference_run': {'name': 'run1', 'package': 's3://cse542-g15/results/final-evaluation/v2/',
                              'raw_prefix': 's3://cse542-g15/results/pipeline_runner/', 'commit': '78cd301',
                              'note': 'v1/v2 are one campaign; retrieval relaunch 18fd13d, Spark rerun b9976e7'},
            'reproduction_runs': {}, 'launch_tag': 'repro-launch-v2',
            'lock_sha256': sha256(REPO / 'uv.lock'),
            'protocol': 'docs/plans/reproducibility-protocol.md'}
    freeze_done = set()
    for name, root in runs.items():
        root = Path(root)
        dst = out / 'tables/runs' / name
        for sub in ('summary', 'per-run'):
            for f in sorted((root / 'tables' / sub).glob('*')):
                if f.suffix in ('.csv', '.md'):
                    (dst / sub).mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, dst / sub / f.name)
        (out / 'manifests' / name).mkdir(parents=True, exist_ok=True)
        for f in sorted((root / 'tables' / 'manifests').glob('matrix_audit*')):
            shutil.copyfile(f, out / 'manifests' / name / f.name)
        ids, counts = [], {}
        for col in sorted((root / 'collected').glob('*/collection.json')):
            rep = json.loads(col.read_text())
            shutil.copyfile(col, out / 'manifests' / name / f"collection-{rep['run_id']}.json")
            ids.append({'run_id': rep['run_id'], 'raw_prefix': rep['store'], 'complete': rep['complete'], 'ok': rep['ok']})
            for j in rep['jobs'].values():
                counts[j['outcome']] = counts.get(j['outcome'], 0) + 1
            freeze = first_freeze(rep['store'])
            if freeze and freeze['environment'] not in freeze_done:
                freeze_done.add(freeze['environment'])
                (out / 'metadata' / 'environments').mkdir(parents=True, exist_ok=True)
                (out / 'metadata' / 'environments' / f"{name}-{freeze['environment']}.json").write_text(
                    json.dumps(freeze, indent=1))
        state = (root / 'runs.txt').read_text().split('\n') if (root / 'runs.txt').exists() else []
        commits = sorted({line.split()[3] for line in state if len(line.split()) >= 4})
        prov['reproduction_runs'][name] = {'deployments': ids, 'commits': commits, 'outcome_counts': counts}
        (out / 'outcomes').mkdir(parents=True, exist_ok=True)
        (out / 'outcomes' / f'{name}.json').write_text(json.dumps(counts, indent=1, sort_keys=True))
    (out / 'metadata').mkdir(parents=True, exist_ok=True)
    for rel in ('pyproject.toml', 'uv.lock', 'docs/plans/reproducibility-protocol.md'):
        shutil.copyfile(REPO / rel, out / 'metadata' / Path(rel).name)
    report = REPO / 'docs/results/10-reproducibility.md'
    if report.exists():
        (out / 'report').mkdir(parents=True, exist_ok=True)
        shutil.copyfile(report, out / 'report' / report.name)
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
    prov['analysis_commit'] = commit
    (out / 'manifests' / 'provenance.json').write_text(json.dumps(prov, indent=1))
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (out / 'manifests' / 'SHA256SUMS').write_text(''.join(f'{sha256(p)}  {p.relative_to(out).as_posix()}\n' for p in files))
    return prov


def main(argv=None):
    from experiments.final_publish import publish
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--compare', required=True)
    ap.add_argument('--run', action='append', required=True, help='NAME=RUN_DIR (results/reproducibility/run-00N)')
    ap.add_argument('--prefix', default='s3://cse542-g15/results/reproducibility/comparison/')
    ap.add_argument('--stage')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    if not a.prefix.startswith('s3://cse542-g15/results/reproducibility/') or not a.prefix.endswith('/'):
        raise SystemExit('prefix must be under s3://cse542-g15/results/reproducibility/ and end with /')
    out = Path(a.stage) if a.stage else Path(tempfile.mkdtemp(prefix='repro-publish-'))
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty')
    runs = dict(spec.partition('=')[::2] for spec in a.run)
    stage(a.compare, runs, out)
    report = publish(out, a.prefix, a.dry_run)
    print(json.dumps({'prefix': a.prefix, 'files': len(report), 'uploaded': sum(r['action'] == 'uploaded' for r in report),
                      'existing_identical': sum(r['action'] == 'exists' for r in report),
                      'verified': sum(bool(r.get('verified')) for r in report), 'stage': str(out)}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
