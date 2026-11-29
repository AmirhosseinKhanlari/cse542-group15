"""Guest runner for the single-instance retrieval scalability benchmark (or a local rehearsal).

    scal_guest.py --config CONFIG --binary mantis_bench --work DIR --out DIR [--s3-uri URI] [--local-rehearsal]
                  [--dataset-root DIR]     # rehearsal: fetched recipe directories instead of S3

For each configured nested size (ascending), the dataset recipe is fetched from the private S3 repository and its
SHA-256 checked (`repository.py fetch`), assembled with bounded memory (`assemble.py`, which also checks the summed
oracle against the manifest), and every (feature set, repetition) cell runs the configured arms in a rotated order
(`scalability.run_arm`). Every arm phase is its own process in its own transient cgroup
(`systemd-run --scope -p MemoryMax=... -p MemorySwapMax=0`), so caps never include this Python driver. After each
cell the output directory is synced to S3 with SHA256SUMS; `run.json` ends as completed/failed and the final sync
publishes `terminal.json` (the same evidence contract as bench.py). Failed, OOM-killed or timed-out phases are
recorded and the run continues; an exactness failure stops the run (status failed).
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from experiments.aws_mantis_integration_lib import load_config, sha256_file, utc_iso, write_json_atomic  # noqa: E402
import scalability  # noqa: E402


def _bench_module():
    spec = importlib.util.spec_from_file_location('mantis_bench_driver', ROOT / 'experiments/aws-mantis-integration/bench.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PERF_EVENTS = ('cycles', 'instructions', 'LLC-loads', 'LLC-load-misses', 'dTLB-load-misses', 'branches',
               'branch-misses', 'context-switches', 'page-faults')


def wrap_for(cap_mib, local, perf_events=None):
    """Per-phase launcher. `{arm_dir}` is filled in by scalability.run_arm."""
    perf = (f'perf stat -x , --append -o {{arm_dir}}/perf-stat.csv -e {",".join(perf_events)} -- '
            if perf_events else '')
    if local:   # a rehearsal inside a container already has its cgroup; per-phase caps need systemd
        return perf.strip()
    return (f'systemd-run --scope --quiet --collect -p MemoryAccounting=yes -p MemoryMax={cap_mib}M '
            f'-p MemorySwapMax=0 -- {perf}').strip()


def probe_host(out):
    """Hardware-counter availability (per event) and memory-management settings; never fails the run."""
    record = {'perf': None, 'events': {}}
    perf = shutil.which('perf')
    if perf:
        record['perf'] = subprocess.run([perf, '--version'], capture_output=True, text=True).stdout.strip()
        for event in PERF_EVENTS:
            r = subprocess.run([perf, 'stat', '-x', ',', '-e', event, '--', 'true'], capture_output=True, text=True)
            line = (r.stderr.strip().splitlines() or [''])[-1]
            record['events'][event] = ('unsupported' if '<not supported>' in line or r.returncode else
                                       'not counted' if '<not counted>' in line else 'available')
    for name in ('transparent_hugepage/enabled', 'transparent_hugepage/defrag'):
        path = Path('/sys/kernel/mm') / name
        record[name] = path.read_text().strip() if path.exists() else None
    for name in ('kernel/perf_event_paranoid',):
        path = Path('/proc/sys') / name
        record[name] = path.read_text().strip() if path.exists() else None
    write_json_atomic(out / 'host' / 'counters-probe.json', record)
    return [e for e, v in record['events'].items() if v == 'available']


def cells(bench):
    out = []
    for size in bench['sizes']:
        for fs in bench['feature_sets']:
            for rep in range(bench['reps']):
                arms = list(bench['arms'])
                shift = (rep + bench['sizes'].index(size) + bench['feature_sets'].index(fs)) % len(arms)
                out.append(dict(kind='main', size=size, fs=fs, rep=rep, arms=arms[shift:] + arms[:shift],
                                cap_mib=bench['arm_memory_max_mib'], query=bench['query'], tag=f'rep{rep}'))
    sweep = bench.get('cap_sweep')
    if sweep:
        for size in sweep.get('sizes', [sweep.get('size')]):
            for fs in sweep['feature_sets']:
                for cap in sweep['caps_mib']:
                    out.append(dict(kind='cap', size=size, fs=fs, rep=0, arms=list(sweep['arms']), cap_mib=cap,
                                    query=sweep['query'], tag=f'cap{cap}'))
    batch = bench.get('batch_sweep')
    if batch:
        for fs in batch['feature_sets']:
            for window in batch['windows']:
                out.append(dict(kind='batch', size=batch['size'], fs=fs, rep=0, arms=list(batch['arms']),
                                cap_mib=bench['arm_memory_max_mib'], query={**batch['query'], 'window': window},
                                tag=f'w{window}'))
    diag = bench.get('diagnostics')
    if diag:
        for fs in diag['feature_sets']:
            for mode in ('perf', 'reduced'):
                q = dict(diag['query'])
                if mode == 'reduced':     # instrumentation-overhead control: no single-call latency sampling
                    q['singles'] = 0
                out.append(dict(kind='diag', size=diag['size'], fs=fs, rep=0, arms=list(diag['arms']),
                                cap_mib=bench['arm_memory_max_mib'], query=q, tag=mode, perf=mode == 'perf'))
    return out


def run(a):
    config = load_config(a.config)
    bench = config['benchmark']
    if bench.get('kind') != 'scalability':
        raise SystemExit('config is not a scalability benchmark')
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=False)
    work.mkdir(parents=True, exist_ok=True)
    driver = _bench_module()
    record = dict(schema_version=1, run_id=a.run_id, status='running', started_at_utc=utc_iso(),
                  source_commit=a.expected_commit, config_sha256=sha256_file(a.config),
                  packages={str(k): v for k, v in bench['dataset']['recipes'].items()},
                  binary_sha256=sha256_file(a.binary), local_rehearsal=a.local_rehearsal, cells=[])
    write_json_atomic(out / 'run.json', record)
    record['host'] = driver.collect_host(out, config, a.local_rehearsal)
    if a.expected_binary_sha and record['binary_sha256'] != a.expected_binary_sha:
        raise SystemExit('binary differs from the approved digest')
    write_json_atomic(out / 'run.json', record)
    deadline = a.deadline_epoch or float('inf')
    available_events = probe_host(out) if bench.get('diagnostics') else []
    plan = cells(bench)
    stages = {}
    exact_failure = None
    try:
        for size in sorted({c['size'] for c in plan}):
            if time.time() > deadline:
                raise TimeoutError('benchmark deadline reached before size ' + str(size))
            digest = bench['dataset']['recipes'][size]
            recipe = f"familiarity/fold0/{bench['dataset']['release']}/{size}"
            fetched = work / f'recipe-{size}'
            t = time.perf_counter()
            if a.dataset_root:
                fetched = Path(a.dataset_root) / f'recipe-{size}'
            else:
                subprocess.run([sys.executable, str(HERE / 'repository.py'), 'fetch', recipe, digest, str(fetched),
                                '--root', bench['dataset']['root']], check=True)
            stage = work / f'stage-{size}'
            if stage.exists():
                shutil.rmtree(stage)
            subprocess.run([sys.executable, str(HERE / 'assemble.py'), str(fetched), str(size), str(stage)],
                           check=True, stdout=subprocess.DEVNULL)
            stages[size] = dict(recipe=recipe, recipe_sha256=digest, fetch_assemble_s=time.perf_counter() - t,
                                staging_manifest_sha256=sha256_file(stage / 'staging-manifest.json'))
            for fs in bench['feature_sets']:     # data-derived work counters, outside every timed region
                wc = out / 'work-counters' / f'{size}-{fs}.json'
                wc.parent.mkdir(parents=True, exist_ok=True)
                write_json_atomic(wc, scalability.work_counters(stage, fs, bench['ks']))
            for cell in (c for c in plan if c['size'] == size):
                if time.time() > deadline:
                    raise TimeoutError('benchmark deadline reached')
                q = cell['query']
                name = f"{cell['kind']}/{size}/{cell['fs']}/{cell['tag']}"
                cell_out = out / 'cells' / name
                cell_out.mkdir(parents=True)
                ns = argparse.Namespace(
                    bench=Path(a.binary), stage=stage, fs=cell['fs'], window=q['window'], warmup=q['warmup'],
                    singles=q['singles'], limit=q.get('limit'), rrr_limit=q.get('rrr_limit'), ks=bench['ks'],
                    chunk_rows=bench['chunk_rows'], mantis_batch=bench['mantis_batch'],
                    timeout=bench['phase_timeout_seconds'], keep=False,
                    wrap=wrap_for(cell['cap_mib'], a.local_rehearsal,
                                  available_events if cell.get('perf') else None),
                    cap_label=f"{cell['cap_mib']}MiB")
                if cell.get('perf') and not available_events:
                    record.setdefault('skipped', []).append(dict(name=name, reason='no hardware counters available'))
                    continue
                summary = []
                for arm in cell['arms']:
                    rec = scalability.run_arm(ns, arm, cell_out)
                    summary.append(dict(arm=arm, exact=rec['exactness']['exact'],
                                        status={k: v['status'] for k, v in rec['phases'].items()}))
                    if rec['exactness']['exact'] is False:
                        exact_failure = f'{name}/{arm}: {rec["exactness"]["reason"]}'
                record['cells'].append(dict(name=name, order=cell['arms'], cap_mib=cell['cap_mib'], arms=summary,
                                            finished_at_utc=utc_iso()))
                record['stages'] = stages
                write_json_atomic(out / 'run.json', record)
                driver._sync(out, a.s3_uri)
                if exact_failure:
                    raise RuntimeError('exactness failure: ' + exact_failure)
            shutil.rmtree(stage)
            if not a.dataset_root:
                shutil.rmtree(fetched)
        record['status'] = 'completed'
    except BaseException as exc:
        record['status'] = 'interrupted' if isinstance(exc, (KeyboardInterrupt, TimeoutError)) else 'failed'
        record['error'] = ''.join(traceback.format_exception_only(type(exc), exc)).strip()
        (out / 'error.txt').write_text(traceback.format_exc())
    record['finished_at_utc'] = utc_iso()
    summary_rows = scalability.summarize(sorted({str(p.parent.parent) for p in (out / 'cells').rglob('record.json')}))
    write_json_atomic(out / 'summary.json', summary_rows)
    write_json_atomic(out / 'run.json', record)
    driver._sync(out, a.s3_uri)
    return 0 if record['status'] == 'completed' else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--run-id', default='local-rehearsal')
    p.add_argument('--s3-uri', default=None)
    p.add_argument('--expected-commit', default=None)
    p.add_argument('--expected-binary-sha', default=None)
    p.add_argument('--deadline-epoch', type=float, default=None)
    p.add_argument('--dataset-root', type=Path, default=None, help='rehearsal: recipe-<size> directories')
    p.add_argument('--local-rehearsal', action='store_true')
    sys.exit(run(p.parse_args()))
