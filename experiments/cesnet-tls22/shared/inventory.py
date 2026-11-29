"""Machine-readable inventory of the final retrieval experiments (for the experiment scheduler and reviewers).

    inventory.py [--config configs/mantis-aws-scalability.yaml] [--out experiments/cesnet-tls22/shared/experiment-inventory.json]

Inputs are expressed in the scheduler's own staging kinds (`recipe` and `object`, see the scheduler's inputs.py);
destinations lie under `results/`. Every job is one self-contained command (`scalability.py cell`) that verifies and
assembles its recipe, runs the listed arms as separate processes and exits 0 (exact), 3 (inexact) or another
non-zero status (harness error); OOM and timeout of an arm phase are recorded outcomes in `record.json`.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.aws_mantis_integration_lib import load_config  # noqa: E402

S = 'experiments/cesnet-tls22/shared'
BENCH = 'results/retrieval/bin/mantis_bench'


def recipe_input(dataset, size, digest):
    return {'kind': 'recipe', 'sha256': digest, 'dest': f'results/retrieval/recipes/{dataset["release"]}/{size}',
            'uri': f's3://cse542-g15/{dataset["root"]}/familiarity/fold0/{dataset["release"]}/{size}/recipe.json'}


def job(name, block, size, fs, arms, query, ks, cap_mib, dataset, digest, extra=(), readiness='ready'):
    args = [f'--limit {query.get("limit")}' if query.get('limit') else '', f'--rrr-limit {query["rrr_limit"]}'
            if query.get('rrr_limit') else '', f'--window {query["window"]}', f'--warmup {query["warmup"]}',
            f'--singles {query["singles"]}', f'--ks {",".join(map(str, ks))}', f'--arms {",".join(arms)}', *extra]
    out = f'results/retrieval/runs/{name}'
    return {
        'id': name, 'block': block, 'size': size, 'feature_set': fs, 'arms': arms, 'readiness': readiness,
        'inputs': {f'recipe-{size}': recipe_input(dataset, size, digest), 'mantis_bench': {
            'kind': 'object', 'uri': 'SET AT BUILD: s3 copy of build-and-verify.sh output', 'sha256': 'SET AT BUILD',
            'dest': BENCH, 'mode': '0755', 'elf_machine': 'X86-64'}},
        'limits': {'memory_mib': max(cap_mib + 1024, 3072), 'cpus': 1, 'per_phase_memory_cap_mib': cap_mib,
                   'runtime_seconds': 7200},
        'command': (f'python {S}/scalability.py cell --bench {BENCH} --recipe-dir results/retrieval/recipes/'
                    f'{dataset["release"]}/{size} --rows {size} --work results/retrieval/work --fs {fs} --out {out} '
                    + ' '.join(a for a in args if a)),
        'per_phase_cap_wrapper': (f"--wrap 'systemd-run --scope --quiet --collect -p MemoryMax={cap_mib}M "
                                  "-p MemorySwapMax=0 --'") if block == 'R3' else None,
        'outputs': {'records': f'{out}/<arm>/record.json', 'work_counters': f'{out}/work-counters.json',
                    'environment': f'{out}/environment.json'},
        'verify': f'python {S}/scalability.py summarize {out} --json {out}/summary.json  # every arm exact or a recorded outcome',
        'exit_codes': {'0': 'all answered arms exact', '3': 'exactness failure (result invalid)', 'other': 'harness error'},
    }


def build(config_path):
    config = load_config(config_path)
    b = config['benchmark']
    ds, rec = b['dataset'], b['dataset']['recipes']
    jobs = []
    for size in b['sizes']:
        for fs in b['feature_sets']:
            for rep in range(b['reps']):
                arms = b['arms'][rep % len(b['arms']):] + b['arms'][:rep % len(b['arms'])]
                jobs.append(job(f'R12-{size}-{fs}-rep{rep}', 'R1/R2', size, fs, arms, b['query'], b['ks'],
                                b['arm_memory_max_mib'], ds, rec[size]))
    cap = b['cap_sweep']
    for size in cap['sizes']:
        for fs in cap['feature_sets']:
            for mib in cap['caps_mib']:
                jobs.append(job(f'R3-{size}-{fs}-cap{mib}', 'R3', size, fs, cap['arms'], cap['query'], b['ks'], mib,
                                ds, rec[size], extra=[f'--cap-label {mib}MiB']))
    bs = b['batch_sweep']
    for fs in bs['feature_sets']:
        for w in bs['windows']:
            jobs.append(job(f'R4-{bs["size"]}-{fs}-w{w}', 'R4', bs['size'], fs, bs['arms'], {**bs['query'], 'window': w},
                            b['ks'], b['arm_memory_max_mib'], ds, rec[bs['size']]))
    dg = b['diagnostics']
    for fs in dg['feature_sets']:
        jobs.append(job(f'R7-{dg["size"]}-{fs}-perf', 'R7', dg['size'], fs, dg['arms'], dg['query'], b['ks'],
                        b['arm_memory_max_mib'], ds, rec[dg['size']],
                        extra=["--wrap 'perf stat -x , --append -o {arm_dir}/perf-stat.csv -e cycles,instructions,"
                               "LLC-loads,LLC-load-misses,dTLB-load-misses,branches,branch-misses,context-switches,"
                               "page-faults --'"], readiness='ready if perf counters are available (probe first)'))
        jobs.append(job(f'R7-{dg["size"]}-{fs}-reduced', 'R7', dg['size'], fs, dg['arms'],
                        {**dg['query'], 'singles': 0}, b['ks'], b['arm_memory_max_mib'], ds, rec[dg['size']]))
    return {
        'schema': 1,
        'name': 'retrieval-final',
        'source_branch': 'experiment/aws-mantis-bitmap-integration',
        'dataset': {'release': ds['release'], 'recipes': {str(k): {'sha256': v, 'uri': recipe_input(ds, k, v)['uri']}
                                                           for k, v in rec.items()},
                    'eligible_historical_rows': 33_932_973, 'unavailable_sizes': []},
        'executable': {'name': 'mantis_bench', 'build': 'MANTIS_CONFIG=configs/mantis-aws-scalability.yaml bash '
                       'scripts/ec2/build/build-and-verify.sh "$PWD" OUT  (writes OUT/build.json, executable_sha256)',
                       'platform': 'linux/amd64', 'rustflags': config['build']['rustflags'],
                       'toolchain': config['build']['toolchain'], 'threads': 1, 'dependencies': 'none (Rust std only)'},
        'environment': {'python': '3.12', 'requirements': f'{S}/requirements-guest.txt',
                        'per_phase_caps': 'systemd-run --scope (root, cgroup v2); docker --memory locally'},
        'detached_single_instance': {'config': 'configs/mantis-aws-scalability.yaml',
                                     'runner': f'{S}/scal_guest.py', 'launch': 'docs/developer/retrieval-scalability.md',
                                     'expected_hours': 1.6, 'deadline_hours': 5, 'max_cost_usd': 0.67,
                                     'readiness': 'ready; launch_enabled false pending owner approval'},
        'pipeline_integration': {
            'branch': 'integration/retrieval-backends', 'adapter': 'pipeline/kernel/retrieval_backends.py',
            'backends': 'configs/retrieval/backends.yaml',
            'matrix': 'configs/bench/matrices/r-retrieval-backend-100k.yaml',
            'readiness': 'refused by the registry until the M6 familiarity monitor and retrieval_calibration exist',
            'tests': 'MANTIS_BENCH=... python -m unittest tests.test_retrieval_backends'},
        'not_provided': {'faiss_exact': 'owned by the FAISS integration workstream (common retrieval contract)',
                         'hst1_transport': 'one coordinator session per worker; no persistent adapter transport'},
        'jobs': jobs,
    }


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/mantis-aws-scalability.yaml')
    p.add_argument('--out', type=Path, default=ROOT / S / 'experiment-inventory.json')
    a = p.parse_args()
    inv = build(a.config)
    a.out.write_text(json.dumps(inv, indent=1) + '\n')
    print(f'{len(inv["jobs"])} jobs -> {a.out}')
