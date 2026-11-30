"""Turn the retrieval workstream's inventory (experiments/cesnet-tls22/shared/experiment-inventory.json) into a
scheduler submission, once the AMD64 `mantis_bench` binary is built and uploaded.

    python configs/final-experiments/tools/retrieval_submission.py \
        --binary-uri s3://cse542-g15/results/pipeline_runner/_artifacts/mantis_bench/<sha>/mantis_bench \
        --binary-sha <executable_sha256 from build.json> \
        --out configs/final-experiments/submissions/p0-retrieval.yaml [--blocks R1/R2,R3,R4,R7] [--exclude ID,...]

Mapping (the harness and its exactness rules are unchanged): each inventory job becomes a `command` group whose id
is the inventory id; `--work` moves to `{scratch}` (assembled multi-GB references are never uploaded), `--out` to
`{results}/out`; R3's per-arm `systemd-run --scope` caps gain `--slice={slice}` so they stay inside the job's
envelope and accounting; the verify command is `verify_retrieval_cell.py` (the inventory's `summarize` plus strict
per-arm checks). Exit 3 (an exactness failure) makes the
job `failed`; an arm OOM/timeout inside R3 is a recorded outcome of a verified job (that is what R3 measures; the
scheduler classifies a job `oom` only when its own envelope limit fired, from the slice's `memory.events.local`).

Literal braces of the inventory commands (R7's `{arm_dir}`, expanded by the harness itself) are escaped so the
scheduler's placeholder substitution leaves them intact. CPU: the worker runs one job at a time and `mantis_bench` is
single-threaded, so each job's CPU quota is the whole worker (`--cpus`, default 2 = m7i(-flex).large vCPUs). A quota
of 1 CPU would make the in-cgroup sampler and the harness compete with the binary for one CFS quota and add throttling
stalls to the latency tails; the retrieval workstream's standalone launcher applies no CPU quota at all.
"""
import argparse
import json
import shlex
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
INVENTORY = ROOT / 'experiments/cesnet-tls22/shared/experiment-inventory.json'


def _literal(text):
    return text.replace('{', '{{').replace('}', '}}')       # survives the scheduler's str.format substitution


def convert(job, binary, cpus=2):
    argv = shlex.split(job['command'])
    if argv[0] != 'python':
        raise ValueError(f"{job['id']}: unexpected command {argv[0]}")
    out, i = ['{python}'], 1
    while i < len(argv):
        arg = argv[i]
        if arg == '--work':
            out += ['--work', '{scratch}/work']
            i += 2
            continue
        if arg == '--out':
            out += ['--out', '{results}/out']
            i += 2
            continue
        if arg == '--wrap':
            wrap = shlex.split(argv[i + 1])
            wrap = [_literal(w) for w in wrap]
            if wrap[:2] == ['systemd-run', '--scope']:
                wrap = wrap[:2] + ['--slice={slice}'] + wrap[2:]
            out += ['--wrap', shlex.join(wrap)]
            i += 2
            continue
        out.append(_literal(arg))
        i += 1
    if job.get('per_phase_cap_wrapper'):
        if '--wrap' in argv:
            raise ValueError(f"{job['id']}: both an inline --wrap and per_phase_cap_wrapper")
        wrap = shlex.split(job['per_phase_cap_wrapper'])
        if wrap[:1] == ['--wrap'] and len(wrap) == 2:             # stored as the argument pair
            wrap = shlex.split(wrap[1])
        if wrap[:2] != ['systemd-run', '--scope']:
            raise ValueError(f"{job['id']}: unsupported per-phase wrapper {wrap[:2]}")
        wrap = [_literal(w) for w in wrap]
        out += ['--wrap', shlex.join(wrap[:2] + ['--slice={slice}'] + wrap[2:])]
    # the inventory's verify (`summarize`) exits 0 whenever the records parse; verify_retrieval_cell.py runs it and
    # also requires every arm's record, exactness (uncapped) or a recorded kill/timeout (capped R3 arms)
    capped = bool(job.get('per_phase_cap_wrapper')) or '--cap-label' in argv
    verify = ['{python}', 'configs/final-experiments/tools/verify_retrieval_cell.py', '{results}/out',
              '--arms', ','.join(job['arms'])] + (['--capped'] if capped else [])
    inputs = {name: dict(spec) for name, spec in job['inputs'].items()}
    for name, spec in inputs.items():
        if spec['kind'] == 'object':
            spec.update(uri=binary['uri'], sha256=binary['sha256'])
    limits = {k: v for k, v in job['limits'].items() if k in ('memory_mib', 'runtime_seconds')}
    limits['cpus'] = cpus
    return {'name': job['id'], 'id': job['id'], 'arm': job['block'].replace('/', '-'), 'command': out,
            'verify': verify, 'limits': limits, 'inputs': sorted(inputs),
            'config_files': ['configs/mantis-aws-scalability.yaml', 'experiments/cesnet-tls22/shared/experiment-inventory.json'],
            'retry': {'max_attempts': 2, 'retry_on': ['lost', 'infrastructure', 'corrupt']}}, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--binary-uri', required=True)
    parser.add_argument('--binary-sha', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--blocks', default='R1/R2,R3,R4,R7')
    parser.add_argument('--exclude', default='', help='comma-separated job ids to leave out (e.g. R7-2000000-B-perf)')
    parser.add_argument('--cpus', type=float, default=2, help='CPU quota per job (default: the whole 2-vCPU worker)')
    args = parser.parse_args()
    inv = json.loads(INVENTORY.read_text())
    blocks = set(args.blocks.split(','))
    groups, inputs = [], {}
    for job in inv['jobs']:
        if job['block'] not in blocks or job['id'] in set(filter(None, args.exclude.split(','))):
            continue
        group, job_inputs = convert(job, {'uri': args.binary_uri, 'sha256': args.binary_sha}, args.cpus)
        for name, spec in job_inputs.items():
            if inputs.setdefault(name, spec) != spec:
                raise ValueError(f'input {name} differs between jobs')
        groups.append(group)
    sub = {'schema': 1, 'name': 'p0-retrieval-scalability',
           'description': f"{inv['name']} from {inv['source_branch']} (dataset {inv['dataset']['release']}); "
                          'generated by configs/final-experiments/tools/retrieval_submission.py',
           'environment': {'requirements': inv['environment']['requirements'], 'python': inv['environment']['python'],
                           'system_packages': ['time']},     # GNU time: the harness's per-phase OS peak
           'supported_executors': ['local'], 'order': {'mode': 'interleave', 'seed': 542},
           'inputs': inputs, 'groups': groups}
    Path(args.out).write_text('# GENERATED: do not edit; rerun the tool.\n' + yaml.safe_dump(sub, sort_keys=False, width=120))
    print(f'{len(groups)} jobs -> {args.out}')


if __name__ == '__main__':
    main()
