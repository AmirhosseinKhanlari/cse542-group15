"""Build a hash-pinned plan from a submission file.

The plan is deterministic: the same submission and commit give the same bytes and the same SHA-256 (no
timestamps), so an approved plan hash identifies exactly what will run. Benchmark cells come from the pinned pipeline
itself (``python -m pipeline.bench matrix|run PATH --export-jobs DIR``); the scheduler never interprets arms or
families. Refused cells (planned arms, unmet pre-registration conditions) stay in the plan with their reasons and run
only so that the pipeline records its own refusal (``refused: record``, the default), or are left out (``skip``).

Submission (YAML)::

    schema: 1
    name: runner-smoke-10k
    defaults: {limits: {memory_mib: 3072, cpus: 1, runtime_seconds: 900},
               retry: {max_attempts: 2, retry_on: [lost, infrastructure, corrupt]}}
    environment: {uv: {groups: [aws, spark]}, python: '3.12',     # exact pins exported from uv.lock (core + groups;
                                                                   # only_groups: true omits the core)
                  system_packages: [openjdk-17-jre-headless]}     # Debian packages (e.g. a JVM for Spark)
                  # archived submissions may instead give requirements: <pinned file>
    supported_executors: [local]                     # pipeline executors the workers provide; others fail the plan
    order: {mode: plan}                              # or {mode: interleave, seed: 7}: seeded, dependency-safe
    inputs: {NAME: {kind, uri, sha256, dest}}       # manifest-pinned datasets/models, see scheduler/inputs.py
    groups:
      - {name: ablation, matrix: PATH, inputs: [NAME], only: [CELL], arms: [ARM], waves: [[B3], [B2r]],
         limits: {...}, limits_by_arm: {B3: {memory_mib: 4096}}, retry: {...}, refused: record,
         workers: [w1], nodes: 1, instrumentation: L1}   # L0 boundary only, L1 1 s samples, L2 0.1 s + PSS
      - {name: one, config: PATH}                   # a single pipeline run configuration
      - name: native                                # a specialized benchmark (minimal command contract)
        command: ['{python}', 'tool.py', '--out', '{results}/out', '--seed', '{repeat}']
        verify: ['{python}', 'check.py', '{results}/out']   # exit 0 = verified
        id: native-a                                # stable experiment id (becomes the cell id)
        config_files: [configs/x.yaml]              # hashed into the job identity
        repeats: 3                                  # intentional repetitions: native-a-r0 .. -r2
        nodes: 3, member_command: [...]             # gang of 3 workers (see scheduler/coordinator.py)
    Command placeholders: {python} {results} {scratch} {repeat} ({scratch}: per-attempt directory for large
    intermediates, never uploaded, deleted after the attempt), {slice} (systemd backend: the job's envelope slice;
    nested `systemd-run --scope --slice={slice}` phases stay inside the job's limits and accounting); gang jobs also {primary_host} {rank} {worker_id}
    {node_count} {nodes_csv} (private IPs, rank order); the same values are in CSE542_RUNNER_* variables.
    probes:                                         # deliberate failures (evidence that failures are isolated)
      - {label: oom-probe, group: ablation, arm: B0, index: 0, limits: {memory_mib: 128}, expect: oom}
    resume_from: [s3://bucket/prefix/<earlier run id>]   # import verified jobs with identical job ids
    test_faults: {coordinator_exit_after_verified: 2}    # smoke-test fault injection (recorded)

Limits: plan defaults, then the group's ``limits``, then ``limits_by_arm``, then what a pipeline cell fixes itself
(``execution.cpus``; ``execution.memory_budget_mib`` when ``budget_enforcer: external``). ``workers`` pins a group to named static
workers (matched hardware for headline comparisons); ``nodes`` > 1 reserves that many workers for one experiment.
Liveness, deadline and spending settings belong to the deployment (``scheduler/deployment.py``): a plan cannot
change them.

``waves``: jobs of a later wave depend on every job of the group's earlier waves; the worker places the verified
results of those dependencies in the job's results directory first (for example, B2r reads the matched B3 cell).
Ordering never violates dependencies.
"""
import copy
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from scheduler import envs
from scheduler import inputs as inputs_mod
from scheduler import limits as limits_mod
from scheduler import protocol as p

REPO = Path(__file__).resolve().parents[1]
DEFAULT_UV = {'groups': ['aws']}          # core + boto3: the former default requirements-guest.txt set
DEFAULT_REQUIREMENTS = 'configs/archive/environments/requirements-guest.txt'   # archival only
DEFAULT_PYTHON = '3.12'
DEFAULT_LIMITS = {'memory_mib': 3072, 'cpus': 1, 'runtime_seconds': 900}
DEFAULT_RETRY = {'max_attempts': 2, 'retry_on': list(p.DEFAULT_RETRY_ON)}
PROBE_EXPECT = (p.OOM, p.TIMEOUT, p.FAILED, p.CRASHED)
VERIFY_BENCH = ['{python}', '-m', 'pipeline.bench', 'verify', '{cell_dir}']
# Scheduler instrumentation inside the job envelope (part of the job identity: it can perturb what is measured).
INSTRUMENTATION = {'L0': {'sample_seconds': 0, 'pss_every': 0},      # boundary snapshots only
                   'L1': {'sample_seconds': 1.0, 'pss_every': 10},   # default
                   'L2': {'sample_seconds': 0.1, 'pss_every': 1}}    # diagnostic


class PlanError(ValueError):
    pass


def _git(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def _retry(spec):
    retry = {**DEFAULT_RETRY, **(spec or {})}
    if True in retry or 'on' in retry:
        raise PlanError("retry: use 'retry_on' (YAML reads a bare 'on' key as a boolean)")
    if set(retry) - {'max_attempts', 'retry_on'}:
        raise PlanError(f'retry: unknown keys {sorted(map(str, set(retry) - {"max_attempts", "retry_on"}))}')
    if not isinstance(retry['max_attempts'], int) or retry['max_attempts'] < 1:
        raise PlanError('retry.max_attempts must be an integer >= 1')
    bad = set(retry['retry_on']) - set(p.OUTCOMES) - {p.VERIFIED}
    if bad:
        raise PlanError(f'retry.on: unknown outcomes {sorted(bad)}')
    retry['retry_on'] = sorted(set(retry['retry_on']))
    return retry


def _limits(*layers):
    out = {}
    for layer in layers:
        out.update(layer or {})
    try:
        return limits_mod.validate_limits(out)
    except ValueError as exc:
        raise PlanError(str(exc)) from None


def cell_limits(execution):
    """Limits a pipeline cell fixes itself (pipeline integration handoff, resource-limit semantics): a memory-budget
    cell (`execution.budget_enforcer: external`) runs under a job memory limit equal to `execution.memory_budget_mib`
    (the run checks the cgroup's memory.max and fails its budget check otherwise), and `execution.cpus` is the CPU
    allotment of every process of the cell. These override group and arm limits: they are the cell's identity."""
    out = {}
    if execution.get('budget_enforcer') == 'external':
        if not execution.get('memory_budget_mib'):
            raise PlanError('budget_enforcer external needs execution.memory_budget_mib')
        out['memory_mib'] = int(execution['memory_budget_mib'])
    if execution.get('cpus'):
        out['cpus'] = execution['cpus']
    return out


def identity(job, plan):
    """Everything experimentally meaningful about a job; its hash is the job id suffix."""
    return {'cell_id': job['cell_id'], 'config_sha256': job['config_sha256'], 'commit': plan['pipeline']['commit'],
            'environment': plan['environment']['key'],
            'inputs': {name: plan['inputs'][name]['sha256'] for name in sorted(job['inputs'])},
            'limits': job['limits'], 'nodes': job['nodes'], 'member_command': job.get('member_command'),
            'instrumentation': job.get('instrumentation', 'L1'),
            'label': job['label'], 'command': job['command'], 'verify': job['verify_command']}


def export_cells(kind, path, *, repo, python):
    """[(cell_id, exported job dict)] in the pipeline's deterministic order."""
    with tempfile.TemporaryDirectory(prefix='runner-export-') as tmp:
        out = Path(tmp) / 'jobs'
        res = subprocess.run([python, '-m', 'pipeline.bench', kind, path, '--export-jobs', str(out)], cwd=repo,
                             capture_output=True, text=True)
        if res.returncode:
            raise PlanError(f'pipeline export failed for {path}: {res.stderr.strip()[-2000:]}')
        ids = json.loads((out / 'jobs.json').read_text())['jobs']
        return [(cell, json.loads((out / f'{cell}.json').read_text())) for cell in ids]


def _command_cells(group, repo):
    """Cells of a `command` group: explicit id, hashed config files, intentional repeats."""
    name = group['name']
    if not group.get('id') or not str(group['id']).replace('-', '').replace('_', '').isalnum():
        raise PlanError(f'group {name}: command groups need an id (letters, digits, dash, underscore)')
    if not group.get('verify'):
        raise PlanError(f'group {name}: command groups need a verify command (exit 0 = verified)')
    files = {}
    for path in group.get('config_files') or []:
        if not (repo / path).is_file():
            raise PlanError(f'group {name}: config file {path} does not exist')
        files[path] = p.sha256_file(repo / path)
    repeats = group.get('repeats', 1)
    if not isinstance(repeats, int) or repeats < 1:
        raise PlanError(f'group {name}: repeats must be an integer >= 1')
    cells = []
    for r in range(repeats):
        cell_id = f"{group['id']}-r{r}" if repeats > 1 else group['id']
        config = {'kind': 'command', 'id': group['id'], 'repeat': r, 'config_files': files,
                  'command': group['command'], 'verify': group['verify'], 'arm': group.get('arm', group['id'])}
        cells.append((cell_id, {'runnable': True, 'reasons': [], 'config': config,
                                'config_sha256': p.sha256_bytes(p.canonical(config)), 'repeat': r}))
    return cells


def _order(jobs, spec):
    mode = (spec or {}).get('mode', 'plan')
    if mode not in ('plan', 'interleave'):
        raise PlanError("order.mode must be 'plan' or 'interleave'")
    rng = random.Random((spec or {}).get('seed', 0))
    remaining, done, out = list(jobs), set(), []
    while remaining:              # topological: 'plan' keeps submission order, 'interleave' is a seeded shuffle
        ready = [j for j in remaining if set(j['needs']) <= done]
        pick = ready[0] if mode == 'plan' else ready[rng.randrange(len(ready))]
        out.append(pick)
        done.add(pick['job_id'])
        remaining.remove(pick)
    return out


def build(submission_path, *, repo=REPO, python=None, allow_dirty=False, resume_from=()):
    python = python or sys.executable
    repo = Path(repo)
    submission_path = Path(submission_path)
    sub = yaml.safe_load(submission_path.read_text())
    if sub.get('schema') != 1:
        raise PlanError('submission: schema must be 1')
    if sub.get('settings') or sub.get('deadline') or sub.get('budget'):
        raise PlanError('settings, deadlines and budgets belong to the deployment, not to a plan')
    commit = _git(repo, 'rev-parse', 'HEAD')
    dirty = bool(_git(repo, 'status', '--porcelain'))
    if dirty and not allow_dirty:
        raise PlanError('the working tree is dirty; commit the pinned pipeline version first (or --allow-dirty for '
                        'local inspection only; dirty plans cannot be submitted)')
    defaults = sub.get('defaults') or {}
    base_limits = _limits(DEFAULT_LIMITS, defaults.get('limits'))
    base_retry = _retry(defaults.get('retry'))
    environment = sub.get('environment') or {}
    lock_sha256 = None
    try:
        if 'uv' in environment or 'requirements' not in environment:   # canonical: uv.lock dependency groups
            uv_env = environment.get('uv') or DEFAULT_UV
            groups = [str(x) for x in uv_env.get('groups') or []]
            only = bool(uv_env.get('only_groups', False))
            packages = envs.locked_requirements(repo, groups, only_groups=only)
            requirements = 'uv.lock: ' + ('only ' if only else 'core + ') + (', '.join(groups) or 'no groups')
            lock_sha256 = p.sha256_file(repo / 'uv.lock')
        else:                            # archived submissions: a pinned requirements file
            requirements = environment.get('requirements', DEFAULT_REQUIREMENTS)
            packages = envs.read_requirements(repo / requirements)
    except (OSError, envs.EnvError) as exc:
        raise PlanError(f'environment: {exc}') from None
    env_python = str(environment.get('python', DEFAULT_PYTHON))
    try:
        system_packages = envs.validate_system_packages(list(environment.get('system_packages') or []))
    except envs.EnvError as exc:
        raise PlanError(f'environment: {exc}') from None
    supported = list(sub.get('supported_executors') or ['local'])
    plan_inputs = {}
    for name, spec in sorted((sub.get('inputs') or {}).items()):
        try:
            plan_inputs[name] = inputs_mod.validate(name, dict(spec))
        except ValueError as exc:
            raise PlanError(str(exc)) from None
    plan = {'schema': p.PLAN_SCHEMA, 'protocol': p.PROTOCOL, 'name': sub['name'], 'description': sub.get('description'),
            'submission': {'path': str(submission_path.resolve().relative_to(repo.resolve()))
                           if submission_path.resolve().is_relative_to(repo.resolve()) else submission_path.name,
                           'sha256': p.sha256_file(submission_path)},
            'pipeline': {'commit': commit, 'dirty': dirty, 'contract': p.PIPELINE_CONTRACT},
            'environment': {'requirements': requirements, 'lock_sha256': lock_sha256, 'packages': packages,
                            'python': env_python,
                            'system_packages': system_packages,
                            'key': envs.env_key(packages, env_python, system_packages)},
            'supported_executors': supported, 'inputs': plan_inputs, 'order': sub.get('order') or {'mode': 'plan'},
            'resume_from': list(sub.get('resume_from') or []) + [u for u in resume_from
                                                                  if u not in (sub.get('resume_from') or [])],
            'test_faults': sub.get('test_faults') or {}}
    if set(plan['test_faults']) - {'coordinator_exit_after_verified', 'worker_exit_after_jobs'}:
        raise PlanError(f"test_faults: unknown keys {sorted(plan['test_faults'])}")
    jobs, by_group = [], {}
    for group in sub.get('groups') or []:
        name = group.get('name')
        if not name or name in by_group:
            raise PlanError('every group needs a unique name')
        kind = 'matrix' if 'matrix' in group else 'run' if 'config' in group else \
            'command' if 'command' in group else None
        if kind is None:
            raise PlanError(f'group {name}: give matrix, config or command')
        for needed in group.get('inputs') or []:
            if needed not in plan_inputs:
                raise PlanError(f'group {name}: unknown input {needed}')
        level = group.get('instrumentation', 'L1')
        if level not in INSTRUMENTATION:
            raise PlanError(f'group {name}: instrumentation must be one of {sorted(INSTRUMENTATION)}')
        nodes = group.get('nodes', 1)
        if not isinstance(nodes, int) or nodes < 1:
            raise PlanError(f'group {name}: nodes must be an integer >= 1')
        if nodes > 1 and kind != 'command':
            raise PlanError(f'group {name}: pipeline.bench has no multi-node execution contract yet; distributed '
                            'experiments use a command group with nodes and member_command')
        limits = _limits(base_limits, group.get('limits'))
        by_arm = group.get('limits_by_arm') or {}
        retry = _retry({**base_retry, **(group.get('retry') or {})})
        refused_policy = group.get('refused', 'record')
        if refused_policy not in ('record', 'skip'):
            raise PlanError(f'group {name}: refused must be record or skip')
        if kind == 'command':
            cells, source = _command_cells(group, repo), {'kind': 'command'}
        else:
            path = group['matrix' if kind == 'matrix' else 'config']
            if not (repo / path).is_file():
                raise PlanError(f'group {name}: {path} does not exist in the repository')
            cells = export_cells(kind, path, repo=repo, python=python)
            source = {'kind': kind, 'path': path, 'sha256': p.sha256_file(repo / path)}
        unknown_arms = set(by_arm) - {j['config']['arm'] for _, j in cells}
        if unknown_arms:
            raise PlanError(f'group {name}: limits_by_arm names arms not in the group: {sorted(unknown_arms)}')
        if group.get('only'):
            missing = set(group['only']) - {c for c, _ in cells}
            if missing:
                raise PlanError(f'group {name}: unknown cells {sorted(missing)}')
            cells = [(c, j) for c, j in cells if c in group['only']]
        if group.get('arms'):
            cells = [(c, j) for c, j in cells if j['config']['arm'] in group['arms']]
        wave_of = {}
        for index, arms in enumerate(group.get('waves') or []):
            for arm in arms:
                if arm in wave_of:
                    raise PlanError(f'group {name}: arm {arm} appears in two waves')
                wave_of[arm] = index
        if wave_of and {j['config']['arm'] for _, j in cells} - set(wave_of):
            raise PlanError(f'group {name}: arms {sorted({j["config"]["arm"] for _, j in cells} - set(wave_of))} '
                            'are not in any wave')
        group_jobs = []
        for cell_id, exported in cells:
            if not exported['runnable'] and refused_policy == 'skip':
                continue
            arm = exported['config']['arm']
            execution = exported['config'].get('execution') or {}
            if kind != 'command' and exported['runnable'] and execution.get('executor') not in supported:
                raise PlanError(f"group {name}: cell {cell_id} needs pipeline executor "
                                f"{execution.get('executor')!r}; the workers provide {supported} (unsupported "
                                'configurations fail at submission)')
            if kind == 'command':
                command = [str(x).replace('{repeat}', str(exported['repeat'])) for x in group['command']]
                verify = [str(x).replace('{repeat}', str(exported['repeat'])) for x in group['verify']]
            else:
                command = ['{python}', '-m', 'pipeline.bench', kind, source['path'], '--only', cell_id,
                           '--results', '{results}']
                verify = VERIFY_BENCH
            job = {'cell_id': cell_id, 'config_sha256': exported['config_sha256'], 'arm': arm,
                   'family': exported['config'].get('family'), 'group': name, 'label': None, 'expect': None,
                   'kind': 'command' if kind == 'command' else 'bench', 'source': source,
                   'config': exported['config'], 'command': command, 'verify_command': verify,
                   'result_dir': group.get('result_dir'),
                   'expected_disposition': 'run' if exported['runnable'] else 'refused',
                   'refusal_reasons': exported['reasons'], 'inputs': sorted(group.get('inputs') or []),
                   'limits': _limits(limits, by_arm.get(arm), cell_limits(execution)), 'retry': retry, 'nodes': nodes,
                   'member_command': group.get('member_command'), 'workers': group.get('workers'),
                   'instrumentation': level,
                   'wave': wave_of.get(arm, 0)}
            job['job_id'] = p.job_id(cell_id, identity(job, plan))
            group_jobs.append(job)
        for job in group_jobs:
            job['needs'] = [other['job_id'] for other in group_jobs if other['wave'] < job['wave']]
        by_group[name] = group_jobs
        jobs += group_jobs
    for probe in sub.get('probes') or []:
        label, group = probe.get('label'), probe.get('group')
        if not label or group not in by_group:
            raise PlanError('every probe needs a label and an existing group')
        if probe.get('expect') not in PROBE_EXPECT:
            raise PlanError(f'probe {label}: expect must be one of {PROBE_EXPECT}')
        candidates = [j for j in by_group[group] if j['label'] is None and
                      (probe.get('arm') is None or j['arm'] == probe['arm'])]
        index = probe.get('index', 0)
        if not 0 <= index < len(candidates):
            raise PlanError(f'probe {label}: no cell {index} of arm {probe.get("arm")} in group {group}')
        job = copy.deepcopy(candidates[index])
        job.update(label=label, expect=probe['expect'], needs=[], limits=_limits(job['limits'], probe.get('limits')),
                   retry=_retry({'max_attempts': 1, 'retry_on': [], **(probe.get('retry') or {})}))
        job['job_id'] = p.job_id(job['cell_id'], identity(job, plan))
        jobs.append(job)
    ids = [j['job_id'] for j in jobs]
    if len(set(ids)) != len(ids):
        raise PlanError('two jobs resolve to the same job id (identical experiment listed twice)')
    if not jobs:
        raise PlanError('the submission produces no jobs')
    plan['jobs'] = _order(jobs, plan['order'])
    return plan


def write(plan, path):
    data = p.dumps(plan)
    Path(path).write_bytes(data)
    return p.sha256_bytes(data)


def load(data, expected_sha256=None):
    """Parse plan bytes; check the pinned hash and internal consistency (ids, dependencies, order)."""
    if expected_sha256 and p.sha256_bytes(data) != expected_sha256:
        raise PlanError(f'plan SHA-256 {p.sha256_bytes(data)} differs from the pinned {expected_sha256}')
    plan = p.loads(data)
    if plan.get('schema') != p.PLAN_SCHEMA:
        raise PlanError('unsupported plan schema')
    seen = set()
    for job in plan['jobs']:
        if not set(job['needs']) <= seen:
            raise PlanError(f"job {job['job_id']}: a dependency is missing or ordered after it")
        if job['job_id'] != p.job_id(job['cell_id'], identity(job, plan)):
            raise PlanError(f"job {job['job_id']}: id does not match its content")
        seen.add(job['job_id'])
    environment = plan['environment']
    if envs.env_key(environment['packages'], environment['python'], environment.get('system_packages') or ()) != \
            environment['key']:
        raise PlanError('environment key does not match its packages')
    return plan
