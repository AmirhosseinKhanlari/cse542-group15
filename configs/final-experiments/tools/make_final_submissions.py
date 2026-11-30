"""Scheduler submissions and deployments for the pipeline workstream's FINAL matrices (configs/bench/final/), from its
machine-readable inventory (configs/bench/final/inventory.json). Deterministic; rerun after any inventory change.

    python configs/final-experiments/tools/make_final_submissions.py [--check]

Writes configs/final-experiments/final/{submissions,aws}/*.yaml and final/summary.json (cells, node-hours and
per-worker load by tier). --check only verifies that the written files are current.

Mapping rules (integration decisions; docs: configs/final-experiments/final/README.md):
* every comparison of a family runs on ONE pinned worker (matched hardware); the first cell of a workload builds the
  workload and its model on that worker (artifacts persist per checkout); ordinary cells are interleaved (seeded),
  memory-budget cells are separate submissions queued after them so their artifacts are pre-staged;
* E3 (5 CPUs per cell) runs on c7i.2xlarge, split by batch size (500 / 5,000) across two workers; comparisons are
  within a batch size; every other family runs on m7i.large (2 vCPU = execution.cpus 2);
* one guest environment for every final cell (guest pins + faiss-cpu + pyspark, OpenJDK 17), so environments never
  differ between compared cells;
* cells the pipeline refuses for a missing native retrieval adapter are skipped (blocked; listed in the summary);
  retraining cells (draft pre-registration) go only into the post-freeze submission, never unblocked here;
* the Spark standalone cluster (E3 B1d, 1+1 and 1+3 nodes) is a scheduler gang `command` group per cell (P2): it
  needs a security group allowing traffic between gang members, which the run-scoped no-inbound group does not.
"""
import argparse
import collections
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
INVENTORY = ROOT / 'configs/bench/final/inventory.json'
OUT = ROOT / 'configs/final-experiments/final'
XS = {'kind': 'object', 'sha256': 'b8292b4033a2f2a11945a8206e0cd9ccf8842e1ac07a6b95c334ca2eae570fdd',
      'uri': 's3://cse542-g15/datasets/cesnet-tls22/v1/raw/CESNET-TLS22-XS.h5',
      'dest': 'results/inputs/raw/CESNET-TLS22-XS.h5'}
ENVIRONMENT = {'requirements': 'configs/archive/environments/requirements-guest-m6.txt', 'python': '3.12',
               'system_packages': ['openjdk-17-jre-headless']}
RETRY = {'max_attempts': 2, 'retry_on': ['lost', 'infrastructure', 'corrupt']}
PRICES = {'m7i.large': (0.1008, 7680, 2), 'm7i-flex.large': (0.09576, 7680, 2), 'c7i.2xlarge': (0.357, 14336, 8), 't3.small': (0.0208, None, 2)}
B500, B5000 = 'configs/workloads/cesnet-final-s0.yaml', 'configs/workloads/cesnet-final-s0-b5000.yaml'

# (submission, deployment, worker, matrix, filters); filters: arms, workload (axis value), refused policy, waves
PLAN = [
    # ---------------------------------------------------------------- P0: essential systems results
    ('final-p0-systems', 'final-systems', 'w1', 'e1-ingestion', {}),
    ('final-p0-budget', 'final-systems', 'w1', 'e2-memory-budget', {'arms': ['B0', 'B1']}),
    ('final-p0-systems', 'final-systems', 'w2', 'e4-retrieval-baseline', {}),
    ('final-p0-systems', 'final-systems', 'w2', 'e4-retrieval', {'refused': 'skip'}),
    ('final-p0-systems', 'final-systems', 'w3', 'e7-diagnostics', {}),
    ('final-p0-systems', 'final-systems', 'w3', 'e6-scalability', {'arms': ['B0', 'B1']}),
    ('final-p0-aggregation', 'final-aggregation', 'w1', 'e3-aggregation-baselines', {'workload': B500}),
    ('final-p0-aggregation', 'final-aggregation', 'w1', 'e3-aggregation-mergeable', {'workload': B500}),
    ('final-p0-aggregation', 'final-aggregation', 'w2', 'e3-aggregation-baselines', {'workload': B5000}),
    ('final-p0-aggregation', 'final-aggregation', 'w2', 'e3-aggregation-mergeable', {'workload': B5000}),
    # sequential offline-bins baseline (inline executor): matched baseline for B1m process speedup (final review G1)
    ('final-p0-aggregation', 'final-aggregation', 'w1', 'e3-aggregation-inline', {'workload': B500}),
    ('final-p0-aggregation', 'final-aggregation', 'w2', 'e3-aggregation-inline', {'workload': B5000}),
    # ---------------------------------------------------------------- P1: Spark local queued behind P0 (same instances);
    # batch 500 trimmed to 4 cores (the per-batch framework overhead dominates; final review)
    ('final-p1-aggregation', 'final-aggregation', 'w1', 'e3-aggregation-spark-local',
     {'workload': B500, 'axes': {'psi_aggregation.spark.cores': 4}}),
    ('final-p1-aggregation', 'final-aggregation', 'w2', 'e3-aggregation-spark-local', {'workload': B5000}),
    # ---------------------------------------------------------------- P1 systems: own deployment (self-contained families)
    ('final-p1-systems', 'final-p1', 'w1', 'e2-label-store', {}),
    ('final-p1-systems', 'final-p1', 'w1', 'e4b-train-size-b0', {}),
    ('final-p1-systems', 'final-p1', 'w1', 'e4-retrieval-s1', {}),      # PSI + kNN offline analysis (S1)
    ('final-p1-budget', 'final-p1', 'w2', 'e4b-fixed-memory', {'refused': 'skip'}),
    # ---------------------------------------------------------------- after the pre-registration is frozen
    ('final-retraining', 'final-retraining', 'w1', 'e5-retraining-s0', {}),
    ('final-retraining', 'final-retraining', 'w1', 'e5-trigger-s0', {'waves': [['B2', 'B3'], ['B2r']]}),
    ('final-retraining', 'final-retraining', 'w1', 'e5-trigger-s0-b2r-seeds', {'waves': [['B3'], ['B2r']]}),
    ('final-retraining', 'final-retraining', 'w2', 'e5-retraining-s1',
     {'waves': [['B0', 'B-orc', 'B2', 'B3'], ['B2r']]}),
    ('final-retraining', 'final-retraining', 'w2', 'e5-gate-s1', {}),
    ('final-retraining', 'final-retraining', 'w3', 'e6-scalability', {'arms': ['B3']}),
    ('final-retraining', 'final-retraining', 'w3', 'e6-retraining-scale', {}),
    ('final-retraining', 'final-retraining', 'w3', 'e7-diagnostics-retraining', {}),
    ('final-retraining-budget', 'final-retraining', 'w3', 'e2-memory-budget', {'arms': ['B3', 'B4']}),
    ('final-retraining-budget', 'final-retraining', 'w3', 'e4b-fixed-memory-retraining', {}),
]
# Instance types: the AWS account is on the Free plan (2026-11-30, owner decision: stay on it), which launches only
# free-tier-eligible types, so every 2-vCPU deployment uses m7i-flex.large (flex: sustained full CPU not guaranteed;
# the job envelopes record host steal and cpu.stat throttling). final-aggregation (c7i.2xlarge, 5-CPU E3 cells) has no
# eligible equivalent and is DEFERRED (not launchable on this plan).
# max_cost_usd: the scheduler's own estimate at the full timebox (python -m scheduler.aws --config CFG estimate), rounded
# up. Owner-approved aggregate authorization: $35, of which about $10 is reserved for recovery and reruns.
DEPLOYMENTS = {
    'final-systems-p0': {'max_cost_usd': 2.3, 'workers': {'w1': 'm7i-flex.large', 'w2': 'm7i-flex.large', 'w3': 'm7i-flex.large'}, 'root_gib': 60,
                         'submissions': ['final-p0-systems', 'final-p0-budget']},
    'final-p1': {'max_cost_usd': 2.4, 'workers': {'w1': 'm7i-flex.large', 'w2': 'm7i-flex.large'}, 'root_gib': 60,
                 'submissions': ['final-p1-systems', 'final-p1-budget']},
    'final-aggregation': {'max_cost_usd': 6.9, 'workers': {'w1': 'c7i.2xlarge', 'w2': 'c7i.2xlarge'}, 'root_gib': 60,
                          'submissions': ['final-p0-aggregation', 'final-p1-aggregation']},
    'final-retraining': {'max_cost_usd': 3.7, 'workers': {'w1': 'm7i-flex.large', 'w2': 'm7i-flex.large', 'w3': 'm7i-flex.large'}, 'root_gib': 60,
                         'submissions': ['final-retraining', 'final-retraining-budget']},
    'final-spark-cluster': {'max_cost_usd': 1.8, 'workers': {f'w{i}': 'm7i-flex.large' for i in range(1, 5)}, 'root_gib': 60,
                            'submissions': ['final-p2-spark-cluster']},
}
TIER = {'final-p0-systems': 'P0', 'final-p0-budget': 'P0', 'final-p1-budget': 'P1',
        'final-retraining-budget': 'P0-after-freeze', 'final-p0-aggregation': 'P0', 'final-p1-systems': 'P1',
        'final-p1-aggregation': 'P1', 'final-retraining': 'P0-after-freeze', 'final-p2-spark-cluster': 'P2'}


def selected(cells, matrix, f):
    out = [c for c in cells if c['matrix'] == matrix]
    if f.get('arms'):
        out = [c for c in out if c['arm'] in f['arms']]
    if f.get('workload'):
        out = [c for c in out if c['axes'].get('workload.spec') == f['workload']]
    for key, value in (f.get('axes') or {}).items():
        out = [c for c in out if c['axes'].get(key) == value]
    return out


def group(matrix_file, name, worker, chosen, all_in_matrix, f):
    runtime = max(c['limits']['runtime_seconds'] for c in chosen)
    memory = collections.defaultdict(int)
    for c in chosen:
        memory[c['arm']] = max(memory[c['arm']], c['limits']['memory_mib'])
    g = {'name': name, 'matrix': matrix_file, 'inputs': ['xs-raw'], 'workers': [worker],
         'limits': {'runtime_seconds': runtime}, 'limits_by_arm': {a: {'memory_mib': m} for a, m in sorted(memory.items())}}
    if f.get('arms'):
        g['arms'] = f['arms']
    if f.get('workload') or f.get('axes'):
        g['only'] = sorted(c['cell_id'] for c in chosen)
    if f.get('refused'):
        g['refused'] = f['refused']
    if f.get('waves'):
        g['waves'] = f['waves']
    return g


SPARK_CLUSTER = {'workload.spec': B5000, 'run.repeat': 0}   # P2-minimal: 2 gangs (1+1, 1+3) at 5,000-flow batches


def spark_cluster_cells(cells):
    return [c for c in cells if c['matrix'] == 'e3-aggregation-spark-cluster'
            and all(c['axes'].get(k) == v for k, v in SPARK_CLUSTER.items())]


def spark_cluster_groups(cells):
    """One gang command group per standalone-cluster cell: rank 0 starts the master and runs the cell; ranks
    1..W run a Spark worker attached to {primary_host}. PYTHON is the job's environment Python (the scripts default
    to the system python3, which has no pyspark)."""
    out = []
    for c in sorted(spark_cluster_cells(cells), key=lambda c: c['cell_id']):
        workers = c['axes']['psi_aggregation.spark.workers']
        out.append({'name': c['cell_id'], 'id': c['cell_id'], 'nodes': 1 + workers, 'inputs': ['xs-raw'],
                    'command': ['env', 'PYTHON={python}', 'bash', 'scripts/spark_gang_primary.sh', str(workers), '--',
                                '{python}', '-m', 'pipeline.bench', 'matrix', c['matrix_file'], '--only', c['cell_id'],
                                '--results', '{results}'],
                    'member_command': ['env', 'PYTHON={python}', 'bash', 'scripts/spark_gang_member.sh',
                                       '{primary_host}', '2', '3g'],
                    'verify': ['{python}', '-m', 'pipeline.bench', 'verify', '{results}/' + c['cell_id']],
                    'config_files': [c['matrix_file'], 'scripts/spark_gang_primary.sh', 'scripts/spark_gang_member.sh'],
                    'limits': {'cpus': 2, 'memory_mib': c['limits']['memory_mib'],
                               'runtime_seconds': c['limits']['runtime_seconds']}})
    return out


# EC2 positive control for job-level OOM classification (final review G3): a copy of the first B0 budget cell under
# 128 MiB; it runs last on w1 (plan order), after the workload and model exist (EC2 B0 10K job peak: 235 MiB).
PROBES = {'final-p0-budget': [{'label': 'oom-probe-ec2', 'group': 'e2-memory-budget-b0-b1', 'arm': 'B0', 'index': 0,
                               'limits': {'memory_mib': 128}, 'expect': 'oom'}]}


def submission(name, groups, note):
    # memory-budget submissions keep plan order and are queued after the ordinary ones of their deployment (the
    # coordinator assigns by queue sequence, then plan order; one job per worker), so every budget cell finds its
    # workload and model pre-staged on its pinned worker. Ordinary cells are interleaved (seeded) so that repeats
    # and arms are not run in blocks.
    order = {'mode': 'plan'} if name.endswith('-budget') else {'mode': 'interleave', 'seed': 542}
    return {'schema': 1, 'name': name,
            'description': f'{note} Generated by configs/final-experiments/tools/make_final_submissions.py from '
                           'configs/bench/final/inventory.json.',
            'defaults': {'limits': {'memory_mib': 3072, 'cpus': 2, 'runtime_seconds': 3600}, 'retry': RETRY},
            'environment': ENVIRONMENT, 'supported_executors': ['local'], 'order': order,
            'inputs': {'xs-raw': XS}, 'groups': groups, **({'probes': PROBES[name]} if name in PROBES else {})}


def deployment(name, spec, minutes, cost_cap):
    workers = [{'id': w, 'instance_type': t, 'hourly_price_usd': PRICES[t][0], 'root_volume_gib': spec['root_gib'],
                'memory_mib': PRICES[t][1]} for w, t in spec['workers'].items()]
    return {'schema': 1,
            'price_source': 'AWS Pricing API, us-east-2 Linux on-demand shared tenancy (m7i.large read 2026-11-29)',
            'run': {'region': 'us-east-2', 'availability_zone': 'us-east-2a', 'ami': 'ami-09cdee81def788c75',
                    'subnet': 'subnet-071a93578f3ef03ae', 'security_group': 'RUN-SCOPED (create per run; see README)',
                    'key_name': None, 'iam_instance_profile': 'cse542-ec2', 'project_tag': 'cse542-pipeline-runner',
                    'purchase_option': 'on-demand', 's3_bucket': 'cse542-g15', 's3_prefix': 'results/pipeline_runner',
                    'max_runtime_minutes': minutes, 'termination_grace_minutes': 5, 'max_restarts': 5,
                    'max_cost_usd': cost_cap, 'ancillary_allowance_usd': 0.5, 'launch_enabled': False},
            'coordinator': {'instance_type': 't3.small', 'hourly_price_usd': PRICES['t3.small'][0],
                            'root_volume_gib': 20},
            'workers': workers,
            'volume': {'type': 'gp3', 'iops': 3000, 'throughput_mib_s': 125, 'encrypted': True,
                       'price_gib_month_usd': 0.08},
            'public_ipv4_usd_per_hour': 0.005,
            'deployment': {'poll_seconds': 10, 'heartbeat_seconds': 30, 'worker_stale_seconds': 300,
                           'coordinator_lost_seconds': 1200, 'attempt_allowance_seconds': 1800,
                           'finalize_reserve_seconds': 900, 'stop_wait_seconds': 300, 'idle_shutdown_seconds': 0,
                           'log_upload_seconds': 60, 'checkpoint_seconds': 60, 'sample_seconds': 1.0},
            'submissions': [f'configs/final-experiments/final/submissions/{s}.yaml' for s in spec['submissions']]}


def build():
    inv = json.loads(INVENTORY.read_text())
    cells = inv['cells']
    subs = collections.defaultdict(list)
    load = collections.defaultdict(float)          # (deployment, worker, tier) -> estimated node-hours
    counted = collections.Counter()
    used = set()
    for sub, dep, worker, matrix, f in PLAN:
        chosen_all = selected(cells, matrix, f)
        run = [c for c in chosen_all if c['readiness'] in ('ready', 'blocked_preregistration')
               and not (f.get('refused') == 'skip' and c['readiness'] != 'ready')]
        matrix_file = chosen_all[0]['matrix_file']
        name = matrix + (f"-{'b500' if f['workload'] == B500 else 'b5000'}" if f.get('workload') else '') + \
            (f"-{'-'.join(f['arms']).lower()}" if f.get('arms') else '')
        subs[sub].append(group(matrix_file, name, worker, run, chosen_all, f))
        for c in run:
            load[(dep, worker, TIER[sub])] += c['estimated_runtime_seconds'] / 3600
            counted[(TIER[sub], c['readiness'])] += 1
            used.add(c['cell_id'])
    gang = spark_cluster_groups(cells)
    subs['final-p2-spark-cluster'] = gang
    for c in spark_cluster_cells(cells):
        if True:
            load[('final-spark-cluster', 'gang', 'P2')] += c['estimated_runtime_seconds'] * c['topology']['nodes'] / 3600
            counted[('P2', c['readiness'])] += 1
            used.add(c['cell_id'])
    blocked = collections.Counter((c['matrix'], c['readiness']) for c in cells if c['cell_id'] not in used)
    notes = {'final-p0-systems': 'P0 systems: E1 ingestion, E2b budgets (B0/B1), E4 FAISS vs R0, E6 scalability (B0/B1), '
                                 'E7 observer overhead.',
             'final-p0-aggregation': 'P0 PSI aggregation: E3 sequential vs mergeable, split by batch size.',
             'final-p0-budget': 'P0 memory budgets: E2b B0/B1 at 192-1,024 MiB (queued after final-p0-systems: '
                                'artifacts pre-staged on w1 by E1).',
             'final-p1-budget': 'P1: E4b fixed 1,024 MiB x forest capacity x model seeds 42-44, FAISS only (whole-job '
                                'feasibility: forests are trained inside the budgeted job).',
             'final-retraining-budget': 'Post-freeze memory budgets with retraining: E2b B3/B4, E4b retraining '
                                        '(queued after final-retraining; refused until the freeze).',
             'final-p1-systems': 'P1: E2a label store memory vs disk; E4b TRAIN 400K frozen-model quality (B0, 3 seeds); '
                                 'E4 passive FAISS familiarity on S1 folds 0-4 (PSI + kNN offline analysis).',
             'final-p1-aggregation': 'P1: E3 B1d Spark local mode (single instance; not distributed); queued behind '
                                     'final-p0-aggregation on the same instances.',
             'final-retraining': 'Post-freeze: every retraining cell (E5, E2b/E4b/E6/E7 retraining); refused by the '
                                 'pipeline until configs/bench/preregistration.yaml is frozen.',
             'final-p2-spark-cluster': 'P2-minimal: E3 B1d on a static Spark standalone cluster, 5,000-flow batches, '
                                       'rep 0 (gangs of 2 and 4 nodes); '
                                       'needs a security group that allows traffic between gang members.'}
    files, summary_loads = {}, {}
    for name, groups in subs.items():
        files[f'submissions/{name}.yaml'] = submission(name, groups, notes[name])
    per_worker = collections.defaultdict(float)                  # (deployment, worker, tier) -> hours
    for (dep, worker, tier), h in load.items():
        per_worker[(dep, worker, tier)] += h
    for dep, spec in DEPLOYMENTS.items():
        tiers = {TIER[s] for s in spec['submissions']}
        base = dep.replace('-p0', '')
        loads = collections.defaultdict(float)
        for (d, w, t), h in per_worker.items():
            if d == base and t in tiers:
                loads[w] += h
        if dep == 'final-spark-cluster':        # 4-node gangs run alone; two 2-node gangs share the 4 workers
            gang = spark_cluster_cells(cells)
            loads = {'gang': sum(c['estimated_runtime_seconds'] / 3600 * (1 if c['topology']['nodes'] == 4 else 0.5)
                                 for c in gang)}
        busiest = max(loads.values() or [1])
        # 2.5 x the busiest worker's estimate + boot/finalize; every job also has its own runtime limit
        # (3 x its estimate + 15 min), so this bounds the deployment, not the jobs
        minutes = spec.get('minutes') or int(max(150, 60 * 2.5 * busiest + 45))
        summary_loads[dep] = {'busiest_worker_hours': round(busiest, 2), 'timebox_minutes': minutes,
                              'hourly_usd': None}
        hourly = PRICES['t3.small'][0] + sum(PRICES[t][0] for t in spec['workers'].values())
        cap = spec.get('max_cost_usd') or round(hourly * minutes / 60 * 1.25 + 1, 0)
        summary_loads[dep].update(hourly_usd=round(hourly, 4), expected_usd=round(hourly * (busiest + 0.3), 2),
                                  expected_elapsed_hours=round(busiest + 0.3, 2), max_cost_usd=cap)
        files[f'aws/{dep}.yaml'] = deployment(dep, spec, minutes, cap)
    summary = {
        'generated_from': 'configs/bench/final/inventory.json',
        'cells_by_tier_and_readiness': {f'{t} / {r}': n for (t, r), n in sorted(counted.items())},
        'not_scheduled': {f'{m} / {r}': n for (m, r), n in sorted(blocked.items())},
        'estimated_node_hours_by_worker': {f'{d} {w} {t}': round(h, 2) for (d, w, t), h in sorted(load.items())},
        'deployments': summary_loads,
        'estimate_basis': 'pipeline workstream laptop rates (inventory rates_used); sizing only, not results',
    }
    files['summary.json'] = summary
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    stale = []
    for rel, body in build().items():
        path = OUT / rel
        text = (json.dumps(body, indent=1) + '\n' if rel.endswith('.json') else
                '# GENERATED by configs/final-experiments/tools/make_final_submissions.py: do not edit.\n'
                + yaml.safe_dump(body, sort_keys=False, width=120))
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(rel)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(rel)
    if stale:
        raise SystemExit(f'stale: {stale}')


if __name__ == '__main__':
    main()
