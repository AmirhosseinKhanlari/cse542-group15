"""Machine-readable inventory of the final experiment matrices (configs/bench/final/*.yaml) for the AWS launch package.

Every cell comes from the pipeline's own expansion (`pipeline.bench.registry.expand`), so ids, configuration hashes
and refusals are exactly what `python -m pipeline.bench matrix ... --export-jobs` produces. Per cell: experiment
family (E1-E7), purpose, arm, axes, readiness, dependencies (pre-registration, calibration admission, matched B3 cell,
retrieval adapters, JVM, Spark gang), required inputs (raw source, workload recipe), topology (nodes), proposed
resource limits (CPUs, memory, runtime) and an estimated runtime. Estimates use the M4-M6 engineering rates below
(laptop Linux container, one thread): they size limits and budgets, they are not results.

    python -m experiments.final_inventory --out configs/bench/final/inventory.json
"""
import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

from pipeline.bench.registry import expand, load_yaml
from pipeline.provenance import REPO
from pipeline.workload import manifest as mf
from pipeline.workload import spec as spec_mod

# Engineering rates (seconds of CPU per flow in the steady online phase, single thread; M4-M6 evidence)
RATES = {'B0': 16e-6, 'B0L': 17e-6, 'B1': 30e-6, 'R0': 30e-6,
         'B1m:memory': 70e-6, 'B1m:bins': 35e-6, 'B1m:store': 80e-6}
SPARK_SECONDS_PER_BATCH = 0.5               # m6: one Spark job per batch, local mode (~0.45-0.55 s); cluster assumed equal
FAISS_SECONDS_PER_QUERY_PER_REF_ROW = 80e-6 / 20_000   # m6: ~80 us per query against 20K REF rows (exhaustive)
FIT_SECONDS_PER_TRAIN_ROW = 55e-6           # m5 pilot: 2.2 s / 40K, 8.6 s / 160K, 22 s / 400K (20 trees)
FIXED_SECONDS = 120                          # phase processes, load, calibration (reused), evaluation
FAMILY_OF = {'e1': 'E1 ingestion and preparation', 'e2': 'E2 memory management', 'e3': 'E3 aggregation',
             'e4': 'E4 retrieval integration', 'e4b': 'E4b fixed total memory', 'e5': 'E5 retraining and validation',
             'e6': 'E6 end-to-end scalability', 'e7': 'E7 diagnostics'}


def stream_rows(spec):
    return spec['roles']['STREAM'].get('cap')


def estimate(cell, spec):
    arm = cell['arm']
    flows = stream_rows(spec) or 4_821_414
    agg = cell.get('psi_aggregation_mode', 'sequential')
    if arm == 'B1m':
        key = f"B1m:{cell['psi_aggregation']['source']}"
    elif arm == 'B1d':
        key = f"B1d:{(cell['psi_aggregation'].get('spark') or {}).get('topology', 'local')}"
    elif arm == 'Rk':
        key = 'Rk:faiss' if cell['retrieval']['backend'] == 'faiss' else 'Rk:other'
    else:
        key = arm if arm in RATES else 'B1'
    if key.startswith('B1d'):
        rate = RATES['B1'] + SPARK_SECONDS_PER_BATCH / spec['batches']['flows']
    elif key == 'Rk:faiss':
        rate = RATES['B1'] + FAISS_SECONDS_PER_QUERY_PER_REF_ROW * spec['reference']['rows']
    elif key == 'Rk:other':                  # unknown until the adapter exists: assume the FAISS cost (upper bound)
        rate = RATES['B1'] + FAISS_SECONDS_PER_QUERY_PER_REF_ROW * spec['reference']['rows']
    else:
        rate = RATES.get(key, RATES['B1'])
    seconds = FIXED_SECONDS + flows * rate
    if cell['components']['retraining']['enabled']:
        train = spec['roles']['TRAIN']['cap']
        batches = flows / spec['batches']['flows']
        cooldown = max(1, round(0.5 * batches / 7))
        fits = {'B2': 6, 'B-orc': 1}.get(arm, max(1, int(batches / cooldown)))
        seconds += fits * FIT_SECONDS_PER_TRAIN_ROW * train * 1.15 + 60       # refits + evaluation re-prediction
    return int(seconds)


def readiness(cell, reasons):
    deps, status = [], 'ready'
    text = ' '.join(reasons)
    if 'pre-registration is not frozen' in text:
        deps.append('frozen pre-registration (configs/bench/preregistration.yaml status: frozen)')
        status = 'blocked_preregistration'
    if 'not integrated in this repository' in text:
        deps.append(f"retrieval adapter for backend {cell['retrieval']['backend']} (retrieval workstream)")
        status = 'blocked_dependency'
    if cell['components']['retraining'].get('trigger') == 'drift' and cell['purpose'] == 'final':
        deps.append('drift calibration admission at run time (HOLD-null rate <= 1.5 x alpha); refused cell if not')
    if cell['components']['retraining'].get('trigger') == 'random_matched':
        deps.append('the matched B3 cell (same matrix and axes) must be complete first (scheduler wave)')
    if cell.get('psi_aggregation_mode') == 'distributed':
        deps.append('a JVM (OpenJDK 17) and pyspark==4.0.1 in the guest environment')
        if (cell['psi_aggregation'].get('spark') or {}).get('topology') == 'standalone':
            deps.append('a static Spark standalone cluster started by a scheduler gang job (SPARK_MASTER_URL)')
            if status == 'ready':
                status = 'blocked_scheduler_change'
    if cell['components']['retrieval']['enabled'] and cell['retrieval']['backend'] == 'faiss':
        deps.append('faiss-cpu==1.12.0 in the guest environment')
    if cell['execution'].get('budget_enforcer') == 'external':
        deps.append(f"scheduler job memory limit = {cell['execution']['memory_budget_mib']} MiB (verified via memory.max)")
    if not reasons and status == 'ready' and cell['purpose'] != 'final':
        status = 'ready_engineering'
    return status, deps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    generator = mf.generator_code()['sha256']
    cells_out, workloads, experiments = [], {}, []
    for path in sorted(glob.glob(str(REPO / 'configs/bench/final/e*.yaml'))):
        matrix = load_yaml(path)
        _, cells = expand(path, conditions={})
        family = FAMILY_OF[Path(path).stem.split('-')[0]]
        meta = matrix.get('experiment') or {}
        first = len(cells_out)
        for cell in cells:
            spec_path = cell['workload']['spec']
            spec = spec_mod.load(REPO / spec_path)
            wid = mf.workload_id(spec, spec['dataset']['source_sha256'], generator)
            workloads[wid] = {'spec': spec_path, 'workload_id': wid, 'stream_rows': stream_rows(spec),
                              'train_rows': spec['roles']['TRAIN']['cap'], 'batch_flows': spec['batches']['flows'],
                              'reference_rows': spec['reference']['rows']}
            status, deps = readiness(cell, cell['disposition']['reasons'])
            est = estimate(cell, spec)
            spark = (cell.get('psi_aggregation') or {}).get('spark') or {}
            nodes = 1 + int(spark.get('workers', 0)) if spark.get('topology') == 'standalone' else 1
            memory = cell['execution'].get('memory_budget_mib') or (
                4096 if cell['components']['retraining']['enabled'] else 3072)
            cells_out.append({
                'experiment_family': family, 'matrix': matrix['name'], 'matrix_file': str(Path(path).relative_to(REPO)),
                'results_root': matrix.get('results'), 'cell_id': cell['cell_id'], 'config_sha256': cell['config_sha256'],
                'arm': cell['arm'], 'pipeline_family': cell['family'], 'purpose': cell['purpose'],
                'axes': {k: v for k, v in cell['axes'].items() if k != 'arm'},
                'readiness': status, 'refusal_reasons': cell['disposition']['reasons'], 'dependencies': deps,
                'required_inputs': {'raw_source': {'path': 'results/inputs/raw/CESNET-TLS22-XS.h5',
                                                   'sha256': spec['dataset']['source_sha256']},
                                    'workload': {'workload_id': wid, 'spec': spec_path,
                                                 'recipe': f's3://cse542-g15/datasets/cesnet-tls22/v1/pipeline/{wid}/recipe.json',
                                                 'dest': f'results/bench/artifacts/workloads/{wid}'},
                                    'model': 'content-addressed (results/bench/artifacts/models/<model_key>): trained '
                                             'by the first cell of a workload on the target platform, staged for the rest'},
                'topology': {'nodes': nodes, 'kind': 'spark-standalone-gang' if nodes > 1 else 'single-node'},
                'limits': {'cpus': cell['execution'].get('cpus') or 1, 'memory_mib': memory,
                           'runtime_seconds': int(3 * est + 900)},
                'estimated_runtime_seconds': est,
                'repetition': cell['run'].get('repeat'), 'model_seed': cell['model']['seed'],
                'command': ['{python}', '-m', 'pipeline.bench', 'matrix', str(Path(path).relative_to(REPO)), '--only',
                            cell['cell_id'], '--results', '{results}'],
                'verify': ['{python}', '-m', 'pipeline.bench', 'verify', '{cell_dir}']})
        mine = cells_out[first:]
        experiments.append({
            'experiment_family': family, 'matrix': matrix['name'], 'matrix_file': str(Path(path).relative_to(REPO)),
            'hypothesis': meta.get('hypothesis'), 'comparison_arms': meta.get('comparison_arms'),
            'controlled_variables': meta.get('controlled'), 'metrics': meta.get('metrics'),
            'cells': len(mine), 'readiness': dict(Counter(c['readiness'] for c in mine)),
            'dependencies': sorted({d for c in mine for d in c['dependencies']}),
            'resources': {'cpus_per_cell': sorted({c['limits']['cpus'] for c in mine}),
                          'memory_mib_per_cell': sorted({c['limits']['memory_mib'] for c in mine}),
                          'nodes_per_cell': sorted({c['topology']['nodes'] for c in mine}),
                          'estimated_node_hours': round(sum(c['estimated_runtime_seconds'] * c['topology']['nodes']
                                                            for c in mine) / 3600, 2),
                          'estimated_runtime_seconds_per_cell': [min(c['estimated_runtime_seconds'] for c in mine),
                                                                 max(c['estimated_runtime_seconds'] for c in mine)]},
            'repetitions': sorted({c['repetition'] for c in mine}), 'model_seeds': sorted({c['model_seed'] for c in mine})})
    summary = defaultdict(Counter)
    hours = defaultdict(float)
    for c in cells_out:
        summary[c['experiment_family']][c['readiness']] += 1
        hours[c['experiment_family']] += c['estimated_runtime_seconds'] * c['topology']['nodes'] / 3600
    inventory = {'schema': 'cse542.pipeline.final-inventory/1', 'contract': 'pipeline.bench/1',
                 'generated_from': 'configs/bench/final/*.yaml via pipeline.bench.registry.expand',
                 'readiness_values': {'ready': 'runnable after approval (systems experiment)',
                                      'blocked_preregistration': 'needs the frozen pre-registration',
                                      'blocked_dependency': 'needs another workstream (retrieval adapter)',
                                      'blocked_scheduler_change': 'needs the scheduler gang/cluster support'},
                 'rates_used': {'cpu_seconds_per_flow': RATES, 'fit_seconds_per_train_row': FIT_SECONDS_PER_TRAIN_ROW,
                                'spark_seconds_per_batch': SPARK_SECONDS_PER_BATCH,
                                'faiss_seconds_per_query_per_reference_row': FAISS_SECONDS_PER_QUERY_PER_REF_ROW,
                                'fixed_seconds_per_cell': FIXED_SECONDS,
                                'note': 'laptop Linux container, one thread (M4-M6 evidence); sizing only, not results'},
                 'experiments': experiments,
                 'workloads': sorted(workloads.values(), key=lambda w: w['spec']),
                 'summary': {f: {'cells': sum(c.values()), **dict(c),
                                 'estimated_node_hours': round(hours[f], 2)} for f, c in sorted(summary.items())},
                 'cells': cells_out}
    Path(a.out).write_text(json.dumps(inventory, indent=1, default=str) + '\n')
    print(json.dumps(inventory['summary'], indent=1))
    print('total cells', len(cells_out), 'node-hours', round(sum(hours.values()), 1))


if __name__ == '__main__':
    main()
