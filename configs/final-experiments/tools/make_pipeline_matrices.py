"""Regenerate configs/final-experiments/matrices/ (AWS variants of the pipeline matrices). Deterministic.

    python configs/final-experiments/tools/make_pipeline_matrices.py
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
W = {'s0-100k': '165ae9a97ebaeebc82f7f8d8acef6edc9d7fa6aa8b537717322673b492056438',
     's1-100k': 'ca30e7914b4e8c6a59192f9e0a79353195ee19bb521e076a7e8f51358e22113c',
     's0-400k-b500': '5fefe5a71600198b854d94e166132a7c50f42b3e76ed99308ed65ffa836509cd',
     's0-400k-b5000': '023aa7152a669aa0c07c8cd0802cea0aa755c59937fb7978eb2241dc09d40eb6'}
OUT = ROOT / 'configs/final-experiments/matrices'
COMMON = {'artifacts': {'root': 'results/bench/artifacts-aws'}}
LOCAL = {'executor': 'local'}
NO_SPEC = {'spec': None, 'source': None}
PROPOSED = {'model': {'max_model_bytes': 67108864}, 'labels': {'delay_days': 0.25},
            'retraining': {'cooldown_days': 0.5, 'cooldown_after': 'attempt',
                           'admission': {'holdout_null_max_factor': 1.5, 'on_recalibration_failure': 'suspend'}}}


def path(key):
    return f'results/runner-inputs/workloads/{W[key]}'


def matrix(name, family, arms, sets, axes):
    return {'schema_version': 1, 'name': name, 'family': family, 'base': 'configs/bench/b0-category-100k.yaml',
            'arms': arms, 'set': sets, 'axes': axes, 'results': f'results/bench/{name}'}


def write(name, header, body):
    (OUT / f'{name}.yaml').write_text(header + yaml.safe_dump(body, sort_keys=False, width=110))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    eng = {'purpose': 'engineering', **COMMON}
    write('e01-baselines-100k',
          '# E01 (P0): frozen B0 vs passive PSI B1 on the natural (S0) and injected (S1) 100K workloads, 3 repeats.\n'
          '# AWS variant: published workloads by path; pipeline executor local (the scheduler slice enforces CPU and\n'
          '# memory). B1 drift settings are the M3 defaults until the pre-registration is frozen.\n',
          matrix('e01-baselines-100k', 'component_ablation', ['B0', 'B1'],
                 {**eng, 'execution': LOCAL, 'workload': NO_SPEC},
                 {'workload.path': [path('s0-100k'), path('s1-100k')], 'run.repeat': [0, 1, 2]}))
    psi = {**eng, 'execution': {'executor': 'local', 'cpus': 5}, 'workload': NO_SPEC}
    psi_axes = {'workload.path': [path('s0-400k-b500'), path('s0-400k-b5000')]}
    hdr = ('# E02 (P0): M5 PSI aggregation ({}), from configs/bench/matrices/{}.yaml (Claude #1) with the published\n'
           '# 400K workloads by path and the local executor; 5 CPUs per job for every cell (scheduler CPUQuota), as in M5.\n'
           '# Worker counts here are processes inside ONE job (computational workers), not scheduler workers.\n')
    write('e02-psi-baselines', hdr.format('B0, B1', 'm5-psi-baselines'),
          matrix('e02-psi-baselines', 'psi_aggregation', ['B0', 'B1'], psi, {**psi_axes, 'run.repeat': [0, 1, 2]}))
    write('e02-psi-inline', hdr.format('B1m inline', 'm5-psi-inline'),
          matrix('e02-psi-inline', 'psi_aggregation', ['B1m'],
                 {**psi, 'psi_aggregation': {'executor': 'inline', 'workers': 1, 'partitions': 4}},
                 {**psi_axes, 'psi_aggregation.source': ['memory', 'bins'], 'run.repeat': [0, 1, 2]}))
    write('e02-psi-mergeable', hdr.format('B1m process pool, 1/2/4 workers', 'm5-psi-mergeable'),
          matrix('e02-psi-mergeable', 'psi_aggregation', ['B1m'],
                 {**psi, 'psi_aggregation': {'executor': 'process', 'partitions': 4}},
                 {**psi_axes, 'psi_aggregation.workers': [1, 2, 4],
                  'psi_aggregation.source': ['memory', 'store', 'bins'], 'run.repeat': [0, 1, 2]}))
    for purpose in ('engineering', 'final'):
        tag = 'eng' if purpose == 'engineering' else 'final'
        note = ('ENGINEERING: correctness and cost with the PROPOSED settings (docs/plans/m4-experimental-settings.md); '
                'not effectiveness evidence.\n' if purpose == 'engineering' else
                'FINAL: refused by the pipeline until configs/bench/preregistration.yaml is frozen (fail closed).\n')
        sets = {'purpose': purpose, **COMMON, **PROPOSED, 'execution': LOCAL, 'workload': NO_SPEC}
        axes = {'workload.path': [path('s0-100k'), path('s1-100k')]}
        write(f'e03-trigger-{tag}', '# E03 (P0): retraining triggers B2 (scheduled), B3 (alarm), B-orc (oracle; refused on '
              f'natural drift), B2r (matched random; needs B3).\n# {note}',
              matrix(f'e03-trigger-{tag}', 'retraining_trigger', ['B2', 'B3', 'B-orc', 'B2r'], sets, axes))
        write(f'e03-gate-{tag}', f'# E03 (P0): validation gate, B4u (no gate) vs B4 (gate).\n# {note}',
              matrix(f'e03-gate-{tag}', 'validation_gate', ['B4u', 'B4'], sets, axes))
    write('e05-overhead-b0', '# E05 (P0 control): B0 on S0 100K, 5 repeats; the submission runs it under scheduler '
          'instrumentation L0, L1 and L2.\n',
          matrix('e05-overhead-b0', 'component_ablation', ['B0'],
                 {**eng, 'execution': LOCAL, 'workload': {**NO_SPEC, 'path': path('s0-100k')}},
                 {'run.repeat': [0, 1, 2, 3, 4]}))
    # M6 (pipeline workstream, refactor/pipeline-ablation@004e64d): AWS variants of configs/bench/matrices/m6-*.yaml
    # (container executor locally) with the published workloads and the local executor. Environment: submission
    # p1-m6.yaml (faiss-cpu, pyspark, OpenJDK 17). 5 CPUs per job, as in m6-* and E02.
    m6 = {**eng, 'execution': {'executor': 'local', 'cpus': 5}, 'workload': NO_SPEC}
    retrieval = {'configs': [[1, None], [10, None]], 'exactness_queries': 64}
    m6_axes = {'workload.path': [path('s0-100k'), path('s0-400k-b500'), path('s0-400k-b5000')]}
    hdr = ('# E06 (P1): M6 {} from configs/bench/matrices/{}.yaml (pipeline workstream) with the published workloads\n'
           '# by path and the local executor. Familiarity (d1, votes) is recorded only, never in the alarm rule.\n')
    write('e06-faiss', hdr.format('exact FAISS familiarity recording (arm Rk)', 'm6-faiss'),
          matrix('e06-faiss', 'retrieval_backend', ['Rk'], {**m6, 'retrieval': retrieval},
                 {**m6_axes, 'retrieval.faiss.strategy': ['knn-range', 'range'], 'run.repeat': [0, 1, 2]}))
    write('e06-faiss-baselines', hdr.format('R0 baseline (retrieval removed = the B1 component set)',
                                            'm6-faiss-baselines'),
          matrix('e06-faiss-baselines', 'retrieval_backend', ['R0'], {**m6, 'retrieval': retrieval},
                 {**m6_axes, 'run.repeat': [0, 1, 2]}))
    write('e06-retrieval-swap', hdr.format('backend-swap correctness check (FAISS vs the oracle backend, 6 batches; '
                                           'd1 file and event trace must be byte-identical)', 'm6-retrieval-swap'),
          matrix('e06-retrieval-swap', 'retrieval_backend', ['Rk'],
                 {**m6, 'retrieval': retrieval, 'run': {'max_batches': 6, 'warmup_batches': 1},
                  'workload': {**NO_SPEC, 'path': path('s0-100k')}},
                 {'retrieval.backend': ['faiss', 'exact_scan']}))
    spark_axes = {'workload.path': [path('s0-400k-b500'), path('s0-400k-b5000')]}
    write('e06-spark-local', hdr.format('B1d Spark aggregation in Spark LOCAL mode (one JVM on one instance; '
                                        'not a distributed result)', 'm6-spark'),
          matrix('e06-spark-local', 'psi_aggregation', ['B1d'],
                 {**m6, 'psi_aggregation': {'executor': 'spark', 'source': 'store', 'partitions': 8}},
                 {**spark_axes, 'psi_aggregation.spark.cores': [1, 2, 4], 'run.repeat': [0, 1, 2]}))
    write('e06-spark-baselines', hdr.format('B0/B1 baselines in the Spark environment and on the same worker',
                                            'm6-spark-baselines'),
          matrix('e06-spark-baselines', 'psi_aggregation', ['B0', 'B1'], m6, {**spark_axes, 'run.repeat': [0, 1, 2]}))


if __name__ == '__main__':
    main()
