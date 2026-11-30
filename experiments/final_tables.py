"""Analysis-ready tables for the final AWS evaluation (handoff §8), from a hash-verified collection.

Input: `experiments.final_collect` output (one directory per deployment). Output, under --out:
  per-run/pipeline_runs.csv        one row per pipeline job (final attempt), every outcome
  per-run/retrieval_runs.csv       one row per retrieval job x arm (mantis_bench summary.json)
  per-run/e5_deployments.csv       one row per deployed model version (tenure vs the matched frozen B0)
  per-run/amortization.csv         offline build cost per (deployment, worker, workload)
  summary/pipeline_summary.csv     long format: group x metric -> n, mean, median, sd, t-CI95, min, max
  summary/retrieval_summary.csv    same, retrieval
  summary/paired_differences.csv   paired between-arm differences per seed (day-stratified batch-block bootstrap)
  summary/paired_claims.csv        seed-agreement claims (all seeds must agree; non-inferiority margin -0.01)
  summary/spark_scaling.csv        Spark B1d gangs; E3 speedup joined on workload id (NA: baseline deferred)
  summary/e1_break_even.csv        E1 break-even replays = build s / (raw - materialized read s)
  summary/outcome_counts.csv       outcome counts per deployment x matrix x arm
  outcomes/outcomes.csv            every non-verified job: oom, refused, failed, infrastructure, blocked, pending
  metadata/columns.csv             column -> unit and definition
  *.md                             compact Markdown views (no large tables)
  STATUS.json                      completeness: which deployments were terminal when the tables were built

Rules:
- Metrics use `verified` and `envelope_verified` jobs only. Every other outcome is a row with NA metrics (never 0).
- p99 latency is NA when a run has fewer than 1,000 steady batches (`latency_p99_suppressed`).
- CPU and memory are scheduler-level: job-slice cgroup `cpu.usage_usec` and `memory.peak` from job-outcome.json.
  The in-process run.json cgroup fields are host-scoped under systemd and are not used.
- Paired differences: same matrix, workload id, model seed and repeat; arm-specific axes (e.g. B2r timing seed)
  become the variant. Accuracy is paired per batch on evaluation-only rows. With workload labels (--workloads),
  accuracy and macro-F1 are paired by row_uid. Bootstrap resamples batches within each STREAM day (1,000, seed 0).
  Leave-one-day-out gives the min/max point difference.

    python -m experiments.final_tables --collection results/final-evaluation/collected \
        --workloads results/final-evaluation/workloads --out results/final-evaluation/tables
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.derive_metrics import derive

METRIC_OK = ('verified', 'envelope_verified')
P99_MIN_BATCHES = 1000
N_BOOT = 1000
MARGIN = -0.01
SEED_KEYS = ('model.seed', 'run.repeat')
# matrices whose arms are matched baselines of another matrix (same workload, model and seed; only the arm differs)
PAIR_ALIAS = {'e4-retrieval-baseline': 'e4-retrieval'}
# superseded deployments (kept as outcome records, excluded from metric tables)
SUPERSEDED = {'final-retrieval-202611300247': 'final-retrieval-202611300321 (readelf staging failure, fixed in 18fd13d)',
              'final-spark-202611300428': 'final-spark-202611300500 (multi-host shard input, fixed in b9976e7)'}

PIPELINE_METRICS = {
    'stream_rows': ('flows', 'scheduled STREAM flows replayed'),
    'steady_batches': ('batches', 'steady-state (P7_online) batches'),
    'throughput_flows_per_s': ('flows/s', 'steady flows / steady wall (closed loop)'),
    'latency_ms_p50': ('ms', 'batch service latency p50 (end_s - start_s), steady batches'),
    'latency_ms_p95': ('ms', 'batch service latency p95'),
    'latency_ms_p99': ('ms', 'batch service latency p99; NA if fewer than 1,000 steady batches'),
    'accuracy_eval': ('fraction', 'accuracy on evaluation-only STREAM rows (never labelled)'),
    'accuracy_eval_ci95_lo': ('fraction', 'per-cell batch-block bootstrap 2.5% (derive_metrics)'),
    'accuracy_eval_ci95_hi': ('fraction', 'per-cell batch-block bootstrap 97.5%'),
    'macro_f1_eval': ('fraction', 'macro-F1 on evaluation-only rows (run.json quality.evaluation_only)'),
    'retrain_attempts': ('count', 'update opportunities that reached a decision (update_log entries not "skipped"; for '
                                  'gated arms this includes insufficient-evidence and rejected decisions)'),
    'retrain_deployed': ('count', 'deployed candidate models'),
    'retrain_fit_s_mean': ('s', 'mean fit seconds per attempt with training rows'),
    'retrain_stall_s_total': ('s', 'total serving stall during updates'),
    'gate_rejected_insufficient': ('count', 'gate rejections for insufficient evidence (flows/clusters/support)'),
    'gate_rejected_judged': ('count', 'gate rejections after judging (regression, no gain, recall loss)'),
    'drift_alarms': ('count', 'drift alarms raised'),
    'job_wall_s': ('s', 'job wall time (scheduler)'),
    'job_cpu_s': ('CPU s', 'job-slice cgroup cpu.usage_usec / 1e6 (scheduler; all processes of the job)'),
    'job_cpu_s_per_1k_flows': ('CPU s / 1,000 flows', 'job_cpu_s / stream_rows * 1000'),
    'job_peak_memory_mib': ('MiB', 'job-slice cgroup memory.peak (exact; includes page cache charged to the job)'),
    'process_peak_rss_mib': ('MiB', 'online process VmHWM (run.json memory.online.vmhwm_bytes)'),
    'host_steal_s': ('s', 'host CPU steal during the job (host-wide counter)'),
    'cpu_throttled_s': ('s', 'cgroup cpu.stat throttled_usec / 1e6'),
    'oom_kills': ('count', 'job-slice OOM kills'),
    'offline_workload_build_s': ('s', 'workload build wall seconds; only on the first-use cell of a worker'),
    'offline_workload_build_peak_mib': ('MiB', 'workload build peak RSS (first-use cell only)'),
    'model_train_s': ('s', 'initial model fit seconds; only when trained in this cell'),
    'ingestion_read_s': ('s', 'STREAM read seconds during replay (E1 ingestion strategies)'),
}
RETRIEVAL_METRICS = {
    'qps': ('queries/s', 'retrieval throughput over the query plan'),
    'single_p50_ms': ('ms', 'single-query call latency p50'),
    'window_p50_ms': ('ms', 'window-call latency p50'),
    'peak_mib': ('MiB', 'peak memory (per-phase VmHWM, harness)'),
    'persistent_mib': ('MiB', 'persistent index bytes'),
    'index_file_mib': ('MiB', 'index file size'),
    'build_s': ('s', 'index build seconds'),
    'load_ms': ('ms', 'index load milliseconds'),
    'query_cpu_s': ('CPU s', 'query phase CPU seconds'),
    'job_peak_memory_mib': ('MiB', 'job-slice cgroup memory.peak (whole job, all arms)'),
}


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def _json(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def _deployment(run_id):
    return run_id.rsplit('-', 1)[0]


# --------------------------------------------------------------------------------------------------- collection

def load_collection(root):
    runs = []
    for col in sorted(Path(root).glob('*/collection.json')):
        base = col.parent
        report = json.loads(col.read_text())
        jobs = {}
        for f in (base / 'plans').glob('*.json'):
            plan = json.loads(f.read_text())
            for job in plan['jobs']:
                jobs[job['job_id']] = dict(job, _plan=plan['name'])
        launch = _json(base / 'launch.json') or {}
        types = {i['worker_id']: i['instance_type'] for i in launch.get('instances', []) if i.get('worker_id')}
        ami = (launch.get('image') or {}).get('ImageId') if isinstance(launch.get('image'), dict) else None
        runs.append({'run_id': report['run_id'], 'base': base, 'report': report, 'jobs': jobs, 'types': types,
                     'ami': ami})
    return runs


def _attempt_dir(run, job_id, rec):
    return run['base'] / 'attempts' / job_id / str(rec['attempt']) if rec.get('attempt') else None


# --------------------------------------------------------------------------------------------------- pipeline rows

def _gate_split(update_log):
    """(insufficient evidence, judged and rejected) gate decisions. The coordinator logs them as
    'insufficient evidence: too few ...' and 'rejected: regression | negligible improvement | ...'."""
    insufficient = judged = 0
    for e in update_log or []:
        action = str(e.get('action', ''))
        if action.startswith('insufficient evidence'):
            insufficient += 1
        elif action.startswith('rejected'):
            judged += 1
    return insufficient, judged


_INVENTORY = None


def _inventory_cell(cell_id):
    """Frozen inventory entry of a cell (identity for jobs without a run.json, e.g. a failed gang attempt)."""
    global _INVENTORY
    if _INVENTORY is None:
        inv = json.loads((Path(__file__).resolve().parents[1] / 'configs/bench/final/inventory.json').read_text())
        _INVENTORY = {c['cell_id']: c for c in inv['cells']}
    return _INVENTORY.get(cell_id, {})


def pipeline_row(run, job_id, rec, job):
    cfg = job.get('config') or {}
    if job.get('kind') == 'command':               # gang job (B1d): plan arm/group hold the gang name; use run.json
        adir0 = _attempt_dir(run, job_id, rec)
        rj0 = _json(adir0 / 'results' / job.get('cell_id', '') / 'run.json') if adir0 and job.get('cell_id') else None
        inv = _inventory_cell(job.get('cell_id'))
        cfg = rj0['reproducibility']['config'] if rj0 else cfg
        job = dict(job, family=(rj0 or {}).get('cell', {}).get('family') or inv.get('pipeline_family'),
                   group=(rj0 or {}).get('cell', {}).get('matrix') or inv.get('matrix'),
                   arm=(rj0 or {}).get('cell', {}).get('arm') or inv.get('arm'))
    ex, model, wl = cfg.get('execution') or {}, cfg.get('model') or {}, cfg.get('workload') or {}
    comps = cfg.get('components') or {}
    axes = {k: v for k, v in ((job.get('source') or {}).get('axes') or cfg.get('axes') or {}).items()}
    row = {
        'run_id': run['run_id'], 'deployment': _deployment(run['run_id']), 'plan': job.get('_plan'),
        'superseded_by': SUPERSEDED.get(run['run_id']),
        'job_id': job_id, 'cell_id': job.get('cell_id'), 'attempt': rec.get('attempt'), 'worker_id': rec.get('worker_id'),
        'instance_type': run['types'].get(rec.get('worker_id')), 'ami': run['ami'],
        'family': job.get('family'), 'matrix': job.get('group'), 'arm': job.get('arm'), 'label': job.get('label'),
        'outcome': rec.get('outcome'), 'verdict': rec.get('verdict'), 'expected': job.get('expect'),
        'files_verified': rec.get('files_verified'),
        'workload_spec': wl.get('spec'), 'task': model.get('task'), 'feature_set': model.get('feature_set'),
        'train_rows': model.get('train_rows'), 'model_seed': model.get('seed'),
        'n_estimators': model.get('n_estimators'), 'max_leaf_nodes': (model.get('params') or {}).get('max_leaf_nodes'),
        'repeat': (cfg.get('run') or {}).get('repeat'), 'ingestion': ((cfg.get('run') or {}).get('ingestion') or {}).get('strategy'),
        'instrumentation': (cfg.get('run') or {}).get('instrumentation'),
        'executor': ex.get('executor'), 'retrieval_backend': ((comps.get('retrieval') or {}).get('backend')
                                                              if (comps.get('retrieval') or {}).get('enabled') else None)
        or ((cfg.get('retrieval') or {}).get('backend') if (comps.get('retrieval') or {}).get('enabled') else None),
        'drift_mode': (comps.get('drift') or {}).get('mode'),
        'retraining_trigger': (comps.get('retraining') or {}).get('trigger'),
        'memory_budget_mib': ex.get('memory_budget_mib'), 'job_cpus': (job.get('limits') or {}).get('cpus'),
        'job_memory_limit_mib': (job.get('limits') or {}).get('memory_mib'),
        'job_runtime_limit_s': (job.get('limits') or {}).get('runtime_seconds'),
        'nodes': job.get('nodes') or 1,
        'config_sha256': job.get('config_sha256'), 's3_attempt_prefix': rec.get('s3_prefix'),
    }
    row['retrieval_backend'] = row['retrieval_backend'] if row['retrieval_backend'] not in ('none', None) else \
        ((cfg.get('retrieval') or {}).get('backend') if (comps.get('retrieval') or {}).get('enabled') else None)
    row['axes_json'] = json.dumps(axes, sort_keys=True) if axes else None
    adir = _attempt_dir(run, job_id, rec)
    outcome = _json(adir / 'logs' / 'job-outcome.json') if adir else None
    cell_dir = adir / 'results' / job['cell_id'] if adir else None
    runj = _json(cell_dir / 'run.json') if cell_dir else None
    reason = rec.get('reason')
    if runj:
        reason = reason or (runj.get('status') or {}).get('error')
        repro = runj.get('reproducibility') or {}
        row.update(workload_id=(repro.get('workload') or {}).get('workload_id'),
                   workload_manifest_sha256=(repro.get('workload') or {}).get('manifest_sha256'),
                   model_sha256=(repro.get('model') or {}).get('sha256'),
                   model_key=(repro.get('model') or {}).get('model_key'),
                   git_commit=(repro.get('git') or {}).get('commit'),
                   cpu_model=(repro.get('host') or {}).get('cpu_model'),
                   run_state=(runj.get('status') or {}).get('state'),
                   prediction_digest=((runj.get('correctness') or {}).get('trace') or {}).get('prediction_digest'))
        if not axes and (runj.get('cell') or {}).get('axes'):
            row['axes_json'] = json.dumps({k: v for k, v in runj['cell']['axes'].items() if k != 'arm'}, sort_keys=True)
    row['outcome_reason'] = (str(reason)[:300] if reason else None)
    if outcome:
        mem, cpu = outcome.get('memory') or {}, outcome.get('cpu') or {}
        row.update(termination=outcome.get('termination'), exit_code=outcome.get('exit_code'),
                   oom_kills=outcome.get('oom_kills'), nested_oom_kills=outcome.get('nested_oom_kills'),
                   job_wall_s=_num(outcome.get('wall_seconds')),
                   job_peak_memory_mib=outcome['peak_memory_bytes'] / 2**20 if _num(outcome.get('peak_memory_bytes')) else None,
                   job_memory_max_bytes=mem.get('limit'), job_swap_max=mem.get('swap_limit'),
                   job_cpu_s=cpu['usage_usec'] / 1e6 if _num(cpu.get('usage_usec')) else None,
                   cpu_nr_throttled=cpu.get('nr_throttled'),
                   cpu_throttled_s=cpu['throttled_usec'] / 1e6 if _num(cpu.get('throttled_usec')) else None,
                   cpu_quota=(outcome.get('enforced') or {}).get('cpu'),
                   host_steal_s=_num((outcome.get('host') or {}).get('steal_seconds')))
    if not (runj and rec.get('outcome') in METRIC_OK):
        return row, None
    d = derive(cell_dir, runj, {})
    q = (runj.get('quality') or {}).get('evaluation_only') or {}
    flows = runj.get('flows') or {}
    steady = d.get('steady_batches') if 'steady_batches' in d else None
    events_steady = None
    if (cell_dir / 'events.jsonl').exists():
        events_steady = sum(1 for line in (cell_dir / 'events.jsonl').read_text().splitlines()
                            if '"P7_online"' in line)
    row.update(stream_rows=flows.get('processed') if isinstance(flows, dict) else None,
               steady_batches=events_steady or steady,
               throughput_flows_per_s=d.get('throughput_flows_per_s'), latency_ms_p50=d.get('latency_ms_p50'),
               latency_ms_p95=d.get('latency_ms_p95'), latency_ms_p99=d.get('latency_ms_p99'),
               accuracy_eval=q.get('accuracy', d.get('accuracy_evaluation_only')), macro_f1_eval=q.get('macro_f1'),
               eval_rows=q.get('rows'), flows_reconcile=d.get('flows_reconcile'),
               retrain_attempts=d.get('retrain_attempts'), retrain_deployed=d.get('retrain_deployed'),
               retrain_fit_s_mean=d.get('retrain_fit_s_mean'), retrain_stall_s_total=d.get('retrain_stall_s_total'))
    ci = d.get('accuracy_ci95_batch_bootstrap')
    if ci:
        row['accuracy_eval_ci95_lo'], row['accuracy_eval_ci95_hi'] = ci
    row['latency_p99_suppressed'] = bool(row['steady_batches'] is not None and row['steady_batches'] < P99_MIN_BATCHES)
    if row['latency_p99_suppressed']:
        row['latency_ms_p99'] = None
    ad = runj.get('adaptation') or {}
    if ad:
        row['gate_rejected_insufficient'], row['gate_rejected_judged'] = _gate_split(ad.get('update_log'))
        row['drift_alarms'] = ad.get('drift_alarms')
        row['updates_accepted'], row['updates_rejected'] = ad.get('updates_accepted'), ad.get('updates_rejected')
        row['drift_admission_passed'] = (ad.get('drift_admission') or {}).get('passed')
    if row.get('job_cpu_s') and row.get('stream_rows'):
        row['job_cpu_s_per_1k_flows'] = row['job_cpu_s'] / row['stream_rows'] * 1000
    vm = ((runj.get('memory') or {}).get('online') or {}).get('vmhwm_bytes')
    row['process_peak_rss_mib'] = vm / 2**20 if _num(vm) else None
    off = runj.get('offline') or {}
    wb, mt = off.get('workload_build') or {}, off.get('model_train') or {}
    if isinstance(wb, dict) and wb.get('reused') is False:
        row['offline_workload_build_s'] = wb.get('wall_seconds')
        row['offline_workload_build_peak_mib'] = wb['peak_rss_bytes'] / 2**20 if _num(wb.get('peak_rss_bytes')) else None
    row['workload_built_here'] = isinstance(wb, dict) and wb.get('reused') is False
    if isinstance(mt, dict) and mt.get('reused') is False:
        row['model_train_s'] = mt.get('wall_seconds')
    ing = runj.get('ingestion') or {}
    row['ingestion_read_s'] = _num(ing.get('read_seconds_during_replay'))
    return row, {'cell_dir': cell_dir, 'run': runj}


# --------------------------------------------------------------------------------------------------- retrieval rows

def retrieval_rows(run, job_id, rec, job):
    base = {'run_id': run['run_id'], 'job_id': job_id, 'experiment': job_id.split('-')[0], 'outcome': rec.get('outcome'),
            'superseded_by': SUPERSEDED.get(run['run_id']),
            'worker_id': rec.get('worker_id'), 'instance_type': run['types'].get(rec.get('worker_id')),
            'label': job.get('label'), 'job_memory_limit_mib': (job.get('limits') or {}).get('memory_mib'),
            's3_attempt_prefix': rec.get('s3_prefix')}
    rep = [p for p in job_id.split('.')[0].split('-') if p.startswith('rep')]
    base['repeat'] = int(rep[0][3:]) if rep else None
    adir = _attempt_dir(run, job_id, rec)
    outcome = _json(adir / 'logs' / 'job-outcome.json') if adir else None
    if outcome:
        base.update(termination=outcome.get('termination'), oom_kills=outcome.get('oom_kills'),
                    nested_oom_kills=outcome.get('nested_oom_kills'),
                    job_peak_memory_mib=outcome['peak_memory_bytes'] / 2**20 if _num(outcome.get('peak_memory_bytes')) else None,
                    job_cpu_s=(outcome.get('cpu') or {}).get('usage_usec', 0) / 1e6 or None,
                    host_steal_s=(outcome.get('host') or {}).get('steal_seconds'))
    summary = _json(adir / 'results' / 'out' / 'summary.json') if adir else None
    if not summary:
        return [dict(base, arm=None, reason=rec.get('reason'))]
    out = []
    for s in summary:
        r = dict(base, arm=s.get('arm'), reference_rows=s.get('rows'), feature_set=s.get('fs'), queries=s.get('queries'),
                 exact=s.get('exact'), cap_mib=s.get('cap'), arm_status=s.get('status'), peak_source=s.get('peak_source'))
        for k in ('qps', 'single_p50_ms', 'window_p50_ms', 'peak_mib', 'persistent_mib', 'index_file_mib', 'build_s',
                  'load_ms', 'single_p95_ms', 'window_p95_ms'):
            r[k] = _num(s.get(k))
        for k in ('single_p50_ms', 'window_p50_ms', 'single_p95_ms', 'window_p95_ms', 'load_ms'):
            if r.get(k) is not None and r[k] < 0:          # mantis_bench writes -1 for "not measured" (e.g. R4)
                r[k] = None
        r['query_cpu_s'] = _num((s.get('cpu_s') or {}).get('query'))
        ok = rec.get('outcome') in METRIC_OK and str(s.get('status', '')).startswith('ok') and s.get('exact') is not False
        r['arm_ok'] = ok
        if not ok:                                    # killed / capped / inexact arms: keep the row, NA metrics
            for k in list(RETRIEVAL_METRICS) + ['single_p95_ms', 'window_p95_ms']:
                if k != 'job_peak_memory_mib':
                    r[k] = None
        out.append(r)
    return out


# --------------------------------------------------------------------------------------------------- statistics

def describe(values):
    v = np.array([x for x in values if _num(x) is not None], dtype=float)
    n = len(v)
    if not n:
        return {'n': 0, 'mean': None, 'median': None, 'sd': None, 'ci95_lo': None, 'ci95_hi': None, 'min': None,
                'max': None, 'ci_method': None}
    out = {'n': n, 'mean': float(v.mean()), 'median': float(np.median(v)), 'min': float(v.min()), 'max': float(v.max())}
    if n >= 2:
        from scipy import stats
        sd = float(v.std(ddof=1))
        half = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
        out.update(sd=sd, ci95_lo=out['mean'] - half, ci95_hi=out['mean'] + half, ci_method='t, mean over runs')
    else:
        out.update(sd=None, ci95_lo=None, ci95_hi=None, ci_method='n=1: no interval')
    return out


def _strip_seeds(axes_json):
    axes = json.loads(axes_json) if axes_json else {}
    return json.dumps({k: v for k, v in axes.items() if k not in SEED_KEYS}, sort_keys=True)


def summarize(rows, keys, metrics):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k) for k in keys)].append(r)
    out = []
    for gk, members in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        counts = Counter(m.get('outcome') for m in members)
        ok = [m for m in members if m.get('outcome') in METRIC_OK and m.get('arm_ok', True)]
        for metric, (unit, _) in metrics.items():
            d = describe([m.get(metric) for m in ok])
            if d['n'] == 0 and not any(m.get(metric) is not None for m in members):
                continue
            out.append({**dict(zip(keys, gk)), 'metric': metric, 'unit': unit, **d,
                        'n_jobs': len(members), 'n_metric_eligible': len(ok),
                        'outcomes': json.dumps(dict(counts), sort_keys=True)})
    return out


# --------------------------------------------------------------------------------------------------- paired

class Labels:
    """Evaluation labels per workload, rebuilt locally (bitwise reproducible); None when not available."""

    def __init__(self, root):
        self.root, self.cache = Path(root) if root else None, {}

    def get(self, workload_id, task):
        if not self.root or not (self.root / workload_id / 'manifest.json').exists():
            return None
        if (workload_id, task) not in self.cache:
            from pipeline.workload.reader import EvaluationLabels, Workload
            lab = EvaluationLabels(Workload(self.root / workload_id, verify=False), task)
            self.cache[(workload_id, task)] = (np.asarray(lab.row_uid), np.asarray(lab.y), np.asarray(lab.eligible),
                                               np.asarray(lab.day))
        return self.cache[(workload_id, task)]


def _batch_days(cell_dir):
    days = {}
    for line in (cell_dir / 'events.jsonl').read_text().splitlines():
        e = json.loads(line)
        days[e['t']] = e.get('segment')
    return days


def _batch_arrays(cell_dir):
    b = np.load(cell_dir / 'evaluation_batches.npz')
    return b['t'], b['rows'], b['evaluation_rows'], b['evaluation_correct']


def _class_counts(y, pred, ev, batch_of_row, n_batches, classes):
    """Per batch x class (tp, fp, fn) on evaluation-only rows: macro-F1 under batch resampling."""
    idx = {c: i for i, c in enumerate(classes)}
    yi, pi = np.vectorize(idx.get)(y[ev]), np.vectorize(lambda c: idx.get(c, -1))(pred[ev])
    b = batch_of_row[ev]
    k = len(classes)
    tp, fp, fn = (np.zeros((n_batches, k)) for _ in range(3))
    hit = yi == pi
    np.add.at(tp, (b[hit], yi[hit]), 1)
    np.add.at(fn, (b[~hit], yi[~hit]), 1)
    ok = ~hit & (pi >= 0)
    np.add.at(fp, (b[ok], pi[ok]), 1)
    return tp, fp, fn


def _macro_f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    present = (tp + fn) > 0
    f1 = np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)
    return float(f1[present].mean()) if present.any() else float('nan')


def paired_differences(cells, labels):
    """cells: list of (row, extra) for metric-eligible pipeline jobs with run artifacts."""
    groups = defaultdict(list)
    for row, extra in cells:
        if not row.get('workload_id') or not (extra['cell_dir'] / 'evaluation_batches.npz').exists():
            continue
        axes = json.loads(row['axes_json']) if row.get('axes_json') else {}
        groups[(row['deployment'], PAIR_ALIAS.get(row['matrix'], row['matrix']))].append((row, extra, axes))
    out = []
    rng_seed = 0
    for (deployment, matrix), members in groups.items():
        if len({m[0]['arm'] for m in members}) < 2:
            continue
        common = set.intersection(*(set(a) for _, _, a in members)) - set(SEED_KEYS) - {'arm'}
        matched = defaultdict(list)
        for row, extra, axes in members:
            key = (row['workload_id'], row.get('model_seed'), row.get('repeat'),
                   json.dumps({k: axes[k] for k in sorted(common)}, sort_keys=True))
            variant = json.dumps({k: v for k, v in axes.items() if k not in common and k not in SEED_KEYS}, sort_keys=True)
            matched[key].append((row, extra, variant))
        for key, arms in matched.items():
            for i, (ra, ea, va) in enumerate(arms):
                for rb, eb, vb in arms:
                    if rb['arm'] >= ra['arm'] or (rb['arm'] == ra['arm']):
                        continue
                    out.append(_pair(deployment, matrix, key, ra, ea, va, rb, eb, vb, labels, rng_seed))
    return [o for o in out if o]


def _pair(deployment, matrix, key, ra, ea, va, rb, eb, vb, labels, seed):
    ta, rows_a, er_a, ec_a = _batch_arrays(ea['cell_dir'])
    tb, rows_b, er_b, ec_b = _batch_arrays(eb['cell_dir'])
    if not (np.array_equal(ta, tb) and np.array_equal(er_a, er_b)):
        return None
    days = _batch_days(ea['cell_dir'])
    day = np.array([days.get(int(t)) for t in ta], dtype=object)
    uniq = sorted(set(day.tolist()), key=str)
    strata = [np.flatnonzero(day == d) for d in uniq]
    rng = np.random.default_rng(seed)
    boot_idx = [np.concatenate([s[rng.integers(0, len(s), len(s))] for s in strata]) for _ in range(N_BOOT)]
    acc = lambda c, r, ix: c[ix].sum() / max(r[ix].sum(), 1)
    all_ix = np.arange(len(ta))
    d_acc = acc(ec_a, er_a, all_ix) - acc(ec_b, er_b, all_ix)
    boots = np.array([acc(ec_a, er_a, ix) - acc(ec_b, er_b, ix) for ix in boot_idx])
    lodo = [acc(ec_a, er_a, all_ix[day != d]) - acc(ec_b, er_b, all_ix[day != d]) for d in uniq]
    rec = {'deployment': deployment, 'matrix': matrix, 'workload_id': key[0], 'model_seed': key[1], 'repeat': key[2],
           'matched_axes': key[3], 'arm': ra['arm'], 'arm_variant': va, 'arm_job_id': ra['job_id'],
           'baseline_arm': rb['arm'], 'baseline_variant': vb, 'baseline_job_id': rb['job_id'],
           'same_worker': ra.get('worker_id') == rb.get('worker_id'),
           'same_prediction_digest': ra.get('prediction_digest') == rb.get('prediction_digest'),
           'eval_rows': int(er_a.sum()), 'batches': len(ta), 'days': len(uniq),
           'd_accuracy': float(d_acc), 'd_accuracy_ci95_lo': float(np.quantile(boots, 0.025)),
           'd_accuracy_ci95_hi': float(np.quantile(boots, 0.975)),
           'd_accuracy_lodo_min': float(min(lodo)), 'd_accuracy_lodo_max': float(max(lodo)),
           'd_macro_f1': (ra['macro_f1_eval'] - rb['macro_f1_eval']) if ra.get('macro_f1_eval') is not None and
           rb.get('macro_f1_eval') is not None else None,
           'd_macro_f1_ci95_lo': None, 'd_macro_f1_ci95_hi': None, 'd_macro_f1_lodo_min': None,
           'd_macro_f1_lodo_max': None,
           'ci_method': f'day-stratified batch-block bootstrap ({N_BOOT}, seed {seed}); accuracy paired per batch'}
    lab = labels.get(key[0], ra.get('task') or 'CATEGORY')
    if lab is not None:
        uid, y, eligible, _ = lab
        pa, pb = np.load(ea['cell_dir'] / 'predictions.npy'), np.load(eb['cell_dir'] / 'predictions.npy')
        ua, ub = np.load(ea['cell_dir'] / 'row_uid.npy'), np.load(eb['cell_dir'] / 'row_uid.npy')
        n = len(pa)
        if np.array_equal(ua, ub) and np.array_equal(ua, uid[:n]):
            ev = ~eligible[:n].astype(bool)
            batch_of_row = np.repeat(np.arange(len(ta)), rows_a)[:n]
            classes = np.unique(y[:n][ev])
            ca, cb = (_class_counts(y[:n], p, ev, batch_of_row, len(ta), classes) for p in (pa, pb))
            f1 = lambda c, ix: _macro_f1(c[0][ix].sum(0), c[1][ix].sum(0), c[2][ix].sum(0))
            rec['d_macro_f1'] = f1(ca, all_ix) - f1(cb, all_ix)
            fb = np.array([f1(ca, ix) - f1(cb, ix) for ix in boot_idx])
            rec['d_macro_f1_ci95_lo'], rec['d_macro_f1_ci95_hi'] = float(np.quantile(fb, 0.025)), float(np.quantile(fb, 0.975))
            fl = [f1(ca, all_ix[day != d]) - f1(cb, all_ix[day != d]) for d in uniq]
            rec['d_macro_f1_lodo_min'], rec['d_macro_f1_lodo_max'] = float(min(fl)), float(max(fl))
            rec['ci_method'] += '; macro-F1 paired by row_uid (labels rebuilt from the pinned workload)'
            rec['paired_by'] = 'row_uid'
    rec.setdefault('paired_by', 'batch (accuracy only; macro-F1 point difference, no CI: workload labels absent)')
    return rec


def claims(pairs):
    groups = defaultdict(list)
    for p in pairs:
        groups[(p['deployment'], p['matrix'], p['workload_id'],
                p['matched_axes'], p['arm'], p['arm_variant'], p['baseline_arm'], p['baseline_variant'])].append(p)
    out = []
    for k, ps in groups.items():
        for metric in ('d_accuracy', 'd_macro_f1'):
            lo = [p[f'{metric}_ci95_lo'] for p in ps]
            hi = [p[f'{metric}_ci95_hi'] for p in ps]
            if any(v is None for v in lo):
                verdict = 'no CI'
            elif all(v > 0 for v in lo):
                verdict = 'superior (all seeds)'
            elif all(v > MARGIN for v in lo):
                verdict = 'non-inferior at -0.01 (all seeds)'
            elif all(v < 0 for v in hi):
                verdict = 'inferior (all seeds)'
            else:
                verdict = 'no claim (seeds disagree or CI spans margin)'
            out.append({'deployment': k[0], 'matrix': k[1], 'workload_id': k[2], 'matched_axes': k[3], 'arm': k[4], 'arm_variant': k[5],
                        'baseline_arm': k[6], 'baseline_variant': k[7], 'metric': metric,
                        'seeds': json.dumps(sorted({str(p['model_seed']) for p in ps})), 'n_pairs': len(ps),
                        'point_mean': float(np.mean([p[metric] for p in ps if p[metric] is not None]))
                        if any(p[metric] is not None for p in ps) else None,
                        'ci_lo_min': min(lo) if None not in lo else None, 'ci_hi_max': max(hi) if None not in hi else None,
                        'claim': verdict, 'rule': 'per workload (S1: per fold); claim requires all seeds of that workload; '
                                'non-inferiority margin -0.01'})
    return out


# --------------------------------------------------------------------------------------------------- derived tables

def e5_deployments(cells):
    frozen = {}
    for row, extra in cells:
        if row['arm'] == 'B0' and row.get('workload_id'):
            frozen.setdefault((row['workload_id'], row.get('model_seed')), (row, extra))
    out = []
    for row, extra in cells:
        versions = ((extra['run'].get('adaptation') or {}).get('model_versions')) or []
        if len(versions) < 2:
            continue
        t, _, er, ec = _batch_arrays(extra['cell_dir'])
        base = frozen.get((row['workload_id'], row.get('model_seed')))
        if base:
            tf, _, erf, ecf = _batch_arrays(base[1]['cell_dir'])
            base_ok = np.array_equal(t, tf) and np.array_equal(er, erf)
        else:
            base_ok = False
        for i, v in enumerate(versions[1:], start=1):
            start = v['from_batch']
            end = versions[i + 1]['from_batch'] if i + 1 < len(versions) else int(t.max()) + 1
            ix = (t >= start) & (t < end)
            rows_ev = int(er[ix].sum())
            acc = ec[ix].sum() / rows_ev if rows_ev else None
            facc = ecf[ix].sum() / max(erf[ix].sum(), 1) if base_ok and rows_ev else None
            delta = acc - facc if acc is not None and facc is not None else None
            out.append({'run_id': row['run_id'], 'matrix': row['matrix'], 'arm': row['arm'], 'job_id': row['job_id'],
                        'workload_id': row['workload_id'], 'model_seed': row.get('model_seed'), 'version': v['version'],
                        'from_batch': start, 'to_batch_excl': end, 'tenure_eval_rows': rows_ev,
                        'tenure_accuracy': acc, 'frozen_b0_job_id': base[0]['job_id'] if base else None,
                        'frozen_tenure_accuracy': facc, 'd_accuracy_vs_frozen': delta,
                        'harmful_vs_frozen': (delta < MARGIN) if delta is not None else None,
                        'note': 'incumbent counterfactual is observed only for version 0 (frozen B0); comparison is vs frozen'})
    return out


def amortization(rows):
    groups = defaultdict(list)
    for r in rows:
        if r.get('workload_id') and r.get('outcome') in METRIC_OK:
            groups[(r['run_id'], r['worker_id'], r['workload_id'])].append(r)
    out = []
    for (run_id, worker, wid), members in groups.items():
        builds = [m for m in members if m.get('workload_built_here')]
        total = sum(m.get('offline_workload_build_s') or 0 for m in builds) if builds else None
        out.append({'run_id': run_id, 'worker_id': worker, 'workload_id': wid,
                    'workload_spec': members[0].get('workload_spec'), 'consumers': len(members),
                    'first_use_cell_present': bool(builds), 'build_s': total,
                    'build_s_amortized_per_consumer': total / len(members) if builds else None})
    return out


def e1_break_even(rows):
    groups = defaultdict(dict)
    for r in rows:
        if (r.get('family') == 'ingestion' or str(r.get('matrix', '')).startswith('e1')) and r.get('outcome') in METRIC_OK:
            groups[(r['workload_id'], r.get('arm'), r.get('repeat'))][r.get('ingestion')] = r
    out = []
    builds = {r['workload_id']: r['offline_workload_build_s'] for r in rows if r.get('offline_workload_build_s')}
    for (wid, arm, rep), by in groups.items():
        raw = next((v for k, v in by.items() if k and 'raw' in k), None)
        mat = next((v for k, v in by.items() if k and 'materialized' in k), None)
        if not (raw and mat):
            continue
        saved = (raw.get('ingestion_read_s') or 0) - (mat.get('ingestion_read_s') or 0)
        build = builds.get(wid)
        out.append({'workload_id': wid, 'arm': arm, 'repeat': rep, 'raw_strategy': raw.get('ingestion'),
                    'materialized_strategy': mat.get('ingestion'), 'raw_read_s': raw.get('ingestion_read_s'),
                    'materialized_read_s': mat.get('ingestion_read_s'), 'read_s_saved_per_replay': saved,
                    'workload_build_s': build,
                    'break_even_replays': build / saved if build and saved > 0 else None,
                    'note': 'raw reads likely page-cache warm (known limitation)'})
    return out


def spark_scaling(rows):
    spark = [r for r in rows if r.get('arm') == 'B1d']
    base = defaultdict(list)
    for r in rows:
        if r.get('arm') in ('B1', 'B1m') and r.get('outcome') in METRIC_OK and r.get('throughput_flows_per_s'):
            base[(r['workload_id'], r.get('instance_type'), r['arm'])].append(r['throughput_flows_per_s'])
    out = []
    ok = [r for r in spark if r.get('outcome') in METRIC_OK and r.get('throughput_flows_per_s') and not r.get('superseded_by')]
    smallest = min(ok, key=lambda r: r['nodes']) if ok else None
    for r in spark:
        rec = {k: r.get(k) for k in ('run_id', 'superseded_by', 'job_id', 'matrix', 'workload_id', 'nodes', 'outcome',
                                     'throughput_flows_per_s', 'latency_ms_p50', 'latency_ms_p95', 'job_cpu_s',
                                     'job_peak_memory_mib')}
        rec['total_vcpus'] = (r.get('nodes') or 1) * (r.get('job_cpus') or 0)
        rec['node_hours'] = (r.get('nodes') or 1) * (r.get('job_wall_s') or 0) / 3600 if r.get('job_wall_s') else None
        for arm in ('B1', 'B1m'):
            b = base.get((r.get('workload_id'), r.get('instance_type'), arm))
            rec[f'speedup_vs_{arm}'] = r['throughput_flows_per_s'] / float(np.median(b)) if b and r.get('throughput_flows_per_s') else None
            rec[f'efficiency_vs_{arm}'] = rec[f'speedup_vs_{arm}'] / r['nodes'] if rec[f'speedup_vs_{arm}'] else None
        rec['baseline_note'] = None if any(rec[f'speedup_vs_{a}'] for a in ('B1', 'B1m')) else \
            'no B1/B1m on this workload and instance type (E3 baselines deferred: final-aggregation not run)'
        rec['throughput_vs_smallest_gang'] = (r['throughput_flows_per_s'] / smallest['throughput_flows_per_s']
                                              if smallest and r.get('throughput_flows_per_s') else None)
        rec['smallest_gang_nodes'] = smallest['nodes'] if smallest else None
        out.append(rec)
    return out


# --------------------------------------------------------------------------------------------------- output

def write_csv(path, rows, first=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(first) + sorted({k for r in rows for k in r} - set(first))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval='NA')
        w.writeheader()
        for r in rows:
            w.writerow({k: ('NA' if r.get(k) is None else r.get(k)) for k in keys})


def _fmt(x, digits=4):
    if x is None:
        return 'NA'
    if isinstance(x, float):
        return f'{x:.{digits}g}'
    return str(x)


def write_md(path, title, note, rows, cols, limit=60):
    lines = [f'# {title}', '', note, '']
    lines.append('| ' + ' | '.join(cols) + ' |')
    lines.append('|' + '---|' * len(cols))
    for r in rows[:limit]:
        lines.append('| ' + ' | '.join(_fmt(r.get(c)).replace('|', '/') for c in cols) + ' |')
    if len(rows) > limit:
        lines.append(f'\n{len(rows) - limit} more rows: see the CSV.')
    path.write_text('\n'.join(lines) + '\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--collection', default='results/final-evaluation/collected')
    ap.add_argument('--workloads', default='results/final-evaluation/workloads')
    ap.add_argument('--out', default='results/final-evaluation/tables')
    a = ap.parse_args(argv)
    out = Path(a.out)
    runs = load_collection(a.collection)
    prow, rrow, outcomes, cells = [], [], [], []
    for run in runs:
        for job_id, rec in sorted(run['report']['jobs'].items()):
            job = run['jobs'].get(job_id, {})
            if 'retrieval-scalability' not in str(job.get('_plan')):
                row, extra = pipeline_row(run, job_id, rec, job)
                prow.append(row)
                if extra:
                    cells.append((row, extra))
            else:
                rrow.extend(retrieval_rows(run, job_id, rec, job))
            if rec.get('outcome') not in METRIC_OK:
                outcomes.append({'run_id': run['run_id'], 'job_id': job_id, 'cell_id': rec.get('cell_id'),
                                 'superseded_by': SUPERSEDED.get(run['run_id']), 'matrix': job.get('group'), 'arm': job.get('arm'), 'label': job.get('label'),
                                 'outcome': rec.get('outcome'), 'verdict': rec.get('verdict'), 'expected': rec.get('expect'),
                                 'attempt': rec.get('attempt'), 'reason': (str(rec.get('reason'))[:300]
                                                                           if rec.get('reason') else None),
                                 'envelope_reasons': json.dumps(rec.get('envelope_reasons')) if rec.get('envelope_reasons') else None,
                                 's3_attempt_prefix': rec.get('s3_prefix')})
    by_job = {(r['run_id'], r['job_id']): r for r in prow}
    for o in outcomes:                                        # carry the run.json refusal / failure reason
        r = by_job.get((o['run_id'], o['job_id']))
        if r and not o['reason']:
            o['reason'] = r.get('outcome_reason')
    for run in runs:                                          # envelope-verified cells are recovered, list them too
        for job_id, rec in run['report']['jobs'].items():
            if rec.get('outcome') == 'envelope_verified':
                outcomes.append({'run_id': run['run_id'], 'job_id': job_id, 'cell_id': rec.get('cell_id'),
                                 'outcome': 'envelope_verified', 'verdict': rec.get('verdict'),
                                 'reason': 'in-process memory_budget_enforced misfired (host cgroup); cap verified '
                                           'from the job envelope (experiments/reverify_budget.py)',
                                 's3_attempt_prefix': rec.get('s3_prefix')})
    live = lambda rows: [r for r in rows if not r.get('superseded_by')]
    labels = Labels(a.workloads)
    pairs = paired_differences(cells, labels)
    keys = ['deployment', 'matrix', 'arm', 'workload_spec', 'memory_budget_mib', 'retrieval_backend', 'ingestion',
            'executor', 'nodes', 'train_rows', 'n_estimators', 'max_leaf_nodes', 'instance_type', 'axes_no_seed']
    for r in prow:
        r['axes_no_seed'] = _strip_seeds(r.get('axes_json'))
    rkeys = ['experiment', 'arm', 'reference_rows', 'feature_set', 'cap_mib', 'queries', 'instance_type']
    status = {'built_from': [{'run_id': r['run_id'], 'deployment_terminal': r['report']['complete'],
                              'collection_ok': r['report']['ok']} for r in runs]}
    status['complete'] = all(x['deployment_terminal'] for x in status['built_from'])
    status['label'] = 'COMPLETE' if status['complete'] else 'INCOMPLETE: some deployments were still running'
    tables = {
        'per-run/pipeline_runs.csv': (prow, ('run_id', 'job_id', 'matrix', 'arm', 'outcome')),
        'per-run/retrieval_runs.csv': (rrow, ('run_id', 'job_id', 'experiment', 'arm', 'outcome')),
        'per-run/e5_deployments.csv': (e5_deployments(cells), ('run_id', 'job_id', 'version')),
        'per-run/amortization.csv': (amortization(prow), ('run_id', 'worker_id', 'workload_id')),
        'summary/pipeline_summary.csv': (summarize(live(prow), keys, PIPELINE_METRICS), tuple(keys) + ('metric',)),
        'summary/retrieval_summary.csv': (summarize(live(rrow), rkeys, RETRIEVAL_METRICS), tuple(rkeys) + ('metric',)),
        'summary/paired_differences.csv': (pairs, ('deployment', 'matrix', 'arm', 'baseline_arm', 'model_seed')),
        'summary/paired_claims.csv': (claims(pairs), ('deployment', 'matrix', 'arm', 'baseline_arm', 'metric', 'claim')),
        'summary/spark_scaling.csv': (spark_scaling(prow), ('run_id', 'job_id', 'nodes')),
        'summary/e1_break_even.csv': (e1_break_even(prow), ('workload_id', 'arm', 'repeat')),
        'summary/outcome_counts.csv': (
            [{'deployment': k[0], 'matrix': k[1], 'arm': k[2], 'outcome': k[3], 'jobs': v}
             for k, v in sorted(Counter((r['deployment'], r['matrix'], r['arm'], r['outcome']) for r in prow).items(),
                                key=lambda kv: tuple(str(x) for x in kv[0]))] +
            [{'deployment': _deployment(r['run_id']), 'matrix': r['experiment'], 'arm': None, 'outcome': r['outcome'],
              'jobs': 1} for r in {(x['run_id'], x['job_id']): x for x in rrow}.values()], ()),
        'outcomes/outcomes.csv': (outcomes, ('run_id', 'job_id', 'outcome')),
        'metadata/columns.csv': ([{'table': 'pipeline', 'column': k, 'unit': u, 'definition': d}
                                  for k, (u, d) in PIPELINE_METRICS.items()] +
                                 [{'table': 'retrieval', 'column': k, 'unit': u, 'definition': d}
                                  for k, (u, d) in RETRIEVAL_METRICS.items()], ('table', 'column', 'unit', 'definition')),
    }
    for name, (rows, first) in tables.items():
        write_csv(out / name, rows, first)
    (out / 'STATUS.json').write_text(json.dumps(status, indent=1))
    tag = '' if status['complete'] else ' (INCOMPLETE)'
    summ = tables['summary/pipeline_summary.csv'][0]
    key_metrics = ('throughput_flows_per_s', 'latency_ms_p95', 'accuracy_eval', 'macro_f1_eval', 'job_peak_memory_mib',
                   'job_cpu_s_per_1k_flows')
    write_md(out / 'summary' / 'pipeline_summary.md', f'Pipeline summary{tag}',
             'Mean [t-CI95] over runs per group; key metrics only. Full table: pipeline_summary.csv.',
             [r for r in summ if r['metric'] in key_metrics],
             ['deployment', 'matrix', 'arm', 'memory_budget_mib', 'metric', 'unit', 'n', 'mean', 'ci95_lo', 'ci95_hi',
              'median', 'outcomes'], limit=200)
    write_md(out / 'summary' / 'paired_claims.md', f'Paired claims{tag}',
             'All seeds must agree; non-inferiority margin -0.01. Per-seed rows: paired_differences.csv.',
             tables['summary/paired_claims.csv'][0],
             ['matrix', 'arm', 'arm_variant', 'baseline_arm', 'metric', 'seeds', 'point_mean', 'ci_lo_min',
              'ci_hi_max', 'claim'], limit=150)
    write_md(out / 'summary' / 'outcome_counts.md', f'Outcome counts{tag}', 'Jobs per outcome (final attempt).',
             tables['summary/outcome_counts.csv'][0], ['deployment', 'matrix', 'arm', 'outcome', 'jobs'], limit=300)
    write_md(out / 'summary' / 'retrieval_summary.md', f'Retrieval summary{tag}', 'Key metrics; full: retrieval_summary.csv.',
             [r for r in tables['summary/retrieval_summary.csv'][0] if r['metric'] in ('qps', 'single_p50_ms', 'peak_mib')],
             ['experiment', 'arm', 'reference_rows', 'feature_set', 'cap_mib', 'metric', 'n', 'mean', 'ci95_lo',
              'ci95_hi', 'outcomes'], limit=250)
    print(json.dumps({'status': status['label'], 'pipeline_rows': len(prow), 'retrieval_rows': len(rrow),
                      'metric_cells': len(cells), 'pairs': len(pairs),
                      'pairs_row_uid': sum(p.get('paired_by') == 'row_uid' for p in pairs),
                      'outcomes': len(outcomes), 'out': str(out)}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
