"""Compare independent campaigns of the final evaluation against docs/plans/reproducibility-protocol.md (tiers A-E).

    python -m experiments.repro_compare \
        --run run1=results/final-evaluation/collected:results/final-evaluation/tables \
        --run run2=results/reproducibility/run-002/collected:results/reproducibility/run-002/tables \
        [--run run3=...] --out results/reproducibility/comparison

Each --run is NAME=COLLECTION_DIR:TABLES_DIR (an experiments.final_collect collection and its experiments.final_tables
output). The first run is the reference (Run 1). Superseded deployments are ignored. Cells are matched by cell id
(+ probe label); retrieval jobs by group id. Writes, under --out:
  tier_a_identity.csv      exact identity checks (hash of every deterministic artifact, per cell)
  tier_b_model.csv         prediction digests, quality deltas vs the reference, decision counts
  tier_c_outcomes.csv      outcome class per cell, with the frontier exception
  tier_d_performance.csv   per cell and metric: per-run values, mean, SD, min, max, CV, relative deviation vs run 1
  tier_e_claims.csv        paired-claim categories per run
  summary.json             counts and pass/fail per tier (the protocol's thresholds, never adjusted here)
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

SUPERSEDED = {'final-retrieval-202611300247', 'final-spark-202611300428',   # run 1 failures (fixed, rerun)
              'run003-spark-202611301322'}   # run 3: apt mirror outage at bootstrap, relaunched as ...1411b
OK = {'verified', 'envelope_verified'}
# A job can appear in two deployments when one resumes the other (RESUME_FROM): keep its best final outcome.
OUTCOME_RANK = {'verified': 0, 'envelope_verified': 0, 'oom': 1, 'refused': 1, 'blocked': 1, 'failed': 2,
                'imported': 3, 'not_run_deadline': 4, 'infrastructure': 4, 'lost': 4, 'corrupt': 4, 'pending': 5}


def better(new, old):
    """True if outcome `new` should replace `old` for the same job across deployments."""
    return old is None or OUTCOME_RANK.get(new, 9) < OUTCOME_RANK.get(old, 9)


QUALITY_TOL = 0.002          # protocol tier B.2
PERF_FLAG = 0.25             # protocol tier D
FRONTIER = 0.05              # protocol tier C exception
PERF_METRICS = ['throughput_flows_per_s', 'latency_ms_p50', 'latency_ms_p95', 'job_peak_memory_mib',
                'process_peak_rss_mib', 'job_cpu_s', 'job_wall_s', 'retrain_fit_s_mean', 'retrain_stall_s_total',
                'offline_workload_build_s', 'model_train_s', 'ingestion_read_s']
RETRIEVAL_METRICS = ['qps', 'single_p50_ms', 'window_p50_ms', 'peak_mib', 'persistent_mib', 'index_file_mib', 'build_s',
                     'load_ms', 'query_cpu_s']


def sha(path):
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:16]


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_run(collection, tables):
    cells, retrieval = {}, {}
    for col in sorted(Path(collection).glob('*/collection.json')):
        rep = json.loads(col.read_text())
        if rep['run_id'] in SUPERSEDED:
            continue
        for job_id, rec in rep['jobs'].items():
            base = col.parent / 'attempts' / job_id / str(rec.get('attempt'))
            if job_id.startswith(('R12-', 'R3-', 'R4-', 'R7-')):
                k = job_id.split('.')[0]
                if better(rec.get('outcome'), (retrieval.get(k) or {}).get('outcome')):
                    retrieval[k] = {'outcome': rec.get('outcome'), 'dir': base}
                continue
            key = (rec.get('cell_id') or job_id.split('.')[0]) + ('#' + rec['label'] if rec.get('label') else '')
            if better(rec.get('outcome'), (cells.get(key) or {}).get('outcome')):
                cells[key] = {'outcome': rec.get('outcome'), 'dir': base / 'results' / (rec.get('cell_id') or ''),
                              'outcome_json': base / 'logs' / 'job-outcome.json', 'run_id': rep['run_id']}
    rows = {}
    with open(Path(tables) / 'per-run' / 'pipeline_runs.csv') as f:
        for r in csv.DictReader(f):
            if r.get('superseded_by') not in (None, '', 'NA'):
                continue
            key = r['cell_id'] + ('#' + r['label'] if r.get('label') not in (None, '', 'NA') else '')
            rows[key] = r
    rrows = defaultdict(dict)
    with open(Path(tables) / 'per-run' / 'retrieval_runs.csv') as f:
        for r in csv.DictReader(f):
            if r.get('superseded_by') not in (None, '', 'NA') or r.get('run_id') in SUPERSEDED:
                continue
            k = r['job_id'].split('.')[0]
            if r.get('outcome') not in ('verified', 'envelope_verified') and k in rrows:
                continue                                   # imported / not-run duplicate of a resumed job
            rrows[k][r.get('arm')] = r
    claims = {}
    with open(Path(tables) / 'summary' / 'paired_claims.csv') as f:
        for r in csv.DictReader(f):
            claims[(r['matrix'], r.get('workload_id', ''), r['matched_axes'], r['arm'], r['arm_variant'],
                    r['baseline_arm'], r['baseline_variant'], r['metric'])] = r
    return {'cells': cells, 'rows': rows, 'retrieval': retrieval, 'rrows': rrows, 'claims': claims}


def cell_identity(cell):
    d = cell['dir']
    run = json.loads((d / 'run.json').read_text()) if (d / 'run.json').exists() else {}
    repro = run.get('reproducibility') or {}
    ad = run.get('adaptation') or {}
    decisions = Counter(str(e.get('action', '')).split(':')[0] for e in ad.get('update_log') or [])
    return {'workload_id': (repro.get('workload') or {}).get('workload_id'),
            'workload_manifest': (repro.get('workload') or {}).get('manifest_sha256'),
            'row_uid': sha(d / 'row_uid.npy'), 'psi': sha(d / 'psi.npy'), 'familiarity_d1': sha(d / 'familiarity_d1.npy'),
            'prediction_digest': ((run.get('correctness') or {}).get('trace') or {}).get('prediction_digest'),
            'rows_processed': (run.get('flows') or {}).get('processed') if isinstance(run.get('flows'), dict) else None,
            'deployed_versions': len(ad.get('model_versions') or []) or None,
            'decisions': json.dumps(dict(sorted(decisions.items()))) if decisions else None,
            'drift_alarms': ad.get('drift_alarms')}


def stats(values):
    v = [x for x in values if x is not None]
    if not v:
        return {}
    mean = sum(v) / len(v)
    sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else None
    return {'n_runs': len(v), 'mean': mean, 'sd': sd, 'min': min(v), 'max': max(v),
            'cv': (sd / mean) if sd is not None and mean else None}



def nested_frontier(cell, ref_status, ref_peak_mib):
    """Protocol tier C frontier exception for an arm nested in an R3 memory-capped cell (cell id ends in -cap<MiB>):
    True if the reference run killed the arm at the cap or its reference peak was within FRONTIER of the cap."""
    if '-cap' not in cell:
        return False
    cap = num(cell.rsplit('-cap', 1)[1])
    if not cap:
        return False
    return str(ref_status).startswith('killed') or (ref_peak_mib is not None and ref_peak_mib >= (1 - FRONTIER) * cap)

def write(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys or ['empty'], restval='NA')
        w.writeheader()
        for r in rows:
            w.writerow({k: 'NA' if r.get(k) is None else r[k] for k in keys})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True, help='NAME=COLLECTION:TABLES (first = reference)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    runs = {}
    for spec in a.run:
        name, _, rest = spec.partition('=')
        col, _, tab = rest.partition(':')
        runs[name] = load_run(col, tab)
    names = list(runs)
    ref = names[0]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted(set().union(*(set(r['cells']) for r in runs.values())))
    tier_a, tier_b, tier_c, tier_d, missing = [], [], [], [], []
    ident = {n: {} for n in names}
    for k in keys:
        for n in names:
            c = runs[n]['cells'].get(k)
            ident[n][k] = cell_identity(c) if c and c['outcome'] in OK else None
        # tier A: identity of deterministic artifacts (only where the cell completed in every run)
        complete = all(ident[n][k] for n in names)
        for check in ('workload_id', 'workload_manifest', 'row_uid', 'psi', 'familiarity_d1', 'rows_processed'):
            vals = {n: (ident[n][k] or {}).get(check) for n in names}
            if not complete or all(v is None for v in vals.values()):
                continue
            same = len(set(vals.values())) == 1
            tier_a.append({'cell': k, 'check': check, **{f'{n}': vals[n] for n in names}, 'equal': same,
                           'frontier_exception': False, 'pass': same})
        # tier B: model behaviour
        if complete:
            rec = {'cell': k}
            for n in names:
                rec[f'digest_{n}'] = (ident[n][k]['prediction_digest'] or '')[:16]
                for m in ('accuracy_eval', 'macro_f1_eval'):
                    rec[f'{m}_{n}'] = num(runs[n]['rows'].get(k, {}).get(m))
                rec[f'deployed_{n}'] = ident[n][k]['deployed_versions']
                rec[f'decisions_{n}'] = ident[n][k]['decisions']
                rec[f'alarms_{n}'] = ident[n][k]['drift_alarms']
            rec['digest_equal_all'] = len({rec[f'digest_{n}'] for n in names}) == 1
            for n in names[1:]:
                rec[f'digest_equal_{ref}_{n}'] = rec[f'digest_{n}'] == rec[f'digest_{ref}']
                for m in ('accuracy_eval', 'macro_f1_eval'):
                    x, y = rec[f'{m}_{n}'], rec[f'{m}_{ref}']
                    rec[f'd_{m}_{n}'] = (x - y) if x is not None and y is not None else None
                rec[f'counts_equal_{ref}_{n}'] = all(rec[f'{c}_{n}'] == rec[f'{c}_{ref}'] for c in ('deployed', 'decisions', 'alarms'))
                within = all(abs(rec[f'd_{m}_{n}']) <= QUALITY_TOL for m in ('accuracy_eval', 'macro_f1_eval')
                             if rec[f'd_{m}_{n}'] is not None)
                rec[f'tier_b_pass_{n}'] = rec[f'digest_equal_{ref}_{n}'] or (within and rec[f'counts_equal_{ref}_{n}'])
            tier_b.append(rec)
        # tier C: outcome classes
        outs = {n: (runs[n]['cells'].get(k) or {}).get('outcome') for n in names}
        if any(o is None or o in ('pending', 'running', 'blocked/pending') for o in outs.values()):
            missing.append(k)
            continue
        r1 = runs[ref]['rows'].get(k, {})
        cap, peak = num(r1.get('job_memory_limit_mib')), num(r1.get('job_peak_memory_mib'))
        frontier = bool(num(r1.get('memory_budget_mib')) and (outs[ref] == 'oom' or (cap and peak and peak >= (1 - FRONTIER) * cap)))
        tier_c.append({'cell': k, **{f'outcome_{n}': outs[n] for n in names}, 'same': len(set(outs.values())) == 1,
                       'frontier_exception': frontier,
                       'tier_c_pass': len(set(outs.values())) == 1 or frontier})
        # tier D: performance
        for m in PERF_METRICS:
            vals = {n: num(runs[n]['rows'].get(k, {}).get(m)) if outs[n] in OK else None for n in names}
            if all(v is None for v in vals.values()):
                continue
            s = stats(list(vals.values()))
            rec = {'kind': 'pipeline', 'cell': k, 'matrix': r1.get('matrix'), 'arm': r1.get('arm'), 'metric': m,
                   **{f'{n}': vals[n] for n in names}, **s}
            for n in names[1:]:
                rec[f'rel_dev_{n}'] = ((vals[n] - vals[ref]) / vals[ref]) if vals[n] is not None and vals[ref] else None
            rec['flag_gt_25pct'] = any(abs(rec.get(f'rel_dev_{n}') or 0) > PERF_FLAG for n in names[1:])
            tier_d.append(rec)
    # retrieval: identity of arm outcomes and exactness, plus performance
    rkeys = sorted(set().union(*(set(r['retrieval']) for r in runs.values())))
    for k in rkeys:
        outs = {n: (runs[n]['retrieval'].get(k) or {}).get('outcome') for n in names}
        if not any(o is None or o in ('pending', 'running', 'blocked/pending') for o in outs.values()):
            tier_c.append({'cell': k, **{f'outcome_{n}': outs[n] for n in names}, 'same': len(set(outs.values())) == 1,
                           'frontier_exception': False, 'tier_c_pass': len(set(outs.values())) == 1})
        arms = sorted(set().union(*(set(runs[n]['rrows'].get(k, {})) for n in names)) - {None, '', 'NA'})
        if any(outs[n] is None or outs[n] in ('pending', 'running', 'blocked/pending') for n in names):
            missing.append(k)
            continue
        for arm in arms:
            status = {n: runs[n]['rrows'].get(k, {}).get(arm, {}).get('arm_status') for n in names}
            exact = {n: runs[n]['rrows'].get(k, {}).get(arm, {}).get('exact') for n in names}
            # Protocol tier C exception, applied to arms nested in an R3 memory-capped cell: an arm OOM-killed at its cap in
            # the reference run (or whose reference peak was within 5% of the cap) may flip; it is a frontier observation.
            near = nested_frontier(k, status[ref], num(runs[ref]['rrows'].get(k, {}).get(arm, {}).get('peak_mib')))
            same = len(set(status.values())) == 1
            tier_a.append({'cell': f'{k}/{arm}', 'check': 'retrieval_arm_status', **status, 'equal': same,
                           'frontier_exception': near and not same, 'pass': same or near})
            ok = all(str(v) in ('True', 'NA', 'None', '') for v in exact.values())
            tier_a.append({'cell': f'{k}/{arm}', 'check': 'retrieval_exact', **exact, 'equal': ok,
                           'frontier_exception': False, 'pass': ok})
            for m in RETRIEVAL_METRICS:
                vals = {n: num(runs[n]['rrows'].get(k, {}).get(arm, {}).get(m)) for n in names}
                if all(v is None for v in vals.values()):
                    continue
                s = stats(list(vals.values()))
                rec = {'kind': 'retrieval', 'cell': f'{k}/{arm}', 'metric': m, **{f'{n}': vals[n] for n in names}, **s}
                for n in names[1:]:
                    rec[f'rel_dev_{n}'] = ((vals[n] - vals[ref]) / vals[ref]) if vals[n] is not None and vals[ref] else None
                rec['flag_gt_25pct'] = any(abs(rec.get(f'rel_dev_{n}') or 0) > PERF_FLAG for n in names[1:])
                tier_d.append(rec)
    # tier E: claims
    tier_e = []
    for k in sorted(set().union(*(set(r['claims']) for r in runs.values()))):
        cl = {n: (runs[n]['claims'].get(k) or {}).get('claim') for n in names}
        pts = {n: num((runs[n]['claims'].get(k) or {}).get('point_mean')) for n in names}
        tier_e.append({'matrix': k[0], 'workload_id': k[1][:12], 'arm': k[3], 'arm_variant': k[4], 'baseline_arm': k[5],
                       'baseline_variant': k[6], 'metric': k[7], **{f'claim_{n}': cl[n] for n in names},
                       **{f'point_{n}': pts[n] for n in names}, 'same_claim': len(set(cl.values())) == 1})
    write(out / 'tier_a_identity.csv', tier_a)
    write(out / 'tier_b_model.csv', tier_b)
    write(out / 'tier_c_outcomes.csv', tier_c)
    write(out / 'tier_d_performance.csv', tier_d)
    write(out / 'tier_e_claims.csv', tier_e)
    summary = {'runs': names, 'reference': ref, 'missing_cells': len(set(missing)),
               'complete': not missing,
               'tier_a': {'checks': len(tier_a), 'failed': sum(not r['pass'] for r in tier_a),
                          'frontier_flips': sum(r['frontier_exception'] for r in tier_a)},
               'tier_b': {'cells': len(tier_b), **{f'pass_{n}': sum(bool(r.get(f'tier_b_pass_{n}')) for r in tier_b)
                                                    for n in names[1:]},
                          'digest_equal_all': sum(bool(r['digest_equal_all']) for r in tier_b)},
               'tier_c': {'cells': len(tier_c), 'failed': sum(not r['tier_c_pass'] for r in tier_c),
                          'frontier_flips': sum(r['frontier_exception'] and not r['same'] for r in tier_c)},
               'tier_d': {'comparisons': len(tier_d), 'flagged_gt_25pct': sum(bool(r['flag_gt_25pct']) for r in tier_d)},
               'tier_e': {'claims': len(tier_e), 'changed': sum(not r['same_claim'] for r in tier_e)}}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
