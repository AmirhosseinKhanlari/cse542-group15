"""Recompute every headline number of docs/results/00-executive-summary.md independently for each campaign.

    python -m experiments.repro_headlines --run run1=results/final-evaluation/tables \
        --run run2=results/reproducibility/run-002/tables --run run3=results/reproducibility/run-003/tables \
        --out docs/results/tables/repro_headlines.csv [--figure docs/results/figures/repro_headlines.png]

One row per headline: its value in each campaign, mean, SD, min, max, CV and relative deviation of each run from run 1.
"""
import argparse
import csv
import json
import math
from pathlib import Path


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def headlines(t):
    t = Path(t)
    ps = rows(t / 'summary/pipeline_summary.csv')
    rs = rows(t / 'summary/retrieval_summary.csv')
    pr = [r for r in rows(t / 'per-run/pipeline_runs.csv') if r.get('superseded_by') in ('', 'NA', None)]
    h = {}

    def pmean(matrix, arm, metric, axes_sub=''):
        for r in ps:
            if r['matrix'] == matrix and r['arm'] == arm and r['metric'] == metric and axes_sub in r['axes_no_seed']:
                return num(r['mean'])
        return None

    def rmean(arm, rows_, fs, metric, exp='R12'):
        for r in rs:
            if (r['experiment'], r['arm'], r['reference_rows'], r['feature_set'], r['metric']) == (exp, arm, rows_, fs, metric):
                return num(r['mean'])
        return None
    for fs in ('A', 'B'):
        ck, cks = rmean('ck', '5000000', fs, 'peak_mib'), rmean('ck-stream', '5000000', fs, 'peak_mib')
        h[f'R12 5M FS-{fs}: ck / ck-stream peak memory'] = ck / cks if ck and cks else None
        q = {a: rmean(a, '5000000', fs, 'qps') for a in ('ck', 'ck-stream', 'plain', 'packed', 'rrr')}
        best = max(v for v in q.values() if v)
        h[f'R12 5M FS-{fs}: fastest arm / rrr qps'] = best / q['rrr'] if q['rrr'] else None
        h[f'R12 5M FS-{fs}: rrr peak MiB'] = rmean('rrr', '5000000', fs, 'peak_mib')
    h['R12 5M FS-A: ck / packed qps'] = (rmean('ck', '5000000', 'A', 'qps') or 0) / (rmean('packed', '5000000', 'A', 'qps') or 1)
    ms, rw = pmean('e1-ingestion', 'B0', 'throughput_flows_per_s', 'materialized_stream'), pmean('e1-ingestion', 'B0', 'throughput_flows_per_s', 'raw_stream')
    h['E1: materialized_stream / raw_stream throughput'] = ms / rw if ms and rw else None
    r0, rk = pmean('e4-retrieval-baseline', 'R0', 'throughput_flows_per_s'), pmean('e4-retrieval', 'Rk', 'throughput_flows_per_s')
    h['E4: R0 / Rk throughput (FAISS familiarity cost)'] = r0 / rk if r0 and rk else None
    l0, l1 = pmean('e7-diagnostics', 'B0', 'throughput_flows_per_s', 'L0'), pmean('e7-diagnostics', 'B0', 'throughput_flows_per_s', 'L1')
    h['E7: B0 L1 instrumentation overhead (fraction)'] = 1 - l1 / l0 if l0 and l1 else None
    for size, spec in (('250K', '250k'), ('1M', 'cesnet-final-s0.yaml'), ('4M', '4m')):
        h[f'E6: B0 throughput at {size} (flows/s)'] = pmean('e6-scalability-b0-b1', 'B0', 'throughput_flows_per_s', spec)
    for cap_arm in ('B0', 'B1', 'B3', 'B4'):
        ok = [num(r['job_memory_limit_mib']) for r in pr if r['matrix'].startswith('e2-memory-budget') and r['arm'] == cap_arm
              and r['outcome'] in ('verified', 'envelope_verified')]
        h[f'E2b: lowest completing cap {cap_arm} (MiB; NA = none <= 1024)'] = min(ok) if ok else None
    f1 = [num(r['macro_f1_eval']) for r in pr if r['matrix'] == 'e4b-fixed-memory' and r['n_estimators'] == '20'
          and r['max_leaf_nodes'] == '4096' and r['outcome'] in ('verified', 'envelope_verified')]
    h['E4b: macro-F1 20x4096 (mean of seeds)'] = sum(f1) / len(f1) if f1 else None
    cl = [r for r in rows(t / 'summary/paired_claims.csv') if r['matrix'] == 'e5-retraining-s1' and r['arm'] == 'B2'
          and r['baseline_arm'] == 'B0' and r['metric'] == 'd_macro_f1']
    pts = [num(r['point_mean']) for r in cl if num(r['point_mean']) is not None]
    h['E5 S1: B2 vs B0 min d macro-F1 over folds'] = min(pts) if pts else None
    h['E5 S1: B2 vs B0 max d macro-F1 over folds'] = max(pts) if pts else None
    for r in rows(t / 'summary/psi_knn_contrast.csv'):
        if r['scenario'] == 'S0' and r['with_maxprob'] == 'True':
            h['PSI+kNN S0: d AUROC (psi+knn - psi)'] = num(r.get('d_auroc'))
    sp = {int(r['nodes']): num(r['throughput_flows_per_s']) for r in rows(t / 'summary/spark_scaling.csv')
          if r.get('outcome') == 'verified' and r.get('superseded_by') in ('', 'NA', None)}
    h['P2 Spark: 1+3 / 1+1 throughput'] = sp[4] / sp[2] if sp.get(4) and sp.get(2) else None
    for r in rows(t / 'summary/aws_costs.csv'):
        if r['run_id'] == 'TOTAL':
            h['AWS: estimated cost (USD)'] = num(r['usd_estimate'])
            h['AWS: node-hours'] = num(r['node_hours'])
    return h


COLORS = ('#257de0', '#f47230', '#00b894')      # categorical slots 1-3 (fixed order); shapes repeat the identity
MARKERS = ('o', 's', '^')


def figure(rows, names, path):
    """Dot plot: value of each campaign / value of the first, one row per headline that is not identical in all runs.
    Identical headlines (functional results) are listed in the caption instead of drawn."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline.optional import require
    matplotlib = require('matplotlib', 'analysis', 'figure generation')
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ref = names[0]
    drawn = [r for r in rows if r.get(ref) and all(r.get(n) is not None for n in names)
             and not r['headline'].startswith('AWS') and (r.get('cv') or 0) > 1e-6]
    same = [r for r in rows if r.get(ref) is not None and (r.get('cv') or 0) <= 1e-6]
    drawn.sort(key=lambda r: r['cv'])
    fig, ax = plt.subplots(figsize=(7.2, 0.34 * len(drawn) + 1.9))
    ax.axvline(1.0, color='#bdbdbd', linewidth=1, zorder=1)
    for band in (0.9, 1.1):
        ax.axvline(band, color='#e0e0e0', linewidth=1, linestyle=':', zorder=1)
    for i, n in enumerate(names):
        ax.scatter([r[n] / r[ref] for r in drawn], range(len(drawn)), s=36, color=COLORS[i % 3], marker=MARKERS[i % 3],
                   edgecolor='white', linewidth=1.2, zorder=3, label=n)
    ax.set_yticks(range(len(drawn)), [f"{r['headline']}  (CV {r['cv']:.2f})" for r in drawn], fontsize=7, color='#191919')
    ax.set_xlabel(f'value relative to {ref} (dotted: ±10%)', fontsize=8, color='#666666')
    ax.tick_params(axis='x', labelsize=7, colors='#666666')
    ax.tick_params(axis='y', length=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#bdbdbd')
    ax.set_title('Headline numbers across three independent AWS campaigns', fontsize=9, color='#191919', loc='left',
                 pad=18)
    ax.legend(fontsize=7, frameon=False, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=len(names),
              handletextpad=0.2, columnspacing=1.0, borderaxespad=0.2)
    fig.text(0.01, 0.01, f'Identical in all campaigns (not drawn): {len(same)} headlines, e.g. macro-F1, Δ macro-F1, '
             'PSI+kNN Δ AUROC, memory frontiers, ck/ck-stream memory.', fontsize=6.5, color='#666666')
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--figure', help='PNG: each campaign relative to the first, for every headline that varies')
    a = ap.parse_args(argv)
    runs = dict(spec.partition('=')[::2] for spec in a.run)
    names = list(runs)
    vals = {n: headlines(p) for n, p in runs.items()}
    out = []
    for k in vals[names[0]]:
        v = {n: vals[n].get(k) for n in names}
        xs = [x for x in v.values() if x is not None]
        mean = sum(xs) / len(xs) if xs else None
        sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else None
        rec = {'headline': k, **{n: v[n] for n in names}, 'mean': mean, 'sd': sd,
               'min': min(xs) if xs else None, 'max': max(xs) if xs else None,
               'cv': sd / abs(mean) if sd is not None and mean else None}
        for n in names[1:]:
            rec[f'rel_dev_{n}'] = (v[n] - v[names[0]]) / v[names[0]] if v[n] is not None and v[names[0]] else None
        out.append(rec)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), restval='NA')
        w.writeheader()
        for r in out:
            w.writerow({k: ('NA' if x is None else (round(x, 6) if isinstance(x, float) else x)) for k, x in r.items()})
    if a.figure:
        figure(out, names, a.figure)
    print(json.dumps([{k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items() if k in ['headline', *names, 'cv']}
                      for r in out], indent=0)[:4000])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
