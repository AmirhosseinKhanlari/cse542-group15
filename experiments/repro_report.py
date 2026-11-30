"""Small, committed reproducibility tables and a figure from an experiments.repro_compare output.

    python -m experiments.repro_report --compare results/reproducibility/comparison \
        --costs run1=results/final-evaluation/tables/summary/aws_costs.csv \
        --costs run2=results/reproducibility/run-002/tables/summary/aws_costs.csv [--costs run3=...] \
        --out docs/results/tables --figures docs/results/figures

Writes repro_summary.json and CSVs prefixed repro_ (identity failures, model behaviour, outcome differences, key
per-cell performance, per-family variability, claims, costs) plus figures/repro_variability.png.
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

KEY_PIPELINE = ('throughput_flows_per_s', 'latency_ms_p95', 'job_peak_memory_mib', 'job_cpu_s', 'retrain_fit_s_mean')
KEY_RETRIEVAL = ('qps', 'single_p50_ms', 'peak_mib', 'build_s')


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write(path, rows, keys=None):
    keys = keys or (list(rows[0]) if rows else ['empty'])
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval='NA', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--compare', required=True)
    ap.add_argument('--costs', action='append', default=[])
    ap.add_argument('--out', default='docs/results/tables')
    ap.add_argument('--figures', default='docs/results/figures')
    a = ap.parse_args(argv)
    c, out = Path(a.compare), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((c / 'summary.json').read_text())
    runs = summary['runs']
    # every unequal identity check: protocol failures (pass False) and frontier observations (frontier_exception True)
    write(out / 'repro_identity_failures.csv', [r for r in read(c / 'tier_a_identity.csv') if r['equal'] != 'True'],
          ['cell', 'check', *runs, 'equal', 'frontier_exception', 'pass'])
    tb = read(c / 'tier_b_model.csv')
    write(out / 'repro_model.csv', tb)
    tc = read(c / 'tier_c_outcomes.csv')
    write(out / 'repro_outcome_differences.csv', [r for r in tc if r['same'] != 'True'])
    td = read(c / 'tier_d_performance.csv')
    key = [r for r in td if (r['kind'] == 'pipeline' and r['metric'] in KEY_PIPELINE) or
           (r['kind'] == 'retrieval' and r['metric'] in KEY_RETRIEVAL)]
    write(out / 'repro_performance_key.csv', key)
    fam = defaultdict(list)
    for r in td:
        family = (r.get('matrix') or r['cell'].split('-')[0]) if r['kind'] == 'pipeline' else r['cell'].split('-')[0]
        fam[(r['kind'], family, r['metric'])].append(r)
    var = []
    for (kind, family, metric), rs in sorted(fam.items()):
        cvs = [num(r.get('cv')) for r in rs if num(r.get('cv')) is not None]
        devs = [abs(num(r.get(f'rel_dev_{n}'))) for r in rs for n in runs[1:] if num(r.get(f'rel_dev_{n}')) is not None]
        var.append({'kind': kind, 'family': family, 'metric': metric, 'cells': len(rs),
                    'median_cv': round(statistics.median(cvs), 4) if cvs else None,
                    'max_cv': round(max(cvs), 4) if cvs else None,
                    'median_abs_rel_dev_vs_run1': round(statistics.median(devs), 4) if devs else None,
                    'max_abs_rel_dev_vs_run1': round(max(devs), 4) if devs else None,
                    'flagged_gt_25pct': sum(r['flag_gt_25pct'] == 'True' for r in rs)})
    write(out / 'repro_variability_by_family.csv', var)
    write(out / 'repro_claims.csv', read(c / 'tier_e_claims.csv'))
    costs = []
    for spec in a.costs:
        name, _, path = spec.partition('=')
        for r in read(path):
            if r['run_id'] == 'TOTAL':
                costs.append({'campaign': name, 'instances': r['instances'], 'node_hours': r['node_hours'],
                              'usd_estimate': r['usd_estimate']})
    write(out / 'repro_costs.csv', costs, ['campaign', 'instances', 'node_hours', 'usd_estimate'])
    (out / 'repro_summary.json').write_text(json.dumps(summary, indent=1))
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from pipeline.optional import require
        matplotlib = require('matplotlib', 'analysis', 'figure generation')
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        # family x metric heatmap of the median per-cell CV across campaigns (one sequential hue, light = stable)
        cols = [('throughput', ('throughput_flows_per_s', 'qps')), ('latency', ('latency_ms_p95', 'single_p50_ms')),
                ('CPU / build', ('job_cpu_s', 'build_s')), ('peak memory', ('job_peak_memory_mib', 'peak_mib'))]
        cv = {(v['family'], v['metric']): v['median_cv'] for v in var if v['median_cv'] is not None}
        fams = sorted({f for f, _ in cv}, key=lambda f: (f.startswith('R'), f))
        grid = [[next((cv[(f, m)] for m in ms if (f, m) in cv), None) for _, ms in cols] for f in fams]
        ramp = LinearSegmentedColormap.from_list('blue', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
        vmax = 0.25
        fig, ax = plt.subplots(figsize=(6.2, 0.26 * len(fams) + 1.4))
        for y, row in enumerate(grid):
            for x, val in enumerate(row):
                if val is None:
                    ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor='#efefef', edgecolor='white', linewidth=2))
                    ax.text(x + 0.5, y + 0.5, 'n/a', ha='center', va='center', fontsize=6, color='#666666')
                    continue
                ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor=ramp(min(val, vmax) / vmax), edgecolor='white',
                                           linewidth=2))
                ax.text(x + 0.5, y + 0.5, f'{val:.3f}', ha='center', va='center', fontsize=6.5,
                        color='white' if val / vmax > 0.55 else '#191919')
        ax.set_xlim(0, len(cols)); ax.set_ylim(len(fams), 0)
        ax.set_xticks([x + 0.5 for x in range(len(cols))], [c for c, _ in cols], fontsize=8)
        ax.xaxis.tick_top()
        ax.set_yticks([y + 0.5 for y in range(len(fams))], fams, fontsize=7)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title('Run-to-run variability: median per-cell CV across 3 campaigns\n'
                     '(retrieval families R*: qps, single-query p50, build time, peak MiB)', fontsize=8.5, color='#191919')
        sm = plt.cm.ScalarMappable(cmap=ramp, norm=plt.Normalize(0, vmax))
        cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label('median CV (capped at 0.25)', fontsize=7, color='#666666')
        cb.ax.tick_params(labelsize=6)
        fig.tight_layout()
        Path(a.figures).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(a.figures) / 'repro_variability.png', dpi=120)
    except ImportError as exc:
        print(f'figure skipped: {exc}')
    print(json.dumps({'identity_failures': sum(1 for _ in read(out / 'repro_identity_failures.csv')),
                      'model_cells': len(tb), 'outcome_differences': sum(r['same'] != 'True' for r in tc),
                      'key_performance_rows': len(key), 'families': len(var)}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
