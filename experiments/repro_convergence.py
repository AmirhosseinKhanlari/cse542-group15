"""R12 FS-B: measured convergence of the bitmap arms (ck, ck-stream) toward the packed scan, and its extrapolation.

    python -m experiments.repro_convergence --run run1=results/final-evaluation/tables \
        --run run2=results/reproducibility/run-002/tables --run run3=results/reproducibility/run-003/tables \
        --out docs/results/tables/r12_fsb_convergence.csv

Reads each campaign's per-run retrieval table (R12, feature set B, verified exact arms) and writes, per arm pair and
reference size, the mean batched qps ratio in each campaign (MEASURED rows), then one least-squares fit of
log(ratio) on log10(rows) per arm pair, pooled over campaigns, and the size where the fitted ratio reaches 1
(EXTRAPOLATED rows). The extrapolation is descriptive: four sizes over about one decade, no mechanism is modelled.
"""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

PAIRS = (('ck-stream', 'packed'), ('ck', 'packed'))


def means(tables):
    acc = defaultdict(list)
    with open(Path(tables) / 'per-run' / 'retrieval_runs.csv') as f:
        for r in csv.DictReader(f):
            if (r['experiment'] != 'R12' or r['feature_set'] != 'B' or r.get('superseded_by') not in ('', 'NA', None)
                    or str(r.get('exact')) != 'True'):
                continue
            try:
                acc[(r['arm'], int(float(r['reference_rows'])))].append(float(r['qps']))
            except (TypeError, ValueError):
                continue
    return {k: statistics.mean(v) for k, v in acc.items()}


def fit(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    resid = [y - (a + b * x) for x, y in zip(xs, ys)]
    se = math.sqrt(sum(e * e for e in resid) / (len(xs) - 2) / sxx)
    return mx, my, b, se


def crossing(mx, my, slope):
    """Rows where the line through the centroid (mx, my) with this slope reaches log ratio 0; None if it never does."""
    return round(10 ** (mx - my / slope)) if slope < 0 else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True, help='NAME=TABLES_DIR')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    runs = dict(spec.partition('=')[::2] for spec in a.run)
    m = {n: means(t) for n, t in runs.items()}
    sizes = sorted({s for v in m.values() for (_, s) in v})
    rows = []
    for num, den in PAIRS:
        pts = []
        for s in sizes:
            rec = {'kind': 'measured', 'pair': f'{num}/{den}', 'reference_rows': s}
            for n in runs:
                if (num, s) in m[n] and (den, s) in m[n]:
                    ratio = m[n][(num, s)] / m[n][(den, s)]
                    rec[f'qps_ratio_{n}'] = round(ratio, 4)
                    pts.append((math.log10(s), math.log(ratio)))
            rows.append(rec)
        for label, use in (('all sizes', pts), ('>= 1M rows', [p for p in pts if p[0] >= 6])):
            mx, my, b, se = fit([p[0] for p in use], [p[1] for p in use])
            # slope uncertainty only, pivoting about the centroid (the fitted ratio there is well determined)
            rows.append({'kind': 'extrapolated', 'pair': f'{num}/{den}', 'fit_points': f'{label} ({len(use)})',
                         'log_ratio_slope_per_decade': round(b, 4), 'slope_se': round(se, 4),
                         'ratio_1_at_rows_est': crossing(mx, my, b),
                         'ratio_1_at_rows_steeper_2se': crossing(mx, my, b - 2 * se),
                         'ratio_1_at_rows_shallower_2se': crossing(mx, my, b + 2 * se)})
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval='NA')
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: v for k, v in r.items() if v not in (None, 'NA')})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
