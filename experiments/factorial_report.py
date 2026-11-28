"""Tables and crossovers for the factorial k / radius sweeps (`rust_distributed_bench bench --sweep r k`).

    python -m experiments.factorial_report RUN_DIR [RUN_DIR ...] --out NEW_DIR

Reads every verified record in each RUN_DIR/trials.jsonl (records with an `error` are skipped; the bench only
writes a successful record after an exact oracle comparison) and writes, without overwriting:

* `points.csv`: one row per (reference, population, arm, W, k, r) with the median, min and max throughput over
  repetitions, batch latency percentiles, per-query request/response bytes, coordinator reduce time, summed and
  slowest-shard worker compute, and k-stop levels per query when recorded.
* `report.md`: the radius sweep at k=1 and the k sweep at r=57 per (reference, population, W), and the located
  crossovers: the first radius at which arm X stops beating arm Y (compute), and the first k at which partition
  (TOP1) responses exceed histogram (HST1) responses (communication).

A crossover is reported between the last point where the first arm wins and the next point where it loses, by the
median over repetitions; it is "not reached" when one arm wins at every swept point. Medians of few repetitions
cannot resolve differences inside the run-to-run spread, so the min-max columns are kept next to every median.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

COMPUTE_PAIRS = [('C', 'B'), ('Ck', 'B'), ('D', 'B'), ('Dk', 'B'), ('Bw', 'B'), ('Ck', 'C'), ('Ck', 'Bw')]
FIELDS = ['reference', 'population', 'arm', 'W', 'k', 'r', 'reps', 'qps_median', 'qps_min', 'qps_max',
          'batch_p50_ms', 'batch_p95_ms', 'req_bytes_per_query', 'resp_bytes_per_query', 'reduce_ms',
          'worker_compute_ms', 'max_shard_compute_ms', 'kstop_levels_per_query']


def load(paths):
    groups = {}
    for path in paths:
        for line in (Path(path) / 'trials.jsonl').read_text().splitlines():
            r = json.loads(line)
            if 'error' in r or len(r['configs']) != 1:
                continue
            (k, radius), = r['configs']
            key = (r.get('reference', ''), r['population'], r['arm'], r['w'], k, radius)
            groups.setdefault(key, []).append(r)
    return groups


def queries(r):
    return round(r['qps'] * r['end_to_end_ns'] / 1e9)


def point(key, rows):
    def med(fn):
        values = [v for r in rows if (v := fn(r)) is not None]
        return float(np.median(values)) if values else None

    qps = [r['qps'] for r in rows]
    lat = np.concatenate([r['batch_ns'] for r in rows]) / 1e6

    def shard_max(r):
        values = [v for f, v in r.items() if f.startswith('worker.') and f.endswith('.compute_ns')]
        return max(values) / 1e6 if values else None

    return dict(zip(FIELDS, [*key, len(rows), float(np.median(qps)), min(qps), max(qps),
                             *np.percentile(lat, [50, 95]).tolist(),
                             med(lambda r: r['request_bytes'] / queries(r) if 'request_bytes' in r else None),
                             med(lambda r: r['response_bytes'] / queries(r) if 'response_bytes' in r else None),
                             med(lambda r: r['reduce_ns'] / 1e6 if 'reduce_ns' in r else None),
                             med(lambda r: r['worker_compute_ns'] / 1e6 if 'worker_compute_ns' in r else None),
                             med(shard_max),
                             med(lambda r: r['kstop_levels'] / queries(r) if r.get('kstop_levels') else None)]))


def crossings(xs, first, second):
    """Every sign change of `first > second` along xs, as (x before, x after) pairs."""
    wins = [a > b for a, b in zip(first, second)]
    return [(xs[i - 1], xs[i]) for i in range(1, len(wins)) if wins[i] != wins[i - 1]]


def crossover(xs, first, second):
    """(last x where the initial winner wins, next x where it loses, first > second initially) for the first sign
    change, or None if the sign never changes."""
    flips = crossings(xs, first, second)
    return (*flips[0], first[0] > second[0]) if flips else None


def noisy(xs, first, second):
    flips = crossings(xs, first, second)
    return f' The order changes {len(flips)} times along the sweep; compare the min–max ranges.' if len(flips) > 1 else ''


def fmt(v, digits=0):
    return '–' if v is None else f'{v:,.{digits}f}'


def section(points, sweep, fixed):
    """Markdown for one sweep ('r' at k=1 or 'k' at r=57) of one (reference, population, W)."""
    var = 'r' if sweep == 'r' else 'k'
    sel = [p for p in points if (p['k'] == 1 if sweep == 'r' else p['r'] == 57)]
    xs = sorted({p[var] for p in sel})
    arms = [a for a in ('A', 'B', 'Bw', 'C', 'Ck', 'D', 'Dk') if any(p['arm'] == a for p in sel)]
    if len(xs) < 2 or not arms:
        return []
    by = {(p['arm'], p[var]): p for p in sel}
    title = 'Radius sweep at k = 1' if sweep == 'r' else 'k sweep at r = 57 (no radius bound)'
    lines = [f'#### {title} ({fixed})', '', 'Median queries/s (min–max over repetitions):', '',
             '| ' + var + ' | ' + ' | '.join(arms) + ' |', '|---:|' + '---:|' * len(arms)]
    for x in xs:
        cells = []
        for a in arms:
            p = by.get((a, x))
            cells.append('–' if p is None else f"{fmt(p['qps_median'])} ({fmt(p['qps_min'])}–{fmt(p['qps_max'])})")
        lines.append(f'| {x} | ' + ' | '.join(cells) + ' |')
    lines.append('')
    found = []
    for a, b in COMPUTE_PAIRS:
        common = [x for x in xs if (a, x) in by and (b, x) in by]
        if len(common) < 2:
            continue
        c = crossover(common, [by[a, x]['qps_median'] for x in common], [by[b, x]['qps_median'] for x in common])
        if c is None:
            winner = a if by[a, common[0]]['qps_median'] > by[b, common[0]]['qps_median'] else b
            found.append(f'- {a} vs {b}: no crossover; {winner} is faster at every swept {var} ({common[0]}–{common[-1]}).')
        else:
            lo, hi, first_wins = c
            lead, trail = (a, b) if first_wins else (b, a)
            note = noisy(common, [by[a, x]['qps_median'] for x in common], [by[b, x]['qps_median'] for x in common])
            found.append(f'- {a} vs {b}: {lead} is faster up to {var} = {lo}; {trail} is faster from {var} = {hi}.{note}')
    if sweep == 'k' and all(('A', x) in by and ('B', x) in by for x in xs):
        resp = [(x, by['A', x]['resp_bytes_per_query'], by['B', x]['resp_bytes_per_query']) for x in xs]
        if all(r[1] is not None and r[2] is not None for r in resp):
            lines += ['Response bytes per query (all links) and coordinator reduce ms per run:', '',
                      '| k | A (TOP1) bytes | B (HST1) bytes | A reduce ms | B reduce ms |', '|---:|---:|---:|---:|---:|']
            for x, ra, rb in resp:
                lines.append(f"| {x} | {fmt(ra, 1)} | {fmt(rb, 1)} | {fmt(by['A', x]['reduce_ms'], 2)} | {fmt(by['B', x]['reduce_ms'], 2)} |")
            lines.append('')
            c = crossover([r[0] for r in resp], [-r[1] for r in resp], [-r[2] for r in resp])
            if c is None:
                smaller = 'A (TOP1)' if resp[0][1] < resp[0][2] else 'B (HST1)'
                found.append(f'- Communication: no crossover; {smaller} responses are smaller at every swept k.')
            else:
                lo, hi, a_smaller = c
                first, then = ('A (TOP1)', 'B (HST1)') if a_smaller else ('B (HST1)', 'A (TOP1)')
                found.append(f'- Communication: {first} responses are smaller up to k = {lo}; {then} from k = {hi}.')
    levels = [p for p in sel if p['kstop_levels_per_query'] is not None]
    if levels:
        lines += ['k-stop distance levels evaluated per query (baseline C/D evaluate min(r, valid) + 1):', '',
                  '| ' + var + ' | ' + ' | '.join(sorted({p['arm'] for p in levels})) + ' |',
                  '|---:|' + '---:|' * len({p['arm'] for p in levels})]
        for x in xs:
            row = [fmt(by[a, x]['kstop_levels_per_query'], 2) if (a, x) in by and by[a, x]['kstop_levels_per_query'] is not None
                   else '–' for a in sorted({p['arm'] for p in levels})]
            lines.append(f'| {x} | ' + ' | '.join(row) + ' |')
        lines.append('')
    return lines + ['Crossovers (by median):', '', *found, '']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('inputs', nargs='+', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    groups = load(args.inputs)
    if not groups:
        raise SystemExit('no single-configuration verified records found')
    points = [point(key, rows) for key, rows in sorted(groups.items())]
    args.out.mkdir()
    with (args.out / 'points.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(points)
    lines = ['# Factorial k / radius sweep', '', f'Inputs: {", ".join(str(i) for i in args.inputs)}', '',
             'All records passed the exact vote-cell oracle before they were written. W = 0 is one direct process;',
             'W >= 1 is a coordinator plus W TCP workers.', '']
    for ref, n, w in sorted({(p['reference'], p['population'], p['W']) for p in points}):
        sub = [p for p in points if (p['reference'], p['population'], p['W']) == (ref, n, w)]
        fixed = f'{ref or "unlabelled"} reference, N = {n:,}, W = {w}'
        lines += section(sub, 'r', fixed) + section(sub, 'k', fixed)
    with (args.out / 'report.md').open('x') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"{len(points)} points -> {args.out / 'points.csv'}, {args.out / 'report.md'}")


if __name__ == '__main__':
    main()
