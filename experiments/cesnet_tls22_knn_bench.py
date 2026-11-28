"""CESNET-TLS22 M4-Q: workload-dependent exact kNN retrieval benchmark of the native arms B, C, D, Ck, Dk.

    python -m experiments.cesnet_tls22_knn_bench stage  M2_STAGE OUT --sizes 100000 1000000 [--calibration 500]
    python -m experiments.cesnet_tls22_knn_bench grid   OUT --fs A --size 100000 [--ks 1 5 10 50 100]
    python -m experiments.cesnet_tls22_knn_bench bench  BINARY OUT RUN --fs A --size 100000 [--reps 3] [--configs k:r ...]
    python -m experiments.cesnet_tls22_knn_bench report RUN [RUN ...] --out REPORT_DIR

Arms (verified mapping; ``native_bench worker knn METHOD``):

    B  = histogram                     packed brute force: nibble-packed reference, every row's mismatch count,
                                       class-by-distance histogram (KnnIndex, Method::Histogram)
    C  = bitmap-histogram              ordinary bitmap: one row bitmap per nonempty (feature, bin) token,
                                       bit-sliced match counters, equality masks per distance level
    D  = color-bitmap-histogram        C with token -> color mapping (exact partition refinement); one bitmap
                                       per color class; a shared bitmap is added once per matching token
    Ck = bitmap-histogram-kstop        C with k-aware extraction (stop once every (k, r) cutoff is settled)
    Dk = color-bitmap-histogram-kstop  D with k-aware extraction

Contract (all arms): distance = number of query-valid features whose bin differs; for (k, r) every reference
row with distance <= cutoff is counted, where cutoff = min(r, smallest d with #rows(<= d) >= k) (tie-inclusive,
radius-inclusive). Duplicate rows count separately. Results are per-class counts (here one class, so the
neighbor count), not neighbor identities.

Every trial is one fresh worker process answering one configuration over the same evaluation queries; its
votes must equal an independent NumPy oracle for every query (every repetition), and on repetition 0 the arm's
own class-by-distance cells must equal the oracle's distance histogram up to each query's cutoff.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from experiments.cesnet_tls22_stats import read_rows

ARMS = {'B': 'histogram', 'C': 'bitmap-histogram', 'D': 'color-bitmap-histogram',
        'Ck': 'bitmap-histogram-kstop', 'Dk': 'color-bitmap-histogram-kstop'}
KS = (1, 5, 10, 50, 100)
LEVELS = (('very_tight', 0.10), ('tight', 0.25), ('medium', 0.50), ('broad', 0.90))
GIB = 2**30


def _json(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
        f.write('\n')


def _sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


# --------------------------------------------------------------------------------------------- oracle

def distance_histogram(ref, queries, chunk=8192, block=8):
    """hist[q, d] = number of reference rows at distance d (mismatches over the query's valid features).

    Direct element comparisons in NumPy; shares no code with any Rust arm.
    """
    f = ref.shape[1]
    out = np.zeros((len(queries), f + 1), np.int64)
    valid = queries >= 0
    for a in range(0, len(ref), chunk):
        r = ref[a:a + chunk]
        for i in range(0, len(queries), block):
            qb, vb = queries[i:i + block], valid[i:i + block]
            d = ((r[None, :, :] != qb[:, None, :]) & vb[:, None, :]).sum(axis=2)
            for j in range(len(qb)):
                out[i + j] += np.bincount(d[j], minlength=f + 1)
    return out


def oracle_votes(hist, k, r):
    """Tie-inclusive, radius-inclusive neighbor count per query (one class)."""
    if r < 0:
        return np.zeros(len(hist), np.int64)
    prefix = np.cumsum(hist[:, :min(r, hist.shape[1] - 1) + 1], axis=1)
    reach = prefix >= k
    first = np.where(reach.any(axis=1), reach.argmax(axis=1), prefix.shape[1] - 1)
    return prefix[np.arange(len(hist)), first]


def cutoffs(hist, k, r):
    """Cutoff level per query: min(r, first d with prefix >= k), capped at the last level."""
    width = hist.shape[1]
    prefix = np.cumsum(hist, axis=1)
    reach = prefix >= k
    first = np.where(reach.any(axis=1), reach.argmax(axis=1), width - 1)
    return np.minimum(first, min(max(r, 0), width - 1))


# ---------------------------------------------------------------------------------------------- stage

def stage(src, out, sizes, calibration):
    """Native stage directories per feature set: prefixes of the M2 reference, disjoint query sets, oracle."""
    from experiments.cesnet_tls22_memory import StageMeter
    src, out = Path(src), Path(out)
    manifest = json.loads((src / 'stage.json').read_text())
    with StageMeter('knn_stage', out) as meter:
        record = {'source_stage': str(src), 'source_files_sha256': manifest['files_sha256'], 'sizes': sizes,
                  'calibration_queries': calibration, 'feature_sets': {}}
        for fs in ('A', 'B'):
            d = out / fs
            d.mkdir(parents=True)
            counts = np.asarray(manifest['feature_sets'][fs]['bin_counts'], dtype=np.int64)
            q_all = read_rows(src / manifest['files'][f'{fs}_queries'], 0, 10**9)
            cal, ev = q_all[:calibration], q_all[calibration:]
            np.save(d / 'calibration_queries.npy', cal)
            info = {'features': int(len(counts)), 'max_bins': int(counts.max()),
                    'evaluation_queries': int(len(ev)), 'calibration_queries': int(len(cal)), 'sizes': {}}
            for n in sizes:
                ref = read_rows(src / manifest['files'][f'{fs}_reference'], 0, n)
                if len(ref) != n or (ref < 0).any():
                    raise ValueError('reference prefix missing or incomplete')
                np.save(d / f'{n}_reference.npy', ref)
                np.save(d / f'{n}_counts.npy', counts)
                np.save(d / f'{n}_labels.npy', np.zeros(n, np.int64))          # one class: neighbor counts
                np.save(d / f'{n}_knn_queries.npy', ev)
                t0 = time.perf_counter()
                np.save(d / f'{n}_oracle_eval.npy', distance_histogram(ref, ev))
                np.save(d / f'{n}_oracle_cal.npy', distance_histogram(ref, cal))
                info['sizes'][n] = {'oracle_seconds': time.perf_counter() - t0,
                                    'files_sha256': {p.name: _sha(p) for p in sorted(d.glob(f'{n}_*.npy'))}}
                del ref
            info['calibration_queries_sha256'] = _sha(d / 'calibration_queries.npy')
            record['feature_sets'][fs] = info
        meter.extra['feature_sets'] = list(record['feature_sets'])
    # Tie the NumPy histogram oracle to the repository's existing kNN oracle on a subset.
    from experiments.rust_native_stage import knn_oracle
    checks = []
    for fs in ('A', 'B'):
        n = min(sizes)
        ref = np.load(out / fs / f'{n}_reference.npy')
        ev = np.load(out / fs / f'{n}_knn_queries.npy')[:40]
        hist = np.load(out / fs / f'{n}_oracle_eval.npy')[:40]
        width = hist.shape[1] - 1
        configs = [(1, 0), (1, 2), (5, 3), (10, width), (100, width // 2), (50, 1)]
        expected = knn_oracle(ref, np.zeros(n, np.int64), ev, configs, classes=1)[:, :, 0]
        got = np.stack([oracle_votes(hist, k, r) for k, r in configs])
        checks.append({'fs': fs, 'size': n, 'queries': 40, 'configs': configs,
                       'equal_to_rust_native_stage_knn_oracle': bool(np.array_equal(expected, got))})
    record['oracle_crosscheck'] = checks
    _json(out / 'knn_stage.json', record)
    if not all(c['equal_to_rust_native_stage_knn_oracle'] for c in checks):
        raise SystemExit(f'oracle cross-check failed: {checks}')
    print(json.dumps(checks))


# ----------------------------------------------------------------------------------------------- grid

def grid(out, fs, size, ks):
    """Radius grid per k from the calibration queries' exact k-th neighbor distance d_k (quantiles q10, q25,
    q50, q90 of d_k, taken as observed integer distances), plus r = F (unbounded: pure tie-inclusive kNN)."""
    d = Path(out) / fs
    cal = np.load(d / f'{size}_oracle_cal.npy')
    width = cal.shape[1] - 1
    result = {'fs': fs, 'size': size, 'features': width, 'calibration_queries': len(cal), 'k': {}}
    for k in ks:
        dk = cutoffs(cal, k, width)
        radii = {name: int(np.quantile(dk, q, method='inverted_cdf')) for name, q in LEVELS}
        radii['very_broad'] = width
        result['k'][k] = {'dk_quantiles': {f'q{int(q * 100)}': int(np.quantile(dk, q, method='inverted_cdf'))
                                           for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)},
                          'dk_mean': float(dk.mean()), 'radii': radii}
    configs = []
    for k, v in result['k'].items():
        seen = {}
        for name, r in v['radii'].items():
            seen.setdefault(r, []).append(name)
        configs += [{'k': int(k), 'r': r, 'levels': names} for r, names in sorted(seen.items())]
    result['configs'] = configs
    path = d / f'{size}_grid.json'
    _json(path, result)
    print(json.dumps({'fs': fs, 'size': size, 'configs': [(c['k'], c['r'], '/'.join(c['levels'])) for c in configs]}))


# ---------------------------------------------------------------------------------------------- bench

def _metrics(text):
    out = {}
    for line in text.splitlines():
        if ' ' in line:
            k, v = line.split(' ', 1)
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def bench(binary, out, run, fs, size, reps, configs, arms, budget_gib, guard_gib, provenance):
    import psutil
    out, run = Path(out), Path(run)
    d = out / fs
    hist = np.load(d / f'{size}_oracle_eval.npy')
    if configs:
        grid_configs = [{'k': int(c.split(':')[0]), 'r': int(c.split(':')[1]), 'levels': ['manual']} for c in configs]
    else:
        grid_configs = json.loads((d / f'{size}_grid.json').read_text())['configs']
    run.mkdir(parents=True, exist_ok=False)
    scratch = run / 'scratch'
    scratch.mkdir()
    meta = {'binary': str(binary), 'binary_sha256': _sha(binary), 'fs': fs, 'size': size, 'reps': reps,
            'arms': {a: ARMS[a] for a in arms}, 'configs': grid_configs, 'stage': str(d),
            'queries': int(len(hist)), 'classes': 1, 'provenance': provenance,
            'environment': {'cpu_count': os.cpu_count(), 'memory_total_bytes': psutil.virtual_memory().total,
                            'threads': 1}}
    _json(run / 'meta.json', meta)
    rng = np.random.default_rng(20261128)
    with (run / 'trials.jsonl').open('a') as log:
        for cfg in grid_configs:
            k, r = cfg['k'], cfg['r']
            expected = oracle_votes(hist, k, r)
            cut = cutoffs(hist, k, r)
            for rep in range(reps):
                order = list(arms)
                rng.shuffle(order)
                for pos, arm in enumerate(order):
                    available = psutil.virtual_memory().available
                    if available < guard_gib * GIB:
                        raise SystemExit(f'not admitted: {available / GIB:.2f} GiB available, need {guard_gib} GiB')
                    votes_path = scratch / f'votes_{arm}_{k}_{r}_{rep}.npy'
                    cells_path = scratch / f'cells_{arm}_{k}_{r}_{rep}.npy'
                    env = dict(os.environ, FLOW_BENCH_CLASSES='1', FLOW_BENCH_BUDGET_BYTES=str(int(budget_gib * GIB)))
                    if rep == 0:
                        env['FLOW_BENCH_CELLS_OUT'] = str(cells_path)
                    cmd = [str(binary), 'worker', 'knn', ARMS[arm], str(d), str(size), f'{k}:{r}', '0', str(votes_path)]
                    t0 = time.perf_counter()
                    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
                    wall = time.perf_counter() - t0
                    rec = {'fs': fs, 'size': size, 'arm': arm, 'method': ARMS[arm], 'k': k, 'r': r,
                           'levels': cfg['levels'], 'rep': rep, 'order_position': pos, 'wall_seconds': wall,
                           'available_bytes_at_admission': available}
                    if proc.returncode != 0:
                        rec['error'] = proc.stderr.strip()[-2000:]
                        log.write(json.dumps(rec) + '\n')
                        log.flush()
                        raise SystemExit(f'trial failed: {rec}')
                    m = _metrics(proc.stdout)
                    votes = np.load(votes_path)[0, :, 0]
                    rec['votes_exact'] = bool(np.array_equal(votes, expected))
                    rec['votes_sha256'] = hashlib.sha256(votes.astype('<i8').tobytes()).hexdigest()
                    if rep == 0:
                        cells = np.load(cells_path)[:, 0, :]
                        ok = True
                        for qi in range(len(hist)):
                            c = int(cut[qi])
                            ok &= cells.shape[1] > c and np.array_equal(cells[qi, :c + 1], hist[qi, :c + 1])
                        rec['cells_exact_to_cutoff'] = bool(ok)
                        cells_path.unlink()
                    votes_path.unlink()
                    keep = ('build_ns', 'persistent_bytes', 'posting_groups', 'window_calls', 'window_total_ns',
                            'window_p50_ms', 'window_p95_ms', 'single_calls', 'single_total_ns', 'single_p50_ms',
                            'single_p95_ms', 'single_p99_ms', 'queries', 'kstop_levels', 'distance_ns',
                            'aggregation_ns', 'extraction_ns', 'os_peak_bytes', 'sampled_load_peak_bytes',
                            'sampled_build_peak_bytes', 'sampled_query_peak_bytes', 'rss_after_build_bytes',
                            'lifetime_hwm_after_load_bytes', 'lifetime_hwm_after_build_bytes',
                            'lifetime_hwm_after_query_bytes', 'input_heap_bytes', 'build_heap_peak_bytes',
                            'index_heap_bytes', 'build_temporary_peak_bytes', 'query_heap_peak_bytes',
                            'allocation_tracking_enabled', 'outcome')
                    rec.update({key: m.get(key) for key in keep})
                    rec['qps'] = m['queries'] / (m['window_total_ns'] / 1e9)
                    rec['cutoff_mean'] = float(cut.mean())
                    rec['neighbors_mean'] = float(expected.mean())
                    log.write(json.dumps(rec) + '\n')
                    log.flush()
                    if not rec['votes_exact'] or rec.get('cells_exact_to_cutoff') is False:
                        raise SystemExit(f'exactness failure: {rec}')
            print(json.dumps({'k': k, 'r': r, 'done': True}), flush=True)
    scratch.rmdir()


# --------------------------------------------------------------------------------------------- report

PAIRS = [('C', 'B'), ('D', 'B'), ('Ck', 'B'), ('Dk', 'B'), ('D', 'C'), ('Ck', 'C'), ('Dk', 'D'), ('Dk', 'Ck')]


def load_trials(runs):
    rows = []
    for run in runs:
        for line in (Path(run) / 'trials.jsonl').read_text().splitlines():
            r = json.loads(line)
            if 'error' not in r:
                rows.append(r)
    return rows


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r['fs'], r['size'], r['k'], r['r'], r['arm']), []).append(r)
    points = {}
    for key, rs in groups.items():
        qps = np.array([x['qps'] for x in rs])
        points[key] = {
            'reps': len(rs), 'qps_median': float(np.median(qps)), 'qps_min': float(qps.min()), 'qps_max': float(qps.max()),
            'single_p50_ms': float(np.median([x['single_p50_ms'] for x in rs])),
            'single_p95_ms': float(np.median([x['single_p95_ms'] for x in rs])),
            'window_p50_ms': float(np.median([x['window_p50_ms'] for x in rs])),
            'build_ms': float(np.median([x['build_ns'] for x in rs])) / 1e6,
            'persistent_bytes': rs[0]['persistent_bytes'], 'posting_groups': rs[0]['posting_groups'],
            'levels_per_query': (float(np.median([x['kstop_levels'] for x in rs])) / rs[0]['queries']
                                 if rs[0]['arm'] in ('Ck', 'Dk') else None),
            'os_peak_mib': float(np.median([x['os_peak_bytes'] for x in rs])) / 2**20,
            'exact': all(x['votes_exact'] for x in rs) and all(x.get('cells_exact_to_cutoff', True) for x in rs),
            'cells_checked': any('cells_exact_to_cutoff' in x for x in rs),
            'labels': rs[0]['levels'], 'cutoff_mean': rs[0]['cutoff_mean'], 'neighbors_mean': rs[0]['neighbors_mean'],
        }
    return points


def crossovers(points, fs, size, ks, a, b):
    """Per k: radii (ascending) at which arm a stops beating arm b by median qps, as in factorial_report."""
    out = {}
    for k in ks:
        radii = sorted({key[3] for key in points if key[:3] == (fs, size, k)})
        wins = [(r, points[(fs, size, k, r, a)]['qps_median'] > points[(fs, size, k, r, b)]['qps_median'])
                for r in radii if (fs, size, k, r, a) in points and (fs, size, k, r, b) in points]
        flips = [(wins[i][0], wins[i + 1][0]) for i in range(len(wins) - 1) if wins[i][1] != wins[i + 1][1]]
        out[k] = {'wins': wins, 'flips': flips}
    return out


def report(runs, out):
    rows = load_trials(runs)
    points = summarize(rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    fields = ['fs', 'size', 'k', 'r', 'labels', 'arm', 'reps', 'qps_median', 'qps_min', 'qps_max', 'speedup_vs_B',
              'single_p50_ms', 'single_p95_ms', 'window_p50_ms', 'build_ms', 'persistent_bytes', 'posting_groups',
              'levels_per_query', 'os_peak_mib', 'cutoff_mean', 'neighbors_mean', 'exact', 'cells_checked']
    with (out / 'points.csv').open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow(fields)
        for key in sorted(points, key=lambda x: (x[0], x[1], x[2], x[3], list(ARMS).index(x[4]))):
            p = points[key]
            base = points.get(key[:4] + ('B',))
            row = dict(zip(('fs', 'size', 'k', 'r', 'arm'), key), **p)
            row['labels'] = '/'.join(p['labels'])
            row['speedup_vs_B'] = p['qps_median'] / base['qps_median'] if base else None
            w.writerow([row.get(f) for f in fields])
    summary = {'trials': len(rows), 'all_exact': all(p['exact'] for p in points.values()),
               'points': len(points), 'crossovers': {}}
    for fs, size in sorted({k[:2] for k in points}):
        ks = sorted({k[2] for k in points if k[:2] == (fs, size)})
        summary['crossovers'][f'{fs}_{size}'] = {f'{a}_vs_{b}': crossovers(points, fs, size, ks, a, b) for a, b in PAIRS}
    _json(out / 'summary.json', summary)
    print(json.dumps({'trials': summary['trials'], 'points': summary['points'], 'all_exact': summary['all_exact']}))


SERIES = {  # categorical slots 1-4 of the dataviz reference palette (validated, light mode); marker + dash = secondary encoding
    'C': ('#257de0', 'o', '-'), 'D': ('#f47230', 's', '--'), 'Ck': ('#00b894', '^', '-'), 'Dk': ('#f2a600', 'D', '--')}


def plot(runs, out):
    """Small multiples per k: speedup over packed B (median qps ratio, log scale) against the calibrated radius."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    points = summarize(load_trials(runs))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#9c9c9c', 'axes.labelcolor': '#333333',
                         'xtick.color': '#555555', 'ytick.color': '#555555', 'svg.fonttype': 'none'})
    for fs, size in sorted({k[:2] for k in points}):
        ks = sorted({k[2] for k in points if k[:2] == (fs, size)})
        fig, axes = plt.subplots(1, len(ks), figsize=(2.6 * len(ks), 3.0), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, k in zip(axes, ks):
            radii = sorted({key[3] for key in points if key[:3] == (fs, size, k)})
            x = np.arange(len(radii))
            ax.axhline(1.0, color='#9c9c9c', lw=1, zorder=1)
            ends = []
            for arm, (color, marker, dash) in SERIES.items():
                y = [points[(fs, size, k, r, arm)]['qps_median'] / points[(fs, size, k, r, 'B')]['qps_median']
                     for r in radii if (fs, size, k, r, arm) in points]
                if len(y) != len(radii):
                    continue
                ax.plot(x, y, color=color, marker=marker, ls=dash, lw=2, ms=6, label=arm, zorder=3,
                        markeredgecolor='white', markeredgewidth=1)
                ends.append((y[-1], arm))
            # Direct labels at the right end; arms within 8% share one label to avoid collisions.
            ends.sort()
            groups = []
            for v, arm in ends:
                if groups and v / groups[-1][0] < 1.08:
                    groups[-1][1].append(arm)
                else:
                    groups.append([v, [arm]])
            for v, arms in groups:
                ax.annotate(', '.join(arms), (x[-1], v), xytext=(6, 0), textcoords='offset points',
                            va='center', fontsize=8, color='#333333')
            ax.set_xticks(x, [str(r) for r in radii])
            ax.set_xlim(-0.4, len(radii) - 0.4 + 0.9)
            ax.set_yscale('log', base=2)
            ax.set_title(f'k = {k}', fontsize=9, color='#333333')
            ax.set_xlabel('radius r')
            ax.grid(axis='y', color='#e6e6e6', lw=0.8)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
        axes[0].set_ylabel('speedup over packed B (×, log2)')
        axes[0].legend(loc='lower left', frameon=False, fontsize=8)
        fig.suptitle(f'FS-{fs}, {size:,} reference rows: median queries/s relative to packed brute force (B = 1)',
                     fontsize=10, color='#222222')
        fig.tight_layout()
        path = out / f'speedup_{fs}_{size}.svg'
        fig.savefig(path)
        fig.savefig(path.with_suffix('.png'), dpi=130)
        plt.close(fig)
        print(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('stage')
    s.add_argument('src'), s.add_argument('out')
    s.add_argument('--sizes', type=int, nargs='+', default=[100_000, 1_000_000])
    s.add_argument('--calibration', type=int, default=500)
    g = sub.add_parser('grid')
    g.add_argument('out'), g.add_argument('--fs', required=True), g.add_argument('--size', type=int, required=True)
    g.add_argument('--ks', type=int, nargs='+', default=list(KS))
    b = sub.add_parser('bench')
    b.add_argument('binary'), b.add_argument('out'), b.add_argument('run')
    b.add_argument('--fs', required=True), b.add_argument('--size', type=int, required=True)
    b.add_argument('--reps', type=int, default=3)
    b.add_argument('--configs', nargs='*', help='explicit k:r points instead of the calibrated grid')
    b.add_argument('--arms', nargs='+', default=list(ARMS), choices=list(ARMS))
    b.add_argument('--budget-gib', type=float, default=2.0)
    b.add_argument('--guard-gib', type=float, default=4.5)
    b.add_argument('--provenance', default=None, help='JSON file with commit and file hashes')
    r = sub.add_parser('report')
    r.add_argument('runs', nargs='+'), r.add_argument('--out', required=True)
    pl = sub.add_parser('plot')
    pl.add_argument('runs', nargs='+'), pl.add_argument('--out', required=True)
    a = p.parse_args()
    if a.cmd == 'plot':
        plot(a.runs, a.out)
        return
    if a.cmd == 'stage':
        stage(a.src, a.out, a.sizes, a.calibration)
    elif a.cmd == 'grid':
        grid(a.out, a.fs, a.size, a.ks)
    elif a.cmd == 'bench':
        prov = json.loads(Path(a.provenance).read_text()) if a.provenance else None
        bench(a.binary, a.out, a.run, a.fs, a.size, a.reps, a.configs, a.arms, a.budget_gib, a.guard_gib, prov)
    elif a.cmd == 'report':
        report(a.runs, a.out)


if __name__ == '__main__':
    main()
