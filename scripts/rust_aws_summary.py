#!/usr/bin/env python3
"""Markdown tables for one scripts/aws_rust_bench.sh run directory (printed to stdout).

Reads only the raw records the run saved: native/{direct,wire}/trials.json and native/profile-*/summary.json
(single-host four-arm reproduction), direct/N*/trials.jsonl and dist/*/trials.jsonl (benchmark_rust_distributed
records; every listed trial matched the oracle, failures are not listed there), *.hwm.json (kernel VmHWM per
process) and cluster.json. Rates are medians over repetitions; latency percentiles pool every batch of the runs.
"""
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

GROUP = {'0': 'tight (1,5)', '5': 'broad (1000,57)', '0-1-2-3-4-5': 'grid (6 configs)'}
GRID = {'tight': 'tight (1,5)', 'broad': 'broad (1000,57)', 'grid': 'grid (6 configs)'}
METHOD = {'partition': 'A', 'histogram': 'B', 'bitmap-histogram': 'C', 'color-bitmap-histogram': 'D'}
BASE = 30000


def med(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def pct(values, q):
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def fmt(v, digits=0):
    if v is None:
        return '–'
    return f'{v:,.{digits}f}'


def population(n):
    return f'{n:,} (real)' if n == BASE else f'{n:,} (synthetic, {n // BASE}× copies)'


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join('---:' if i else '---' for i in range(len(header))) + '|']
    out += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return '\n'.join(out)


def hwm_by_run(path):
    """{run directory name: VmHWM KiB} from a proc_hwm.py file covering several trials."""
    result = {}
    if path.exists():
        for p in json.loads(path.read_text())['processes']:
            m = re.search(r'/(r\d+-[A-Za-z]+-w\d+-\w+)/votes\.npy', ' '.join(p['cmdline']))
            if m:
                result[m.group(1)] = max(result.get(m.group(1), 0), p['vm_hwm_kib'])
    return result


def max_hwm(path):
    if not path.exists() or not path.stat().st_size:
        return None
    procs = json.loads(path.read_text())['processes']
    return max((p['vm_hwm_kib'] for p in procs), default=None)


def load_trials(root):
    trials = []
    for f in sorted((root / 'direct').glob('N*/trials.jsonl')):
        hwm = hwm_by_run(f.parent.parent / f'{f.parent.name}.hwm.json')
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if 'error' in r:
                continue
            r['hwm_kib'] = hwm.get(r['run'])
            r['coordinator_hwm_kib'] = None
            r['worker_hwm_kib'] = r['hwm_kib']
            trials.append(r)
    for f in sorted((root / 'dist').glob('*/trials.jsonl')):
        d = f.parent
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if 'error' in r:
                continue
            r['coordinator_hwm_kib'] = max_hwm(d / 'coordinator.hwm.json')
            workers = [max_hwm(p) for p in sorted(d.glob('worker-*.hwm.json'))]
            r['worker_hwm_kib'] = max([w for w in workers if w is not None], default=None)
            trials.append(r)
    return trials


def native_section(root):
    out = []
    direct = root / 'native' / 'direct' / 'trials.json'
    if not direct.exists():
        return out
    recs = json.loads(direct.read_text())
    groups = defaultdict(list)
    for r in recs:
        groups[(int(r['size']), r['tag'].split('_')[2], r['method'])].append(r)
    rate = lambda r: int(r['window_calls']) * int(r['window_rows']) * 1e9 / int(r['window_total_ns'])  # noqa: E731
    rows = []
    for size in sorted({k[0] for k in groups}):
        for g in ('0', '5', '0-1-2-3-4-5'):
            row = [f'{size:,}', GROUP[g]]
            for m in METHOD:
                rs = groups.get((size, g, m), [])
                rates = [rate(r) for r in rs]
                row.append(f'{fmt(med(rates))} ({fmt(min(rates))}–{fmt(max(rates))})' if rates else '–')
            rows.append(row)
    out += ['### Single host: native four-arm reproduction (real reference positions, 2,000 queries)', '',
            f'{len(recs)} fresh-process trials, all equal to the archived vote oracle. Median queries/s '
            '(min–max) over repetitions; 200-query windows.', '',
            table(['N', 'Configuration', 'A partition', 'B histogram', 'C bitmap', 'D color bitmap'], rows), '']
    rows = []
    for size in sorted({k[0] for k in groups}):
        for m in METHOD:
            rs = groups.get((size, '0-1-2-3-4-5', m), [])
            tight = groups.get((size, '0', m), [])
            broad = groups.get((size, '5', m), [])
            if not rs:
                continue
            rows.append([f'{size:,}', f'{METHOD[m]} {m}', fmt(med(int(r['build_ns']) / 1e6 for r in rs), 3),
                         fmt(med(int(r['persistent_bytes']) for r in rs)),
                         fmt(med(int(r['os_peak_bytes']) / 2**20 for r in rs), 1),
                         ' / '.join(fmt(med(float(r[k]) * 1000 for r in tight), 1) for k in ('single_p50_ms', 'single_p95_ms')),
                         ' / '.join(fmt(med(float(r[k]) * 1000 for r in broad), 1) for k in ('single_p50_ms', 'single_p95_ms'))])
    out += ['Construction (grid trials), logical persistent bytes, OS lifetime peak RSS and single-query latency '
            '(256 individual calls per trial, median of trial percentiles):', '',
            table(['N', 'Arm', 'Build ms', 'Persistent bytes', 'OS peak MiB', 'Tight p50 / p95 µs',
                   'Broad p50 / p95 µs'], rows), '']
    wire = root / 'native' / 'wire' / 'trials.json'
    if wire.exists():
        w = json.loads(wire.read_text())
        rows = []
        for size in sorted({int(r['size']) for r in w}):
            for g in ('0', '5', '0-1-2-3-4-5'):
                row = [f'{size:,}', GROUP[g]]
                for m in ('partition', 'histogram'):
                    rs = [r for r in w if int(r['size']) == size and r['tag'].split('_')[2] == g and r['method'] == m]
                    row.append(f"{fmt(med(int(r['wire_bytes']) for r in rs))} B / {fmt(med(int(r['merge_ns']) / 1e6 for r in rs), 2)} ms"
                               if rs else '–')
                rows.append(row)
        out += [f'Simulated 4-shard packed summaries (in process, {len(w)} verified trials): encoded reply bytes / '
                'merge time for all 2,000 queries:', '',
                table(['N', 'Configuration', 'A partition (TOP1)', 'B histogram (HST1)'], rows), '']
    profiles = sorted((root / 'native').glob('profile-*/summary.json'))
    if profiles:
        rows = []
        for p in profiles:
            s = json.loads(p.read_text())['sample_summary']
            q = s.get('query', {})
            rows.append([p.parent.name.removeprefix('profile-'), fmt(q.get('median_bytes', 0) / 2**20, 2),
                         fmt(q.get('sampled_max_bytes', 0) / 2**20, 2), q.get('samples', 0)])
        out += ['RSS profile at 30,000 positions, grid (5 ms external samples, query phase):', '',
                table(['Arm', 'Median MiB', 'Sampled max MiB', 'Samples'], rows), '']
    return out


def spark_peaks(root, label):
    """(executor JVM, Python worker) peak KiB over worker hosts for one Spark run."""
    jvm = py = 0
    for f in (root / 'spark' / 'hwm').glob(f'{label}.s*.json'):
        if not f.stat().st_size:
            continue
        for p in json.loads(f.read_text())['processes']:
            cmd = ' '.join(p['cmdline'])
            if 'CoarseGrainedExecutorBackend' in cmd:
                jvm = max(jvm, p['vm_hwm_kib'])
            elif 'pyspark' in cmd:
                py = max(py, p['vm_hwm_kib'])
    return jvm or None, py or None


def spark_section(root, by):
    f = root / 'spark' / 'trials.jsonl'
    if not f.exists():
        return []
    runs = defaultdict(list)
    for line in f.read_text().splitlines():
        r = json.loads(line)
        r['jvm_kib'], r['py_kib'] = spark_peaks(root, r['run'])
        runs[(r['population'], r['w'], r['batch'])].append(r)
    sq = lambda n, w: med(r['qps'] for r in runs.get((n, w, 200), []))  # noqa: E731
    rq = lambda n, a, w: med(r['qps'] for r in by.get((n, a, 'grid', w, 200), []))  # noqa: E731
    out = ['### Spark baseline (same layouts, queries and grid; map = NumPy histogram per shard, reduce = sum)', '',
           f'{sum(len(v) for v in runs.values())} Spark runs, every vote cell equal to the oracle. One executor core per '
           'worker host, one partition per shard (cached RDD), one Spark job per batch of 200 queries; the six-configuration '
           'grid (the histogram answers every configuration at once). Rust columns: the same grid over TCP.', '']
    rows = []
    for n in sorted({k[0] for k in runs}):
        base = sq(n, 1)
        for w in (1, 2, 4):
            rs = runs.get((n, w, 200), [])
            if not rs:
                continue
            lat = [x / 1e6 for r in rs for x in r['batch_ns']]
            jvm = max((r['jvm_kib'] or 0 for r in rs), default=0) / 1024
            pyk = max((r['py_kib'] or 0 for r in rs), default=0) / 1024
            v = sq(n, w)
            rows.append([population(n), w, fmt(v, 1), fmt(v / base if base and v else None, 2),
                         fmt(v / base / w * 100 if base and v else None) + '%',
                         fmt(rq(n, 'B', w)), fmt(rq(n, 'C', w)), fmt(rq(n, 'B', w) / v if v and rq(n, 'B', w) else None, 0) + '×',
                         fmt(med(r['app_start_ns'] / 1e6 for r in rs)), fmt(med(r['build_ns'] / 1e6 for r in rs)),
                         f'{fmt(pct(lat, 50), 1)} / {fmt(pct(lat, 95), 1)}',
                         fmt(med(r['response_bytes'] for r in rs)), fmt(jvm, 0), fmt(pyk, 0)])
    out += [table(['Positions', 'W', 'Spark q/s', 'Speedup vs W=1', 'Efficiency', 'Rust B q/s', 'Rust C q/s',
                   'Rust B / Spark', 'App start ms', 'Load + cache ms', 'Batch p50 / p95 ms', 'Collected bytes',
                   'Executor JVM peak MiB', 'Python worker peak MiB'], rows), '']
    rows = []
    per = sorted({k[0] // k[1] for k in runs if k[2] == 200})
    for s in per:
        vals = {w: sq(s * w, w) for w in (1, 2, 4)}
        if vals[1] and (vals[2] or vals[4]):
            rows.append([f'{s:,}', fmt(vals[1], 1), fmt(vals[2], 1), fmt(vals[4], 1),
                         fmt(vals[2] / vals[1] * 100 if vals[2] else None) + '%',
                         fmt(vals[4] / vals[1] * 100 if vals[4] else None) + '%'])
    if rows:
        out += ['Spark weak scaling (positions per worker fixed):', '',
                table(['Positions per worker', 'W=1', 'W=2', 'W=4', 'Efficiency W=2', 'Efficiency W=4'], rows), '']
    rows = []
    for n in sorted({k[0] for k in runs}):
        cells_ = []
        for w in (1, 2, 4):
            lat = [x / 1e6 for r in runs.get((n, w, 1), []) for x in r['batch_ns']]
            rl = [x / 1e6 for r in by.get((n, 'B', 'grid', w, 1), []) for x in r['batch_ns']]
            cells_.append(f'{fmt(pct(lat, 50), 1)} / {fmt(pct(lat, 95), 1)} ({fmt(pct(rl, 50), 2)})' if lat else '–')
        if any(c != '–' for c in cells_):
            rows.append([population(n), *cells_])
    if rows:
        out += ['Spark single-query latency (batch 1, first 200 queries), p50 / p95 ms (Rust B grid p50 over TCP):', '',
                table(['Positions', 'W=1', 'W=2', 'W=4'], rows), '']
    return out


def ablation_section(root):
    runs = defaultdict(list)
    for f in sorted((root / 'ablation').glob('*/trials.jsonl')):
        build = f.parent.name.split('-')[0]
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if 'error' not in r:
                runs[(r['population'], r['arm'], r['grid'], build)].append(r['qps'])
    if not runs:
        return []
    flags = (root / 'build.txt').read_text().strip() if (root / 'build.txt').exists() else '?'
    rows = []
    for n, a, g in sorted({k[:3] for k in runs}, key=lambda k: (k[0], k[1], list(GRID).index(k[2]) if k[2] in GRID else 9, k[2])):
        base, tuned = med(runs.get((n, a, g, 'baseline'), [])), med(runs.get((n, a, g, 'tuned'), []))
        rows.append([population(n), a, GRID.get(g, g), fmt(base), fmt(tuned), fmt(tuned / base if base and tuned else None, 2)])
    return ['### Build-flag ablation (single host, direct, alternating order per repetition)', '',
            f'Baseline: portable x86-64 (no popcnt). Tuned: `{flags}`. Median verified queries/s.', '',
            table(['Positions', 'Arm', 'Configuration', 'Baseline q/s', 'Tuned q/s', 'Tuned / baseline'], rows), '']


def main(root):
    root = Path(root)
    lines = [f'## Rust retrieval on AWS: {root.name}', '']
    host = root / 'host.txt'
    if host.exists():
        info = dict(re.findall(r'^(instance-type|ami-id|availability-zone) (\S+)', host.read_text(), re.M))
        cpu = re.search(r'Model name:\s*(.+)', host.read_text())
        lines += [f"Instance {info.get('instance-type', '?')}, {info.get('ami-id', '?')}, "
                  f"{info.get('availability-zone', '?')}; CPU {cpu.group(1).strip() if cpu else '?'}.", '']
    tc = root / 'toolchain.txt'
    if tc.exists():
        build = root / 'build.txt'
        flags = build.read_text().strip() if build.exists() else 'RUSTFLAGS=<not recorded: portable x86-64 baseline>'
        lines += ['Toolchain: ' + tc.read_text().splitlines()[0] + f'; build: `{flags}`.', '']
    lines += native_section(root)
    lines += ablation_section(root)

    trials = load_trials(root)
    failed = root / 'failed_epochs.jsonl'
    nfail = len(failed.read_text().splitlines()) if failed.exists() else 0
    lines += [f'**Correctness:** {len(trials)} distributed-harness trials (direct and TCP) each matched the '
              f'multiplicity-aware oracle on every vote cell; failed epochs: {nfail}.', '']
    by = defaultdict(list)
    for r in trials:
        by[(r['population'], r['arm'], r['grid'], r['w'], r['batch'])].append(r)
    qps = lambda key: med(r['qps'] for r in by.get(key, []))  # noqa: E731

    pops = sorted({k[0] for k in by})
    arms = sorted({k[1] for k in by})
    grids = [g for g in GRID if any(k[2] == g for k in by)] + sorted({k[2] for k in by} - set(GRID))

    # Direct scaling with reference size.
    rows = []
    for n in pops:
        for a in arms:
            for g in grids:
                rs = by.get((n, a, g, 0, 200), [])
                if not rs:
                    continue
                lat = [x / 1e6 for r in rs for x in r['batch_ns']]
                rows.append([population(n), a, GRID.get(g, g), fmt(qps((n, a, g, 0, 200))),
                             fmt(med(r['worker.0.build_ns'] / 1e6 for r in rs), 2), fmt(med(r['worker.0.index_bytes'] for r in rs)),
                             fmt(med(r['ready_ns'] / 1e6 for r in rs), 1),
                             fmt(med(r['hwm_kib'] / 1024 if r['hwm_kib'] else None for r in rs), 1),
                             f'{fmt(pct(lat, 50), 2)} / {fmt(pct(lat, 95), 2)}'])
    if rows:
        lines += ['### Single host: direct (no sockets), growing reference', '',
                  'One process loads, builds and serves the whole shuffled reference (W=1 layout); 2,000 queries in '
                  'batches of 200. Build: index construction from decoded inputs; ready: load + build; peak: kernel '
                  'VmHWM of the process (whole lifetime).', '',
                  table(['Positions', 'Arm', 'Configuration', 'Queries/s', 'Build ms', 'Index bytes', 'Ready ms',
                         'Peak RSS MiB', 'Batch p50 / p95 ms'], rows), '']

    # Strong scaling.
    rows = []
    for n in pops:
        for a in arms:
            for g in grids:
                base = qps((n, a, g, 1, 200))
                if base is None:
                    continue
                vals = {w: qps((n, a, g, w, 200)) for w in (0, 1, 2, 4)}
                sp = {w: vals[w] / base if vals[w] else None for w in (2, 4)}
                rows.append([population(n), a, GRID.get(g, g), fmt(vals[0]), fmt(vals[1]), fmt(vals[2]), fmt(vals[4]),
                             fmt(sp[2], 2), fmt(sp[4], 2), fmt(sp[4] / 4 * 100 if sp[4] else None) + '%',
                             fmt(vals[0] / base if vals[0] else None, 2)])
    if rows:
        lines += ['### Strong scaling (fixed total population; coordinator and each worker on separate hosts)', '',
                  'Median verified queries/s. Speedup and efficiency against one remote worker (TCP-1); '
                  'direct/TCP-1 is the cost of delegation over the network.', '',
                  table(['Positions', 'Arm', 'Configuration', 'Direct', 'TCP-1', 'TCP-2', 'TCP-4', 'Speedup W=2',
                         'Speedup W=4', 'Efficiency W=4', 'Direct/TCP-1'], rows), '']

    # Weak scaling: population per worker fixed.
    rows = []
    per = sorted({k[0] // k[3] for k in by if k[3] and k[4] == 200})
    for s in per:
        for a in arms:
            for g in grids:
                vals = {w: qps((s * w, a, g, w, 200)) for w in (1, 2, 4)}
                if vals[1] is None or not (vals[2] or vals[4]):
                    continue
                rows.append([f'{s:,}', a, GRID.get(g, g), fmt(vals[1]), fmt(vals[2]), fmt(vals[4]),
                             fmt(vals[2] / vals[1] * 100 if vals[2] else None) + '%',
                             fmt(vals[4] / vals[1] * 100 if vals[4] else None) + '%'])
    if rows:
        lines += ['### Weak scaling (fixed positions per worker; total = W × per worker)', '',
                  'Median queries/s for the same 2,000 queries. Weak-scaling efficiency = T(1)/T(W) = rate(W)/rate(1); '
                  '100% means W times the data in the same time.', '',
                  table(['Positions per worker', 'Arm', 'Configuration', 'W=1', 'W=2', 'W=4', 'Efficiency W=2',
                         'Efficiency W=4'], rows), '']

    # Communication and coordination.
    rows = []
    for n in pops:
        for a in arms:
            for g in grids:
                for w in (1, 2, 4):
                    rs = by.get((n, a, g, w, 200), [])
                    if not rs:
                        continue
                    e2e = med(r['end_to_end_ns'] / 1e6 for r in rs)
                    coord = med((r['serialize_ns'] + r['deserialize_ns'] + r['reduce_ns']) / 1e6 for r in rs)
                    rows.append([population(n), a, GRID.get(g, g), w, fmt(med(r['request_bytes'] for r in rs)),
                                 fmt(med(r['response_bytes'] for r in rs)),
                                 fmt(med((r['request_bytes'] + r['response_bytes']) / r['queries'] for r in rs), 1),
                                 fmt(e2e, 1), fmt(med(r['worker_compute_ns'] / 1e6 for r in rs), 1),
                                 fmt(med(r['serialize_ns'] / 1e6 for r in rs), 2), fmt(med(r['deserialize_ns'] / 1e6 for r in rs), 2),
                                 fmt(med(r['reduce_ns'] / 1e6 for r in rs), 2), fmt(coord / e2e * 100 if e2e else None, 1) + '%'])
    if rows:
        lines += ['### Communication and coordination (TCP, batches of 200)', '',
                  'Application bytes over all links (QUERY / SUMMARY, headers included, TCP/IP excluded). Worker compute is '
                  'summed over workers (they overlap); coordinator = serialize + deserialize + reduce, as a share of '
                  'end-to-end wall time.', '',
                  table(['Positions', 'Arm', 'Configuration', 'W', 'Request B', 'Response B', 'Bytes/query',
                         'End-to-end ms', 'Worker compute ms (sum)', 'Serialize ms', 'Deserialize ms', 'Reduce ms',
                         'Coordinator share'], rows), '']

    # Single-query latency.
    rows = []
    for n in pops:
        for a in arms:
            for g in grids:
                cells = []
                for w in (0, 1, 2, 4):
                    lat = [x / 1e6 for r in by.get((n, a, g, w, 1), []) for x in r['batch_ns']]
                    cells.append(f'{fmt(pct(lat, 50), 3)} / {fmt(pct(lat, 95), 3)}' if lat else '–')
                if any(c != '–' for c in cells):
                    rows.append([population(n), a, GRID.get(g, g), *cells])
    if rows:
        lines += ['### Single-query latency (batch size 1, 2,000 sequential queries), p50 / p95 ms', '',
                  table(['Positions', 'Arm', 'Configuration', 'Direct', 'TCP-1', 'TCP-2', 'TCP-4'], rows), '']

    # Memory, build and index per worker.
    rows = []
    for n in pops:
        for a in arms:
            for w in (1, 2, 4):
                rs = [r for g in grids for r in by.get((n, a, g, w, 200), [])]
                if not rs:
                    continue
                idx = [r[f'worker.{i}.index_bytes'] for r in rs for i in range(w)]
                build = [r[f'worker.{i}.build_ns'] / 1e6 for r in rs for i in range(w)]
                rows.append([population(n), a, w, fmt(max(idx)), fmt(med(build), 2), fmt(max(build), 2),
                             fmt(max((r['worker_hwm_kib'] for r in rs if r['worker_hwm_kib']), default=0) / 1024, 1),
                             fmt(max((r['coordinator_hwm_kib'] for r in rs if r['coordinator_hwm_kib']), default=0) / 1024, 1)])
    if rows:
        lines += ['### Per-worker index, construction and peak memory (TCP)', '',
                  'Index bytes: largest logical index of one worker. Build: per worker, median and maximum over all '
                  'workers and runs. Peak: kernel VmHWM of the largest worker process and of the coordinator.', '',
                  table(['Positions', 'Arm', 'W', 'Index bytes per worker', 'Build ms median', 'Build ms max',
                         'Worker peak MiB', 'Coordinator peak MiB'], rows), '']

    ref = by
    if not by and (root / 'compare').exists():   # Spark-only run: Rust columns from an earlier run (COMPARE)
        ref = defaultdict(list)
        for r in load_trials(root / 'compare'):
            ref[(r['population'], r['arm'], r['grid'], r['w'], r['batch'])].append(r)
        lines += [f"Rust columns below come from {(root / 'compare' / 'SOURCE').read_text().strip()}.", '']
    lines += spark_section(root, ref)

    cluster = root / 'cluster.json'
    if cluster.exists():
        c = json.loads(cluster.read_text())
        lines += [f"**Cost (estimate):** {c['nodes']} × instance for {c['instance_hours_per_node']:.2f} h of script time at "
                  f"${c['price_per_instance_hour_usd']}/h = ${c['ec2_estimate_usd']:.2f} EC2 + ${c['ebs_estimate_usd']:.2f} "
                  f"EBS; {c['note']}.", '']
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1])
