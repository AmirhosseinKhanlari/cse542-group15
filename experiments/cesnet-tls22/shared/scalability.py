"""Retrieval scalability harness: five backends over one assembled nested reference, checked against the oracle.

    scalability.py run --bench mantis_bench --stage STAGE --fs A|B --out OUT [--arms ck,ck-stream,packed,plain,rrr]
                       [--limit N] [--rrr-limit N] [--window 8] [--singles 16] [--warmup 0] [--ks 1,10]
    scalability.py cell --bench mantis_bench --recipe-dir FETCHED --rows N --work DIR --fs A|B --out OUT [run options]
    scalability.py summarize OUT [OUT ...]

``cell`` is the self-contained scheduler entry point: it assembles (and thereby verifies) the fetched recipe of one
nested size into ``WORK/stage-N`` unless an identical verified stage exists, then runs like ``run``. Exit status:
0 all answered arms exact; 3 an exactness failure; other non-zero for harness errors. OOM/timeout of an arm phase
is a recorded outcome (status in record.json), not a harness error.

STAGE is an `assemble.py` output (reference-<FS>.npy, counts-<FS>.npy, queries-<FS>.npy, oracle-<FS>.npy). Every
arm phase is its own process (wrapped by GNU/BSD `time` for the OS peak). Arms, in a fixed order:

* ``ck``        materialized Ck: decode the whole reference, build, drop the input matrix, then query (k-stop).
* ``ck-stream`` two-pass streamed Ck construction (8 MiB reads), same postings, then query (k-stop).
* ``packed``    E-A1 streamed 4-bit packed build to a file, then a separate process loads it and scans every row
                for **full** histograms (a different workload from k-stop: it computes every distance level).
* ``plain``     Mantis Plain/Tokens index file (two-pass build), separate heap-load query process (k-stop).
* ``rrr``       Mantis RRR/Tokens index file (same builder, RRR encoding), separate heap-load query process (k-stop).

Exactness (fail closed): votes equal the oracle's tie-inclusive votes for every k (radius F); packed cells equal
the oracle's full histogram; k-stop cells equal the oracle through the largest k's cutoff and are zero beyond it.
Timings on emulated or non-target hosts are feasibility evidence only, never a ranking.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time

import numpy as np

ARMS = ('ck', 'ck-stream', 'packed', 'plain', 'rrr')


def oracle_votes(hist, k):
    prefix = np.cumsum(hist, axis=1)
    reach = prefix >= k
    first = np.where(reach.any(axis=1), reach.argmax(axis=1), hist.shape[1] - 1)
    return prefix[np.arange(len(hist)), first], first


def run_process(cmd, log, timeout):
    """One child process; per-child peak RSS and CPU from os.wait4 (bytes on macOS, KiB on Linux)."""
    t = time.perf_counter()
    with open(log, 'w') as stream:
        stream.write('$ ' + ' '.join(map(str, cmd)) + '\n')
        stream.flush()
        proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=stream, text=True)
        out_chunks = []
        import threading
        reader = threading.Thread(target=lambda: out_chunks.append(proc.stdout.read()))
        reader.start()
        status = None
        while True:
            pid, code, usage = os.wait4(proc.pid, os.WNOHANG)
            if pid:
                break
            if time.perf_counter() - t > timeout:
                proc.kill()
                pid, code, usage = os.wait4(proc.pid, 0)
                status = 'timeout'
                break
            time.sleep(0.02)
        proc.returncode = os.waitstatus_to_exitcode(code)
        reader.join()
        out = ''.join(out_chunks)
        stream.write(out)
    wall = time.perf_counter() - t
    if status is None:
        status = 'ok' if proc.returncode == 0 else ('killed (SIGKILL: OOM or cap)' if proc.returncode in (-9, 137)
                                                  else f'exit {proc.returncode}')
    scale = 1 if sys.platform == 'darwin' else 1024
    metrics = {}
    for line in out.splitlines():
        key, _, value = line.partition(' ')
        if key and value and ' ' not in key:
            metrics[key] = value.strip()
    return dict(status=status, exit_code=proc.returncode, wall_s=wall, max_rss_bytes=int(usage.ru_maxrss) * scale,
                cpu_s=usage.ru_utime + usage.ru_stime, user_s=usage.ru_utime, system_s=usage.ru_stime,
                minor_faults=usage.ru_minflt, major_faults=usage.ru_majflt,
                voluntary_switches=usage.ru_nvcsw, involuntary_switches=usage.ru_nivcsw, threads=1, metrics=metrics)


def check(arm, votes_path, cells_path, oracle, ks):
    votes = np.load(votes_path, allow_pickle=False)
    cells = np.load(cells_path, allow_pickle=False)[:, 0, :]
    q = len(oracle)
    if votes.shape != (len(ks), q, 1) or cells.shape != oracle.shape:
        return dict(exact=False, reason=f'shapes votes {votes.shape} cells {cells.shape} oracle {oracle.shape}')
    for i, k in enumerate(ks):
        expected, _ = oracle_votes(oracle, k)
        if not np.array_equal(votes[i, :, 0], expected):
            return dict(exact=False, reason=f'votes differ for k={k} on {int((votes[i, :, 0] != expected).sum())} queries')
    if arm == 'packed':
        ok = np.array_equal(cells, oracle)
        return dict(exact=ok, reason=None if ok else 'full histogram differs', check='full histogram')
    _, cut = oracle_votes(oracle, max(ks))
    levels = np.arange(oracle.shape[1])[None, :]
    inside = levels <= cut[:, None]
    ok = np.array_equal(cells[inside], oracle[inside]) and not cells[~inside].any()
    return dict(exact=ok, reason=None if ok else 'k-stop cells differ inside the cutoff or are non-zero beyond it',
                check='cells through the tie-inclusive k=max cutoff, zero suffix',
                mean_levels_through_cutoff=float((cut + 1).mean()))


def work_counters(stage, fs, ks, limit=None):
    """Data-derived work and result summaries for the query set, computed outside every timed region.

    Exact properties of (reference, queries), not runtime counters: posting entries are the set bits a token-posting
    scan reads (rows sharing each valid query value); bitmap words are V x ceil(N/64) per query for the posting pass
    of C/Ck/Mt Plain (RRR decodes the same logical words from compressed blocks); packed words are
    N x ceil(4F/64) per query for a full packed scan. Levels are the distance levels a tie-inclusive k-stop
    extraction must examine (cutoff + 1); 'full' backends examine F + 1. Logical words are not measured DRAM traffic."""
    stage = Path(stage)
    ref = np.load(stage / f'reference-{fs}.npy', mmap_mode='r')
    counts = np.load(stage / f'counts-{fs}.npy')
    queries = np.load(stage / f'queries-{fs}.npy')[:limit]
    oracle = np.load(stage / f'oracle-{fs}.npy')[:limit]
    n, f = ref.shape
    freq = np.zeros((f, int(counts.max())), np.int64)
    for i in range(0, n, 1 << 20):
        block = np.asarray(ref[i:i + (1 << 20)])
        for j in range(f):
            freq[j] += np.bincount(block[:, j], minlength=freq.shape[1])
    valid = queries >= 0
    inside = valid & (queries < counts)
    q = np.where(inside, queries, 0)
    entries = np.where(inside, freq[np.arange(f)[None, :], q], 0).sum(axis=1)
    occupied = oracle > 0
    d1 = np.where(occupied.any(axis=1), occupied.argmax(axis=1), -1)
    out = dict(rows=int(n), features=int(f), queries=int(len(queries)), definition=work_counters.__doc__.strip(),
               valid_features_mean=float(valid.sum(axis=1).mean()),
               posting_entries_per_query=dict(mean=float(entries.mean()), p50=float(np.median(entries)),
                                              max=int(entries.max())),
               posting_density_mean=float(entries.mean() / (n * max(valid.sum(axis=1).mean(), 1))),
               bitmap_words_per_query=float(valid.sum(axis=1).mean() * -(-n // 64)),
               packed_words_per_query=float(n * -(-4 * f // 64)),
               d1=dict(p50=float(np.median(d1)), p95=float(np.percentile(d1, 95)), max=int(d1.max()),
                       exact_twin_fraction=float((d1 == 0).mean())),
               by_k={})
    for k in ks:
        votes, cut = oracle_votes(oracle, k)
        out['by_k'][str(k)] = dict(kth_distance=dict(p50=float(np.median(cut)), p95=float(np.percentile(cut, 95)),
                                                     max=int(cut.max())),
                                   levels_mean=float((cut + 1).mean()), full_levels=f + 1,
                                   tie_inclusive_votes=dict(p50=float(np.median(votes)), max=int(votes.max()),
                                                            mean=float(votes.mean())))
    return out


def run_arm(a, arm, out):
    stage, fs = Path(a.stage), a.fs
    R, C, Q = stage / f'reference-{fs}.npy', stage / f'counts-{fs}.npy', stage / f'queries-{fs}.npy'
    oracle_full = np.load(stage / f'oracle-{fs}.npy', allow_pickle=False)
    F = oracle_full.shape[1] - 1
    limit = a.rrr_limit if arm == 'rrr' and a.rrr_limit else a.limit
    limit = min(limit or len(oracle_full), len(oracle_full))
    configs = '/'.join(f'{k}:{F}' for k in a.ks)
    d = out / arm
    d.mkdir(parents=True, exist_ok=False)
    wrap = shlex.split(a.wrap.replace('{arm_dir}', str(d))) if a.wrap else []
    run = lambda cmd, log, timeout: run_process(wrap + cmd, log, timeout)
    common = ['--queries', Q, '--configs', configs, '--limit', limit, '--window', a.window, '--warmup', a.warmup,
              '--singles', a.singles, '--votes', d / 'votes.npy', '--cells', d / 'cells.npy']
    phases = {}
    index = d / 'index.bin'
    if arm == 'ck':
        phases['query'] = run([a.bench, 'baseline', '--method', 'ck', '--reference', R, '--counts', C, '--classes', 1,
                               '--drop-input', 'true'] + common, d / 'build-query.log', a.timeout)
    elif arm == 'ck-stream':
        phases['query'] = run([a.bench, 'ck-stream', '--reference', R, '--counts', C, '--chunk-rows', a.chunk_rows]
                              + common, d / 'build-query.log', a.timeout)
    elif arm == 'packed':
        phases['build'] = run([a.bench, 'packed-build', '--reference', R, '--counts', C, '--classes', 1,
                               '--chunk-rows', a.chunk_rows, '--out', index], d / 'build.log', a.timeout)
        if phases['build']['status'] == 'ok':
            phases['query'] = run([a.bench, 'packed-query', '--index', index] + common, d / 'query.log', a.timeout)
    else:
        phases['build'] = run([a.bench, 'build', '--reference', R, '--counts', C, '--classes', 1, '--layout',
                               'plain' if arm == 'plain' else 'rrr', '--grouping', 'tokens', '--chunk-rows',
                               a.chunk_rows, '--out', index], d / 'build.log', a.timeout)
        if phases['build']['status'] == 'ok':
            phases['query'] = run([a.bench, 'query', '--index', index, '--mode', 'heap', '--batch', a.mantis_batch]
                                  + common, d / 'query.log', a.timeout)
    record = dict(arm=arm, fs=fs, rows=int(np.load(R, mmap_mode='r').shape[0]), features=F, queries=limit,
                  ks=list(a.ks), window=a.window, phases=phases, wrap=a.wrap, cap=a.cap_label,
                  index_file_bytes=index.stat().st_size if index.exists() else None)
    q = phases.get('query')
    if q and q['status'] == 'ok':
        record['exactness'] = check(arm, d / 'votes.npy', d / 'cells.npy', oracle_full[:limit], a.ks)
    else:
        record['exactness'] = dict(exact=None, reason='no answer: ' + ', '.join(f'{k} {v["status"]}' for k, v in phases.items()))
    for p in (index, d / 'votes.npy', d / 'cells.npy'):
        if p.exists() and not a.keep:
            p.unlink()
    (d / 'record.json').write_text(json.dumps(record, indent=1, sort_keys=True) + '\n')
    return record


def cmd_run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    staging = json.loads((Path(a.stage) / 'staging-manifest.json').read_text())
    env = dict(host=platform.platform(), machine=platform.machine(), python=platform.python_version(),
               bench=str(a.bench), bench_sha256=__import__('hashlib').sha256(Path(a.bench).read_bytes()).hexdigest(),
               cgroup_memory_max=Path('/sys/fs/cgroup/memory.max').read_text().strip()
               if Path('/sys/fs/cgroup/memory.max').exists() else None,
               cpus=os.cpu_count(), staging_rows=staging['rows'],
               dataset_manifest_sha256=staging['dataset_manifest_sha256'],
               repository_recipe_sha256=staging['repository_recipe_sha256'], args=vars(a) | {'bench': str(a.bench)})
    (out / 'environment.json').write_text(json.dumps(env, indent=1, sort_keys=True, default=str) + '\n')
    (out / 'work-counters.json').write_text(json.dumps(work_counters(a.stage, a.fs, a.ks, a.limit), indent=1) + '\n')
    failures = []
    for arm in a.arms:
        rec = run_arm(a, arm, out)
        q = rec['phases'].get('query', {})
        print(json.dumps(dict(arm=arm, fs=a.fs, rows=rec['rows'], exact=rec['exactness']['exact'],
                              status={k: v['status'] for k, v in rec['phases'].items()},
                              qps=q.get('metrics', {}).get('qps'),
                              max_rss_mib={k: round((v['max_rss_bytes'] or 0) / 2**20, 1) for k, v in rec['phases'].items()})),
              flush=True)
        if rec['exactness']['exact'] is False:
            failures.append(arm)
    if failures:
        print(f'exactness failed: {failures}', file=sys.stderr)
        raise SystemExit(3)


def summarize(dirs):
    rows = []
    for d in dirs:
        for rec_path in sorted(Path(d).glob('*/record.json')):
            r = json.loads(rec_path.read_text())
            m = {}
            for phase in r['phases'].values():
                m.update(phase['metrics'])
            mib = lambda k: round(int(m[k]) / 2**20, 1) if k in m and int(m[k]) >= 0 else None
            build_ns = int(m.get('build_ns', 0))
            hwm = [int(v) for k, v in m.items() if k.endswith('_vmhwm_bytes') and int(v) >= 0]
            wait4 = [p['max_rss_bytes'] for p in r['phases'].values() if p.get('max_rss_bytes')]
            # Linux: mantis_bench resets VmHWM (and ru_maxrss) between phases, so the lifetime peak is the max of
            # the per-phase VmHWM lines. macOS has no reset and no /proc: the wait4 peak is the lifetime peak.
            peak = max(hwm) if hwm else (max(wait4) if wait4 and not r.get('wrap') else None)
            rows.append(dict(
                fs=r['fs'], rows=r['rows'], arm=r['arm'], queries=r['queries'], exact=r['exactness']['exact'],
                cap=r.get('cap'), peak_mib=round(peak / 2**20, 1) if peak else None,
                peak_source='per-phase VmHWM' if hwm else ('process wait4 rusage' if peak else None),
                status='/'.join(p['status'] for p in r['phases'].values()),
                build_s=round(build_ns / 1e9, 3) if build_ns else None,
                load_ms=round(int(m['load_ns']) / 1e6, 2) if 'load_ns' in m else None,
                qps=float(m['qps']) if 'qps' in m else None,
                window_p50_ms=float(m['window_p50_ms']) if 'window_p50_ms' in m else None,
                single_p50_ms=float(m['single_p50_ms']) if 'single_p50_ms' in m else None,
                persistent_mib=mib('persistent_bytes'), index_file_mib=round(r['index_file_bytes'] / 2**20, 1) if r['index_file_bytes'] else None,
                build_vmhwm_mib=mib('build_vmhwm_bytes'), ready_rss_mib=mib('ready_vmrss_bytes'),
                ready_anon_mib=mib('ready_rssanon_bytes'), query_vmhwm_mib=mib('query_vmhwm_bytes'),
                heap_build_peak_mib=mib('build_heap_peak_above_start_bytes') or mib('build_heap_peak_above_input_bytes'),
                heap_query_peak_mib=mib('query_heap_peak_above_load_bytes') or mib('query_heap_peak_above_build_bytes'),
                os_peak_mib={k: round((v['max_rss_bytes'] or 0) / 2**20, 1) for k, v in r['phases'].items()},
                cpu_s={k: v['cpu_s'] for k, v in r['phases'].items()},
                wall_s={k: round(v['wall_s'], 2) for k, v in r['phases'].items()}))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--bench', type=Path, required=True)
    r.add_argument('--stage', type=Path, required=True)
    r.add_argument('--fs', choices=['A', 'B'], required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--arms', type=lambda s: [x for x in s.split(',') if x], default=list(ARMS))
    r.add_argument('--limit', type=int, default=None)
    r.add_argument('--rrr-limit', type=int, default=None)
    r.add_argument('--window', type=int, default=8)
    r.add_argument('--warmup', type=int, default=0)
    r.add_argument('--singles', type=int, default=16)
    r.add_argument('--ks', type=lambda s: [int(x) for x in s.split(',')], default=[1, 10])
    r.add_argument('--chunk-rows', type=int, default=64_512)
    r.add_argument('--mantis-batch', type=int, default=8)
    r.add_argument('--timeout', type=float, default=7200)
    r.add_argument('--keep', action='store_true')
    r.add_argument('--wrap', default='', help='launcher prefix per arm phase, e.g. a capped docker run or systemd-run')
    r.add_argument('--cap-label', default=None, help='recorded memory cap of --wrap (e.g. 512MiB)')
    c = sub.add_parser('cell', parents=[], add_help=True)
    for action in r._actions[1:]:
        if action.dest != 'stage':
            c._add_action(action)
    c.add_argument('--recipe-dir', type=Path, required=True)
    c.add_argument('--rows', type=int, required=True)
    c.add_argument('--work', type=Path, required=True)
    s = sub.add_parser('summarize')
    s.add_argument('dirs', nargs='+')
    s.add_argument('--json', type=Path)
    a = p.parse_args()
    if a.cmd == 'cell':
        stage = a.work / f'stage-{a.rows}'
        receipt = stage / 'staging-manifest.json'
        sys.path.insert(0, str(Path(__file__).parent))
        from assemble import recipe_path
        recipe_sha = __import__('hashlib').sha256(recipe_path(a.recipe_dir).read_bytes()).hexdigest()
        if not (receipt.exists() and json.loads(receipt.read_text())['repository_recipe_sha256'] == recipe_sha):
            if stage.exists():
                raise SystemExit(f'{stage} exists but was not assembled from this recipe')
            a.work.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, str(Path(__file__).with_name('assemble.py')), str(a.recipe_dir),
                            str(a.rows), str(stage)], check=True, stdout=subprocess.DEVNULL)
        a.stage = stage
        a.cmd = 'run'
    if a.cmd == 'run':
        bad = set(a.arms) - set(ARMS)
        if bad:
            p.error(f'unknown arms {sorted(bad)}')
        cmd_run(a)
    else:
        rows = summarize(a.dirs)
        if a.json:
            a.json.write_text(json.dumps(rows, indent=1) + '\n')
        for row in rows:
            print(json.dumps(row))
