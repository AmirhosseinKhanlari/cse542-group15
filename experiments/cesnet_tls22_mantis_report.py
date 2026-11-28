"""M4-M1 verification and report (run in the VM environment with NumPy).

    python -m experiments.cesnet_tls22_mantis_report STAGE_1M OUT RUN [RUN ...]

Runs are merged in order. For build / verify / decode records the newest run supersedes older ones for the same
(feature set, arm); for capped builds the newest run supersedes per (feature set, arm, cap). Records that failed
for a harness reason (the virtiofs temporary-file collision, ENOENT) are listed as invalid, never counted.
Query and `fair` trials accumulate. Checks every query trial's votes (and, where written, the arm's class-by-distance cells up to each query's
cutoff) against the M4-Q NumPy oracle for the same first `limit` evaluation queries, then writes
`verification.json`, `summary.json` and `tables.md` to OUT (new directory).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.cesnet_tls22_knn_bench import cutoffs, oracle_votes

MIB = 2**20


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def verify(trials, stage, limit):
    oracle = {fs: np.load(Path(stage) / fs / '1000000_oracle_eval.npy')[:limit] for fs in ('A', 'B')}
    out = []
    for t in trials:
        if t['phase'] not in ('query', 'fair') or not t['ok']:
            continue
        k, r = map(int, t['config'].split(':'))
        hist = oracle[t['fs']]
        votes = np.load(t['votes'])[0, :, 0]
        rec = {'fs': t['fs'], 'arm': t['arm'], 'mode': t['mode'], 'batch': t['batch'], 'config': t['config'],
               'cap': t['cap'], 'rep': t['rep'], 'phase': t['phase'], 'votes_exact': bool(np.array_equal(votes, oracle_votes(hist, k, r)))}
        if t.get('cells'):
            cells = np.load(t['cells'])[:, 0, :]
            cut = cutoffs(hist, k, r)
            rec['cells_exact_to_cutoff'] = bool(all(cells.shape[1] > c and np.array_equal(cells[i, :c + 1], hist[i, :c + 1])
                                                    for i, c in enumerate(cut)))
        out.append(rec)
    return out


def summarize(trials):
    m = lambda t, k: t['metrics'].get(k)
    s = {'sizes': {}, 'build': {}, 'capbuild': [], 'decode': [], 'query': {}, 'capped': [], 'fair': []}
    for t in trials:
        key = f"{t['fs']}/{t['arm']}"
        if t['phase'] == 'build':
            b = s['build'].setdefault(key, {'build_ms': [], 'vmhwm_mib': [], 'heap_peak_mib': []})
            if t['ok']:
                b['build_ms'].append(m(t, 'build_ns') / 1e6)
                b['vmhwm_mib'].append(m(t, 'build_vmhwm_bytes') / MIB)
                b['heap_peak_mib'].append(m(t, 'build_heap_peak_above_start_bytes') / MIB)
                s['sizes'][key] = {k: m(t, k) for k in ('groups', 'file_bytes', 'payload_bytes', 'plain_payload_bytes')}
                s['sizes'][key]['sections'] = {k[8:-6]: v for k, v in t['metrics'].items() if k.startswith('section_')}
        elif t['phase'] == 'capbuild':
            s['capbuild'].append({'fs': t['fs'], 'arm': t['arm'], 'cap': t['cap'], 'ok': t['ok'], 'oom_killed': t['oom_killed'],
                                  'cgroup_peak_mib': _cg(m(t, 'cgroup_memory_peak')), 'vmhwm_mib': _mib(m(t, 'build_vmhwm_bytes'))})
        elif t['phase'] == 'decode':
            s['decode'].append({'fs': t['fs'], 'arm': t['arm'], 'mode': t['mode'], 'seq_mb_s': m(t, 'sequential_decoded_mb_per_s'),
                                'random_ns': m(t, 'random_ns_per_access'), 'rss_anon_mib': _mib(m(t, 'decode_rssanon_bytes')),
                                'rss_file_mib': _mib(m(t, 'decode_rssfile_bytes'))})
        elif t['phase'] == 'fair':
            st = lambda k: _int(m(t, f'cgroup_stat_{k}'))
            s['fair'].append({'fs': t['fs'], 'arm': t['arm'], 'mode': t['mode'], 'budget': t['budget'], 'rep': t['rep'],
                              'ok': t['ok'], 'oom_killed': t['oom_killed'], 'exit_code': t['exit_code'],
                              'qps': m(t, 'qps'), 'single_p50_ms': m(t, 'single_p50_ms'),
                              'query_vmhwm_mib': _mib(m(t, 'query_vmhwm_bytes')),
                              'query_rss_anon_mib': _mib(m(t, 'query_rssanon_bytes')),
                              'query_rss_file_mib': _mib(m(t, 'query_rssfile_bytes')),
                              'cgroup_peak_mib': _cg(m(t, 'cgroup_memory_peak')),
                              'cgroup_anon_mib': _mib(st('anon')), 'cgroup_file_mib': _mib(st('file')),
                              'pgmajfault': st('pgmajfault'), 'refault_file': st('workingset_refault_file'),
                              'events': m(t, 'cgroup_memory_events')})
        elif t['phase'] == 'query':
            if t['cap'] == 'none':
                q = s['query'].setdefault(f"{key}/{t['mode']}/b{t['batch']}/{t['which']}", defaultdict(list))
                if t['ok']:
                    for name, val in (('qps', m(t, 'qps')), ('single_p50_ms', m(t, 'single_p50_ms')),
                                      ('single_p95_ms', m(t, 'single_p95_ms')), ('load_ms', (m(t, 'load_ns') or 0) / 1e6),
                                      ('load_rss_anon_mib', _mib(m(t, 'load_rssanon_bytes'))),
                                      ('load_rss_file_mib', _mib(m(t, 'load_rssfile_bytes'))),
                                      ('query_vmhwm_mib', _mib(m(t, 'query_vmhwm_bytes'))),
                                      ('query_rss_anon_mib', _mib(m(t, 'query_rssanon_bytes'))),
                                      ('query_rss_file_mib', _mib(m(t, 'query_rssfile_bytes'))),
                                      ('query_heap_peak_mib', _mib(m(t, 'query_heap_peak_above_load_bytes') or m(t, 'query_heap_peak_above_build_bytes'))),
                                      ('cgroup_peak_mib', _cg(m(t, 'cgroup_memory_peak'))), ('wall_s', t['wall_seconds'])):
                        q[name].append(val)
            else:
                s['capped'].append({'fs': t['fs'], 'arm': t['arm'], 'mode': t['mode'], 'batch': t['batch'], 'cap': t['cap'],
                                    'ok': t['ok'], 'oom_killed': t['oom_killed'], 'exit_code': t['exit_code'],
                                    'qps': m(t, 'qps'), 'single_p50_ms': m(t, 'single_p50_ms'),
                                    'cgroup_peak_mib': _cg(m(t, 'cgroup_memory_peak')),
                                    'query_vmhwm_mib': _mib(m(t, 'query_vmhwm_bytes')),
                                    'query_rss_anon_mib': _mib(m(t, 'query_rssanon_bytes')),
                                    'query_rss_file_mib': _mib(m(t, 'query_rssfile_bytes')),
                                    'events': m(t, 'cgroup_memory_events')})
    for key, q in s['query'].items():
        s['query'][key] = {k: med(v) for k, v in q.items()} | {'reps': len(q.get('qps', []))}
    for key, b in s['build'].items():
        s['build'][key] = {k: med(v) for k, v in b.items()} | {'reps': len(b['build_ms'])}
    return s


def _int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _mib(x):
    return None if x is None or x == -1 else x / MIB


def _cg(x):
    try:
        return int(x) / MIB
    except (TypeError, ValueError):
        return None


def tables(s, ver):
    lines = ['# M4-M1 tables', '']
    lines += ['## Index sizes (1M rows)', '', '| FS | Arm | Groups | Payload bytes | Plain payload bytes | Compression ratio | Saving | File bytes |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key, z in sorted(s['sizes'].items()):
        fs, arm = key.split('/')
        ref = s['sizes'].get(f'{fs}/plain_tokens', z)['payload_bytes']
        lines.append(f"| {fs} | {arm} | {z['groups']} | {z['payload_bytes']:,} | {ref:,} | {ref / z['payload_bytes']:.2f} | "
                     f"{1 - z['payload_bytes'] / ref:.1%} | {z['file_bytes']:,} |")
    lines += ['', '## Construction (uncapped, median of reps)', '', '| FS/arm | Build ms | Build VmHWM MiB | Heap peak MiB | Reps |',
              '| --- | ---: | ---: | ---: | ---: |']
    for key, b in sorted(s['build'].items()):
        lines.append(f"| {key} | {b['build_ms']:.0f} | {b['vmhwm_mib']:.1f} | {b['heap_peak_mib']:.1f} | {b['reps']} |")
    lines += ['', '## Construction under caps', '', '| FS/arm | Cap | Result | cgroup peak MiB | VmHWM MiB |', '| --- | --- | --- | ---: | ---: |']
    for c in s['capbuild']:
        res = 'ok' if c['ok'] else ('OOM-killed' if c['oom_killed'] else 'failed')
        lines.append(f"| {c['fs']}/{c['arm']} | {c['cap']} | {res} | {_f(c['cgroup_peak_mib'])} | {_f(c['vmhwm_mib'])} |")
    lines += ['', '## Decode', '', '| FS/arm | Mode | Sequential MB/s | Random 64-bit ns | RssAnon MiB | RssFile MiB |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    for d in s['decode']:
        lines.append(f"| {d['fs']}/{d['arm']} | {d['mode']} | {d['seq_mb_s']} | {d['random_ns']} | {_f(d['rss_anon_mib'])} | {_f(d['rss_file_mib'])} |")
    lines += ['', '## Queries, uncapped (median of reps)', '',
              '| FS/arm/mode/batch/config | q/s | p50 ms | p95 ms | Load ms | Load anon MiB | Load file MiB | Query VmHWM MiB | Query heap MiB | cgroup peak MiB | Reps |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key, q in sorted(s['query'].items()):
        lines.append(f"| {key} | {_f(q.get('qps'))} | {_f(q.get('single_p50_ms'), 2)} | {_f(q.get('single_p95_ms'), 2)} | {_f(q.get('load_ms'))} | "
                     f"{_f(q.get('load_rss_anon_mib'))} | {_f(q.get('load_rss_file_mib'))} | {_f(q.get('query_vmhwm_mib'))} | "
                     f"{_f(q.get('query_heap_peak_mib'), 2)} | {_f(q.get('cgroup_peak_mib'))} | {q['reps']} |")
    lines += ['', '## Queries under caps (tight configuration, 1 rep)', '',
              '| FS/arm/mode/batch | Cap | Result | q/s | p50 ms | cgroup peak MiB | Query VmHWM MiB | RssAnon MiB | RssFile MiB |',
              '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for c in sorted(s['capped'], key=lambda c: (c['fs'], c['arm'], c['mode'], c['batch'], -int(c['cap'][:-1]))):
        res = 'ok' if c['ok'] else ('OOM-killed' if c['oom_killed'] else f"exit {c['exit_code']}")
        lines.append(f"| {c['fs']}/{c['arm']}/{c['mode']}/b{c['batch']} | {c['cap']} | {res} | {_f(c['qps'])} | {_f(c['single_p50_ms'], 2)} | "
                     f"{_f(c['cgroup_peak_mib'])} | {_f(c['query_vmhwm_mib'])} | {_f(c['query_rss_anon_mib'])} | {_f(c['query_rss_file_mib'])} |")
    lines += ['', '## Fair constrained-memory comparison (one shared budget per feature set, tight configuration)', '',
              '| FS/arm/mode | Budget | Rep | Result | q/s | p50 ms | VmHWM MiB | RssAnon MiB | RssFile MiB | cgroup peak MiB | cgroup anon MiB | cgroup file MiB | Major faults | File refaults | memory.events |',
              '| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for c in sorted(s['fair'], key=lambda c: (c['fs'], c['arm'], c['mode'], c['rep'])):
        res = 'ok' if c['ok'] else ('OOM-killed' if c['oom_killed'] else f"exit {c['exit_code']}")
        lines.append(f"| {c['fs']}/{c['arm']}/{c['mode']} | {c['budget']} | {c['rep']} | {res} | {_f(c['qps'])} | {_f(c['single_p50_ms'], 2)} | "
                     f"{_f(c['query_vmhwm_mib'])} | {_f(c['query_rss_anon_mib'])} | {_f(c['query_rss_file_mib'])} | {_f(c['cgroup_peak_mib'])} | "
                     f"{_f(c['cgroup_anon_mib'])} | {_f(c['cgroup_file_mib'])} | {c['pgmajfault']} | {c['refault_file']} | {c['events']} |")
    if s.get('invalid'):
        lines += ['', '## Invalid records (harness errors, superseded)', '', '| Run | Phase | FS/arm | Cap | Error |', '| --- | --- | --- | --- | --- |']
        for t in s['invalid']:
            lines.append(f"| {t['run']} | {t['phase']} | {t['fs']}/{t['arm']} | {t['cap']} | {t['error']} |")
    exact = sum(v['votes_exact'] for v in ver)
    cells = [v for v in ver if 'cells_exact_to_cutoff' in v]
    lines += ['', f'Correctness: {exact}/{len(ver)} query trials with exact votes; '
              f'{sum(v["cells_exact_to_cutoff"] for v in cells)}/{len(cells)} with exact cells to the cutoff.']
    return '\n'.join(lines) + '\n'


def _f(x, nd=1):
    return '—' if x is None else f'{x:,.{nd}f}'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage'), p.add_argument('out'), p.add_argument('runs', nargs='+')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    limits = {json.loads((Path(r) / 'meta.json').read_text())['limit'] for r in a.runs}
    if len(limits) != 1:
        raise SystemExit(f'runs use different query limits {limits}')
    trials, invalid, latest = [], [], {}
    for i, run in enumerate(a.runs):
        for line in (Path(run) / 'trials.jsonl').read_text().splitlines():
            t = json.loads(line)
            t['run'] = Path(run).name
            if not t['ok'] and 'No such file or directory' in t.get('stderr', ''):
                invalid.append({'run': t['run'], 'phase': t['phase'], 'fs': t['fs'], 'arm': t['arm'], 'cap': t['cap'],
                                'error': 'harness temporary-file collision (ENOENT); rerun with a unique path'})
                continue
            if t['phase'] in ('build', 'verify', 'decode', 'capbuild'):
                key = (t['phase'], t['fs'], t['arm'], t.get('mode'), t['cap'] if t['phase'] == 'capbuild' else None)
                latest.setdefault(key, {})[i] = latest.get(key, {}).get(i, []) + [t]
            else:
                trials.append(t)
    for key, by_run in latest.items():
        trials.extend(by_run[max(by_run)])            # newest run wins for this configuration
    ver = verify(trials, a.stage, limits.pop())
    s = summarize(trials)
    s['invalid'] = invalid
    s['runs'] = [str(r) for r in a.runs]
    s['correctness'] = {'query_trials_verified': len(ver), 'votes_exact': sum(v['votes_exact'] for v in ver),
                        'cells_checked': sum('cells_exact_to_cutoff' in v for v in ver),
                        'cells_exact': sum(v.get('cells_exact_to_cutoff', False) for v in ver)}
    (out / 'verification.json').write_text(json.dumps(ver, indent=1) + '\n')
    (out / 'summary.json').write_text(json.dumps(s, indent=1, default=str) + '\n')
    (out / 'tables.md').write_text(tables(s, ver))
    print(json.dumps(s['correctness']))
    if s['correctness']['votes_exact'] != len(ver) or s['correctness']['cells_exact'] != s['correctness']['cells_checked']:
        raise SystemExit('exactness failure')


if __name__ == '__main__':
    main()
