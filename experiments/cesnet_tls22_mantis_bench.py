"""M4-M1 orchestration (host side, standard library only): one container per trial in the existing Colima VM.

    python3 -m experiments.cesnet_tls22_mantis_bench run OUT [--data ~/data/cesnet-tls22] [--phases ...]

Phases (in order): build (3 uncapped repetitions, determinism checked), verify (exact reconstruction), decode,
capbuild (builds under 128/64/32 MiB caps), query (all arms, uncapped and capped). Every trial runs
`mantis_bench` as the only process of a fresh container; capped trials use `docker --memory X --memory-swap X`
(cgroup v2 hard limit, swap disabled). OOM kills are read from `docker inspect` (`State.OOMKilled`).
Before every trial the VM must have at least `--guard-gib` (default 4.5) GiB available.

Arms (1M rows; FS-A and FS-B; one vote class; the first `--limit` of the M4-Q evaluation queries):
  ck, b          existing BitmapKnnIndex + k-stop / packed histogram with the existing whole-matrix loader
  plain_tokens   streamed, uncompressed token bitmaps (Ck layout without the loader)
  plain_classes  streamed, uncompressed equivalence-class bitmaps (Mantis dedup without RRR)
  rrr_tokens     streamed, RRR-63 token bitmaps: the succinct baseline (NOT Mantis)
  rrr_classes    streamed, RRR-63 over exact classes in first-token order (Mantis-inspired dedup + RRR,
                 without Mantis's abundance-ordered class IDs)
  mantis         streamed Mantis class table: exact equivalence classes + abundance IDs + RRR-63
Phase `fair` runs plain and compressed arms under one shared cgroup budget per feature set (--fair-budget).
Query modes: heap (Model A) and mmap (Model B). Outputs: OUT/trials.jsonl, OUT/indexes, OUT/outputs.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

IMAGE = 'python:3.12-slim-bookworm'
KINDS = {'plain_tokens': ('plain', 'tokens'), 'plain_classes': ('plain', 'classes'),
         'rrr_tokens': ('rrr', 'tokens'), 'rrr_classes': ('rrr', 'canonical'), 'mantis': ('rrr', 'classes')}
CONFIGS = {'A': {'tight': '10:0', 'broad': '10:22'}, 'B': {'tight': '10:1', 'broad': '10:111'}}
CAPS = ('128m', '64m', '32m')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def vm_available():
    out = subprocess.run(['colima', 'ssh', '--', 'cat', '/proc/meminfo'], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    for line in out.splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    return 0


def parse(text):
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


class Runner:
    def __init__(self, out, data, binary, guard):
        self.out, self.data, self.binary, self.guard = out, data, binary, guard
        self.log = (out / 'trials.jsonl').open('a')
        self.n = 0

    def run(self, record, args, cap):
        available = vm_available()
        if available < self.guard * 2**30:
            raise SystemExit(f'not admitted: VM has {available / 2**30:.2f} GiB available, need {self.guard}')
        self.n += 1
        name = f'm4m1_{os.getpid()}_{self.n}'
        cmd = ['docker', 'run', '--name', name, '-v', f'{self.data}:{self.data}']
        if cap:
            cmd += ['--memory', cap, '--memory-swap', cap]
        cmd += [IMAGE, str(self.binary)] + [str(a) for a in args]
        t0 = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        wall = time.perf_counter() - t0
        state = subprocess.run(['docker', 'inspect', '--format', '{{.State.OOMKilled}} {{.State.ExitCode}}', name],
                               capture_output=True, text=True).stdout.split()
        subprocess.run(['docker', 'rm', name], capture_output=True)
        rec = dict(record, cap=cap or 'none', wall_seconds=wall, exit_code=int(state[1]) if len(state) > 1 else p.returncode,
                   oom_killed=(state[0] == 'true') if state else None, available_bytes_at_admission=available,
                   metrics=parse(p.stdout), stderr=p.stderr.strip()[-600:])
        rec['ok'] = rec['exit_code'] == 0 and rec['metrics'].get('outcome') == 'completed'
        self.log.write(json.dumps(rec) + '\n')
        self.log.flush()
        status = 'ok' if rec['ok'] else ('OOM' if rec['oom_killed'] else f'exit {rec["exit_code"]}')
        print(json.dumps({k: rec[k] for k in ('phase', 'fs', 'arm', 'cap') if k in rec} | {'status': status,
                          'wall': round(wall, 1)}), flush=True)
        return rec


def run(args):
    data = Path(args.data).expanduser()
    out = Path(args.out).expanduser()
    (out / 'indexes').mkdir(parents=True, exist_ok=args.resume)
    (out / 'outputs').mkdir(exist_ok=True)
    (out / 'tmp').mkdir(exist_ok=True)
    binary = out / 'mantis_bench'
    if not binary.exists():
        shutil.copy2(data / 'rust-target/release/mantis_bench', binary)
    meta_path = out / 'meta.json'
    if not meta_path.exists():
        meta_path.write_text(json.dumps({'binary_sha256': sha(binary), 'image': IMAGE, 'configs': CONFIGS,
                                         'caps': CAPS, 'limit': args.limit, 'warmup': args.warmup,
                                         'singles': args.singles, 'kinds': KINDS}, indent=2) + '\n')
    r = Runner(out, data, binary, args.guard)
    stage = lambda fs: data / 'm4q/stage_1m' / fs
    inputs = lambda fs: ['--reference', stage(fs) / '1000000_reference.npy', '--counts', stage(fs) / '1000000_counts.npy']
    phases = args.phases
    index = lambda fs, kind: out / 'indexes' / f'{fs}_{kind}.idx'
    kinds = {k: v for k, v in KINDS.items() if k in args.kinds}
    for fs in args.fs:
        for kind, (layout, grouping) in kinds.items():
            if 'build' in phases:
                digests = []
                for rep in range(args.build_reps):
                    target = index(fs, kind) if rep == 0 else out / 'tmp' / f'{fs}_{kind}_{rep}.idx'
                    rec = r.run({'phase': 'build', 'fs': fs, 'arm': kind, 'rep': rep},
                                ['build', *inputs(fs), '--classes', 1, '--layout', layout, '--grouping', grouping,
                                 '--out', target], None)
                    if rec['ok']:
                        digests.append(sha(target))
                        if rep:
                            target.unlink()
                if len(set(digests)) != 1:
                    raise SystemExit(f'{fs} {kind}: builds differ or failed {digests}')
                (out / 'indexes' / f'{fs}_{kind}.sha256').write_text(digests[0] + '\n')
            if 'verify' in phases:
                rec = r.run({'phase': 'verify', 'fs': fs, 'arm': kind}, ['verify', '--index', index(fs, kind),
                            '--reference', stage(fs) / '1000000_reference.npy'], None)
                if not rec['ok'] or rec['metrics'].get('mismatched_words') != 0:
                    raise SystemExit(f'verification failed: {rec}')
            if 'decode' in phases:
                for mode in ('heap', 'mmap'):
                    r.run({'phase': 'decode', 'fs': fs, 'arm': kind, 'mode': mode},
                          ['decode', '--index', index(fs, kind), '--mode', mode, '--random', 200_000], None)
            if 'capbuild' in phases:
                for cap in args.caps:
                    # A unique path per trial: reusing one name across containers collided on the virtiofs mount.
                    target = out / 'tmp' / f'{fs}_{kind}_cap{cap}_{os.getpid()}_{r.n + 1}.idx'
                    rec = r.run({'phase': 'capbuild', 'fs': fs, 'arm': kind}, ['build', *inputs(fs), '--classes', 1,
                                '--layout', layout, '--grouping', grouping, '--out', target], cap)
                    if rec['ok']:
                        built = sha(target)
                        reference = out / 'indexes' / f'{fs}_{kind}.sha256'
                        if reference.exists() and reference.read_text().strip() != built:
                            raise SystemExit(f'capped build differs from the reference index: {fs} {kind} {cap}')
                    for p in out.joinpath('tmp').glob(target.name + '*'):
                        p.unlink()
        if 'query' in phases:
            q = ['--queries', stage(fs) / '1000000_knn_queries.npy', '--limit', args.limit, '--warmup', args.warmup,
                 '--singles', args.singles, '--window', args.limit]
            plan = []
            for which, cfg in CONFIGS[fs].items():
                for rep in range(args.reps):
                    plan.append((None, which, cfg, rep))
            plan += [(cap, 'tight', CONFIGS[fs]['tight'], 0) for cap in args.query_caps]
            for cap, which, cfg, rep in plan:
                arms = [(a, None, 1) for a in ('ck', 'b') if a in args.query_arms]
                arms += [(k, m, 1) for k in kinds if k in args.query_arms for m in ('heap', 'mmap')]
                if which == 'tight' and rep == 0:
                    arms += [(k, 'heap', 8) for k in ('rrr_tokens', 'rrr_classes', 'mantis') if k in kinds and k in args.query_arms]
                for arm, mode, batch in arms:
                    tag = f'{fs}_{arm}_{mode or "load"}_b{batch}_{which}_{cap or "none"}_{rep}'
                    votes = out / 'outputs' / f'{tag}_votes.npy'
                    cells = ['--cells', out / 'outputs' / f'{tag}_cells.npy'] if (cap is None and rep == 0) else []
                    if arm in ('ck', 'b'):
                        a = ['baseline', '--method', arm, *inputs(fs), '--classes', 1, *q, '--configs', cfg, '--votes', votes, *cells]
                    else:
                        a = ['query', '--index', index(fs, arm), '--mode', mode, '--batch', batch, *q, '--configs', cfg,
                             '--votes', votes, *cells]
                    r.run({'phase': 'query', 'fs': fs, 'arm': arm, 'mode': mode or 'load', 'batch': batch,
                           'config': cfg, 'which': which, 'rep': rep, 'votes': str(votes),
                           'cells': str(cells[1]) if cells else None}, a, cap)
        if 'fair' in phases:
            # One shared budget for every arm, chosen between the measured compressed and plain needs.
            budget = dict(b.split('=') for b in args.fair_budget)[fs]
            cfg = CONFIGS[fs]['tight']
            q = ['--queries', stage(fs) / '1000000_knn_queries.npy', '--limit', args.limit, '--warmup', args.warmup,
                 '--singles', args.singles, '--window', args.limit]
            for rep in range(args.reps):
                for arm in kinds:
                    for mode in ('heap', 'mmap'):
                        tag = f'{fs}_{arm}_{mode}_fair{budget}_{rep}'
                        votes = out / 'outputs' / f'{tag}_votes.npy'
                        r.run({'phase': 'fair', 'fs': fs, 'arm': arm, 'mode': mode, 'batch': 1, 'config': cfg,
                               'which': 'tight', 'rep': rep, 'votes': str(votes), 'cells': None, 'budget': budget},
                              ['query', '--index', index(fs, arm), '--mode', mode, '--batch', 1, *q, '--configs', cfg,
                               '--votes', votes], budget)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('out')
    r.add_argument('--data', default='~/data/cesnet-tls22')
    r.add_argument('--fs', nargs='+', default=['A', 'B'])
    r.add_argument('--phases', nargs='+', default=['build', 'verify', 'decode', 'capbuild', 'query'])
    r.add_argument('--build-reps', type=int, default=3)
    r.add_argument('--reps', type=int, default=2)
    r.add_argument('--limit', type=int, default=200)
    r.add_argument('--warmup', type=int, default=20)
    r.add_argument('--singles', type=int, default=32)
    r.add_argument('--guard-gib', dest='guard', type=float, default=4.5)
    r.add_argument('--resume', action='store_true', help='allow an existing OUT (append to trials.jsonl)')
    r.add_argument('--kinds', nargs='+', default=list(KINDS), choices=list(KINDS))
    r.add_argument('--caps', nargs='+', default=list(CAPS), help='capbuild caps')
    r.add_argument('--query-caps', nargs='*', default=list(CAPS))
    r.add_argument('--query-arms', nargs='+', default=['ck', 'b', *KINDS])
    r.add_argument('--fair-budget', nargs='+', default=['A=12m', 'B=48m'],
                   help='FS=cap pairs for the fair phase (between measured compressed and plain needs)')
    a = p.parse_args()
    run(a)


if __name__ == '__main__':
    main()
