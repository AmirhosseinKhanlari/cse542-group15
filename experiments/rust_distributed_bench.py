"""Physical Rust retrieval: prepare, run a sequential matrix, or summarize it."""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import tempfile
import time

import numpy as np
import psutil

from experiments.benchmark_flow_retrieval import guard, load, sha
from experiments.rust_distributed_check import BIN, ROOT, command, run, workers
from experiments.rust_native_stage import GRID
from pipeline.partitioning import FEATURE_COLUMNS

GRIDS = {'tight': [GRID[0]], 'broad': [GRID[-1]], 'grid': GRID}


def cells(ref, labels, queries):
    """Independent direct comparisons, no retrieval index and no packed symbols."""
    width = ref.shape[1] + 1
    result = np.zeros((len(queries), 2, width), np.int64)
    for i, q in enumerate(queries):
        valid = q >= 0
        if valid.any():
            dist = ((ref != q) & valid).sum(axis=1)
            result[i] = np.bincount(labels.astype(np.int64)*width + dist,
                                    minlength=2*width).reshape(2, width)
    return result


def votes(hist, copies, grid):
    prefix = np.cumsum(hist * copies, axis=2)
    total = prefix.sum(axis=1)
    out = np.zeros((len(grid), *hist.shape[:2]), np.int64)
    for a, (k, radius) in enumerate(grid):
        if k <= 0:
            raise ValueError('k must be positive')
        if radius >= 0:
            cutoff = np.minimum((total < k).sum(axis=1), min(radius, total.shape[1]-1))
            out[a] = prefix[np.arange(len(hist)), :, cutoff]
    return out


def prepare(args):
    guard()
    record = json.loads((ROOT/'results/rust_eval_stage_20261126_a1/stage.json').read_text())
    if sha(args.workload/'workload.npz') != record['workload_sha256'] or sha(args.workload/'verified.json') != record['verified_sha256']:
        raise ValueError('workload/certificate hash mismatch')
    ref, queries, counts = load(args.workload, 30000)
    queries = np.ascontiguousarray(queries[:2000])
    labels = np.repeat(np.array([0, 1], np.uint8), [27000, 3000])
    if args.base_cells:
        hist = np.load(args.base_cells)
        if sha(args.base_cells) != args.cells_sha256:
            raise ValueError('unverified cached cells')
    else:
        hist = cells(ref, labels, queries)
    base = votes(hist, 1, GRID)
    if hashlib.sha256(base.astype('<i8').tobytes()).hexdigest() != record['sizes']['30000']['knn_votes_sha256']:
        raise ValueError('base oracle differs from archived certificate')
    if args.population <= 0 or args.population % len(ref):
        raise ValueError('population must be a positive whole multiple of 30000')
    copies = args.population // len(ref)
    args.out.mkdir()
    np.save(args.out/'base-cells.npy', hist)
    np.save(args.out/'expected-grid.npy', votes(hist, copies, GRID))
    meta = {'source_commit': revision(), 'workload_sha256': record['workload_sha256'],
            'verified_sha256': record['verified_sha256'], 'population': args.population,
            'copies': copies, 'seed': args.seed, 'columns': list(FEATURE_COLUMNS),
            'bin_counts': counts.tolist(), 'classes': ['benign','adware'], 'grid': GRID,
            'queries': len(queries), 'base_cells_sha256': sha(args.out/'base-cells.npy'),
            'workload_uri': 's3://cse542-g15/inputs/retrieval/flow_retrieval_workload_extended_20261125/'}
    with tempfile.TemporaryDirectory() as tmp:
        src = {}
        for name, arr in [('reference', ref), ('labels', labels), ('counts', counts), ('queries', queries)]:
            src[name] = Path(tmp)/f'{name}.npy'
            np.save(src[name], arr)
        for w in (1, 2, 4):
            guard()
            run('stage', **src, out=args.out/f'w{w}', workers=w, seed=args.seed, copies=copies)
    (args.out/'package.json').write_text(json.dumps(meta, indent=2)+'\n')


def revision():
    return subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()


def audit(args):
    """Check the staged rows themselves against the approved source, independently of Rust."""
    guard()
    meta = json.loads((args.input/'package.json').read_text())
    cert = json.loads((ROOT/'results/rust_eval_stage_20261126_a1/stage.json').read_text())
    for file, key in [('workload.npz', 'workload_sha256'), ('verified.json', 'verified_sha256')]:
        if sha(args.workload/file) != cert[key] or meta[key] != cert[key]:
            raise ValueError(f'unexpected source: {file}')
    ref, queries, counts = load(args.workload, 30000)
    n = meta['population']
    if n != len(ref) * meta['copies'] or n <= 0:
        raise ValueError('invalid replica population')
    for w in (1, 2, 4):
        guard()
        stage = args.input/f'w{w}'
        np.testing.assert_array_equal(np.load(stage/'queries.npy'), queries[:2000])
        seen = np.zeros(n, dtype=bool)
        for i in range(w):
            shard = stage/f'worker-{i:04d}'
            np.testing.assert_array_equal(np.load(shard/'counts.npy'), counts)
            ids, features, labels = [np.load(shard/f'{k}.npy', mmap_mode='r')
                                     for k in ('positions', 'reference', 'labels')]
            rows = (i+1)*n//w - i*n//w
            if ids.shape != (rows,) or features.shape != (rows, ref.shape[1]) or labels.shape != (rows,):
                raise ValueError(f'unbalanced or misaligned shard: {shard}')
            for start in range(0, rows, 4096):
                block = slice(start, start+4096)
                positions = ids[block]
                if positions.dtype.kind not in 'iu' or np.any(positions < 0) or np.any(positions >= n):
                    raise ValueError(f'invalid position ID: {shard}')
                seen[positions] = True
                base = positions % len(ref)
                np.testing.assert_array_equal(features[block], ref[base])
                np.testing.assert_array_equal(labels[block], base >= 27000)
        # Exactly n balanced slots; visiting every ID proves disjoint membership.
        if not seen.all():
            raise ValueError(f'incomplete position coverage: {stage}')
        print(f'PASS N={n} W={w}: complete disjoint coverage and source-aligned features/labels/queries')


def launch(argv, log, profile):
    samples = []
    with log.open('x') as f:
        if not profile:
            subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=300)
            return samples
        with subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT) as proc:
            try:
                deadline = time.monotonic()+300
                while proc.poll() is None:
                    rss = {}
                    for child in psutil.Process().children():
                        try:
                            if child.name() == BIN.name:
                                rss[str(child.pid)] = child.memory_info().rss
                        except psutil.NoSuchProcess:
                            pass
                    samples.append([time.monotonic_ns(),rss])
                    if time.monotonic() >= deadline:
                        raise TimeoutError('profile exceeded deadline')
                    time.sleep(.01)
                if proc.returncode:
                    raise RuntimeError(f'profile failed: {log}')
            finally:
                if proc.poll() is None:
                    proc.kill()
    return samples


def trial(args, arm, w, grid, work, expected):
    available = guard()
    work.mkdir()
    stage = args.input/f'w{w or 1}'
    if args.endpoints and (not w or len(args.endpoints.split(',')) != w):
        raise ValueError('external endpoints require a matching nonzero worker count')
    opts = dict(backend=arm, configs=','.join(f'{k}:{r}' for k,r in grid), batch_size=args.batch,
                queries=stage/'queries.npy', metrics_out=work/'metrics.txt', out=work/'votes.npy')
    start = time.monotonic_ns()
    if w:
        links = nullcontext(args.endpoints.split(',')) if args.endpoints else workers(stage, arm, work, w)
        with links as endpoints:
            ready = time.monotonic_ns()-start if not args.endpoints else None
            samples = launch(command('coordinate', manifest=stage/'manifest.txt', endpoints=','.join(endpoints), **opts),
                             work/'client.log', args.profile)
    else:
        shard = stage/'worker-0000'
        samples = launch(command('direct', **{k: shard/f'{k}.npy' for k in ('reference','labels','counts')}, **opts),
                         work/'client.log', args.profile)
        ready = None
    actual = np.load(work/'votes.npy')
    if actual.dtype != np.dtype('<i8'):
        raise ValueError('unexpected vote dtype')
    np.testing.assert_array_equal(actual, expected, err_msg=str(work))
    m = dict(line.split(' ', 1) for line in (work/'metrics.txt').read_text().splitlines())
    ns = list(map(int,m.pop('batch_ns').split(',')))
    raw = {k:int(v) for k,v in m.items() if k not in ('backend','throughput_qps')}
    if samples:
        (work/'rss.json').write_text(json.dumps(samples))
    return dict(**raw, batch_ns=ns, qps=actual.shape[1]*1e9/raw['end_to_end_ns'], all_ready_ns=ready,
                available_bytes=available, vote_sha256=sha(work/'votes.npy'), profile=args.profile,
                peak_sampled_rss=max((sum(row.values()) for _,row in samples), default=None))


def bench(args):
    meta = json.loads((args.input/'package.json').read_text())
    if sha(args.input/'base-cells.npy') != meta['base_cells_sha256']:
        raise ValueError('base cells changed')
    hist = np.load(args.input/'base-cells.npy')
    args.out.mkdir()
    (args.out/'environment.json').write_text(json.dumps({
        'commit': revision(), 'binary_sha256': sha(BIN), 'platform': platform.platform(),
        'cpu_count': os.cpu_count(), 'ram_bytes': psutil.virtual_memory().total,
        'package': meta, 'batch': args.batch, 'profile': args.profile}, indent=2))
    grids = dict(GRIDS)
    if args.configs:
        grids['custom'] = [tuple(map(int,c.split(':'))) for c in args.configs.split(',')]
    schedule = list(itertools.product(args.workers, args.arms, ['custom'] if args.configs else args.grids))
    if args.endpoints and len(schedule)*args.reps != 1:
        raise ValueError('external workers serve one epoch: select one arm, W, configuration set and repetition')
    with (args.out/'trials.jsonl').open('x') as f:
        for rep in range(args.reps):
            shift = rep * (len(schedule)//3+1) % len(schedule)
            for w, arm, name in schedule[shift:]+schedule[:shift]:
                work = args.out/f'r{rep}-{arm}-w{w}-{name}'
                rec = dict(population=meta['population'], arm=arm, w=w, grid=name, configs=grids[name],
                           rep=rep, batch=args.batch, run=work.name)
                try:
                    rec.update(trial(args, arm,w,grids[name],work,votes(hist,meta['copies'],grids[name])))
                except Exception as e:
                    rec['error'] = str(e)
                    f.write(json.dumps(rec)+'\n')
                    raise
                f.write(json.dumps(rec)+'\n')
                f.flush()
                print(f'{work.name}: {rec["qps"]:.1f} verified q/s',flush=True)


def summary(args):
    groups = {}
    for path in args.inputs:
        for line in (path/'trials.jsonl').read_text().splitlines():
            r = json.loads(line)
            if 'error' not in r:
                key = (r['population'],r['grid'],tuple(map(tuple,r['configs'])),r['batch'],r['profile'],r['arm'],r['w'])
                groups.setdefault(key,[]).append(r)
    with args.out.open('x',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['N','grid','configs','batch','profile','arm','W','reps','median_qps','speedup','efficiency',
                         'batch_p50_ms','batch_p95_ms','req_bytes','resp_bytes','index_bytes','build_max_ms','ready_ms',
                         'worker_compute_ms','serialize_ms','deserialize_ms','worker_encode_ms','reduce_ms','sampled_rss_bytes'])
        for key, rows in sorted(groups.items()):
            def med(fn):
                values = [v for r in rows if (v:=fn(r)) is not None]
                return round(float(np.median(values)),5) if values else None
            n,g,c,b,p,a,w = key
            rate = med(lambda r:r['qps'])
            one = groups.get((*key[:-1],1))
            speed = rate/np.median([r['qps'] for r in one]) if w and one else None
            lat = np.concatenate([r['batch_ns'] for r in rows])/1e6
            writer.writerow([n,g,','.join(f'{k}:{rad}' for k,rad in c),b,p,a,w,len(rows),rate,speed,
                speed/w if speed else None,*np.percentile(lat,[50,95]),med(lambda r:r.get('request_bytes')),
                med(lambda r:r.get('response_bytes')),med(lambda r:sum(v for k,v in r.items() if k.endswith('.index_bytes'))),
                med(lambda r:max(v for k,v in r.items() if k.endswith('.build_ns'))/1e6),
                med(lambda r:r['all_ready_ns']/1e6 if r.get('all_ready_ns') is not None else
                    r['ready_ns']/1e6 if 'ready_ns' in r else None),
                *[med(lambda r:r[field]/1e6 if field in r else None) for field in
                  ('worker_compute_ns','serialize_ns','deserialize_ns','worker_encode_ns','reduce_ns')],
                med(lambda r:r['peak_sampled_rss'])])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action',required=True)
    s = sub.add_parser('prepare')
    s.add_argument('--workload',type=Path,required=True)
    s.add_argument('--population',type=int,default=30000)
    s.add_argument('--seed',type=int,default=542)
    s.add_argument('--base-cells',type=Path)
    s.add_argument('--cells-sha256')
    a = sub.add_parser('audit', help='verify each staged position, feature row, label and ordered query')
    a.add_argument('--input', type=Path, required=True)
    a.add_argument('--workload', type=Path, required=True)
    b = sub.add_parser('bench')
    b.add_argument('--input',type=Path,required=True)
    b.add_argument('--arms',nargs='+',choices=list('ABCD'),default=list('ABCD'))
    b.add_argument('--workers',nargs='+',type=int,choices=[0,1,2,4],default=[0,1,2,4])
    b.add_argument('--grids',nargs='+',choices=list(GRIDS),default=list(GRIDS))
    b.add_argument('--configs',help='custom k:r pairs separated by commas')
    b.add_argument('--batch',type=int,default=200)
    b.add_argument('--reps',type=int,default=3)
    b.add_argument('--profile',action='store_true',help='separate 10ms RSS sampling run')
    b.add_argument('--endpoints',help='shard-ID ordered list of already listening private workers')
    z = sub.add_parser('summary')
    z.add_argument('inputs',nargs='+',type=Path)
    for cmd in (s,b,z):
        cmd.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.action=='bench' and (args.batch<=0 or args.reps<=0):
        p.error('batch and reps must be positive')
    {'prepare':prepare,'bench':bench,'summary':summary,'audit':audit}[args.action](args)


if __name__=='__main__':
    # exec'd by the shell wrapper. SIGTERM must unwind workers() as Ctrl-C does.
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    main()
