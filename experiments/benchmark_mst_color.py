"""Isolated-process MST retrieval verification and matched local benchmark."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from experiments.benchmark_flow_retrieval import RssSampler, guard, load, peak_rss, percentiles, save_json, score_hash, sha, timed_score
from pipeline.flow_retrieval import BruteForce, InvertedIndex
from pipeline.mst_color_retrieval import MSTColorIndex, ReconstructionWork

SIZES=(250,1000,4000,16000,30000)
METHODS=('brute','inverted','color','mst')
INPUT_HASH='2f85c844d26aded451ca139aa51d6386b63e4114f04bb9e19012cf19d7b7b0fc'
NQUERY=128


def inputs(root,n):
    if sha(root/'workload.npz')!=INPUT_HASH: raise ValueError('input hash differs')
    ref,q,counts=load(root,n)
    return ref,q[np.linspace(0,len(q)-1,NQUERY,dtype=int)],counts


def make(method,ref,counts):
    if method=='brute': return BruteForce(ref,counts)
    if method=='mst': return MSTColorIndex(ref,counts)
    return InvertedIndex(ref,counts,colors=method=='color')


def verify(root,certificate):
    guard()
    if certificate.exists(): raise FileExistsError(certificate)
    results={}
    for n in SIZES:
        ref,q,counts=inputs(root,n)
        scores=BruteForce(ref,counts).score(q)
        for method in METHODS[1:]:
            np.testing.assert_array_equal(scores,make(method,ref,counts).score(q))
        results[n]=score_hash(scores)
        print(f'exact four-way equality: {n} references × {NQUERY} queries',flush=True)
    save_json(certificate,{'sizes':results,'input_sha256':INPUT_HASH,'query_rows':NQUERY})


def trial(root,certificate,out,n,method,repeat):
    guard(); expected=json.loads(certificate.read_text())
    if (out/f'{n}_{method}_{repeat}.npz').exists() or (out/f'{n}_{method}_{repeat}.json').exists():
        raise FileExistsError('trial output exists; preserve it and select a fresh destination')
    if expected['input_sha256']!=INPUT_HASH or expected['query_rows']!=NQUERY: raise ValueError('certificate mismatch')
    ref,q,counts=inputs(root,n)
    with RssSampler() as mem:
        before=mem.rss(); start=time.perf_counter(); index=make(method,ref,counts)
        build=time.perf_counter()-start; after=mem.rss(); mem.phase='query'
        index.score(q[:8])
        scores,durations=timed_score(index,q,1)
        query_rss=mem.rss(); highwater=peak_rss()
    if score_hash(scores)!=expected['sizes'][str(n)]: raise ValueError('score mismatch')
    work=None
    if method=='mst':
        work=ReconstructionWork(); index.score(q[:32],work)
        work=asdict(work); work['queries']=32
    arrays=index.arrays()
    file=out/f'{n}_{method}_{repeat}.npz'; np.savez(file,**arrays)
    result={'n':n,'method':method,'trial':repeat,'build_seconds':build,'resident_bytes':sum(a.nbytes for a in arrays.values()),
            'artifact_bytes':file.stat().st_size,'rss_before_build':before,'rss_after_build':after,
            'rss_query_end':query_rss,'sampled_phase_peak_rss':mem.peak,'os_peak_after_query':highwater,
            'latency_ms':percentiles(durations),'queries_per_second':len(q)*1e9/sum(durations),
            'score_sha256':score_hash(scores),'reconstruction_work':work}
    save_json(out/f'{n}_{method}_{repeat}.json',result)


def benchmark(root,certificate,out,resume=False):
    guard()
    if not certificate.exists(): raise ValueError('run verify first')
    if not resume: out.mkdir(exist_ok=False)
    elif not out.is_dir(): raise ValueError('resume needs an existing output directory')
    if (out/'summary.json').exists(): raise FileExistsError(out/'summary.json')
    expected=json.loads(certificate.read_text())
    env={**os.environ,**{k:'1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')}}
    for n in SIZES:
        for rep in range(3):
            for method in METHODS[rep:]+METHODS[:rep]:
                result=out/f'{n}_{method}_{rep}.json'; archive=out/f'{n}_{method}_{rep}.npz'
                if resume and result.exists() and archive.exists():
                    row=json.loads(result.read_text())
                    if ((row['n'],row['method'],row['trial'])!=(n,method,rep) or
                        row['score_sha256']!=expected['sizes'][str(n)] or row['artifact_bytes']!=archive.stat().st_size):
                        raise ValueError(f'existing trial invalid: {result}')
                    continue
                if result.exists() or archive.exists(): raise FileExistsError('incomplete trial; preserve and use a fresh output')
                subprocess.run([sys.executable,'-m',__spec__.name,'trial',str(root),str(certificate),str(out),str(n),method,str(rep)],check=True,env=env)
        print(f'completed {n} references, 3 trials/method',flush=True)
    rows=[json.loads((out/f'{n}_{m}_{r}.json').read_text()) for n in SIZES for m in METHODS for r in range(3)]
    save_json(out/'summary.json',{'trials':rows,'certificate_sha256':sha(certificate),'platform':platform.platform(),
                                  'python':platform.python_version(),'numpy':np.__version__,'query_rows':NQUERY})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='mode',required=True)
    for mode in ('verify','benchmark','resume','trial'):
        q=sub.add_parser(mode); q.add_argument('root',type=Path); q.add_argument('certificate',type=Path)
        if mode in ('benchmark','resume','trial'): q.add_argument('out',type=Path)
        if mode=='trial': q.add_argument('n',type=int,choices=SIZES); q.add_argument('method',choices=METHODS); q.add_argument('repeat',type=int)
    args=vars(p.parse_args()); mode=args.pop('mode')
    if mode=='resume': args['resume']=True; mode='benchmark'
    {'verify':verify,'benchmark':benchmark,'trial':trial}[mode](**args)
