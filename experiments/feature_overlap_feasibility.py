"""Development-only bounded brute-force flow feature-overlap vs PSI (exploratory)."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import zipfile

import numpy as np
import pandas as pd

from drift_detection import drift_psi as psi
from experiments.bounded_replay import Member, REFERENCE, read_block
from pipeline.app_groups import AppGroups
from pipeline.partitioning import FEATURE_COLUMNS
from pipeline.provenance import file_sha256

CONFIG = Path('configs/feature_overlap_feasibility.json')
STORE = Path('results/bounded_store_20261125')
PRED = Path('results/evidence_precheck_52c4f24_mac/predictions.npz')
GROUPS = Path('splits/app_groups_v3.json')


def category(cap, family, label):
    if family == 'Selfmite':
        return 'unknown'
    if label:
        return 'adware'
    return 'b17' if '-be-2017' in cap else 'bold'


def roles_for(groups, caps, seed):
    by = {}; types = {}
    for cap in caps:
        family, label, _ = groups.apps[cap]
        identity = groups.identity(cap)
        typ = category(cap, family, label)
        broad = 'benign' if typ in ('bold','b17') else typ
        if identity in by and by[identity] != broad:
            raise ValueError('identity appears in multiple classes')
        by[identity] = broad
        types[cap] = typ
    roles = {}
    for typ in ('benign', 'adware', 'unknown'):
        ids = sorted((k for k,v in by.items() if v == typ),
                     key=lambda k: hashlib.sha256(f'{seed}|{k}'.encode()).digest())
        if typ == 'unknown':
            roles.update({k:'unknown' for k in ids}); continue
        a, b = len(ids)*4//10, len(ids)*7//10
        if not a or b == a or b == len(ids):
            raise ValueError(f'insufficient groups for {typ}')
        roles.update({k:'reference' if i < a else 'calibration' if i < b else 'evaluation'
                      for i,k in enumerate(ids)})
    return roles, types


def make_population(output):
    if os.environ.get('CSE542_ALLOW_FINAL_TEST') or Path(output).exists():
        raise ValueError('reserve override or existing output')
    cfg = json.loads(CONFIG.read_text()); meta = json.loads((STORE/'manifest.json').read_text())
    if meta['plan'] != cfg['plan_sha256']:
        raise ValueError('plan hash mismatch')
    groups = AppGroups.load(GROUPS); caps = set()
    for i in range(meta['batches']):
        path = STORE/f'{i}.parquet'
        if file_sha256(path) != meta['shards'][i]: raise ValueError('shard changed')
        import pyarrow.parquet as pq
        current = pq.ParquetFile(path).read(columns=['cap'],use_threads=False)['cap'].to_pylist()
        if not set(current) <= groups.replay: raise ValueError('non-development capture')
        caps.update(current)
    roles, types = roles_for(groups,caps,cfg['seed'])
    out = {'roles':roles,'types':types,'seed':cfg['seed'],'config_sha256':file_sha256(CONFIG),
           'store_manifest_sha256':file_sha256(STORE/'manifest.json'), 'groups_sha256':file_sha256(GROUPS)}
    Path(output).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print('frozen app roles',len(roles),'manifest sha256',file_sha256(output))


class Reservoir:
    """Uniform random-priority sample with a fixed capacity, independent of total stream length."""
    def __init__(self, capacity, seed):
        self.capacity=capacity; self.rng=np.random.default_rng(seed); self.keys=np.empty(0); self.b=None; self.p=np.empty(0); self.ids=np.empty(0,dtype=np.int64)

    def add(self, bins, probability, ids):
        if not len(bins): return
        keys=np.r_[self.keys,self.rng.random(len(bins))]
        bb=bins if self.b is None else np.concatenate([self.b,bins])
        pp=np.r_[self.p,probability]; ii=np.r_[self.ids,ids]
        take=np.argsort(keys)[:self.capacity]
        self.keys,self.b,self.p,self.ids=keys[take],bb[take],pp[take],ii[take]


def flow_novelty(query, reference, qblock=32, rblock=128):
    """Exact max pairwise bin agreement divided by common-valid dimensions; bounded pair blocks."""
    out=np.full(len(query),np.nan)
    for i in range(0,len(query),qblock):
        q=query[i:i+qblock]; best=np.full(len(q),-np.inf)
        for j in range(0,len(reference),rblock):
            r=reference[j:j+rblock]; valid=(q[:,None,:]>=0)&(r[None,:,:]>=0)
            den=valid.sum(axis=2); num=((q[:,None,:]==r[None,:,:])&valid).sum(axis=2)
            similarity=np.divide(num,den,out=np.full(den.shape,-np.inf,dtype=float),where=den>0)
            best=np.maximum(best,similarity.max(axis=1))
        out[i:i+len(q)]=np.where(np.isfinite(best),1-best,np.nan)
    return out


def draw(pool, n, rng):
    if pool.b is None or not len(pool.b): raise ValueError('empty input pool')
    ix=rng.integers(0,len(pool.b),size=n)
    return pool.b[ix],pool.p[ix],pool.ids[ix]


def make_window(benign, known, unknown, n_unknown, cfg, rng, benign_kind='bold'):
    a=draw(benign[(benign_kind)],cfg['window_size']-cfg['known_adware_per_window'],rng)
    b=draw(known,cfg['known_adware_per_window']-n_unknown,rng)
    c=draw(unknown,n_unknown,rng) if n_unknown else (np.empty((0,a[0].shape[1]),np.int16),np.empty(0),np.empty(0,np.int64))
    return tuple(np.concatenate([a[i],b[i],c[i]]) for i in range(3))


def assess(bins, probabilities, ref, reference, thresholds, cfg):
    nov=flow_novelty(bins,reference,cfg['query_block'],cfg['reference_block'])
    if not np.isfinite(nov).all(): raise ValueError('flow has no reference in common dimensions')
    pvals=psi.psi_from_bins(ref,bins)
    alarm=psi.alarms(psi.WindowStats(pvals,float((probabilities>.2).mean()),float((np.maximum(probabilities,1-probabilities)<.8).mean()),np.nan,np.nan,len(bins)),thresholds)
    return float(nov.mean()), bool(alarm['psi'])


def run(manifest_path, output):
    if os.environ.get('CSE542_ALLOW_FINAL_TEST') or Path(output).exists(): raise ValueError('reserve override or existing output')
    started=time.perf_counter(); cfg=json.loads(CONFIG.read_text()); man=json.loads(Path(manifest_path).read_text())
    meta=json.loads((STORE/'manifest.json').read_text()); groups=AppGroups.load(GROUPS)
    for path,key in ((CONFIG,'config_sha256'),(STORE/'manifest.json','store_manifest_sha256'),(GROUPS,'groups_sha256')):
        if file_sha256(path)!=man[key]: raise ValueError(f'input mismatch: {path}')
    for path,key in ((REFERENCE/'reference.json','reference_bins_sha256'),(REFERENCE/'thresholds.json','thresholds_sha256'),(PRED,'prediction_sha256')):
        if file_sha256(path)!=cfg[key]: raise ValueError(f'input mismatch: {path}')
    if meta['data'] != groups.dataset_sha256 or meta['plan'] != cfg['plan_sha256']:
        raise ValueError('staged dataset/plan mismatch')
    ref=json.loads((REFERENCE/'reference.json').read_text())
    types=('bold','b17','adware','unknown'); keys=[(r,t) for r in ('reference','calibration','evaluation') for t in types if t!='unknown']+[('unknown','unknown')]
    pools={k:Reservoir(cfg['unknown_max_flows'] if k[0]=='unknown' else cfg['pool_max_flows'],cfg['seed']+i) for i,k in enumerate(keys)}
    with zipfile.ZipFile(PRED) as z, z.open('evidence_first.npy') as member:
        pred=Member(member)
        for batch in range(meta['batches']):
            path=STORE/f'{batch}.parquet'
            if file_sha256(path)!=meta['shards'][batch]: raise ValueError('shard changed')
            ids,x,y,apps,_,_=read_block(path,groups)
            import pyarrow.parquet as pq
            caps=np.asarray(pq.ParquetFile(path).read(columns=['cap'],use_threads=False)['cap'].to_pylist())
            if len(x)!=cfg['window_size']*5: raise ValueError('unexpected batch length')
            p=pred.take(len(x)); bins=psi.bin_indices(ref,pd.DataFrame(x,columns=FEATURE_COLUMNS))
            for role,typ in keys:
                mask=np.array([man['roles'][a]==role and man['types'][c]==typ for a,c in zip(apps,caps)])
                pools[(role,typ)].add(bins[mask],p[mask],ids[mask])
        if pred.remaining: raise ValueError('prediction archive not exhausted')
    rng=np.random.default_rng(cfg['seed'])
    # Fixed 90/10 historical reference; reference-only and app-disjoint from calibration/evaluation.
    nref=cfg['reference_max_flows']; nknown=nref//10
    refbins=np.concatenate([draw(pools[('reference','bold')],nref-nknown,rng)[0],draw(pools[('reference','adware')],nknown,rng)[0]])
    def window(role,kind,n):
        return make_window({k:pools[(role,k)] for k in ('bold','b17')},pools[(role,'adware')],pools[('unknown','unknown')],n,cfg,rng,kind)
    # Build PSI calibration on the same independent calibration windows; its own algorithm is unchanged.
    calibration=[]
    for _ in range(cfg['calibration_windows']):
        b,p,_=window('calibration','bold',0)
        calibration.append(psi.WindowStats(psi.psi_from_bins(ref,b),float((p>.2).mean()),float((np.maximum(p,1-p)<.8).mean()),np.nan,np.nan,len(p)))
    thresholds=psi.calibrate(ref,calibration,alpha=.05,q_feat=.99)
    # Novelty cutoff is calibrated on separate draws from the same calibration applications.
    cals=[]
    for _ in range(cfg['calibration_windows']):
        b,p,_=window('calibration','bold',0); cals.append(assess(b,p,ref,refbins,thresholds,cfg)[0])
    allowed=int(len(cals)*cfg['nominal_novelty_fpr']); cutoff=float(np.sort(cals)[len(cals)-allowed-1])
    results={}; windows=[]
    for kind in ('bold','b17'):
        for n in cfg['unknown_adware_flows']:
            records=[]
            for t in range(cfg['windows_per_condition']):
                b,p,ids=window('evaluation',kind,n); score,alarm=assess(b,p,ref,refbins,thresholds,cfg)
                rec={'condition':kind,'unknown_flows':n,'batch':t,'novelty':score,'novelty_alarm':score>cutoff,
                     'psi_alarm':alarm,'adware_recall':float((p[-cfg['known_adware_per_window']:]>.2).mean()),
                     'benign_fpr':float((p[:cfg['window_size']-cfg['known_adware_per_window']]>.2).mean()),
                     'row_ids_sha256':hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()}
                records.append(rec); windows.append(rec)
            def first(flag): return next((r['batch']+1 for r in records if r[flag]),None)
            vals=np.array([[r['novelty'],r['adware_recall'],r['benign_fpr']] for r in records])
            def corr(i): return float(np.corrcoef(vals[:,0],vals[:,i])[0,1]) if vals[:,0].std()>0 and vals[:,i].std()>0 else None
            results[f'{kind}_{n}']={'novelty_alarms':sum(r['novelty_alarm'] for r in records),'psi_alarms':sum(r['psi_alarm'] for r in records),
                                   'first_novelty_alarm_window':first('novelty_alarm'),'first_psi_alarm_window':first('psi_alarm'),
                                   'mean_novelty':float(vals[:,0].mean()),'recall':float(vals[:,1].mean()),'benign_fpr':float(vals[:,2].mean()),
                                   'correlation_novelty_recall_descriptive':corr(1),'correlation_novelty_fpr_descriptive':corr(2)}
    out=Path(output); out.mkdir(parents=True,exist_ok=False)
    summary={'results':results,'novelty_cutoff':cutoff,'calibration_novelty_alarms':sum(x>cutoff for x in cals),
             'psi_calibration_alarms':sum(psi.alarms(x,thresholds)['psi'] for x in calibration),
             'reference_shape':list(refbins.shape),'pool_sizes':{f'{k[0]}_{k[1]}':len(v.keys) for k,v in pools.items()},
             'apk_counts':{role:{typ:len({groups.identity(c) for c in man['types'] if man['roles'][groups.identity(c)]==role and man['types'][c]==typ}) for typ in types} for role in ('reference','calibration','evaluation','unknown')},
             'runtime_seconds':time.perf_counter()-started,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024),
             'config_sha256':file_sha256(CONFIG),'population_sha256':file_sha256(manifest_path)}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'windows.json').write_text(json.dumps(windows,indent=2)+'\n')
    (out/'psi_thresholds.json').write_text(json.dumps(asdict(thresholds),indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('prepare'); p.add_argument('--output',required=True)
    r=sub.add_parser('run'); r.add_argument('--manifest',required=True); r.add_argument('--output',required=True)
    args=ap.parse_args(); make_population(args.output) if args.mode=='prepare' else run(args.manifest,args.output)
