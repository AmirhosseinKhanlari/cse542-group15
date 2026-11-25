"""Local ordered replay POC. See docs/developer/bounded-replay.md. No cloud dependencies."""
import argparse
from collections import Counter, deque
from contextlib import ExitStack, closing
import hashlib
import json
import os
from pathlib import Path
import resource
import sqlite3
import sys
import tempfile
import threading
import time
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from drift_detection import drift_psi as psi
from experiments.evidence_precheck import PLAN, PLAN_HASH
from pipeline.app_groups import AppGroups
from pipeline.experiment_config import DEFAULT_UPDATE_CONFIG, load_update_config
from pipeline.partitioning import FEATURE_COLUMNS
from pipeline.provenance import file_sha256
from pipeline.reserve import check_not_reserved
from pipeline.update_strategies import (BaseForest, Keep, ReplayPlan, ScheduledPolicy, _by_app,
                                        _metrics, load_group, run_strategy)
from pipeline.validation_gate import GatedRetrain
import pipeline.validation_gate as validation_gate

REFERENCE = Path('results/mixed_replay_20261120_v3_clean')
REFERENCE_HASH = '374ccca5ddbd94a9e08cc6133d68745fc279eb38d06ea038f3e8bad6d1452cf6'
THRESHOLDS_HASH = '06a11c31664b27d86ed34dd6c08d53efb40ea10d3dfaf26e32792371cabb6076'
WIDTH = len(FEATURE_COLUMNS)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def dump(f, obj):
    f.write(json.dumps(obj, sort_keys=True, allow_nan=False) + '\n')


def db_open(path):
    db = sqlite3.connect(path)
    db.execute('pragma cache_size=-2048')
    db.execute('pragma temp_store=FILE')
    return db


class Member:
    """Forward-only reader for one (trusted, hash-pinned) 1D member of a compressed numpy archive."""
    def __init__(self, stream):
        self.stream = stream
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError('unsupported plan format')
        shape, _, self.dtype = np.lib.format.read_array_header_1_0(stream)
        self.remaining = shape[0] if shape else 1
        if self.dtype.hasobject:
            raise ValueError('object arrays not allowed')

    def take(self, n):
        if not 0 <= n <= self.remaining:
            raise ValueError('invalid plan slice')
        self.remaining -= n
        return np.frombuffer(self.stream.read(n * self.dtype.itemsize), dtype=self.dtype, count=n)


def plan_batches():
    with zipfile.ZipFile(PLAN) as archive, ExitStack() as stack:
        m = {k[:-4]: Member(stack.enter_context(archive.open(k))) for k in archive.namelist()}
        if m['delay'].take(1)[0] != 10:
            raise ValueError('unexpected delay')
        off = int(m['offsets'].take(1)[0]); lab = int(m['labelled_offsets'].take(1)[0])
        while m['phases'].remaining:
            end = int(m['offsets'].take(1)[0]); lend = int(m['labelled_offsets'].take(1)[0])
            if end-off != 1000 or lend-lab != 50:
                raise ValueError('unexpected placeholder batch size')
            yield (m['rows'].take(end-off), m['captures'].take(end-off),
                   m['labelled'].take(lend-lab), str(m['phases'].take(1)[0]))
            off, lab = end, lend
        if any(v.remaining for v in m.values()):
            raise ValueError('plan not exhausted')


def prepare(out, data, groups):
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    # SQLite external join: plan position -> replay-group row ID -> capture + feature vector.
    with tempfile.TemporaryDirectory(dir=out) as tmp, closing(db_open(Path(tmp)/'join.db')) as db:
        db.execute('create table wanted (id integer primary key, pos integer unique, cap text, rank int, phase text, x blob, y int)')
        blocks = 0
        for t, (rows, caps, labels, phase) in enumerate(plan_batches()):
            if not set(caps) <= groups.replay or not set(labels) <= set(rows):
                raise ValueError('plan outside replay or label outside source batch')
            rank = {int(row): i for i, row in enumerate(labels)}
            db.executemany('insert into wanted(id,pos,cap,rank,phase) values(?,?,?,?,?)',
                           ((int(r), t*1000+i, str(c), rank.get(int(r), -1), phase) for i,(r,c) in enumerate(zip(rows,caps))))
            blocks += 1
        db.commit()
        offset = 0
        for b in groups.replay_batches(data, batch_size=2048):
            x = b.features.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
            caps = b.metadata.app_id.astype(str).to_numpy(); y = b.labels.to_numpy()
            selected = db.execute('select id,cap from wanted where id>=? and id<?', (offset, offset+len(x))).fetchall()
            for rid, cap in selected:
                if cap != caps[rid-offset]:
                    raise ValueError('source/plan row alignment mismatch')
            db.executemany('update wanted set x=?,y=? where id=?',
                           ((x[rid-offset].tobytes(),int(y[rid-offset]),rid) for rid,_ in selected))
            offset += len(x)
        db.commit()
        for t in range(blocks):
            rows = db.execute('select id,cap,rank,phase,x,y from wanted where pos>=? and pos<? order by pos',
                              (t*1000,(t+1)*1000)).fetchall()
            ids, caps, ranks, phases, xs, ys = zip(*rows)
            if None in xs or len(rows)!=1000 or len(set(phases))!=1:
                raise ValueError('missing rows in staged batch')
            pq.write_table(pa.table({'id':ids, 'cap':caps, 'rank':ranks, 'phase':phases,
                                     'x':pa.array(xs,type=pa.binary(4*WIDTH)), 'y':ys}), out/f'{t}.parquet')
        scratch = sum(p.stat().st_size for p in Path(tmp).iterdir())
    manifest = {'batches':blocks,'source_rows_scanned':offset,'plan':PLAN_HASH,'data':groups.dataset_sha256,
                'features':list(FEATURE_COLUMNS),'shards':[file_sha256(out/f'{t}.parquet') for t in range(blocks)],
                'parquet_bytes':sum(p.stat().st_size for p in out.glob('*.parquet')),
                'sqlite_bytes_before_cleanup':scratch, 'prepare_seconds':time.perf_counter()-start}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def read_block(path, groups):
    table = pq.ParquetFile(path).read(use_threads=False)
    caps = table['cap'].to_pylist()
    check_not_reserved(set(caps))
    if not set(caps) <= groups.replay:
        raise ValueError('not a development replay shard')
    xs = np.frombuffer(b''.join(table['x'].to_pylist()),dtype=np.float32).reshape(len(caps),WIDTH)
    return (table['id'].to_numpy(), xs, table['y'].to_numpy().astype(np.int8),
            np.array([groups.identity(c) for c in caps]), table['rank'].to_numpy(), table['phase'][0].as_py())


def merged_psi(ref, parts):
    """Local combine/reduce of ragged per-feature bin counts (no per-shard smoothing)."""
    counts = [np.zeros(len(r['expected']),dtype=np.int64) for r in ref.values()]
    for x in parts:
        bins = psi.bin_indices(ref,x)
        for j,h in enumerate(counts):
            col = bins[:,j]; h += np.bincount(col[col>=0],minlength=len(h))
    return np.array([psi.psi(np.asarray(r['expected']),psi._smooth(h)) if h.any() else np.nan
                     for h,r in zip(counts,ref.values())])


class Monitor:
    """Passive measurement on step-1's scheduled gate; thresholds never feed its schedule."""
    def __init__(self, ref, thresholds, get_x, partitioned):
        self.ref,self.thr,self.get_x,self.partitioned = ref,thresholds,get_x,partitioned

    def start(self,strategy): pass
    def model_changed(self,strategy): pass

    def check(self,rows,p,threshold):
        x = self.get_x(rows)
        if self.partitioned:
            v = merged_psi(self.ref,(x.iloc[i:i+256] for i in range(0,len(x),256)))
        else:
            v = psi.psi_from_bins(self.ref,psi.bin_indices(self.ref,x))
        flag = float((p>threshold).mean()); uncertain = float((np.maximum(p,1-p)<.8).mean())
        alarm = psi.alarms(psi.WindowStats(v,flag,uncertain,np.nan,np.nan,len(p)),self.thr)
        return dict(psi=v.tolist(),flag_rate=flag,uncertain=uncertain,alarm=bool(alarm['any']),
                    psi_alarm=bool(alarm['psi']),flag_alarm=bool(alarm['flag']),unc_alarm=bool(alarm['uncertain']))


def normalize(u):
    return {k:v for k,v in u.items() if k not in ('seconds','wall_seconds','fit_seconds','materialize_seconds')}


def disk_loop(blocks, total, delay, strategy, train, monitor, interval, threshold, db, emit):
    """Disk log for cumulative labels. Only the update boundary materializes fit inputs."""
    policy = ScheduledPolicy(interval); strategy.threshold = threshold
    db.execute('create table labels (seq integer primary key, id integer, app text, x blob, y int)')
    db.execute('create index labels_by_app on labels(app)')
    pending = deque(); consumed = released = version = opportunities = 0
    for t,(ids,x,y,apps,rank,phase) in enumerate(blocks):
        p = strategy.adware_probability(x); flag = p > threshold
        signals = monitor(x,p,threshold)
        seen_keys = {k for k in np.unique(apps) if db.execute('select 1 from labels where app=? limit 1',(str(k),)).fetchone()}
        seen = np.isin(apps,list(seen_keys))
        row = dict(batch=t,phase=phase,update_opportunities_so_far=opportunities,trees=strategy.trees,
                   threshold=threshold,flows=len(ids), confusion_matrix=_metrics(y,flag),by_app=_by_app(apps,y,flag,seen),
                   detector=signals)
        sel = np.flatnonzero(rank>=0); sel = sel[np.argsort(rank[sel])]
        pending.append((ids[sel],apps[sel],x[sel],y[sel]))
        newly = np.empty(0,dtype=np.int64)
        if len(pending)>delay:
            newly,ap,xx,yy = pending.popleft()
            db.executemany('insert into labels(id,app,x,y) values(?,?,?,?)',
                           ((int(i),str(a),v.tobytes(),int(z)) for i,a,v,z in zip(newly,ap,xx,yy)))
            db.commit(); released += len(newly)
        old_version = version
        update = None
        if t+1<total and policy.opportunity(t,signals):
            opportunities += 1; nnew = released-consumed
            if not nnew:
                info = dict(action='skipped: no new labels',training_rows=0,consumed=False)
            elif isinstance(strategy,Keep):
                info = strategy.update()
            else:
                buf = db.execute('select x,y,app from labels order by seq').fetchall()
                xx = np.frombuffer(b''.join(r[0] for r in buf),np.float32).reshape(released,x.shape[1]); yy = np.array([r[1] for r in buf],np.int8)
                info = strategy.update(xx[consumed:],yy[consumed:],train.X,train.y,xx,yy,
                                       all_groups=np.array([r[2] for r in buf]))
                strategy.decisions.pop()  # already streamed to the output log below
                del xx, yy, buf
            if info['consumed']: consumed=released
            effective = info['training_rows']>0 and info.get('changed',True)
            policy.done(t,effective); version += int(effective)
            update = dict(after_batch=t,trigger=policy.name,labels_released=released,new_labels=nnew,
                          newest_labelled_batch=t-delay,trees_after=strategy.trees,**normalize(info))
        emit(row,ids,newly,p,old_version,update)


def event(row,ids,newly,p,version,update):
    row = {k:v for k,v in row.items() if k not in ('unseen_flows','benign_shift_flows')}
    return dict(row=row,row_ids=digest(np.asarray(ids,'<i8')),release_ids=digest(np.asarray(newly,'<i8')),
                probabilities=digest(p),predictions=digest(p>row['threshold']),version=version,update=update)


def memory_loop(plan,data,strategy,train,monitor,interval,threshold,emit):
    probs=[]
    rows, log, timing = run_strategy(strategy,plan,data,train.X,train.y,threshold=threshold,
                                     interval=interval,monitor=monitor,probabilities=probs)
    updates = {u['after_batch']:normalize(u) for u in log}; version=0
    for t,(r,p) in enumerate(zip(rows,probs)):
        u=updates.get(t); emit(r,plan.batches[t],plan.released_after(t),p,version,u)
        version += int(bool(u and u['training_rows'] and u.get('changed',True)))
    return timing


class Sampler:
    """External-to-loop 10 ms sampling of main thread stage and whole-process RSS."""
    def __init__(self):
        import psutil
        self.process = psutil.Process(); self.thread_id = threading.get_ident()
        self.stop = threading.Event(); self.seconds = Counter(); self.peak = Counter()
        self.stage = 'loading'; self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        prev = time.perf_counter()
        while not self.stop.is_set():
            f = sys._current_frames()[self.thread_id]; stage = self.stage
            while f:
                fn = f.f_code.co_name; module = f.f_globals.get('__name__','')
                if fn=='fit' and module.startswith('sklearn.ensemble'): stage='RF_fit'; break
                if fn in ('evaluate','_bootstrap','_evidence') and module=='pipeline.validation_gate': stage='validation'; break
                if fn=='update' and module=='pipeline.validation_gate': stage='candidate_setup_or_validation'; break
                if fn in ('check','merged_psi') and module in (__name__,'pipeline.update_policies'): stage='monitor'; break
                if fn in ('read_block','prepare','load_group','_materialize'): stage='loading'; break
                if fn=='adware_probability': stage='inference'; break
                if fn in ('event','dump'): stage='output'; break
                if fn in ('disk_loop','run_strategy'): stage='labels_and_bookkeeping'; break
                f=f.f_back
            now=time.perf_counter(); self.seconds[stage]+=now-prev; prev=now
            self.peak[stage]=max(self.peak[stage],self.process.memory_info().rss)
            self.stop.wait(.01)


class GateTimers:
    """Time existing pure evidence and post-fit validation functions without changing their results."""
    def __init__(self):
        self.original = {}; self.seconds = Counter(); self.calls = Counter()

    def __enter__(self):
        for name in ('_evidence', 'evaluate'):
            original = getattr(validation_gate, name)
            self.original[name] = original
            def timed(*args, _name=name, _original=original, **kwargs):
                start = time.perf_counter()
                try:
                    return _original(*args, **kwargs)
                finally:
                    self.seconds[_name] += time.perf_counter() - start
                    self.calls[_name] += 1
            setattr(validation_gate, name, timed)
        return self

    def __exit__(self, *args):
        for name, original in self.original.items():
            setattr(validation_gate, name, original)


def execute(mode, root, output, repeats, sampler):
    from types import SimpleNamespace
    base,cfg = load_update_config(DEFAULT_UPDATE_CONFIG); inputs=base['inputs']; groups=AppGroups.load(inputs['app_groups'])
    if os.environ.get('CSE542_ALLOW_FINAL_TEST') or file_sha256(PLAN)!=PLAN_HASH:
        raise ValueError('require original placeholder plan and active reserve guard')
    groups.check_dataset(inputs['data'])
    if mode=='prepare': return prepare(root,inputs['data'],groups)
    meta=json.loads((root/'manifest.json').read_text())
    if (meta['plan'],meta['data'],meta['features'])!=(PLAN_HASH,groups.dataset_sha256,list(FEATURE_COLUMNS)):
        raise ValueError('staged provenance mismatch')
    forest=BaseForest(inputs['model']); groups.check_model(forest)
    if tuple(forest.feature_names)!=tuple(FEATURE_COLUMNS) or forest.sha256!='1a668fc29a220387d59aeeb56e7f56c64c8fe1fb10702292e72f460ed2bec027':
        raise ValueError('unexpected forest or feature order')
    if (file_sha256(REFERENCE/'reference.json')!=REFERENCE_HASH or
            file_sha256(REFERENCE/'thresholds.json')!=THRESHOLDS_HASH):
        raise ValueError('unexpected detector reference or thresholds')
    ref=psi.load_reference(REFERENCE/'reference.json'); thr=psi.Thresholds(**json.loads((REFERENCE/'thresholds.json').read_text()))
    strategy=Keep(forest) if mode=='scale' else GatedRetrain(forest)
    # Load the deployment model before replay so model loading is not charged to inference.
    _ = strategy.model
    train=(SimpleNamespace(X=None,y=None) if mode=='scale' else load_group(groups,inputs['data'],'training',forest.feature_names))
    kwargs=dict(threshold=base['classifier']['decision_threshold'],interval=cfg['schedule']['interval_batches'])
    delay=cfg['labels']['delay_batches']; total=meta['batches']; start=time.perf_counter()
    with (output/'events.jsonl').open('x') as log:
        def emit(*args): dump(log,event(*args))
        if mode=='memory':
            data=load_group(groups,inputs['data'],'replay',forest.feature_names)
            plan=ReplayPlan([],[],[],delay)
            for rows,caps,labels,phase in plan_batches():
                if not np.array_equal(data.capture[rows],caps): raise ValueError('baseline alignment')
                plan.batches.append(rows); plan.labelled.append(labels); plan.phases.append(phase)
                plan.counts.append({'unseen':int((data.family[rows]=='Selfmite').sum()),
                                    'benign_shift':int((data.benign_set[rows]=='Benign2017').sum())})
            mon=Monitor(ref,thr,lambda rows:pd.DataFrame(data.X[rows],columns=FEATURE_COLUMNS),False)
            sampler.stage='output'; start=time.perf_counter()
            timing=memory_loop(plan,data,strategy,train,mon,**kwargs,emit=emit)
        else:
            def blocks():
                for rep in range(repeats):
                    for t in range(total):
                        path=root/f'{t}.parquet'
                        if file_sha256(path)!=meta['shards'][t]: raise ValueError(f'corrupt shard {t}')
                        ids,x,y,apps,rank,phase=read_block(path,groups)
                        yield ids+rep*meta['source_rows_scanned'],x,y,apps,rank,phase
            mon=Monitor(ref,thr,lambda x:pd.DataFrame(x,columns=FEATURE_COLUMNS),True)
            sampler.stage='labels_and_bookkeeping'; start=time.perf_counter()
            with closing(db_open(output/'labels.sqlite')) as db:
                disk_loop(blocks(),total*repeats,delay,strategy,train,mon.check,**kwargs,db=db,emit=emit)
            timing={'label_store_bytes':(output/'labels.sqlite').stat().st_size}
    return dict(mode=mode,batches=total*repeats,replay_seconds=time.perf_counter()-start,**timing)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','memory','disk','scale','compare']); p.add_argument('--store',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--repeat',type=int,default=1)
    args=p.parse_args()
    if args.mode=='compare':
        a,b=(p/'events.jsonl' for p in (args.store,args.output))
        if file_sha256(a)!=file_sha256(b): raise ValueError('event traces differ')
        print('identical batch event streams',file_sha256(a)); return
    if args.repeat<1 or (args.repeat!=1 and args.mode!='scale'): p.error('repeat only supported for scale')
    args.output.mkdir(parents=True,exist_ok=False)
    sampler=Sampler(); sampler.thread.start(); start=time.perf_counter()
    try:
        with GateTimers() as gate_timers:
            result=execute(args.mode,args.store,args.output,args.repeat,sampler)
    finally: sampler.stop.set(); sampler.thread.join()
    result.update(wall_seconds=time.perf_counter()-start, sampled_seconds=sampler.seconds,
                  gate_timers={'seconds': gate_timers.seconds, 'calls': gate_timers.calls},
                  stage_peak_rss_MiB={k:round(v/2**20,1) for k,v in sampler.peak.items()},
                  peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024))
    (args.output/'profile.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('shards','features')},indent=2))


if __name__=='__main__': main()
