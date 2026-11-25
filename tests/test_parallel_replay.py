import json
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier

from drift_detection import drift_psi as psi
from pipeline.classifier import BaselineClassifier
from pipeline.parallel_replay import Result, Task, dispatch_batch, init_worker, map_partition, reduce_batch, row_digest, sha


class ReduceTest(unittest.TestCase):
    def setUp(self):
        self.ref = {'x': {'edges': [0., 1.], 'expected': [.25, .5, .25]}}
        self.thresholds = psi.Thresholds(psi_feat={'x': .1}, psi_m=1, flag_lo=.1, flag_hi=.9,
                                        unc_hi=.8, alpha=.05, n_boot=1)
        self.t = [Task('run', 3, i, 'file', 2*i, 2, row_digest([2*i, 2*i+1]), 'f', 'm', 'r', 't') for i in range(2)]
        self.r = [Result(self.t[0], np.array([0,1]), np.array([.1,.3]), [np.array([2,0,0],np.int64)], 1, 1, 0., 0., 0.),
                  Result(self.t[1], np.array([2,3]), np.array([.8,.9]), [np.array([0,1,1],np.int64)], 2, 0, 0., 0., 0.)]

    def test_reduce_restores_order_and_matches_sequential(self):
        out = reduce_batch(self.t, list(reversed(self.r)), self.ref, self.thresholds)
        np.testing.assert_array_equal(out['ids'], [0,1,2,3])
        np.testing.assert_array_equal(out['counts'][0], [2,1,1])
        expected = psi.score_window(self.ref, pd.DataFrame({'x': [-1.,0.,1.,2.]})).to_numpy()
        np.testing.assert_array_equal(out['psi'], expected)
        self.assertEqual(out['alarms'], psi.alarms(psi.WindowStats(expected,.75,.25,np.nan,np.nan,4),self.thresholds))

    def test_duplicate_missing_and_stale_rejected(self):
        with self.assertRaises(ValueError): reduce_batch(self.t, self.r[:1], self.ref, self.thresholds)
        with self.assertRaises(ValueError): reduce_batch(self.t, [self.r[0],self.r[0]], self.ref, self.thresholds)
        with self.assertRaises(ValueError): reduce_batch(self.t, [self.r[0],replace(self.r[1],task=replace(self.t[1],model_hash='stale'))], self.ref, self.thresholds)

    def test_invalid_bin_counts_rejected(self):
        with self.assertRaises(ValueError): reduce_batch(self.t, [self.r[0],replace(self.r[1],counts=[np.array([-1,2,0],np.int64)])], self.ref, self.thresholds)

    def test_spawn_worker_matches_direct_scoring_and_reduction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); model=root/'model.joblib'; ref=root/'reference.json'; path=root/'batch.parquet'
            x=np.array([[-1.],[0.],[1.],[2.]],dtype=np.float32)
            classifier=BaselineClassifier(n_estimators=5,random_state=1)
            classifier.model=RandomForestClassifier(n_estimators=5,random_state=1,n_jobs=1).fit(x,[0,0,1,1])
            classifier.feature_names=('x',); classifier.training_seconds=0.; classifier.save(model)
            ref.write_text(json.dumps(self.ref))
            pq.write_table(pa.table({'id':[0,1,2,3], 'x':pa.array([r.tobytes() for r in x],type=pa.binary(4))}),path,row_group_size=2)
            tasks=[replace(t,path=str(path),file_hash=sha(path),model_hash=sha(model),reference_hash=sha(ref),thresholds_hash='t') for t in self.t]
            init=(str(model),sha(model),str(ref),sha(ref),'t',('x',))
            init_worker(*init)
            direct=[map_partition(t) for t in tasks]
            a=reduce_batch(tasks,direct,self.ref,self.thresholds)
            for count in (1,2):
                with ProcessPoolExecutor(max_workers=count,mp_context=get_context('spawn'),initializer=init_worker,initargs=init) as pool:
                    parallel, ipc=dispatch_batch(tasks,pool,max_outstanding=count)
                self.assertGreater(ipc['task_bytes'],0); self.assertGreater(ipc['result_bytes'],0)
                b=reduce_batch(tasks,parallel[::-1],self.ref,self.thresholds)
                np.testing.assert_array_equal(a['probabilities'],b['probabilities'])
                np.testing.assert_array_equal(a['psi'],b['psi'])
                self.assertEqual(a['alarms'],b['alarms'])

    def test_spawn_model_version_change_and_stale_rejection(self):
        # Emulate coordinator publication: an accepted model is identified by a new
        # immutable artifact and used by the very next task in the same worker.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); model=root/'old.joblib'; new_model=root/'new.joblib'
            ref=root/'reference.json'; path=root/'batch.parquet'
            x=np.array([[-1.],[0.],[1.],[2.]],dtype=np.float32)
            for dest, y in ((model,[0,0,1,1]),(new_model,[1,1,0,0])):
                clf=BaselineClassifier(n_estimators=5,random_state=1)
                clf.model=RandomForestClassifier(n_estimators=5,random_state=1,n_jobs=1).fit(x,y)
                clf.feature_names=('x',); clf.training_seconds=0.; clf.save(dest)
            ref.write_text(json.dumps(self.ref))
            pq.write_table(pa.table({'id':[0,1,2,3], 'x':pa.array([r.tobytes() for r in x],type=pa.binary(4))}),path,row_group_size=2)
            initial=replace(self.t[0],path=str(path),file_hash=sha(path),model_hash=sha(model),reference_hash=sha(ref),thresholds_hash='t')
            upgraded=replace(initial,batch_id=4,model_hash=sha(new_model),model_path=str(new_model),model_version=1)
            init=(str(model),sha(model),str(ref),sha(ref),'t',('x',))
            with ProcessPoolExecutor(max_workers=1,mp_context=get_context('spawn'),initializer=init_worker,initargs=init) as pool:
                old=pool.submit(map_partition,initial).result(timeout=30)
                new=pool.submit(map_partition,upgraded).result(timeout=30)
                self.assertFalse(np.array_equal(old.probabilities,new.probabilities))
                with self.assertRaisesRegex(ValueError,'stale model version'):
                    pool.submit(map_partition,initial).result(timeout=30)
                bad=replace(upgraded,model_version=2,model_hash='0'*64)
                with self.assertRaisesRegex(ValueError,'model digest mismatch'):
                    pool.submit(map_partition,bad).result(timeout=30)
                again=pool.submit(map_partition,upgraded).result(timeout=30)
                np.testing.assert_array_equal(new.probabilities,again.probabilities)


if __name__ == '__main__': unittest.main()
