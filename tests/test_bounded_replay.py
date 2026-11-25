"""Equivalence checks on synthetic flows; no real or reserved captures are read."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from drift_detection import drift_psi as psi
from experiments.bounded_replay import Monitor, disk_loop, event, memory_loop, merged_psi
from pipeline.mixed_windows import WindowSettings
from pipeline.update_strategies import build_plan
from pipeline.validation_gate import GatedRetrain
try:
    from test_validation_gate import LOOSE, PHASES, group
except ImportError:
    from tests.test_validation_gate import LOOSE, PHASES, group


class BoundedReplayTest(unittest.TestCase):
    def test_merged_psi_edges_missing_smoothing_and_alarms(self):
        ref = {'x': {'edges': [0., 1.], 'expected': [.25, .5, .25]},
               'y': {'edges': [2.], 'expected': [.5, .5]},
               'empty': {'edges': [0.], 'expected': [.5, .5]}}
        x = pd.DataFrame({'x': [-1., 0., 1., 2., np.nan, np.inf],
                          'y': [np.nan, 2., 3., -1., np.inf, 2.], 'empty': [np.nan]*6})
        sequential = psi.score_window(ref, x).to_numpy()
        reduced = merged_psi(ref, [x.iloc[:2], x.iloc[2:4], x.iloc[4:]])
        np.testing.assert_allclose(reduced, sequential, rtol=0, atol=0, equal_nan=True)
        thresholds = psi.Thresholds(psi_feat={k: .3 for k in ref}, psi_m=1,
                                    flag_lo=.1, flag_hi=.9, unc_hi=.8, alpha=.05, n_boot=1)
        self.assertEqual(psi.alarms(psi.WindowStats(sequential,.2,.1,0.,0.,6),thresholds),
                         psi.alarms(psi.WindowStats(reduced,.2,.1,0.,0.,6),thresholds))
        # Empty bins must be smoothed only after summing, not per partition.
        self.assertTrue(np.isfinite(reduced[:2]).all())
        self.assertTrue(np.isnan(reduced[2]))

    def test_accepted_gated_update_preserves_event_stream(self):
        rng = np.random.default_rng(0)
        data = group(rng, [(40,60,0.,0,'Benign','Old'), (20,60,3.,1,'Alpha',''),
                           (24,60,-3.,1,'Zeta','')])
        train = group(rng, [(30,60,0.,0,'Benign','Old'), (10,60,3.,1,'Alpha','')])
        settings = WindowSettings(size=200,piece_flows=20,share_min=.2,share_max=.3,
                                  decision_threshold=.5,confidence=.8)
        plan = build_plan(data,settings,PHASES,unseen_families=['Zeta'],shifted_benign_sets=[],
                          labels_per_batch=80,delay=1,seed=1)
        model = RandomForestClassifier(n_estimators=10,max_depth=6,random_state=0).fit(train.X,train.y)
        names = ['a','b','c']; frame = pd.DataFrame(train.X,columns=names)
        ref = psi.fit_reference(frame,names)
        thresholds = psi.Thresholds(psi_feat={k: .1 for k in ref},psi_m=1,
                                    flag_lo=.1,flag_hi=.9,unc_hi=.8,alpha=.05,n_boot=1)
        ma = Monitor(ref,thresholds,lambda ids:pd.DataFrame(data.X[ids],columns=names),False)
        mb = Monitor(ref,thresholds,lambda X:pd.DataFrame(X,columns=names),True)
        memory, disk = [], []
        def collect(target):
            return lambda *a: target.append(event(*a))
        memory_loop(plan,data,GatedRetrain(model,LOOSE,validation_fraction=.4,n_jobs=1),train,ma,
                    interval=3,threshold=.5,emit=collect(memory))
        def blocks():
            for t,ids in enumerate(plan.batches):
                rank = np.full(len(ids),-1)
                pos = {int(i):j for j,i in enumerate(ids)}
                for r,i in enumerate(plan.labelled[t]): rank[pos[int(i)]]=r
                yield ids,data.X[ids],data.y[ids],data.identity[ids],rank,plan.phases[t]
        with tempfile.TemporaryDirectory() as tmp, sqlite3.connect(Path(tmp)/'labels.db') as db:
            disk_loop(blocks(),len(plan.batches),plan.delay,GatedRetrain(model,LOOSE,validation_fraction=.4,n_jobs=1),
                      train,mb.check,interval=3,threshold=.5,db=db,emit=collect(disk))
        self.assertEqual(memory,disk)
        self.assertTrue(any(e['update'] and e['update'].get('changed') for e in disk))
        self.assertTrue(any(e['version']>0 for e in disk))


if __name__ == '__main__':
    unittest.main()
