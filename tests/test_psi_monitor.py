"""B1 PSI monitor: differential tests against the standalone drift detector (`drift_detection.drift_psi`) on identical
inputs, label isolation, and B0 / B0L untouched when the monitor is disabled."""
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from drift_detection import drift_psi
from pipeline.kernel import frozen, monitor
from pipeline.provenance import REPO
from pipeline.workload import generate
from pipeline.workload.ingest import open_stream
from pipeline.workload.reader import Workload
from pipeline.workload.source import HDF5DaySource
from tests.test_coordinator_cesnet import MODEL, RUN
from tests.test_workload_generator import small_spec, write_fixture

DRIFT = {'alpha': 0.05, 'q_feat': 0.99, 'confidence': 0.8, 'calibration': {'windows': 60, 'seed': 0}}
B1 = {'drift': {'enabled': True, 'mode': 'passive'}}


@unittest.skipUnless(importlib.util.find_spec('tables'), 'PyTables not installed')
class PsiMonitorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        write_fixture(cls.tmp / 'x.h5')
        with HDF5DaySource(cls.tmp / 'x.h5') as src:
            generate.build(small_spec(), src, cls.tmp / 'w')
        cls.w = Workload(cls.tmp / 'w')
        cls.model = frozen.train(cls.tmp / 'w', MODEL, cls.tmp / 'artifacts')
        cls.forest, cls.record = frozen._load_model(cls.model['path'], cls.w)
        cls.names = cls.w.feature_columns('B')
        cls.cal = monitor.calibrate(cls.w, cls.forest, cls.record, DRIFT, cls.tmp / 'artifacts')
        cls.reference, cls.thresholds, _ = monitor.load(cls.cal['path'])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def online(self, name, components=None, workload=None):
        out = self.tmp / name
        out.mkdir()
        record = frozen.online(workload or self.tmp / 'w', self.model['path'], out, RUN, components=components,
                               monitor_dir=self.cal['path'], drift_cfg=DRIFT)
        return out, record

    def test_reference_equals_standalone_proportions(self):
        X, _ = monitor.features_only(self.w, 'TRAIN', self.names,
                                     max_rank=self.w.manifest['roles']['TRAIN']['subroles']['REF']['rows'])
        edges = self.w.schema['binning']['edges']
        for j, n in enumerate(self.names):
            expected = drift_psi._proportions(drift_psi._clean(X[:, j]), np.asarray(edges[n]))
            np.testing.assert_array_equal(self.reference[n]['expected'], expected, err_msg=n)
            self.assertEqual(self.reference[n]['edges'], edges[n])

    def test_thresholds_equal_standalone_calibrate_on_score_window(self):
        X, days = monitor.features_only(self.w, 'CAL', self.names)
        _, score = self.forest.predict_global(pd.DataFrame(X, columns=self.names))
        windows = monitor.null_windows(days, self.w.spec['batches']['flows'], DRIFT['calibration']['windows'],
                                       DRIFT['calibration']['seed'])
        null = [drift_psi.WindowStats(drift_psi.score_window(self.reference, pd.DataFrame(X[w], columns=self.names))
                                      .to_numpy(), 0.0, float((score[w] < DRIFT['confidence']).mean()), np.nan, np.nan,
                                      len(w)) for w in windows]
        standalone = drift_psi.calibrate(self.reference, null, alpha=DRIFT['alpha'], q_feat=DRIFT['q_feat'])
        np.testing.assert_allclose(list(self.thresholds.psi_feat.values()), list(standalone.psi_feat.values()),
                                   rtol=1e-9, atol=1e-12)
        for field in ('psi_m', 'flag_lo', 'flag_hi', 'unc_hi', 'alpha', 'n_boot'):
            self.assertEqual(getattr(self.thresholds, field), getattr(standalone, field), field)
        self.assertEqual((self.thresholds.flag_lo, self.thresholds.flag_hi), (0.0, 0.0))   # neutral flag rate

    def test_online_psi_and_alarms_equal_standalone_detector(self):
        out, record = self.online('b1', B1)
        psi = np.load(out / 'psi.npy')
        events = [json.loads(line) for line in (out / 'events.jsonl').read_text().splitlines()]
        predictions = np.load(out / 'predictions.npy')
        scores = np.load(out / 'max_probability.npy')
        T = np.asarray(list(self.thresholds.psi_feat.values()))
        for batch, event in zip(open_stream(self.w, self.names), events):
            rows = slice(batch.offset, batch.offset + len(batch.row_uid))
            slow = drift_psi.score_window(self.reference, pd.DataFrame(batch.X, columns=self.names)).to_numpy()
            np.testing.assert_allclose(psi[batch.t], slow, rtol=0, atol=1e-12)
            stats = drift_psi.WindowStats(slow, 0.0, float((scores[rows].astype(np.float64) < 0.8).mean()), np.nan,
                                          np.nan, len(slow))
            err = float(np.nanmax(np.abs(psi[batch.t] - slow)))
            if not (err > 0 and np.any(np.abs(slow - T) <= err)):     # skip only where the paths differ at a threshold
                fired = drift_psi.alarms(stats, self.thresholds)
                self.assertEqual(event['signals']['alarm'], bool(fired['any']), batch.t)
                self.assertEqual(event['signals']['psi_k'], int(fired['k']), batch.t)
                self.assertEqual(event['signals']['alarm_uncertain'], bool(fired['uncertain']), batch.t)
        self.assertEqual(record['drift']['alarm_batches'], [e['t'] for e in events if e['signals']['alarm']])
        self.assertEqual(len(record['coordinator']['model_versions']), 1)       # alarms never change the model
        _, b0 = self.online('b0_ref')
        self.assertEqual(record['trace']['prediction_digest'], b0['trace']['prediction_digest'])
        np.testing.assert_array_equal(predictions, np.load(self.tmp / 'b0_ref' / 'predictions.npy'))
        self.assertIsNone(b0['drift'])
        self.assertFalse((self.tmp / 'b0_ref' / 'psi.npy').exists())

    def test_monitoring_never_reads_labels(self):
        # Calibration works on a copy whose sidecars hold no label column, and gives identical thresholds.
        copy = self.tmp / 'no_label_columns'
        shutil.copytree(self.tmp / 'w', copy)
        for path in (copy / 'labels').rglob('*.parquet'):
            source = pq.ParquetFile(path)
            groups = [source.read_row_group(g) for g in range(source.num_row_groups)]   # keep row-group alignment
            path.chmod(0o644)
            keep = [c for c in source.schema_arrow.names if c not in ('APP', 'CATEGORY')]
            with pq.ParquetWriter(path, source.schema_arrow.remove(source.schema_arrow.get_field_index('CATEGORY'))
                                  .remove(source.schema_arrow.get_field_index('APP'))) as writer:
                for table in groups:
                    writer.write_table(table.select(keep))
        w = Workload(copy, verify=False)
        artifacts = self.tmp / 'artifacts_no_labels'
        cal = monitor.calibrate(w, self.forest, self.record, DRIFT, artifacts)
        self.assertEqual(cal['thresholds_sha256'], self.cal['thresholds_sha256'])
        self.assertEqual(cal['reference_sha256'], self.cal['reference_sha256'])
        with self.assertRaises(ValueError):
            monitor.features_only(w, 'TRAIN', self.names, where=('APP', 1))
        # The online B1 phase runs with the label directory removed.
        bare = self.tmp / 'no_labels'
        shutil.copytree(self.tmp / 'w', bare)
        shutil.rmtree(bare / 'labels')
        original = frozen.Workload
        try:
            frozen.Workload = lambda path, verify=True: original(path, verify=False)
            out, record = self.online('b1_no_labels', B1, workload=bare)
        finally:
            frozen.Workload = original
        self.assertEqual(record['drift']['psi_sha256'], self.online('b1_with_labels', B1)[1]['drift']['psi_sha256'])

    def test_disabled_monitor_is_never_imported(self):
        out = self.tmp / 'b0_subprocess'
        out.mkdir()
        code = ('import sys, json; from pipeline.kernel import frozen; '
                f'frozen.online({str(self.tmp / "w")!r}, {self.model["path"]!r}, __import__("pathlib").Path({str(out)!r}), '
                f'{RUN!r}); print(json.dumps("pipeline.kernel.monitor" in sys.modules))')
        result = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip().splitlines()[-1], 'false')

    def test_b1_never_updates_the_model(self):
        psi = monitor.PsiMonitor(self.reference, self.thresholds, self.names, 0.8)
        with self.assertRaises(NotImplementedError):
            psi.model_changed(None)


if __name__ == '__main__':
    unittest.main()


@unittest.skipUnless(importlib.util.find_spec('tables'), 'PyTables not installed')
class B1RunnerTests(unittest.TestCase):
    def test_b0_and_b1_through_the_runner(self):
        import yaml
        from pipeline.bench import record as rec
        from pipeline.bench.registry import expand
        from pipeline.bench.runner import run_matrix
        from tests.test_bench_runner import SPEC
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_fixture(d / 'x.h5')
            (d / 'spec.json').write_text(json.dumps(SPEC))
            base = {'schema_version': 1, 'family': 'component_ablation', 'arm': 'B0',
                    'workload': {'spec': str(d / 'spec.json'), 'source': f"h5:{d / 'x.h5'}"},
                    'model': {'task': 'CATEGORY', 'n_estimators': 3, 'params': {'max_leaf_nodes': 32}},
                    'drift': {'calibration': {'windows': 40, 'seed': 0}},
                    'run': {'warmup_batches': 2}, 'execution': {'executor': 'local', 'python': sys.executable},
                    'artifacts': {'root': str(d / 'artifacts')}}
            (d / 'base.yaml').write_text(yaml.safe_dump(base))
            (d / 'm.yaml').write_text(yaml.safe_dump({'schema_version': 1, 'name': 'b1', 'family': 'component_ablation',
                                                       'base': str(d / 'base.yaml'), 'arms': ['B0', 'B1', 'B1k']}))
            _, cells = expand(d / 'm.yaml', conditions={})
            run_matrix(cells, d / 'results', log=lambda *_: None)
            runs = {c['arm']: json.loads((d / 'results' / c['cell_id'] / 'run.json').read_text()) for c in cells}
            b0, b1, b1k = runs['B0'], runs['B1'], runs['B1k']
            self.assertTrue(b0['status']['verified'] and b1['status']['verified'])
            self.assertEqual(b1k['status']['state'], 'refused')                 # retrieval arm stays refused
            self.assertNotIn('calibrate', b0['status']['phases'])               # no process for a disabled monitor
            self.assertIn('calibrate', b1['status']['phases'])
            self.assertTrue(rec.is_missing(b0['adaptation']['drift_alarms']))
            self.assertIsInstance(b1['adaptation']['drift_alarms'], int)
            self.assertIn('holdout_null_check', b1['offline']['monitor_calibration'])
            self.assertIn('by_day', b1['adaptation']['drift_evaluation'])
            self.assertEqual(b0['correctness']['trace']['prediction_digest'], b1['correctness']['trace']['prediction_digest'])
