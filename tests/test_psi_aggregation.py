"""M5 mergeable PSI aggregation (pipeline/kernel/aggregation.py): equality with the sequential B1 monitor for every
row source and executor, merged sufficient statistics, reuse of spark/psi_dev.py (worker, reducer, store format),
model-version stamping, retraining arms unchanged, registry and runner."""
import argparse
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from drift_detection import drift_psi
from pipeline.kernel import aggregation, frozen, monitor
from pipeline.workload import generate
from pipeline.workload.ingest import open_stream
from pipeline.workload.reader import Workload
from pipeline.workload.source import HDF5DaySource
from tests.test_coordinator_cesnet import MODEL, RUN
from tests.test_retraining import B3, DRIFT, GATE, LABELS, RETRAIN
from tests.test_workload_generator import small_spec, write_fixture


def clear_spark_event_log_properties():
    """Remove the event-log settings a finished Spark session leaves in the (still running) py4j JVM."""
    from pyspark import SparkContext
    if SparkContext._jvm is not None:
        for key in ('spark.eventLog.enabled', 'spark.eventLog.dir'):
            SparkContext._jvm.java.lang.System.clearProperty(key)

B1 = {'drift': {'enabled': True, 'mode': 'passive'}}
B1M = {'drift': {'enabled': True, 'mode': 'passive', 'aggregation': 'mergeable'}}


def agg(**kw):
    return {'mode': 'sequential', 'executor': 'process', 'workers': 2, 'source': 'memory', 'partitions': 3, **kw}


@unittest.skipUnless(importlib.util.find_spec('tables'), 'PyTables not installed')
class MergeablePsiTests(unittest.TestCase):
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
        cls.prepared = {s: aggregation.prepare(cls.w, cls.names, cls.cal['path'], agg(source=s), cls.tmp / 'artifacts')
                        for s in ('store', 'bins')}
        cls.b1_dir, cls.b1 = cls.online('b1', B1)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    @classmethod
    def online(cls, name, components, cfg=None, retraining=None, gate=None):
        out = cls.tmp / name
        out.mkdir()
        source = (cfg or {}).get('source')
        record = frozen.online(cls.tmp / 'w', cls.model['path'], out, RUN, components=components, labels_cfg=LABELS,
                               monitor_dir=cls.cal['path'], drift_cfg=DRIFT,
                               retraining_cfg={**RETRAIN, **(retraining or {})},
                               validation_cfg={'criteria': {**GATE, **(gate or {})}}, aggregation_cfg=cfg,
                               prepared_dir=cls.prepared[source]['path'] if source in cls.prepared else None)
        return out, record

    def assert_same_as_b1(self, out, record):
        self.assertEqual((out / 'psi.npy').read_bytes(), (self.b1_dir / 'psi.npy').read_bytes())
        self.assertEqual((out / 'drift_events.jsonl').read_bytes(), (self.b1_dir / 'drift_events.jsonl').read_bytes())
        signals = lambda d: [json.loads(x)['signals'] for x in (d / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(signals(out), signals(self.b1_dir))
        self.assertEqual(record['trace']['prediction_digest'], self.b1['trace']['prediction_digest'])

    # ------------------------------------------------------------------ equality with sequential B1

    def test_every_source_and_executor_equals_sequential_b1(self):
        for source in ('memory', 'store', 'bins'):
            for executor, workers in (('inline', 1), ('process', 1), ('process', 2)):
                with self.subTest(source=source, executor=executor, workers=workers):
                    out, record = self.online(f'b1m-{source}-{executor}-{workers}', B1M,
                                              agg(source=source, executor=executor, workers=workers))
                    self.assert_same_as_b1(out, record)
                    a = record['drift']['aggregation']
                    self.assertEqual((a['mode'], a['source'], a['workers']),
                                     ('mergeable', source, workers if executor == 'process' else 0))
        self.assertEqual(self.b1['drift']['aggregation']['mode'], 'sequential')

    def test_merged_counts_equal_direct_counts_of_the_whole_batch(self):
        ref_bytes = (Path(self.cal['path']) / 'reference.json').read_bytes()
        engine = aggregation.MergeableEngine(agg(executor='inline', partitions=4), self.names, ref_bytes,
                                             self.thresholds)
        for batch in open_stream(self.w, self.names):
            from pipeline.kernel.contracts import Batch
            b = Batch(batch.t, batch.day, np.arange(batch.offset, batch.offset + len(batch.row_uid)), batch.row_uid,
                      batch.X)
            window = engine.counts(b, 0, self.thresholds)
            B = drift_psi.bin_indices(self.reference, pd.DataFrame(batch.X, columns=self.names))
            for j, counts in enumerate(window['counts']):
                col = B[:, j]
                np.testing.assert_array_equal(counts, np.bincount(col[col >= 0], minlength=len(counts)))
            np.testing.assert_array_equal(window['psi'], drift_psi.psi_from_bins(self.reference, B))
        engine.close()

    def test_partition_psi_is_never_averaged(self):
        """Guard: the mean of partition PSI differs from the merged PSI, which equals the sequential PSI."""
        batch = next(iter(open_stream(self.w, self.names)))
        halves = np.array_split(batch.X, 2)
        part_psi = [drift_psi.psi_from_bins(self.reference, drift_psi.bin_indices(
            self.reference, pd.DataFrame(h, columns=self.names))) for h in halves]
        merged = drift_psi.psi_from_bins(self.reference, drift_psi.bin_indices(
            self.reference, pd.DataFrame(batch.X, columns=self.names)))
        self.assertFalse(np.allclose(np.nanmean(part_psi, axis=0), merged, equal_nan=True))
        self.assertTrue(np.array_equal(np.load(self.b1_dir / 'psi.npy')[0], merged, equal_nan=True))

    # ------------------------------------------------------------------ reuse of spark/psi_dev.py (B1d preparation)

    def test_exported_store_runs_unchanged_through_psi_dev(self):
        dev = aggregation.psi_dev()
        store = Path(self.prepared['store']['path'])
        report = self.tmp / 'validate.json'
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            dev.validate(argparse.Namespace(store=str(store), reference=str(store / 'reference.json'),
                                            thresholds=str(Path(self.cal['path']) / 'thresholds.json'), trace=None,
                                            expect_manifest=None, strict_hashes=False, no_allowlist=True,
                                            out=str(report)))
        self.assertEqual(json.loads(report.read_text())['rows'], int(self.w.schedule[:, 3].sum()))
        manifest = json.loads((store / 'manifest.json').read_text())
        ref_bytes = (store / 'reference.json').read_bytes()
        thr_bytes = (Path(self.cal['path']) / 'thresholds.json').read_bytes()
        hashes = (dev.sha_bytes(json.dumps(manifest['schema']).encode()), dev.sha_bytes(ref_bytes), dev.sha_bytes(thr_bytes))
        plan = dev.make_tasks(manifest, 'check', 1, *hashes)
        windows, _ = dev.run_sequential(plan, str(store), 'local', ref_bytes, self.thresholds, hashes[2],
                                        manifest['schema'])
        psi = np.load(self.b1_dir / 'psi.npy')
        events = [json.loads(x) for x in (self.b1_dir / 'events.jsonl').read_text().splitlines()]
        for w, row, e in zip(windows, psi, events):
            self.assertTrue(np.array_equal(w['psi'], row, equal_nan=True))
            self.assertEqual(w['psi_alarm'], e['signals']['alarm_psi'])
            self.assertEqual(w['k'], e['signals']['psi_k'])

    def test_results_for_another_model_version_are_rejected(self):
        dev = aggregation.psi_dev()
        ref_bytes = (Path(self.cal['path']) / 'reference.json').read_bytes()
        engine = aggregation.MergeableEngine(agg(executor='inline'), self.names, ref_bytes, self.thresholds)
        from pipeline.kernel.contracts import Batch
        s = next(iter(open_stream(self.w, self.names)))
        b = Batch(s.t, s.day, np.arange(s.offset, s.offset + len(s.row_uid)), s.row_uid, s.X)
        old, new = engine.tasks(b, 0), engine.tasks(b, 1)
        self.assertTrue(all(t.run_id.endswith('/v0') for t in old) and all(t.run_id.endswith('/v1') for t in new))
        stale = [aggregation.count_memory(t, b.X[t.offset:t.offset + t.rows], np.asarray(b.row_uid[t.offset:t.offset + t.rows], np.int64))
                 for t in old]
        with self.assertRaises(ValueError):
            dev.reduce_window(new, stale, json.loads(ref_bytes), self.thresholds)
        engine.close()

    # ------------------------------------------------------------------ B1d: Spark local mode

    @unittest.skipUnless(importlib.util.find_spec('pyspark') and shutil.which('java'), 'pyspark and Java needed')
    def test_spark_local_mode_equals_sequential_b1(self):
        # Spark copies the session conf into JVM system properties, and the py4j JVM outlives spark.stop(): without
        # this cleanup every later SparkSession in this test process inherits spark.eventLog.dir pointing into this
        # test's deleted temp directory (test_psi_dev / test_spark_psi then fail when run after this module). AWS jobs
        # are one process each, so this is test isolation only.
        self.addCleanup(clear_spark_event_log_properties)
        b1d = {'drift': {'enabled': True, 'mode': 'passive', 'aggregation': 'distributed'}}
        out, record = self.online('b1d-local', b1d, agg(mode='sequential', executor='spark', source='store',
                                                         spark={'topology': 'local', 'cores': 2}))
        self.assert_same_as_b1(out, record)
        a = record['drift']['aggregation']
        self.assertEqual((a['mode'], a['executor'], a['spark']['topology']), ('distributed', 'spark', 'local'))
        self.assertGreater(a['startup_seconds'], 0)
        self.assertIsNotNone(a['spark']['teardown_seconds'])
        self.assertIn('stage_totals', a['spark']['metrics'])
        self.assertTrue(any((out / 'spark-events').iterdir()))         # Spark event log kept with the run
        self.assertEqual(a['spark']['resolved_conf']['spark.master'], 'local[2]')

    # ------------------------------------------------------------------ retraining arms

    def test_retraining_arm_with_mergeable_aggregation_equals_sequential(self):
        _, seq = self.online('b3-seq', B3)
        _, par = self.online('b3-par', B3, agg(mode='mergeable', source='memory', workers=2))
        strip = lambda log: [{k: e.get(k) for k in ('after_batch', 'action', 'training_rows', 'deployed',
                                                     'model_version_after')} for e in log]
        self.assertEqual(strip(seq['coordinator']['updates']), strip(par['coordinator']['updates']))
        self.assertTrue(any(e.get('deployed') for e in par['coordinator']['updates']))
        self.assertEqual(seq['trace']['prediction_digest'], par['trace']['prediction_digest'])
        self.assertEqual(seq['drift']['psi_sha256'], par['drift']['psi_sha256'])
        self.assertEqual([r['unc_hi'] for r in seq['adaptation']['recalibrations']],
                         [r['unc_hi'] for r in par['adaptation']['recalibrations']])


class AggregationRegistryTests(unittest.TestCase):
    def test_modes_and_identity(self):
        from pipeline.bench.registry import ConfigError, registry, resolve
        reg = registry()
        base = {'family': 'psi_aggregation', 'workload': {'path': '/x'}}
        b1 = resolve({**base, 'arm': 'B1'}, reg, {})
        b1_workers = resolve({**base, 'arm': 'B1', 'psi_aggregation': {'workers': 4}}, reg, {})
        self.assertEqual(b1['cell_id'], b1_workers['cell_id'])          # sequential: settings are not identity
        m1, m4 = (resolve({**base, 'arm': 'B1m', 'psi_aggregation': {'workers': w}}, reg, {}) for w in (1, 4))
        self.assertTrue(m1['disposition']['runnable'])
        self.assertNotEqual(m1['cell_id'], m4['cell_id'])
        self.assertEqual(m1['psi_aggregation_mode'], 'mergeable')
        with self.assertRaises(ConfigError):                               # B1d needs Spark over the store
            resolve({**base, 'arm': 'B1d'}, reg, {})
        local = resolve({**base, 'arm': 'B1d', 'psi_aggregation': {'executor': 'spark', 'source': 'store',
                                                                   'spark': {'topology': 'local', 'cores': 2}}}, reg, {})
        cluster = resolve({**base, 'arm': 'B1d', 'psi_aggregation': {
            'executor': 'spark', 'source': 'store', 'spark': {'topology': 'standalone', 'workers': 3}}}, reg, {})
        self.assertTrue(local['disposition']['runnable'] and cluster['disposition']['runnable'])
        self.assertNotEqual(local['cell_id'], cluster['cell_id'])
        with self.assertRaises(ConfigError):                               # arm and setting disagree
            resolve({**base, 'arm': 'B1m', 'psi_aggregation': {'mode': 'distributed'}}, reg, {})
        with self.assertRaises(ConfigError):                               # no monitor to aggregate
            resolve({**base, 'arm': 'B0', 'psi_aggregation': {'mode': 'mergeable'}}, reg, {})


@unittest.skipUnless(importlib.util.find_spec('tables'), 'PyTables not installed')
class AggregationRunnerTests(unittest.TestCase):
    def test_b1_and_b1m_through_the_runner(self):
        import sys
        import yaml
        from pipeline.bench.registry import expand
        from pipeline.bench.runner import run_matrix
        from tests.test_bench_runner import SPEC
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_fixture(d / 'x.h5')
            (d / 'spec.json').write_text(json.dumps(SPEC))
            base = {'schema_version': 1, 'family': 'psi_aggregation', 'arm': 'B1',
                    'workload': {'spec': str(d / 'spec.json'), 'source': f"h5:{d / 'x.h5'}"},
                    'model': {'task': 'CATEGORY', 'n_estimators': 3, 'params': {'max_leaf_nodes': 32}},
                    'drift': {'calibration': {'windows': 40, 'seed': 0}},
                    'psi_aggregation': {'source': 'store', 'workers': 2},
                    'run': {'warmup_batches': 2}, 'execution': {'executor': 'local', 'python': sys.executable},
                    'artifacts': {'root': str(d / 'artifacts')}}
            (d / 'base.yaml').write_text(yaml.safe_dump(base))
            (d / 'm.yaml').write_text(yaml.safe_dump({'schema_version': 1, 'name': 'agg', 'family': 'psi_aggregation',
                                                       'base': str(d / 'base.yaml'), 'arms': ['B1', 'B1m']}))
            _, cells = expand(d / 'm.yaml', conditions={})
            run_matrix(cells, d / 'results', log=lambda *_: None)
            runs = {c['arm']: (d / 'results' / c['cell_id']) for c in cells}
            rec = {k: json.loads((v / 'run.json').read_text()) for k, v in runs.items()}
            self.assertTrue(rec['B1']['status']['verified'] and rec['B1m']['status']['verified'])
            self.assertIn('prepare', rec['B1m']['status']['phases'])
            self.assertNotIn('prepare', rec['B1']['status']['phases'])
            self.assertEqual((runs['B1'] / 'psi.npy').read_bytes(), (runs['B1m'] / 'psi.npy').read_bytes())
            self.assertEqual(rec['B1m']['offline']['psi_preparation']['source'], 'store')


if __name__ == '__main__':
    unittest.main()
