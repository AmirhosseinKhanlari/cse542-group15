"""Experiment framework: registry rules, matrix expansion, end-to-end runs on a small deterministic fixture, resume,
retry, refusals, explicit missing metrics and aggregation. Correctness only: no timing is asserted."""
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import yaml

from pipeline.bench import record as rec
from pipeline.bench.aggregate import aggregate
from pipeline.bench.measure import PhaseMeter
from pipeline.bench.registry import ConfigError, expand, registry, resolve
from pipeline.bench.runner import cell_status, run_cell, run_matrix
from tests.test_workload_generator import write_fixture

SPEC = {'name': 'bench-fixture', 'roles': {
    'TRAIN': {'days': ['D20211004', 'D20211005', 'D20211006', 'D20211009'], 'cap': 1000},
    'CAL': {'days': ['D20211007', 'D20211010']}, 'HOLD': {'days': ['D20211008']},
    'STREAM': {'days': ['D20211011', 'D20211012', 'D20211013', 'D20211014', 'D20211015', 'D20211016', 'D20211017'],
               'cap': 1500}},
    'edges': {'rows': 400}, 'reference': {'rows': 400}, 'batches': {'flows': 50},
    'labels': {'per_batch': 5, 'delay_batches': 2}, 'chunk_rows': 97, 'bucket_rows': 200}


class RegistryTests(unittest.TestCase):
    def base(self, **kw):
        cfg = {'family': 'frozen_baseline', 'arm': 'B0', 'workload': {'path': '/nonexistent'}}
        cfg.update(kw)
        return cfg

    def test_rules(self):
        reg = registry()
        cell = resolve(self.base(), reg, {})
        self.assertTrue(cell['disposition']['runnable'])
        self.assertEqual(cell['cell_id'], resolve(self.base(), reg, {})['cell_id'])      # deterministic
        self.assertNotEqual(cell['cell_id'], resolve(self.base(run={'repeat': 1}), reg, {})['cell_id'])
        for bad in (self.base(components={'drift': {'enabled': True}}),                    # arm is authoritative
                    self.base(arm='B4'),                                                   # arm not in family
                    self.base(execution={'memory_budget_mib': 64}),                        # needs container
                    self.base(workload={'path': None, 'spec': 'x.yaml'})):                 # spec without source
            with self.assertRaises(ConfigError):
                resolve(bad, reg, {})
        planned = resolve({'family': 'retrieval_backend', 'arm': 'R2', 'workload': {'path': '/x'}}, reg, {})
        self.assertFalse(planned['disposition']['runnable'])                              # planned arm (M6)
        conditional = resolve({'family': 'retrieval_integration', 'arm': 'B5', 'workload': {'path': '/x'}}, reg, {})
        self.assertTrue(any('retrieval_calibration' in r for r in conditional['disposition']['reasons']))
        aws = resolve(self.base(execution={'executor': 'aws'}), reg, {})
        self.assertFalse(aws['disposition']['runnable'])

    def test_axes_must_suit_the_family(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / 'base.yaml'
            base.write_text(yaml.safe_dump(self.base()))
            matrix = Path(d) / 'm.yaml'
            matrix.write_text(yaml.safe_dump({'schema_version': 1, 'name': 'm', 'family': 'drift_scenario',
                                              'base': str(base), 'axes': {'execution.memory_budget_mib': [64]}}))
            with self.assertRaises(ConfigError):
                expand(matrix, conditions={})


@unittest.skipUnless(importlib.util.find_spec('tables'), 'PyTables not installed')
class EndToEndRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        write_fixture(cls.tmp / 'x.h5')
        (cls.tmp / 'spec.json').write_text(json.dumps(SPEC))
        cls.base = {'schema_version': 1, 'family': 'frozen_baseline', 'arm': 'B0',
                    'workload': {'spec': str(cls.tmp / 'spec.json'), 'source': f"h5:{cls.tmp / 'x.h5'}"},
                    'model': {'task': 'CATEGORY', 'n_estimators': 3, 'params': {'max_leaf_nodes': 32}},
                    'run': {'warmup_batches': 2}, 'execution': {'executor': 'local', 'python': sys.executable},
                    'artifacts': {'root': str(cls.tmp / 'artifacts')}}
        (cls.tmp / 'base.yaml').write_text(yaml.safe_dump(cls.base))
        (cls.tmp / 'matrix.yaml').write_text(yaml.safe_dump({
            'schema_version': 1, 'name': 'fixture', 'family': 'frozen_baseline', 'base': str(cls.tmp / 'base.yaml'),
            'axes': {'run.repeat': [0, 1], 'model.max_model_bytes': [None, 1000]}}))
        cls.results = cls.tmp / 'results'
        _, cls.cells = expand(cls.tmp / 'matrix.yaml', conditions={})
        cls.summary = run_matrix(cls.cells, cls.results, log=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def runs(self):
        return {c['cell_id']: json.loads((self.results / c['cell_id'] / 'run.json').read_text()) for c in self.cells}

    def test_complete_cells_are_verified_and_reproducible(self):
        runs = self.runs()
        complete = [r for r in runs.values() if r['status']['state'] == 'complete']
        self.assertEqual(len(complete), 2)
        for r in complete:
            self.assertEqual(rec.validate(r), [])
            self.assertTrue(r['status']['verified'], r['correctness'])
            self.assertTrue(all(r['correctness']['checks'].values()))
            for key in ('git', 'config_sha256', 'seeds', 'workload', 'model', 'host', 'software', 'executor'):
                self.assertIsNotNone(r['reproducibility'][key], key)
            self.assertIsInstance(r['quality']['evaluation_only']['accuracy'], float)
            self.assertIsInstance(r['online']['throughput_flows_per_second'], float)
            self.assertTrue(rec.is_missing(r['memory']['retrieval']))           # explicit, never zero
            self.assertTrue(rec.is_missing(r['adaptation']['drift_alarms']))
            self.assertTrue(rec.is_missing(r['cost']['usd_total']))
            self.assertEqual(r['adaptation']['labels_consumed'], 0)
            self.assertTrue(rec.is_missing(r['online']['latency_ms']['p99']))  # < 1000 steady-state batches
        # Repeats consume the same workload and the same model artifact, and give identical predictions.
        self.assertEqual(len({r['reproducibility']['workload']['content_id'] for r in complete}), 1)
        self.assertEqual(len({r['reproducibility']['model']['sha256'] for r in complete}), 1)
        self.assertEqual(len({r['correctness']['trace']['prediction_digest'] for r in complete}), 1)
        self.assertEqual(sorted(r['offline']['model_train']['reused'] for r in complete), [False, True])

    def test_budget_refusal_is_recorded_not_dropped(self):
        refused = [r for r in self.runs().values() if r['status']['state'] == 'refused']
        self.assertEqual(len(refused), 2)
        self.assertIn('ModelBudgetError', refused[0]['status']['error'])
        self.assertFalse(refused[0]['status']['verified'])

    def test_resume_skips_and_retry_keeps_old_attempts(self):
        again = run_matrix(self.cells, self.results, log=lambda *_: None)
        self.assertTrue(all(outcome.startswith('skip') for _, outcome in again))
        target = next(c for c in self.cells if cell_status(self.results / c['cell_id'], c) == 'refused')
        run_matrix([target], self.results, retry_failed=True, log=lambda *_: None)
        self.assertTrue((self.results / f"{target['cell_id']}.attempt-1" / 'run.json').exists())
        planned = resolve({'family': 'retrieval_backend', 'arm': 'R2', 'workload': {'path': '/x'}}, conditions={})
        planned['matrix'], planned['axes'] = 'fixture', {'arm': 'R2'}
        record = run_cell(planned, self.results)
        self.assertEqual(record['status']['state'], 'refused')

    def test_aggregation_keeps_missing_markers_and_reports_failures(self):
        out = self.tmp / 'agg'
        summary = aggregate([self.results], out)
        self.assertGreaterEqual(summary['complete_verified'], 2)
        self.assertIn('NA:not_applicable', (out / 'runs.csv').read_text())
        failures = (out / 'failures.md').read_text()
        self.assertIn('refused', failures)
        report = (out / 'report.md').read_text()
        self.assertIn('trace consistent', report)
        data = json.loads((out / 'aggregate.json').read_text())
        self.assertTrue(any(g['trace_consistent'] is True for g in data['summary_by_configuration']))


class PathMapTests(unittest.TestCase):
    def test_remap_prefixes_schemes_and_round_trip(self):
        from pipeline.bench.phases import remap
        pairs = [('/host/repo', '/repo'), ('/host/repo/results', '/mnt/m1'), ('/data/raw', '/mnt/m0')]
        cell = {'a': '/host/repo/results/x', 'b': 'h5:/data/raw/f.h5', 'c': ['/host/repo/cfg.yaml', 'plain'],
                'd': '/host/repository'}
        inner = remap(cell, pairs)
        self.assertEqual(inner, {'a': '/mnt/m1/x', 'b': 'h5:/mnt/m0/f.h5', 'c': ['/repo/cfg.yaml', 'plain'],
                                 'd': '/host/repository'})
        self.assertEqual(remap(inner, [(b, a) for a, b in pairs]), cell)


class PhaseMeterTests(unittest.TestCase):
    def test_child_memory_is_included(self):
        code = 'import time; b = bytearray(64 * 2**20); b[::4096] = b"x" * len(b[::4096]); time.sleep(1.0)'
        with PhaseMeter('child', interval=0.05) as m:
            proc = subprocess.Popen([sys.executable, '-c', code])
            time.sleep(0.8)
            proc.wait()
        self.assertGreater(m.record['rss']['sampled_peak_bytes'] - m.record['rss']['baseline_bytes'], 48 * 2**20)
        self.assertGreater(m.record['rss']['ru_maxrss_children_bytes'], 48 * 2**20)


if __name__ == '__main__':
    unittest.main()
