"""Final measurement contract (configs/bench/metrics.yaml) and final configurations (configs/bench/final/):
every L1 metric of the contract exists in a complete run record (or is an explicit missing marker), instrumentation
levels never change workload semantics, event offsets and flow counts reconcile (also for a failed run), the offline
derivation computes its quantities from the artifacts, and every final matrix validates."""
import glob
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from pipeline.bench import record as rec
from pipeline.provenance import REPO

CONTRACT = yaml.safe_load((REPO / 'configs/bench/metrics.yaml').read_text())


def lookup(run, dotted):
    value = run
    for part in dotted.split('.'):
        if rec.is_missing(value):
            return value
        if not isinstance(value, dict) or part not in value:
            raise KeyError(dotted)
        value = value[part]
    return value


@unittest.skipUnless(importlib.util.find_spec('tables'), 'PyTables not installed')
class MeasurementContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pipeline.bench.registry import expand
        from pipeline.bench.runner import run_matrix
        from tests.test_bench_runner import SPEC
        from tests.test_workload_generator import write_fixture
        cls.tmp = Path(tempfile.mkdtemp())
        d = cls.tmp
        write_fixture(d / 'x.h5')
        (d / 'spec.json').write_text(json.dumps(SPEC))
        base = {'schema_version': 1, 'family': 'component_ablation', 'arm': 'B0',
                'workload': {'spec': str(d / 'spec.json'), 'source': f"h5:{d / 'x.h5'}"},
                'model': {'task': 'CATEGORY', 'n_estimators': 3, 'params': {'max_leaf_nodes': 32}},
                'drift': {'calibration': {'windows': 40, 'seed': 0}},
                'run': {'warmup_batches': 2}, 'execution': {'executor': 'local', 'python': sys.executable},
                'artifacts': {'root': str(d / 'artifacts')}}
        (d / 'base.yaml').write_text(yaml.safe_dump(base))
        (d / 'm.yaml').write_text(yaml.safe_dump({'schema_version': 1, 'name': 'contract', 'family': 'component_ablation',
                                                   'base': str(d / 'base.yaml'), 'arms': ['B0', 'B1'],
                                                   'axes': {'run.instrumentation': ['L0', 'L1']}}))
        _, cls.cells = expand(d / 'm.yaml', conditions={})
        run_matrix(cls.cells, d / 'results', log=lambda *_: None)
        cls.runs = {(c['arm'], c['run']['instrumentation']): (d / 'results' / c['cell_id'],
                    json.loads((d / 'results' / c['cell_id'] / 'run.json').read_text())) for c in cls.cells}

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp)

    def test_every_l1_metric_for_all_cells_exists_or_is_marked(self):
        for (arm, level), (cell_dir, run) in self.runs.items():
            self.assertTrue(run['status']['verified'], (arm, level))
            for m in CONTRACT['metrics']:
                if m['applies_to'] != 'all' or m['level'] == 'L2' or (m['level'] == 'L1' and level == 'L0'):
                    continue
                with self.subTest(arm=arm, level=level, metric=m.get('path') or m.get('file')):
                    if 'path' in m:
                        lookup(run, m['path'])                         # raises if absent
                    else:
                        self.assertTrue((cell_dir / m['file']).exists())

    def test_levels_never_change_semantics(self):
        for arm in ('B0', 'B1'):
            l0, l1 = self.runs[(arm, 'L0')][1], self.runs[(arm, 'L1')][1]
            self.assertEqual(l0['correctness']['trace']['prediction_digest'], l1['correctness']['trace']['prediction_digest'])
            self.assertEqual(l0['online']['instrumentation']['level'], 'L0')
            self.assertIsNone(json.loads((self.runs[(arm, 'L0')][0] / 'events.jsonl').read_text().splitlines()[0])
                              .get('memory'))                         # L0: no per-batch /proc reads
        b1 = [self.runs[('B1', lv)][0] for lv in ('L0', 'L1')]
        self.assertEqual((b1[0] / 'psi.npy').read_bytes(), (b1[1] / 'psi.npy').read_bytes())

    def test_offsets_flows_and_per_batch_records_reconcile(self):
        cell_dir, run = self.runs[('B1', 'L1')]
        events = [json.loads(x) for x in (cell_dir / 'events.jsonl').read_text().splitlines()]
        self.assertTrue(all(e['end_s'] >= e['start_s'] for e in events))
        self.assertTrue(all(b['start_s'] >= a['end_s'] - 1e-9 for a, b in zip(events, events[1:])))
        flows = run['flows']
        self.assertEqual(flows['scheduled'], flows['processed'] + flows['unfinished'])
        self.assertEqual(flows['processed'], sum(e['rows'] for e in events))
        b = np.load(cell_dir / 'evaluation_batches.npz')
        self.assertEqual(int(b['rows'].sum()), flows['processed'])
        q = run['quality']['evaluation_only']
        self.assertAlmostEqual(b['evaluation_correct'].sum() / b['evaluation_rows'].sum(), q['accuracy'], places=12)
        confusion = np.load(cell_dir / 'confusion_evaluation_only.npy')
        self.assertEqual(int(confusion.sum()), q['rows'])

    def test_failed_online_phase_keeps_partial_flow_counts(self):
        from pipeline.bench.runner import _flows
        cell_dir, run = self.runs[('B0', 'L1')]
        from pipeline.workload import manifest as mf
        workload_dir = Path(run['reproducibility']['workload'].get('path') or '') if False else None
        manifest = {'stream': {'rows': run['flows']['scheduled']}}
        events = [json.loads(x) for x in (cell_dir / 'events.jsonl').read_text().splitlines()]
        partial = self.tmp / 'partial'
        partial.mkdir()
        (partial / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events[:3]))
        cell = {'run': {'max_batches': None}}
        out = _flows(cell, manifest, None, workload_dir, {'online': {'work_dir': str(partial)}})
        self.assertEqual(out['processed'], sum(e['rows'] for e in events[:3]))
        self.assertEqual(out['unfinished'], run['flows']['scheduled'] - out['processed'])
        _ = mf

    def test_offline_derivation_from_artifacts(self):
        import subprocess
        out = self.tmp / 'derived'
        res = subprocess.run([sys.executable, '-m', 'experiments.derive_metrics', '--roots', str(self.tmp / 'results'),
                              '--baseline', 'B0', '--out', str(out), '--artifacts', str(self.tmp / 'artifacts')],
                             cwd=REPO, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr[-2000:])
        derived = json.loads((out / 'derived.json').read_text())
        self.assertEqual(len(derived), 4)
        for c in derived:
            for key in ('throughput_flows_per_s', 'latency_ms_p95', 'accuracy_evaluation_only',
                        'accuracy_ci95_batch_bootstrap', 'macro_f1_evaluation_only'):
                self.assertIn(key, c, (c['cell'], key))
            self.assertTrue(c['flows_reconcile'])


class FinalConfigurationTests(unittest.TestCase):
    def test_every_final_matrix_validates_and_inventory_is_consistent(self):
        from pipeline.bench.registry import expand
        files = sorted(glob.glob(str(REPO / 'configs/bench/final/e*.yaml')))
        self.assertGreaterEqual(len(files), 15)
        from pipeline.bench.registry import PREREGISTRATION, load_yaml
        frozen = load_yaml(PREREGISTRATION).get('status') == 'frozen'
        ids = []
        for path in files:
            _, cells = expand(path, conditions={})
            self.assertTrue(cells, path)
            for c in cells:
                self.assertEqual(c['execution']['executor'], 'local', path)       # the AWS scheduler contract
                self.assertEqual(c['purpose'], 'final', path)
                if c['components']['retraining']['enabled']:      # refused exactly while the register is draft
                    self.assertEqual(c['disposition']['runnable'], frozen, (path, c['cell_id']))
            ids += [c['cell_id'] for c in cells]
        inventory = json.loads((REPO / 'configs/bench/final/inventory.json').read_text())
        self.assertEqual(sorted(ids), sorted(c['cell_id'] for c in inventory['cells']))


if __name__ == '__main__':
    unittest.main()
