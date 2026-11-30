"""The pipeline.bench CLI contract the scheduler relies on (docs/developer/aws-scheduler.md#pipeline-contract):
one cell per job via `matrix --only CELL --results DIR`, including B2r, whose matched B3 sibling is resolved among
all matrix cells (its verified result is placed in DIR by the scheduler). Small synthetic fixture; no real data."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class OnlyCellContractTest(unittest.TestCase):
    def test_b2r_runs_alone_after_b3(self):
        from pipeline.bench.registry import expand
        from tests.test_bench_runner import SPEC
        from tests.test_retraining import write_fixture
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_fixture(d / 'x.h5')
            (d / 'spec.json').write_text(json.dumps(SPEC))
            base = {'schema_version': 1, 'family': 'retraining_trigger', 'arm': 'B3',
                    'workload': {'spec': str(d / 'spec.json'), 'source': f"h5:{d / 'x.h5'}"},
                    'model': {'task': 'CATEGORY', 'n_estimators': 3, 'params': {'max_leaf_nodes': 32}},
                    'drift': {'calibration': {'windows': 40, 'seed': 0}}, 'retraining': {'cooldown_batches': 4},
                    'run': {'warmup_batches': 2}, 'execution': {'executor': 'local', 'python': sys.executable},
                    'artifacts': {'root': str(d / 'artifacts')}}
            (d / 'base.yaml').write_text(yaml.safe_dump(base))
            matrix = d / 'm.yaml'
            matrix.write_text(yaml.safe_dump({'schema_version': 1, 'name': 'm', 'family': 'retraining_trigger',
                                              'base': str(d / 'base.yaml'), 'arms': ['B3', 'B2r']}))
            _, cells = expand(matrix, conditions={})
            ids = {c['arm']: c['cell_id'] for c in cells}
            for arm in ('B3', 'B2r'):
                subprocess.run([sys.executable, '-m', 'pipeline.bench', 'matrix', str(matrix), '--only', ids[arm],
                                '--results', str(d / 'results')], cwd=ROOT, check=True, capture_output=True)
            b2r = json.loads((d / 'results' / ids['B2r'] / 'run.json').read_text())
            self.assertEqual(b2r['status']['state'], 'complete', b2r['status'])
            self.assertTrue(b2r['status']['verified'])
            self.assertEqual(b2r['adaptation']['policy']['random_matched']['matched_from']['cell_id'], ids['B3'])
            self.assertFalse((d / 'results' / ids['B3'] / 'x').exists())


if __name__ == '__main__':
    unittest.main()


class CellLimitsTest(unittest.TestCase):
    def test_memory_budget_cells_get_their_own_job_limit(self):
        """Final E2b cells (execution.budget_enforcer external): job memory limit = the cell's budget, cpus = its
        execution.cpus, whatever the group says (integration handoff, resource-limit semantics)."""
        from scheduler import plan as plan_mod
        with tempfile.TemporaryDirectory() as d:
            sub = Path(d) / 'sub.yaml'
            sub.write_text(yaml.safe_dump({
                'schema': 1, 'name': 'budget-test', 'defaults': {'limits': {'memory_mib': 4096, 'cpus': 1,
                                                                            'runtime_seconds': 1800}},
                'supported_executors': ['local'], 'refused': 'record',
                'groups': [{'name': 'e2b', 'matrix': 'configs/bench/final/e2-memory-budget.yaml',
                            'limits': {'memory_mib': 3072}}]}))
            plan = plan_mod.build(sub, python=sys.executable, allow_dirty=True)
            budgets = {}
            for job in plan['jobs']:
                execution = job['config']['execution']
                self.assertEqual(execution.get('budget_enforcer'), 'external')
                self.assertEqual(job['limits']['memory_mib'], execution['memory_budget_mib'], job['cell_id'])
                self.assertEqual(job['limits']['cpus'], execution['cpus'])
                budgets.setdefault(execution['memory_budget_mib'], set()).add(job['job_id'])
            self.assertEqual(sorted(budgets), [192, 256, 384, 512, 768, 1024])

    def test_external_budget_without_a_value_fails_at_submission(self):
        from scheduler import plan as plan_mod
        with self.assertRaises(plan_mod.PlanError):
            plan_mod.cell_limits({'budget_enforcer': 'external'})
        self.assertEqual(plan_mod.cell_limits({'executor': 'local'}), {})

