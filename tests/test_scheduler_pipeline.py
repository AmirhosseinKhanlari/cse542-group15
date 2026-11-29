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
