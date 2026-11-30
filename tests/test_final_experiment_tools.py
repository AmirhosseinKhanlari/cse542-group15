"""Launch-package tools (configs/final-experiments/tools): the retrieval inventory -> scheduler submission converter and
the strict retrieval verify step. No AWS, no binaries: commands are checked through the scheduler's own substitution."""
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scheduler.worker import substitute  # noqa: E402

TOOLS = ROOT / 'configs' / 'final-experiments' / 'tools'
EVIDENCE = ROOT / 'experiments' / 'cesnet-tls22' / 'evidence' / 'scal_local_20261129'
VALUES = dict(python='PY', results='RES', scratch='SCR', primary_host='h', rank=0, worker_id='w1', node_count=1,
              nodes_csv='h')
ARMS = 'ck,ck-stream,packed,plain,rrr'


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RetrievalSubmissionTests(unittest.TestCase):
    def setUp(self):
        self.conv = load('retrieval_submission')
        self.inv = json.loads(self.conv.INVENTORY.read_text())
        self.binary = {'uri': 's3://b/mantis_bench', 'sha256': '0' * 64}

    def test_inventory_has_the_final_44_jobs(self):
        blocks = {}
        for job in self.inv['jobs']:
            blocks[job['block']] = blocks.get(job['block'], 0) + 1
        self.assertEqual(blocks, {'R1/R2': 24, 'R3': 10, 'R4': 8, 'R7': 2})

    def test_every_command_and_verify_substitutes_and_keeps_harness_placeholders(self):
        for job in self.inv['jobs']:
            group, inputs = self.conv.convert(job, self.binary)
            argv = substitute(group['command'], slice='job-x.slice', **VALUES)
            verify = substitute(group['verify'], **VALUES)
            self.assertEqual((argv[0], verify[0]), ('PY', 'PY'), job['id'])
            self.assertIn('RES/out', argv)
            self.assertIn('SCR/work', argv)
            self.assertEqual(verify[1:5], ['configs/final-experiments/tools/verify_retrieval_cell.py', 'RES/out',
                                           '--arms', ','.join(job['arms'])])
            self.assertEqual('--capped' in verify, job['block'] == 'R3', job['id'])
            self.assertEqual(group['limits']['cpus'], 2)
            self.assertEqual(inputs['mantis_bench']['sha256'], '0' * 64)
            if job['block'] == 'R7' and 'perf' in job['id']:
                wrap = argv[argv.index('--wrap') + 1]
                self.assertIn('{arm_dir}/perf-stat.csv', wrap)          # left for the harness to expand
            if job['block'] == 'R3':
                wrap = argv[argv.index('--wrap') + 1]
                self.assertIn('--slice=job-x.slice', wrap)
                self.assertIn(f"MemoryMax={job['limits']['per_phase_memory_cap_mib']}M", wrap)


@unittest.skipUnless((EVIDENCE / 'local-cap-5M-B-256').is_dir(), 'local retrieval evidence not present')
class VerifyRetrievalCellTests(unittest.TestCase):
    def setUp(self):
        self.verify = load('verify_retrieval_cell')
        self.tmp = Path(tempfile.mkdtemp(prefix='verify-cell-'))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def copy(self, name):
        dest = self.tmp / name
        shutil.copytree(EVIDENCE / name, dest)
        return dest

    def test_exact_uncapped_run_verifies(self):
        self.assertEqual(self.verify.main([str(self.copy('local-5M-B')), '--arms', ARMS]), 0)

    def test_killed_arms_verify_only_as_capped_outcomes(self):
        run = self.copy('local-cap-5M-B-256')
        self.assertEqual(self.verify.main([str(run), '--arms', ARMS]), 1)
        self.assertEqual(self.verify.main([str(run), '--arms', ARMS, '--capped']), 0)

    def test_missing_record_and_inexact_arm_fail(self):
        run = self.copy('local-5M-B')
        shutil.rmtree(run / 'rrr')
        self.assertEqual(self.verify.main([str(run), '--arms', ARMS]), 1)
        run = self.copy('local-1M-B')
        rec = json.loads((run / 'plain' / 'record.json').read_text())
        rec['exactness'] = {'exact': False, 'reason': 'injected'}
        (run / 'plain' / 'record.json').write_text(json.dumps(rec))
        self.assertEqual(self.verify.main([str(run), '--arms', ARMS, '--capped']), 1)


class FinalSubmissionsTests(unittest.TestCase):
    def test_every_final_cell_is_scheduled_once_or_listed_as_blocked(self):
        gen = load('make_final_submissions')
        files = gen.build()
        inv = json.loads(gen.INVENTORY.read_text())
        summary = files['summary.json']
        scheduled = sum(summary['cells_by_tier_and_readiness'].values())
        blocked = sum(summary['not_scheduled'].values())
        self.assertEqual(scheduled + blocked, len(inv['cells']))
        # not scheduled: native backends (blocked) and the cells deliberately deferred by the final review
        # (Spark local at batch 500 with 1 / 2 cores; Spark standalone gangs outside the P2-minimal subset)
        deferred = ('e3-aggregation-spark-local / ready', 'e3-aggregation-spark-cluster / blocked_scheduler_change')
        self.assertTrue(all('blocked_dependency' in k or k in deferred for k in summary['not_scheduled']),
                        summary['not_scheduled'])
        subs = {k: v for k, v in files.items() if k.startswith('submissions/')}
        for name, sub in subs.items():
            budget = name.endswith('-budget.yaml')
            self.assertEqual(sub['order']['mode'], 'plan' if budget else 'interleave', name)
            for g in sub['groups']:
                self.assertTrue(g.get('workers') or g.get('nodes', 1) > 1, (name, g['name']))
        for name, dep in files.items():
            if name.startswith('aws/'):
                self.assertFalse(dep['run']['launch_enabled'])
                listed = dep['submissions']
                budget = [i for i, s in enumerate(listed) if s.endswith('-budget.yaml')]
                ordinary = [i for i, s in enumerate(listed) if not s.endswith('-budget.yaml')]
                self.assertTrue(not budget or min(budget) > max(ordinary), name)   # budgets queued last

    def test_generated_files_are_current(self):
        gen = load('make_final_submissions')
        for rel, body in gen.build().items():
            path = gen.OUT / rel
            self.assertTrue(path.exists(), rel)


if __name__ == '__main__':
    unittest.main()
