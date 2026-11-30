"""Envelope re-verification of external-budget cells (experiments/reverify_budget.py)."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.reverify_budget import reverify  # noqa: E402

JOB = {'job_id': 'B0-x.1', 'cell_id': 'B0-x', 'limits': {'memory_mib': 512, 'cpus': 2},
       'config': {'execution': {'budget_enforcer': 'external', 'memory_budget_mib': 512}}}
VERDICT = {'verdict': 'failed'}
OUTCOME = {'memory': {'limit': str(512 * 2**20), 'swap_limit': '0'}, 'termination': 'exited', 'timed_out': False,
           'enforced': {'memory': 'cgroup v2 slice s.slice: MemoryMax=512M, MemorySwapMax=0; service OOMPolicy=continue'},
           'oom_kills': 0, 'nested_oom_kills': 0, 'peak_memory_bytes': 477851648}
RUN = {'status': {'state': 'complete'},
       'correctness': {'checks': {'memory_budget_enforced': False, 'predictions_cover_scheduled_stream': True,
                                  'workload_generator_checks_passed': True}}}


class ReverifyTest(unittest.TestCase):
    def check(self, job=JOB, verdict=VERDICT, outcome=OUTCOME, run=RUN):
        return reverify(job, verdict, outcome, run)

    def test_misfired_check_with_enforced_slice_passes(self):
        self.assertEqual(self.check(), (True, []))

    def test_other_failed_check_is_not_recovered(self):
        run = copy.deepcopy(RUN)
        run['correctness']['checks']['predictions_cover_scheduled_stream'] = False
        self.assertFalse(self.check(run=run)[0])

    def test_wrong_slice_limit_or_swap_is_not_recovered(self):
        for path, value in ((('memory', 'limit'), 'max'), (('memory', 'swap_limit'), 'max')):
            outcome = copy.deepcopy(OUTCOME)
            outcome[path[0]][path[1]] = value
            self.assertFalse(self.check(outcome=outcome)[0], path)

    def test_oom_timeout_and_incomplete_are_not_recovered(self):
        for key, value in (('oom_kills', 1), ('nested_oom_kills', 2), ('timed_out', True), ('termination', 'killed'),
                           ('peak_memory_bytes', 513 * 2**20)):
            outcome = dict(OUTCOME, **{key: value})
            self.assertFalse(self.check(outcome=outcome)[0], key)
        self.assertFalse(self.check(run={'status': {'state': 'failed'}, 'correctness': RUN['correctness']})[0])
        self.assertFalse(self.check(run=None)[0])

    def test_only_failed_external_budget_cells(self):
        self.assertFalse(self.check(verdict={'verdict': 'oom'})[0])
        job = copy.deepcopy(JOB)
        job['config']['execution']['budget_enforcer'] = 'docker'
        self.assertFalse(self.check(job=job)[0])
        job = copy.deepcopy(JOB)
        job['limits']['memory_mib'] = 128  # the OOM probe: job limit below the configured budget
        self.assertFalse(self.check(job=job)[0])


if __name__ == '__main__':
    unittest.main()
