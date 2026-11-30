"""The AWS contract: what scripts/aws_run.sh and scripts/aws_cost.py rely on (docs/developer/aws.md#contract).

These run in the fast suite without data or AWS. If one fails after a change, either keep the contract or
update the AWS scripts and docs in the same change.
"""
import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import aws_cost  # noqa: E402

# scripts/*.sh that are not experiment jobs (aws_run.sh refuses them as JOB).
NOT_JOBS = {'test', 'test_integration', 'update_expected', 'cache', 'compare', 'report', 'check_data',
            'demo_synthetic',
            # B1d gang helpers started by the scheduler (scheduler/worker.py gang jobs), not aws_run.sh wrappers
            'spark_gang_primary', 'spark_gang_member'}
# Scripts aws_run.sh calls directly.
CALLED = ['check_data', 'test', 'all_update_experiments', 'cost_benchmark']


def experiment_wrappers():
    return sorted(p for p in (ROOT / 'scripts').glob('*.sh')
                  if p.stem not in NOT_JOBS and not p.stem.startswith('aws_'))


class AwsContractTest(unittest.TestCase):
    def test_scripts_called_by_aws_run_exist(self):
        for name in CALLED:
            self.assertTrue((ROOT / 'scripts' / f'{name}.sh').is_file(), f'scripts/{name}.sh is used by aws_run.sh')

    def test_experiment_wrappers_write_to_output(self):
        # aws_run.sh runs any wrapper as a job and collects its results from $OUTPUT.
        for script in experiment_wrappers():
            self.assertIn('OUTPUT', script.read_text(), f'{script.name}: honor OUTPUT so AWS runs can collect results')

    def test_scripts_are_executable_in_git(self):
        if shutil.which('git') is None:
            self.skipTest('git not available')
        out = subprocess.run(['git', 'ls-files', '-s', 'scripts'], cwd=ROOT, capture_output=True, text=True)
        if out.returncode != 0 or not out.stdout:
            self.skipTest('not a git checkout')
        for line in out.stdout.splitlines():
            mode, _, _, path = line.split(maxsplit=3)
            if path.endswith('.sh') and not path.startswith('scripts/lib/'):   # scripts/lib: sourced, never executed
                self.assertEqual(mode, '100755', f'{path}: run `git update-index --chmod=+x {path}`')

    def test_shell_scripts_parse(self):
        if shutil.which('bash') is None:
            self.skipTest('bash not available')
        for script in sorted((ROOT / 'scripts').glob('aws_*.sh')):
            result = subprocess.run(['bash', '-n', str(script)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, f'{script.name}: {result.stderr}')

    def test_frozen_inputs_are_named_in_the_base_config(self):
        # aws_run.sh checks that these paths are among the inputs verified by SHA256SUMS.
        inputs = yaml.safe_load((ROOT / 'configs' / 'drift_experiment.yaml').read_text())['inputs']
        for key in ('data', 'model', 'app_groups'):
            self.assertIsInstance(inputs.get(key), str, f'inputs.{key}')
            self.assertFalse(Path(inputs[key]).is_absolute(), f'inputs.{key} must be a repository path')
        self.assertTrue((ROOT / inputs['app_groups']).is_file(), 'app groups are versioned in Git')

    def test_step2_summary_from_the_real_summarizer_is_costed(self):
        try:
            from experiments.alarm_policy_comparison import summarize_run
        except ImportError as error:  # e.g. the `resource` module on Windows
            self.skipTest(f'cannot import the step-2 experiment here: {error}')
        rows = [{'phase': 'normal', 'detector': {'alarm': True}, 'confusion_matrix': [[8, 2], [1, 3]]},
                {'phase': 'normal', 'detector': {'alarm': False}, 'confusion_matrix': [[9, 1], [2, 2]]}]
        log = [{'after_batch': 0, 'training_rows': 10, 'seconds': 3.6}, {'after_batch': 1, 'training_rows': 0}]
        monitor = SimpleNamespace(initial_calibration_seconds=1.0, recalibrations=1, recalibration_seconds=0.5)
        strategy = SimpleNamespace(trees=100, threshold=0.2)
        run = summarize_run(rows, log, {'training_seconds': 3.6}, monitor, strategy, ['normal'], 'alarm')
        summary = {'runs': {'full_retrain': {'alarm': run}}, 'alarm_minus_scheduled': {},
                   'runtime_seconds': 7200.0, 'peak_rss_bytes': 2**30}
        (row,) = aws_cost.step2_rows(summary, price=1.0, analyst=2.0)  # $ per second
        name, policy, updates, seconds, compute, investigations, people, total, recall, benign = row
        self.assertEqual((name, policy, updates, investigations), ('full_retrain', 'alarm', 1, 1))
        self.assertAlmostEqual(compute, 3.6)
        self.assertAlmostEqual(total, 5.6)
        self.assertAlmostEqual(recall, 5 / 8)
        self.assertAlmostEqual(benign, 3 / 20)

    def test_step1_summary_fields_are_still_written(self):
        # Step 1 builds its summary inline; check the fields aws_cost.py reads by name.
        source = (ROOT / 'experiments' / 'update_comparison.py').read_text()
        for key in ("'strategies'", "'updates'", "'runtime_seconds'"):
            self.assertIn(key, source)
        strategies = (ROOT / 'pipeline' / 'update_strategies.py').read_text()
        for key in ("'training_rows'", "'seconds'"):
            self.assertIn(key, strategies)

    def test_cost_report_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'a').mkdir()
            json.dump({'strategies': {'full_retrain': {'updates': [{'seconds': 36.0, 'training_rows': 5},
                                                                    {'seconds': 0.0, 'training_rows': 0}]}},
                       'runtime_seconds': 360.0}, open(Path(tmp) / 'a' / 'summary.json', 'w'))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                aws_cost.main([tmp, '--price-per-hour', '0.1', '--instance', 'test'])
        self.assertIn('| full_retrain | 1 | 36.0 | 36.000 | 0.00100 | 0.0010 |', out.getvalue())


if __name__ == '__main__':
    unittest.main()
