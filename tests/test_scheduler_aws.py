"""Offline lifecycle of the AWS launcher (scheduler/aws.py) against a fake AWS CLI and a directory standing in
for S3. Checks fail-closed launch, expiry armed before any instance exists (one schedule per instance), exact tags,
deadlines that submissions cannot change, and cleanup limited to this run's resources. No AWS calls."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scheduler import aws, protocol as p  # noqa: E402
from scheduler.store import open_store  # noqa: E402


class AwsLauncherTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='sched-aws-')
        self.tmp = Path(self._tmp.name)
        self.state = self.tmp / 'aws.json'
        cfg = yaml.safe_load((ROOT / 'configs/runner/aws-smoke.yaml').read_text())
        cfg['submissions'] = []
        cfg['workers'].append({'id': 'w2', 'instance_type': 'm7i-flex.large', 'hourly_price_usd': 0.09576,
                               'root_volume_gib': 30})
        cfg['run']['max_cost_usd'] = 2.0
        self.cfg_disabled = self.tmp / 'disabled.yaml'
        self.cfg_disabled.write_text(yaml.safe_dump(cfg))
        cfg['run']['launch_enabled'] = True
        self.cfg = self.tmp / 'enabled.yaml'
        self.cfg.write_text(yaml.safe_dump(cfg))
        self.env = mock.patch.dict(os.environ, {
            'CSE542_AWS_CLI': f'{sys.executable} {ROOT / "tests/fixtures/fake_aws.py"}'.split()[0],
            'FAKE_AWS_STATE': str(self.state), 'CSE542_RUNNER_BUCKET_ROOT': str(self.tmp / 'buckets'),
            'CSE542_IAM_WAIT_SECONDS': '0'})
        self.env.start()
        wrapper = self.tmp / 'aws'
        wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} {ROOT / "tests/fixtures/fake_aws.py"} "$@"\n')
        wrapper.chmod(0o755)
        os.environ['CSE542_AWS_CLI'] = str(wrapper)
        self.patches = [mock.patch.object(aws, 'LEDGER_ROOT', self.tmp / 'ledger'),
                        mock.patch.object(aws, 'git', side_effect=lambda *a: '' if a[0] == 'status' else
                                          __import__('subprocess').run(['git', '-C', str(ROOT), *a], capture_output=True,
                                                                       text=True).stdout.strip())]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        self.env.stop()
        self._tmp.cleanup()

    def cli(self, *args, config=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = aws.main(['--config', str(config or self.cfg), '--profile', '', *args])
        return code, out.getvalue() + err.getvalue()

    def fake(self):
        return json.loads(self.state.read_text())

    def test_full_lifecycle(self):
        run_id = 'runner-test-1'
        code, out = self.cli('--run-id', run_id, 'launch', '--authorized-run-id', run_id, config=self.cfg_disabled)
        self.assertEqual(code, 2)
        self.assertIn('FAIL CLOSED', out)
        code, out = self.cli('--run-id', run_id, 'launch', '--authorized-run-id', 'other')
        self.assertEqual(code, 2)
        code, out = self.cli('--run-id', run_id, 'dry-run')
        self.assertEqual(code, 0, out)
        self.assertEqual(self.fake()['instances'], [])
        code, out = self.cli('--run-id', run_id, 'launch', '--authorized-run-id', run_id)
        self.assertEqual(code, 2)
        self.assertIn('expiry-setup', out)
        code, out = self.cli('--run-id', run_id, 'expiry-setup', '--authorized-run-id', run_id)
        self.assertEqual(code, 0, out)
        policy = json.loads(self.fake()['roles'][f'{run_id}-expiry-exec']['policies']['expire-only-this-run'])
        self.assertEqual(policy['Statement'][1]['Condition']['StringEquals']['ec2:ResourceTag/RunId'], run_id)
        # An unrelated instance (another run) must survive cleanup.
        state = self.fake()
        state['instances'].append({'InstanceId': 'i-other', 'ClientToken': 'x', 'State': {'Name': 'running'},
                                   'Tags': [{'Key': 'RunId', 'Value': 'someone-else'}]})
        self.state.write_text(json.dumps(state))
        code, out = self.cli('--run-id', run_id, 'launch', '--authorized-run-id', run_id)
        self.assertEqual(code, 0, out)
        state = self.fake()
        mine = [i for i in state['instances'] if i['InstanceId'] != 'i-other']
        self.assertEqual(sorted(t['Value'] for i in mine for t in i['Tags'] if t['Key'] == 'Role'),
                         ['coordinator', 'worker', 'worker'])
        self.assertEqual(len(state['schedules']), 3)                 # one schedule per instance
        first_launch = min(i['CallIndex'] for i in mine)
        self.assertLess(max(s['CallIndex'] for s in state['schedules'].values()), first_launch)   # armed first
        for inst in mine:
            self.assertIn('terminate', inst['Args'])
            self.assertIn('"DeleteOnTermination":true', inst['Args'][inst['Args'].index('--block-device-mappings') + 1])
            self.assertIn('cse542-runner-deadline.timer', inst['UserData'])
            self.assertNotIn('aws_secret', inst['UserData'].lower())
            self.assertIn(inst['ClientToken'], state['schedules'])
        store = open_store(f's3://cse542-g15/results/pipeline_runner/{run_id}')
        dep = store.get_json(p.DEPLOYMENT)
        self.assertEqual([w['id'] for w in dep['workers']], ['w1', 'w2'])
        launch = json.loads((self.tmp / 'ledger' / run_id / 'launch.json').read_text())
        self.assertEqual(dep['deadline_epoch'], launch['deadlines']['deadline_epoch'])
        self.assertGreater(launch['deadlines']['cloud_expiry_epoch'], dep['deadline_epoch'])
        # Relaunching the same run id is refused (prefix and instances exist).
        (self.tmp / 'ledger' / run_id / 'launch-intent').unlink()
        code, out = self.cli('--run-id', run_id, 'launch', '--authorized-run-id', run_id)
        self.assertEqual(code, 2)
        code, out = self.cli('--run-id', run_id, 'cancel')
        self.assertEqual(code, 0)
        self.assertTrue(store.exists(p.CANCEL))
        code, out = self.cli('--run-id', run_id, 'cleanup', '--expiry-teardown', '--wait-timeout', '5')
        self.assertEqual(code, 0, out)
        state = self.fake()
        self.assertTrue(all(i['State']['Name'] == 'terminated' for i in state['instances'] if i['InstanceId'] != 'i-other'))
        self.assertEqual(next(i for i in state['instances'] if i['InstanceId'] == 'i-other')['State']['Name'], 'running')
        self.assertEqual(state['schedules'], {})
        self.assertEqual(state['functions'], {})
        self.assertNotIn(f'{run_id}-expiry-exec', state['roles'])
        self.assertEqual(state['volumes'], [])

    def test_user_data_sets_home_before_git(self):
        # first EC2 smoke (runner-smoke-202611292254): cloud-init has no HOME and `git config --global` failed
        cfg = yaml.safe_load((ROOT / 'configs/runner/aws-smoke.yaml').read_text())
        infra = {'key': 'code/x.tar.gz', 'sha256': '0' * 64, 'commit': 'c' * 40}
        deadlines = {'deadline_epoch': 2e9, 'guest_deadline_epoch': 2e9 + 60}
        path = aws.user_data(cfg, 'runner-test-1', 'worker', 'w1', infra, deadlines, self.tmp / 'ud.sh')
        lines = Path(path).read_text().splitlines()
        home = next(i for i, line in enumerate(lines) if line.startswith('export HOME='))
        first_git = next(i for i, line in enumerate(lines) if line.lstrip().startswith('git '))
        self.assertLess(home, first_git)
        guest = (ROOT / 'scripts/ec2/runner-guest.sh').read_text()
        self.assertIn('export HOME="${HOME:-/root}"', guest)

    def test_env_command_stdout_is_one_json_line_when_building(self):
        # second EC2 smoke (runner-smoke-202611292303): the progress line preceded the JSON on stdout
        from scheduler import __main__ as cli, envs

        def fake_ensure_env(root, packages, base_python=None, log=print, system_packages=()):
            log('building environment k (1 pinned packages)')
            return '/envs/k/bin/python', 'k', True
        req = self.tmp / 'req.txt'
        req.write_text('numpy==1.26.4\n')
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(envs, 'ensure_env', fake_ensure_env), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            self.assertEqual(cli.main(['env', '--requirements', str(req), '--root', str(self.tmp / 'envs')]), 0)
        self.assertEqual(json.loads(out.getvalue())['python'], '/envs/k/bin/python')
        self.assertIn('building environment', err.getvalue())

    def test_estimate_and_budget_refusal(self):
        code, out = self.cli('estimate')
        self.assertEqual(code, 0)
        self.assertEqual(len(json.loads(out)['instances']), 3)
        cfg = yaml.safe_load(self.cfg.read_text())
        cfg['run']['max_cost_usd'] = 0.05
        tight = self.tmp / 'tight.yaml'
        tight.write_text(yaml.safe_dump(cfg))
        code, out = self.cli('--run-id', 'runner-test-2', '--skip-aws', 'preflight', config=tight)
        self.assertEqual(code, 2)
        self.assertIn('exceeds', out)


if __name__ == '__main__':
    unittest.main()
