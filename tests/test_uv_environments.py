"""uv.lock as the canonical dependency source: exported guest pins, plan environments, optional backends."""
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import optional  # noqa: E402
from scheduler import envs  # noqa: E402

M6 = {'boto3==1.44.13', 'botocore==1.44.13', 'faiss-cpu==1.12.0', 'joblib==1.6.0', 'numpy==1.26.4', 'packaging==25.0',
      'pandas==2.3.3', 'psutil==7.2.2', 'py4j==0.10.9.9', 'pyarrow==23.0.1', 'pyspark==4.0.1', 'pyyaml==6.0.2',
      'scikit-learn==1.7.2', 'scipy==1.15.2', 'tables==3.11.1', 'threadpoolctl==3.8.0'}   # original final-run guests


def lower(pins):
    return {p.lower() for p in pins}


@unittest.skipUnless(shutil.which('uv'), 'uv not installed')
class LockedRequirementsTest(unittest.TestCase):
    def test_final_evaluation_pins_are_reproduced(self):
        pins = lower(envs.locked_requirements(ROOT, ['aws', 'faiss', 'spark']))
        self.assertTrue(M6 <= pins, sorted(M6 - pins))
        self.assertTrue(all('==' in p for p in pins))

    def test_core_has_no_heavy_optional_backends(self):
        names = {p.split('==')[0] for p in lower(envs.locked_requirements(ROOT))}
        self.assertFalse(names & {'faiss-cpu', 'pyspark', 'boto3', 'matplotlib', 'lightgbm'})
        self.assertIn('scikit-learn', names)

    def test_only_group_excludes_the_core(self):
        names = {p.split('==')[0] for p in lower(envs.locked_requirements(ROOT, ['retrieval-harness'], only_groups=True))}
        self.assertIn('boto3', names)
        self.assertNotIn('pandas', names)

    def test_archived_m6_file_matches_the_lock(self):
        archived = lower(envs.read_requirements(ROOT / 'configs/archive/environments/requirements-guest-m6.txt'))
        self.assertEqual(archived, M6)


class MarkerTest(unittest.TestCase):
    def export(self, text):
        return mock.patch.object(envs.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, text, ''))

    def test_markers_are_evaluated_for_the_linux_guest(self):
        out = "numpy==1.26.4\ncolorama==0.4.6 ; sys_platform == 'win32'\nuvloop==0.21.0 ; sys_platform == 'linux'\n"
        with self.export(out):
            self.assertEqual(envs.locked_requirements(ROOT), ['numpy==1.26.4', 'uvloop==0.21.0'])

    def test_unpinned_or_failed_export_is_refused(self):
        with self.export('numpy>=1\n'), self.assertRaises(envs.EnvError):
            envs.locked_requirements(ROOT)
        with mock.patch.object(envs.subprocess, 'run', return_value=subprocess.CompletedProcess([], 2, '', 'boom')):
            with self.assertRaises(envs.EnvError):
                envs.locked_requirements(ROOT)


@unittest.skipUnless(shutil.which('uv'), 'uv not installed')
class PlanEnvironmentTest(unittest.TestCase):
    def test_uv_submission_pins_the_lock(self):
        import tempfile
        import yaml
        from scheduler import plan
        sub = {'schema': 1, 'name': 'uv-env-check', 'environment': {'uv': {'groups': ['aws', 'faiss', 'spark']},
                                                                    'python': '3.12'},
               'groups': [{'name': 'g', 'id': 'g1', 'command': ['true'], 'verify': ['true']}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sub.yaml'
            path.write_text(yaml.safe_dump(sub))
            built = plan.build(path, repo=ROOT, allow_dirty=True)
        env = built['environment']
        self.assertTrue(M6 <= lower(env['packages']))
        self.assertTrue(env['requirements'].startswith('uv.lock'))
        self.assertEqual(len(env['lock_sha256']), 64)
        self.assertEqual(env['key'], envs.env_key(env['packages'], '3.12', ()))


class GuestBootstrapCliTest(unittest.TestCase):
    def test_runner_guest_env_command_line(self):
        """scripts/ec2/runner-guest.sh: scheduler env --uv-groups aws --uv UV --repo . --root DIR --base-python PY."""
        import io
        import json
        from contextlib import redirect_stdout
        from scheduler import __main__ as cli
        calls = {}

        def fake_locked(repo, groups, uv='uv', **kw):
            calls['locked'] = (str(repo), list(groups), uv)
            return ['numpy==1.26.4']

        def fake_ensure(root, packages, base_python=None, log=print, system_packages=()):
            calls['ensure'] = (root, packages, base_python)
            return '/envs/k/bin/python', 'k', True
        out = io.StringIO()
        with mock.patch.object(envs, 'locked_requirements', fake_locked), \
                mock.patch.object(envs, 'ensure_env', fake_ensure), redirect_stdout(out):
            code = cli.main(['env', '--uv-groups', 'aws', '--uv', '/opt/uv/bin/uv', '--repo', '.', '--root', '/envs',
                             '--base-python', '/usr/bin/python3'])
        self.assertEqual(code, 0)
        self.assertEqual(calls['locked'], ('.', ['aws'], '/opt/uv/bin/uv'))
        self.assertEqual(calls['ensure'], ('/envs', ['numpy==1.26.4'], '/usr/bin/python3'))
        self.assertEqual(json.loads(out.getvalue().strip().splitlines()[-1])['python'], '/envs/k/bin/python')


class OptionalTest(unittest.TestCase):
    def test_missing_backend_names_the_uv_group(self):
        with self.assertRaises(optional.MissingOptionalDependency) as ctx:
            optional.require('definitely_not_installed_pkg', 'faiss', 'the FAISS backend')
        self.assertIn('uv sync --frozen --group faiss', str(ctx.exception))
        self.assertIsInstance(ctx.exception, ImportError)

    def test_present_module_is_returned(self):
        self.assertIs(optional.require('json', 'analysis', 'x'), __import__('json'))


if __name__ == '__main__':
    unittest.main()
