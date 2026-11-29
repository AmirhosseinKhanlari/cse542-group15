"""Offline lifecycle and evidence regression tests; no credentials or AWS CLI needed."""
from argparse import Namespace
from contextlib import ExitStack
import json
import runpy
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from experiments import aws_mantis_integration_lib as lib
from scripts.ec2.deadline_lambda import expire
from scripts.local import mantis_aws as aws, mantis_watchdog as watchdog


class MantisLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = lib.load_config(aws.DEFAULT_CONFIG)
        self.record = {'run_id': 'review', 'profile': None, 'region': 'us-east-2', 'project_tag': 'test',
                       'config_sha256': 'config', 'source_commit': 'source', 'packages': {},
                       'expected_binary_sha256': 'binary', '_ledger': str(self.root),
                       's3_uri': 's3://test/review'}
        self.instance = {'InstanceId': 'i-1', 'Tags': [
            {'Key': 'RunId', 'Value': 'review'}, {'Key': 'Project', 'Value': 'test'}]}

    def test_profiles_and_orders(self):
        epochs = lib.expected_epochs(self.config)
        self.assertEqual(len(epochs), 96)
        for arm in ('C', 'Ck', 'Mt'):
            cell = [e for e in epochs if e['phase'] == 'measured' and e['k'] == e['batch'] == 1
                    and e['feature_set'] == 'A' and e['arm'] == arm]
            self.assertEqual(sorted(e['order_position'] for e in cell), [0, 1, 2])
        smoke = lib.load_config(aws.ROOT / 'configs/mantis-aws-smoke.yaml')
        self.assertEqual(len(lib.expected_epochs(smoke)), 6)
        for selection in (['C'], ['Ck'], ['Mt'], ['Mt', 'Ck']):
            smoke['benchmark']['backends'] = selection
            lib.validate_config(smoke)
            epochs = lib.expected_epochs(smoke)
            self.assertEqual(len(epochs), 2 * len(selection))
            self.assertEqual({e['arm'] for e in epochs}, set(selection))
        self.assertTrue(all(lib.estimate_cost(cfg)['within_budget'] for cfg in (smoke, self.config)))
        duplicate = self.root / 'bad.yaml'
        duplicate.write_text('schema: 1\nschema: 2\n')
        with self.assertRaisesRegex(lib.ConfigError, 'duplicate'):
            lib.load_config(duplicate)

    def test_launch_gate_precedes_aws(self):
        with patch.object(aws, '_aws', side_effect=AssertionError), self.assertRaisesRegex(lib.ConfigError, 'CLOSED'):
            aws.cmd_launch(Namespace(), self.config)

    def test_platform_binary_and_stage_pins(self):
        manifest = self.root/'build.json'
        build = dict(schema_version=1, deployment_commit='abc', source_clean=True,
                     docker_platform='linux/amd64', rustflags='-Ctarget-cpu=x86-64-v3',
                     executable_sha256='1'*64, docker_image_id='sha256:test')
        lib.write_json_atomic(manifest, build)
        with self.assertRaisesRegex(lib.ConfigError, 'executable'):
            lib.verify_build_manifest(manifest, expected_binary_sha='2'*64)
        lib.write_json_atomic(manifest, {**build, 'docker_platform': 'linux/arm64'})
        with self.assertRaisesRegex(lib.ConfigError, 'platform'):
            lib.verify_build_manifest(manifest)
        stage = self.root/'package/stage'
        worker = stage/'worker-0000'
        worker.mkdir(parents=True)
        fields = []
        for name, key in [('queries', 'query'), ('counts', 'counts'), ('positions', 'shard.0.positions'),
                          ('reference', 'shard.0.reference'), ('labels', 'shard.0.labels')]:
            path = (stage if name == 'queries' else worker)/f'{name}.npy'
            path.write_bytes(name.encode())
            fields.append(f'{key}_sha256 {lib.sha256_file(path)}')
        (stage/'manifest.txt').write_text('\n'.join(fields))
        oracle = stage.parent/'oracle.npy'
        oracle.write_bytes(b'oracle')
        lock = stage.parent/'package.json'
        lib.write_json_atomic(lock, dict(feature_set='A', workers=1, oracle_sha256=lib.sha256_file(oracle),
                                         manifest_sha256=lib.sha256_file(stage/'manifest.txt')))
        pin = lib.sha256_file(lock)
        lib.verify_package(stage.parent, pin, 'A')
        (stage/'queries.npy').write_bytes(b'changed')
        with self.assertRaisesRegex(lib.ConfigError, 'queries.npy'):
            lib.verify_package(stage.parent, pin, 'A')

    def test_ambiguous_response_never_launches_twice(self):
        for outcome in (subprocess.TimeoutExpired('aws', 2), RuntimeError('connection closed'),
                        subprocess.CompletedProcess([], 0, '{truncated')):
            with self.subTest(outcome=outcome), patch.object(aws, '_run') as launch, \
                 patch.object(aws, '_describe_run', side_effect=[[], [self.instance]]), patch.object(aws.time, 'sleep'):
                if isinstance(outcome, Exception):
                    launch.side_effect = outcome
                else:
                    launch.return_value = outcome
                self.assertTrue(aws.launch_once([], self.record, 'test')['reconciled'])
                launch.assert_called_once()
        with patch.object(aws, '_run', side_effect=RuntimeError), patch.object(aws, '_describe_run', return_value=[]):
            with self.assertRaisesRegex(RuntimeError, 'unresolved'):
                aws.launch_once([], self.record, 'test', attempts=1)

    def test_cloud_guard_and_scoped_expiry(self):
        ec2 = Mock()
        event = dict(deadline=0, project='test', run_id='review', client_token='token')
        ec2.describe_instances.return_value = {'Reservations': [{'Instances': [
            {**self.instance, 'ClientToken': 'token', 'State': {'Name': 'running'}}]}]}
        self.assertEqual(expire(ec2, event), ['i-1'])
        filters = ec2.describe_instances.call_args.kwargs['Filters']
        self.assertEqual({f['Name'] for f in filters}, {'client-token', 'tag:RunId', 'tag:Project'})
        ec2.terminate_instances.assert_called_once_with(InstanceIds=['i-1'])
        self.record.update(caller_identity={'Account': '123456789012'}, deadlines={'watchdog_deadline_epoch': 100})
        with patch.dict(aws.os.environ, {'MANTIS_EXPIRY_LAMBDA': 'arn:aws:lambda:us-east-2:123456789012:function:test:1',
                                         'MANTIS_SCHEDULER_ROLE': 'arn:aws:iam::123456789012:role/test'}):
            config = {'CodeSha256': aws.base64.b64encode(aws.hashlib.sha256(aws.deployment_zip()).digest()).decode(),
                      'Handler': 'deadline_lambda.handler', 'State': 'Active'}
            with patch.object(aws, '_aws', side_effect=[Mock(stdout=json.dumps(config)), Mock(), Mock(stdout='{"State":"DISABLED"}')]), \
                 self.assertRaisesRegex(RuntimeError, 'confirm cloud deadline'):
                aws.arm_cloud_deadline(self.record, self.config, aws.expiry_target(self.record))

    def test_cleanup_never_disarms_on_failure(self):
        args = Namespace(run_id='review', instance_id=None, wait_timeout=0, config=aws.DEFAULT_CONFIG)
        self.record['config_sha256'] = lib.sha256_file(args.config)
        self.record['project_tag'] = 'other-project'
        with patch.object(aws, 'saved_record', return_value=self.record), \
             patch.object(aws, '_ledger', return_value=self.root), \
             patch.object(aws, '_describe_run', return_value=[self.instance]), \
             patch.object(aws, '_aws') as call, self.assertRaisesRegex(RuntimeError, 'refusing'):
            aws.cmd_cleanup(args, self.config)
        call.assert_not_called()
        self.record['project_tag'] = 'test'
        with patch.object(aws, 'saved_record', return_value=self.record), \
             patch.object(aws, '_ledger', return_value=self.root), \
             patch.object(aws, '_describe_run', return_value=[self.instance]), \
             patch.object(aws, '_aws'), self.assertRaisesRegex(RuntimeError, 'not confirmed'):
            aws.cmd_cleanup(args, self.config)
        self.assertFalse((self.root / 'watchdog.cancel').exists())

    def test_controller_guard(self):
        args = Namespace(run_id='review', deadline_epoch=0, instance_id=None, dry_run=False,
                         region='us-east-2', profile=None, project_tag='test', wait_timeout=10,
                         log=None, cancel_file=None)
        with patch.object(watchdog, '_instances', return_value=[self.instance]), \
             patch.object(watchdog, '_terminate') as terminate, patch.object(watchdog, '_wait_terminated'):
            self.assertEqual(watchdog.run(args)['action'], 'terminated')
            terminate.assert_called_once_with(['i-1'], 'us-east-2', None)

    def test_dry_run_response_and_launch_request(self):
        record = {**self.record, 'deadlines': aws._deadlines(self.config), 'estimate': {}}
        args = Namespace()
        with patch.object(aws, 'preflight', return_value=record), patch.object(aws, '_ledger', return_value=self.root), \
             patch.dict(aws.os.environ, TMPDIR=str(self.root)), patch.object(aws, '_run') as call:
            call.return_value = subprocess.CompletedProcess([], 253, '', 'DryRunOperation')
            self.assertEqual(aws.cmd_dry_run(args, self.config), 0)
            command = call.call_args.args[0]
            self.assertIn('--dry-run', command)
            self.assertEqual(command[command.index('--count') + 1], '1')
            self.assertEqual(command.count('--tag-specifications'), 1)
            self.assertFalse((self.root / 'launch.json').exists())
            call.return_value = subprocess.CompletedProcess([], 253, '', 'could not find credentials')
            with self.assertRaisesRegex(RuntimeError, 'dry run failed'):
                aws.cmd_dry_run(args, self.config)

    def test_schema_order_and_aggregation(self):
        compare = runpy.run_path(str(aws.ROOT / 'experiments/aws-mantis-integration/compare.py'))['check_run']
        config_path = self.root / 'config.yaml'
        shutil.copyfile(aws.ROOT / 'configs/mantis-aws-smoke.yaml', config_path)
        cfg = lib.load_config(config_path)
        binary = self.root / 'artifacts/flow_distributed'
        binary.parent.mkdir()
        binary.write_bytes(b'fixture')
        run = dict(schema_version=1, status='completed', run_id='review', source_commit='source',
                   config_sha256=lib.sha256_file(config_path), binary_sha256=lib.sha256_file(binary),
                   expected_epochs=lib.expected_epochs(cfg), packages={'A': cfg['packages']['A_sha256']},
                   settings=lib.benchmark_settings(cfg), cpu_affinity={'worker': 1, 'coordinator': 0})
        for epoch in run['expected_epochs']:
            epoch['run_id'] = 'review'
            out = lib.expected_epoch_path(self.root, epoch)
            out.mkdir(parents=True)
            qps = 99 if epoch['phase'] == 'warmup' else 12
            metrics = out / 'metrics.txt'
            metrics.write_text(f"backend {epoch['arm']}\nqueries 16\nthroughput_qps {qps}\n")
            for role in ('worker', 'coordinator'):
                (out / f'{role}.usage').write_text('peak_rss_kib 10\nuser_s 1\nsystem_s 0\ncpu_percent 45%\n')
            result = dict(**epoch, status='verified', source_commit='source', schema_version=1,
                          package_sha256=run['packages']['A'], config_sha256=run['config_sha256'],
                          binary_sha256=run['binary_sha256'], oracle_mismatches=0, vote_sha256='1'*64,
                          cells_sha256='2'*64, queries=16, worker_cpu=1, coordinator_cpu=0,
                          metrics=lib.parse_metrics(metrics), throughput_qps=qps, batch_ms_p50_p95_p99=[1, 2, 3],
                          worker_ready_rss_bytes=10, index_open_ns=None, serialize_ns=0, deserialize_ns=0,
                          worker_usage=lib.parse_usage(out/'worker.usage'), coordinator_usage=lib.parse_usage(out/'coordinator.usage'))
            lib.write_json_atomic(out/'verified.json', result)
        lib.write_json_atomic(self.root/'run.json', run)
        report = compare(self.root)
        arm = report['by_cell']['A/k1-b16']['arms']['Mt']
        self.assertEqual(arm['throughput_qps']['median'], 12)
        self.assertEqual(arm['batch_ms_p95']['median'], 2)
        metrics.write_text('backend invalid')
        with self.assertRaisesRegex(ValueError, 'raw metrics mismatch'):
            compare(self.root)
        (out/'verified.json').unlink()
        with self.assertRaisesRegex(ValueError, 'missing verified epoch'):
            compare(self.root)
        run['expected_epochs'].pop()
        lib.write_json_atomic(self.root/'run.json', run)
        with self.assertRaisesRegex(ValueError, 'incorrect matrix'):
            compare(self.root)

    def test_single_instance_controller_lifecycle(self):
        self.config['run'].update(launch_enabled=True, project_tag='test')
        binary = self.root / 'flow_distributed'
        binary.write_bytes(b'test')
        record = {**self.record, 'config_sha256': lib.sha256_file(aws.DEFAULT_CONFIG),
                  'expected_binary_sha256': lib.sha256_file(binary),
                  'deadlines': aws._deadlines(self.config)}
        args = Namespace(run_id='review', authorized_run_id='review', build_manifest=self.root/'build.json',
                         expected_binary_sha=record['expected_binary_sha256'], skip_aws=False,
                         allow_dirty=False, config=aws.DEFAULT_CONFIG, package_dir=[], no_wait=False,
                         allow_incomplete=False)
        ledger = self.root / 'ledger'
        actions = []
        def checkpoint(name, result=None):
            def call(*args, **kwargs):
                actions.append(name)
                return result
            return call
        with ExitStack() as stack:
            def mock(name, **kwargs):
                return stack.enter_context(patch.object(aws, name, **kwargs))
            mock('preflight', return_value=record)
            mock('_ledger', return_value=ledger)
            mock('_aws', side_effect=[Mock(stdout='{"KeyCount":0}'), Mock(), Mock(), Mock(stdout='[]')])
            mock('upload_inputs', side_effect=checkpoint('publish'))
            mock('expiry_target', return_value=('version', 'role'))
            mock('arm_cloud_deadline', side_effect=checkpoint('cloud expiry', 'schedule'))
            mock('_start_watchdog', side_effect=checkpoint('local expiry', Mock(pid=1)))
            mock('launch_once', side_effect=checkpoint('launch', {'Instances': [self.instance]}))
            mock('_wait_running', return_value=self.instance)
            mock('_wait_completion', side_effect=checkpoint('terminal', {'status': 'completed'}))
            mock('_describe_run', side_effect=[[], [self.instance], [{**self.instance, 'State': {'Name': 'terminated'}}]])
            mock('collect', side_effect=checkpoint('collect'))
            self.assertEqual(aws.cmd_launch(args, self.config), 0)
        self.assertEqual(actions, ['publish', 'cloud expiry', 'local expiry', 'launch', 'terminal', 'collect'])
        self.assertTrue((ledger/'watchdog.cancel').is_file())
        self.assertEqual(lib.read_json(ledger/'cleanup.json')['states'], {'i-1': 'terminated'})

    def test_transfer_integrity_and_partial_publication(self):
        source = self.root / 'remote-output'
        source.mkdir()
        self.record['instance_id'] = 'i-1'
        run = {**self.record, 'binary_sha256': 'binary', 'status': 'completed',
               'host': {'instance': {'instanceId': 'i-1'}}}
        lib.write_json_atomic(source / 'run.json', run)
        sums = source / 'SHA256SUMS'
        sums.write_text(lib.sha256_file(source / 'run.json') + '  run.json\n')
        marker = source / 'terminal.json'
        lib.write_json_atomic(marker, {'run_id': 'review', 'status': 'completed', 'manifest_sha256': lib.sha256_file(sums)})
        def download(command, what):
            shutil.copytree(source, command[-2], dirs_exist_ok=True)
        with patch.object(aws, '_upload', side_effect=download):
            self.assertEqual(aws.collect(self.record, self.config, no_compare=True)['status'], 'completed')
            (source / 'run.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError, 'hash mismatch'):
                aws.collect(self.record, self.config)

            marker.unlink()
            with self.assertRaisesRegex(RuntimeError, 'incomplete run'):
                aws.collect(self.record, self.config)

    def test_published_input_inventory_uses_wire_names(self):
        source = self.root/'original-name'
        source.mkdir()
        (source/'package.json').write_text('fixture')
        scratch = self.root/'scratch'
        scratch.mkdir()
        # Exercise the actual shallow checkout/archive and checksum production.
        record = {**self.record, '_tmp': str(scratch), 'source_commit': aws._git('rev-parse', 'HEAD'),
                  'source_branch': aws._git('rev-parse', '--abbrev-ref', 'HEAD')}
        if record['source_branch'] == 'HEAD':
            self.skipTest('publisher requires a named local branch')
        def cloud(args, **kwargs):
            if '-' in args:
                return Mock(stdout=(scratch/'SHA256SUMS').read_text())
            return Mock()
        with patch.object(aws, '_aws', side_effect=cloud), patch.object(aws, '_upload'):
            aws.upload_inputs(record, self.config, {'A': source}, aws.DEFAULT_CONFIG, self.root/'build.json')
        self.assertEqual((scratch/'SHA256SUMS').read_text(),
                         f"{lib.sha256_file(source/'package.json')}  pkg-A/package.json\n")
        self.assertEqual(record['code_sha256'], lib.sha256_file(scratch/'repo.tar.gz'))
        self.assertEqual(record['input_sha256'], lib.sha256_file(scratch/'SHA256SUMS'))
