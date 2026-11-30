"""M4 retraining on the shared coordinator (CESNET workload fixture): policies, full refit, the gate's accepted and
rejected transitions, label leakage, validation isolation, recalibration and determinism. B0 / B1 equivalence is in
tests/test_coordinator_cesnet.py and tests/test_psi_monitor.py (unchanged)."""
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from drift_detection import drift_psi
from pipeline.kernel import adapt, frozen, monitor
from pipeline.kernel.adapters import hash_partition
from pipeline.kernel.contracts import ContractError
from pipeline.kernel.model import MulticlassForest
from pipeline.workload import generate
from pipeline.workload.ingest import open_stream
from pipeline.workload.reader import Workload
from pipeline.workload.source import HDF5DaySource
from tests.test_coordinator_cesnet import MODEL, RUN
from tests.test_workload_generator import small_spec, write_fixture

DRIFT = {'alpha': 0.05, 'q_feat': 0.99, 'confidence': 0.8, 'calibration': {'windows': 40, 'seed': 0},
         'recalibration_holdout_check': True}
RETRAIN = {'kind': 'full_refit', 'cooldown_batches': 4, 'schedule': {'interval_batches': None},
           'random_matched': {'count': None, 'seed': 0, 'min_gap': None}, 'oracle': {'lag_batches': 0},
           'selection': {'kind': 'base_plus_released', 'max_released_rows': None}, 'cache_base': False,
           'keep_published': True, 'keep_training_ids': True}
GATE = {'min_validation_flows': 10, 'min_clusters': 3, 'min_macro_f1_gain': 0.01, 'max_class_recall_loss': 0.05,
        'min_class_support': 5, 'confidence': 0.9, 'n_boot': 200, 'seed': 0, 'cluster': 'origin_batch'}
LABELS = {'backend': 'memory', 'validation_fraction': 0.3}


def arm(trigger, *, drift='passive', withhold=False, gate=False):
    components = {'inference': True, 'labels': True,
                  'retraining': {'enabled': True, 'trigger': trigger, 'withhold_validation': withhold},
                  'validation': {'enabled': gate}}
    if drift:
        components['drift'] = {'enabled': True, 'mode': drift}
    return components


B2 = arm('schedule')
B3 = arm('drift', drift='active')
B4U = arm('drift', drift='active', withhold=True)
B4 = arm('drift', drift='active', withhold=True, gate=True)
BORC = arm('oracle_onset', drift=None)


@unittest.skipUnless(importlib.util.find_spec('tables'), 'PyTables not installed')
class RetrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        write_fixture(cls.tmp / 'x.h5')
        with HDF5DaySource(cls.tmp / 'x.h5') as src:
            generate.build(small_spec(), src, cls.tmp / 'w')
            generate.build(small_spec(scenario={'kind': 'app_holdout', 'fold': 0, 'onset_day': 'D20211013'}), src,
                           cls.tmp / 's1')
        cls.w = Workload(cls.tmp / 'w')
        cls.model = frozen.train(cls.tmp / 'w', MODEL, cls.tmp / 'artifacts')
        cls.forest, cls.record = frozen._load_model(cls.model['path'], cls.w)
        cls.names = cls.w.feature_columns('B')
        cls.cal = monitor.calibrate(cls.w, cls.forest, cls.record, DRIFT, cls.tmp / 'artifacts')
        cls.updaters = {}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def online(self, name, components, retraining=None, gate=None, workload=None, model=None, runtime=None,
               monitor_dir=None):
        out = self.tmp / name
        out.mkdir()
        captured = {}
        original = adapt.build

        def build(*args, **kw):
            result = original(*args, **kw)
            captured['updater'], captured['policy'] = result[1], result[0]
            return result
        adapt.build = build
        try:
            record = frozen.online(workload or self.tmp / 'w', (model or self.model)['path'], out, RUN,
                                   components=components, labels_cfg=LABELS,
                                   monitor_dir=monitor_dir or self.cal['path'], drift_cfg=DRIFT,
                                   retraining_cfg={**RETRAIN, **(retraining or {})},
                                   validation_cfg={'criteria': {**GATE, **(gate or {})}}, runtime=runtime)
        finally:
            adapt.build = original
        self.updaters[name] = captured
        return out, record

    def events(self, out):
        return [json.loads(line) for line in (out / 'events.jsonl').read_text().splitlines()]

    # ---------------------------------------------------------------- policies (pure)

    def test_random_matched_is_deterministic_and_respects_the_gap(self):
        a = adapt.random_matched(5, 3, 40, 4, seed=7)
        self.assertEqual(a, adapt.random_matched(5, 3, 40, 4, seed=7))
        self.assertNotEqual(a, adapt.random_matched(5, 3, 40, 4, seed=8))
        self.assertEqual(len(a), 5)
        self.assertTrue(all(3 <= t <= 40 for t in a))
        self.assertTrue(all(b - a_ >= 4 for a_, b in zip(a, a[1:])))
        with self.assertRaises(ValueError):
            adapt.random_matched(20, 0, 10, 4, seed=0)
        self.assertEqual(adapt.random_matched(0, 0, 10, 4, seed=0), [])

    def test_day_boundaries(self):
        schedule = np.array([[0, 0, 0, 1, 0], [1, 0, 0, 1, 1], [2, 1, 0, 1, 2], [3, 2, 0, 1, 3], [4, 2, 0, 1, 4]])
        self.assertEqual(adapt.day_boundaries(schedule), [1, 2])

    # ---------------------------------------------------------------- refit semantics

    def test_refit_without_released_labels_reproduces_the_initial_model(self):
        """Full refit = the initial training procedure on base + released rows; with no released rows it must
        reproduce the deployed artifact (same data order, hyperparameters and seed)."""
        _, X, y = self.w.offline_role('TRAIN', self.names, 'CATEGORY', max_rank=MODEL['train_rows'])
        settings = self.record['settings']
        refit = MulticlassForest(self.w.label_space('CATEGORY'), random_state=settings['seed'],
                                 n_estimators=settings['n_estimators'], n_jobs=1, **settings['params'])
        refit.fit_frame(pd.DataFrame(X, columns=self.names), y)
        for batch in open_stream(self.w, self.names):
            frame = pd.DataFrame(batch.X, columns=self.names)
            np.testing.assert_array_equal(refit.predict_proba_global(frame), self.forest.predict_proba_global(frame))

    def test_b2_updates_at_day_boundaries_and_deployed_models_predict_the_following_batches(self):
        out, record = self.online('b2', B2)
        events = self.events(out)
        boundaries = adapt.day_boundaries(self.w.schedule)
        log = record['coordinator']['updates']
        self.assertEqual([e['after_batch'] for e in log], boundaries)
        deployed = [e for e in log if e.get('deployed')]
        self.assertGreater(len(deployed), 0)
        versions = record['coordinator']['model_versions']
        self.assertEqual(len(versions), len(deployed) + 1)
        predictions = np.load(out / 'predictions.npy')
        for v in versions[1:]:
            model = MulticlassForest.load(out / 'models' / f"v{v['version']}" / 'model.joblib')
            for e in events:
                if e['model_version'] != v['version']:
                    continue
                batch = next(b for b in open_stream(self.w, self.names) if b.t == e['t'])
                expected, _ = model.predict_global(pd.DataFrame(batch.X, columns=self.names))
                np.testing.assert_array_equal(predictions[batch.offset:batch.offset + len(batch.row_uid)], expected)
            self.assertEqual(v['from_batch'], next(e['after_batch'] for e in log if e['model_version_after'] ==
                                                   v['version']) + 1)
        # the passive monitor recalibrated once per deployed update, with PSI thresholds unchanged
        self.assertEqual(len(record['adaptation']['recalibrations']), len(deployed))

    def test_no_label_leaks_and_full_refit_uses_all_released_labels_without_a_gate(self):
        _, record = self.online('b3', B3)
        updater = self.updaters['b3']['updater']
        delay = self.w.spec['labels']['delay_batches']
        self.assertTrue(updater.training_ids)
        for (t, uid, origin), entry in zip(updater.training_ids, [e for e in record['coordinator']['updates']
                                                                  if e['training_rows']]):
            self.assertLessEqual(int(origin.max()), t - delay)              # only labels released by t
            self.assertEqual(entry['costs']['training_rows']['released'], len(uid))
            self.assertEqual(entry['labels_released'], len(uid))            # B3: every released label
        val = hash_partition(self.w.spec['labels']['seed'], 0.3)
        self.assertTrue(val(updater.training_ids[-1][1], None).any())       # no gate: validation share is used

    def test_b4u_and_b4_never_train_on_validation_labels(self):
        val = hash_partition(self.w.spec['labels']['seed'], 0.3)
        for name, components in (('b4u', B4U), ('b4_iso', B4)):
            _, record = self.online(name, components, gate={'min_macro_f1_gain': -1.0, 'max_class_recall_loss': 1.0,
                                                            'confidence': None})
            updater = self.updaters[name]['updater']
            self.assertTrue(updater.training_ids, name)
            for _, uid, _ in updater.training_ids:
                self.assertFalse(val(uid, None).any(), name)
            if name == 'b4_iso':
                for d in updater.decisions:
                    if 'validation_flows' in d.get('counts', {}):
                        self.assertGreater(d['counts']['validation_flows'], 0)

    def test_rejected_candidates_never_change_the_active_model(self):
        out, record = self.online('b4_reject', B4, gate={'min_macro_f1_gain': 0.99})
        log = record['coordinator']['updates']
        fitted = [e for e in log if e['training_rows'] > 0]
        self.assertTrue(fitted, 'the gate must have fitted and judged at least one candidate')
        self.assertFalse(any(e.get('deployed') for e in log))
        self.assertEqual(len(record['coordinator']['model_versions']), 1)
        self.assertFalse((out / 'models').exists())
        _, b0 = self.online_b0('b0_for_reject')
        self.assertEqual(record['trace']['prediction_digest'], b0['trace']['prediction_digest'])
        self.assertEqual({e['model_version'] for e in self.events(out)}, {0})
        self.assertEqual(record['adaptation']['recalibrations'], [])

    def test_accepted_candidates_bump_the_version_and_restart_the_cooldown(self):
        _, record = self.online('b4_accept', B4, gate={'min_macro_f1_gain': -1.0, 'max_class_recall_loss': 1.0,
                                                       'confidence': None})
        log = record['coordinator']['updates']
        deployed = [e for e in log if e.get('deployed')]
        self.assertTrue(deployed)
        self.assertEqual(len(record['coordinator']['model_versions']), 1 + len(deployed))
        for a, b in zip(deployed, deployed[1:]):
            self.assertGreaterEqual(b['after_batch'] - a['after_batch'], RETRAIN['cooldown_batches'])

    def test_cooldown_after_attempt_spaces_rejected_fits(self):
        _, default = self.online('b4_cd_default', B4, gate={'min_macro_f1_gain': 0.99})
        _, attempt = self.online('b4_cd_attempt', B4, retraining={'cooldown_after': 'attempt'},
                                 gate={'min_macro_f1_gain': 0.99})
        fits = lambda r: [e['after_batch'] for e in r['coordinator']['updates'] if e['training_rows'] > 0]
        self.assertTrue(fits(attempt))
        self.assertTrue(all(b - a >= RETRAIN['cooldown_batches'] for a, b in zip(fits(attempt), fits(attempt)[1:])))
        self.assertGreaterEqual(len(fits(default)), len(fits(attempt)))
        self.assertEqual(attempt['adaptation']['cooldown_after'], 'attempt')

    def test_delay_and_cooldown_in_synthetic_days(self):
        from pipeline.kernel.labels import days_to_batches
        delay = days_to_batches(0.5, self.w.schedule)
        cooldown = days_to_batches(1.0, self.w.schedule)
        self.assertNotEqual(delay, self.w.spec['labels']['delay_batches'])
        out = self.tmp / 'days'
        out.mkdir()
        record = frozen.online(self.tmp / 'w', self.model['path'], out, RUN, components=B3,
                               labels_cfg={**LABELS, 'delay_days': 0.5}, monitor_dir=self.cal['path'], drift_cfg=DRIFT,
                               retraining_cfg={**RETRAIN, 'cooldown_days': 1.0})
        self.assertEqual(record['coordinator']['label_store']['delay_batches'], delay)
        self.assertEqual(record['adaptation']['cooldown_batches'], cooldown)
        self.assertEqual(record['adaptation']['delay_batches'], delay)
        events = [json.loads(x) for x in (out / 'events.jsonl').read_text().splitlines()]
        first = next(e['t'] for e in events if e.get('labels_released'))
        self.assertEqual(first, delay)                       # the labels of batch 0 arrive after `delay` batches
        for e in record['coordinator']['updates']:
            if e['training_rows']:
                self.assertLessEqual(e['newest_labelled_batch'], e['after_batch'] - delay)
        deployed = [e['after_batch'] for e in record['coordinator']['updates'] if e.get('deployed')]
        self.assertTrue(all(b - a >= cooldown for a, b in zip(deployed, deployed[1:])))

    def test_suspension_after_a_failed_recalibration(self):
        class Policy:
            name = 'alarm'
            def opportunity(self, t, signals):
                return bool(signals['alarm'])
            def done(self, t, performed):
                pass
        class Monitor:
            recalibrations = []
        monitor = Monitor()
        policy = adapt.SuspendOnFailedRecalibration(Policy(), monitor, limit=0.075)
        self.assertTrue(policy.opportunity(1, {'alarm': True}))
        monitor.recalibrations.append({'holdout_null_check': {'rate': 0.05}})       # passes
        self.assertTrue(policy.opportunity(2, {'alarm': True}))
        monitor.recalibrations.append({'holdout_null_check': {'rate': 0.13, 'cp_upper_95': 0.18}})   # fails
        self.assertFalse(policy.opportunity(3, {'alarm': True}))
        self.assertFalse(policy.opportunity(4, {'alarm': False}))
        self.assertFalse(policy.opportunity(5, {'alarm': True}))
        info = policy.describe_suspension()
        self.assertEqual((info['suspended_from_batch'], info['alarms_not_acted_on'], info['failed_check']['rate']),
                         (3, 2, 0.13))
        monitor.recalibrations.append({})                                          # no check recorded
        with self.assertRaises(ContractError):
            adapt.SuspendOnFailedRecalibration(Policy(), monitor, 0.075).opportunity(0, {'alarm': True})

    def test_suspension_is_wired_for_alarm_arms(self):
        _, record = self.online('b3_suspend', B3, retraining={'admission': {'holdout_null_max_factor': 1.5,
                                                                            'on_recalibration_failure': 'suspend'}})
        info = record['adaptation']['suspension']
        self.assertEqual(record['adaptation']['on_recalibration_failure'], 'suspend')
        failed = [r for r in record['adaptation']['recalibrations']
                  if r['holdout_null_check']['rate'] > 1.5 * DRIFT['alpha']]
        self.assertEqual(info['suspended_from_batch'] is not None, bool(failed))

    def online_b0(self, name):
        out = self.tmp / name
        out.mkdir()
        return out, frozen.online(self.tmp / 'w', self.model['path'], out, RUN)

    # ---------------------------------------------------------------- recalibration

    def test_recalibration_equals_drift_psi_calibrate_with_the_new_model(self):
        out, record = self.online('b2_recal', B2)
        rec = record['adaptation']['recalibrations'][0]
        model = MulticlassForest.load(out / 'models' / 'v1' / 'model.joblib')
        reference, thresholds, _ = monitor.load(self.cal['path'])
        X, days = monitor.features_only(self.w, 'CAL', self.names)
        _, score = model.predict_global(pd.DataFrame(X, columns=self.names))
        windows = monitor.null_windows(days, self.w.spec['batches']['flows'], DRIFT['calibration']['windows'],
                                       DRIFT['calibration']['seed'])
        null = [monitor.window_stats(reference, monitor.bins(reference, X[w], self.names), score[w], 0.8)
                for w in windows]
        expected = drift_psi.calibrate(reference, null, alpha=0.05, q_feat=0.99)
        self.assertEqual(rec['unc_hi'], expected.unc_hi)
        self.assertEqual(expected.psi_feat, thresholds.psi_feat)            # PSI reference and thresholds fixed
        self.assertIn('holdout_null_check', rec)

    # ---------------------------------------------------------------- controls and determinism

    def test_random_matched_and_oracle_controls(self):
        out, record = self.online('b2r', arm('random_matched'), runtime={'random_matched': {'count': 3}})
        planned = record['adaptation']['random_matched']['batches']
        self.assertEqual(len(planned), 3)
        self.assertEqual([e['after_batch'] for e in record['coordinator']['updates']], planned)
        with self.assertRaises(ContractError):                               # natural drift has no onset
            self.online('borc_natural', BORC)
        s1 = Workload(self.tmp / 's1')
        model = frozen.train(self.tmp / 's1', MODEL, self.tmp / 'artifacts')
        out, record = self.online('borc', BORC, workload=self.tmp / 's1', model=model)
        oracle = record['adaptation']['oracle']
        delay = s1.spec['labels']['delay_batches']
        self.assertEqual(oracle['batches'], [oracle['onset_batch'] + delay])
        self.assertFalse(record['adaptation']['deployable'])
        self.assertEqual([e['after_batch'] for e in record['coordinator']['updates']], oracle['batches'])

    def test_identical_inputs_give_identical_decisions_and_predictions(self):
        runs = [self.online(f'det{i}', B4, gate={'min_macro_f1_gain': 0.0, 'confidence': 0.9})[1] for i in range(2)]
        strip = lambda log: [{k: v for k, v in e.items() if k in ('after_batch', 'action', 'training_rows', 'deployed',
                                                                   'new_labels', 'model_version_after')} for e in log]
        self.assertEqual(strip(runs[0]['coordinator']['updates']), strip(runs[1]['coordinator']['updates']))
        self.assertEqual([e.get('gate') for e in runs[0]['coordinator']['updates']],
                         [e.get('gate') for e in runs[1]['coordinator']['updates']])
        self.assertEqual(runs[0]['trace']['prediction_digest'], runs[1]['trace']['prediction_digest'])
        self.assertEqual(runs[0]['drift']['psi_sha256'], runs[1]['drift']['psi_sha256'])

    def test_budget_rejects_an_oversized_candidate(self):
        model_cfg = {**MODEL, 'seed': 43}
        model = frozen.train(self.tmp / 'w', model_cfg, self.tmp / 'artifacts')
        record_path = Path(model['path']) / 'model.json'
        size = json.loads(record_path.read_text())['memory']['pickle_bytes']
        out = self.tmp / 'budget'
        out.mkdir()
        original = frozen._load_model

        def load(path, w):
            forest, rec = original(path, w)
            rec = {**rec, 'settings': {**rec['settings'], 'max_model_bytes': size // 2}}
            return forest, rec
        frozen._load_model = load
        try:
            record = frozen.online(self.tmp / 'w', model['path'], out, RUN, components=arm('schedule', drift=None),
                                   labels_cfg=LABELS, retraining_cfg=RETRAIN)
        finally:
            frozen._load_model = original
        log = record['coordinator']['updates']
        self.assertTrue(log)
        self.assertTrue(all(e['action'].startswith('rejected: candidate model is') for e in log))
        self.assertEqual(len(record['coordinator']['model_versions']), 1)



@unittest.skipUnless(importlib.util.find_spec('tables'), 'PyTables not installed')
class RetrainingRunnerTests(unittest.TestCase):
    def test_m4_arms_through_the_runner(self):
        import sys
        import yaml
        from pipeline.bench import record as rec
        from pipeline.bench.registry import expand, resolve
        from pipeline.bench.runner import run_matrix
        from tests.test_bench_runner import SPEC
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_fixture(d / 'x.h5')
            (d / 'spec.json').write_text(json.dumps(SPEC))
            base = {'schema_version': 1, 'family': 'retraining_trigger', 'arm': 'B3',
                    'workload': {'spec': str(d / 'spec.json'), 'source': f"h5:{d / 'x.h5'}"},
                    'model': {'task': 'CATEGORY', 'n_estimators': 3, 'params': {'max_leaf_nodes': 32}},
                    'drift': {'calibration': {'windows': 40, 'seed': 0}},
                    'retraining': {'cooldown_batches': 4},
                    'validation': {'criteria': {'min_validation_flows': 10, 'min_clusters': 3, 'min_class_support': 5,
                                                'n_boot': 200}},
                    'run': {'warmup_batches': 2}, 'execution': {'executor': 'local', 'python': sys.executable},
                    'artifacts': {'root': str(d / 'artifacts')}}
            (d / 'base.yaml').write_text(yaml.safe_dump(base))
            (d / 'm.yaml').write_text(yaml.safe_dump({'schema_version': 1, 'name': 'm4', 'family': 'retraining_trigger',
                                                       'base': str(d / 'base.yaml'), 'arms': ['B0', 'B3', 'B2r', 'B2']}))
            _, cells = expand(d / 'm.yaml', conditions={})
            run_matrix(cells, d / 'results', log=lambda *_: None)
            runs = {c['arm']: json.loads((d / 'results' / c['cell_id'] / 'run.json').read_text()) for c in cells}
            for name, run in runs.items():
                self.assertTrue(run['status']['verified'], (name, run['status']))
            b3, b2r = runs['B3']['adaptation'], runs['B2r']['adaptation']
            self.assertEqual(b2r['update_opportunities']['opportunities'], b3['update_opportunities']['updates_attempted'])
            self.assertEqual(b2r['policy']['random_matched']['matched_from']['arm'], 'B3')
            self.assertIn('vs_frozen', b3['quality'])
            self.assertIn('passed', b3['drift_admission'])
            self.assertFalse(b3['drift_admission']['enforced'])                 # engineering run: recorded only
            self.assertTrue(rec.is_missing(runs['B2']['adaptation']['drift_admission'])
                            or not isinstance(runs['B2']['adaptation']['drift_admission'].get('passed'), bool))
            # identical inputs across arms: one workload, one initial model
            ids = {(r['reproducibility']['workload']['workload_id'], r['reproducibility']['model']['sha256'])
                   for r in runs.values()}
            self.assertEqual(len(ids), 1)
            # aggregation: frozen and retraining arms each give one trace per adaptation identity
            from pipeline.bench.aggregate import aggregate
            summary = aggregate([d / 'results'], d / 'agg')
            self.assertTrue(summary['trace_consistent'])
            # M5 optional keys are validated and change the identity only when set
            from pipeline.bench.registry import ConfigError
            plain = resolve({**base, 'arm': 'B3'}, conditions={})
            days = resolve({**base, 'arm': 'B3', 'labels': {'delay_days': 0.25},
                            'retraining': {'cooldown_batches': 4, 'cooldown_days': 0.5}}, conditions={})
            self.assertNotEqual(plain['cell_id'], days['cell_id'])
            for bad in ({'labels': {'delay_days': 0}}, {'retraining': {'admission': {'on_recalibration_failure': 'x'}}},
                        {'retraining': {'recalibration_holdout_check': False,
                                        'admission': {'holdout_null_max_factor': 1.5,
                                                      'on_recalibration_failure': 'suspend'}}}):
                with self.assertRaises(ConfigError):
                    resolve({**base, 'arm': 'B3', **bad}, conditions={})
            # a final run waits for a frozen pre-registration. The repository's register has been frozen since the
            # final evaluation (2026-11-30), so the refusal is checked against a draft copy, and the real frozen
            # register must no longer block final runs.
            from unittest import mock
            from pipeline.bench import registry
            final_cfg = {**base, 'arm': 'B4', 'family': 'validation_gate', 'purpose': 'final'}
            draft = d / 'preregistration-draft.yaml'
            draft.write_text('status: draft\n')
            with mock.patch.object(registry, 'PREREGISTRATION', draft):
                final = resolve(final_cfg, conditions={})
            self.assertFalse(final['disposition']['runnable'])
            self.assertIn('pre-registration is not frozen', ' '.join(final['disposition']['reasons']))
            admitted = resolve(final_cfg, conditions={})
            self.assertNotIn('pre-registration is not frozen', ' '.join(admitted['disposition']['reasons']))


if __name__ == '__main__':
    unittest.main()
