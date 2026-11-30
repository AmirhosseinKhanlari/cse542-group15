"""End-to-end check of experiments.feature_set_comparison on a tiny synthetic dataset.

Builds a sorted-Parquet-like file, package-identity app groups and a saved 100-tree forest, runs the real
Step 1 experiment (experiments.update_comparison) on them to produce a replay plan, then runs the
feature-set comparison against that Step 1 run. Exercises the real readers, app-group and model checks,
plan verification, the historical baseline check and the snapshot. No real data is needed.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

import pipeline.app_groups as app_groups_module
from experiments import feature_set_comparison as fsc
from experiments import update_comparison
from pipeline import snapshots
from pipeline.app_groups import AppGroups, dataset_sha256
from pipeline.classifier import BaselineClassifier
from pipeline.feature_sets import PUBLISHED_NINE
from pipeline.partitioning import FEATURE_COLUMNS
from pipeline.run_cache import RunCache

NINE = [FEATURE_COLUMNS.index(name) for name in PUBLISHED_NINE]
REPO = Path(__file__).resolve().parent.parent


def captures(prefix, family, collection, count, flows, label, shift):
    return [(f'06_01_2017-{prefix}-{family.lower()}-{prefix}{family}{collection}{i}', family, collection, flows,
             label, shift) for i in range(count)]


class FeatureSetEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.root = Path(cls.tmp.name)
        rng = np.random.default_rng(11)
        spec = {
            'training': captures('trn', 'Benign', 'Old', 12, 80, 0, 0.0) + captures('trn', 'Alpha', '', 4, 80, 1, 1.4)
            + captures('trn', 'Beta', '', 2, 80, 1, 1.0),
            'validation': captures('val', 'Benign', 'Old', 5, 60, 0, 0.0) + captures('val', 'Alpha', '', 2, 60, 1, 1.4),
            'detector_calibration': captures('cal', 'Benign', 'Old', 3, 40, 0, 0.0)
            + captures('cal', 'Alpha', '', 1, 40, 1, 1.4),
            'replay': captures('rep', 'Benign', 'Old', 30, 60, 0, 0.0) + captures('rep', 'Benign', 'New', 10, 60, 0, 0.3)
            + captures('rep', 'Alpha', '', 10, 60, 1, 1.4) + captures('rep', 'Selfmite', '', 2, 200, 1, 0.9),
        }
        shared_package = spec['training'][0][0].rsplit('-', 1)[-1]
        # One validation capture and one excluded capture record a training package.
        spec['validation'].append((f'07_09_2017-val2-benign-{shared_package}', 'Benign', 'Old', 60, 0, 0.0))
        spec['excluded'] = [(f'07_10_2017-exc-benign-{shared_package}', 'Benign', 'Old', 30, 0, 0.0)]
        cls.spec = spec
        frames = []
        for group, items in spec.items():
            for capture, family, collection, flows, label, shift in items:
                X = rng.normal(size=(flows, len(FEATURE_COLUMNS)))
                X[:, NINE[0]] += shift
                X[:, NINE[6]] += shift * 0.5
                X[:, 2] += shift                                   # a column only the 57-feature forest has
                frame = pd.DataFrame(X, columns=FEATURE_COLUMNS)
                frame['y'] = label
                frame['app_id'] = capture
                frame['category'] = 'Adware' if label else 'Benign'
                frame['family'] = family
                frame['benign_set'] = ('Benign' + collection) if not label else 'none'
                frame['is_routine'] = False
                frames.append(frame)
        flows = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=0).reset_index(drop=True)
        flows['timestamp'] = pd.Timestamp('2017-06-01') + pd.to_timedelta(np.arange(len(flows)), unit='s')
        cls.data = root / 'flows_sorted.parquet'
        flows.to_parquet(cls.data, index=False)
        apps = {capture: (family, label, n) for items in spec.values() for capture, family, _, n, label, _ in items}
        groups = AppGroups(*(frozenset(c[0] for c in spec[name]) for name in
                             ('training', 'validation', 'detector_calibration', 'replay')),
                           apps, {'identity_unit': 'package'}, dataset_sha256(cls.data),
                           excluded=frozenset(c[0] for c in spec['excluded']))
        cls.groups_path = groups.save(root / 'app_groups.json')
        n_train = sum(c[3] for c in spec['training'])
        model = BaselineClassifier(random_state=42, n_estimators=100)
        model.fit_batches(groups.training_batches(cls.data, 500), n_train)
        model.app_partition_signature = groups.signature()
        cls.model_path = root / 'model.joblib'
        model.save(cls.model_path)

        base = yaml.safe_load((REPO / 'configs/drift_experiment.yaml').read_text())
        base['inputs'] = {'data': str(cls.data), 'app_groups': str(cls.groups_path), 'model': str(cls.model_path)}
        base['windows']['size'], base['windows']['app_piece_flows'] = 100, 10
        (root / 'base.yaml').write_text(yaml.safe_dump(base))
        update = {'base': str(root / 'base.yaml'),
                  'plan': {'shifted_benign_sets': ['BenignNew'], 'phases': [
                      {'name': 'normal', 'batches': 4, 'unseen_fraction': 0.0, 'benign_shift_fraction': 0.0},
                      {'name': 'selfmite', 'batches': 3, 'unseen_fraction': 1.0, 'benign_shift_fraction': 0.0},
                      {'name': 'benign_shift', 'batches': 3, 'unseen_fraction': 0.0, 'benign_shift_fraction': 1.0}]},
                  'labels': {'delay_batches': 2, 'per_batch': 5}, 'schedule': {'interval_batches': 4},
                  'strategies': {'incremental_new_trees': 3, 'n_jobs': 1}}
        (root / 'update.yaml').write_text(yaml.safe_dump(update))
        cls.step1 = root / 'step1'
        update_comparison.run(root / 'update.yaml', cls.step1, cache=RunCache(root / 'cache', 'off'))
        step1_summary = json.loads((cls.step1 / 'summary.json').read_text())
        cls.keep = step1_summary['strategies']['keep']['overall']['confusion_matrix']

        config = yaml.safe_load((REPO / 'configs/feature_set_comparison.yaml').read_text())
        config['base'] = str(root / 'base.yaml')
        config['step1_run'].update(directory=str(cls.step1), expected_batches=10, expected_flows=1000,
                                   expected_keep_confusion=cls.keep)
        config['fit']['n_jobs'] = 1
        config['comparison']['bootstrap'] = 50
        cls.config_path = root / 'feature_set_comparison.yaml'
        cls.config_path.write_text(yaml.safe_dump(config, sort_keys=False))

        cls.requested = []
        real = app_groups_module.app_batches

        def spy(path, ids, *args, **kwargs):
            cls.requested.append(frozenset(ids))
            return real(path, ids, *args, **kwargs)

        cls.groups = groups
        with patch.object(app_groups_module, 'app_batches', side_effect=spy):
            cls.summary = fsc.run(cls.config_path, root / 'out')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_reads_only_training_validation_and_replay(self):
        allowed = {self.groups.training, self.groups.validation, self.groups.replay}
        self.assertTrue(self.requested)
        self.assertTrue(all(ids in allowed for ids in self.requested))
        self.assertEqual(self.summary['checks']['groups_read'], ['training', 'validation', 'replay'])

    def test_checks_pass(self):
        checks = self.summary['checks']
        self.assertEqual(checks['historical_keep_baseline']['reproduced'], self.keep)
        self.assertTrue(checks['historical_keep_baseline']['batches_identical'])
        self.assertTrue(all(checks['plan_rebuild'].values()))
        self.assertTrue(checks['baseline_refit']['identical_validation_scores'])
        self.assertEqual(self.summary['replay']['plan']['flows'], 1000)
        self.assertEqual(self.summary['replay']['unseen_families'], ['Selfmite'])

    def test_validation_excludes_training_package(self):
        validation = self.summary['validation']
        self.assertEqual(validation['removed_captures'], [self.spec['validation'][-1][0]])
        self.assertEqual(validation['benign']['flows_removed'], 60)
        self.assertEqual(validation['benign']['flows_kept'], 300)
        self.assertEqual(validation['adware']['flows_kept'], 120)
        for name in fsc.MODELS:
            chosen = self.summary['thresholds']['models'][name]['selected']
            self.assertEqual(chosen['benign_flows'], 300)
            self.assertLessEqual(chosen['fp'], 30)

    def test_outputs_and_snapshot(self):
        out = self.root / 'out'
        for name in ('config.yaml', 'base_config.yaml', 'resolved_config.yaml', 'thresholds.json',
                     'validation_scores.npz', 'predictions.npz', 'summary.json', 'report.md', 'snapshot.json'):
            self.assertTrue((out / name).exists(), name)
        manifest = json.loads((out / 'snapshot.json').read_text())
        self.assertEqual(manifest['experiment'], fsc.EXPERIMENT)
        self.assertIn('step1_plan', manifest['inputs'])
        self.assertIn('thresholds.json', manifest['files'])
        frozen = json.loads((out / 'thresholds.json').read_text())
        self.assertEqual(frozen, self.summary['thresholds'])
        for key, model, _ in fsc.ROWS[1:]:
            self.assertEqual(self.summary['results'][key]['threshold'], frozen['models'][model]['selected']['threshold'])
        report = (out / 'report.md').read_text()
        self.assertIn('--config', self.summary['provenance']['rerun_command'])
        self.assertIn(self.summary['provenance']['rerun_command'], report)
        with np.load(out / 'predictions.npz') as stored:
            self.assertEqual(len(stored['forest_9']), 1000)
            with np.load(self.step1 / 'replay_plan.npz') as plan:
                np.testing.assert_array_equal(stored['rows'], plan['rows'])

    def test_rerun_is_identical_and_mismatch_stops(self):
        again = self.root / 'out_again'
        fsc.run(self.config_path, again)
        differences, _ = snapshots.compare(self.root / 'out', again)
        self.assertEqual(differences, [], "\n".join(differences))
        config = yaml.safe_load(self.config_path.read_text())
        (tn, fp), (fn, tp) = self.keep
        config['step1_run']['expected_keep_confusion'] = [[tn + 1, fp - 1], [fn, tp]]
        bad = self.root / 'bad.yaml'
        bad.write_text(yaml.safe_dump(config, sort_keys=False))
        with self.assertRaises(fsc.HistoricalBaselineMismatch):
            fsc.run(bad, self.root / 'out_bad')
        self.assertFalse((self.root / 'out_bad').exists())


if __name__ == '__main__':
    unittest.main()
