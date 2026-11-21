"""Tests for the experiment cache: keys, modes, atomic writes, exact parallel prediction, and cached
strategies giving exactly the results of uncached ones (with and without the detector monitor)."""
import json
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from drift_detection.drift_psi import fit_reference
from pipeline.classifier import BaselineClassifier
from pipeline.mixed_windows import WindowSettings
from pipeline.run_cache import MODE_ENV, RunCache, array_digest, key_for
from pipeline.update_policies import AlarmPolicy, DetectorMonitor, bins_for
from pipeline.update_strategies import (STRATEGIES, BaseForest, build_plan, forest_probability, make_strategy,
                                        run_strategy)

try:                                    # `unittest discover -s tests` puts tests/ on sys.path
    from test_update_strategies import PHASES, group
except ImportError:                     # `python3 -m unittest tests.test_run_cache`
    from tests.test_update_strategies import PHASES, group

NAMES = ['f0', 'f1', 'f2']
VOLATILE = {'seconds', 'wall_seconds', 'cache'}


def stable(log):
    return [{k: v for k, v in update.items() if k not in VOLATILE} for update in log]


class TempDir(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)


class KeysAndStoreTest(TempDir):
    def test_array_digest_covers_values_dtype_shape_and_order(self):
        a = np.arange(12, dtype=np.float32).reshape(4, 3)
        self.assertEqual(array_digest(a), array_digest(a.copy()))
        self.assertEqual(array_digest(a), array_digest(np.asfortranarray(a)))     # same values, other layout
        changed = a.copy()
        changed[2, 1] += 1e-3
        for other in (changed, a.astype(np.float64), a.reshape(3, 4), a[::-1], a[:3]):
            self.assertNotEqual(array_digest(a), array_digest(other))
        self.assertNotEqual(array_digest(np.zeros((0, 3))), array_digest(np.zeros((0, 4))))
        with self.assertRaises(TypeError):
            array_digest(np.array(['a', 'b'], dtype=object))

    def test_keys_change_with_any_part_and_reject_non_json(self):
        self.assertEqual(key_for('k', {'a': 1, 'b': [1, 2]}), key_for('k', {'b': [1, 2], 'a': 1}))
        self.assertNotEqual(key_for('k', {'a': 1}), key_for('k', {'a': 2}))
        self.assertNotEqual(key_for('k', {'a': 1}), key_for('other', {'a': 1}))
        with self.assertRaises(TypeError):
            key_for('k', {'a': np.float32(1)})
        with self.assertRaises(ValueError):
            key_for('k', {'a': float('nan')})

    def test_modes(self):
        value = np.arange(3.0)
        use = RunCache(self.root, 'use')
        use.put_array('proba', 'ab' * 32, value)
        np.testing.assert_array_equal(use.get_array('proba', 'ab' * 32), value)
        self.assertIsNone(RunCache(self.root, 'refresh').get_array('proba', 'ab' * 32))   # refresh never reads
        off = RunCache(self.root / 'off', 'off')
        off.put_array('proba', 'cd' * 32, value)
        off.put_record('fit', 'cd' * 32, {'x': 1})
        self.assertFalse((self.root / 'off').exists())                                  # off never writes
        self.assertIsNone(off.get_array('proba', 'ab' * 32))
        with self.assertRaises(ValueError):
            RunCache(self.root, 'sometimes')
        with patch.dict(os.environ, {MODE_ENV: 'off'}):
            self.assertEqual(RunCache(self.root).mode, 'off')

    def test_unreadable_or_mismatched_entries_are_misses_and_get_rewritten(self):
        cache = RunCache(self.root, 'use')
        key = 'ef' * 32
        cache.put_array('proba', key, np.arange(4.0))
        self.assertIsNone(cache.get_array('proba', key, length=5))                      # wrong length
        path = self.root / 'proba' / key[:2] / f'{key}.npy'
        path.write_bytes(path.read_bytes()[:-8])                                         # truncated
        self.assertIsNone(cache.get_array('proba', key))
        cache.put_array('proba', key, np.arange(4.0))
        np.testing.assert_array_equal(cache.get_array('proba', key), np.arange(4.0))
        cache.put_record('fit', key, {'nodes': 3})
        record = self.root / 'fit' / key[:2] / f'{key}.json'
        record.write_text(json.dumps({'nodes': 3, 'key': 'something else'}))           # not this key's record
        self.assertIsNone(cache.get_record('fit', key))
        self.assertGreaterEqual(cache.counts['proba unreadable'], 2)

    def test_a_failed_write_leaves_no_entry_and_no_temporary_file(self):
        cache = RunCache(self.root, 'use')

        def failing(stream):
            stream.write(b'partial')
            raise RuntimeError('disk full')

        with self.assertRaises(RuntimeError):
            cache._write(self.root / 'proba' / 'xx' / 'entry.npy', failing)
        self.assertEqual(list((self.root / 'proba' / 'xx').iterdir()), [])


class ForestProbabilityTest(unittest.TestCase):
    def test_threads_and_chunks_give_scikit_learns_single_threaded_result_bit_for_bit(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(3000, 4)).astype(np.float32)
        y = (X[:, 0] + rng.normal(size=3000) > 0).astype(int)
        model = RandomForestClassifier(n_estimators=40, max_features=2, random_state=1).fit(X, y)
        model.set_params(warm_start=True, n_estimators=50)
        model.fit(X[:500], y[:500])                                    # a warm-started forest, as incremental
        model.set_params(n_jobs=1)
        expected = model.predict_proba(X)
        for n_jobs in (1, 2, 4, -1):
            for chunk in (64 * 2**20, 4096):                          # one chunk, and chunks of ~5 rows
                with self.subTest(n_jobs=n_jobs, chunk=chunk):
                    got = forest_probability(model, X, n_jobs, max_chunk_bytes=chunk)
                    self.assertEqual(got.dtype, expected.dtype)
                    self.assertTrue(np.array_equal(got, expected))


def save_base(path, X, y, random_state=0):
    classifier = BaselineClassifier(random_state=random_state, n_estimators=5)
    classifier.model = RandomForestClassifier(n_estimators=5, max_depth=6, random_state=random_state).fit(X, y)
    classifier.feature_names = tuple(NAMES)
    classifier.training_seconds = 0.0
    classifier.app_partition_signature = {'dataset_sha256': 'test', 'training_apps_sha256': 'test'}
    classifier.save(path)
    return path


class CachedStrategyTest(TempDir):
    """The same plan replayed without a cache, with the cache off, cold, and warm."""

    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(0)
        self.replay = group(rng, [(40, 100, 0.0, 0, 'Benign', 'Old'), (20, 100, 0.0, 0, 'Benign', 'New'),
                                  (20, 100, 3.0, 1, 'Alpha', ''), (10, 100, -3.0, 1, 'Zeta', '')])
        self.train = group(rng, [(30, 100, 0.0, 0, 'Benign', 'Old'), (10, 100, 3.0, 1, 'Alpha', '')])
        self.calibration = group(rng, [(30, 100, 0.0, 0, 'Benign', 'Old'), (10, 100, 3.0, 1, 'Alpha', '')])
        self.settings = WindowSettings(size=200, piece_flows=20, share_min=0.1, share_max=0.3,
                                       decision_threshold=0.5, confidence=0.8)
        self.plan = build_plan(self.replay, self.settings, PHASES, unseen_families=['Zeta'],
                               shifted_benign_sets=['New'], labels_per_batch=40, delay=2, seed=1)
        self.model_path = save_base(self.root / 'base.joblib', self.train.X, self.train.y)
        self.cache_root = self.root / 'cache'

    def monitor(self):
        reference = fit_reference(pd.DataFrame(self.train.X, columns=NAMES), NAMES)
        return DetectorMonitor(reference, bins_for(reference, self.replay.X, NAMES), self.calibration,
                               bins_for(reference, self.calibration.X, NAMES), self.settings, bootstrap_windows=100,
                               alpha=0.05, q_feat=0.99, seed=3, recalibrate=True)

    def replay_with(self, name, mode, *, n_jobs=1, alarm=False, train_y=None):
        """mode None: a fitted model object and no cache (as before caching existed)."""
        if mode is None:
            model, cache = joblib.load(self.model_path).model, None
        else:
            cache = RunCache(self.cache_root, mode)
            model = BaseForest(self.model_path, cache=cache)
        strategy = make_strategy(name, model, new_trees=3, n_jobs=n_jobs, cache=cache)
        probabilities = []
        monitor = self.monitor() if alarm else None
        rows, log, timing = run_strategy(strategy, self.plan, self.replay, self.train.X,
                                         self.train.y if train_y is None else train_y, threshold=0.5,
                                         interval=None if alarm else 4, policy=AlarmPolicy(2) if alarm else None,
                                         monitor=monitor, probabilities=probabilities)
        return {'rows': rows, 'log': log, 'timing': timing, 'probabilities': np.concatenate(probabilities),
                'strategy': strategy, 'monitor': monitor}

    def assert_same(self, a, b):
        self.assertEqual(a['rows'], b['rows'])
        self.assertEqual(stable(a['log']), stable(b['log']))
        self.assertTrue(np.array_equal(a['probabilities'], b['probabilities']))

    def test_cached_runs_equal_uncached_runs_and_a_warm_run_fits_and_loads_nothing(self):
        fits = []
        original = RandomForestClassifier.fit

        def counting_fit(model, *args, **kwargs):
            fits.append(1)
            return original(model, *args, **kwargs)

        for name in STRATEGIES:
            with self.subTest(strategy=name):
                reference = self.replay_with(name, None)
                self.assert_same(reference, self.replay_with(name, 'off'))
                cold = self.replay_with(name, 'use')
                self.assert_same(reference, cold)
                fits.clear()
                with patch.object(RandomForestClassifier, 'fit', counting_fit):
                    warm = self.replay_with(name, 'use')
                self.assert_same(reference, warm)
                self.assertEqual(fits, [])                                     # nothing refitted
                self.assertEqual(warm['strategy'].materializations, 0)          # the forest was never loaded
                self.assertEqual(warm['strategy'].tree_nodes(), reference['strategy'].tree_nodes())
                if name in ('incremental', 'full_retrain'):
                    performed = [u for u in warm['log'] if u['training_rows']]
                    self.assertTrue(performed and all(u['cache'] == 'reused' for u in performed))
                    # Training seconds of reused fits are the recorded ones.
                    self.assertEqual([u['seconds'] for u in warm['log']], [u['seconds'] for u in cold['log']])

    def test_threaded_prediction_and_refresh_give_identical_results(self):
        reference = self.replay_with('full_retrain', None)
        self.assert_same(reference, self.replay_with('full_retrain', 'use', n_jobs=4))
        refreshed = self.replay_with('full_retrain', 'refresh', n_jobs=2)
        self.assert_same(reference, refreshed)
        self.assertTrue(all(u['cache'] == 'fitted' for u in refreshed['log'] if u['training_rows']))

    def test_with_the_detector_monitor_and_alarm_policy(self):
        for name in ('full_retrain', 'incremental', 'retune_threshold'):
            with self.subTest(strategy=name):
                reference = self.replay_with(name, None, alarm=True)
                self.assertTrue(any(r['detector']['alarm'] for r in reference['rows']))
                cold = self.replay_with(name, 'use', alarm=True)
                warm = self.replay_with(name, 'use', alarm=True)
                for run in (cold, warm):
                    self.assert_same(reference, run)
                    self.assertEqual(asdict(run['monitor'].thresholds), asdict(reference['monitor'].thresholds))
                self.assertEqual(warm['strategy'].materializations, 0)

    def test_changed_training_labels_are_never_served_by_old_fits(self):
        self.replay_with('full_retrain', 'use')
        flipped = self.train.y.copy()
        flipped[0] = 1 - flipped[0]
        reference = self.replay_with('full_retrain', None, train_y=flipped)
        changed = self.replay_with('full_retrain', 'use', train_y=flipped)
        self.assert_same(reference, changed)
        self.assertTrue(all(u['cache'] == 'fitted' for u in changed['log'] if u['training_rows']))

    def test_code_changes_make_old_fits_unreachable(self):
        self.replay_with('full_retrain', 'use')
        with patch('pipeline.update_strategies.source_digest', return_value='edited code'):
            again = self.replay_with('full_retrain', 'use')
        self.assertTrue(all(u['cache'] == 'fitted' for u in again['log'] if u['training_rows']))

    def test_a_rebuilt_forest_must_match_its_record(self):
        self.replay_with('full_retrain', 'use')
        for record in (self.cache_root / 'fit').rglob('*.json'):
            data = json.loads(record.read_text())
            data['nodes'] += 1
            record.write_text(json.dumps(data))
        for entry in (self.cache_root / 'proba').rglob('*.npy'):                # force predictions to be recomputed
            entry.unlink()
        with self.assertRaisesRegex(RuntimeError, 'does not match the recorded'):
            self.replay_with('full_retrain', 'use')

    def test_unseeded_forests_are_never_reused(self):
        path = self.root / 'unseeded.joblib'
        classifier = joblib.load(self.model_path)
        classifier.model.set_params(random_state=None)
        joblib.dump(classifier, path)
        self.model_path = path
        run = self.replay_with('full_retrain', 'use')
        self.assertTrue(all(u['cache'] == 'fitted' for u in run['log'] if u['training_rows']))
        self.assertFalse((self.cache_root / 'fit').exists())                    # no fit was recorded
        self.assertIsNone(run['strategy'].fingerprint)                         # later predictions are not cached

    def test_base_forest_description_and_template(self):
        cache = RunCache(self.cache_root, 'use')
        described = BaseForest(self.model_path, cache=cache)
        with patch('pipeline.update_strategies.BaselineClassifier.load', side_effect=AssertionError('loaded')):
            from_record = BaseForest(self.model_path, cache=RunCache(self.cache_root, 'use'))   # no load needed
        self.assertEqual(from_record.info, described.info)
        self.assertEqual(from_record.feature_names, tuple(NAMES))
        loaded = joblib.load(self.model_path).model
        self.assertEqual(from_record.template().get_params(), loaded.get_params())


if __name__ == '__main__':
    unittest.main()
