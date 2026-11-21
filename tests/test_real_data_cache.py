"""Opt-in integration test on a small slice of the real data: cached runs equal the uncached run.

Skipped unless CSE542_INTEGRATION=1 and the local dataset, app groups and base model exist. It loads
the real training and replay groups and the real base forest, replays a 12-batch plan (normal,
Selfmite, benign shift) with every strategy, and full retrains on every 20th training flow so each
refit takes about a second. About 1-2 minutes:

    CSE542_INTEGRATION=1 python3 -m unittest tests.test_real_data_cache
"""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.app_groups import AppGroups
from pipeline.experiment_config import DEFAULT_UPDATE_CONFIG, load_update_config
from pipeline.mixed_windows import WindowSettings
from pipeline.reserve import ReservedDataError
from pipeline.run_cache import RunCache
from pipeline.update_strategies import STRATEGIES, BaseForest, build_plan, load_group, make_strategy, run_strategy

ENABLED = os.environ.get('CSE542_INTEGRATION') == '1'
VOLATILE = {'seconds', 'wall_seconds', 'cache'}
PHASES = [{'name': 'normal', 'batches': 6, 'unseen_fraction': 0.0, 'benign_shift_fraction': 0.0},
          {'name': 'selfmite', 'batches': 3, 'unseen_fraction': 1.0, 'benign_shift_fraction': 0.0},
          {'name': 'benign_shift', 'batches': 3, 'unseen_fraction': 0.0, 'benign_shift_fraction': 1.0}]


@unittest.skipUnless(ENABLED, 'set CSE542_INTEGRATION=1 to run the real-data integration test')
class RealDataCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base, config = load_update_config(DEFAULT_UPDATE_CONFIG)
        cls.data, cls.model_path = base['inputs']['data'], base['inputs']['model']
        if not (Path(cls.data).exists() and Path(cls.model_path).exists()):
            raise unittest.SkipTest('local dataset or base model not available')
        cls.groups = AppGroups.load(base['inputs']['app_groups']).check_dataset(cls.data)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.cache_root = Path(temp.name) / 'cache'
        forest = BaseForest(cls.model_path)
        cls.sha256 = forest.sha256
        cls.groups.check_model(forest)
        train = load_group(cls.groups, cls.data, 'training', forest.feature_names)
        cls.replay = load_group(cls.groups, cls.data, 'replay', forest.feature_names)
        cls.train_X, cls.train_y = train.X[::20], train.y[::20]
        cls.plan = build_plan(cls.replay, WindowSettings.from_config(base), PHASES,
                              unseen_families=sorted(cls.groups.unseen_families),
                              shifted_benign_sets=config['plan']['shifted_benign_sets'], labels_per_batch=50,
                              delay=2, seed=base['seed'] + 6)

    def replay_all(self, mode):
        cache = RunCache(self.cache_root, mode)
        out = {}
        for name in STRATEGIES:
            forest = BaseForest(self.model_path, cache=cache, sha256=self.sha256)
            strategy = make_strategy(name, forest, new_trees=10, n_jobs=-1, cache=cache)
            probabilities = []
            rows, log, _ = run_strategy(strategy, self.plan, self.replay, self.train_X, self.train_y,
                                        threshold=0.2, interval=3, probabilities=probabilities)
            out[name] = {'rows': rows, 'log': [{k: v for k, v in u.items() if k not in VOLATILE} for u in log],
                         'outcomes': [u.get('cache') for u in log if u['training_rows']],
                         'probabilities': np.concatenate(probabilities),
                         'materializations': strategy.materializations}
        return out

    def test_cold_and_warm_cached_runs_equal_the_uncached_run(self):
        off = self.replay_all('off')
        cold = self.replay_all('use')
        warm = self.replay_all('use')
        for name in STRATEGIES:
            with self.subTest(strategy=name):
                for run in (cold, warm):
                    self.assertEqual(run[name]['rows'], off[name]['rows'])
                    self.assertEqual(run[name]['log'], off[name]['log'])
                    self.assertTrue(np.array_equal(run[name]['probabilities'], off[name]['probabilities']))
                self.assertEqual(warm[name]['materializations'], 0)          # nothing loaded or refitted
                if name in ('incremental', 'full_retrain'):
                    self.assertTrue(all(o == 'reused' for o in warm[name]['outcomes']))

    def test_the_final_test_guard_is_unchanged(self):
        with self.assertRaises(ReservedDataError):
            load_group(self.groups, self.data, 'final_test', ['Flow Duration'])


if __name__ == '__main__':
    unittest.main()
