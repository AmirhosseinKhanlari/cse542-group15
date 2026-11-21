"""Tests for the shared replay plan and the keep / incremental / full-retrain strategies."""
import copy
import unittest
import weakref
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from experiments.update_comparison import labels_by_update

from pipeline.experiment_config import DEFAULT_UPDATE_CONFIG, load_config, load_update_config, validate_update
from pipeline.mixed_windows import WindowSettings
from experiments.model_search import choose_threshold as validation_rule
from pipeline.update_strategies import (GroupData, Incremental, RetuneThreshold, app_totals, build_plan,
                                        choose_threshold, clustered_difference, compare_to_keep, format_difference,
                                        make_strategy, phase_segments, phase_summary, pooled, run_strategy)

PHASES = [{'name': 'normal', 'batches': 6, 'unseen_fraction': 0.0, 'benign_shift_fraction': 0.0},
          {'name': 'unseen', 'batches': 6, 'unseen_fraction': 1.0, 'benign_shift_fraction': 0.0},
          {'name': 'shift', 'batches': 6, 'unseen_fraction': 0.0, 'benign_shift_fraction': 1.0}]


def group(rng, spec):
    """spec: list of (apps, flows per app, mean, label, family, collection)."""
    parts = []
    for apps, flows, mean, label, family, collection in spec:
        n = apps * flows
        capture = np.repeat([f'{family}{collection}-{i}' for i in range(apps)], flows).astype(object)
        parts.append((rng.normal(mean, 1.0, size=(n, 3)).astype(np.float32), np.full(n, label, np.int8),
                      np.full(n, family, object), capture, np.full(n, collection, object)))
    X, y, family, capture, collection = (np.concatenate([p[i] for p in parts]) for i in range(5))
    return GroupData(X, y, family, capture, capture.copy(), collection, np.zeros(len(y), bool))


class UpdateStrategyTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.replay = group(rng, [(40, 100, 0.0, 0, 'Benign', 'Old'), (20, 100, 0.0, 0, 'Benign', 'New'),
                                  (20, 100, 3.0, 1, 'Alpha', ''), (10, 100, -3.0, 1, 'Zeta', '')])
        # The shifted benign collection looks like the unseen family on one feature.
        shift = self.replay.benign_set == 'New'
        self.replay.X[shift, 0] -= 3.0
        self.train = group(rng, [(30, 100, 0.0, 0, 'Benign', 'Old'), (10, 100, 3.0, 1, 'Alpha', '')])
        self.settings = WindowSettings(size=200, piece_flows=20, share_min=0.1, share_max=0.3,
                                       decision_threshold=0.5, confidence=0.8)
        self.plan = build_plan(self.replay, self.settings, PHASES, unseen_families=['Zeta'],
                               shifted_benign_sets=['New'], labels_per_batch=20, delay=2, seed=1)

    def model(self):
        return RandomForestClassifier(n_estimators=5, max_depth=6, random_state=0).fit(self.train.X, self.train.y)

    def replay_with(self, name, interval=4, new_trees=3):
        strategy = make_strategy(name, self.model(), new_trees=new_trees, n_jobs=1)
        rows, log, timing = run_strategy(strategy, self.plan, self.replay, self.train.X, self.train.y,
                                         threshold=0.5, interval=interval)
        return strategy, rows, log, timing

    # ----- plan --------------------------------------------------------------------

    def test_plan_follows_phases_without_reusing_flows(self):
        plan = self.plan
        self.assertEqual(len(plan.batches), 18)
        rows = np.concatenate(plan.batches)
        self.assertEqual(len(rows), len(set(rows.tolist())))                       # no flow used twice
        for t, batch in enumerate(plan.batches):
            self.assertEqual(len(batch), 200)
            self.assertTrue(set(plan.labelled[t]) <= set(batch))
            self.assertEqual(len(plan.labelled[t]), 20)
            family, collection = self.replay.family[batch], self.replay.benign_set[batch]
            if plan.phases[t] == 'normal':
                self.assertFalse((family == 'Zeta').any() or (collection == 'New').any())
            if plan.phases[t] == 'unseen':
                self.assertTrue((family[self.replay.y[batch] == 1] == 'Zeta').all())
            if plan.phases[t] == 'shift':
                self.assertTrue((collection[self.replay.y[batch] == 0] == 'New').all())
        again = build_plan(self.replay, self.settings, PHASES, unseen_families=['Zeta'], shifted_benign_sets=['New'],
                           labels_per_batch=20, delay=2, seed=1)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(plan.batches, again.batches)))

    def test_batches_do_not_depend_on_the_label_budget(self):
        other = build_plan(self.replay, self.settings, PHASES, unseen_families=['Zeta'], shifted_benign_sets=['New'],
                           labels_per_batch=55, delay=2, seed=1)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(self.plan.batches, other.batches)))
        self.assertEqual([len(x) for x in other.labelled], [55] * 18)

    def test_labels_are_released_after_the_delay(self):
        self.assertEqual(len(self.plan.released_after(0)), 0)
        self.assertEqual(len(self.plan.released_after(1)), 0)
        np.testing.assert_array_equal(self.plan.released_after(5), self.plan.labelled[3])

    def test_plan_errors(self):
        too_long = [dict(PHASES[1], batches=200)]
        with self.assertRaisesRegex(ValueError, 'ran out'):
            build_plan(self.replay, self.settings, too_long, unseen_families=['Zeta'], shifted_benign_sets=['New'],
                       labels_per_batch=20, delay=2, seed=1)
        with self.assertRaisesRegex(ValueError, 'delay'):
            build_plan(self.replay, self.settings, PHASES, unseen_families=['Zeta'], shifted_benign_sets=['New'],
                       labels_per_batch=20, delay=0, seed=1)

    # ----- strategies --------------------------------------------------------------

    def test_keep_never_changes(self):
        strategy, rows, log, _ = self.replay_with('keep')
        self.assertEqual({r['trees'] for r in rows}, {5})
        self.assertEqual(len(log), 4)                                # opportunities after batches 3, 7, 11, 15
        self.assertTrue(all(u['training_rows'] == 0 for u in log))

    def test_updates_use_only_released_labels(self):
        for name in ('incremental', 'full_retrain'):
            _, rows, log, _ = self.replay_with(name)
            for update in log:
                newest = update['after_batch'] - self.plan.delay
                self.assertEqual(update['newest_labelled_batch'], newest)
                expected = sum(len(self.plan.labelled[t]) for t in range(newest + 1))
                self.assertEqual(update['labels_released'], expected)
            # Batch t is always scored by a model updated only after earlier batches.
            for row in rows:
                self.assertEqual(row['update_opportunities_so_far'], sum(u['after_batch'] < row['batch'] for u in log))

    def test_incremental_adds_trees_and_keeps_the_old_ones(self):
        model = self.model()
        old = list(model.estimators_)
        strategy = Incremental(model, new_trees=3, n_jobs=1)
        _, log, _ = run_strategy(strategy, self.plan, self.replay, self.train.X, self.train.y, threshold=0.5,
                                 interval=4)[0:3]
        performed = [u for u in log if u['training_rows']]
        self.assertEqual(strategy.trees, 5 + 3 * len(performed))
        self.assertTrue(all(a is b for a, b in zip(old, strategy.model.estimators_[:5])))
        self.assertEqual(sum(u['training_rows'] for u in performed), sum(u['new_labels'] for u in performed))

    def test_incremental_skips_single_class_labels(self):
        strategy = Incremental(self.model(), new_trees=3, n_jobs=1)
        info = strategy.update(self.train.X[:5], np.zeros(5, np.int8))
        self.assertIn('skipped', info['action'])
        self.assertEqual(strategy.trees, 5)

    def test_full_retrain_uses_training_plus_all_released_labels(self):
        strategy, _, log, _ = self.replay_with('full_retrain')
        for update in log:
            self.assertEqual(update['training_rows'], len(self.train) + update['labels_released'])
        self.assertEqual(strategy.trees, 5)
        self.assertEqual(strategy.model.n_jobs, 1)                     # predictions stay single-threaded

    def test_opportunities_without_new_labels_are_skipped_for_every_strategy(self):
        # Delay 3 and an opportunity after every batch: nothing is released before batch 3.
        for name in ('keep', 'incremental', 'full_retrain'):
            strategy = make_strategy(name, self.model(), new_trees=2, n_jobs=1)
            first = strategy.model
            _, log, timing = run_strategy(strategy, build_plan(
                self.replay, self.settings, PHASES[:1], unseen_families=['Zeta'], shifted_benign_sets=['New'],
                labels_per_batch=20, delay=3, seed=1), self.replay, self.train.X, self.train.y, threshold=0.5,
                interval=1)
            self.assertEqual([u['action'] for u in log[:3]], ['skipped: no new labels'] * 3)
            self.assertTrue(all(u['training_rows'] == 0 and u['seconds'] == 0 for u in log[:3]))
            if name == 'full_retrain':
                self.assertIsNot(strategy.model, first)                # refits once labels arrive
                self.assertEqual(sum(u['action'] == 'refitted' for u in log), 2)

    def test_incremental_carries_labels_over_a_skipped_opportunity(self):
        plan = copy.deepcopy(self.plan)
        benign = np.flatnonzero(self.replay.y == 0)
        for t in (0, 1):                                                   # batches 0-1: benign labels only
            plan.labelled[t] = np.intersect1d(plan.batches[t], benign)[:20]
        strategy = Incremental(self.model(), new_trees=3, n_jobs=1)
        _, log, _ = run_strategy(strategy, plan, self.replay, self.train.X, self.train.y, threshold=0.5, interval=2)
        # Delay 2: nothing is out after batch 1; after batch 3 only batches 0-1's (benign) labels are out,
        # so incremental skips and carries them over to the next opportunity (after batch 5).
        self.assertEqual(log[0]['action'], 'skipped: no new labels')
        self.assertEqual(log[1]['action'], 'skipped: new labels contain only one class')
        self.assertFalse(log[1]['consumed'])
        self.assertEqual(log[2]['new_labels'], sum(len(plan.labelled[t]) for t in range(4)))
        self.assertEqual(log[2]['training_rows'], log[2]['new_labels'])

    def test_updates_recover_recall_on_the_unseen_family(self):
        phases = [dict(PHASES[0], batches=3), dict(PHASES[1], batches=8)]
        plan = build_plan(self.replay, self.settings, phases, unseen_families=['Zeta'], shifted_benign_sets=['New'],
                          labels_per_batch=150, delay=1, seed=2)
        recall = {}
        for name in ('keep', 'incremental', 'full_retrain'):
            strategy = make_strategy(name, self.model(), new_trees=10, n_jobs=1)
            rows, _, _ = run_strategy(strategy, plan, self.replay, self.train.X, self.train.y, threshold=0.5,
                                      interval=1)
            late = [r for r in rows if r['phase'] == 'unseen' and r['batch'] >= 6]   # after several updates
            recall[name] = pooled(late)['recall']
        self.assertLess(recall['keep'], 0.2)                           # Zeta looks nothing like Alpha
        self.assertGreater(recall['full_retrain'], recall['keep'] + 0.3)
        self.assertGreater(recall['incremental'], recall['keep'] + 0.3)

    def test_segments_and_comparison_to_keep(self):
        _, keep_rows, keep_log, _ = self.replay_with('keep')
        _, full_rows, full_log, _ = self.replay_with('full_retrain')
        segments = phase_segments(keep_rows, keep_log)
        self.assertEqual(segments, phase_segments(full_rows, full_log))     # same opportunities for all
        # Opportunities after batches 3, 7, 11, 15 with delay 2: the first using labels of the
        # 'unseen' phase (starting at batch 6) is the one after batch 11 (newest labelled batch 9).
        self.assertEqual(segments['unseen']['all'], list(range(6, 12)))
        self.assertEqual(segments['unseen']['with_phase_labels'], [])
        self.assertEqual(segments['normal']['with_phase_labels'], [4, 5])
        self.assertEqual(segments['shift']['with_phase_labels'], [16, 17])
        summary = phase_summary(keep_rows, segments)
        self.assertEqual(summary['normal']['all']['batches'], 6)
        self.assertEqual(sum(map(sum, pooled(keep_rows)['confusion_matrix'])), 18 * 200)
        compared = compare_to_keep({'keep': keep_rows, 'full_retrain': full_rows}, segments, seed=0)
        self.assertEqual(set(compared), {'full_retrain'})
        empty = compared['full_retrain']['unseen']['with_phase_labels']
        self.assertIsNone(empty['per_batch_mean']['recall']['mean_difference'])
        self.assertIsNone(empty['pooled']['all']['recall'])
        same = compare_to_keep({'keep': keep_rows, 'copy': keep_rows}, segments, seed=0)
        entry = same['copy']['normal']['all']
        self.assertEqual(entry['per_batch_mean']['recall']['mean_difference'], 0.0)
        self.assertEqual(entry['pooled']['all']['recall']['difference'], 0.0)
        self.assertEqual(entry['pooled']['all']['recall']['ci'], [0.0, 0.0])

    def test_per_app_counts_add_up_and_track_released_labels(self):
        _, rows, log, _ = self.replay_with('keep')
        labelled = set()
        for row in rows:
            total = np.sum([v[:4] for v in row['by_app'].values()], axis=0)
            (tn, fp), (fn, tp) = row['confusion_matrix']
            self.assertEqual(total.tolist(), [tn, fp, fn, tp])
            for app, values in row['by_app'].items():
                self.assertEqual(bool(values[4]), app in labelled)
            released = self.plan.released_after(row['batch'])
            labelled.update(self.replay.identity[released].tolist())
        all_apps = app_totals(rows, range(18))
        split = [app_totals(rows, range(18), s) for s in ('labelled_apps', 'unlabelled_apps')]
        merged = {a: split[0].get(a, 0) + split[1].get(a, 0) for a in all_apps}
        self.assertTrue(all(np.array_equal(all_apps[a], merged[a]) for a in all_apps))

    def test_clustered_difference(self):
        keep = {'a': np.array([0, 0, 5, 5]), 'b': np.array([0, 0, 10, 0]), 'c': np.array([8, 2, 0, 0])}
        mine = {'a': np.array([0, 0, 0, 10]), 'b': np.array([0, 0, 10, 0]), 'c': np.array([9, 1, 0, 0])}
        rng = np.random.default_rng(0)
        recall = clustered_difference(mine, keep, 'recall', rng)
        self.assertAlmostEqual(recall['difference'], 5 / 20)              # +5 true positives over 20 adware flows
        self.assertEqual(recall['apps'], 2)                              # only apps with adware flows count
        self.assertIsNone(recall['ci'])                                  # 2 apps: too few for a CI
        self.assertEqual(recall['per_app'], {'a': 0.5, 'b': 0.0})
        self.assertEqual(recall['top_app'], 'a')
        self.assertAlmostEqual(recall['top_app_contribution'], 0.25)
        self.assertAlmostEqual(recall['concentration'], 1.0)
        self.assertAlmostEqual(recall['difference_without_top_app'], 0.0)
        self.assertEqual(recall['leave_one_app_out_range'], [0.0, 0.5])
        self.assertIn('2 apps: +0.500, +0.000; too few for a CI', format_difference(recall))
        benign = clustered_difference(mine, keep, 'benign_flag_rate', rng)
        self.assertAlmostEqual(benign['difference'], -1 / 10)
        self.assertIsNone(clustered_difference({}, {}, 'recall', rng))
        # With enough apps there is a CI, and mixed signs keep the concentration below 1.
        many_keep = {f'x{i}': np.array([0, 0, 5, 5]) for i in range(12)}
        many_mine = {f'x{i}': np.array([0, 0, 5 - (i % 3 - 1), 5 + (i % 3 - 1)]) for i in range(12)}
        spread = clustered_difference(many_mine, many_keep, 'recall', rng)
        self.assertIsNotNone(spread['ci'])
        self.assertIsNone(spread['per_app'])
        self.assertLessEqual(spread['ci'][0], spread['difference'])
        self.assertLess(spread['concentration'], 1.0)
        self.assertRegex(format_difference(spread), r'^[+-]0\.\d{3} \[[+-]0\.\d{3}, [+-]0\.\d{3}\]$')

    def test_labels_by_update_counts_shifted_traffic(self):
        _, _, log, _ = self.replay_with('keep')
        counts = labels_by_update(self.plan, self.replay, log, ['Zeta'], ['New'])
        for entry in counts:
            rows = np.concatenate(self.plan.labelled[:entry['newest_labelled_batch'] + 1])
            self.assertEqual(entry['labels_released'], len(rows))
            self.assertEqual(entry['unseen_family_labels'], int((self.replay.family[rows] == 'Zeta').sum()))
            self.assertEqual(entry['shifted_benign_labels'],
                             int(((self.replay.benign_set[rows] == 'New') & (self.replay.y[rows] == 0)).sum()))

    def test_choose_threshold_breaks_exact_f1_ties_by_precision(self):
        # Thresholds 0.05-0.25 flag all 8 flows (F1 2/3, precision 0.5); 0.30-0.85 flag only the
        # two confident adware flows (F1 2/3, precision 1.0): the documented rule takes the higher
        # precision, then the highest threshold.
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        p = np.array([0.9, 0.9, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3])
        self.assertEqual(choose_threshold(y, p), 0.85)

    def test_choose_threshold_matches_the_validation_rule(self):
        rng = np.random.default_rng(3)
        for _ in range(5):
            y = (rng.random(500) < 0.2).astype(np.int8)
            p = np.clip(rng.normal(0.25 + 0.35 * y, 0.2), 0, 1)
            self.assertEqual(choose_threshold(y, p), validation_rule(y, p)[2])

    def test_retune_threshold_keeps_the_model_and_moves_only_the_threshold(self):
        strategy = make_strategy('retune_threshold', self.model(), new_trees=1, n_jobs=1)
        model = strategy.model
        rows, log, _ = run_strategy(strategy, self.plan, self.replay, self.train.X, self.train.y,
                                    threshold=0.5, interval=4)[0:3]
        self.assertIs(strategy.model, model)
        self.assertEqual({r['trees'] for r in rows}, {5})
        self.assertEqual(rows[0]['threshold'], 0.5)
        for update in log:
            self.assertEqual(update['training_rows'], update['labels_released'])     # all released labels
            released = np.concatenate(self.plan.labelled[:update['newest_labelled_batch'] + 1])
            expected = choose_threshold(self.replay.y[released],
                                        strategy.adware_probability(self.replay.X[released]))
            self.assertEqual(update['threshold'], expected)
        for row in rows:                                                     # predictions use the current threshold
            batch = self.plan.batches[row['batch']]
            pred = strategy.adware_probability(self.replay.X[batch]) > row['threshold']
            (tn, fp), (fn, tp) = row['confusion_matrix']
            self.assertEqual(tp + fp, int(pred.sum()))
        skipped = RetuneThreshold(self.model(), n_jobs=1).update(None, None, None, None, self.train.X[:3],
                                                                 np.zeros(3, np.int8))
        self.assertIn('skipped', skipped['action'])
        for update in log:
            self.assertIn('changed', update)
        unchanged = [u for u in log if not u['changed']]
        if unchanged:                                                        # a re-tune that kept the threshold
            self.assertTrue(all(u['training_rows'] > 0 for u in unchanged))

    def test_full_retrain_releases_the_old_forest_before_fitting(self):
        strategy = make_strategy('full_retrain', self.model(), new_trees=1, n_jobs=1)
        old = weakref.ref(strategy.model)                  # no strong reference kept by the test
        seen = []
        original_fit = RandomForestClassifier.fit

        def spy(model, X, y, *args, **kwargs):
            seen.append(old() is None)                     # was the old forest gone when fitting started?
            return original_fit(model, X, y, *args, **kwargs)
        with patch.object(RandomForestClassifier, 'fit', spy):
            strategy.update(None, None, self.train.X, self.train.y, self.train.X[:10], self.train.y[:10])
        self.assertEqual(seen, [True])
        self.assertEqual(strategy.trees, 5)


class UpdateConfigTest(unittest.TestCase):
    def test_committed_config_is_valid(self):
        base, config = load_update_config(DEFAULT_UPDATE_CONFIG)
        self.assertEqual([p['name'] for p in config['plan']['phases']], ['normal', 'selfmite', 'benign_shift'])
        self.assertGreaterEqual(config['labels']['delay_batches'], 1)
        self.assertTrue(base['inputs']['app_groups'].endswith('app_groups_v3.json'))

    def test_invalid_settings_are_rejected(self):
        base, config = load_update_config(DEFAULT_UPDATE_CONFIG)
        cases = [(('labels', 'delay_batches'), 0), (('labels', 'per_batch'), base['windows']['size'] + 1),
                 (('schedule', 'interval_batches'), 0), (('strategies', 'incremental_new_trees'), 0),
                 (('strategies', 'n_jobs'), 0)]
        for (section, key), value in cases:
            bad = copy.deepcopy(config)
            bad[section][key] = value
            with self.assertRaises(ValueError, msg=f'{section}.{key}={value}'):
                validate_update(bad, base)
        bad = copy.deepcopy(config)
        bad['plan']['phases'].append(dict(bad['plan']['phases'][0]))
        with self.assertRaisesRegex(ValueError, 'unique'):
            validate_update(bad, base)
        bad = copy.deepcopy(config)
        bad['plan']['phases'][0]['unseen_fraction'] = 1.5
        with self.assertRaises(ValueError):
            validate_update(bad, base)
        bad = copy.deepcopy(config)
        del bad['labels']
        with self.assertRaisesRegex(ValueError, 'missing setting: labels'):
            validate_update(bad, load_config())


if __name__ == '__main__':
    unittest.main()
