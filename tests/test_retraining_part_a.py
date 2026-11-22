"""Synthetic tests for E2 Part A (experiments/retraining_part_a.py). No real data, no full-size fits."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier

from experiments import retraining_part_a as pa

CONFIG = yaml.safe_load((pa.REPO / 'configs' / 'retraining_part_a.yaml').read_text())
CONFIG['inputs'] = {'app_groups': 'splits/app_groups_v3.json'}
CONFIG['decision_threshold'] = 0.20
A, B = CONFIG['captures']['A'], CONFIG['captures']['B']
R5, R5P = CONFIG['controls']['R5'], CONFIG['controls']['R5p']
T0 = 1497400000.0
REBOOT_MIN = 25.0


def synthetic(seed=0):
    """A small replay: three benign sets, two Selfmite captures with a reboot, two controls, known adware."""
    rng = np.random.default_rng(seed)
    rows = []

    def capture(cid, n, label, family, bset, package, minutes=50.0, start=T0):
        t = np.sort(start + np.floor(rng.uniform(0, minutes * 60, n)))
        for ti in t:
            rows.append((cid, label, family, bset, package, ti, rng.uniform(0, 110)))

    for s, k in (('Benign2015', 30), ('Benign2016', 30), ('Benign2017', 30)):
        for i in range(k):
            capture(f'07_01_2017-be-{s[-4:]}-pkg{s[-2:]}{i}', 120, 0, 'Benign', s, f'pkg{s[-2:]}{i}', minutes=12)
    capture(A, 1500, 1, 'Selfmite', '', 'hashA')
    capture(B, 1500, 1, 'Selfmite', '', 'hashB', start=T0 + 4000)
    capture(R5, 1400, 1, 'Kemoge', '', 'hashK')
    capture(R5P, 1450, 1, 'Shuanet', '', 'hashS')
    for i in range(16):
        capture(f'06_15_2017-ad-alpha-x-{i:032x}', 200, 1, 'Alpha', '', f'hashAlpha{i}')
    cid, y, fam, bset, pkg, t, dur = (np.array(c, dtype=object) for c in zip(*rows))
    y = y.astype(np.int8)
    X = rng.normal(size=(len(y), 4)).astype(np.float32)
    X[:, 0] += 1.5 * y
    X[:, 1] = (dur.astype(float) * 1e6).astype(np.float32)
    replay = pa.Replay(X, y, fam, cid, pkg, bset, t.astype(float), dur.astype(float))
    groups = SimpleNamespace(dataset_sha256='synthetic', unseen_families={'Selfmite'})
    v2 = {}
    for c in (A, B):
        first = replay.t[replay.capture == c].min()
        from datetime import datetime, timezone
        v2[c] = {'timestamps_reordered': '0', 'reboot_minute': str(REBOOT_MIN),
                 'first_time': datetime.fromtimestamp(first, timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}
    train_y = np.r_[np.zeros(60000, np.int8), np.ones(5000, np.int8)]
    return replay, train_y, groups, v2


def config(**changes):
    cfg = copy.deepcopy(CONFIG)
    cfg['populations']['reserve'].update({'min_flows': 300, 'max_flows': 700})
    cfg['cl']['benign_training_sample'] = 1000
    for key, value in changes.items():
        cfg[key] = value
    return cfg


class BlocksTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.t = np.sort(np.floor(rng.uniform(0, 3000, 4000)))
        self.d = rng.uniform(0, 119.9, 4000)
        self.reboot = 1500.4
        self.phase, self.train, self.test = pa.assign_blocks(self.t, self.d, 0.0, self.reboot,
                                                             block=120, guard=120, burst=120)

    def test_phases_split_at_the_reboot(self):
        np.testing.assert_array_equal(self.phase, (self.t >= self.reboot).astype(np.int8))

    def test_train_extents_stay_a_guard_away_from_every_test_flow(self):
        train_s, train_e = self.t[self.train], self.t[self.train] + self.d[self.train]
        for ts in self.t[self.test]:
            gap = np.minimum(np.abs(ts - train_e), np.abs(ts - train_s))
            inside = (ts >= train_s) & (ts <= train_e)
            self.assertFalse(inside.any())
            self.assertTrue((gap >= 120 - 1e-9).all())

    def test_blocks_are_disjoint_and_both_phases_have_both_roles(self):
        self.assertFalse((self.train & self.test).any())
        for ph in (0, 1):
            self.assertTrue((self.train & (self.phase == ph)).any())
            self.assertTrue((self.test & (self.phase == ph)).any())

    def test_no_test_flow_in_the_boot_burst(self):
        post = self.t >= self.reboot
        self.assertFalse((self.test & post & (self.t < self.reboot + 120)).any())

    def test_cycle_positions(self):
        pre = self.phase == 0
        pos = np.mod(self.t, 480)
        self.assertTrue(((pos[self.train & pre] < 120)).all())
        self.assertTrue(((pos[self.test & pre] >= 240) & (pos[self.test & pre] < 360)).all())
        post_pos = np.mod(self.t - self.reboot, 480)
        self.assertTrue(((post_pos[self.test & ~pre] >= 240) & (post_pos[self.test & ~pre] < 360)).all())


class PopulationsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.replay, cls.train_y, cls.groups, cls.v2 = synthetic()
        cls.cfg = config()
        cls.pop = pa.prepare_populations(cls.replay, cls.train_y, cls.groups, cls.cfg, cls.v2)

    def test_deterministic(self):
        again = pa.prepare_populations(self.replay, self.train_y, self.groups, self.cfg, self.v2)
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.pop, sort_keys=True))

    def test_reserve_h1_and_evaluation_set(self):
        reserve, h1 = self.pop['n0_reserve'], self.pop['h1']
        self.assertEqual(len(reserve['captures']), 5)
        self.assertTrue(300 <= reserve['total_flows'] <= 700)
        self.assertFalse(set(reserve['captures']) & set(h1['captures']))
        self.assertEqual(len(h1['packages']), 15)                  # half of 30 Benign2017 packages
        masks = pa.masks_from(self.replay, self.pop, self.cfg)
        self.assertFalse((masks['E_b'] & np.isin(self.replay.capture, h1['captures'])).any())
        self.assertFalse((masks['E_b'] & masks['N0']).any())
        self.assertEqual(int(masks['E_b'].sum()), self.pop['e_b']['flows'])
        self.assertTrue((self.replay.y[masks['E_b']] == 0).all())

    def test_known_side_effect_excludes_selfmite_and_controls(self):
        known = self.pop['known_side_effect']['captures']
        self.assertEqual(len(known), 16)
        self.assertFalse({A, B, R5, R5P} & set(known))

    def test_mass_matched_control_weights(self):
        mass = self.pop['captures']['A']['flows'] * 20
        for key in ('R5', 'R5p'):
            c = self.pop['controls'][key]
            self.assertAlmostEqual(c['flows'] * c['weight'], mass)

    def test_blocks_recorded_and_masks_agree(self):
        masks = pa.masks_from(self.replay, self.pop, self.cfg)
        for label in ('A', 'B'):
            b = self.pop['blocks'][label]
            self.assertEqual(int(masks[f'r4a_test_{label}_pre'].sum()), b['pre']['test'])
            self.assertEqual(int((masks[f'r4a_train_{label}'] & masks[f'sel_{label}_post']).sum()), b['post']['train'])
            self.assertFalse((masks[f'r4c_train_{label}'] & masks[f'r4c_test_{label}']).any())
            self.assertEqual(int((masks[f'r4c_train_{label}'] | masks[f'r4c_test_{label}']).sum()), b['flows'])

    def test_refuses_reordered_or_long_flows(self):
        v2 = copy.deepcopy(self.v2)
        v2[A]['timestamps_reordered'] = '12'
        with self.assertRaisesRegex(ValueError, 'reordered'):
            pa.prepare_populations(self.replay, self.train_y, self.groups, self.cfg, v2)
        replay = copy.deepcopy(self.replay)
        replay.duration[np.flatnonzero(replay.capture == B)[0]] = 130.0
        with self.assertRaisesRegex(ValueError, 'guard band'):
            pa.prepare_populations(replay, self.train_y, self.groups, self.cfg, self.v2)

    def test_settings_change_is_detected(self):
        cfg = config()
        cfg['weights'] = {**cfg['weights'], 'within_capture': 10}
        self.assertNotEqual(pa.settings_digest(cfg), self.pop['config_settings_sha256'])


class ArmsTest(unittest.TestCase):
    def test_preregistered_arms(self):
        arms = pa.plan_arms(CONFIG)
        names = [a['name'] for a in arms]
        self.assertEqual(len(names), len(set(names)))
        rf = [a for a in arms if a['kind'] == 'rf']
        self.assertEqual(len(rf), 30)                        # 3 + 3 + 8 + 3 + 3 + 6 + 2 + 2
        families = {a['family'] for a in arms}
        for fam in ('R0', 'R0r', 'N0', 'R3_AtoB_w20', 'R3_AtoB_w4.1', 'R3_BtoA_w20', 'R5', 'R5p',
                    'R4a_A', 'R4b_B', 'R4c_A', 'CL_hgb_A', 'CL_rf_msl5_BtoA'):
            self.assertIn(fam, families)
        self.assertEqual(sum(a['family'] == 'R3_AtoB_w4.1' for a in arms), 1)
        self.assertEqual(sum(a['family'] == 'R3_AtoB_w20' for a in arms), 3)


def fake_run(scenario, seed=0):
    """Predictions for every arm built from a scenario: which test flows each arm family lifts."""
    replay, train_y, groups, v2 = synthetic(seed)
    cfg = config()
    pop = pa.prepare_populations(replay, train_y, groups, cfg, v2)
    masks = pa.masks_from(replay, pop, cfg)
    rng = np.random.default_rng(42)
    base = np.clip(np.where(replay.y == 1, rng.beta(3, 4, len(replay)), rng.beta(2, 6, len(replay))), 0, 1)
    arms = pa.plan_arms(cfg)
    predictions = {}
    for arm in arms:
        p = base.copy()
        if arm['name'] != 'R0':
            p = np.clip(p + rng.normal(0, 0.002, len(p)), 0, 1)          # refit noise
        lift = scenario(arm, masks)
        if lift is not None:
            mask, amount = lift
            p[mask] = np.clip(p[mask] + amount, 0, 1)
        predictions[arm['name']] = p
    rules = pa.rules_from(cfg)
    return pa.analyze(predictions, masks, arms, rules), predictions, masks, arms, cfg


class DecisionTest(unittest.TestCase):
    def test_dilution(self):
        def scenario(arm, m):
            if arm['family'].startswith('R3_AtoB'):
                return m['sel_B'], 0.3
            if arm['family'].startswith('R3_BtoA'):
                return m['sel_A'], 0.3
        analysis = fake_run(scenario)[0]
        d = analysis['decisions']
        self.assertTrue(d['R3_effect'])
        self.assertEqual(d['verdict'], 'D: dilution')

    def test_session_lift(self):
        def scenario(arm, m):
            if arm['family'].startswith('R3_AtoB'):
                return m['sel_B'], 0.3
            if arm['family'].startswith('R3_BtoA'):
                return m['sel_A'], 0.3
            if arm['family'] == 'R5p':
                return m['sel_A'] | m['sel_B'], 0.3
        self.assertEqual(fake_run(scenario)[0]['decisions']['verdict'], 'S: session/environment lift')

    def test_generic_mass(self):
        def scenario(arm, m):
            if arm['family'].startswith('R3') or arm['family'] in ('R5', 'R5p'):
                return m['sel_A'] | m['sel_B'], 0.3
        d = fake_run(scenario)[0]['decisions']
        self.assertEqual(d['verdict'], 'G: generic mass / leaf flip')

    def test_capture_specific(self):
        def scenario(arm, m):
            if arm['family'].startswith('R4a_'):
                label = arm['family'][-1]
                return m[f'r4a_test_{label}'], 0.3
        self.assertEqual(fake_run(scenario)[0]['decisions']['verdict'], 'K: capture-specific signal')

    def test_ambiguity_and_learner_limit(self):
        def nothing(arm, m):
            if arm['family'].startswith('R4c_'):
                return m[f"r4c_test_{arm['family'][-1]}"], 0.3
        d = fake_run(nothing)[0]['decisions']
        self.assertEqual(d['CL_status'], 'fail')
        self.assertEqual(d['verdict'], 'A: flow-level ambiguity')
        self.assertIn('only the leaky R4c split gains', d['flags'])

        def learner(arm, m):
            if arm['family'].startswith('CL_hgb_') and len(arm['family']) == len('CL_hgb_A'):
                return m[f"r4a_test_{arm['family'][-1]}"], 0.5
        d = fake_run(learner)[0]['decisions']
        self.assertEqual(d['CL_status'], 'pass')
        self.assertTrue(d['verdict'].startswith('L: learner limit (exploratory'))

    def test_boot_burst_artifact_and_benign2017_guard(self):
        def post_only(arm, m):
            if arm['family'].startswith('R4a_'):
                return m[f"r4a_test_{arm['family'][-1]}_post"], 0.3
        d = fake_run(post_only)[0]['decisions']
        self.assertTrue(d['R4a_post_only'])
        self.assertFalse(d['R4a_effect'])

        def with_b17(arm, m):
            if arm['family'].startswith('R3_AtoB'):
                return m['sel_B'] | m['B17'], 0.3
            if arm['family'].startswith('R3_BtoA'):
                return m['sel_A'] | m['B17'], 0.3
        d = fake_run(with_b17)[0]['decisions']
        self.assertFalse(d['R3']['AtoB']['tests']['sel_B']['checks']['benign2017_guard'])
        self.assertFalse(d['R3_effect'])

    def test_twins_must_also_gain(self):
        analysis, predictions, masks, arms, cfg = fake_run(lambda arm, m: (m['sel_B'], 0.3)
                                                          if arm['family'].startswith('R3_AtoB') else None)
        # Declare every test flow of A->B a twin: the non-twin delta is then undefined and the effect fails.
        for arm in arms:
            if arm['family'].startswith('R3_AtoB'):
                masks[f"twin|{arm['name']}|sel_B"] = masks['sel_B'].copy()
        again = pa.analyze(predictions, masks, arms, pa.rules_from(cfg))
        self.assertFalse(again['decisions']['R3']['AtoB']['tests']['sel_B']['checks']['nontwin_at_least_effect'])

    def test_seed_matched_same_machine_baselines(self):
        analysis, predictions, masks, arms, _ = fake_run(lambda arm, m: None)
        base = predictions['R0r_s42']
        self.assertEqual(analysis['fpr_star_source'], 'R0r_s42')
        self.assertAlmostEqual(analysis['fpr_star'], float(np.mean(base[masks['E_b']] > 0.20)))
        r = analysis['per_arm']['R0r_s42']['sel_A']
        self.assertAlmostEqual(r['recall_ref'], float(np.mean(base[masks['sel_A']] > 0.20)), places=12)
        self.assertEqual(r['delta'], 0.0)
        # Every seeded arm is compared with the baseline of its own seed; single-seed arms with seed 42.
        self.assertEqual(analysis['per_arm']['R3_AtoB_w20_s7']['sel_B']['reference'], 'R0r_s7')
        self.assertEqual(analysis['per_arm']['N0_s1']['sel_A']['reference'], 'R0r_s1')
        self.assertEqual(analysis['per_arm']['R4b_A_s42']['r4a_test_A_pre']['reference'], 'R0r_s42')
        self.assertEqual(analysis['per_arm']['CL_hgb_A']['r4a_test_A']['reference'], 'R0r_s42')
        # The historical Linux forest is reported, not used as the comparator.
        self.assertIn('delta_vs_historical_linux_r0', analysis['per_arm']['R5_s42']['sel_A'])
        self.assertEqual(len(analysis['noise']['sel_A']['deltas']), 6)
        self.assertLess(abs(analysis['families']['R0r']['tests']['sel_A']['delta']), 0.02)

    def test_outcome_rules_never_conflict(self):
        import itertools
        seen = set()
        for r3_effect, r3_null, r4a_effect, rf_null in itertools.product([True, False], repeat=4):
            if r3_effect and r3_null:
                continue                                  # impossible: an effect needs a gain >= 5 > 3
            if rf_null and (not r3_null or r4a_effect):
                continue                                  # impossible: all RF null implies R3 null and R4a null
            for r5, r5p in itertools.product([0.0, 0.03, 0.08], repeat=2):
                for cl in ('pass', 'fail', 'inconclusive'):
                    v = pa.classify(r3_effect, r3_null, r5, r5p, 0.06, r4a_effect, rf_null, cl, 0.5)
                    seen.add(v.split(':')[0])
                    if r3_effect:
                        self.assertIn(v[0], 'DSG')
                    elif not r3_null:
                        self.assertTrue(v.startswith('inconclusive'))
                    elif r4a_effect:
                        self.assertTrue(v.startswith('K'))
                    else:
                        self.assertTrue(v[0] in 'AL' or v.startswith('inconclusive'))
        self.assertEqual(seen, {'D', 'S', 'G', 'K', 'A', 'L', 'inconclusive'})


class FitAndLockTest(unittest.TestCase):
    def test_sample_weight_changes_the_fit_and_is_deterministic(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 3)).astype(np.float32)
        y = (X[:, 0] > 0).astype(np.int8)
        extra_X = rng.normal(size=(50, 3)).astype(np.float32)
        extra = [(extra_X, np.ones(50, np.int8), 20.0)]
        template = RandomForestClassifier(n_estimators=5)
        a = pa.fit_rf(template, X, y, extra, 7, 1)
        b = pa.fit_rf(template, X, y, extra, 7, 1)
        c = pa.fit_rf(template, X, y, [(extra_X, np.ones(50, np.int8), 1.0)], 7, 1)
        np.testing.assert_array_equal(pa.score(a, X, 1), pa.score(b, X, 1))
        self.assertFalse(np.array_equal(pa.score(a, X, 1), pa.score(c, X, 1)))
        self.assertEqual(a.random_state, 7)

    def test_dedicated_learners(self):
        rng = np.random.default_rng(1)
        pos, neg = rng.normal(1, 1, (60, 3)), rng.normal(0, 1, (300, 3))
        for kind in ('cl_hgb', 'cl_rf_msl5'):
            p = pa.score(pa.fit_cl(kind, pos, neg, 42), np.r_[pos, neg], 1)
            self.assertGreater(p[:60].mean(), p[60:].mean())
        with self.assertRaises(ValueError):
            pa.fit_cl('cl_svm', pos, neg, 42)

    def test_untracked_files_are_not_locked(self):
        with tempfile.NamedTemporaryFile(dir=pa.REPO, suffix='.yaml') as f:
            locked, problems = pa.lock_status([f.name])
        self.assertFalse(locked)
        self.assertIn('not committed', problems[0])
        locked, problems = pa.lock_status([pa.REPO / 'configs' / 'drift_experiment.yaml'])
        self.assertTrue(locked, problems)

    def test_execute_every_arm_on_synthetic_data(self):
        replay, train_y, groups, v2 = synthetic()
        cfg = config()
        pop = pa.prepare_populations(replay, train_y, groups, cfg, v2)
        masks = pa.masks_from(replay, pop, cfg)
        rng = np.random.default_rng(2)
        train_y = np.r_[np.zeros(1500, np.int8), np.ones(500, np.int8)]
        train_X = rng.normal(size=(2000, replay.X.shape[1])).astype(np.float32)
        train_X[:, 0] += 1.5 * train_y
        template = RandomForestClassifier(n_estimators=4, max_depth=5)
        frozen = pa.fit_rf(template, train_X, train_y, [], 42, 1)
        # Twins: copy one A flow's features into B so the A->B arm has one exact twin.
        a_row, b_row = np.flatnonzero(masks['sel_A'])[0], np.flatnonzero(masks['sel_B'])[0]
        replay.X[b_row] = replay.X[a_row]
        arms = pa.plan_arms(cfg)
        predictions, records = pa.execute_arms(arms, train_X, train_y, replay, masks, pop, template,
                                               lambda: frozen, np.arange(1000), 1, log=lambda *_: None)
        self.assertEqual(set(predictions), {a['name'] for a in arms})
        self.assertTrue(all(len(p) == len(replay) and p.dtype == np.float64 for p in predictions.values()))
        np.testing.assert_array_equal(predictions['R0'], predictions['R0r_s42'])   # same platform, same seed
        r5 = next(r for r in records if r['name'] == 'R5_s42')
        self.assertAlmostEqual(r5['additions'][0]['weight'], pop['controls']['R5']['weight'])
        self.assertTrue(masks['twin|R3_AtoB_w20_s42|sel_B'][b_row])
        self.assertEqual(int(masks['twin|R3_AtoB_w20_s42|sel_B'].sum()), 1)
        analysis = pa.analyze(predictions, masks, arms, pa.rules_from(cfg))
        self.assertIn(analysis['decisions']['verdict'].split(':')[0],
                      {'D', 'S', 'G', 'K', 'A', 'L', 'inconclusive', 'inconclusive (several rules match)'})

    def test_refuses_the_final_test_override(self):
        import os
        os.environ['CSE542_ALLOW_FINAL_TEST'] = '1'
        try:
            with self.assertRaises(SystemExit):
                pa.run(pa.DEFAULT_CONFIG, None, check_only=True)
        finally:
            del os.environ['CSE542_ALLOW_FINAL_TEST']

    def test_twin_mask(self):
        X = np.array([[1, 2], [3, 4], [1, 2], [5, 6]], dtype=np.float32)
        test = np.array([False, False, True, True])
        np.testing.assert_array_equal(pa.twin_mask(X, test, np.array([0])), [False, False, True, False])

    def test_report_recomputes_from_saved_files(self):
        analysis, predictions, masks, arms, cfg = fake_run(lambda arm, m: None)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            np.savez_compressed(d / 'predictions.npz', **predictions)
            np.savez_compressed(d / 'masks.npz', **{k.replace('|', '__'): v for k, v in masks.items()})
            saved = {k: v for k, v in cfg.items() if k not in ('inputs', 'decision_threshold')}
            (d / 'config.yaml').write_text(yaml.safe_dump(saved))
            (d / 'summary.json').write_text(json.dumps({'locked': False, 'rules': pa.rules_from(cfg)}))
            text = pa.report_from(d)
        self.assertIn(f"Verdict: {analysis['decisions']['verdict']}", text)


if __name__ == '__main__':
    unittest.main()
