"""Retrieval scalability harness: exactness checks, work counters, experiment planning and config validation.

Pure Python (no Rust executable, no AWS). The binary-backed five-arm checks are run by
`experiments/cesnet-tls22/shared/scalability.py` and recorded in docs/developer/retrieval-scalability.md."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/cesnet-tls22/shared'))
import scalability  # noqa: E402
import scal_guest  # noqa: E402
from experiments.aws_mantis_integration_lib import ConfigError, load_config, validate_config  # noqa: E402

CONFIG = ROOT / 'configs/mantis-aws-scalability.yaml'


def histogram(ref, queries):
    f = ref.shape[1]
    out = np.zeros((len(queries), f + 1), np.int64)
    for i, q in enumerate(queries):
        valid = q >= 0
        if valid.any():
            out[i] = np.bincount(((ref != q) & valid).sum(1), minlength=f + 1)
    return out


class ExactnessCheckTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.ref = rng.integers(0, 3, (400, 5)).astype(np.int8)
        self.queries = rng.integers(0, 3, (12, 5)).astype(np.int8)
        self.oracle = histogram(self.ref, self.queries)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, votes, cells):
        np.save(self.root / 'v.npy', votes)
        np.save(self.root / 'c.npy', cells[:, None, :])
        return self.root / 'v.npy', self.root / 'c.npy'

    def votes(self, ks):
        return np.stack([scalability.oracle_votes(self.oracle, k)[0] for k in ks])[:, :, None]

    def test_packed_needs_the_full_histogram(self):
        ks = [1, 10]
        self.assertTrue(scalability.check('packed', *self.save(self.votes(ks), self.oracle), self.oracle, ks)['exact'])
        cut = self.oracle.copy()
        cut[:, -1] += 1
        self.assertFalse(scalability.check('packed', *self.save(self.votes(ks), cut), self.oracle, ks)['exact'])

    def test_kstop_cells_through_cutoff_and_zero_suffix(self):
        ks = [1, 10]
        _, cutoff = scalability.oracle_votes(self.oracle, 10)
        kstop = np.where(np.arange(6)[None, :] <= cutoff[:, None], self.oracle, 0)
        self.assertTrue(scalability.check('plain', *self.save(self.votes(ks), kstop), self.oracle, ks)['exact'])
        # The full histogram is not a valid k-stop answer (non-zero suffix) unless the cutoff is the last level.
        full_ok = scalability.check('plain', *self.save(self.votes(ks), self.oracle), self.oracle, ks)['exact']
        self.assertEqual(full_ok, bool((cutoff == 5).all()))
        wrong = self.votes(ks).copy()
        wrong[1, 0, 0] += 1
        self.assertFalse(scalability.check('ck', *self.save(wrong, kstop), self.oracle, ks)['exact'])

    def test_work_counters_are_exact_data_properties(self):
        stage = self.root / 'stage'
        stage.mkdir()
        np.save(stage / 'reference-A.npy', self.ref)
        np.save(stage / 'counts-A.npy', np.full(5, 3))
        np.save(stage / 'queries-A.npy', self.queries)
        np.save(stage / 'oracle-A.npy', self.oracle)
        wc = scalability.work_counters(stage, 'A', [1, 10])
        expected = sum(int((self.ref[:, j] == q[j]).sum()) for q in self.queries for j in range(5)) / len(self.queries)
        self.assertAlmostEqual(wc['posting_entries_per_query']['mean'], expected)
        self.assertEqual(wc['bitmap_words_per_query'], 5 * 7)            # V x ceil(400 / 64)
        self.assertEqual(wc['by_k']['10']['full_levels'], 6)


@unittest.skipUnless(CONFIG.exists(), 'scalability config not present')
class ConfigAndPlanTests(unittest.TestCase):
    def test_committed_config_validates_and_launch_is_disabled(self):
        config = load_config(CONFIG)
        self.assertFalse(config['run']['launch_enabled'])
        self.assertEqual(config['benchmark']['kind'], 'scalability')

    def test_invalid_configs_fail_closed(self):
        config = load_config(CONFIG)
        for path, value in [(('benchmark', 'arms'), ['ck', 'hnsw']), (('benchmark', 'sizes'), [2_000_000, 1_000_000]),
                            (('benchmark', 'dataset', 'recipes'), {}), (('run', 'root_volume_encrypted'), False)]:
            bad = copy.deepcopy(config)
            target = bad
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.assertRaises(ConfigError):
                validate_config(bad)

    def test_plan_rotates_arms_and_covers_every_requested_cell(self):
        bench = load_config(CONFIG)['benchmark']
        plan = scal_guest.cells(bench)
        main = [c for c in plan if c['kind'] == 'main']
        self.assertEqual(len(main), len(bench['sizes']) * len(bench['feature_sets']) * bench['reps'])
        for cell in main:
            self.assertEqual(sorted(cell['arms']), sorted(bench['arms']))
        firsts = {(c['size'], c['fs']): set() for c in main}
        for c in main:
            firsts[(c['size'], c['fs'])].add(c['arms'][0])
        self.assertTrue(all(len(v) == bench['reps'] for v in firsts.values()))   # a different first arm per rep
        caps = [c for c in plan if c['kind'] == 'cap']
        self.assertEqual(len(caps), len(bench['cap_sweep']['sizes']) * len(bench['cap_sweep']['feature_sets'])
                         * len(bench['cap_sweep']['caps_mib']))
        names = [f"{c['kind']}/{c['size']}/{c['fs']}/{c['tag']}" for c in plan]
        self.assertEqual(len(names), len(set(names)))

    def test_wrap_puts_each_phase_in_a_capped_scope(self):
        wrap = scal_guest.wrap_for(512, local=False)
        self.assertIn('MemoryMax=512M', wrap)
        self.assertIn('MemorySwapMax=0', wrap)
        self.assertIn('{arm_dir}', scal_guest.wrap_for(512, local=False, perf_events=['cycles']))
        self.assertEqual(scal_guest.wrap_for(512, local=True), '')


if __name__ == '__main__':
    unittest.main()
