"""Training-only external-freeze controls, on synthetic app and clock data."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsim.external import build_reference_min_cap, splice_min_cap
from hsim.lift import lift, lift_features
from hsim.reference import build_reference
from hsim.sessions import exclusion_matrix, mask_scores
from hsim.similarity import global_max, per_app_max_numpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from freeze_external import freeze_models, freeze_permutation
from hsim.external import pooled_outer


class ExternalControls(unittest.TestCase):
    def test_frozen_models_and_permutation_repeat_exactly(self):
        rng = np.random.default_rng(17)
        labels = np.array([0, 1, 0, 1, 0], dtype=np.int8)
        folds = {f'o{i}': {'app': np.full(20, i), 'y': np.tile([0, 1], 10), 'p_rf': rng.random(20),
                           'weight': rng.uniform(.1, 2., 20), 'capped_ii_S': rng.random((20, 5)),
                           'capped_ii_ref_apps': np.arange(5), 'capped_ii_ref_labels': labels,
                           'capped_ii_eligible': np.ones(5, bool)} for i in range(2)}
        rows = pooled_outer(folds, 'capped_ii', k_outer=2)
        self.assertEqual(freeze_models(rows)[1], freeze_models(rows)[1])
        full = np.tile(labels, 3)
        a, b = (freeze_permutation(rows, full, 9) for _ in range(2))
        self.assertEqual(a['tau'], b['tau'])
        np.testing.assert_array_equal(a['ref_labels'], b['ref_labels'])
        np.testing.assert_array_equal(np.sort(a['ref_labels']), np.sort(full))
        np.testing.assert_array_equal(a['model'].model.coef_, b['model'].model.coef_)

    def test_min_cap_splice_and_determinism(self):
        bins = np.array([[0, 0], [0, 0], [1, 0], [2, 0], [0, 0], [0, 1], [1, 1]], np.int8)
        app = np.array([0, 0, 1, 1, 2, 2, 2])
        labels, ids = np.array([0, 1, 0]), ['small', 'equal', 'large']
        queries = np.array([[0, 0], [1, -1], [-1, -1]], np.int8)
        valid = (queries >= 0).sum(axis=1)
        arr = {}
        for name in ('capped', 'uncapped'):
            ref = build_reference(bins, app, labels, ids, capped=name == 'capped', cap=2)
            scores = per_app_max_numpy(ref.bins, ref.bounds, queries)
            for k, v in dict(ref_apps=ref.apps, ref_labels=ref.labels, eligible=ref.eligible,
                             rows=np.diff(ref.bounds), distinct=ref.distinct, valid=valid,
                             max=np.nan_to_num(scores * valid[:, None]).astype('uint8')).items():
                arr[f'{name}_{k}'] = v
        ref = build_reference_min_cap(bins, app, labels, ids, cap=2)
        reverse = build_reference_min_cap(bins[::-1], app[::-1], labels, ids, cap=2)
        np.testing.assert_array_equal(np.diff(ref.bounds), [1, 2, 2])
        np.testing.assert_array_equal(ref.bins, reverse.bins)
        np.testing.assert_array_equal(splice_min_cap(arr)['capped_ii_S'],
                                      per_app_max_numpy(ref.bins, ref.bounds, queries))

    def test_conservative_intervals(self):
        # q could end at noon or midnight. The final two refs are on the next written date.
        times = {'q': (11*3600, 3600), 'overlap': (0, 60), 'far': (6*3600, 0),
                 'edge': (26*3600, 0), 'outside': (26*3600 + 1, 0)}
        refs = list(times)
        np.testing.assert_array_equal(exclusion_matrix(['q'], refs, times, 120),
                                      [[True, True, False, True, False]])
        np.testing.assert_array_equal(exclusion_matrix(refs, ['q'], times, 0).ravel(),
                                      [True, True, False, False, False])

    def test_mask_equals_column_removal_with_fold_prior(self):
        scores = np.array([[1., .75, .5], [.25, 1., .75], [.5, .25, 1.]])
        queries, refs = [1, 0, 1], np.array([3, 2, 4])
        excluded = np.zeros((5, 5), bool)
        excluded[0, refs] = True
        excluded[1, 3] = True
        labels, eligible = np.array([1, 0, 0]), np.ones(3, bool)
        masked = mask_scores(scores, queries, refs, excluded)
        maxima = global_max(masked, eligible)
        evidence = lift_features(masked, labels, eligible, .5)
        for i, q in enumerate(queries):
            kept = ~excluded[q, refs]
            values = scores[i, kept]
            np.testing.assert_equal(maxima[i], max(values) if len(values) else np.nan)
            hit_labels = labels[kept][values >= .5]
            expected = lift(np.array([sum(hit_labels == 1)]), np.array([sum(hit_labels == 0)]), 1, 2)
            np.testing.assert_equal(evidence['L'][i], expected[0])
