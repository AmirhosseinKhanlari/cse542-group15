"""Workload generator: differential tests against the M2 pipeline, determinism, leakage checks and spec validation.

Reuses the synthetic HDF5 fixture of tests/test_cesnet_tls22.py (`EndToEndTests._write_h5`) and the M2 functions
`cesnet_tls22_prepare.sample / edges / stage` as the oracle: on identical input, the generator's TRAIN and STREAM rows,
raw values, labels, hash ranks and decile edges must equal M2's, and binning its rows with M2 edges must reproduce
M2's staged int8 matrices.
"""
import copy
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from drift_detection.drift_psi import bin_indices
from experiments import cesnet_tls22_prepare as prep
from pipeline.workload import generate, manifest as mf, spec as sp
from pipeline.workload.source import ArrayDaySource, HDF5DaySource

HAS_TABLES = importlib.util.find_spec('tables') is not None
W40, W41 = list(prep.TRAIN_DAYS), list(prep.TEST_DAYS)


def write_fixture(path, rows_per_day=400):
    from tests.test_cesnet_tls22 import EndToEndTests
    EndToEndTests._write_h5(None, path, rows_per_day=rows_per_day)


def small_spec(**overrides):
    raw = {'name': 'fixture',
           'roles': {'TRAIN': {'days': ['D20211004', 'D20211005', 'D20211006', 'D20211009'], 'cap': 1000},
                     'CAL': {'days': ['D20211007', 'D20211010']}, 'HOLD': {'days': ['D20211008']},
                     'STREAM': {'days': W41, 'cap': 2000}},
           'edges': {'rows': 500}, 'reference': {'rows': 500}, 'batches': {'flows': 64},
           'labels': {'per_batch': 8, 'delay_batches': 3}, 'chunk_rows': 97, 'bucket_rows': 128}
    for key, value in overrides.items():
        raw[key] = value
    return sp.resolve(raw)


def read_role(root, role, kind):
    days = json.loads((Path(root) / 'manifest.json').read_text())['spec']['roles'][role]['days']
    return pd.concat([pq.read_table(Path(root) / kind / role / f'{d}.parquet').to_pandas() for d in days],
                     ignore_index=True)


@unittest.skipUnless(HAS_TABLES, 'PyTables not installed')
class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.h5 = cls.tmp / 'x.h5'
        write_fixture(cls.h5)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def build(self, spec, name, source=None):
        out = self.tmp / name
        if source is None:
            with HDF5DaySource(self.h5) as src:
                return generate.build(spec, src, out), out
        return generate.build(spec, source, out), out

    # ------------------------------------------------------------------ differential (M2 as oracle)

    def test_rows_ranks_values_edges_and_bins_equal_m2(self):
        d = self.tmp / 'm2'
        with mock.patch('experiments.benchmark_flow_retrieval.guard', return_value=0), \
                mock.patch.multiple(prep, DRAWS=1, DRAW_ROWS=100, QUERY_ROWS=20):
            prep.sample(self.h5, d / 's', sizes=(200, 500), edge_rows=300, chunk_rows=97)
            prep.edges(d / 's', d / 'e')
            prep.stage(d / 's', d / 'e', d / 'g')
        spec = sp.resolve({'roles': {'TRAIN': {'days': W40, 'cap': 900}, 'STREAM': {'days': W41, 'cap': 20}},
                           'edges': {'start': 500, 'rows': 300}, 'reference': {'rows': 500}, 'batches': {'flows': 7},
                           'labels': {'per_batch': 2, 'delay_batches': 1}, 'chunk_rows': 97, 'bucket_rows': 7})
        _, out = self.build(spec, 'differential')
        names = generate.feature_names()
        # Hash ranks, row identity, labels and raw values of the reference (ranks < 500) and the queries.
        for role, m2_role, limit in (('TRAIN', 'reference', 500), ('STREAM', 'queries', 20)):
            feats = read_role(out, role, 'features')
            labs = read_role(out, role, 'labels')
            self.assertTrue((feats['row_uid'].to_numpy() == labs['row_uid'].to_numpy()).all())
            order = np.argsort(labs['rank'].to_numpy())[:limit]
            m2f = pq.read_table(d / 's' / f'{m2_role}_features.parquet').to_pandas().sort_values('rank')
            m2l = pq.read_table(d / 's' / f'{m2_role}_labels.parquet').to_pandas().sort_values('rank')
            m2f, m2l = m2f[m2f['rank'] < limit], m2l[m2l['rank'] < limit]
            np.testing.assert_array_equal(labs['rank'].to_numpy()[order], m2l['rank'].to_numpy())
            np.testing.assert_array_equal(labs['row_uid'].to_numpy()[order], m2l['ID'].to_numpy())
            np.testing.assert_array_equal(labs['source_position'].to_numpy()[order], m2l['row'].to_numpy())
            for task in ('APP', 'CATEGORY'):
                np.testing.assert_array_equal(labs[task].to_numpy()[order], m2l[task].to_numpy())
            for n in names:
                np.testing.assert_array_equal(feats[n].to_numpy()[order], m2f[n].to_numpy(), err_msg=n)
            # Binning with the M2 edges reproduces M2's staged int8 bins.
            m2_ref = json.loads((d / 'e' / 'edges.json').read_text())['reference']
            stage = json.loads((d / 'g' / 'stage.json').read_text())
            names_b = [n for n in prep.FEATURE_SETS['B'] if n in m2_ref]
            bins = bin_indices({n: m2_ref[n] for n in names_b}, feats.iloc[order][names_b].reset_index(drop=True))
            staged = np.load(d / 'g' / stage['files'][f'B_{m2_role}'])[:limit]
            np.testing.assert_array_equal(bins.astype(np.int8), staged)
        # Decile edges fitted on the same rank range equal M2's edges.json.
        schema = json.loads((out / 'schema.json').read_text())
        m2_edges = json.loads((d / 'e' / 'edges.json').read_text())
        self.assertEqual(schema['binning']['edges'], {n: v['edges'] for n, v in m2_edges['reference'].items()})
        self.assertEqual(schema['binning']['dropped_constant'], m2_edges['dropped_constant'])

    def test_array_source_gives_identical_content(self):
        spec = small_spec()
        m1, _ = self.build(spec, 'from_h5')
        import tables
        with tables.open_file(str(self.h5)) as h5:
            arrays = {t._v_pathname.rsplit('/', 1)[1]: t.read() for t in h5.walk_nodes('/', classname='Table')}
        m2, _ = self.build(spec, 'from_array', ArrayDaySource(arrays))
        self.assertEqual(m1['content_id'], m2['content_id'])
        self.assertNotEqual(m1['workload_id'], m2['workload_id'])        # different source identity

    def test_bucketing_does_not_change_content(self):
        a, _ = self.build(small_spec(bucket_rows=64), 'buckets_small')
        b, _ = self.build(small_spec(bucket_rows=65536), 'buckets_large')
        differing = [n for n in a['files'] if a['files'][n]['content_sha256'] != b['files'][n]['content_sha256']]
        self.assertEqual(differing, [])

    # ------------------------------------------------------------------ determinism and integrity

    def test_rebuild_is_byte_identical_and_verifiable(self):
        spec = small_spec()
        a, out_a = self.build(spec, 'det_a')
        b, out_b = self.build(spec, 'det_b')
        self.assertEqual((out_a / 'manifest.json').read_text(), (out_b / 'manifest.json').read_text())
        mf.verify(out_a, content=True)
        tampered = self.tmp / 'tampered'
        shutil.copytree(out_a, tampered)
        target = tampered / 'stream' / 'label_plan_position.npy'
        target.chmod(0o644)
        raw = bytearray(target.read_bytes())
        raw[-1] ^= 1
        target.write_bytes(bytes(raw))
        with self.assertRaises(mf.VerificationError):
            mf.verify(tampered)

    # ------------------------------------------------------------------ partitions, order, plan, leakage

    def test_injected_holdout_partitions_and_plan(self):
        spec = small_spec(scenario={'kind': 'app_holdout', 'fold': 0, 'onset_day': 'D20211013'})
        m, out = self.build(spec, 'holdout')
        self.assertTrue(all(m['checks'].values()))
        holdout = m['scenario']['holdout_apps']
        self.assertTrue(holdout)
        for role in ('TRAIN', 'CAL', 'HOLD'):
            self.assertFalse(read_role(out, role, 'labels')['APP'].isin(holdout).any())
        for day in spec['roles']['STREAM']['days']:
            app = pq.read_table(out / 'labels' / 'STREAM' / f'{day}.parquet')['APP'].to_numpy()
            self.assertEqual(bool(np.isin(app, holdout).any()), day >= 'D20211013', day)
        uids = {r: set(read_role(out, r, 'labels')['row_uid']) for r in spec['roles']}
        for a in uids:
            for b in uids:
                if a < b:
                    self.assertFalse(uids[a] & uids[b])
        for role in spec['roles']:
            self.assertFalse(generate.FORBIDDEN_FEATURES & set(pq.read_schema(
                out / 'features' / role / f"{spec['roles'][role]['days'][0]}.parquet").names))
        schedule = np.load(out / 'stream' / 'schedule.npy')
        self.assertTrue((schedule[:, 3] <= 64).all())
        self.assertEqual(int(schedule[:, 3].sum()), m['stream']['rows'])
        stream = read_role(out, 'STREAM', 'labels')
        pos = np.load(out / 'stream' / 'label_plan_position.npy')
        self.assertTrue(stream['eligible'].to_numpy()[pos].all())
        self.assertLessEqual(np.bincount(np.load(out / 'stream' / 'label_plan_batch.npy')).max(), 8)

    def test_fold_rule_on_unique_pairs_equals_rows(self):
        from pipeline.workload.folds import holdout_folds
        rng = np.random.default_rng(4)
        app = rng.integers(0, 40, 5000)
        cat = app % 7                                         # CATEGORY is a function of APP
        pairs = np.unique(np.stack([app, cat]), axis=1)
        self.assertEqual(holdout_folds(app, cat), holdout_folds(pairs[0], pairs[1]))

    def test_within_day_order_modes(self):
        for order in ('keyed_permutation', 'source_order'):
            spec = small_spec(order=order)
            _, out = self.build(spec, f'order_{order}')
            for day in spec['roles']['STREAM']['days']:
                labs = pq.read_table(out / 'labels' / 'STREAM' / f'{day}.parquet').to_pandas()
                key = labs['rank'] if order == 'keyed_permutation' else labs['source_position']
                self.assertTrue(key.is_monotonic_increasing, (order, day))

    def test_spec_validation(self):
        base = {'roles': {'TRAIN': {'days': ['D20211004']}, 'STREAM': {'days': ['D20211011']}}}
        bad = [
            {'roles': {'TRAIN': {'days': ['D20211004']}, 'STREAM': {'days': ['D20211004']}}},          # overlap
            {'roles': {'TRAIN': {'days': ['D20211011']}, 'STREAM': {'days': ['D20211010']}}},          # time order
            {**base, 'edges': {'rows': 10}, 'roles': {'TRAIN': {'days': ['D20211004'], 'cap': 5},
                                                      'STREAM': {'days': ['D20211011']}}},
            {**base, 'batches': {'flows': 100}, 'bucket_rows': 50},
            {**base, 'labels': {'delay_batches': 0}},
            {**base, 'scenario': {'kind': 'app_holdout', 'onset_day': 'D20211004'}},
            {**base, 'unexpected': 1},
            {'roles': {'TRAIN': {'days': ['D20211004']}}},
        ]
        for raw in bad:
            with self.assertRaises(sp.SpecError, msg=raw):
                sp.resolve(copy.deepcopy(raw))
        sp.resolve(copy.deepcopy(base))


if __name__ == '__main__':
    unittest.main()
