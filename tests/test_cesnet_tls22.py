"""Focused tests for the CESNET-TLS22 M1-M3 tooling (synthetic data only; no dataset needed).

The HDF5 end-to-end test needs PyTables and is skipped without it.
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import cesnet_tls22_prepare as prep
from experiments import cesnet_tls22_stats as stats
from pipeline.flow_retrieval import BoundedBruteForce, InvertedIndex
from pipeline.partition_refinement import canonical_summary, merge_summaries, refine_partition_word


def _offsets(counts):
    return np.r_[0, np.cumsum(counts)].astype(np.int64)


def _fixture(rows=300, seed=0, missing=False):
    rng = np.random.default_rng(seed)
    counts = np.array([3, 5, 2, 4, 4, 6])
    ref = np.column_stack([rng.integers(0, c, rows) for c in counts]).astype(np.int16)
    ref[:, 4] = ref[:, 3]                       # identical feature -> identical posting lists
    ref[:, 2] = (ref[:, 0] == 0)                # deterministic dependency -> one shared list
    ref[rows // 3:rows // 3 + 20] = ref[0]      # duplicate rows
    if missing:
        ref[rng.random(ref.shape) < 0.05] = -1
    return ref, counts


class PartitionTests(unittest.TestCase):
    def test_chunked_summaries_equal_existing_partitions(self):
        for missing in (False, True):
            ref, counts = _fixture(missing=missing)
            offsets = _offsets(counts)
            expected = refine_partition_word(ref, offsets.astype(np.uint32)).token_class
            index = InvertedIndex(ref, counts, colors=True).token_to_color
            np.testing.assert_array_equal(expected, index)
            for chunk in (1, 7, 63, 64, 65, 300):
                merged = None
                for a in range(0, len(ref), chunk):
                    s = stats.chunk_summary(ref[a:a + chunk], offsets)
                    merged = s if merged is None else merge_summaries(merged, s)
                got = canonical_summary(merged.token_class, merged.token_count).token_class
                np.testing.assert_array_equal(got, expected, err_msg=f'chunk={chunk} missing={missing}')

    def test_layout_bytes_equal_actual_arrays(self):
        for missing in (False, True):
            ref, counts = _fixture(missing=missing)
            offsets = _offsets(counts)
            s = stats.chunk_summary(ref, offsets)
            nonempty, cls, first, _ = stats.nonempty_classes(s)
            valid = ref >= 0
            b = stats.layout_bytes(len(ref), len(counts), int(offsets[-1]), len(nonempty), len(cls),
                                   int(s.token_count[nonempty[first]].sum()), int(valid.sum()),
                                   int((~valid).any(axis=0).sum()), int((~valid).sum()), int(counts.max()))

            def nbytes(x):
                return sum(a.nbytes for a in x.arrays().values())
            self.assertEqual(b['packed'], nbytes(BoundedBruteForce(ref, counts)))
            self.assertEqual(b['inverted_postings'], nbytes(InvertedIndex(ref, counts)))
            self.assertEqual(b['color_postings'], nbytes(InvertedIndex(ref, counts, colors=True)))

    def test_bitmap_layout_formula(self):
        # rust bitmap.rs BitmapIndex::arrays with 3 features, 7 tokens, 130 rows (3 words), no missing.
        b = stats.layout_bytes(130, 3, 7, 6, 4, 0, 390, 0, 0, 3)
        words = 3
        self.assertEqual(b['bitmap'], 4 + 4 * 4 + 4 * 3 + 8 * 6 * words + 0 + 4 * 3 + 0 + 4 * 7)
        self.assertEqual(b['color_bitmap'] - b['bitmap'], 8 * (4 - 6) * words)


class PaddingTests(unittest.TestCase):
    def test_padding_classes_are_attributed(self):
        rng = np.random.default_rng(1)
        rows = 400
        plen = rng.integers(3, 31, rows)
        pos = np.arange(30)[None, :]
        padded = pos >= plen[:, None]
        size = np.where(padded, 0, rng.integers(1, 4, (rows, 30)))        # bin 0 = padding only
        dirs = np.where(padded, 1, rng.integers(0, 1, (rows, 30)))         # bin 1 = padding only (real = bin 0)
        mat = np.hstack([rng.integers(0, 3, (rows, 1)), size, dirs]).astype(np.int8)
        names = ['STAT'] + [f'PPI_SIZE_{i + 1}' for i in range(30)] + [f'PPI_DIR_{i + 1}' for i in range(30)]
        counts = [3] + [4] * 30 + [2] * 30
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            np.save(d / 'B.npy', mat)
            np.save(d / 'len.npy', plen.astype(np.uint8))
            features = [{'name': n, 'ppi_position': (int(n.rsplit('_', 1)[1]) - 1) if n.startswith('PPI_') else None}
                        for n in names]
            job = {'matrix': 'B', 'population': 'main', 'feature_set': 'B', 'sizes': [rows], 'ppi_len': 'len'}
            [snap] = stats.analyze(d, {'B': 'B.npy', 'len': 'len.npy'}, {'features': features, 'bin_counts': counts},
                                   job, chunk_rows=64)
        p = snap['padding']
        # Positions with some padding (K) contribute SIZE#bin0 and DIR#bin1 (both = padded set) and DIR#bin0
        # (= real-packet set). Equal sets at different positions (no flow of that length) share a class.
        positions = [i for i in range(30) if (plen <= i).any()]
        distinct = len({tuple(np.flatnonzero(plen <= i)) for i in positions})
        self.assertEqual(p['padding_tokens'], 3 * len(positions))
        self.assertEqual(p['padding_classes'], 2 * distinct)
        self.assertEqual(p['excess_duplicates_from_padding'], 3 * len(positions) - 2 * distinct)
        self.assertEqual(p['padding_as_missing']['features_with_missing'], 2 * len(positions))


class PrepareTests(unittest.TestCase):
    def test_feature_columns_exclude_labels_and_keys(self):
        names = [c[0] for c in prep.feature_columns()]
        for forbidden in prep.LABEL_COLUMNS + prep.KEY_COLUMNS:
            self.assertNotIn(forbidden, names)
        self.assertEqual(len(names), len(prep.STAT_COLUMNS) + len(prep.FLAG_COLUMNS) + 90)
        self.assertIsNone(prep.PPI_COLUMN.match('PPI_LEN'))
        self.assertEqual(prep.PPI_COLUMN.match('PPI_SIZE_30').groups(), ('SIZE', '30'))

    def test_hash_keys_are_deterministic_and_distinct(self):
        a = prep.row_keys(2, 0, 50_000, 7)
        np.testing.assert_array_equal(a, prep.row_keys(2, 0, 50_000, 7))
        self.assertEqual(len(np.unique(a)), len(a))
        self.assertFalse(np.array_equal(a, prep.row_keys(3, 0, 50_000, 7)))
        self.assertFalse(np.array_equal(a, prep.row_keys(2, 0, 50_000, 8)))

    def test_fingerprint_equal_iff_rows_equal(self):
        cols = [np.array([1, 1, 2], np.uint32), np.array([0.5, 0.5, 0.5], np.float32), np.array([3, 3, 3], np.uint8)]
        fp = prep._fingerprint(cols)
        self.assertTrue((fp[0] == fp[1]).all())
        self.assertFalse((fp[0] == fp[2]).all())


class KnnOracleTests(unittest.TestCase):
    def test_histogram_oracle_equals_existing_knn_oracle(self):
        from experiments import cesnet_tls22_knn_bench as kb
        from experiments.rust_native_stage import knn_oracle
        rng = np.random.default_rng(3)
        for d in (5, 22, 40):
            pool = rng.integers(0, 4, (30, d)).astype(np.int8)
            ref = pool[rng.integers(0, 30, 700)]                     # heavy duplication -> ties
            queries = np.vstack([ref[:3], rng.integers(0, 5, (6, d)).astype(np.int8)])   # twins and OOV bins
            queries[4, :2] = -1                                      # missing query features
            hist = kb.distance_histogram(ref, queries, chunk=97, block=3)
            self.assertTrue((hist.sum(axis=1) == len(ref)).all())
            configs = [(1, 0), (1, 1), (3, 2), (5, d), (50, d // 2), (700, d), (1000, 3), (2, -1)]
            expected = knn_oracle(ref, np.zeros(len(ref), np.int64), queries, configs, classes=1)[:, :, 0]
            got = np.stack([kb.oracle_votes(hist, k, r) for k, r in configs])
            np.testing.assert_array_equal(got, expected)
            for k, r in configs[:-1]:
                cut = kb.cutoffs(hist, k, r)
                np.testing.assert_array_equal(np.cumsum(hist, axis=1)[np.arange(len(hist)), cut], kb.oracle_votes(hist, k, r))


@unittest.skipUnless(importlib.util.find_spec('tables'), 'PyTables not installed')
class EndToEndTests(unittest.TestCase):
    def _write_h5(self, path, rows_per_day=400):
        import tables
        dtype = np.dtype([('ID', '<u4'), ('BYTES', '<u8'), ('BYTES_REV', '<u8'), ('PACKETS', '<u4'),
                          ('PACKETS_REV', '<u4'), ('DURATION', '<f4'), ('PPI', '<f4', (3, 30)), ('PPI_LEN', '<u2'),
                          ('PPI_DURATION', '<f4'), ('PPI_ROUNDTRIPS', '<u2'), ('APP', '<i2'), ('CATEGORY', '<i2'),
                          ('TCP_FLAGS', 'u1'), ('TCP_FLAGS_REV', 'u1')]
                         + [(f'FLAG_{f}{s}', '?') for f in ('CWR', 'ECE', 'URG', 'ACK', 'PSH', 'RST', 'SYN', 'FIN')
                            for s in ('', '_REV')])
        rng = np.random.default_rng(5)
        with tables.open_file(str(path), 'w') as h5:
            group = h5.create_group('/', 'flows')
            next_id = 0
            for day in prep.TRAIN_DAYS + prep.TEST_DAYS:
                rec = np.zeros(rows_per_day, dtype)
                rec['ID'] = np.arange(next_id, next_id + rows_per_day)
                next_id += rows_per_day
                for n in ('BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV', 'PPI_ROUNDTRIPS'):
                    rec[n] = rng.integers(1, 5000, rows_per_day)
                rec['DURATION'] = rng.random(rows_per_day)
                rec['PPI_DURATION'] = rng.random(rows_per_day)
                rec['PPI_LEN'] = rng.integers(3, 31, rows_per_day)
                pad = np.arange(30)[None, :] >= rec['PPI_LEN'][:, None]
                rec['PPI'][:, 0] = np.where(pad, 0, rng.integers(0, 50, (rows_per_day, 30)))
                rec['PPI'][:, 1] = np.where(pad, 0, rng.choice([-1, 1], (rows_per_day, 30)))
                rec['PPI'][:, 2] = np.where(pad, 0, rng.integers(1, 1500, (rows_per_day, 30)))
                rec['APP'] = rng.integers(0, 5, rows_per_day)
                rec['CATEGORY'] = rec['APP'] % 2
                rec['TCP_FLAGS'] = rng.integers(0, 256, rows_per_day)
                rec['TCP_FLAGS_REV'] = rng.integers(0, 256, rows_per_day)
                for i, f in enumerate(('FIN', 'SYN', 'RST', 'PSH', 'ACK', 'URG', 'ECE', 'CWR')):
                    rec[f'FLAG_{f}'] = (rec['TCP_FLAGS'] >> i) & 1
                    rec[f'FLAG_{f}_REV'] = (rec['TCP_FLAGS_REV'] >> i) & 1
                h5.create_table(group, day, rec, filters=tables.Filters(complevel=1, complib='blosc'))

    def test_pipeline_is_deterministic_and_separates_labels(self):
        with tempfile.TemporaryDirectory() as d, mock.patch('experiments.benchmark_flow_retrieval.guard', return_value=0), \
                mock.patch.multiple(prep, DRAWS=1, DRAW_ROWS=100, QUERY_ROWS=20):
            d = Path(d)
            self._write_h5(d / 'x.h5')
            outs = []
            for run in ('a', 'b'):
                prep.sample(d / 'x.h5', d / f's{run}', sizes=(200, 500), edge_rows=300, chunk_rows=97)
                prep.edges(d / f's{run}', d / f'e{run}')
                prep.stage(d / f's{run}', d / f'e{run}', d / f'g{run}')
                outs.append(json.loads((d / f'g{run}' / 'stage.json').read_text())['files_sha256'])
            self.assertEqual(outs[0], outs[1])
            manifest = json.loads((d / 'ga' / 'stage.json').read_text())
            names = [f['name'] for f in manifest['feature_sets']['B']['features']]
            for forbidden in ('APP', 'CATEGORY', 'ID', 'rank'):
                self.assertNotIn(forbidden, names)
            ref = np.load(d / 'ga' / manifest['files']['B_reference'])
            self.assertEqual(ref.shape[0], 500)
            self.assertTrue((ref >= 0).all())
            stats.run(d / 'ga', d / 'stats', chunk_rows=128, crosscheck_rows=200)
            report = json.loads((d / 'stats' / 'stats.json').read_text())
            self.assertTrue(report['crosscheck'][0]['bytes_match'])


if __name__ == '__main__':
    unittest.main()
