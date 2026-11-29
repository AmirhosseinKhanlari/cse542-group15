"""Retrieval backend adapters: configuration mapping and exactness against the pipeline's independent oracle.

The exactness tests need `mantis_bench` from experiment/aws-mantis-bitmap-integration; set MANTIS_BENCH to its
path (they are skipped otherwise)."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.cesnet_tls22_knn_bench import distance_histogram
from pipeline.kernel.retrieval import RetrievalRequest, verify_against_oracle
from pipeline.kernel.retrieval_backends import (BACKENDS, BackendError, RustRetrieval, from_config, sha256_file,
                                                stage_reference)

BENCH = os.environ.get('MANTIS_BENCH')
PAIRS = [(b, t) for b, ts in BACKENDS.items() for t in ts]


def synthetic(rows=70_000, seed=7):
    """Duplicate-heavy rows spanning several 64-row words and two 64,512-row chunks; 12 features, 2-10 bins."""
    rng = np.random.default_rng(seed)
    counts = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 2, 3, 10], np.int64)
    base = rng.integers(0, counts, size=(rows // 4, len(counts)))
    reference = np.concatenate([base, base[rng.integers(0, len(base), rows - len(base))]]).astype(np.int8)
    queries = np.concatenate([reference[rng.integers(0, rows, 24)],                   # exact twins
                              rng.integers(0, counts, size=(24, len(counts)))]).astype(np.int8)
    queries[30, 3] = -1                                                              # missing value
    queries[31, :6] = -1
    queries[32, 4] = counts[4]                                                       # unseen (out-of-vocabulary) bin
    return reference, counts, queries


class ConfigTests(unittest.TestCase):
    def test_disabled_and_none_give_no_backend(self):
        for cfg in ({'enabled': False, 'backend': 'mantis_plain'}, {'enabled': True, 'backend': 'none'}):
            self.assertIsNone(from_config(cfg, binaries={}, reference='r', counts='c', work_dir='w'))

    def test_unknown_backend_transport_and_contract_fail_closed(self):
        with self.assertRaises(BackendError):
            from_config({'enabled': True, 'backend': 'exact_scan'}, binaries={}, reference='r', counts='c', work_dir='w')
        with self.assertRaises(BackendError):
            RustRetrieval('mantis_rrr', 'hst1', {}, 'r', 'c', 'w')
        with self.assertRaises(BackendError):
            RustRetrieval('mantis_plain', 'cli', {}, 'r', 'c', 'w', contract_version='0.0')

    def test_hst1_is_not_a_transport_and_cli_is_the_default(self):
        with self.assertRaises(BackendError):
            from_config({'enabled': True, 'backend': 'bitmap_kstop', 'transport': 'hst1'}, binaries={}, reference='r',
                        counts='c', work_dir='w')
        b = from_config({'enabled': True, 'backend': 'bitmap_kstop'}, binaries={}, reference='r', counts='c', work_dir='w')
        self.assertEqual((b.transport, b.selector), ('cli', 'ck-stream'))
        b = from_config({'enabled': True, 'backend': 'mantis_rrr'}, binaries={}, reference='r', counts='c', work_dir='w')
        self.assertEqual((b.transport, b.selector), ('cli', ('rrr', 'tokens')))

    def test_stage_reference_bins_with_schema_edges(self):
        edges = {'a': [1.0, 5.0], 'b': [0.5]}
        X = np.array([[0.0, 0.0], [1.0, 1.0], [7.0, 0.5]])
        with tempfile.TemporaryDirectory() as tmp:
            r, c = stage_reference(X, edges, ['a', 'b'], Path(tmp) / 'ref')
            np.testing.assert_array_equal(np.load(r), [[0, 0], [0, 1], [2, 0]])
            np.testing.assert_array_equal(np.load(c), [3, 2])
            with self.assertRaises(BackendError):
                stage_reference(np.array([[np.nan, 0.0]]), edges, ['a', 'b'], Path(tmp) / 'nan')


@unittest.skipUnless(BENCH, 'set MANTIS_BENCH to the mantis_bench executable')
class ExactnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.reference, cls.counts, cls.queries = synthetic()
        np.save(root / 'reference.npy', cls.reference)
        np.save(root / 'counts.npy', cls.counts)
        cls.oracle = distance_histogram(cls.reference, cls.queries)
        cls.root = root
        cls.binaries = {'mantis_bench': (BENCH, sha256_file(BENCH))}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def backend(self, name, transport, **kw):
        work = Path(tempfile.mkdtemp(dir=self.root, prefix=f'{name}-{transport}-'))
        return RustRetrieval(name, transport, self.binaries, self.root / 'reference.npy', self.root / 'counts.npy',
                             work, **kw)

    def test_every_backend_and_transport_matches_the_oracle(self):
        F = self.reference.shape[1]
        configs = ((1, None), (10, None), (5, 3))
        for name, transport in PAIRS:
            with self.subTest(backend=name, transport=transport):
                b = self.backend(name, transport, oracle_check=(self.queries[:8], self.oracle[:8], ((1, None),)))
                b.open()
                try:
                    result = b.query(RetrievalRequest(self.queries, configs, ('d1', 'cells', 'votes')))
                    verify_against_oracle(result, self.oracle, configs)
                    again = b.query(RetrievalRequest(self.queries, configs, ('d1', 'cells', 'votes')))
                    for x, y in ((result.d1, again.d1), (result.cells, again.cells), (result.votes, again.votes)):
                        np.testing.assert_array_equal(x, y)                                  # deterministic
                    only = b.query(RetrievalRequest(self.queries[:4], ((10, F),), ('d1',)))
                    verify_against_oracle(only, self.oracle[:4], ((10, F),))                 # internal (1, F) added
                    self.assertIsNone(only.votes)
                    d = b.describe()
                    self.assertTrue(d['oracle_check']['passed'])
                    self.assertEqual(d['rows'], len(self.reference))
                finally:
                    b.close()
                self.assertFalse(b.describe()['opened'])

    def test_all_missing_queries_are_rejected_unless_opted_in(self):
        q = self.queries[:3].copy()
        q[1] = -1
        b = self.backend('mantis_plain', 'cli')
        b.open()
        try:
            with self.assertRaises(BackendError):
                b.query(RetrievalRequest(q, ((1, None),), ('d1',)))
        finally:
            b.close()
        b = self.backend('mantis_plain', 'cli', all_missing='empty')
        b.open()
        try:
            result = b.query(RetrievalRequest(q, ((1, None),), ('d1', 'votes')))
            self.assertEqual(result.d1[1], -1)
            self.assertEqual(result.votes[0, 1, 0], 0)
        finally:
            b.close()

    def test_wrong_binary_digest_and_incomplete_reference_fail_closed(self):
        b = RustRetrieval('mantis_plain', 'cli', {'mantis_bench': (BENCH, '0' * 64)}, self.root / 'reference.npy',
                          self.root / 'counts.npy', Path(tempfile.mkdtemp(dir=self.root)))
        with self.assertRaises(BackendError):
            b.open()
        bad = self.reference.copy()
        bad[5, 2] = -1
        np.save(self.root / 'bad.npy', bad)
        b = RustRetrieval('packed', 'cli', self.binaries, self.root / 'bad.npy', self.root / 'counts.npy',
                          Path(tempfile.mkdtemp(dir=self.root)))
        with self.assertRaises(BackendError):
            b.open()

    def test_failed_oracle_check_fails_closed(self):
        wrong = self.oracle[:4].copy()
        wrong[:, 0] += 1
        b = self.backend('mantis_plain', 'cli', oracle_check=(self.queries[:4], wrong, ((1, None),)))
        with self.assertRaises(AssertionError):
            b.open()
        self.assertFalse(b.describe()['opened'])
        with self.assertRaises(BackendError):
            b.query(RetrievalRequest(self.queries[:2], ((1, None),), ('d1',)))


if __name__ == '__main__':
    unittest.main()


class _Model:
    def predict(self, batch):
        from pipeline.kernel.contracts import Output
        return Output(np.zeros(len(batch.rows), np.int16), np.zeros(len(batch.rows)))

    def state(self):
        return {}

    def version_info(self):
        return {}

    @staticmethod
    def digest(output):
        return '00' * 32


class _D1Probe:
    """Test-only monitor: queries the coordinator's retrieval slot with each batch's bins (the M6 familiarity
    monitor is not implemented; this exercises only the slot and the adapter)."""

    def start(self, model):
        pass

    def observe(self, batch, output, context):
        result = context.retrieval.query(RetrievalRequest(batch.X.astype(np.int8), ((1, None), (10, None)),
                                                          ('d1', 'votes')))
        return {'d1': result.d1.tolist(), 'votes10': result.votes[1, :, 0].tolist()}

    def model_changed(self, model):
        pass


@unittest.skipUnless(BENCH, 'set MANTIS_BENCH to the mantis_bench executable')
class CoordinatorTests(ExactnessTests):
    def test_backend_swap_reproduces_the_signal_trace_through_the_coordinator(self):
        from experiments.cesnet_tls22_knn_bench import oracle_votes
        from pipeline.kernel.contracts import Batch
        from pipeline.kernel.coordinator import Coordinator
        batches = [Batch(t, 'd', np.arange(t * 12, t * 12 + 12), np.arange(12, dtype=np.uint32),
                         self.queries[t * 12:t * 12 + 12].astype(np.float32)) for t in range(4)]
        traces = {}
        for name, transport in PAIRS:
            b = self.backend(name, transport)
            result = Coordinator(batches, _Model(), monitor=_D1Probe(), retrieval=b).run()
            self.assertFalse(b.describe()['opened'])                      # closed by the coordinator
            self.assertEqual(result['retrieval']['backend'], name)        # describe() recorded in the run result
            self.assertEqual(result['retrieval']['calls'], len(batches))
            traces[name] = [e['signals'] for e in result['events']]
        first = next(iter(traces.values()))
        for name, trace in traces.items():
            self.assertEqual(trace, first, f'{name} changed the signal trace')
        oracle = self.oracle[:48]
        d1 = np.where((oracle > 0).any(1), (oracle > 0).argmax(1), -1)
        self.assertEqual(sum((e['d1'] for e in first), []), d1.tolist())
        self.assertEqual(sum((e['votes10'] for e in first), []), oracle_votes(oracle, 10, oracle.shape[1] - 1).tolist())

    def test_every_backend_and_transport_matches_the_oracle(self):   # covered by ExactnessTests
        pass

    def test_all_missing_queries_are_rejected_unless_opted_in(self):
        pass

    def test_wrong_binary_digest_and_incomplete_reference_fail_closed(self):
        pass

    def test_failed_oracle_check_fails_closed(self):
        pass
