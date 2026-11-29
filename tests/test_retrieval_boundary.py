"""Retrieval integration boundary: no backend is substituted, the exactness gate matches the existing oracle, and
the coordinator owns only the backend lifecycle."""
import unittest

import numpy as np

from experiments.cesnet_tls22_knn_bench import distance_histogram, oracle_votes
from pipeline.kernel.contracts import Batch, Output
from pipeline.kernel.coordinator import Coordinator
from pipeline.kernel.retrieval import (CANDIDATES, RetrievalBackend, RetrievalRequest, RetrievalResult,
                                       RetrievalUnavailable, resolve, verify_against_oracle)


class FakeBackend(RetrievalBackend):
    def __init__(self):
        self.calls = []

    def describe(self):
        return {'name': 'fake', 'contract_version': 'test'}

    def open(self):
        self.calls.append('open')

    def query(self, request):
        self.calls.append('query')

    def close(self):
        self.calls.append('close')


class Model:
    def predict(self, batch):
        return Output(np.zeros(len(batch.rows), np.int16), np.zeros(len(batch.rows)))

    def state(self):
        return {}

    def version_info(self):
        return {}

    @staticmethod
    def digest(output):
        return '00' * 32


class RetrievalBoundaryTests(unittest.TestCase):
    def test_no_backend_is_substituted(self):
        for name in list(CANDIDATES) + ['unknown']:
            with self.assertRaises(RetrievalUnavailable):
                resolve(name)

    def test_exactness_gate_uses_the_oracle(self):
        rng = np.random.default_rng(0)
        ref = rng.integers(0, 4, (300, 6)).astype(np.int8)
        queries = rng.integers(0, 4, (20, 6)).astype(np.int8)
        queries[3, 2] = -1                                     # a missing query feature is skipped
        hist = distance_histogram(ref, queries)
        configs = [(1, None), (10, 3)]
        votes = np.stack([oracle_votes(hist, k, 6 if r is None else r) for k, r in configs])[:, :, None]
        exact = RetrievalResult(d1=np.where((hist > 0).any(1), (hist > 0).argmax(1), -1), cells=hist[:, None, :].copy(),
                                votes=votes)
        self.assertTrue(verify_against_oracle(exact, hist, configs))
        for field in ('d1', 'cells', 'votes'):
            bad = RetrievalResult(d1=exact.d1.copy(), cells=exact.cells.copy(), votes=exact.votes.copy())
            getattr(bad, field).flat[0] += 1
            with self.assertRaises(AssertionError, msg=field):
                verify_against_oracle(bad, hist, configs)
        with self.assertRaises(ValueError):
            RetrievalRequest(queries.astype(np.int16))

    def test_coordinator_owns_only_the_lifecycle(self):
        backend = FakeBackend()
        batches = [Batch(t, 'd', np.arange(t * 3, t * 3 + 3), np.arange(3, dtype=np.uint32), np.zeros((3, 1), np.float32))
                   for t in range(4)]

        class Source(list):
            pass

        result = Coordinator(Source(batches), Model(), retrieval=backend).run()
        self.assertEqual(backend.calls, ['open', 'close'])                # never queried without a monitor
        self.assertEqual(result['retrieval'], {'name': 'fake', 'contract_version': 'test'})
        self.assertTrue(result['components']['retrieval'])


if __name__ == '__main__':
    unittest.main()
