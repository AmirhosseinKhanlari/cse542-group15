"""Interchangeability of the two retrieval adapter modules (integration check, no new algorithm).

`pipeline/kernel/retrieval_backends.py` (pipeline workstream: `exact_scan`, `faiss`) and
`pipeline/kernel/retrieval_native.py` (retrieval workstream: the five `mantis_bench` backends over the CLI transport)
must answer the same requests identically: same distance semantics (missing `-1` skipped, an out-of-vocabulary bin is a
mismatch), same tie-inclusive cutoffs and votes, same d1, and cells equal to the oracle through each query's cutoff.

Known, intentional difference (pinned here so it cannot drift silently): a query with **no valid feature** is at
distance 0 from every row for `exact_scan`/`faiss` (the oracle's rule), while the native adapter refuses it by default
(`all_missing='reject'`) or answers d1 = -1 with `all_missing='empty'` (the Rust convention).

The native half needs `MANTIS_BENCH` (a `mantis_bench` built from this commit's `rust/flow_index`); FAISS needs
`faiss-cpu`. Missing pieces are skipped, never substituted."""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.cesnet_tls22_knn_bench import distance_histogram
from pipeline.kernel import retrieval_backends as rb
from pipeline.kernel.retrieval import RetrievalRequest, verify_against_oracle

BENCH = os.environ.get('MANTIS_BENCH')
HAS_FAISS = importlib.util.find_spec('faiss') is not None
CONFIGS = ((1, None), (3, None), (10, None), (5, 2), (300, None), (1, 0))   # r in [0, F]: the shared domain


def fixture(seed, rows=3_000, features=13):
    rng = np.random.default_rng(seed)
    counts = rng.integers(2, 9, size=features)
    ref = np.stack([rng.integers(0, c, size=rows) for c in counts], axis=1).astype(np.int8)
    ref[rows // 2:] = ref[:rows - rows // 2]                          # half duplicates: heavy distance ties
    q = np.stack([rng.integers(0, c, size=48) for c in counts], axis=1).astype(np.int8)
    q[rng.random(q.shape) < 0.2] = -1                                 # missing
    oov = rng.random(q.shape) < 0.1
    q[oov] = (counts[None, :].repeat(len(q), 0)[oov] + 1).astype(np.int8)   # out of vocabulary
    q[1] = ref[3]                                                     # exact duplicate of a reference row
    q[2] = ref[rows - 1]
    valid = (q >= 0).any(axis=1)
    q[~valid, 0] = 0                                                  # every query keeps >= 1 valid feature
    return ref, counts, q


@unittest.skipUnless(BENCH, 'set MANTIS_BENCH to a mantis_bench built from this commit')
class InterchangeTests(unittest.TestCase):
    def setUp(self):
        from pipeline.kernel.retrieval_native import sha256_file
        self.tmp = Path(tempfile.mkdtemp(prefix='interchange-'))
        self.binaries = {'mantis_bench': (BENCH, sha256_file(BENCH))}

    def native(self, name, ref, counts, tag, **kw):
        from pipeline.kernel.retrieval_native import RustRetrieval
        d = self.tmp / tag
        d.mkdir()
        np.save(d / 'reference.npy', ref)
        np.save(d / 'counts.npy', np.asarray(counts, np.int64))
        return RustRetrieval(name, 'cli', self.binaries, d / 'reference.npy', d / 'counts.npy', d / 'work', **kw)

    def pipeline_backends(self, ref, counts):
        out = [rb.make('exact_scan', ref, counts)]
        if HAS_FAISS:
            out += [rb.make('faiss', ref, counts, encoding=e, strategy=s)
                    for e, s in (('binary', 'knn-range'), ('binary', 'range'), ('flat-ip', 'knn-range'))]
        return out

    def test_native_and_pipeline_backends_answer_identically(self):
        from pipeline.kernel.retrieval_native import BACKENDS
        for seed in range(3):
            ref, counts, q = fixture(seed)
            oracle = distance_histogram(ref, q)
            want = ('d1', 'cells', 'votes')
            answers = {}
            for backend in self.pipeline_backends(ref, counts):
                backend.open()
                result = backend.query(RetrievalRequest(q, CONFIGS, want))
                backend.close()
                verify_against_oracle(result, oracle, list(CONFIGS))
                answers[f"{backend.name}:{backend.options}"] = result
            for name in BACKENDS:
                backend = self.native(name, ref, counts, f'{name}-{seed}')
                backend.open()
                result = backend.query(RetrievalRequest(q, CONFIGS, want))
                backend.close()
                verify_against_oracle(result, oracle, list(CONFIGS))
                answers[name] = result
            reference_name, first = next(iter(answers.items()))
            for name, result in answers.items():
                with self.subTest(seed=seed, backend=name, against=reference_name):
                    np.testing.assert_array_equal(np.asarray(result.d1), np.asarray(first.d1))
                    np.testing.assert_array_equal(np.asarray(result.votes).sum(axis=2),
                                                  np.asarray(first.votes).sum(axis=2))
            if not HAS_FAISS:
                self.skipTest('faiss-cpu not installed: native compared with exact_scan only')

    def test_no_valid_feature_queries_are_the_documented_difference(self):
        ref, counts, q = fixture(11)
        q = q.copy()
        q[0] = -1
        scan = rb.make('exact_scan', ref, counts)
        scan.open()
        self.assertEqual(scan.query(RetrievalRequest(q, ((1, None),), ('d1',))).d1[0], 0)   # oracle rule
        from pipeline.kernel.retrieval_native import BackendError
        strict = self.native('mantis_plain', ref, counts, 'strict')
        strict.open()
        with self.assertRaises(BackendError):                                               # fail closed
            strict.query(RetrievalRequest(q, ((1, None),), ('d1',)))
        loose = self.native('mantis_plain', ref, counts, 'loose', all_missing='empty')
        loose.open()
        self.assertEqual(loose.query(RetrievalRequest(q, ((1, None),), ('d1',))).d1[0], -1)  # Rust convention


if __name__ == '__main__':
    unittest.main()
