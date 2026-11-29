"""Retrieval backends behind the M2 contract (pipeline/kernel/retrieval_backends.py) and arm Rk: exactness against the
independent oracle (missing / OOV values, no-valid-feature queries, boundary ties), backend swaps through configuration
alone, and unchanged surrounding pipeline (predictions, PSI, alarms)."""
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.cesnet_tls22_knn_bench import distance_histogram, oracle_votes
from pipeline.kernel import retrieval_backends as rb
from pipeline.kernel.retrieval import RetrievalRequest, RetrievalUnavailable, verify_against_oracle

HAS_FAISS = importlib.util.find_spec('faiss') is not None


def fixture(seed=0, rows=257, features=13, classes=1):
    rng = np.random.default_rng(seed)
    counts = rng.integers(2, 6, size=features)
    ref = np.stack([rng.integers(0, c, size=rows) for c in counts], axis=1).astype(np.int8)
    ref[rows // 2:] = ref[:rows - rows // 2]                       # half duplicates: massive distance ties
    q = np.stack([rng.integers(0, c, size=40) for c in counts], axis=1).astype(np.int8)
    q[rng.random(q.shape) < 0.2] = -1                              # missing
    oov = rng.random(q.shape) < 0.1
    q[oov] = (counts[None, :].repeat(len(q), 0)[oov] + 1).astype(np.int8)   # out of vocabulary: never matches
    q[0] = -1                                                      # no valid feature
    q[1] = ref[3]                                                  # exact duplicate of a reference row
    labels = rng.integers(0, classes, size=rows)
    return ref, counts, q, labels


CONFIGS = ((1, None), (3, None), (10, None), (5, 2), (300, None), (1, 0), (2, -1))


class AdapterExactnessTests(unittest.TestCase):
    def backends(self, ref, counts, labels=None, classes=None):
        out = [rb.make('exact_scan', ref, counts, labels, classes)]
        if HAS_FAISS:
            out += [rb.make('faiss', ref, counts, labels, classes, encoding=e, strategy=s)
                    for e, s in (('binary', 'knn-range'), ('binary', 'range'), ('flat-ip', 'knn-range'))]
        return out

    def test_neutral_class_equals_the_oracle(self):
        for seed in range(4):
            ref, counts, q, _ = fixture(seed)
            oracle = distance_histogram(ref, q)
            for backend in self.backends(ref, counts):
                with self.subTest(seed=seed, backend=backend.name, options=backend.options):
                    backend.open()
                    result = backend.query(RetrievalRequest(q, CONFIGS, ('d1', 'cells', 'votes')))
                    verify_against_oracle(result, oracle, list(CONFIGS))
                    self.assertEqual(result.d1[0], 0)                   # no valid feature: distance 0 to every row
                    self.assertEqual(result.d1[1], 0)                   # exact duplicate
                    backend.close()

    def test_per_class_votes_equal_the_oracle_per_class(self):
        ref, counts, q, labels = fixture(7, classes=4)
        for backend in self.backends(ref, counts, labels, classes=4):
            backend.open()
            votes = backend.query(RetrievalRequest(q, CONFIGS, ('votes',))).votes
            for c in range(4):
                oracle = distance_histogram(ref[labels == c], q)
                total = distance_histogram(ref, q)
                for i, (k, r) in enumerate(CONFIGS):
                    r = ref.shape[1] if r is None else r
                    # per-class counts at the shared cutoff: rows of class c with distance <= cutoff(total)
                    from experiments.cesnet_tls22_knn_bench import cutoffs
                    if r < 0:
                        expected = np.zeros(len(q), np.int64)
                    else:
                        t = cutoffs(total, k, r)
                        expected = np.array([oracle[j, :t[j] + 1].sum() for j in range(len(q))])
                    np.testing.assert_array_equal(votes[i, :, c], expected, err_msg=f'{backend.name} class {c} {k, r}')

    def test_exactness_gate_runs_at_open_and_fails_closed(self):
        ref, counts, q, _ = fixture(3)
        backend = rb.make('exact_scan', ref, counts, exactness_queries=q)
        backend.open()
        self.assertTrue(backend.describe()['exactness_check']['passed'])

        class Broken(rb.ExactScanBackend):
            def _cells(self, queries, configs):
                cells, timing = super()._cells(queries, configs)
                cells[:, 0, 0] += 1
                return cells, timing
        with self.assertRaises(AssertionError):
            Broken(ref, counts, exactness_queries=q).open()

    def test_external_backends_are_refused_by_name(self):
        ref, counts, _, _ = fixture(0)
        for name in ('ck', 'ck_stream', 'packed', 'mantis_plain', 'mantis_rrr'):
            with self.assertRaises(RetrievalUnavailable) as caught:
                rb.make(name, ref, counts)
            self.assertIn('retrieval workstream', str(caught.exception))
        with self.assertRaises(RetrievalUnavailable):
            rb.make('hnsw', ref, counts)                            # no approximate index is offered


@unittest.skipUnless(importlib.util.find_spec('tables') and HAS_FAISS, 'PyTables and faiss-cpu needed')
class RkPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pipeline.kernel import frozen, monitor
        from pipeline.workload import generate
        from pipeline.workload.source import HDF5DaySource
        from tests.test_coordinator_cesnet import MODEL
        from tests.test_retraining import DRIFT
        from tests.test_workload_generator import small_spec, write_fixture
        cls.tmp = Path(tempfile.mkdtemp())
        write_fixture(cls.tmp / 'x.h5')
        with HDF5DaySource(cls.tmp / 'x.h5') as src:
            generate.build(small_spec(), src, cls.tmp / 'w')
        from pipeline.workload.reader import Workload
        cls.w = Workload(cls.tmp / 'w')
        cls.model = frozen.train(cls.tmp / 'w', MODEL, cls.tmp / 'artifacts')
        forest, record = frozen._load_model(cls.model['path'], cls.w)
        cls.cal = monitor.calibrate(cls.w, forest, record, DRIFT, cls.tmp / 'artifacts')
        cls.drift = DRIFT

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def online(self, name, components, retrieval=None, aggregation=None):
        from pipeline.kernel import frozen
        from tests.test_coordinator_cesnet import RUN
        out = self.tmp / name
        out.mkdir()
        return out, frozen.online(self.tmp / 'w', self.model['path'], out, RUN, components=components,
                                  monitor_dir=self.cal['path'], drift_cfg=self.drift, retrieval_cfg=retrieval,
                                  aggregation_cfg=aggregation)

    def test_backend_swap_changes_nothing_else(self):
        rk = {'drift': {'enabled': True, 'mode': 'passive', 'knn': 'record'},
              'retrieval': {'enabled': True, 'role': 'monitor'}}
        b1_dir, b1 = self.online('b1', {'drift': {'enabled': True, 'mode': 'passive'}})
        runs = {}
        for name, cfg in (('faiss', {'backend': 'faiss', 'configs': [[1, None], [10, None]], 'exactness_queries': 32,
                                     'faiss': {'encoding': 'binary', 'strategy': 'knn-range', 'threads': 1}}),
                          ('flatip', {'backend': 'faiss', 'configs': [[1, None], [10, None]], 'exactness_queries': 32,
                                      'faiss': {'encoding': 'flat-ip', 'strategy': 'range', 'threads': 1}}),
                          ('scan', {'backend': 'exact_scan', 'configs': [[1, None], [10, None]],
                                    'exactness_queries': 32})):
            runs[name] = self.online(f'rk-{name}', rk, retrieval=cfg)
        reference = runs['scan'][0]
        events = lambda d: [json.loads(x) for x in (d / 'events.jsonl').read_text().splitlines()]
        for name, (out, record) in runs.items():
            self.assertEqual((out / 'familiarity_d1.npy').read_bytes(), (reference / 'familiarity_d1.npy').read_bytes(),
                             name)
            strip = lambda e: {k: v for k, v in e['signals'].items() if k != 'knn_seconds'}
            self.assertEqual([strip(e) for e in events(out)], [strip(e) for e in events(reference)], name)
            # unrelated components unchanged: predictions, PSI, drift events and alarms equal B1
            self.assertEqual(record['trace']['prediction_digest'], b1['trace']['prediction_digest'])
            self.assertEqual((out / 'psi.npy').read_bytes(), (b1_dir / 'psi.npy').read_bytes())
            self.assertEqual((out / 'drift_events.jsonl').read_bytes(), (b1_dir / 'drift_events.jsonl').read_bytes())
            self.assertEqual([e['signals']['alarm'] for e in events(out)], [e['signals']['alarm'] for e in events(b1_dir)])
            self.assertTrue(record['retrieval']['backend']['exactness_check']['passed'])
            self.assertFalse(record['retrieval']['familiarity']['in_alarm_rule'])
        d1 = np.load(runs['faiss'][0] / 'familiarity_d1.npy')
        self.assertTrue((d1 >= 0).all())
        self.assertGreater(runs['faiss'][1]['retrieval']['backend']['persistent_bytes'], 0)

    def test_retrieval_composes_with_mergeable_aggregation(self):
        rk = {'drift': {'enabled': True, 'mode': 'passive', 'knn': 'record'},
              'retrieval': {'enabled': True, 'role': 'monitor'}}
        cfg = {'backend': 'faiss', 'configs': [[1, None]], 'exactness_queries': 16, 'faiss': {'threads': 1}}
        seq_dir, _ = self.online('rk-seq', rk, retrieval=cfg)
        par_dir, par = self.online('rk-par', rk, retrieval=cfg,
                                   aggregation={'mode': 'mergeable', 'executor': 'inline', 'workers': 1,
                                                'source': 'memory', 'partitions': 3})
        self.assertEqual((seq_dir / 'psi.npy').read_bytes(), (par_dir / 'psi.npy').read_bytes())
        self.assertEqual((seq_dir / 'familiarity_d1.npy').read_bytes(), (par_dir / 'familiarity_d1.npy').read_bytes())
        self.assertEqual(par['drift']['aggregation']['mode'], 'mergeable')


class RetrievalRegistryTests(unittest.TestCase):
    def test_backend_is_configuration_and_external_backends_are_refused(self):
        from pipeline.bench.registry import ConfigError, registry, resolve
        reg = registry()
        base = {'family': 'retrieval_backend', 'workload': {'path': '/x'}}
        faiss = resolve({**base, 'arm': 'Rk'}, reg, {})
        scan = resolve({**base, 'arm': 'Rk', 'retrieval': {'backend': 'exact_scan'}}, reg, {})
        self.assertTrue(faiss['disposition']['runnable'] and scan['disposition']['runnable'])
        self.assertNotEqual(faiss['cell_id'], scan['cell_id'])
        diff = {k for k in faiss if faiss[k] != scan[k]} - {'cell_id', 'config_sha256'}
        self.assertEqual(diff, {'retrieval'})                     # only the backend setting differs
        for name in ('ck', 'ck_stream', 'packed', 'mantis_plain', 'mantis_rrr'):
            cell = resolve({**base, 'arm': 'Rk', 'retrieval': {'backend': name}}, reg, {})
            self.assertFalse(cell['disposition']['runnable'])
            self.assertTrue(any('retrieval workstream' in r for r in cell['disposition']['reasons']))
        with self.assertRaises(ConfigError):
            resolve({**base, 'arm': 'Rk', 'retrieval': {'backend': 'hnsw'}}, reg, {})
        # retrieval settings never change cells without retrieval
        b1 = resolve({'family': 'component_ablation', 'arm': 'B1', 'workload': {'path': '/x'}}, reg, {})
        b1b = resolve({'family': 'component_ablation', 'arm': 'B1', 'workload': {'path': '/x'},
                       'retrieval': {'backend': 'exact_scan'}}, reg, {})
        self.assertEqual(b1['cell_id'], b1b['cell_id'])
        b1k = resolve({'family': 'retrieval_integration', 'arm': 'B1k', 'workload': {'path': '/x'}}, reg, {})
        self.assertFalse(b1k['disposition']['runnable'])          # kNN in the alarm rule stays conditional


if __name__ == '__main__':
    unittest.main()
