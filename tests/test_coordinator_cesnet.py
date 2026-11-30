"""B0 and B0L on the shared coordinator (CESNET workload fixture): equivalence with the M1 semantics (a direct
per-batch reference loop), label isolation, B0L = B0 predictions, label-store accounting."""
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.kernel import frozen
from pipeline.kernel.coordinator import Coordinator
from pipeline.kernel.contracts import ContractError
from pipeline.workload import generate
from pipeline.workload.ingest import open_stream
from pipeline.workload.reader import Workload
from pipeline.workload.source import HDF5DaySource
from tests.test_workload_generator import small_spec, write_fixture

MODEL = {'task': 'CATEGORY', 'feature_set': 'B', 'train_rows': None, 'seed': 42, 'n_estimators': 3, 'n_jobs': 1,
         'params': {'max_leaf_nodes': 32}, 'max_model_bytes': None, 'artifact': None, 'artifact_sha256': None}
RUN = {'warmup_batches': 2, 'max_batches': None, 'ingestion': {'strategy': 'materialized_stream'}}


@unittest.skipUnless(importlib.util.find_spec('tables'), 'PyTables not installed')
class CoordinatorB0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        write_fixture(cls.tmp / 'x.h5')
        with HDF5DaySource(cls.tmp / 'x.h5') as src:
            generate.build(small_spec(), src, cls.tmp / 'w')
        cls.model = frozen.train(cls.tmp / 'w', MODEL, cls.tmp / 'artifacts')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def run_online(self, name, **kw):
        out = self.tmp / name
        out.mkdir()
        return out, frozen.online(self.tmp / 'w', self.model['path'], out, RUN, **kw)

    def test_b0_equals_a_direct_reference_loop(self):
        out, record = self.run_online('b0')
        w = Workload(self.tmp / 'w')
        forest, _ = frozen._load_model(self.model['path'], w)
        columns = w.feature_columns('B')
        expected = np.concatenate([forest.predict_global(pd.DataFrame(b.X, columns=columns))[0]
                                   for b in open_stream(w, columns)])
        np.testing.assert_array_equal(np.load(out / 'predictions.npy'), expected)
        events = [json.loads(line) for line in (out / 'events.jsonl').read_text().splitlines()]
        self.assertEqual([e['t'] for e in events], list(range(len(w.schedule))))
        self.assertEqual([e['phase'] for e in events], ['P6_warmup'] * 2 + ['P7_online'] * (len(events) - 2))
        self.assertEqual({e['model_version'] for e in events}, {0})
        self.assertEqual(record['coordinator']['components'],
                         {'sink': True, 'labels': False, 'monitor': False, 'policy': False, 'updater': False,
                          'retrieval': False, 'history': False})
        self.assertIsNone(record['coordinator']['label_store'])
        self.assertEqual(len(record['coordinator']['model_versions']), 1)

    def test_b0_never_opens_labels(self):
        copy = self.tmp / 'no_labels'
        shutil.copytree(self.tmp / 'w', copy)
        shutil.rmtree(copy / 'labels')
        out = self.tmp / 'b0_no_labels'
        out.mkdir()
        original = frozen.Workload
        try:
            frozen.Workload = lambda path, verify=True: original(path, verify=False)
            frozen.online(copy, self.model['path'], out, RUN)
        finally:
            frozen.Workload = original
        np.testing.assert_array_equal(np.load(out / 'predictions.npy'),
                                      np.load(self.run_online('b0_ref')[0] / 'predictions.npy'))

    def test_b0l_releases_labels_without_changing_predictions(self):
        out0, r0 = self.run_online('b0_for_l')
        for backend in ('memory', 'disk'):
            with self.subTest(backend=backend):
                out1, r1 = self.run_online(f'b0l_{backend}', components={'labels': True},
                                           labels_cfg={'backend': backend, 'chunk_rows': 16, 'validation_fraction': 0.3})
                self.assertEqual(r1['trace']['prediction_digest'], r0['trace']['prediction_digest'])
                np.testing.assert_array_equal(np.load(out1 / 'predictions.npy'), np.load(out0 / 'predictions.npy'))
                store = r1['coordinator']['label_store']
                w = Workload(self.tmp / 'w')
                plan_batch = np.load(self.tmp / 'w' / 'stream' / 'label_plan_batch.npy')
                delay = w.spec['labels']['delay_batches']
                self.assertEqual(store['rows'], int((plan_batch < len(w.schedule) - delay).sum()))
                self.assertLessEqual(store['pending_max_batches'], delay + 1)
                self.assertGreater(store['validation_rows'], 0)
                self.assertLess(store['validation_rows'], store['rows'])
                if backend == 'disk':
                    self.assertGreater(store['disk_bytes'], 0)
                    self.assertFalse((out1 / 'label_store').exists())     # derived; removed after its size is recorded

    def test_unretained_events_equal_retained_events(self):
        w = Workload(self.tmp / 'w')
        forest, record = frozen._load_model(self.model['path'], w)
        from pipeline.kernel.adapters import FrozenForest, WorkloadSource
        traces = []
        for retain in (True, False):
            path = self.tmp / f'events_{retain}.jsonl'
            result = Coordinator(WorkloadSource(open_stream(w, w.feature_columns('B'))),
                                 FrozenForest(forest, record, w.feature_columns('B')), events=path,
                                 retain_events=retain).run()
            lines = [json.loads(l) for l in path.read_text().splitlines()]
            for e in lines:
                e.pop('seconds'), e.pop('batch_seconds'), e.pop('start_s', None), e.pop('end_s', None)
            traces.append((lines, result['prediction_digest']))
            self.assertEqual(result['events'] is None, not retain)
            self.assertEqual(len(result['batch_seconds']), len(w.schedule))
        self.assertEqual(traces[0], traces[1])
        with self.assertRaises(ContractError):
            Coordinator([], object(), retain_events=False)

    def test_invalid_component_combinations(self):
        with self.assertRaises(ContractError):
            Coordinator([], object(), policy=object())
        with self.assertRaises(ContractError):
            Coordinator([], object(), updater=object(), policy=object())


if __name__ == '__main__':
    unittest.main()
