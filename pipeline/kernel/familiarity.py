"""Passive kNN familiarity recording (arm Rk): the configured retrieval backend answers, per batch, the nearest
historical distance d1 (and tie-inclusive votes) of every flow; the values are recorded, never used for alarms.

Why passive: the familiarity batch rule has not passed its pre-registered calibration (`retrieval_calibration`,
configs/bench/preregistration.yaml), so the alarm rule stays exactly B1's PSI + uncertainty rule. Retrieval-triggered
retraining (B5) and the kNN alarm signal (B1k) stay blocked. Because every backend is exact, swapping backends must
reproduce the d1 file and the whole event trace byte for byte (checked by tests and by the retrieval_backend family).

The recorder wraps the configured drift monitor (sequential, mergeable, Spark or adaptive) without changing it: the
wrapped monitor's signals are returned with familiarity fields added (`knn_*`), and alarms are the wrapped monitor's.
"""
import time
from array import array

import numpy as np
import pandas as pd

from drift_detection import drift_psi
from pipeline.kernel.retrieval import RetrievalRequest


class FamiliarityRecorder:
    def __init__(self, inner, edges, names, configs, d1_file=None, rows=0):
        self.inner, self.names = inner, list(names)
        self.edges = {n: {'edges': list(edges[n])} for n in self.names}
        self.configs = tuple((int(k), None if r is None else int(r)) for k, r in configs)
        self.d1 = (np.lib.format.open_memmap(d1_file, mode='w+', dtype=np.int16, shape=(rows,))
                   if d1_file is not None else None)
        self.series = {k: array('d') for k in ('encode', 'query', 'kernel', 'convert', 'extract')}
        self.retrieval = None

    # the coordinator's monitor contract, delegated
    def start(self, model):
        self.inner.start(model)

    def model_changed(self, model):
        self.inner.model_changed(model)

    def __getattr__(self, name):                     # alarms, alarm_count, psi, recalibrations, engine, ...
        return getattr(self.inner, name)

    def observe(self, batch, output, context):
        signals = self.inner.observe(batch, output, context)
        backend = getattr(context, 'retrieval', None)
        if backend is None:
            raise RuntimeError('familiarity recording needs the coordinator retrieval slot')
        t0 = time.perf_counter()
        bins = drift_psi.bin_indices(self.edges, pd.DataFrame(batch.X, columns=self.names)).astype(np.int8)
        t1 = time.perf_counter()
        result = backend.query(RetrievalRequest(bins, self.configs, ('d1', 'votes')))
        t2 = time.perf_counter()
        d1 = np.asarray(result.d1)
        if self.d1 is not None and len(batch.rows):
            self.d1[int(batch.rows[0]):int(batch.rows[-1]) + 1] = d1
        for key, value in (('encode', t1 - t0), ('query', t2 - t1), ('kernel', result.meta.get('kernel', 0.0)),
                           ('convert', result.meta.get('convert', 0.0)), ('extract', result.meta.get('extract', 0.0))):
            self.series[key].append(value)
        valid = d1[d1 >= 0]
        signals = dict(signals or {})
        signals.update(knn_d1_mean=float(valid.mean()) if len(valid) else None,
                       knn_d1_p50=float(np.median(valid)) if len(valid) else None,
                       knn_d1_p90=float(np.percentile(valid, 90)) if len(valid) else None,
                       knn_d1_max=int(valid.max()) if len(valid) else None,
                       knn_votes=[int(v) for v in np.asarray(result.votes).sum(axis=(1, 2))],
                       knn_seconds=t2 - t0, knn_in_alarm_rule=False)
        return signals

    def close(self):
        self.inner.close()
        if self.d1 is not None:
            self.d1.flush()

    def describe(self, steady_from=0):
        def stat(name):
            a = np.asarray(self.series[name][steady_from:])
            return {'mean': float(a.mean()), 'p50': float(np.median(a)), 'p95': float(np.percentile(a, 95)),
                    'total': float(a.sum())} if len(a) else None
        return {'configs': [list(c) for c in self.configs], 'in_alarm_rule': False,
                'reason': 'familiarity calibration (retrieval_calibration) not passed: recorded only',
                'per_batch_seconds': {k: stat(k) for k in self.series},
                'definitions': {'encode': 'bin the batch with the schema edges (int8, -1 missing)',
                                'query': 'backend.query end to end (adapter + backend)',
                                'kernel': 'backend search kernels (FAISS search + range_search; oracle scan)',
                                'convert': 'backend input conversion (FAISS one-hot packing)',
                                'extract': 'histogram binning and vote / d1 extraction'}}

    def digest(self):
        return self.inner.digest()
