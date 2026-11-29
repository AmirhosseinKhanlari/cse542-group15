"""Diagnostic: does memory grow with the number of deployed updates (a leak), or plateau (allocator retention)?

Repeats the M4 refit-and-deploy cycle (`RefitUpdater` with a no-gate configuration, on the base TRAIN data plus a
growing slice of the STREAM's planned labels) `--cycles` times in one process, without the replay, and records
after each cycle: Linux RssAnon / VmRSS, `tracemalloc` current and peak (Python and NumPy allocations), and the
number of live `MulticlassForest` objects. A flat tracemalloc with growing RssAnon means the C allocator keeps freed
memory (fragmentation), not that objects are retained. Writes one JSON report; changes nothing.

    python -m experiments.retraining_memory_growth --workload W --model M --cycles 12 --out X.json
"""
import argparse
import gc
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np

from pipeline.bench.measure import linux_rss
from pipeline.kernel import adapt, training
from pipeline.kernel.contracts import Release, UpdateContext
from pipeline.kernel.labels import HistoricalReference, LabelStore
from pipeline.kernel.model import MulticlassForest
from pipeline.workload.ingest import open_stream
from pipeline.workload.reader import LabelOracle, Workload


def live_forests():
    return sum(isinstance(o, MulticlassForest) for o in gc.get_objects())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workload', required=True), p.add_argument('--model', required=True)
    p.add_argument('--cycles', type=int, default=12), p.add_argument('--out', required=True)
    p.add_argument('--tracemalloc', action='store_true')
    a = p.parse_args()
    w = Workload(a.workload, verify=False)
    forest, record = training.load(a.model, w)
    columns = w.feature_columns(record['settings']['feature_set'])
    model = adapt.RetrainableForest(forest, record, columns)
    oracle = LabelOracle(w, record['settings']['task'])
    X_stream = np.concatenate([b.X for b in open_stream(w, columns)])
    delay = w.spec['labels']['delay_batches']
    store = LabelStore(delay)
    history = HistoricalReference.from_workload(w, columns, record['settings']['task'],
                                                base_rows=record['settings']['train_rows'])
    updater = adapt.RefitUpdater(model_record=record, classes=w.label_space(record['settings']['task']),
                                 columns=columns, cfg={'kind': 'full_refit'}, withhold_validation=False,
                                 criteria=None, publish_dir=None, delay=delay)
    if a.tracemalloc:
        tracemalloc.start()
    batches = len(w.schedule)
    step = max(1, (batches - delay - 1) // a.cycles)
    rows, t = [], delay
    report = {'workload': w.workload_id, 'model_sha256': record['sha256'], 'cycles': [],
              'start': {**linux_rss(), 'live_forests': live_forests()}}
    for cycle in range(a.cycles):
        for tt in range(t, min(t + step, batches - 1)):
            positions, uid, y = oracle.release(tt)
            store.admit(Release(tt, tt - delay, positions, uid, y), X_stream[positions] if len(positions) else None)
        t = min(t + step, batches - 1)
        started = time.perf_counter()
        info = updater.update(UpdateContext(t, store, history, model))
        store.mark_consumed()
        gc.collect()
        entry = {'cycle': cycle, 'after_batch': t, 'released_labels': store.rows_total, 'seconds': time.perf_counter() - started,
                 'action': info['action'], 'live_forests': live_forests(), **linux_rss(),
                 'update_peak_rss': info['memory']['sampled_peak_rss_bytes'],
                 'update_peak_anon': info['memory']['sampled_peak_anon_bytes']}
        if a.tracemalloc:
            current, peak = tracemalloc.get_traced_memory()
            entry.update(tracemalloc_current=current, tracemalloc_peak=peak)
            tracemalloc.reset_peak()
        report['cycles'].append(entry)
        print(json.dumps({k: (v / 2**20 if isinstance(v, int) and v > 2**20 else v) for k, v in entry.items()}))
    Path(a.out).write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
