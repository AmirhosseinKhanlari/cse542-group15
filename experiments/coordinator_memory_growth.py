"""Diagnose per-batch memory growth of the B0 coordinator loop over a long replay (repeated passes, one process).

Replays a workload's STREAM `--passes` times through the coordinator (frozen forest, no sink; events to a file),
records RssAnon / VmRSS after each pass and, with `--trace`, the tracemalloc allocation sites that grew between the
second and the last pass. Distinguishes a linear leak (growth per pass constant) from allocator warm-up (growth that
stops). Diagnostic only: the repeated passes reuse the same rows, so nothing here is a workload-scale measurement.

    python -m experiments.coordinator_memory_growth --workload W --model MODEL_DIR --out REPORT.json --passes 25 [--trace]
"""
import argparse
import json
import tempfile
import tracemalloc
from pathlib import Path

from pipeline.bench.measure import linux_rss
from pipeline.kernel import frozen
from pipeline.kernel.adapters import FrozenForest, WorkloadSource
from pipeline.kernel.coordinator import Coordinator
from pipeline.workload.ingest import open_stream
from pipeline.workload.reader import Workload


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workload', required=True), p.add_argument('--model', required=True)
    p.add_argument('--out', required=True), p.add_argument('--passes', type=int, default=25)
    p.add_argument('--trace', action='store_true')
    a = p.parse_args()
    w = Workload(a.workload)
    forest, record = frozen._load_model(a.model, w)
    columns = w.feature_columns(record['settings']['feature_set'])
    model = FrozenForest(forest, record, columns)
    rows, tmp = [], Path(tempfile.mkdtemp())
    snapshots = {}
    if a.trace:
        tracemalloc.start(8)
    batches = 0
    for k in range(a.passes):
        result = Coordinator(WorkloadSource(open_stream(w, columns)), model, events=tmp / f'events-{k}.jsonl',
                             retain_events=False, batch_memory=True).run()
        (tmp / f'events-{k}.jsonl').unlink()
        batches += result['batches']
        rows.append({'pass': k, 'batches_so_far': batches, **linux_rss(),
                     'traced_bytes': tracemalloc.get_traced_memory()[0] if a.trace else None})
        if a.trace and k in (1, a.passes - 1):
            snapshots[k] = tracemalloc.take_snapshot()
    report = {'passes': rows, 'batches_per_pass': result['batches']}
    if a.trace:
        diff = snapshots[a.passes - 1].compare_to(snapshots[1], 'traceback')
        report['top_growth'] = [{'size_diff': s.size_diff, 'count_diff': s.count_diff,
                                 'trace': [f'{f.filename}:{f.lineno}' for f in s.traceback][-4:]} for s in diff[:12]]
    anon = [r.get('RssAnon', r['VmRSS']) for r in rows]
    per_pass = [b - a_ for a_, b in zip(anon, anon[1:])]
    report['summary'] = {'anon_first_pass': anon[0], 'anon_last_pass': anon[-1],
                         'growth_per_pass_first_5': per_pass[:5], 'growth_per_pass_last_5': per_pass[-5:],
                         'growth_per_batch_after_pass_5': (anon[-1] - anon[min(5, len(anon) - 1)]) /
                         max(1, rows[-1]['batches_so_far'] - rows[min(5, len(rows) - 1)]['batches_so_far'])}
    Path(a.out).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report['summary'], indent=1))
    for g in report.get('top_growth', [])[:8]:
        print(g['size_diff'], g['count_diff'], g['trace'][-1])


if __name__ == '__main__':
    main()
