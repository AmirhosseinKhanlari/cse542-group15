"""Check that coordinator runs reproduce a reference run bitwise (M2: B0 / B0L on the coordinator versus M1).

Compares, for every run directory given, the prediction, max-probability and row-ID files byte for byte and the
per-batch event trace (batch, day, rows, measurement phase, per-batch prediction digest) with the reference run.
For B0L runs it also requires equal label-store digests across backends.

    python -m experiments.m2_equivalence_check --reference results/bench/b0-ingestion-100k/B0-6b1a0fc5e5e4 \
        --runs results/bench/m2-b0-100k results/bench/m2-b0l-100k --out REPORT.json
"""
import argparse
import hashlib
import json
from pathlib import Path

FILES = ('predictions.npy', 'max_probability.npy', 'row_uid.npy')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trace(run):
    out = []
    for line in (Path(run) / 'events.jsonl').read_text().splitlines():
        e = json.loads(line)
        out.append([e['t'], e.get('segment', e.get('day')), e['rows'], e['phase'], e['prediction_sha256']])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--reference', required=True), p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    ref = Path(a.reference)
    ref_files, ref_trace = {f: sha(ref / f) for f in FILES}, trace(ref)
    runs, store_digests = [], {}
    for root in a.runs:
        for cell in sorted(Path(root).iterdir()):
            if not (cell / 'run.json').exists():
                continue
            record = json.loads((cell / 'run.json').read_text())
            store = record['memory'].get('label_store')
            entry = {'run': str(cell), 'arm': record['cell']['arm'], 'axes': record['cell']['axes'],
                     'verified': record['status']['verified'],
                     'files_equal': all(sha(cell / f) == ref_files[f] for f in FILES),
                     'event_trace_equal': trace(cell) == ref_trace,
                     'prediction_digest': record['correctness']['trace']['prediction_digest']}
            if isinstance(store, dict) and 'digests' in store:
                entry['label_store'] = {k: store[k] for k in ('backend', 'rows', 'validation_rows', 'segments',
                                                              'disk_bytes', 'peak_memory_bytes', 'digests')}
                store_digests.setdefault(json.dumps(store['digests'], sort_keys=True), []).append(store['backend'])
            runs.append(entry)
    report = {'reference': str(ref), 'reference_files_sha256': ref_files, 'runs': runs,
              'all_equal': all(r['files_equal'] and r['event_trace_equal'] and r['verified'] for r in runs),
              'label_store_digest_groups': store_digests,
              'label_store_backends_equal': len(store_digests) <= 1}
    Path(a.out).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('all_equal', 'label_store_backends_equal')} | {'runs': len(runs)}))
    return 0 if report['all_equal'] and report['label_store_backends_equal'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
