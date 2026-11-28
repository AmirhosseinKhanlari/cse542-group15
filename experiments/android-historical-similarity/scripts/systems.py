"""Systems measurements for the full 579-capture reference (contribution A): representation sizes (checks
the ~31 MB estimate), index build / query peak RSS per process (macOS `/usr/bin/time -l`), throughput of the
exact per-app maximum query, and the per-component working set.

    python experiments/android-historical-similarity/scripts/systems.py --data .../flows_sorted.parquet \
        --rust-bin .../mantis_bench --phase0 ~/data/android-hsim/phase0_YYYYMMDD/phase0.json \
        --out ~/data/android-hsim/systems_YYYYMMDD [--queries 1000]

Queries are validation-group flows (apps outside the reference); their labels are not read.
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsim import guard  # noqa: E402
from hsim.data import load_group  # noqa: E402
from hsim.folds import key  # noqa: E402
from hsim.reference import Quantizer, build_reference  # noqa: E402
from hsim.similarity import RustBackend  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--groups', default=str(Path(__file__).resolve().parents[3] / 'splits/app_groups_v3.json'))
    ap.add_argument('--rust-bin', required=True)
    ap.add_argument('--phase0', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--queries', type=int, default=1000)
    ap.add_argument('--batch', type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=False)
    guard(0.5)
    rep = {}
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tr, _ = load_group(a.data, a.groups, 'training')
    va, _ = load_group(a.data, a.groups, 'validation')
    n = len(tr)
    rep['python_maxrss_after_loading_training_and_validation_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rep['python_maxrss_at_start_bytes'] = rss0
    t = time.perf_counter()
    quant = Quantizer.fit(tr.X)
    bins = quant.transform(tr.X)
    rep['quantize_seconds'] = time.perf_counter() - t
    F = bins.shape[1]
    counts = quant.counts
    rep['reference'] = {'flows': n, 'apps': len(tr.app_ids), 'features_raw': tr.X.shape[1], 'features_binned': F,
                        'bins_per_feature_max': int(counts.max()), 'tokens': int(counts.sum()),
                        'missing_cells': int((bins < 0).sum())}
    rep['representations_bytes'] = {
        'float32_features': int(tr.X.nbytes),
        'int8_bins_F': int(n * F),
        'int8_bins_padded_64': int(n * 64),          # the ~31 MB estimate: 485,936 x 64 B
        'nibble_packed_4bit': int(n * ((F + 15) // 16) * 8),
        'token_bitmaps_uncompressed_exact_rows': int(counts.sum() * ((n + 63) // 64) * 8),
    }
    # Queries: deterministic validation sample (labels not read).
    order = sorted(range(len(va)), key=lambda r: key('systems', int(va.flow_id[r])))[: a.queries]
    qbins = quant.transform(va.X[np.sort(order)])
    del va
    results = {}
    variants = {'all_rows': None, 'dedup_uncapped': False, 'capped': True}
    for name, capped in variants.items():
        if capped is None:
            # Every training flow, grouped by app (no dedup): the raw historical store.
            order_rows = np.argsort(tr.app, kind='stable')
            from hsim.reference import Reference
            sizes = np.bincount(tr.app, minlength=len(tr.app_ids))
            ref = Reference(np.ascontiguousarray(bins[order_rows]), np.r_[0, np.cumsum(sizes)].astype(np.int64),
                            np.arange(len(tr.app_ids)), tr.app_label, np.ones(len(tr.app_ids), bool), sizes, 0)
        else:
            ref = build_reference(bins, tr.app, tr.app_label, tr.app_ids, capped=capped)
        row = {'rows': ref.n_rows, 'cap': ref.cap, 'eligible_apps': int(ref.eligible.sum()),
               'app_metadata_bytes': int(ref.bounds.nbytes + ref.labels.nbytes + ref.eligible.nbytes + ref.apps.nbytes),
               'app_id_string_bytes': int(sum(len(x.encode()) for x in tr.app_ids))}
        maxima = {}
        for layout, grouping in (('plain', 'tokens'), ('rrr', 'classes')):
            for mode in ('heap', 'mmap'):
                be = RustBackend(a.rust_bin, out / 'work', layout, grouping, mode, a.batch)
                tag = f'{name}.{layout}'
                if mode == 'heap':
                    built = be.build(ref, counts, tag)
                    row[f'{layout}_build'] = {k: built['build'].get(k) for k in ('max_rss_bytes', 'peak_footprint_bytes', 'wall_seconds', 'file_bytes')}
                    row[f'{layout}_build'].update({k: v for k, v in built['build'].items() if k.endswith('bytes') and 'heap' in k})
                guard(0.5)
                mx, valid, m = be.query(built, qbins, f'{tag}.{mode}')
                maxima[(layout, mode)] = mx
                row[f'{layout}_{mode}_query'] = {k: m.get(k) for k in ('index_file_bytes', 'index_heap_bytes', 'groups', 'query_ns', 'queries_per_s',
                                                                        'query_heap_peak_above_load_bytes', 'max_rss_bytes', 'peak_footprint_bytes', 'wall_seconds')}
        first = next(iter(maxima.values()))
        row['all_backends_identical'] = all(np.array_equal(first, v) for v in maxima.values())
        row['scratch_output_bytes_per_query'] = int(2 * (len(ref.bounds) - 1))
        results[name] = row
        print(name, json.dumps(row, default=str)[:400], flush=True)
    rep['variants'] = results
    p0 = json.loads(Path(a.phase0).expanduser().read_text())
    rep['rf_model'] = {'saved_joblib_bytes': p0['saved'].get('model_bytes'),
                       'tree_array_bytes': p0['saved_model']['tree_array_bytes'],
                       'tree_nodes': p0['saved_model']['tree_nodes']}
    rep['predictions_bytes_per_flow'] = 8
    rep['python_maxrss_end_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (out / 'systems.json').write_text(json.dumps(rep, indent=1, default=str))
    for p in (out / 'work').glob('*'):
        p.unlink()
    print(json.dumps(rep['representations_bytes'], indent=1))


if __name__ == '__main__':
    main()
