"""Offline reconstruction of CAL-period kNN familiarity d1 for the pre-registered `analysis_psi_knn` predictor.

The Rk cells record d1 for STREAM flows only. The pre-registered kNN-only predictor needs "the share of flows with d1
above the CAL 0.99 quantile of d1", and that quantile was never recorded. Everything that defines d1 is pinned and
deterministic: the workload (bitwise reproducible from the pinned XS file), REF = TRAIN ranks < REF rows, the schema
binning edges, the feature set and the exact FAISS backend. This script rebuilds the cell's backend with the cell's own
code (`pipeline.kernel.frozen._retrieval`) and queries CAL rows. It thresholds nothing on STREAM.

Validation gate: before any CAL quantile is reported, d1 recomputed for --check-batches STREAM batches spread
evenly over the stream (every day) must
be byte-identical to the cell's recorded `familiarity_d1.npy`. A mismatch aborts.

    python -m experiments.final_cal_d1 --cell CELL_RESULTS_DIR --source ~/data/cesnet-tls22/raw/CESNET-TLS22-XS.h5 \
        --workloads results/final-evaluation/workloads --out results/final-evaluation/cal-d1
Writes OUT/<workload_id>.json: CAL d1 q0.99 over all CAL flows (primary, as pre-registered) and over the 200 CAL
null windows (seed 0, 500 flows; sensitivity), the validation record and provenance; plus OUT/<workload_id>.cal_d1.npy.
"""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

QUANTILE = 0.99


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def ensure_workload(spec_path, source, root, expected_id, expected_manifest):
    from pipeline.workload import generate, spec as spec_mod
    from pipeline.workload.source import open_source
    target = Path(root) / expected_id
    if not (target / 'manifest.json').exists():
        spec = spec_mod.load(spec_path)
        with open_source(f'h5:{source}', spec['dataset'].get('source_sha256')) as src:
            generate.build(spec, src, target)
    manifest_sha = _sha(target / 'manifest.json')
    manifest = json.loads((target / 'manifest.json').read_text())
    if manifest['workload_id'] != expected_id or manifest_sha != expected_manifest:
        raise SystemExit(f'{target}: rebuilt workload does not match the cell (id {manifest["workload_id"]}, '
                         f'manifest {manifest_sha} vs {expected_manifest})')
    return target


def query_d1(backend, configs, bins):
    from pipeline.kernel.retrieval import RetrievalRequest
    return np.asarray(backend.query(RetrievalRequest(bins, configs, ('d1', 'votes'))).d1)


def reconstruct(cell_dir, source, workloads_root, out_dir, check_batches=40, block=500):
    import pandas as pd
    from drift_detection import drift_psi
    from pipeline.kernel import frozen, monitor
    from pipeline.workload.reader import StreamReader, Workload
    cell_dir = Path(cell_dir)
    run = json.loads((cell_dir / 'run.json').read_text())
    cfg = run['reproducibility']['config']
    wrec = run['reproducibility']['workload']
    wdir = ensure_workload(cfg['workload']['spec'], source, workloads_root, wrec['workload_id'], wrec['manifest_sha256'])
    w = Workload(wdir)
    columns = w.feature_columns(cfg['model']['feature_set'])
    retrieval_cfg = cfg['retrieval']
    with tempfile.TemporaryDirectory() as tmp:
        backend, recorder = frozen._retrieval(w, columns, object(), retrieval_cfg, Path(tmp), 1)
    configs = recorder.configs
    edges = recorder.edges
    backend.open()
    try:
        def d1_of(X):
            out = []
            for i in range(0, len(X), block):
                bins = drift_psi.bin_indices(edges, pd.DataFrame(X[i:i + block], columns=columns)).astype(np.int8)
                out.append(query_d1(backend, configs, bins))
            return np.concatenate(out) if out else np.zeros(0, dtype=np.int16)
        # validation gate: recorded STREAM d1 must be reproduced byte for byte (same batch boundaries as online)
        recorded = np.load(cell_dir / 'familiarity_d1.npy', mmap_mode='r')
        checked, days_checked = 0, set()
        stride = max(1, len(w.schedule) // max(check_batches, 1))     # spread over the whole stream (every day)
        for n, batch in enumerate(StreamReader(w, columns)):
            if n % stride:
                continue
            days_checked.add(batch.day)
            bins = drift_psi.bin_indices(edges, pd.DataFrame(batch.X, columns=columns)).astype(np.int8)
            mine = query_d1(backend, configs, bins).astype(recorded.dtype)
            ref = np.asarray(recorded[batch.offset:batch.offset + len(mine)])
            if not np.array_equal(mine, ref):
                raise SystemExit(f'validation failed at STREAM batch {batch.t}: reconstructed d1 differs from the cell')
            checked += len(mine)
        X_cal, cal_days = monitor.features_only(w, 'CAL', columns)
        cal_d1 = d1_of(X_cal).astype(np.int16)
        windows = monitor.null_windows(np.asarray(cal_days), 500, cfg['drift']['calibration']['windows'],
                                       cfg['drift']['calibration']['seed'])
        win_d1 = np.concatenate([cal_d1[idx] for idx in windows])
    finally:
        backend.close()
    valid, win_valid = cal_d1[cal_d1 >= 0], win_d1[win_d1 >= 0]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{wrec['workload_id']}.cal_d1.npy", cal_d1)
    record = {
        'workload_id': wrec['workload_id'], 'workload_spec': cfg['workload']['spec'],
        'workload_manifest_sha256': wrec['manifest_sha256'], 'feature_set': cfg['model']['feature_set'],
        'retrieval': retrieval_cfg, 'source_cell': run['cell']['cell_id'], 'source_matrix': run['cell']['matrix'],
        'quantile': QUANTILE,
        'cal_all_flows': {'flows': int(len(cal_d1)), 'valid': int(len(valid)),
                          'd1_q99': float(np.quantile(valid, QUANTILE)) if len(valid) else None,
                          'd1_mean': float(valid.mean()) if len(valid) else None},
        'cal_null_windows': {'windows': len(windows), 'flows': int(len(win_d1)),
                             'd1_q99': float(np.quantile(win_valid, QUANTILE)) if len(win_valid) else None},
        'primary': 'cal_all_flows.d1_q99 (pre-registered: CAL 0.99 quantile of d1); null-window value is a sensitivity',
        'validation': {'stream_batches_checked': len(range(0, len(w.schedule), stride)), 'stream_flows_checked': checked,
                       'stream_days_checked': sorted(days_checked), 'batch_stride': stride,
                       'byte_identical_to_recorded_d1': True},
        'git_commit': run['reproducibility']['git']['commit'],
    }
    (out_dir / f"{wrec['workload_id']}.json").write_text(json.dumps(record, indent=1))
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cell', nargs='+', required=True, help='Rk cell results directories (one per workload)')
    ap.add_argument('--source', required=True)
    ap.add_argument('--workloads', default='results/final-evaluation/workloads')
    ap.add_argument('--out', default='results/final-evaluation/cal-d1')
    ap.add_argument('--check-batches', type=int, default=40)
    a = ap.parse_args(argv)
    for cell in a.cell:
        r = reconstruct(cell, a.source, a.workloads, a.out, a.check_batches)
        print(json.dumps({k: r[k] for k in ('workload_id', 'workload_spec', 'cal_all_flows', 'cal_null_windows',
                                            'validation')}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
