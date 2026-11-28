"""Freeze one familiarity fold/feature set and its independent distance oracle. No network I/O."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from experiments.benchmark_flow_retrieval import guard, save_json, sha
from experiments.rust_distributed_check import run


def distance_cells(reference, queries):
    """One neutral class. Count *all* distances independently of Rust, including duplicate rows."""
    width = reference.shape[1] + 1
    cells = np.zeros((len(queries), width), dtype='<i8')
    for i, q in enumerate(queries):
        valid = q >= 0
        if valid.any():
            for start in range(0, len(reference), 8192):
                rows = reference[start:start + 8192]
                distances = np.count_nonzero((rows != q) & valid, axis=1)
                cells[i] += np.bincount(distances, minlength=width)
    return cells


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('fold', type=Path, help='frozen familiarity fold with prepared.npz and prepared.json')
    p.add_argument('out', type=Path)
    p.add_argument('--features', choices=['A', 'B'], required=True)
    p.add_argument('--queries', type=int, default=1024, help='prefix of E in archived order')
    p.add_argument('--workers', type=int, default=1)
    a = p.parse_args()
    guard()
    meta = a.fold / 'prepared.json'
    arrays = a.fold / 'prepared.npz'
    features = json.loads(meta.read_text())['features']
    cols = features['A_columns'] if a.features == 'A' else list(range(len(features['B'])))
    with np.load(arrays) as data:
        history = np.ascontiguousarray(data['H_bins'][:, cols])
        evaluation = data['E_bins']
        if not 0 < a.queries <= len(evaluation) or not len(history):
            p.error('benchmark needs a nonempty history and the requested number of E queries')
        queries = np.ascontiguousarray(evaluation[:a.queries, cols])
        counts = data['counts'][cols]
    a.out.mkdir()
    with tempfile.TemporaryDirectory(dir=a.out) as tmp:
        inputs = {}
        for key, value in [('reference', history), ('queries', queries), ('counts', counts),
                           ('labels', np.zeros(len(history), dtype=np.uint8))]:
            inputs[key] = Path(tmp) / f'{key}.npy'
            np.save(inputs[key], value)
        run('stage', **inputs, workers=a.workers, out=a.out/'stage', seed=542, run_id=542)
    np.save(a.out/'oracle.npy', distance_cells(history, queries))
    lock = a.out/'package.json'
    save_json(lock, {'fold': a.fold.name, 'feature_set': a.features, 'feature_columns': cols,
                     'rows': len(history), 'queries': len(queries), 'workers': a.workers,
                     'prepared_sha256': sha(arrays), 'metadata_sha256': sha(meta),
                     'manifest_sha256': sha(a.out/'stage/manifest.txt'), 'oracle_sha256': sha(a.out/'oracle.npy')})
    print(f'{sha(lock)}  {lock}')


if __name__ == '__main__':
    main()
