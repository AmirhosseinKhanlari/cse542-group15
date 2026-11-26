"""Stage certified inputs and oracles for the native kNN / bitmap benchmark (rust/flow_index/src/bin/native_bench.rs).

    python -m experiments.rust_native_stage ROOT STAGE [--sizes 4000 16000 30000] [--knn-queries 2000]
    rust/flow_index/target/release/native_bench run STAGE OUT --repeats 3

For each size this writes the harness's reference prefix (`benchmark_flow_retrieval.load`), all query
appearances, the bin counts and the kNN labels (0 for the first `n - n // 10` positions, 1 after, as
`experiments/class_distance_knn.py`). Oracles:

* retrieval: exact `BruteForce` scores for every query, accepted only if their SHA-256 equals the
  workload's `verified.json` certificate;
* kNN: votes for the configuration grid on the first `--knn-queries` queries from direct, unpacked bin
  comparisons and integer vote counting (the runner's independent oracle), shared by no timed arm.

STAGE must be new. The workload is only read.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.benchmark_flow_retrieval import guard, load, score_hash, sha
from pipeline.flow_retrieval import BruteForce

GRID = [(1, 5), (128, 5), (1000, 5), (1, 57), (128, 57), (1000, 57)]


def knn_oracle(ref, labels, queries, configs, classes=2):
    """Direct feature comparisons and integer votes, independent of every production arm."""
    out = np.zeros((len(configs), len(queries), classes), np.int64)
    for i, query in enumerate(queries):
        valid = query >= 0
        if not valid.any():
            continue
        freq = np.zeros((len(query) + 1, classes), np.int64)
        for j in range(0, len(ref), 256):
            chunk = ref[j:j + 256]
            d = np.count_nonzero((chunk != query) & valid, axis=1)
            np.add.at(freq, (d, labels[j:j + len(chunk)]), 1)
        for a, (k, r) in enumerate(configs):
            for votes in freq[:max(0, r + 1)]:
                out[a, i] += votes
                if out[a, i].sum() >= k:
                    break
    return out


def stage(root, out, sizes, knn_queries):
    root, out = Path(root), Path(out)
    guard()
    metadata = json.loads((root / 'workload.json').read_text())
    verified = json.loads((root / 'verified.json').read_text())
    workload_sha = sha(root / 'workload.npz')
    if workload_sha != metadata['sha256'] or workload_sha != verified['workload_sha256']:
        raise ValueError('staged workload hash mismatch')
    out.mkdir(parents=True, exist_ok=False)
    record = {'workload_sha256': workload_sha, 'verified_sha256': sha(root / 'verified.json'),
              'synthetic': bool(metadata.get('synthetic', False)), 'sizes': {}, 'knn_queries': knn_queries,
              'grid': GRID}
    for n in sizes:
        guard()
        ref, queries, counts = load(root, n)
        labels = np.zeros(n, np.uint8)
        labels[n - n // 10:] = 1
        scores = BruteForce(ref, counts).score(queries)
        if score_hash(scores) != verified['sizes'][str(n)]['score_sha256']:
            raise AssertionError(f'{n}: brute-force scores do not match the certificate')
        q = np.ascontiguousarray(queries[:knn_queries])
        votes = knn_oracle(ref, labels, q, GRID)
        for name, value in (('reference', ref), ('queries', queries), ('counts', counts), ('labels', labels),
                            ('scores', scores), ('knn_queries', q), ('knn_votes', votes)):
            np.save(out / f'{n}_{name}.npy', value)
        record['sizes'][str(n)] = {'score_sha256': score_hash(scores),
                                   'knn_votes_sha256': hashlib.sha256(votes.astype('<i8').tobytes()).hexdigest()}
        print(f'{n}: staged, scores certified, kNN oracle for {len(q)} queries', flush=True)
    with (out / 'stage.json').open('x') as f:
        json.dump(record, f, indent=2)
        f.write('\n')
    # Flat key/value plan for the dependency-free native supervisor.
    lines = [f'workload_sha256 {workload_sha}', f'synthetic {str(record["synthetic"]).lower()}',
             'sizes ' + ' '.join(map(str, sizes)), f'knn_queries {knn_queries}',
             'grid ' + ' '.join(f'{k}:{r}' for k, r in GRID)]
    (out / 'stage.txt').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', type=Path)
    parser.add_argument('--sizes', type=int, nargs='+', default=[4000, 16000, 30000])
    parser.add_argument('--knn-queries', type=int, default=2000)
    args = parser.parse_args()
    if not 1 <= args.knn_queries <= 16000 or any(n not in (4000, 16000, 30000) for n in args.sizes):
        parser.error('certified sizes are 4000, 16000 and 30000; 1..16000 kNN queries')
    stage(args.root, args.stage, args.sizes, args.knn_queries)


if __name__ == '__main__':
    main()
