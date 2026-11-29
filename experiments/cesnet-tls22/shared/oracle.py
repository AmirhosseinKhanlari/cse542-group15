"""Independent, bounded-memory full-distance oracle for fixed retrieval benchmark queries."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def make_oracle(reference_path, query_path, out, chunk_rows=8192):
    reference = np.load(reference_path, mmap_mode='r', allow_pickle=False)
    queries = np.load(query_path, mmap_mode='r', allow_pickle=False)
    if reference.ndim != 2 or queries.ndim != 2 or reference.shape[1] != queries.shape[1]:
        raise ValueError('reference/query dimensions do not match')
    if np.any(reference < 0) or np.any(queries < -1):
        raise ValueError('oracle requires complete references and query missing marker -1')
    width = reference.shape[1] + 1
    cells = np.zeros((len(queries), width), dtype='<i8')
    # Scalar query loop and bounded reference chunks intentionally differ from the Rust posting kernels.
    for qi, query in enumerate(queries):
        valid = query >= 0
        if not valid.any():
            continue
        for start in range(0, len(reference), chunk_rows):
            rows = reference[start:start + chunk_rows]
            distance = np.count_nonzero((rows != query) & valid, axis=1)
            cells[qi] += np.bincount(distance, minlength=width)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, cells)
    record = dict(reference=str(reference_path), reference_sha256=sha(reference_path), rows=int(reference.shape[0]),
                  queries=str(query_path), queries_sha256=sha(query_path), query_count=int(len(queries)),
                  features=int(reference.shape[1]), chunk_rows=chunk_rows, algorithm='numpy count_nonzero + bincount',
                  cells_sha256=sha(out), cells_file_bytes=out.stat().st_size)
    out.with_suffix('.json').write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('queries', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--chunk-rows', type=int, default=8192)
    a = p.parse_args()
    if a.chunk_rows <= 0:
        p.error('--chunk-rows must be positive')
    make_oracle(a.reference, a.queries, a.out, a.chunk_rows)
