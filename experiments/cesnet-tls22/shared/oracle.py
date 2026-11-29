"""Independent, bounded-memory full-distance oracle for fixed retrieval benchmark queries.

``oracle.py [one] REF Q OUT`` writes cells for one reference. ``oracle.py shards DATASET FS`` writes one additive
partial histogram per reference shard of a prepared dataset (``oracle-<FS>-<start>.npy``); the oracle of a
nested size is the sum of the partials of the shards it contains, because shards are disjoint row ranges.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def cells_for(reference, queries, chunk_rows=8192):
    if reference.ndim != 2 or queries.ndim != 2 or reference.shape[1] != queries.shape[1]:
        raise ValueError('reference/query dimensions do not match')
    if np.any(queries < -1):
        raise ValueError('oracle requires query missing marker -1')
    width = reference.shape[1] + 1
    cells = np.zeros((len(queries), width), dtype='<i8')
    valid = queries >= 0
    live = np.flatnonzero(valid.any(axis=1))   # all-missing queries contribute nothing (Rust convention)
    # Scalar query loop over bounded reference chunks; intentionally differs from the Rust posting kernels.
    for start in range(0, len(reference), chunk_rows):
        rows = np.asarray(reference[start:start + chunk_rows])
        if np.any(rows < 0):
            raise ValueError('oracle requires complete references')
        for qi in live:
            distance = np.count_nonzero((rows != queries[qi]) & valid[qi], axis=1)
            cells[qi] += np.bincount(distance, minlength=width)
    return cells


def make_oracle(reference_path, query_path, out, chunk_rows=8192):
    reference = np.load(reference_path, mmap_mode='r', allow_pickle=False)
    queries = np.load(query_path, mmap_mode='r', allow_pickle=False)
    cells = cells_for(reference, np.asarray(queries), chunk_rows)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, cells)
    record = dict(reference=str(reference_path), reference_sha256=sha(reference_path), rows=int(reference.shape[0]),
                  queries=str(query_path), queries_sha256=sha(query_path), query_count=int(len(queries)),
                  features=int(reference.shape[1]), chunk_rows=chunk_rows, algorithm='numpy count_nonzero + bincount',
                  cells_sha256=sha(out), cells_file_bytes=out.stat().st_size)
    out.with_suffix('.json').write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    print(json.dumps(record, indent=2))


def shard_oracles(dataset, fs, out, chunk_rows=8192, limit=None):
    """Additive partial cells per shard, verified against the dataset manifest's file hashes."""
    dataset, out = Path(dataset), Path(out)
    manifest = json.loads((dataset / 'manifest.json').read_text())
    query_file = dataset / manifest['queries'][fs]
    if sha(query_file) != manifest['files'][manifest['queries'][fs]]:
        raise ValueError('query file differs from the manifest')
    queries = np.load(query_file, allow_pickle=False)[:limit]
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for shard in manifest['shards']:
        name = shard[f'bins_{fs}']
        path = dataset / name
        target = out / f'oracle-{fs}-{shard["start"]:07}.npy'
        if target.exists():
            records.append(json.loads(target.with_suffix('.json').read_text()))
            continue
        if sha(path) != manifest['files'][name]:
            raise ValueError(f'{name} differs from the manifest')
        t = time.time()
        cells = cells_for(np.load(path, mmap_mode='r', allow_pickle=False), queries, chunk_rows)
        if not (cells.sum(axis=1)[queries.max(axis=1) >= 0] == shard['stop'] - shard['start']).all():
            raise ValueError('partial histogram does not account for every shard row')
        tmp = target.with_suffix('.tmp.npy')
        np.save(tmp, cells)
        tmp.rename(target)
        rec = dict(shard=name, shard_sha256=manifest['files'][name], start=shard['start'], stop=shard['stop'],
                   queries=manifest['queries'][fs], queries_sha256=manifest['files'][manifest['queries'][fs]],
                   query_count=int(len(queries)), cells=target.name, cells_sha256=sha(target), seconds=time.time() - t,
                   algorithm='numpy count_nonzero + bincount per query over 8192-row chunks')
        target.with_suffix('.json').write_text(json.dumps(rec, indent=2, sort_keys=True) + '\n')
        records.append(rec)
        print(json.dumps(rec), flush=True)
    return records


def prefix_oracle(out, fs, starts_stops, rows):
    """Sum of partials for the nested prefix of ``rows`` rows."""
    total = None
    for start, stop in starts_stops:
        if stop <= rows:
            part = np.load(Path(out) / f'oracle-{fs}-{start:07}.npy', allow_pickle=False)
            total = part if total is None else total + part
    return total


def register(dataset, oracle_dir):
    """Copy verified partials into the dataset and record them (plus per-size sum digests) in its manifest."""
    import shutil
    dataset, oracle_dir = Path(dataset), Path(oracle_dir)
    path = dataset / 'manifest.json'
    manifest = json.loads(path.read_text())
    oracles = {}
    for fs in ('A', 'B'):
        partials = {}
        for shard in manifest['shards']:
            name = f'oracle-{fs}-{shard["start"]:07}.npy'
            rec = json.loads((oracle_dir / name).with_suffix('.json').read_text())
            if (rec['shard_sha256'] != manifest['files'][shard[f'bins_{fs}']] or rec['query_count'] != 1024
                    or rec['queries_sha256'] != manifest['files'][manifest['queries'][fs]]
                    or sha(oracle_dir / name) != rec['cells_sha256']):
                raise ValueError(f'{name}: partial does not belong to this dataset')
            if not (dataset / name).exists():
                shutil.copyfile(oracle_dir / name, dataset / name)
            partials[str(shard['start'])] = name
        sums = {}
        spans = [(s['start'], s['stop']) for s in manifest['shards']]
        for rows in manifest['rows']:
            total = prefix_oracle(dataset, fs, spans, rows)
            if not (total.sum(axis=1) == rows).all():
                raise ValueError(f'{fs} {rows}: oracle does not count every reference row for every query')
            sums[str(rows)] = hashlib.sha256(np.ascontiguousarray(total, '<i8').tobytes()).hexdigest()
        oracles[fs] = dict(partials=partials, sum_c_order_int64_sha256=sums, cells_shape='[1024, F+1]')
    manifest['oracles'] = oracles
    manifest['oracle_algorithm'] = dict(script_sha256=sha(Path(__file__)),
                                        rule='per-query numpy count_nonzero + bincount, additive over disjoint shards')
    manifest['files'] = {p.name: sha(p) for p in sorted(dataset.iterdir()) if p.is_file() and p.name != 'manifest.json'}
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    tmp.rename(path)
    print(json.dumps(oracles, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd')
    one = sub.add_parser('one')
    one.add_argument('reference', type=Path)
    one.add_argument('queries', type=Path)
    one.add_argument('out', type=Path)
    one.add_argument('--chunk-rows', type=int, default=8192)
    sh = sub.add_parser('shards')
    sh.add_argument('dataset', type=Path)
    sh.add_argument('fs', choices=['A', 'B'])
    sh.add_argument('out', type=Path)
    sh.add_argument('--chunk-rows', type=int, default=8192)
    sh.add_argument('--limit', type=int, default=None)
    rg = sub.add_parser('register')
    rg.add_argument('dataset', type=Path)
    rg.add_argument('oracle_dir', type=Path)
    import sys
    argv = sys.argv[1:]
    if argv and argv[0] not in ('one', 'shards', 'register', '-h', '--help'):
        argv = ['one'] + argv          # backward compatible: oracle.py REF Q OUT
    a = p.parse_args(argv)
    if getattr(a, 'chunk_rows', 1) <= 0:
        p.error('--chunk-rows must be positive')
    if a.cmd == 'register':
        register(a.dataset, a.oracle_dir)
    elif a.cmd == 'shards':
        shard_oracles(a.dataset, a.fs, a.out, a.chunk_rows, a.limit)
    else:
        make_oracle(a.reference, a.queries, a.out, a.chunk_rows)
