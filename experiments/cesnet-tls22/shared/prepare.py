"""Extend the archived XS fold without changing its rows, edges or evaluation queries."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments import cesnet_tls22_prepare as prep
from drift_detection.drift_psi import bin_indices

XS = 'b8292b4033a2f2a11945a8206e0cd9ccf8842e1ac07a6b95c334ca2eae570fdd'
META = '2b674aa5a58f19f9f8b12eb3d6645b7680323c3f00ed7dc5d4a6eb0bdc2d8bcc'
TRAIN_KEYS = 'd69cc2e0bc3eeba1ca9b3533d11ce71007d1feedc0df742aa880fb947a52ba35'
TEST_KEYS = '8616029bc3344bd3c0b754ea4f9c03fcd0ea4e9f703ed595d3c26b76127eeca1'
BASE = 447_000
CHUNK = 16_384
IDENTITY = np.dtype([('row_uid', '<i8'), ('day', '<i4'), ('source_position', '<i8')])


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pin(path, expected):
    if sha(path) != expected:
        raise ValueError(f'wrong SHA-256: {path}')


def dump(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def batch_rows(path, predicate):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=CHUNK, columns=['rank', 'day', 'row', 'ID']):
        frame = batch.to_pandas()
        yield from frame.loc[predicate(frame['rank'])].itertuples(index=False)


def capture_queries(raw, labels, edges, expected, out):
    keys = np.empty(1024, IDENTITY)
    seen = set()
    records = list(batch_rows(labels, lambda rank: rank < 1024))
    for day in prep.TEST_DAYS:
        selected = sorted((r for r in records if r.day == day), key=lambda r: r.row)
        if not selected:
            continue
        rec = raw.get_node('/flows/' + day).read_coordinates([r.row for r in selected])
        np.testing.assert_array_equal(rec['ID'], [r.ID for r in selected])
        ranks = [r.rank for r in selected]
        np.testing.assert_array_equal(bin_indices(edges, pd.DataFrame(prep.project(rec))), expected[ranks])
        for r in selected:
            keys[r.rank] = (r.ID, int(day[1:]), r.row)
            seen.add(r.rank)
    if seen != set(range(1024)) or len(np.unique(keys['row_uid'])) != 1024:
        raise ValueError('query identity mismatch')
    np.save(out / 'query-keys.npy', keys)


def prepare(data, package_a, package_b, out):
    meta_path = data / 'familiarity/prep_447k/fold0/prepared.json'
    raw_path = data / 'raw/CESNET-TLS22-XS.h5'
    labels = data / 'runs/m2_sample/reference_labels.parquet'
    qlabels = data / 'familiarity/w41_70k/w41_labels.parquet'
    pin(raw_path, XS)
    pin(meta_path, META)
    pin(labels, TRAIN_KEYS)
    pin(qlabels, TEST_KEYS)
    for package, expected in [(package_a, '09370bf398a4c1183d03cdaee0db7797752abfe29b5cb884c2c91415f5eeb6f3'),
                              (package_b, '41e36bfcbb7aa782d281fcc2c38d2b3ee49484a78f4f1c44b54338e50760ea3d')]:
        pin(package / 'package.json', expected)
    stage_a, stage_b = package_a / 'stage', package_b / 'stage'
    manifests = []
    for stage in (stage_a, stage_b):
        pin(stage / 'manifest.txt', json.loads((stage.parent / 'package.json').read_text())['manifest_sha256'])
        manifests.append(dict(line.split(' ', 1) for line in (stage / 'manifest.txt').read_text().splitlines()))
    base_a, base_b = stage_a / 'worker-0000/reference.npy', stage_b / 'worker-0000/reference.npy'
    query_a, query_b = stage_a / 'queries.npy', stage_b / 'queries.npy'
    counts_a = np.load(stage_a / 'worker-0000/counts.npy', allow_pickle=False)
    counts_b = np.load(stage_b / 'worker-0000/counts.npy', allow_pickle=False)
    pos_file = stage_b / 'worker-0000/positions.npy'
    for stage, legacy in ((stage_a, manifests[0]), (stage_b, manifests[1])):
        ref = stage / 'worker-0000/reference.npy'
        positions = stage / 'worker-0000/positions.npy'
        for path, key in [(ref, 'shard.0.reference_sha256'), (positions, 'shard.0.positions_sha256'),
                          (stage / 'queries.npy', 'query_sha256')]:
            pin(path, legacy[key])
    meta = json.loads(meta_path.read_text())
    features = meta['features']
    a_columns = np.asarray(features['A_columns'], dtype=np.int64)
    if not np.array_equal(counts_a, counts_b[a_columns]):
        raise ValueError('archived FS-A counts differ from the selected FS-B schema')
    if not np.array_equal(np.load(query_a), np.load(query_b)[:, a_columns]):
        raise ValueError('archived FS-A/B query values or row order differ')
    edges = {n: {'edges': meta['edges'][n]} for n in features['B']}
    # The historical sample was globally hash-ranked before day/APP filtering.
    # Use the archived ranks to exclude *all* reserved edge-fit and draw rows.
    limits = {}
    for row in batch_rows(labels, lambda rank: rank.isin([999_999, 1_399_999])):
        limits[row.rank] = prep.row_keys(prep.TRAIN_DAYS.index(row.day), row.row, row.row + 1, 20261127)[0]
    width = len(edges)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(base_a, out / 'ref-A-0000000.npy')
    shutil.copyfile(base_b, out / 'ref-B-0000000.npy')
    shutil.copyfile(query_a, out / 'queries-A.npy')
    shutil.copyfile(query_b, out / 'queries-B.npy')
    np.save(out / 'counts-A.npy', counts_a)
    np.save(out / 'counts-B.npy', counts_b)
    dump(out / 'schema.json', dict(features=features, edges=meta['edges'], missing=-1, side='left',
         feature_sets={'A': [features['B'][i] for i in a_columns], 'B': features['B']},
         counts={'A': counts_a.tolist(), 'B': counts_b.tolist()},
         edge_fit=meta['edge_fit'], holdout=meta['holdout'], days=meta['days']))
    shards = []
    days = {}
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        db = sqlite3.connect(Path(scratch) / 'sort.db')
        db.execute('PRAGMA cache_size=-32768')
        db.execute('PRAGMA temp_store=FILE')
        db.execute('CREATE TABLE history (uid INTEGER PRIMARY KEY, day INTEGER, pos INTEGER, h BLOB, bins BLOB)')
        with prep._open(raw_path) as raw:
            capture_queries(raw, qlabels, edges, np.load(out / 'queries-B.npy'), out)
            for day in meta['days']['edge_fit_and_H']:
                table = raw.get_node('/flows/' + day)
                counts = dict(total=int(table.nrows), held_out=0, reserved=0, eligible=0)
                for a, b in prep._chunks(table.nrows, CHUNK):
                    rec = table.read(a, b)
                    h = prep.row_keys(prep.TRAIN_DAYS.index(day), a, b, 20261127)
                    known = ~np.isin(rec['APP'], meta['holdout']['apps'])
                    reserved = (h > limits[999_999]) & (h <= limits[1_399_999])
                    keep = np.flatnonzero(known & ~reserved)
                    counts['held_out'] += int((~known).sum())
                    counts['reserved'] += int((known & reserved).sum())
                    counts['eligible'] += len(keep)
                    values = bin_indices(edges, pd.DataFrame(prep.project(rec[keep])))
                    if (values < 0).any() or (values >= features['bin_counts']).any():
                        raise ValueError('incomplete reference or out-of-schema bin')
                    bins = values.astype('i1')
                    db.executemany('INSERT INTO history VALUES(?,?,?,?,?)', (
                        (int(rec['ID'][j]), int(day[1:]), int(a+j), int(h[j]).to_bytes(8, 'big'), row.tobytes())
                        for j, row in zip(keep, bins)))
                days[day] = counts
                db.commit()
        db.execute('CREATE UNIQUE INDEX by_hash ON history(h)')
        total = sum(v['eligible'] for v in days.values())
        targets = sorted({n for n in (BASE, 1_000_000, 2_000_000, 5_000_000) if n <= total} | {total})
        rows = db.execute('SELECT uid,day,pos,bins FROM history ORDER BY h')
        permutation = np.load(pos_file, mmap_mode='r')
        old_bins = np.lib.format.open_memmap(Path(scratch)/'old.npy', 'w+', 'i1', (BASE, width))
        old_keys = np.lib.format.open_memmap(Path(scratch)/'old-keys.npy', 'w+', IDENTITY, (BASE,))
        start = 0
        for target in targets:
            while start < target:
                stop = min(start + 65536, target)
                items = rows.fetchmany(stop-start)
                if len(items) != stop-start:
                    raise ValueError('missing ranked history')
                keys = np.array([(uid, day, pos) for uid, day, pos, _ in items], dtype=IDENTITY)
                bins = np.frombuffer(b''.join(item[3] for item in items), 'i1').reshape(-1, width)
                if target == BASE:
                    old_bins[start:stop] = bins
                    old_keys[start:stop] = keys
                else:
                    np.save(out / f'ref-B-{start:07}.npy', bins)
                    np.save(out / f'ref-A-{start:07}.npy', bins[:, a_columns])
                    np.save(out / f'keys-{start:07}.npy', keys)
                    shards.append(dict(start=start, stop=stop,
                         bins_A=f'ref-A-{start:07}.npy', bins_B=f'ref-B-{start:07}.npy',
                         keys=f'keys-{start:07}.npy'))
                start = stop
            if target == BASE:
                baseline_a = np.load(base_a, mmap_mode='r')
                baseline_b = np.load(base_b, mmap_mode='r')
                aligned = np.lib.format.open_memmap(out/'keys-0000000.npy', 'w+', IDENTITY, (BASE,))
                for a, b in prep._chunks(BASE, CHUNK):
                    perm = permutation[a:b]
                    np.testing.assert_array_equal(baseline_b[a:b], old_bins[perm])
                    np.testing.assert_array_equal(baseline_a[a:b], old_bins[perm][:, a_columns])
                    aligned[a:b] = old_keys[perm]
                del aligned
                shards.append(dict(start=0, stop=BASE,
                     bins_A='ref-A-0000000.npy', bins_B='ref-B-0000000.npy', keys='keys-0000000.npy'))
        db.close()
    dump(out/'manifest.json', dict(version=1, name='cesnet-tls22-familiarity-fold0', rows=targets,
         eligible=total, day_inventory=days, shards=shards,
         queries={'A':'queries-A.npy', 'B':'queries-B.npy'}, query_keys='query-keys.npy',
         counts={'A':'counts-A.npy', 'B':'counts-B.npy'},
         schema_sha256=sha(out/'schema.json'), source_sha256=XS, prepared_metadata_sha256=META,
         source='https://doi.org/10.5281/zenodo.10610895', license='CC BY 4.0',
         attribution='Jan Luxemburk and Tomas Cejka, CESNET-TLS22. Derived binned and selected flows.',
         reference_order='archived physical order to 447000; thereafter ascending W40 splitmix64 key, seed 20261127',
         excluded_global_w40_ranks_half_open=[1000000, 1400000], preparation_commit=subprocess.check_output(
             ['git', '-C', str(ROOT), 'log', '-1', '--format=%H', '--', str(Path(__file__).resolve())], text=True).strip(),
         preparation_file_sha256=sha(Path(__file__)),
         files={p.name:sha(p) for p in sorted(out.iterdir())}))
    print(json.dumps(dict(targets=targets, eligible=total, days=days), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('data','package_a','package_b','out'):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    prepare(a.data, a.package_a, a.package_b, a.out)
