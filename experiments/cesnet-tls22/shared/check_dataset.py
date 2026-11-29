"""Independent integrity checks for a prepared familiarity dataset directory (no code shared with prepare_w40.py).

    check_dataset.py DATASET [--json OUT]

DATASET is a prepared directory or a fetched copy of the *largest* recipe (it lists every shard; smaller recipes hold
only their prefix and are verified by `assemble.py` instead).

Checks (fail closed): manifest file hashes; shard coverage is contiguous from 0 and every advertised size is a
shard boundary (nesting); shapes and dtypes; bins inside the schema counts and complete; FS-A equals the
schema-selected FS-B columns; globally unique row identities, in their source namespace; every reference row from
an H day; no held-out APP in any reference row; label sidecars aligned; calibration / evaluation roles on their
own days, disjoint from the reference identities; fixed queries equal the first 1,024 evaluation rows.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

import numpy as np


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(root):
    root = Path(root)
    m = json.loads((root / 'manifest.json').read_text())
    schema = json.loads((root / 'schema.json').read_text())
    report = {'dataset': m['name'], 'rows': m['rows'], 'eligible': m['eligible']}
    bad = [n for n, d in m['files'].items() if sha(root / n) != d]
    assert not bad, f'hash mismatch: {bad}'
    listed = set(m['files']) | {'manifest.json'}
    present = {p.name for p in root.iterdir() if p.is_file()} - {'repository-recipe.json'}   # fetch sidecar
    assert listed == present, f'unlisted or missing files: {sorted(listed ^ present)}'
    report['files_verified'] = len(m['files'])
    shards = sorted(m['shards'], key=lambda s: s['start'])
    cursor = 0
    for s in shards:
        assert s['start'] == cursor and s['stop'] > s['start'], 'shards are not contiguous from 0'
        cursor = s['stop']
    stops = {s['stop'] for s in shards}
    assert all(r in stops for r in m['rows']) and max(m['rows']) == cursor, 'sizes are not shard boundaries'
    assert m['eligible'] >= max(m['rows'])
    counts = {fs: np.load(root / m['counts'][fs]) for fs in 'AB'}
    a_cols = np.asarray(schema['features']['A_columns'])
    assert np.array_equal(counts['A'], counts['B'][a_cols])
    h_days = {int(d[1:]) for d in schema['days']['edge_fit_and_H']}
    holdout = np.asarray(schema['holdout']['apps'])
    per_size = {}
    with tempfile.TemporaryDirectory() as tmp:
        db = sqlite3.connect(Path(tmp) / 'ids.db')
        db.execute('CREATE TABLE ids (uid INTEGER PRIMARY KEY)')
        for s in shards:
            n = s['stop'] - s['start']
            b = np.load(root / s['bins_B'], mmap_mode='r')
            a = np.load(root / s['bins_A'], mmap_mode='r')
            k = np.load(root / s['keys'], mmap_mode='r')
            lab = np.load(root / s['labels'], mmap_mode='r')
            assert b.shape == (n, len(counts['B'])) and a.shape == (n, len(counts['A'])) and len(k) == n == len(lab)
            assert b.dtype == np.int8 and a.dtype == np.int8
            for i in range(0, n, 262_144):
                bb = np.asarray(b[i:i + 262_144])
                assert (bb >= 0).all() and (bb < counts['B']).all(), 'reference bin outside schema'
                assert np.array_equal(np.asarray(a[i:i + 262_144]), bb[:, a_cols]), 'FS-A is not the FS-B column subset'
                kk = np.asarray(k[i:i + 262_144])
                db.executemany('INSERT INTO ids VALUES(?)', ((int(x),) for x in kk['row_uid']))
            assert np.isin(np.asarray(k['day']), list(h_days)).all(), 'reference row outside H days'
            source = np.asarray(k['row_uid']) >> 32
            assert set(np.unique(source)) <= ({0} if s['start'] == 0 else {1}), 'identity namespace mismatch'
            apps = np.asarray(lab['APP'])
            assert not np.isin(apps, holdout).any(), 'held-out APP in the reference'
            for size in m['rows']:
                if s['stop'] <= size:
                    d = per_size.setdefault(size, {'unknown_app_rows': 0})
                    d['unknown_app_rows'] += int((apps < 0).sum())
        unique = db.execute('SELECT count(*) FROM ids').fetchone()[0]
        assert unique == cursor, f'{cursor - unique} duplicate row identities'
        ref_xs = {int(u) for u in np.load(root / 'keys-0000000.npy')['row_uid']}
        roles = {}
        for role, spec in m.get('fixed_roles', {}).items():
            keys = np.load(root / spec['keys'])
            days = {int(d[1:]) for d in spec['days']}
            assert set(np.unique(keys['day'])) <= days and not (days & h_days), f'{role} outside its days'
            assert not ({int(u) for u in keys['row_uid']} & ref_xs and role != 'E'), f'{role} overlaps the reference'
            bins = np.load(root / spec['bins_B'])
            assert len(bins) == len(keys) == len(np.load(root / spec['labels']))
            assert np.array_equal(np.load(root / spec['bins_A']), bins[:, a_cols])
            roles[role] = int(len(keys))
        e = np.load(root / m['fixed_roles']['E']['bins_B'])
        assert np.array_equal(e[:1024], np.load(root / m['queries']['B'])), 'queries are not E[:1024]'
        assert np.array_equal(np.load(root / m['query_keys']), np.load(root / m['fixed_roles']['E']['keys'])[:1024])
        report['roles'] = roles
    report['unique_row_identities'] = int(unique)
    report['per_size'] = per_size
    report['checks'] = 'all passed'
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    p.add_argument('--json', type=Path)
    a = p.parse_args()
    r = check(a.dataset)
    if a.json:
        a.json.write_text(json.dumps(r, indent=2, sort_keys=True) + '\n')
    json.dump(r, sys.stdout, indent=2, sort_keys=True)
    print()
