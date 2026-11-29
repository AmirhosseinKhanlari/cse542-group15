"""Verify a fetched retrieval recipe and assemble one NPY reference with bounded RAM."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import shutil

import numpy as np


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def recipe_path(root):
    """`repository.py fetch` keeps the recipe inside the directory; the scheduler's staging keeps it as a sibling."""
    inside, sibling = root / 'repository-recipe.json', root.parent / f'{root.name}.repository-recipe.json'
    if inside.exists() == sibling.exists():
        raise ValueError(f'expected exactly one of {inside} and {sibling}')
    return inside if inside.exists() else sibling


def verify_local(root):
    repo = json.loads(recipe_path(root).read_text())
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    allowed = repo['files']
    for name, spec in allowed.items():
        path = root / name
        if path.stat().st_size != spec['bytes'] or sha(path) != spec['sha256']:
            raise ValueError(f'{name}: recipe digest or size mismatch')
        if name != 'manifest.json':
            expected = manifest['files'].get(name)
            if expected != spec['sha256']:
                raise ValueError(f'{name}: recipe differs from dataset manifest')
    if manifest_path.stat().st_size != allowed['manifest.json']['bytes'] or sha(manifest_path) != allowed['manifest.json']['sha256']:
        raise ValueError('dataset manifest mismatch')
    return repo, manifest


def assemble(root, rows, out, chunk_rows=65_536):
    root = Path(root)
    repo, manifest = verify_local(root)
    if rows not in manifest['rows']:
        raise ValueError(f'rows {rows} not advertised by this dataset manifest: {manifest["rows"]}')
    if repo.get('dataset', {}).get('rows') != rows:
        raise ValueError('requested nested size is not present in the fetched recipe')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    schema = json.loads((root / 'schema.json').read_text())
    selected = [s for s in manifest['shards'] if s['stop'] <= rows]
    selected.sort(key=lambda s: s['start'])
    if not selected or selected[0]['start'] != 0 or selected[-1]['stop'] != rows:
        raise ValueError('shards do not cover the exact requested prefix')
    files = {}
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        db = sqlite3.connect(Path(temp) / 'ids.sqlite')
        db.execute('PRAGMA cache_size=-8192')
        db.execute('PRAGMA temp_store=FILE')
        db.execute('CREATE TABLE ids (uid INTEGER PRIMARY KEY)')
        for fs in ('A', 'B'):
            first = np.load(root / selected[0][f'bins_{fs}'], mmap_mode='r', allow_pickle=False)
            target = np.lib.format.open_memmap(out / f'reference-{fs}.npy', mode='w+', dtype=first.dtype,
                                               shape=(rows, first.shape[1]))
            cursor = 0
            keys_file = np.lib.format.open_memmap(out / 'row-keys.npy', mode='w+', dtype=np.load(
                root / selected[0]['keys'], mmap_mode='r', allow_pickle=False).dtype, shape=(rows,)) if fs == 'A' else None
            for shard in selected:
                if shard['start'] != cursor:
                    raise ValueError('gap or overlap in reference shards')
                values = np.load(root / shard[f'bins_{fs}'], mmap_mode='r', allow_pickle=False)
                keys = np.load(root / shard['keys'], mmap_mode='r', allow_pickle=False)
                if values.shape != (shard['stop'] - shard['start'], first.shape[1]) or len(keys) != len(values):
                    raise ValueError('shard shape mismatch')
                for start in range(0, len(keys), chunk_rows):
                    stop = min(start + chunk_rows, len(keys))
                    if fs == 'A':
                        db.executemany('INSERT INTO ids VALUES(?)', ((int(x),) for x in keys['row_uid'][start:stop]))
                        if keys_file is not None:
                            keys_file[cursor + start:cursor + stop] = keys[start:stop]
                    target[cursor + start:cursor + stop] = values[start:stop]
                cursor = shard['stop']
            target.flush()
            del target
            if keys_file is not None:
                keys_file.flush()
                del keys_file
        unique_count = db.execute('SELECT count(*) FROM ids').fetchone()[0]
        db.close()
    if 'labels' in selected[0]:
        source = np.load(root / selected[0]['labels'], mmap_mode='r', allow_pickle=False)
        target = np.lib.format.open_memmap(out / 'reference-labels.npy', mode='w+', dtype=source.dtype, shape=(rows,))
        cursor = 0
        for shard in selected:
            labels = np.load(root / shard['labels'], mmap_mode='r', allow_pickle=False)
            target[cursor:cursor + len(labels)] = labels
            cursor += len(labels)
        target.flush()
        del target
    # Queries and counts are small, but keep the same files and hashes as the manifest.
    for fs in ('A', 'B'):
        for src, dst in ((manifest['queries'][fs], f'queries-{fs}.npy'),
                         (manifest['counts'][fs], f'counts-{fs}.npy')):
            a = np.load(root / src, mmap_mode='r', allow_pickle=False)
            b = np.lib.format.open_memmap(out / dst, mode='w+', dtype=a.dtype, shape=a.shape)
            b[...] = a
            b.flush()
            del b
    keys = np.load(out / 'row-keys.npy', mmap_mode='r', allow_pickle=False)
    if len(keys) != rows or unique_count != rows:
        raise ValueError('reference row identity is not unique')
    shutil.copyfile(root / manifest['query_keys'], out / 'query-keys.npy')
    shutil.copyfile(root / 'schema.json', out / 'schema.json')
    # Fixed calibration/evaluation roles and provenance travel unchanged (labels stay in separate files).
    for name in manifest.get('auxiliary', []):
        if name in repo['files']:
            shutil.copyfile(root / name, out / name)
    # Oracle of this nested size = sum of the additive per-shard partials; checked against the manifest digest.
    for fs, spec in manifest.get('oracles', {}).items():
        total = None
        for shard in selected:
            part = np.load(root / spec['partials'][str(shard['start'])], allow_pickle=False)
            total = part if total is None else total + part
        total = np.ascontiguousarray(total, '<i8')
        if hashlib.sha256(total.tobytes()).hexdigest() != spec['sum_c_order_int64_sha256'][str(rows)]:
            raise ValueError(f'oracle-{fs}: summed partials differ from the manifest digest')
        np.save(out / f'oracle-{fs}.npy', total)
    receipt = dict(rows=rows, feature_sets={fs: dict(columns=schema['feature_sets'][fs], counts=schema['counts'][fs]) for fs in ('A','B')},
                   dataset_manifest_sha256=sha(root / 'manifest.json'), repository_recipe_sha256=sha(recipe_path(root)),
                   files={p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sorted(out.iterdir()) if p.is_file()})
    (out / 'staging-manifest.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('rows', type=int)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    assemble(a.root, a.rows, a.out)
