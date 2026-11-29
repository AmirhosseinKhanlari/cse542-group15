"""Workload manifest: file hashes, content digests, code identity and verification.

Two identities are recorded for every data file:
- `sha256` of the file bytes (integrity; depends on the Parquet writer version);
- `content_sha256` over the decoded column bytes in row order (semantic identity across writer versions).

`workload_id = sha256(spec ‖ source SHA-256 ‖ generator code SHA-256)` names what was *requested*;
`content_id` (over all content digests) names what was *produced*. Two builds with the same `content_id` hold the
same rows, values, labels, schedule and label plan.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from pipeline.provenance import REPO, file_sha256
from pipeline.workload.spec import canonical, sha256_json

MANIFEST = 'manifest.json'
BUILD_RECORD = 'build_record.json'        # timings and memory; volatile, not part of the manifest
MANIFEST_VERSION = 1
# Code that determines workload content. Changing any of these changes workload_id.
GENERATOR_FILES = ('pipeline/workload/spec.py', 'pipeline/workload/source.py', 'pipeline/workload/generate.py',
                   'pipeline/workload/manifest.py', 'pipeline/workload/folds.py',
                   'experiments/cesnet_tls22_prepare.py', 'drift_detection/drift_psi.py')


def generator_code():
    files = {name: file_sha256(REPO / name) for name in GENERATOR_FILES}
    return {'sha256': sha256_json(files), 'files': files}


def workload_id(spec, source_sha256, generator_sha256):
    return sha256_json({'spec': spec, 'source_sha256': source_sha256, 'generator_sha256': generator_sha256})


def array_sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def sorted_uid_sha256(row_uid):
    return array_sha256(np.sort(np.asarray(row_uid, dtype='<u4')))


def content_sha256(path):
    """Digest of a Parquet file's columns (name, Arrow type, little-endian values) row group by row group,
    or of a .npy array's dtype, shape and bytes; other files: their bytes."""
    path = Path(path)
    digest = hashlib.sha256()
    if path.suffix == '.npy':
        a = np.load(path, allow_pickle=False)
        digest.update(f'{a.dtype.str}|{a.shape}'.encode())
        digest.update(np.ascontiguousarray(a).tobytes())
        return digest.hexdigest()
    if path.suffix != '.parquet':                           # JSON and other text: the bytes are the content
        return file_sha256(path)
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    digest.update(canonical([[f.name, str(f.type)] for f in schema]))
    for g in range(pf.num_row_groups):
        table = pf.read_row_group(g, use_threads=False)
        digest.update(f'rg{g}:{table.num_rows}'.encode())
        for name in schema.names:
            values = table[name].to_numpy()
            digest.update(np.ascontiguousarray(values.astype(values.dtype.newbyteorder('<'))).tobytes())
    return digest.hexdigest()


def hash_files(root, names):
    root = Path(root)
    out = {}
    for name in sorted(names):
        path = root / name
        out[name] = {'sha256': file_sha256(path), 'bytes': path.stat().st_size, 'content_sha256': content_sha256(path)}
    return out


def content_id(files):
    return sha256_json({name: entry['content_sha256'] for name, entry in sorted(files.items())})


def write(root, manifest):
    with (Path(root) / MANIFEST).open('x') as f:
        f.write(json.dumps(manifest, indent=1, sort_keys=True, allow_nan=False) + '\n')


def load(root):
    return json.loads((Path(root) / MANIFEST).read_text())


class VerificationError(ValueError):
    pass


def verify(root, *, content=False):
    """Recompute every listed file's SHA-256 (and content digest if `content`) and compare with the manifest.
    Also refuses unlisted data files. Returns the manifest."""
    root = Path(root)
    manifest = load(root)
    if manifest.get('manifest_version') != MANIFEST_VERSION:
        raise VerificationError('unsupported manifest version')
    listed = manifest['files']
    present = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()} - {MANIFEST, BUILD_RECORD}
    if present != set(listed):
        raise VerificationError(f'unlisted or missing files: extra={sorted(present - set(listed))}, '
                                f'missing={sorted(set(listed) - present)}')
    for name, entry in listed.items():
        path = root / name
        if path.stat().st_size != entry['bytes'] or file_sha256(path) != entry['sha256']:
            raise VerificationError(f'{name}: file hash mismatch')
        if content and content_sha256(path) != entry['content_sha256']:
            raise VerificationError(f'{name}: content digest mismatch')
    if content_id(listed) != manifest['content_id']:
        raise VerificationError('content_id mismatch')
    return manifest
