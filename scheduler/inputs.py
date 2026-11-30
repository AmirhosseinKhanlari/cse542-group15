"""Staging of hash-pinned inputs (datasets, models, executables) onto a worker.

Input kinds (plan ``inputs``; destinations are repository-relative and must lie under ``results/``, which Git
ignores, so staging never dirties the pinned checkout):

* ``recipe``: a recipe of the shared dataset repository (``s3://cse542-g15/datasets/cesnet-tls22/v1/...``,
  published by the retrieval workstream). The recipe's SHA-256 is pinned; it lists ``{name: {key, sha256, bytes}}``
  and every file is checked against it. A pipeline workload recipe restores the workload directory exactly.
* ``files``: a prefix holding ``SHA256SUMS`` and the files it lists; the SHA-256 of ``SHA256SUMS`` is pinned.
* ``object``: one object; its SHA-256 is pinned. Optional ``mode`` and ``elf_machine`` (for example ``X86-64``,
  checked by parsing the ELF header's ``e_machine`` field, as ``readelf -h`` reports it; no binutils needed on
  the worker) for native executables.

Downloads go to a sibling staging directory and are renamed into place only after every hash matches. An existing
destination is reused only if it verifies; a conflicting one is an error, never overwritten.
"""
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from scheduler import protocol as p
from scheduler.store import open_store, split_s3

KINDS = ('recipe', 'files', 'object')


class StagingError(RuntimeError):
    pass


# readelf -h "Machine:" names accepted by ``elf_machine`` -> ELF e_machine values (System V gABI).
ELF_MACHINES = {'X86-64': 62, 'AArch64': 183}


def elf_machine_matches(path, expected):
    """True if ``path`` is an ELF file whose ``e_machine`` is ``expected`` (a readelf name, e.g. ``X86-64``)."""
    if expected not in ELF_MACHINES:
        raise StagingError(f'unsupported elf_machine {expected!r}; known: {sorted(ELF_MACHINES)}')
    with open(path, 'rb') as handle:
        header = handle.read(20)
    if len(header) < 20 or header[:4] != b'\x7fELF' or header[5] not in (1, 2):
        return False
    machine = int.from_bytes(header[18:20], 'little' if header[5] == 1 else 'big')
    return machine == ELF_MACHINES[expected]


def validate(name, spec):
    if spec.get('kind') not in KINDS:
        raise ValueError(f'input {name}: kind must be one of {KINDS}')
    if not str(spec.get('uri', '')).startswith('s3://'):
        raise ValueError(f'input {name}: uri must be an s3:// URI')
    if len(str(spec.get('sha256', ''))) != 64:
        raise ValueError(f'input {name}: sha256 (64 hex digits) is required')
    dest = Path(str(spec.get('dest', '')))
    if dest.is_absolute() or '..' in dest.parts or dest.parts[:1] != ('results',):
        raise ValueError(f'input {name}: dest must be a relative path under results/')
    return spec


_STORES = {}


def _fetch(uri, local):
    bucket, key = split_s3(uri)
    store = _STORES.setdefault(bucket, open_store(f's3://{bucket}'))     # one client per bucket
    if not store.get_file(key, local):
        raise StagingError(f'missing object {uri}')


def _listing(spec, scratch):
    """{relative name: (s3 uri, sha256, bytes or None)} after verifying the pinned index object."""
    kind, uri = spec['kind'], spec['uri']
    if kind == 'object':
        return {Path(spec['dest']).name: (uri, spec['sha256'], spec.get('bytes'))}, None
    index = scratch / ('recipe.json' if kind == 'recipe' else p.SUMS)
    _fetch(uri if kind == 'recipe' else uri.rstrip('/') + '/' + p.SUMS, index)
    if p.sha256_file(index) != spec['sha256']:
        raise StagingError(f"{uri}: index SHA-256 differs from the pinned {spec['sha256']}")
    bucket, _ = split_s3(uri)
    if kind == 'recipe':
        recipe = json.loads(index.read_text())
        files = {}
        for name, obj in recipe['files'].items():
            p.safe_relative(name)
            files[name] = (f"s3://{bucket}/{obj['key']}", obj['sha256'], obj.get('bytes'))
        return files, index
    files = {name: (uri.rstrip('/') + '/' + name, digest, None)
             for name, digest in p.parse_sums(index.read_text()).items()}
    return files, index


def _verify_tree(root, files, exact):
    present = {path.relative_to(root).as_posix() for path in root.rglob('*') if path.is_file()}
    if exact and present != set(files):
        return False
    return all((root / name).is_file() and p.sha256_file(root / name) == digest for name, (_, digest, _) in files.items())


def stage(name, spec, repo):
    """Place one input at repo/dest; returns a provenance record (timings, bytes, reuse)."""
    validate(name, spec)
    started = time.perf_counter()
    dest = Path(repo) / spec['dest']
    dest.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f'.{dest.name}.staging-', dir=dest.parent))
    try:
        files, index = _listing(spec, scratch)
        record = {'name': name, 'kind': spec['kind'], 'uri': spec['uri'], 'sha256': spec['sha256'],
                  'dest': spec['dest'], 'files': len(files)}
        single = spec['kind'] == 'object'
        if dest.exists():
            ok = (dest.is_file() and p.sha256_file(dest) == spec['sha256']) if single else \
                (dest.is_dir() and _verify_tree(dest, files, exact=spec['kind'] == 'recipe'))
            if not ok:
                raise StagingError(f'{dest} exists and does not match input {name}; refusing to overwrite')
            record.update(reused=True, bytes=dest.stat().st_size if single else
                          sum((dest / n).stat().st_size for n in files))
        else:
            payload = scratch / 'payload'
            total = 0
            for rel, (uri, digest, size) in sorted(files.items()):
                target = payload / rel if not single else payload
                _fetch(uri, target)
                if p.sha256_file(target) != digest or (size is not None and target.stat().st_size != size):
                    raise StagingError(f'{uri}: downloaded bytes do not match the pinned SHA-256')
                total += target.stat().st_size
            if single:
                if spec.get('elf_machine'):
                    if not elf_machine_matches(payload, spec['elf_machine']):
                        raise StagingError(f"{name}: ELF machine is not {spec['elf_machine']}")
                if spec.get('mode'):
                    os.chmod(payload, int(str(spec['mode']), 8))
            os.rename(payload, dest)
            if index is not None and spec['kind'] == 'recipe':
                # The recipe sidecar sits next to (not inside) the directory: the workload manifest is a closed set.
                shutil.copyfile(index, dest.parent / f'{dest.name}.repository-recipe.json')
            record.update(reused=False, bytes=total)
        record['seconds'] = time.perf_counter() - started
        record['verified'] = True
        return record
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
