"""Content-addressed cache for the update experiments (see docs/developer/caching.md).

The update experiments spend most of their time fitting full-retrain forests, loading the 1.2 GB base
forest and scoring flows. All of this is deterministic: a forest is fixed by its estimator settings and
its exact training rows, and a prediction by the model and the exact rows scored. This module stores such
results under keys that are SHA-256 hashes of everything they depend on, so a lookup can only find an
entry computed from identical inputs:

- `array_digest` hashes an array's dtype, shape and bytes (row order included);
- `source_digest` hashes the source code that turns the inputs into the result, so editing that code
  makes earlier entries unreachable;
- `library_versions` (Python, numpy, scikit-learn, scipy, machine) is part of every model and prediction key.

Nothing is looked up by name, date or run. Entries are written to a temporary file in the target directory
and renamed into place, so a crashed run never leaves a partial entry under a real key. An entry that
cannot be read counts as a miss and is rewritten.

Modes: 'use' (read and write; the default), 'refresh' (recompute everything and overwrite entries), 'off'
(no reads and no writes; every model is loaded or fitted as without a cache). Choose with an experiment's
--cache option or the CSE542_CACHE environment variable. The cache lives in `cache/` at the repository
root (CSE542_CACHE_DIR overrides it), is Git-ignored, and can be deleted at any time.

Run `python3 -m pipeline.run_cache` to see its size, or `python3 -m pipeline.run_cache --clear` to delete it.
"""
import argparse
import functools
import hashlib
import inspect
import json
import os
import platform
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

FORMAT = 1                      # bump when the meaning of a key or of a stored entry changes
MODES = ('use', 'refresh', 'off')
MODE_ENV, ROOT_ENV = 'CSE542_CACHE', 'CSE542_CACHE_DIR'
DEFAULT_ROOT = Path(__file__).resolve().parent.parent / 'cache'


def array_digest(array):
    """SHA-256 of an array's dtype, shape and bytes in C order."""
    a = np.ascontiguousarray(array)
    if a.dtype.hasobject:
        raise TypeError('object arrays have no stable bytes; hash a numeric or string representation instead')
    digest = hashlib.sha256(f'{a.dtype.str}|{a.shape}|'.encode())
    digest.update(a.reshape(-1).view(np.uint8) if a.size else b'')
    return digest.hexdigest()


def source_digest(*objects):
    """SHA-256 of the source code of functions, classes or modules."""
    digest = hashlib.sha256()
    for obj in objects:
        digest.update(inspect.getsource(obj).encode())
    return digest.hexdigest()


@functools.lru_cache(maxsize=None)
def _versions():
    import scipy
    import sklearn
    return (('python', platform.python_version()), ('numpy', np.__version__), ('scikit-learn', sklearn.__version__),
            ('scipy', scipy.__version__), ('machine', platform.machine()), ('system', platform.system()))


def library_versions():
    """Versions that can change fitted forests or their predictions."""
    return dict(_versions())


def key_for(kind, parts):
    """SHA-256 of a canonical JSON of `parts`. Raises TypeError if a part is not plain JSON."""
    text = json.dumps({'kind': kind, 'format': FORMAT, 'parts': parts}, sort_keys=True, separators=(',', ':'),
                      allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


class RunCache:
    """Arrays (.npy) and small records (.json) stored under content-addressed keys."""

    def __init__(self, root=None, mode=None):
        mode = mode or os.environ.get(MODE_ENV) or 'use'
        if mode not in MODES:
            raise ValueError(f'cache mode must be one of {MODES}, not {mode!r}')
        self.mode = mode
        self.root = Path(root or os.environ.get(ROOT_ENV) or DEFAULT_ROOT)
        self.counts = Counter()

    @property
    def enabled(self):
        return self.mode != 'off'

    @property
    def reads(self):
        return self.mode == 'use'

    def _path(self, kind, key, suffix):
        return self.root / kind / key[:2] / f'{key}{suffix}'

    def get_array(self, kind, key, length=None):
        """The stored array, or None (missing, unreadable, wrong length, or the mode does not read)."""
        if not self.reads:
            return None
        try:
            value = np.load(self._path(kind, key, '.npy'), allow_pickle=False)
        except FileNotFoundError:
            self.counts[f'{kind} miss'] += 1
            return None
        except (OSError, ValueError, EOFError):
            self.counts[f'{kind} unreadable'] += 1
            return None
        if length is not None and len(value) != length:
            self.counts[f'{kind} unreadable'] += 1
            return None
        self.counts[f'{kind} hit'] += 1
        return value

    def put_array(self, kind, key, value):
        if self.enabled:
            self._write(self._path(kind, key, '.npy'), lambda stream: np.save(stream, value, allow_pickle=False))
            self.counts[f'{kind} write'] += 1

    def get_record(self, kind, key):
        """The stored record (a dict), or None."""
        if not self.reads:
            return None
        try:
            record = json.loads(self._path(kind, key, '.json').read_text())
        except FileNotFoundError:
            self.counts[f'{kind} miss'] += 1
            return None
        except (OSError, ValueError):
            self.counts[f'{kind} unreadable'] += 1
            return None
        if not isinstance(record, dict) or record.pop('key', None) != key:
            self.counts[f'{kind} unreadable'] += 1
            return None
        self.counts[f'{kind} hit'] += 1
        return record

    def put_record(self, kind, key, record):
        if self.enabled:
            text = json.dumps({**record, 'key': key}, indent=1, sort_keys=True) + '\n'
            self._write(self._path(kind, key, '.json'), lambda stream: stream.write(text.encode()))
            self.counts[f'{kind} write'] += 1

    def _write(self, path, write):
        """Write to a temporary file in the same directory, then rename it into place (atomic on POSIX)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=path.parent, prefix='.tmp-', suffix=path.suffix)
        try:
            with os.fdopen(handle, 'wb') as stream:
                write(stream)
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def summary(self):
        return {'mode': self.mode, 'root': str(self.root), 'counts': dict(sorted(self.counts.items()))}


def disk_usage(root):
    """{kind: (files, bytes)} under a cache root."""
    usage = {}
    root = Path(root)
    if root.is_dir():
        for kind in sorted(p for p in root.iterdir() if p.is_dir()):
            files = [p for p in kind.rglob('*') if p.is_file()]
            usage[kind.name] = (len(files), sum(p.stat().st_size for p in files))
    return usage


def main():
    parser = argparse.ArgumentParser(description='Show or clear the experiment cache.')
    parser.add_argument('--root', default=os.environ.get(ROOT_ENV) or str(DEFAULT_ROOT))
    parser.add_argument('--clear', action='store_true', help='delete the whole cache directory')
    args = parser.parse_args()
    root = Path(args.root)
    if args.clear:
        if root.exists():
            shutil.rmtree(root)
        print(f'deleted {root}')
        return
    usage = disk_usage(root)
    for kind, (files, size) in usage.items():
        print(f'{kind}: {files:,} files, {size / 2**20:,.1f} MiB')
    total = sum(size for _, size in usage.values())
    print(f'total: {total / 2**20:,.1f} MiB in {root}')


if __name__ == '__main__':
    main()
