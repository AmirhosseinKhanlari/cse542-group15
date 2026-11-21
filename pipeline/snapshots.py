"""Completed-run snapshots for the update experiments (see docs/developer/caching.md).

An experiment writes its outputs into a temporary directory next to the requested output directory and
renames it into place only after the run has finished, so an output directory always holds a complete run.
A snapshot is a record, not a checkpoint: an interrupted run leaves only its `.NAME.partial-*` directory,
which is never resumed or read and can be deleted.

`snapshot.json` identifies the run:
- the experiment, command line and creation time;
- the configuration files (path and SHA-256), the resolved configuration and the seeds;
- the inputs (dataset, app groups, base model) by SHA-256;
- the code: Git commit, whether the working tree was dirty, and the SHA-256 of every source file;
- library versions, and the cache mode and counts;
- `experiment_key`, a SHA-256 over the experiment, resolved configuration, inputs, source files and
  libraries. Snapshots with the same key ran identical code on identical inputs, so everything except
  timings must be identical;
- the SHA-256 and size of every other file in the snapshot.

`python3 -m pipeline.snapshots compare A B` checks that two snapshots (or older results directories) have
the same results: per-batch outputs, summaries and saved arrays, ignoring timings, cache statistics and
provenance. It exits with status 1 if a result differs.
"""
import argparse
import json
import math
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pipeline.provenance import REPO, code_version, file_sha256
from pipeline.run_cache import key_for, library_versions

FORMAT = 1
MANIFEST = 'snapshot.json'
SOURCE_DIRS = ('pipeline', 'experiments', 'drift_detection')
# Keys whose values are measurements of this run or describe how it ran, not results.
VOLATILE = frozenset({'seconds', 'wall_seconds', 'timing', 'runtime_seconds', 'peak_rss_bytes',
                      'process_peak_rss_bytes_so_far', 'detector_initial_calibration_seconds',
                      'detector_recalibration_seconds', 'cache', 'fits', 'provenance'})
NOT_COMPARED = frozenset({MANIFEST, 'report.md'})          # the report repeats the summary, with timings


def begin(output):
    """A new temporary directory for a run whose snapshot will be `output` (which must not exist)."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'{output} exists; choose a new output directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'.{output.name}.partial-', dir=output.parent))
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(work, 0o777 & ~umask)                         # mkdtemp creates it private (0700)
    return work


def source_hashes():
    """{relative path: SHA-256} of every Python source file of the pipeline and experiments."""
    files = sorted(p for d in SOURCE_DIRS for p in (REPO / d).rglob('*.py') if '__pycache__' not in p.parts)
    return {str(p.relative_to(REPO)): file_sha256(p) for p in files}


def _libraries():
    import joblib
    import pandas
    import pyarrow
    return {**library_versions(), 'pandas': pandas.__version__, 'pyarrow': pyarrow.__version__,
            'joblib': joblib.__version__, 'platform': platform.platform()}


def finish(work, output, *, experiment, configs, resolved, seeds, inputs, cache=None):
    """Write `snapshot.json` into `work` and rename it to `output`. Returns the manifest.

    configs: {name: path}; resolved: the resolved configuration (plain JSON); seeds: {name: value};
    inputs: {name: {'path': ..., 'sha256': ...}}."""
    work, output = Path(work), Path(output)
    code = {**code_version(), 'files': source_hashes()}
    libraries = _libraries()
    identity = {'experiment': experiment, 'resolved_config': resolved,
                'inputs': {name: value['sha256'] for name, value in sorted(inputs.items())},
                'code_files': code['files'], 'libraries': {k: v for k, v in libraries.items() if k != 'platform'}}
    manifest = {
        'format': FORMAT, 'experiment': experiment, 'experiment_key': key_for('experiment', identity),
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'command': sys.argv,
        'configs': {name: {'path': str(path), 'sha256': file_sha256(path)} for name, path in configs.items()},
        'resolved_config': resolved, 'seeds': seeds, 'inputs': inputs, 'code': code, 'libraries': libraries,
        'cache': cache.summary() if cache is not None else None,
        'files': {p.name: {'sha256': file_sha256(p), 'bytes': p.stat().st_size}
                  for p in sorted(work.iterdir()) if p.is_file() and p.name != MANIFEST},
    }
    (work / MANIFEST).write_text(json.dumps(manifest, indent=1) + '\n')
    if output.exists():
        raise FileExistsError(f'{output} appeared during the run; the completed run is in {work}')
    os.rename(work, output)
    return manifest


# ----- comparison ------------------------------------------------------------------

def _same_number(a, b):
    return isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)


def _diff_json(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b), key=str):
            if key in VOLATILE:
                continue
            if key not in a or key not in b:
                out.append(f'{path}.{key}: only in {"B" if key not in a else "A"}')
            else:
                _diff_json(a[key], b[key], f'{path}.{key}', out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f'{path}: {len(a)} items against {len(b)}')
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                _diff_json(x, y, f'{path}[{i}]', out)
    elif a != b and not _same_number(a, b):
        out.append(f'{path}: {a!r} against {b!r}')


def compare(a, b):
    """(differences, notes) between the results in two snapshot or results directories."""
    a, b = Path(a), Path(b)
    names_a = {p.name for p in a.iterdir() if p.is_file()} - NOT_COMPARED
    names_b = {p.name for p in b.iterdir() if p.is_file()} - NOT_COMPARED
    differences, notes = [], [f'{name}: only in {"A" if name in names_a else "B"}' for name in sorted(names_a ^ names_b)]
    for name in sorted(names_a & names_b):
        pa, pb = a / name, b / name
        if pa.suffix == '.json':
            _diff_json(json.loads(pa.read_text()), json.loads(pb.read_text()), name, differences)
        elif pa.suffix == '.npz':
            with np.load(pa, allow_pickle=False) as xa, np.load(pb, allow_pickle=False) as xb:
                for key in sorted(set(xa.files) | set(xb.files)):
                    if key not in xa.files or key not in xb.files:
                        notes.append(f'{name}:{key}: only in {"B" if key not in xa.files else "A"}')
                    elif xa[key].dtype != xb[key].dtype or not np.array_equal(xa[key], xb[key]):
                        differences.append(f'{name}:{key}: arrays differ')
        elif pa.read_bytes() != pb.read_bytes():
            differences.append(f'{name}: contents differ')
    return differences, notes


def main():
    parser = argparse.ArgumentParser(description='Compare the results in two experiment snapshots.')
    sub = parser.add_subparsers(dest='command', required=True)
    cmp_ = sub.add_parser('compare', help='same results, ignoring timings, cache statistics and provenance?')
    cmp_.add_argument('a')
    cmp_.add_argument('b')
    cmp_.add_argument('--limit', type=int, default=40, help='differences to print')
    args = parser.parse_args()
    differences, notes = compare(args.a, args.b)
    for note in notes:
        print(f'note: {note}')
    for line in differences[:args.limit]:
        print(f'DIFFERENT: {line}')
    if len(differences) > args.limit:
        print(f'... and {len(differences) - args.limit} more')
    print('identical results' if not differences else f'{len(differences)} differences')
    sys.exit(1 if differences else 0)


if __name__ == '__main__':
    main()
