"""Guard for the reserved final-test captures.

The final test group of the current app-group manifest is reserved for the
final evaluation. The file readers in `pipeline` call `check_not_reserved` so
that an old script cannot silently read those captures:
- `app_partitioning.app_batches` (used by `AppDisjointPartitions` and `AppGroups`),
- `parquet_replay.ParquetPartitions` (global-timestamp split of the sorted Parquet),
- `partitioning.load_timestamp_partitions` (legacy CSV loader).
`replay.replay` only re-batches data that is already in memory and is not
covered; neither is the teammate's standalone `drift_detection/drift_psi.py`.

Reading reserved captures needs an explicit opt-in: `allow_reserved=True` in
Python, or the environment variable CSE542_ALLOW_FINAL_TEST=1 (for example, to
reproduce historical v1 results, whose replay contained these captures before
they were reserved). The guard fails closed: if the manifest is missing, reads
are refused unless the opt-in is given.
"""
import json
import os
from functools import lru_cache
from pathlib import Path

RESERVE_MANIFEST = Path(__file__).resolve().parent.parent / 'splits' / 'app_groups_v3.json'
ALLOW_ENV = 'CSE542_ALLOW_FINAL_TEST'


class ReservedDataError(RuntimeError):
    """Raised when code would read reserved final-test captures without opting in."""


@lru_cache(maxsize=None)
def _reserved_from(path):
    path = Path(path)
    if not path.exists():
        raise ReservedDataError(
            f'reserve manifest {path} is missing, so reserved final-test captures cannot be excluded. '
            f'Restore it from Git, or opt in explicitly with allow_reserved=True or {ALLOW_ENV}=1.')
    data = json.loads(path.read_text())
    reserved = frozenset(data.get('groups', {}).get('final_test', ()))
    if not reserved:
        raise ReservedDataError(f'reserve manifest {path} has no final test group')
    return reserved


def reserved_captures():
    """Capture IDs in the final test group of the current manifest; raises if it is missing or empty."""
    return _reserved_from(str(RESERVE_MANIFEST))


def reading_allowed(allow=False):
    return bool(allow) or os.environ.get(ALLOW_ENV) == '1'


def check_not_reserved(app_ids, *, allow=False, context='this read'):
    """Raise ReservedDataError if `app_ids` include reserved captures and reading is not allowed."""
    if reading_allowed(allow):
        return
    hit = reserved_captures().intersection(app_ids)
    if hit:
        raise ReservedDataError(
            f'{context} would read {len(hit)} reserved final-test capture(s), e.g. {sorted(hit)[0]}. '
            f'These are reserved for the final evaluation ({RESERVE_MANIFEST.name}). Use an app-group file '
            f'whose groups exclude them, or opt in explicitly with allow_reserved=True or {ALLOW_ENV}=1 '
            '(for example to reproduce historical v1 results).')
