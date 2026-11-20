"""Guard for the reserved final-test captures.

The final test group of the current app-group manifest is reserved for the
final evaluation. Every row reader in `pipeline` (app-filtered batches and the
global-timestamp replay) calls `check_not_reserved` so that an old script
cannot silently read those captures. Reading them needs an explicit opt-in:
`allow_reserved=True` in Python, or the environment variable
CSE542_ALLOW_FINAL_TEST=1 (for example, to reproduce historical v1 results,
whose replay contained these captures before they were reserved).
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
        return frozenset()
    data = json.loads(path.read_text())
    return frozenset(data.get('groups', {}).get('final_test', ()))


def reserved_captures():
    """Capture IDs in the final test group of the current manifest (empty if it is missing)."""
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
