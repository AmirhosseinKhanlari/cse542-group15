"""Workload specification: validation, defaults and canonical form.

A spec fully determines a workload together with the source file and the generator code. Days are the only time
unit the CESNET-TLS22 XS file provides (no timestamps; within-day row order is `ID` order, which is not arrival
order: docs/plans/pipeline-ablation-architecture.md section 1.3). Within-day replay order is therefore a *synthetic*
keyed permutation by default.

Row keys are M2-compatible: key(day, position) = `cesnet_tls22_prepare.row_keys(index of day in its week, position,
seed + week number)`. With the default weeks this reproduces the M2 reference (W-2021-40, seed) and query
(W-2021-41, seed + 1) hash ranks exactly, which the differential tests rely on.
"""
import copy
import hashlib
import json
import re
from pathlib import Path

from experiments import cesnet_tls22_prepare as prep

SPEC_VERSION = 1
ROLES = ('TRAIN', 'CAL', 'HOLD', 'STREAM')
REQUIRED_ROLES = ('TRAIN', 'STREAM')
ORDERS = ('keyed_permutation', 'source_order')
SCENARIOS = ('natural', 'app_holdout')
TASKS = ('APP', 'CATEGORY')
DAY = re.compile(r'^D\d{8}$')

DEFAULTS = {
    'spec_version': SPEC_VERSION,
    'dataset': {'name': 'cesnet-tls22', 'variant': 'XS', 'source_sha256': None},
    'seed': 20261127,                                   # M2 sample seed (W-41 uses seed + 1, the M2 query seed)
    'weeks': [list(prep.TRAIN_DAYS), list(prep.TEST_DAYS)],
    'order': 'keyed_permutation',
    'roles': {},
    'edges': {'start': 0, 'rows': 100_000},      # EDGE = TRAIN ranks [start, start + rows)
    'reference': {'rows': 100_000},
    'scenario': {'kind': 'natural'},
    'batches': {'flows': 1000},
    'labels': {'per_batch': 50, 'delay_batches': 10, 'seed': 20261128},
    'chunk_rows': prep.CHUNK_ROWS,
    'bucket_rows': 65_536,
    'placeholders': [],
}
APP_HOLDOUT_DEFAULTS = {'folds': 5, 'fold': 0, 'seed': 20261128, 'onset_day': None}


class SpecError(ValueError):
    pass


def canonical(obj):
    """Canonical JSON bytes (sorted keys, no whitespace, no NaN)."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha256_json(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def _int(name, value, lo=0, allow_none=False):
    if value is None and allow_none:
        return
    if not isinstance(value, int) or isinstance(value, bool) or value < lo:
        raise SpecError(f'{name} must be an integer >= {lo}' + (' or null' if allow_none else ''))


def _fraction(name, value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 < value < 1:
        raise SpecError(f'{name} must be in (0, 1)')


def resolve(raw):
    """Defaults + validation. Returns a new dict; raises SpecError."""
    spec = _merge(DEFAULTS, raw)
    if spec['spec_version'] != SPEC_VERSION:
        raise SpecError(f'spec_version must be {SPEC_VERSION}')
    unknown = set(spec) - set(DEFAULTS) - {'name', 'description'}
    if unknown:
        raise SpecError(f'unknown spec keys: {sorted(unknown)}')
    if spec['order'] not in ORDERS:
        raise SpecError(f'order must be one of {ORDERS}')
    _int('seed', spec['seed'])
    weeks = spec['weeks']
    week_days = [d for week in weeks for d in week]
    if len(week_days) != len(set(week_days)) or not all(DAY.match(d) for d in week_days):
        raise SpecError('weeks must list distinct DYYYYMMDD day names')
    roles = spec['roles']
    if set(roles) - set(ROLES):
        raise SpecError(f'roles must be among {ROLES}')
    for name in REQUIRED_ROLES:
        if name not in roles:
            raise SpecError(f'role {name} is required')
    seen = {}
    for name, role in roles.items():
        role.setdefault('cap', None)
        allowed = {'days', 'cap'} | ({'null_fraction'} if name == 'HOLD' else set()) | (
            {'eligible_fraction'} if name == 'STREAM' else set())
        if set(role) - allowed:
            raise SpecError(f'{name}: unknown keys {sorted(set(role) - allowed)}')
        days = role.get('days')
        if not days or not isinstance(days, list) or len(days) != len(set(days)):
            raise SpecError(f'{name}.days must be a nonempty list of distinct days')
        for day in days:
            if day not in week_days:
                raise SpecError(f'{name}: day {day} is not in any week (row keys need a week)')
            if day in seen:
                raise SpecError(f'day {day} is in both {seen[day]} and {name}; roles must be day-disjoint')
            seen[day] = name
        role['days'] = sorted(days)
        _int(f'{name}.cap', role['cap'], 1, allow_none=True)
    if 'HOLD' in roles:
        roles['HOLD'].setdefault('null_fraction', 0.5)
        _fraction('HOLD.null_fraction', roles['HOLD']['null_fraction'])
    roles['STREAM'].setdefault('eligible_fraction', 0.5)
    _fraction('STREAM.eligible_fraction', roles['STREAM']['eligible_fraction'])
    earlier = [d for name, r in roles.items() if name != 'STREAM' for d in r['days']]
    if earlier and min(roles['STREAM']['days']) <= max(earlier):
        raise SpecError('every STREAM day must be later than every other role day (temporal order)')
    train_cap = roles['TRAIN']['cap']
    _int('edges.start', spec['edges']['start'])
    for key in ('edges', 'reference'):
        _int(f'{key}.rows', spec[key]['rows'], 1)
        end = spec[key]['rows'] + spec[key].get('start', 0)
        if train_cap is not None and end > train_cap:
            raise SpecError(f'{key} ranks must lie within TRAIN.cap ({key} rows are TRAIN hash ranks)')
    scenario = spec['scenario']
    if scenario.get('kind') not in SCENARIOS:
        raise SpecError(f'scenario.kind must be one of {SCENARIOS}')
    if scenario['kind'] == 'app_holdout':
        spec['scenario'] = scenario = _merge(APP_HOLDOUT_DEFAULTS, scenario)
        _int('scenario.folds', scenario['folds'], 2)
        _int('scenario.fold', scenario['fold'])
        _int('scenario.seed', scenario['seed'])
        if scenario['fold'] >= scenario['folds']:
            raise SpecError('scenario.fold must be < scenario.folds')
        if scenario['onset_day'] not in roles['STREAM']['days']:
            raise SpecError('scenario.onset_day must be a STREAM day')
    elif set(scenario) != {'kind'}:
        raise SpecError('a natural scenario takes no further keys')
    _int('batches.flows', spec['batches']['flows'], 1)
    labels = spec['labels']
    _int('labels.per_batch', labels['per_batch'])
    _int('labels.delay_batches', labels['delay_batches'], 1)       # predicted before any of its labels exist
    _int('labels.seed', labels['seed'])
    _int('chunk_rows', spec['chunk_rows'], 1)
    _int('bucket_rows', spec['bucket_rows'], 1)
    if spec['bucket_rows'] < spec['batches']['flows']:
        raise SpecError('bucket_rows must be at least batches.flows')
    if not isinstance(spec['placeholders'], list):
        raise SpecError('placeholders must be a list')
    return spec


def load(path):
    """Load a YAML or JSON spec file and resolve it."""
    text = Path(path).read_text()
    if str(path).endswith(('.yaml', '.yml')):
        import yaml
        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)
    return resolve(raw)


def identity(spec):
    """The part of the resolved spec that determines content (everything; tuning fields included)."""
    return {k: v for k, v in spec.items() if k not in ('description',)}
