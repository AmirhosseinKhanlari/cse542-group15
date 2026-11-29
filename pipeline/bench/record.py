"""Run-record schema (version 1), explicit missing values, validation and reading.

A metric that does not apply to an arm, or could not be measured, is never a number: it is
`{"na": "not_applicable", "reason": ...}` or `{"na": "unavailable", "reason": ...}`. Aggregation keeps the marker
and never averages it as zero.

Every run record has these sections (docs/developer/experiment-framework.md has the field list):
- `cell`: matrix, cell id, family, arm, axes;
- `status`: state (complete / failed / refused / incomplete), verified, correctness checks, error;
- `reproducibility`: git, resolved configuration and its hash, seeds, workload, schema, model, host, software,
  executor;
- `boundaries`: what each phase includes;
- `correctness`: checks only (never timings);
- `offline`: workload build and model training measurements (reused artifacts say so);
- `online`: replay measurements;
- `quality`, `adaptation`, `retrieval`, `cost`: as applicable.
"""
import json
from pathlib import Path

SCHEMA_VERSION = 1
STATES = ('complete', 'failed', 'refused', 'incomplete')
RUN_RECORD = 'run.json'
SECTIONS = ('cell', 'status', 'reproducibility', 'boundaries', 'correctness', 'offline', 'ingestion', 'online', 'memory',
            'quality', 'adaptation', 'retrieval', 'cost')

BOUNDARIES = {
    'P0_workload_build': 'generator process: label scan, selection, shard writing, edge fit, checks, hashing; '
                         'offline, amortized over every run that uses the workload',
    'P2_train': 'training process: TRAIN read + forest fit + budget check; offline, shared by arms using the model',
    'verify': 'workload file-hash verification before replay; correctness overhead, not online time',
    'P5_load': 'model load and stream reader setup in the online process; includes the preload of the '
               'materialized_memory and raw_memory ingestion strategies',
    'P6_warmup': 'first warmup_batches batches; processed and recorded, excluded from steady state',
    'P3_calibrate': 'monitor calibration process (drift arms only): REF reference, CAL thresholds, HOLD-null check; offline',
    'P7_online': 'steady-state replay: read + inference + prediction sink per batch (closed loop); with a monitor, '
                 'label flow or retraining also their spans',
    'P7_update': 'synchronous retraining inside P7 (M4): selection, materialization, candidate fit, budget check, '
                 'validation, publication, swap and monitor recalibration; no flow is classified meanwhile '
                 '(the update span and the batch-latency maximum)',
    'P9_evaluate': 'post-hoc evaluation process: label join and metrics; never part of online time',
}


def na(reason):
    return {'na': 'not_applicable', 'reason': reason}


def unavailable(reason):
    return {'na': 'unavailable', 'reason': reason}


def is_missing(value):
    return isinstance(value, dict) and value.get('na') in ('not_applicable', 'unavailable')


def validate(record):
    """List of problems (empty when the record is well formed)."""
    problems = []
    if record.get('schema_version') != SCHEMA_VERSION:
        problems.append('schema_version')
    if record.get('record_kind') != 'run':
        problems.append('record_kind')
    for section in SECTIONS:
        if section not in record:
            problems.append(f'missing section {section}')
    status = record.get('status', {})
    if status.get('state') not in STATES:
        problems.append('status.state')
    if not isinstance(status.get('verified'), bool):
        problems.append('status.verified')
    if status.get('state') == 'complete':
        repro = record.get('reproducibility', {})
        for key in ('git', 'config_sha256', 'seeds', 'workload', 'host', 'software'):
            if key not in repro:
                problems.append(f'reproducibility.{key}')

    def walk(value, path):
        if isinstance(value, dict) and not is_missing(value):
            for k, v in value.items():
                walk(v, f'{path}.{k}')
        elif isinstance(value, float) and value != value:
            problems.append(f'NaN at {path}; use unavailable()')
    walk(record, '')
    return problems


def write(path, record):
    problems = validate(record)
    if problems:
        raise ValueError(f'invalid run record: {problems}')
    Path(path).write_text(json.dumps(record, indent=1, sort_keys=True, allow_nan=False) + '\n')


def read_runs(*roots):
    """Yield (path, record) for every run.json under the roots (partial `.…partial-*` directories skipped)."""
    for root in roots:
        for path in sorted(Path(root).rglob(RUN_RECORD)):
            if any(part.startswith('.') and 'partial' in part for part in path.parts):
                continue
            try:
                yield path, json.loads(path.read_text())
            except (OSError, ValueError) as exc:
                yield path, {'record_kind': 'unreadable', 'error': repr(exc)}
