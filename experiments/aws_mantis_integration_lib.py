"""Shared configuration, matrix, ordering, hashing and metrics helpers.

The single-instance Mantis benchmark deliberately has one source of truth: ``configs/mantis-aws-ab.yaml``.
The runner (``bench.py``), the epoch runner (``epoch.py``) and the comparator (``compare.py``) all use the
helpers here so a change to the matrix cannot silently diverge between them.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
from typing import Any, Iterable

import yaml

SCHEMA_VERSION = 1
SUPPORTED_BACKENDS = ('C', 'Ck', 'Mt')
SUPPORTED_FEATURE_SETS = ('A', 'B')
PHASES = ('warmup', 'measured')
GIB = 2 ** 30


class ConfigError(ValueError):
    """The configuration or an input does not satisfy the benchmark contract."""


class UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys instead of silently keeping the last one."""

    def construct_mapping(self, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in mapping:
                line = key_node.start_mark.line + 1
                raise ConfigError(f'duplicate key {key!r} at line {line}')
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        config = yaml.load(path.read_text(), Loader=UniqueKeyLoader)
    except ConfigError:
        raise
    except yaml.YAMLError as error:
        raise ConfigError(f'{path}: invalid YAML: {error}') from error
    if not isinstance(config, dict):
        raise ConfigError(f'{path}: expected a mapping')
    validate_config(config)
    return config


def _require(mapping: dict[str, Any], keys: Iterable[str], where: str) -> None:
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ConfigError(f'{where}: missing {", ".join(missing)}')


SCALABILITY_ARMS = ('ck', 'ck-stream', 'packed', 'plain', 'rrr')


def _validate_run(run: dict[str, Any]) -> None:
    _require(run, ('region', 'availability_zone', 'instance_type', 'ami', 'subnet', 'security_group',
                   'root_volume_gib', 'root_volume_type', 'root_volume_iops',
                   'root_volume_throughput_mib_s', 'root_volume_encrypted', 'delete_on_termination',
                   'max_runtime_minutes', 'max_cost_usd', 'hourly_price_usd', 's3_bucket', 's3_prefix',
                   'launch_enabled', 'project_tag', 'termination_grace_minutes'), 'run')
    if any(not math.isfinite(run[k]) or run[k] <= 0 for k in ('max_runtime_minutes', 'max_cost_usd', 'hourly_price_usd')):
        raise ConfigError('run time, cost and price limits must be positive')
    allowance = run.get('ancillary_allowance_usd', 0.0)
    if not math.isfinite(allowance) or allowance < 0:
        raise ConfigError('ancillary allowance must be finite and nonnegative')
    if not math.isfinite(run['termination_grace_minutes']) or run['termination_grace_minutes'] < 0:
        raise ConfigError('run.termination_grace_minutes must be >= 0')
    if run['root_volume_type'] != 'gp3' or not run['delete_on_termination'] or not run['root_volume_encrypted']:
        raise ConfigError('requires encrypted delete-on-termination gp3')
    if type(run['launch_enabled']) is not bool:
        raise ConfigError('invalid launch gate')
    if not run['s3_bucket'] or not run['s3_prefix']:
        raise ConfigError('run.s3_bucket and run.s3_prefix must be set')


def validate_scalability_config(config: dict[str, Any]) -> None:
    """Retrieval scalability benchmark (experiments/cesnet-tls22/shared/scal_guest.py): dataset recipes, not packages."""
    run, bench = config.get('run'), config.get('benchmark')
    if not isinstance(run, dict) or not isinstance(bench, dict):
        raise ConfigError('run and benchmark must be mappings')
    _validate_run(run)
    _require(bench, ('dataset', 'sizes', 'feature_sets', 'arms', 'ks', 'reps', 'query', 'chunk_rows', 'mantis_batch',
                     'arm_memory_max_mib', 'phase_timeout_seconds'), 'benchmark')
    dataset = bench['dataset']
    _require(dataset, ('root', 'release', 'recipes'), 'benchmark.dataset')
    sizes = bench['sizes']
    if not sizes or sizes != sorted(set(sizes)) or any(not isinstance(n, int) or n <= 0 for n in sizes):
        raise ConfigError('benchmark.sizes must be ascending unique positive integers')
    extra = {k: bench[k] for k in ('cap_sweep', 'batch_sweep', 'diagnostics') if bench.get(k)}
    needed = set(sizes)
    for name, sec in extra.items():
        _require(sec, ('feature_sets', 'arms', 'query'), f'benchmark.{name}')
        sec_sizes = sec.get('sizes') or [sec.get('size')]
        if any(not isinstance(n, int) for n in sec_sizes):
            raise ConfigError(f'benchmark.{name} needs size or sizes')
        needed |= set(sec_sizes)
        if set(sec['arms']) - set(SCALABILITY_ARMS) or set(sec['feature_sets']) - set(SUPPORTED_FEATURE_SETS):
            raise ConfigError(f'benchmark.{name} arms or feature sets are invalid')
        _require(sec['query'], ('warmup', 'singles') + (() if name == 'batch_sweep' else ('window',)),
                 f'benchmark.{name}.query')
    if 'cap_sweep' in extra and (not extra['cap_sweep'].get('caps_mib')
                                 or any(not isinstance(c, int) or c <= 0 for c in extra['cap_sweep']['caps_mib'])):
        raise ConfigError('benchmark.cap_sweep.caps_mib must be positive integers')
    if 'batch_sweep' in extra and (not extra['batch_sweep'].get('windows')
                                   or any(not isinstance(w, int) or w <= 0 for w in extra['batch_sweep']['windows'])):
        raise ConfigError('benchmark.batch_sweep.windows must be positive integers')
    for size in needed:
        digest = dataset['recipes'].get(size)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ConfigError(f'benchmark.dataset.recipes[{size}] must be the published recipe SHA-256')
    if not bench['arms'] or set(bench['arms']) - set(SCALABILITY_ARMS) or len(set(bench['arms'])) != len(bench['arms']):
        raise ConfigError(f'benchmark.arms must be distinct members of {SCALABILITY_ARMS}')
    if not bench['feature_sets'] or set(bench['feature_sets']) - set(SUPPORTED_FEATURE_SETS):
        raise ConfigError('benchmark.feature_sets must be a subset of A, B')
    if not isinstance(bench['reps'], int) or bench['reps'] < 1:
        raise ConfigError('benchmark.reps must be >= 1')
    for key in ('arm_memory_max_mib', 'phase_timeout_seconds', 'chunk_rows', 'mantis_batch'):
        if not isinstance(bench[key], int) or bench[key] <= 0:
            raise ConfigError(f'benchmark.{key} must be a positive integer')
    _require(bench['query'], ('window', 'warmup', 'singles'), 'benchmark.query')


def validate_config(config: dict[str, Any]) -> None:
    if config.get('schema') != SCHEMA_VERSION:
        raise ConfigError(f'schema must be {SCHEMA_VERSION}')
    if isinstance(config.get('benchmark'), dict) and config['benchmark'].get('kind') == 'scalability':
        validate_scalability_config(config)
        return
    if config.get('schema') != SCHEMA_VERSION:
        raise ConfigError(f'schema must be {SCHEMA_VERSION}')
    run = config.get('run')
    benchmark = config.get('benchmark')
    packages = config.get('packages')
    if not isinstance(run, dict) or not isinstance(benchmark, dict) or not isinstance(packages, dict):
        raise ConfigError('run, benchmark and packages must be mappings')
    _require(run, ('region', 'availability_zone', 'instance_type', 'ami', 'subnet', 'security_group',
                   'root_volume_gib', 'root_volume_type', 'root_volume_iops',
                   'root_volume_throughput_mib_s', 'root_volume_encrypted', 'delete_on_termination',
                   'max_runtime_minutes', 'max_cost_usd', 'hourly_price_usd', 's3_bucket', 's3_prefix',
                   'launch_enabled', 'project_tag', 'termination_grace_minutes'), 'run')
    _require(benchmark, ('backends', 'feature_sets', 'k_values', 'batches', 'reps', 'warmup_reps',
                         'workers', 'mantis_mode', 'order', 'seed', 'max_epoch_seconds',
                         'worker_ready_timeout_seconds', 'coordinator_timeout_seconds'), 'benchmark')
    for name in ('A', 'B'):
        if not isinstance(packages.get(f'{name}_sha256'), str) or len(packages[f'{name}_sha256']) != 64:
            raise ConfigError(f'packages.{name}_sha256 must be a 64-character SHA-256')
    if any(not math.isfinite(run[k]) or run[k] <= 0 for k in ('max_runtime_minutes', 'max_cost_usd', 'hourly_price_usd')):
        raise ConfigError('run time, cost and price limits must be positive')
    allowance = run.get('ancillary_allowance_usd', 0.0)
    if not math.isfinite(allowance) or allowance < 0:
        raise ConfigError('ancillary allowance must be finite and nonnegative')
    if not math.isfinite(run['termination_grace_minutes']) or run['termination_grace_minutes'] < 0:
        raise ConfigError('run.termination_grace_minutes must be >= 0')
    for key in ('max_epoch_seconds', 'worker_ready_timeout_seconds', 'coordinator_timeout_seconds'):
        if benchmark[key] <= 0:
            raise ConfigError(f'benchmark.{key} must be positive')
    affinity = benchmark.get('cpu_affinity')
    if affinity is not None:
        if not isinstance(affinity, dict) or set(affinity) != {'worker', 'coordinator'}:
            raise ConfigError('benchmark.cpu_affinity must contain exactly worker and coordinator')
        values = list(affinity.values())
        if any(not isinstance(value, int) or value < 0 for value in values):
            raise ConfigError('benchmark.cpu_affinity values must be non-negative integers')
        if values[0] == values[1]:
            raise ConfigError('benchmark.cpu_affinity worker and coordinator must differ')
    if benchmark['workers'] != 1:
        raise ConfigError('this harness admits exactly one loopback worker; multi-worker execution is future work')
    if benchmark['order'] != 'balanced':
        raise ConfigError("benchmark.order must be 'balanced' for the initial single-instance experiment")
    if benchmark['mantis_mode'] not in ('heap', 'mmap'):
        raise ConfigError('benchmark.mantis_mode must be heap or mmap')
    if benchmark['reps'] < 1 or benchmark['warmup_reps'] < 0:
        raise ConfigError('benchmark.reps must be >= 1 and warmup_reps >= 0')
    backends = benchmark['backends']
    if not backends or any(arm not in SUPPORTED_BACKENDS for arm in backends):
        raise ConfigError(f'benchmark.backends must be a nonempty subset of {SUPPORTED_BACKENDS}')
    feature_sets = benchmark['feature_sets']
    if not feature_sets or any(fs not in SUPPORTED_FEATURE_SETS for fs in feature_sets):
        raise ConfigError(f'benchmark.feature_sets must be a nonempty subset of {SUPPORTED_FEATURE_SETS}')
    for key in ('k_values', 'batches'):
        values = benchmark[key]
        if not values or any(not isinstance(value, int) or value <= 0 for value in values):
            raise ConfigError(f'benchmark.{key} must contain positive integers')
    if len(set(backends)) != len(backends):
        raise ConfigError('each selected backend must appear once')
    if any(len(set(benchmark[k])) != len(benchmark[k]) for k in ('feature_sets', 'k_values', 'batches')):
        raise ConfigError('duplicate matrix setting')
    if run['root_volume_type'] != 'gp3' or not run['delete_on_termination'] or not run['root_volume_encrypted']:
        raise ConfigError('requires encrypted delete-on-termination gp3')
    if type(run['launch_enabled']) is not bool or benchmark.get('memory_max_mib', 0) <= 0:
        raise ConfigError('invalid launch gate or memory limit')
    if not run['s3_bucket'] or not run['s3_prefix']:
        raise ConfigError('run.s3_bucket and run.s3_prefix must be set')


def sha256_file(path: str | Path) -> str:
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def _write_temp(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, 'w') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, 0o600)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def write_json_atomic(path: str | Path, data: Any) -> Path:
    path = Path(path)
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n'
    tmp = _write_temp(path, text)
    os.replace(tmp, path)
    return path


def write_json_new(path: str | Path, data: Any) -> Path:
    """Write a JSON file exactly once, atomically enough that a reader never sees a partial document."""
    path = Path(path)
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n'
    tmp = _write_temp(path, text)
    try:
        os.link(tmp, path)
    except FileExistsError:
        raise FileExistsError(f'{path} already exists; refusing to overwrite') from None
    finally:
        tmp.unlink(missing_ok=True)
    return path


def utc_stamp() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')


def utc_iso() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z')


def parse_kv_lines(path: str | Path) -> dict[str, str]:
    values = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        key, _, value = line.partition(' ')
        if not _:
            raise ConfigError(f'{path}: expected "<key> <value>", got {line!r}')
        values[key] = value
    return values


def parse_metrics(path: str | Path) -> dict[str, Any]:
    raw = parse_kv_lines(path)
    metrics: dict[str, Any] = {}
    for key, value in raw.items():
        if key == 'batch_ns':
            metrics[key] = [int(item) for item in value.split(',') if item]
        elif key in ('backend',):
            metrics[key] = value
        elif key.startswith('worker.') and key.endswith('.rows'):
            metrics[key] = int(value)
        else:
            try:
                metrics[key] = int(value)
            except ValueError:
                try:
                    metrics[key] = float(value)
                except ValueError:
                    metrics[key] = value
    return metrics


def parse_usage(path: str | Path) -> dict[str, Any]:
    usage: dict[str, Any] = {}
    for key, value in parse_kv_lines(path).items():
        if key == 'cpu_percent':
            usage[key] = float(value.rstrip('%'))
        elif key in ('user_s', 'system_s', 'wall_s'):
            usage[key] = float(value)
        elif key == 'peak_rss_kib':
            usage[key] = int(value)
        else:
            usage[key] = value
    return usage


def benchmark_settings(config: dict[str, Any], *, feature_sets=None, arms=None, k_values=None,
                       batches=None, reps=None, warmups=None) -> dict[str, Any]:
    benchmark = config['benchmark']
    return {
        'feature_sets': list(feature_sets if feature_sets is not None else benchmark['feature_sets']),
        'arms': list(arms if arms is not None else benchmark['backends']),
        'k_values': list(k_values if k_values is not None else benchmark['k_values']),
        'batches': list(batches if batches is not None else benchmark['batches']),
        'reps': int(reps if reps is not None else benchmark['reps']),
        'warmups': int(warmups if warmups is not None else benchmark['warmup_reps']),
        'workers': int(benchmark['workers']),
        'mantis_mode': benchmark['mantis_mode'],
        'seed': int(benchmark['seed']),
    }


def matrix_cells(config: dict[str, Any], **overrides) -> list[dict[str, Any]]:
    settings = benchmark_settings(config, **overrides)
    cells = []
    for feature_set in settings['feature_sets']:
        for k in settings['k_values']:
            for batch in settings['batches']:
                cells.append({
                    'feature_set': feature_set,
                    'k': int(k),
                    'batch': int(batch),
                    'reps': settings['reps'],
                    'warmups': settings['warmups'],
                    'arms': settings['arms'],
                    'seed': settings['seed'],
                })
    return cells


def _rotation_offset(seed: int, feature_set: str, k: int, batch: int, phase: str, count: int) -> int:
    material = f'{seed}|{feature_set}|{k}|{batch}|{phase}'.encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], 'big') % count


def orders_for_cell(arms: list[str], reps: int, seed: int, feature_set: str, k: int, batch: int,
                    phase: str) -> list[list[str]]:
    """Balanced rotations: over ``len(arms)`` repetitions every arm occupies every position once.

    The starting rotation is deterministic from the cell and seed, so the order is reproducible without
    repeating the same arm first in every cell. For a number of repetitions that is not a multiple of the
    arm count, the position counts still differ by at most one.
    """
    if not arms:
        raise ConfigError('at least one arm is required')
    if phase not in PHASES:
        raise ConfigError(f'phase must be one of {PHASES}')
    offset = _rotation_offset(seed, feature_set, k, batch, phase, len(arms))
    orders = []
    for rep in range(1, reps + 1):
        shift = (offset + rep - 1) % len(arms)
        orders.append(list(arms[shift:]) + list(arms[:shift]))
    return orders


def expected_epochs(config: dict[str, Any], **overrides) -> list[dict[str, Any]]:
    settings = benchmark_settings(config, **overrides)
    epochs = []
    for cell in matrix_cells(config, **overrides):
        for phase, count in (('warmup', cell['warmups']), ('measured', cell['reps'])):
            if count <= 0:
                continue
            orders = orders_for_cell(cell['arms'], count, cell['seed'], cell['feature_set'],
                                     cell['k'], cell['batch'], phase)
            for rep, order in enumerate(orders, 1):
                for position, arm in enumerate(order):
                    epoch = {
                        'epoch_id': f"{cell['feature_set']}/k{cell['k']}-b{cell['batch']}/{arm}/{phase}-{rep}",
                        'run_id': None,
                        'feature_set': cell['feature_set'],
                        'arm': arm,
                        'k': cell['k'],
                        'batch': cell['batch'],
                        'phase': phase,
                        'rep': rep,
                        'order': ','.join(order),
                        'order_position': position,
                        'workers': settings['workers'],
                        'mode': settings['mantis_mode'] if arm == 'Mt' else 'heap',
                    }
                    epochs.append(epoch)
    return epochs


def epoch_relative_path(epoch: dict[str, Any]) -> Path:
    return Path('epochs') / epoch['feature_set'] / f"k{epoch['k']}-b{epoch['batch']}" / \
        epoch['arm'] / f"{epoch['phase']}-{epoch['rep']}"


def expected_epoch_path(out: str | Path, epoch: dict[str, Any]) -> Path:
    return Path(out) / epoch_relative_path(epoch)


def stats(values: Iterable[float | int | None]) -> dict[str, Any]:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not clean:
        return {'n': 0, 'median': None, 'min': None, 'max': None}
    return {'n': len(clean), 'median': statistics.median(clean), 'min': min(clean), 'max': max(clean)}


def estimate_cost(config: dict[str, Any], minutes: float | None = None) -> dict[str, Any]:
    run = config['run']
    hours = float(minutes if minutes is not None else
                  run['max_runtime_minutes'] + run['termination_grace_minutes']) / 60.0
    compute = float(run['hourly_price_usd']) * hours
    storage = float(run['root_volume_gib']) * 0.08 / 730.0 * hours
    ipv4 = 0.005 * hours if run.get('assume_public_ipv4', True) else 0.0
    ancillary = float(run.get('ancillary_allowance_usd', 0.0))
    total = compute + storage + ipv4 + ancillary
    return {
        'minutes': hours * 60,
        'hours': hours,
        'hourly_price_usd': float(run['hourly_price_usd']),
        'compute_usd': compute,
        'root_storage_usd': storage,
        'public_ipv4_usd': ipv4,
        'ancillary_allowance_usd': ancillary,
        'total_usd': total,
        'max_cost_usd': float(run['max_cost_usd']),
        'within_budget': total <= float(run['max_cost_usd']),
    }


def verify_package(package_dir: str | Path, expected_sha256: str, feature_set: str,
                   config: dict[str, Any] | None = None) -> dict[str, Any]:
    package_dir = Path(package_dir)
    lock_path = package_dir / 'package.json'
    if not lock_path.is_file():
        raise ConfigError(f'{lock_path} is missing')
    actual = sha256_file(lock_path)
    if actual != expected_sha256:
        raise ConfigError(f'{feature_set} package hash {actual} != approved {expected_sha256}')
    lock = read_json(lock_path)
    if lock.get('feature_set') != feature_set:
        raise ConfigError(f'{lock_path}: feature_set {lock.get("feature_set")!r} != {feature_set!r}')
    if lock.get('workers') != 1:
        raise ConfigError(f'{lock_path}: this harness requires workers=1')
    manifest = package_dir / 'stage' / 'manifest.txt'
    oracle = package_dir / 'oracle.npy'
    if sha256_file(manifest) != lock.get('manifest_sha256'):
        raise ConfigError(f'{manifest}: manifest hash does not match package.json')
    if sha256_file(oracle) != lock.get('oracle_sha256'):
        raise ConfigError(f'{oracle}: oracle hash does not match package.json')
    fields = parse_kv_lines(manifest)
    allowed = {lock_path, manifest, oracle}
    for relative, key in [('queries.npy', 'query_sha256'), ('worker-0000/counts.npy', 'counts_sha256'),
                          *((f'worker-0000/{name}.npy', f'shard.0.{name}_sha256')
                            for name in ('labels', 'reference', 'positions'))]:
        allowed.add(manifest.parent / relative)
        if sha256_file(manifest.parent / relative) != fields[key]:
            raise ConfigError(f'{relative}: does not match pinned stage manifest')
    contents = list(package_dir.rglob('*'))
    if any(p.is_symlink() for p in contents) or {p for p in contents if p.is_file()} != allowed:
        raise ConfigError('unexpected file or symlink in frozen package')
    if config is not None:
        benchmark = config['benchmark']
        if benchmark.get('query_rows') is not None and lock.get('queries') != benchmark['query_rows']:
            raise ConfigError(f'{lock_path}: queries {lock.get("queries")} != configured {benchmark["query_rows"]}')
        if benchmark.get('reference_rows') is not None and lock.get('rows') != benchmark['reference_rows']:
            raise ConfigError(f'{lock_path}: rows {lock.get("rows")} != configured {benchmark["reference_rows"]}')
    return {'package_sha256': actual, 'package': lock}


def verify_build_manifest(path: str | Path, *, expected_commit: str | None = None,
                          expected_binary_sha: str | None = None,
                          local_rehearsal: bool = False) -> dict[str, Any]:
    path = Path(path)
    build = read_json(path)
    required = ('schema_version', 'deployment_commit', 'source_clean', 'docker_platform',
                'rustflags', 'executable_sha256', 'docker_image_id')
    missing = [key for key in required if key not in build]
    if missing:
        raise ConfigError(f'{path}: missing {", ".join(missing)}')
    if build['schema_version'] != SCHEMA_VERSION:
        raise ConfigError(f'{path}: unsupported schema {build["schema_version"]}')
    if not build['source_clean'] and not local_rehearsal:
        raise ConfigError(f'{path}: source tree was not clean at build time')
    if expected_commit and build['deployment_commit'] != expected_commit:
        raise ConfigError(f'{path}: commit {build["deployment_commit"]} != expected {expected_commit}')
    if not local_rehearsal:
        if build['docker_platform'] != 'linux/amd64':
            raise ConfigError(f'{path}: docker platform {build["docker_platform"]} != linux/amd64')
        if 'target-cpu=x86-64-v3' not in str(build['rustflags']):
            raise ConfigError(f'{path}: RUSTFLAGS does not pin x86-64-v3')
    elif not str(build['rustflags']).strip():
        raise ConfigError(f'{path}: RUSTFLAGS is empty')
    digest = str(build['executable_sha256'])
    if len(digest) != 64 or any(ch not in '0123456789abcdef' for ch in digest):
        raise ConfigError(f'{path}: executable_sha256 is not a lowercase SHA-256')
    if expected_binary_sha and digest != expected_binary_sha:
        raise ConfigError(f'{path}: executable {digest} != expected {expected_binary_sha}')
    return build


def safe_relative(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute() or '..' in candidate.parts:
        raise ConfigError(f'unsafe relative path: {path}')
    return candidate
