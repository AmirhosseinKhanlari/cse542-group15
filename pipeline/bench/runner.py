"""Unified experiment runner: single configurations and matrices over one pipeline implementation.

For every runnable cell the runner executes the measured phases (workload, train, online, evaluate) as separate
processes through an executor, assembles one run record and finalizes the cell directory atomically with
`pipeline.snapshots` (`snapshot.json` holds code, input and file hashes). Shared artifacts are content-addressed:
workloads under `<artifacts>/workloads/<workload_id>` and models under `<artifacts>/models/<model_key>`, so
competing arms and repeats consume identical inputs and expensive offline work is done once (its measurements stay
attached to every run that reuses it).

Resume semantics: a cell directory whose `run.json` is complete, verified and has the same configuration hash is
skipped. Failed or refused cells are kept and skipped unless `retry_failed`, which moves them aside
(`<cell>.attempt-<k>`) instead of deleting them. An interrupted cell leaves only a `.<cell>.partial-*` directory,
which is reported and never resumed.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from pipeline import snapshots
from pipeline.bench import record as rec
from pipeline.bench.registry import ConfigError, dumps, expand, identity, load_yaml, resolve
from pipeline.provenance import REPO, code_version, file_sha256
from pipeline.workload import manifest as mf
from pipeline.workload import spec as spec_mod

THREAD_ENV = {k: '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
                               'VECLIB_MAXIMUM_THREADS', 'BLOSC_NTHREADS')}
PHASE_ORDER = ('workload', 'train', 'calibrate', 'prepare', 'online', 'evaluate')
# calibrate: drift arms only; prepare: mergeable PSI with an offline row source (store / bins) only
_SHA_CACHE = {}


def _source_path(text):
    return Path(os.path.expanduser(text[3:] if text.startswith('h5:') else text)).resolve()


def source_sha256(text):
    path = _source_path(text)
    key = (str(path), path.stat().st_size, path.stat().st_mtime_ns)
    if key not in _SHA_CACHE:
        _SHA_CACHE[key] = file_sha256(path)
    return _SHA_CACHE[key]


def workload_location(cell, artifacts):
    """(workload directory, planned workload_id, the spec file) without building anything."""
    w = cell['workload']
    if w['path'] is not None:
        path = Path(w['path']).resolve()
        return path, mf.load(path)['workload_id'] if (path / mf.MANIFEST).exists() else None, None
    spec_path = (REPO / w['spec']) if not Path(w['spec']).is_absolute() else Path(w['spec'])
    spec = spec_mod.load(spec_path)
    wid = mf.workload_id(spec, source_sha256(w['source']), mf.generator_code()['sha256'])
    return Path(artifacts) / 'workloads' / wid, wid, spec_path


# --------------------------------------------------------------------------------------------- executors

class LocalExecutor:
    kind = 'local'

    def __init__(self, python=None):
        self.python = python or sys.executable

    def describe(self):
        return {'kind': self.kind, 'python': self.python, 'memory_budget_mib': None}

    def run(self, phase, cell_file, out_file, log_file):
        argv = [self.python, '-m', 'pipeline.bench', 'phase', phase, '--cell', str(cell_file), '--out', str(out_file)]
        env = {**os.environ, **THREAD_ENV, 'PYTHONDONTWRITEBYTECODE': '1'}
        started = time.perf_counter()
        with open(log_file, 'x') as log:
            proc = subprocess.Popen(argv, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            _, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
        maxrss = usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
        return {'argv': argv, 'exit_code': proc.returncode, 'wall_seconds': time.perf_counter() - started,
                'process_peak_rss_bytes': int(maxrss), 'process_peak_rss_source': 'wait4 ru_maxrss of the phase process',
                'cpu_seconds': usage.ru_utime + usage.ru_stime, 'oom_killed': False}


class ContainerExecutor:
    """Fresh Linux container per phase with an optional hard memory cap (cgroup v2, no swap). Host paths are mounted
    at the same paths, so manifests and records stay valid on the host."""
    kind = 'container'

    def __init__(self, execution, mounts, docker='docker'):
        if not execution.get('python'):
            raise ConfigError('container executor needs execution.python (an interpreter inside the image)')
        self.cfg, self.mounts, self.docker = execution, mounts, docker
        self.python = execution['python']

    def describe(self):
        return {'kind': self.kind, 'image': self.cfg['container']['image'], 'python': self.python,
                'memory_budget_mib': self.cfg.get('memory_budget_mib'), 'cpus': self.cfg.get('cpus'),
                'budget_phases': self.cfg.get('budget_phases', ['online']),
                'swap': 'disabled' if self.cfg.get('memory_budget_mib') else 'host default'}

    REPO_IN_CONTAINER = '/repo'

    def pairs(self):
        """(host prefix, container prefix), longest host prefix first. Every host path is mounted at a fixed
        container path (/repo, /mnt/m<i>): same-path binds are unreliable on some VMs (Colima) and differ on AWS."""
        out = [(str(REPO), self.REPO_IN_CONTAINER)] + [(path, f'/mnt/m{i}') for i, (path, _) in enumerate(self.mounts)]
        return sorted(out, key=lambda pair: -len(pair[0]))

    def to_container(self, path):
        path = str(path)
        for src, dst in self.pairs():
            if path == src or path.startswith(src.rstrip('/') + '/'):
                return dst + path[len(src):]
        return path

    def path_map(self):
        return [list(pair) for pair in self.pairs()]

    def run(self, phase, cell_file, out_file, log_file):
        name = f'cse542-bench-{uuid.uuid4().hex[:12]}'
        argv = [self.docker, 'run', '--name', name]
        budget = self.cfg.get('memory_budget_mib') if phase in self.cfg.get('budget_phases', ['online']) else None
        if budget:
            argv += ['--memory', f'{budget}m', '--memory-swap', f'{budget}m']
        if self.cfg.get('cpus'):
            argv += ['--cpus', str(self.cfg['cpus'])]
        for k, v in {**THREAD_ENV, 'PYTHONDONTWRITEBYTECODE': '1'}.items():
            argv += ['-e', f'{k}={v}']
        argv += ['-v', f'{REPO}:{self.REPO_IN_CONTAINER}:ro']
        for i, (path, mode) in enumerate(self.mounts):
            argv += ['-v', f'{path}:/mnt/m{i}:{mode}']
        argv += ['-w', self.REPO_IN_CONTAINER, self.cfg['container']['image'], self.to_container(self.python), '-m',
                 'pipeline.bench', 'phase', phase, '--cell', self.to_container(cell_file),
                 '--out', self.to_container(out_file)]
        started = time.perf_counter()
        with open(log_file, 'x') as log:
            code = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT).returncode
        wall = time.perf_counter() - started
        inspect = subprocess.run([self.docker, 'inspect', name, '--format', '{{.State.OOMKilled}}'],
                                 capture_output=True, text=True)
        subprocess.run([self.docker, 'rm', name], capture_output=True)
        return {'argv': argv, 'exit_code': code, 'wall_seconds': wall,
                'process_peak_rss_bytes': rec.unavailable('container: see the phase cgroup and VmHWM measurements'),
                'cpu_seconds': rec.unavailable('container: see the phase CPU measurements'),
                'oom_killed': inspect.stdout.strip() == 'true'}


def make_executor(cell, artifacts, results, override=None):
    execution = dict(cell['execution'])
    if execution.get('python'):
        execution['python'] = os.path.expanduser(execution['python'])
    kind = override or execution['executor']
    if kind == 'local':
        return LocalExecutor(execution.get('python'))
    if kind == 'container':
        mounts = [(str(Path(artifacts).resolve()), 'rw'), (str(Path(results).resolve()), 'rw')]
        if cell['workload'].get('source'):
            mounts.append((str(_source_path(cell['workload']['source']).parent), 'ro'))
        if cell['workload'].get('path'):
            mounts.append((str(Path(cell['workload']['path']).resolve()), 'ro'))
        env_root = Path(execution['python']).parents[2]
        mounts.append((str(env_root), 'ro'))
        mounts += [(str(Path(os.path.expanduser(m)).resolve()), 'ro') for m in execution['container'].get('mounts', [])]
        return ContainerExecutor(execution, sorted(set(mounts)))
    raise ConfigError(f'executor {kind!r} cannot run phases here (aws: use --export-jobs)')


# --------------------------------------------------------------------------------------------- M4 admission and matching

def drift_admission(cell, calibration):
    """Admission of an alarm-triggered retraining arm from the offline HOLD-null check of its calibration: the realized
    false-alarm rate on HOLD-null windows must be <= factor x nominal alpha (proposed rule, as for retrieval in
    architecture section 6.4). Enforced only for `purpose: final`; engineering runs record the verdict."""
    if cell['components']['retraining'].get('trigger') != 'drift':
        return rec.na('arm is not alarm-triggered')
    check = (calibration or {}).get('holdout_null_check') or {}
    if 'rate' not in check:
        return {'passed': False, 'reason': 'no HOLD-null check available', 'enforced': cell['purpose'] == 'final'}
    factor = cell['retraining']['admission']['holdout_null_max_factor']
    limit = factor * cell['drift']['alpha']
    return {'passed': check['rate'] <= limit, 'holdout_null_rate': check['rate'], 'limit': limit,
            'cp_upper_95': check.get('cp_upper_95'), 'rule': f'HOLD-null rate <= {factor} x alpha',
            'enforced': cell['purpose'] == 'final',
            'status': 'proposed rule (configs/bench/preregistration.yaml, draft)'}


def resolve_matched(cell, cells, results_root):
    """B2r: the realized number of attempted updates of the matched arm (default B3) in the same matrix, with the same
    axes. Returns (runtime dict, None) or (None, refusal reason)."""
    retraining = cell['retraining']['random_matched']
    if cell['components']['retraining'].get('trigger') != 'random_matched' or retraining.get('count') is not None:
        return None, None
    axes = json.dumps({k: v for k, v in cell.get('axes', {}).items() if k != 'arm'}, sort_keys=True)
    sibling = [c for c in cells if c['arm'] == retraining['match_arm'] and
               json.dumps({k: v for k, v in c.get('axes', {}).items() if k != 'arm'}, sort_keys=True) == axes]
    if len(sibling) != 1:
        return None, f"random_matched: no unique {retraining['match_arm']} cell with the same axes in this matrix"
    path = Path(results_root) / sibling[0]['cell_id'] / rec.RUN_RECORD
    if not path.exists():
        return None, f"random_matched: matched cell {sibling[0]['cell_id']} has not run (list it before B2r)"
    run = json.loads(path.read_text())
    if not run['status']['verified']:
        return None, f"random_matched: matched cell {sibling[0]['cell_id']} is not verified"
    count = run['adaptation']['update_opportunities']['updates_attempted']
    return {'random_matched': {'count': count, 'matched_from': {'cell_id': sibling[0]['cell_id'],
                                                                'config_sha256': run['reproducibility']['config_sha256'],
                                                                'arm': retraining['match_arm']}}}, None


# --------------------------------------------------------------------------------------------- records

def _p(phases, name):
    entry = phases.get(name) or {}
    return entry.get('result') if entry.get('ok') else None


def _adaptation(cell, online, evaluation, calibration, na_b0):
    """Adaptation fields for arms with retraining (M4)."""
    if not online:
        return rec.unavailable('online phase did not complete')
    a = online['adaptation']
    log = online['coordinator']['updates']
    summary = a['summary']
    released = [(e.get('costs') or {}).get('training_rows', {}).get('released', 0) for e in log]
    return {'purpose': cell['purpose'], 'policy': {k: v for k, v in a.items() if k not in
                                                   ('summary', 'published', 'recalibrations', 'throughput')},
            'labels_released': (online['coordinator']['label_store'] or {}).get('rows'),
            'labels_consumed': max(released, default=0),
            'labels_consumed_note': 'released labels in the largest candidate training set (base TRAIN rows excluded); '
                                    'B4u / B4 never train on the validation share',
            'validation_labels_released': (online['coordinator']['label_store'] or {}).get('validation_rows'),
            'model_versions': online['coordinator']['model_versions'], 'update_log': log,
            'update_opportunities': summary, 'updates_accepted': summary['updates_deployed'],
            'updates_rejected': summary['updates_rejected'],
            'retraining_seconds': {k: summary[k] for k in ('materialize_seconds', 'fit_seconds', 'validation_seconds',
                                                           'publish_seconds', 'swap_seconds', 'update_wall_seconds')},
            'validation_seconds': summary['validation_seconds'] if cell['components']['validation']['enabled'] else na_b0,
            'recalibrations': a.get('recalibrations') or na_b0, 'published_models': a['published'],
            'throughput_during_retraining': a['throughput'],
            'drift_admission': drift_admission(cell, calibration) if calibration else
            rec.na('arm has no drift monitor'),
            'drift_alarms': online['drift']['alarms']['any'] if online.get('drift') else na_b0,
            'drift': online.get('drift') or na_b0,
            'drift_evaluation': ((evaluation.get('drift') or na_b0) if evaluation else
                                 rec.unavailable('evaluation did not complete')),
            'quality': ((evaluation['quality'].get('adaptation') or rec.unavailable('no adaptive evaluation'))
                        if evaluation else rec.unavailable('evaluation did not complete'))}


def p7_of(online):
    return online['phases']['P7_online'] if online else None


def _flows(cell, manifest, online, workload_dir, phases):
    """Scheduled, processed and unfinished flows. For a run that died in the online phase, the processed count comes
    from the batch events it wrote before dying (events.jsonl is appended per batch)."""
    if not manifest:
        return rec.unavailable('no workload manifest')
    schedule_rows = manifest['stream']['rows']
    max_batches = cell['run'].get('max_batches')
    if max_batches is not None:
        import numpy as np
        schedule = np.load(Path(workload_dir) / 'stream' / 'schedule.npy')
        schedule_rows = int(schedule[:max_batches, 3].sum())
    processed, source = None, None
    if online:
        processed, source = online['trace']['rows'], 'online trace'
    else:
        work = (phases.get('online') or {}).get('work_dir')
        events = Path(work) / 'events.jsonl' if work else None
        if events is not None and events.exists():
            processed = sum(json.loads(line)['rows'] for line in events.read_text().splitlines() if line.strip())
            source = 'events.jsonl written before the online phase ended'
    if processed is None:
        return {'scheduled': schedule_rows, 'processed': rec.unavailable('online phase left no events'),
                'unfinished': rec.unavailable('online phase left no events'), 'failed': 0}
    return {'scheduled': schedule_rows, 'processed': processed, 'unfinished': schedule_rows - processed,
            'failed': 0, 'processed_source': source,
            'note': 'failed = flows whose processing raised (none: a batch either completes or the run stops)'}


def assemble(cell, phases, state, executor, error=None, workload_dir=None):
    workload = _p(phases, 'workload')
    model = _p(phases, 'train')
    calibration = _p(phases, 'calibrate')
    online = _p(phases, 'online')
    evaluation = _p(phases, 'evaluate')
    manifest = mf.load(workload_dir) if workload_dir and (Path(workload_dir) / mf.MANIFEST).exists() else None
    host = (phases.get('online') or phases.get('workload') or {}).get('host')
    software = (phases.get('online') or phases.get('workload') or {}).get('software')
    checks = {
        'workload_generator_checks_passed': bool(manifest and all(manifest['checks'].values())),
        'workload_hashes_verified_before_replay': online is not None,
        'model_hash_schema_and_workload_verified': online is not None,
        'predictions_cover_scheduled_stream': bool(online and manifest and (
            online['trace']['rows'] == manifest['stream']['rows'] if cell['run'].get('max_batches') is None else
            online['trace']['batches'] == min(cell['run']['max_batches'], manifest['stream']['batches']))),
        'evaluation_aligned_with_stream_labels': evaluation is not None,
    }
    if cell['execution'].get('budget_enforcer') == 'external' and cell['execution'].get('memory_budget_mib'):
        # the scheduler's cgroup must have enforced exactly the configured budget during the online phase
        limit = (p7_of(online) or {}).get('cgroup', {}).get('memory_max')
        checks['memory_budget_enforced'] = limit == str(cell['execution']['memory_budget_mib'] * 2**20)
    verified = state == 'complete' and all(checks.values())
    flows = _flows(cell, manifest, online, workload_dir, phases)
    spec = manifest['spec'] if manifest else {}
    build = (workload or {}).get('build_record') or {}
    p7 = online['phases']['P7_online'] if online else None
    p5 = online['phases']['P5_load'] if online else None
    train_phase = model['phase'] if model else None
    na_b0 = rec.na(f"arm {cell['arm']}: component not enabled")
    online_peak, online_peak_source = rec.unavailable('online phase did not complete'), None
    if online:
        waited = phases['online']['process']['process_peak_rss_bytes']
        if not rec.is_missing(waited):
            online_peak, online_peak_source = waited, 'wait4 ru_maxrss of the online process'
        elif p7['rss']['vmhwm_bytes'] is not None:
            online_peak, online_peak_source = p7['rss']['vmhwm_bytes'], 'VmHWM of the online process (Linux)'
        else:
            online_peak = rec.unavailable('no process peak available on this platform')
    record = {
        'schema_version': rec.SCHEMA_VERSION, 'record_kind': 'run',
        'cell': {'matrix': cell.get('matrix'), 'cell_id': cell['cell_id'], 'family': cell['family'], 'arm': cell['arm'],
                 'axes': cell.get('axes', {}), 'components': cell['components']},
        'status': {'state': state, 'verified': verified, 'error': error,
                   'refused_reasons': cell['disposition']['reasons'],
                   'phases': {k: {'ok': v.get('ok'), 'exit_code': v['process']['exit_code'],
                                  'oom_killed': v['process']['oom_killed'], 'error': v.get('error')}
                              for k, v in phases.items()}},
        'reproducibility': {
            'git': code_version(), 'config_sha256': cell['config_sha256'], 'config': identity(cell),
            'seeds': {'model': cell['model']['seed'], 'repeat': cell['run']['repeat'],
                      'workload_keys': spec.get('seed'), 'labels': spec.get('labels', {}).get('seed'),
                      'scenario': spec.get('scenario', {}).get('seed')},
            'workload': {'workload_id': manifest['workload_id'] if manifest else None,
                         'content_id': manifest['content_id'] if manifest else None,
                         'spec_sha256': manifest['spec_sha256'] if manifest else None,
                         'source_sha256': manifest['source']['sha256'] if manifest else None,
                         'schema_id': manifest['schema']['schema_id'] if manifest else None,
                         'manifest_sha256': file_sha256(Path(workload_dir) / mf.MANIFEST) if manifest else None},
            'model': {'model_key': model['model_key'], 'sha256': model['sha256']} if model else None,
            'preregistration_sha256': file_sha256(REPO / 'configs/bench/preregistration.yaml')
            if (REPO / 'configs/bench/preregistration.yaml').exists() else None,
            'host': host, 'software': software, 'executor': executor.describe() if executor else None,
        },
        'boundaries': rec.BOUNDARIES,
        'flows': flows,
        'correctness': {'checks': checks, 'trace': online['trace'] if online else None,
                        'workload_checks': manifest['checks'] if manifest else None},
        'offline': {
            'workload_build': {'reused': workload['reused'], 'wall_seconds': build.get('phase', {}).get('wall_seconds'),
                               'artifact_bytes': sum(e['bytes'] for e in manifest['files'].values()) if manifest else None,
                               'artifact_bytes_by_kind': {k: sum(e['bytes'] for n, e in manifest['files'].items()
                                                                 if n.startswith(k + '/'))
                                                          for k in ('features', 'labels', 'stream')} if manifest else None,
                               'peak_rss_bytes': build.get('phase', {}).get('rss', {}).get('sampled_peak_bytes'),
                               'vmhwm_bytes': build.get('phase', {}).get('rss', {}).get('vmhwm_bytes'),
                               'cgroup_peak_bytes': build.get('phase', {}).get('cgroup', {}).get('memory_peak_bytes'),
                               'subphase_wall_seconds': build.get('subphase_wall_seconds')}
            if workload else rec.unavailable('workload phase did not complete'),
            'model_train': {'reused': model['reused'], 'read_seconds': model['read_seconds'],
                            'fit_seconds': model['fit_seconds'], 'wall_seconds': train_phase['wall_seconds'],
                            'train_rows': model['train_rows']} if model else rec.unavailable('train phase did not complete'),
            'index_build': na_b0,
            'psi_preparation': ({k: v for k, v in _p(phases, 'prepare').items() if k != 'phase'}
                                | {'peak_rss_bytes': _p(phases, 'prepare')['phase']['rss']['sampled_peak_bytes'],
                                   'wall_seconds': _p(phases, 'prepare')['phase']['wall_seconds']}
                                if _p(phases, 'prepare') else rec.na('no offline PSI preparation for this cell')),
            'monitor_calibration': ({k: calibration.get(k) for k in ('reused', 'monitor_key', 'seconds', 'null_windows',
                                                                      'window_size', 'reference_rows', 'calibration_rows',
                                                                      'thresholds_summary', 'holdout_null_check',
                                                                      'reference_sha256', 'thresholds_sha256')}
                                    | {'peak_rss_bytes': calibration['phase']['rss']['sampled_peak_bytes'],
                                       'vmhwm_bytes': calibration['phase']['rss']['vmhwm_bytes']}
                                    if calibration else (na_b0 if not cell['components']['drift']['enabled']
                                                         else rec.unavailable('calibrate phase did not complete'))),
        },
        'ingestion': online['ingestion'] if online else rec.unavailable('online phase did not complete'),
        'online': ({**online['online'], 'verify_seconds': online['verify_seconds'],
                    'load_seconds': p5['wall_seconds'], 'warmup': online['phases']['P6_warmup'],
                    'steady': {**{k: p7[k] for k in ('wall_seconds', 'cpu_seconds', 'flows', 'batches')},
                               'cgroup_cpu_seconds': p7['cgroup'].get('cpu_seconds'),
                               'cpu_scopes': 'cpu_seconds: the online process only; cgroup_cpu_seconds: every process '
                                             'in the container (workers included; None outside cgroup v2)'}}
                   if online else rec.unavailable('online phase did not complete')),
        'memory': {
            'classifier': ({'pickle_bytes': model['memory']['pickle_bytes'],
                            'tree_array_bytes': model['memory']['tree_array_bytes'],
                            'nodes': model['memory']['nodes'], 'trees': model['memory']['trees'],
                            'rss_increase_at_load_bytes': (p5['rss']['final_bytes'] - p5['rss']['baseline_bytes'])
                            if p5 else rec.unavailable('no load phase')} if model else rec.unavailable('no model')),
            'training': ({'reused_artifact': model['reused'],
                          'phase_sampled_peak_rss_bytes': train_phase['rss']['sampled_peak_bytes'],
                          'phase_vmhwm_bytes': train_phase['rss']['vmhwm_bytes'],
                          'phase_cgroup_peak_bytes': train_phase['cgroup']['memory_peak_bytes'],
                          'process_peak_rss_bytes': (phases['train']['process']['process_peak_rss_bytes']
                                                     if not model['reused'] else
                                                     rec.na('model reused: the training process ran earlier; '
                                                            'phase_* values are from that run'))}
                         if model else rec.unavailable('no model')),
            'online': ({'steady_state_rss_bytes': p7['rss']['sampled_median_bytes'],
                        'sampled_peak_rss_bytes': p7['rss']['sampled_peak_bytes'],
                        'online_process_peak_rss_bytes': online_peak,
                        'online_process_peak_source': online_peak_source,
                        'vmhwm_bytes': p7['rss']['vmhwm_bytes'],
                        'cgroup_peak_bytes': p7['cgroup']['memory_peak_bytes'],
                        'cgroup_anon_bytes_at_exit': (p7['cgroup']['memory_stat_at_exit'] or {}).get('anon'),
                        'cgroup_file_bytes_at_exit': (p7['cgroup']['memory_stat_at_exit'] or {}).get('file'),
                        'cgroup_note': 'container-wide, includes page cache of files read (e.g. the raw HDF5); '
                                       'not process memory'}
                       if online else rec.unavailable('online phase did not complete')),
            'retrieval': (({'persistent_bytes': online['retrieval']['backend'].get('persistent_bytes'),
                            'definition': 'logical bytes of the backend index (FAISS codes + labels); in the online '
                                          'process, so included in its peak; never added to it'})
                          if online and online.get('retrieval') else
                          (na_b0 if not cell['components']['retrieval']['enabled']
                           else rec.unavailable('online phase did not complete'))),
            'retraining': (({k: online['adaptation']['summary'][k] for k in ('peak_update_rss_bytes',
                                                                             'max_training_matrix_bytes')}
                            | {'candidate_model_pickle_bytes_max': max(
                                [((e.get('costs') or {}).get('candidate_model') or {}).get('pickle_bytes', 0)
                                 for e in online['coordinator']['updates']], default=0),
                               'definition': 'RSS sampled every 10 ms during updates (old and candidate models '
                                             'coexist); the training matrix is base + released rows'})
                           if online and online.get('adaptation') else
                           (na_b0 if not cell['components']['retraining']['enabled']
                            else rec.unavailable('online phase did not complete'))),
            'label_store': ((online['coordinator']['label_store'] or rec.na(f"arm {cell['arm']}: labels not enabled"))
                            if online else rec.unavailable('online phase did not complete')),
            'total_pipeline_peak_bytes': online_peak if online else rec.unavailable('online phase did not complete'),
            'total_pipeline_peak_definition': 'peak RSS of the online pipeline process (load + warm-up + replay): '
                                              'wait4 ru_maxrss (local) or the process VmHWM (container); '
                                              'excludes page cache',
            'note': 'Linux (VmHWM, cgroup) values are authoritative; macOS records process RSS only',
        },
        'quality': evaluation['quality'] if evaluation else rec.unavailable('evaluation did not complete'),
        'adaptation': _adaptation(cell, online, evaluation, calibration, na_b0) if cell['components']['retraining']['enabled']
        else {'labels_consumed': 0 if cell['arm'] in ('B0', 'B0L', 'B1') else rec.unavailable('not implemented'),
                       'labels_consumed_note': 'B0 and B0L consume no labels; the label plan exists in the workload for '
                                               'every arm (B0L releases it into the store, B0 never opens it)',
                       'labels_released': ((online['coordinator']['label_store'] or {}).get('rows',
                                            rec.na('labels not enabled')) if online else rec.unavailable('no online')),
                       'model_versions': online['coordinator']['model_versions'] if online else rec.unavailable('no online'),
                       'update_log': online['coordinator']['updates'] if online else rec.unavailable('no online'),
                       'drift_alarms': ((online['drift']['alarms']['any'] if online.get('drift') else na_b0)
                                        if online else rec.unavailable('no online')),
                       'drift': ((online.get('drift') or na_b0) if online else rec.unavailable('no online')),
                       'drift_evaluation': ((evaluation.get('drift') or na_b0) if evaluation else
                                            rec.unavailable('evaluation did not complete')),
                       'update_opportunities': na_b0, 'updates_accepted': na_b0,
                       'updates_rejected': na_b0, 'retraining_seconds': na_b0, 'validation_seconds': na_b0},
        'retrieval': ((online.get('retrieval') or na_b0) if online else
                      (na_b0 if not cell['components']['retrieval']['enabled']
                       else rec.unavailable('online phase did not complete'))),
        'cost': {'executor': executor.kind if executor else None,
                 **{k: rec.na('local execution: no infrastructure billing') for k in
                    ('instance_type', 'price_usd_per_hour', 'price_source', 'billed_seconds', 'usd_total',
                     'usd_per_million_flows')}},
        'phase_processes': {k: v['process'] for k, v in phases.items()},
    }
    return record


# --------------------------------------------------------------------------------------------- cells

def cell_status(cell_dir, cell):
    """'missing' | 'verified' | 'stale' | 'failed' | 'refused' | 'incomplete' | 'invalid'."""
    path = Path(cell_dir) / rec.RUN_RECORD
    if not path.exists():
        return 'missing'
    try:
        run = json.loads(path.read_text())
    except ValueError:
        return 'invalid'
    if rec.validate(run):
        return 'invalid'
    if run['reproducibility']['config_sha256'] != cell['config_sha256']:
        return 'stale'
    state = run['status']['state']
    if state == 'complete':
        return 'verified' if run['status']['verified'] and verify_cell_files(cell_dir) else 'invalid'
    return state


def verify_cell_files(cell_dir):
    snap = Path(cell_dir) / snapshots.MANIFEST
    if not snap.exists():
        return False
    listed = json.loads(snap.read_text())['files']
    return all((Path(cell_dir) / n).exists() and file_sha256(Path(cell_dir) / n) == e['sha256'] for n, e in listed.items())


def run_cell(cell, results_root, *, executor_override=None, config_path=None):
    results_root = Path(results_root)
    artifacts = Path(cell['artifacts']['root'])
    artifacts = (REPO / artifacts) if not artifacts.is_absolute() else artifacts
    cell_dir = results_root / cell['cell_id']
    work = snapshots.begin(cell_dir)
    phases, state, error, executor, workload_dir = {}, 'complete', None, None, None
    try:
        if not cell['disposition']['runnable']:
            state, error = 'refused', '; '.join(cell['disposition']['reasons'])
        else:
            executor = make_executor(cell, artifacts, results_root, executor_override)
            workload_dir, wid, spec_path = workload_location(cell, artifacts)
            paths = {'work': str(work), 'artifacts': str(artifacts.resolve()), 'workload': str(workload_dir),
                     'workload_id': wid, 'model': None, 'monitor': None, 'spec': str(spec_path) if spec_path else None,
                     'source': f"h5:{_source_path(cell['workload']['source'])}" if cell['workload'].get('source') else None}
            (work / 'logs').mkdir()
            path_map = executor.path_map() if hasattr(executor, 'path_map') else []
            for name in PHASE_ORDER:
                if name == 'calibrate' and not cell['components']['drift']['enabled']:
                    continue                         # disabled components run no process and allocate nothing
                if name == 'prepare' and not (cell.get('psi_aggregation_mode') in ('mergeable', 'distributed')
                                              and cell['psi_aggregation']['source'] in ('store', 'bins')):
                    continue
                cell_file = work / f'cell-{name}.json'
                cell_file.write_text(dumps({**cell, 'paths': paths, 'path_map': path_map}) + '\n')
                out_file = work / f'phase-{name}.json'
                process = executor.run(name, cell_file, out_file, work / 'logs' / f'{name}.log')
                result = json.loads(out_file.read_text()) if out_file.exists() else {
                    'ok': False, 'error': f'phase process exited {process["exit_code"]} without a result'
                                          + (' (OOM-killed)' if process['oom_killed'] else '')}
                phases[name] = {**result, 'process': process, 'work_dir': str(work)}
                if not result.get('ok'):
                    state = 'refused' if result.get('refused') else 'failed'
                    error = result.get('error')
                    break
                if name == 'train':
                    paths['model'] = result['result']['path']
                if name == 'prepare':
                    paths['prepared'] = result['result']['path']
                if name == 'calibrate':
                    paths['monitor'] = result['result']['path']
                    admission = drift_admission(cell, result['result'])
                    if isinstance(admission, dict) and admission.get('enforced') and not admission['passed']:
                        state, error = 'refused', (f"drift calibration not admitted for a final alarm-triggered run: "
                                                   f"{admission.get('rule')} failed ({admission.get('holdout_null_rate')})")
                        break
    except Exception as exc:                 # runner-level failure is recorded, never lost
        state, error = 'failed', repr(exc)
    record = assemble(cell, phases, state, executor, error, workload_dir)
    rec.write(work / rec.RUN_RECORD, record)
    inputs = {}
    if workload_dir and (Path(workload_dir) / mf.MANIFEST).exists():
        inputs['workload_manifest'] = {'path': str(Path(workload_dir) / mf.MANIFEST),
                                       'sha256': file_sha256(Path(workload_dir) / mf.MANIFEST)}
    model = _p(phases, 'train')
    if model:
        inputs['model'] = {'path': model['path'], 'sha256': model['sha256']}
    configs = {'run_config': config_path} if config_path else {}
    snapshots.finish(work, cell_dir, experiment=f"bench/{cell['family']}/{cell['arm']}", configs=configs,
                     resolved=identity(cell), seeds=record['reproducibility']['seeds'], inputs=inputs)
    return record


def plan(cells, results_root, retry_failed=False):
    """[(cell, current status, action)] without running anything."""
    out = []
    for cell in cells:
        status = cell_status(Path(results_root) / cell['cell_id'], cell)
        if status == 'verified':
            action = 'skip (verified)'
        elif status == 'missing':
            action = 'run' if cell['disposition']['runnable'] else 'record refusal'
        elif status in ('failed', 'refused', 'incomplete', 'invalid', 'stale'):
            action = 'retry (old attempt kept)' if retry_failed else f'skip ({status}; use --retry-failed)'
        else:
            action = 'skip'
        out.append((cell, status, action))
    return out


def _move_aside(cell_dir):
    k = 1
    while cell_dir.with_name(f'{cell_dir.name}.attempt-{k}').exists():
        k += 1
    os.rename(cell_dir, cell_dir.with_name(f'{cell_dir.name}.attempt-{k}'))


def run_matrix(cells, results_root, *, retry_failed=False, executor_override=None, only=None, config_path=None,
               log=print):
    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    leftovers = sorted(p.name for p in results_root.glob('.*.partial-*'))
    if leftovers:
        log(f'note: {len(leftovers)} interrupted partial cell directories (not resumed): {leftovers[:5]}')
    summary = []
    for cell, status, action in plan(cells, results_root, retry_failed):
        if only and cell['cell_id'] not in only:
            continue
        if action.startswith('skip'):
            summary.append((cell['cell_id'], action))
            log(f"{cell['cell_id']}: {action}")
            continue
        if action.startswith('retry'):
            _move_aside(results_root / cell['cell_id'])
        runtime, refusal = resolve_matched(cell, cells, results_root)
        if runtime or refusal:
            cell = {**cell, 'runtime': runtime} if runtime else {
                **cell, 'disposition': {'runnable': False, 'reasons': cell['disposition']['reasons'] + [refusal]}}
        started = time.perf_counter()
        record = run_cell(cell, results_root, executor_override=executor_override, config_path=config_path)
        outcome = f"{record['status']['state']}{' verified' if record['status']['verified'] else ''}"
        summary.append((cell['cell_id'], outcome))
        log(f"{cell['cell_id']}: {outcome} in {time.perf_counter() - started:.1f}s"
            + (f" — {record['status']['error']}" if record['status']['error'] else ''))
    return summary


def export_jobs(cells, results_root, out_dir):
    """Portable job descriptions for an external orchestrator (for example the AWS workstream). Nothing runs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    jobs = []
    for cell in cells:
        job = {'cell_id': cell['cell_id'], 'runnable': cell['disposition']['runnable'],
               'reasons': cell['disposition']['reasons'], 'config': identity(cell), 'config_sha256': cell['config_sha256'],
               'phases': [['python', '-m', 'pipeline.bench', 'phase', p, '--cell', f'<work>/cell-{p}.json',
                           '--out', f'<work>/phase-{p}.json'] for p in PHASE_ORDER],
               'inputs': {'workload_source': cell['workload'].get('source'), 'workload_spec': cell['workload'].get('spec')},
               'outputs': f"{results_root}/{cell['cell_id']}",
               'contract': 'run `python -m pipeline.bench run-cell CELL.json --results DIR` on the host, or the '
                           'phases in order; collect the cell directory unchanged'}
        (out_dir / f"{cell['cell_id']}.json").write_text(dumps(job) + '\n')
        jobs.append(cell['cell_id'])
    (out_dir / 'jobs.json').write_text(dumps({'jobs': jobs}) + '\n')
    return jobs


def single(config_path):
    """A single run configuration as a one-cell 'matrix'."""
    cfg = load_yaml(config_path)
    cell = resolve(cfg)
    cell['matrix'] = Path(config_path).stem
    cell['axes'] = {'arm': cell['arm']}
    return cell


__all__ = ['assemble', 'cell_status', 'export_jobs', 'expand', 'plan', 'run_cell', 'run_matrix', 'single']
