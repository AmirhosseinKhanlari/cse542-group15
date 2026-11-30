"""Experiment registry, run-configuration resolution and matrix expansion.

A *run configuration* names a family, an arm, a workload and a model. The arm (configs/bench/families.yaml) is
authoritative for which components are enabled. Resolution applies defaults, validates the dependency rules of the
architecture (section 4.4), and classifies the cell as runnable or refused (planned component, unmet condition,
axis not meaningful for the family). A *matrix* is a base configuration plus axes; its expansion is deterministic and
every cell has a content-derived id, so reruns find completed cells.
"""
import copy
import fnmatch
import itertools
import json
from pathlib import Path

import yaml

from pipeline.provenance import REPO
from pipeline.workload.spec import canonical, sha256_json

FAMILIES = REPO / 'configs' / 'bench' / 'families.yaml'
PREREGISTRATION = REPO / 'configs' / 'bench' / 'preregistration.yaml'
IMPLEMENTED_COMPONENTS = {'inference', 'labels', 'drift', 'retraining', 'validation', 'retrieval'}
# retrieval: the slot and the backends of pipeline.kernel.retrieval_backends (faiss, exact_scan). Other backends are
# refused per cell by name; kNN in the alarm rule (B1k, B5) stays conditional on retrieval_calibration.
SCHEMA_VERSION = 1

DEFAULT_RUN = {
    'schema_version': SCHEMA_VERSION,
    'family': None, 'arm': None, 'description': None,
    'workload': {'spec': None, 'source': None, 'path': None},
    'model': {'task': 'CATEGORY', 'feature_set': 'B', 'train_rows': None, 'seed': 42, 'n_estimators': 20,
              'n_jobs': 1, 'params': {'max_leaf_nodes': 2048}, 'max_model_bytes': 512 * 2**20,
              'artifact': None, 'artifact_sha256': None},
    'labels': {'backend': 'memory', 'chunk_rows': 8192, 'validation_fraction': 0.3},
    # B1 PSI monitor (drift_psi defaults as deployed; placeholders in configs/bench/preregistration.yaml)
    'drift': {'alpha': 0.05, 'q_feat': 0.99, 'confidence': 0.8, 'calibration': {'windows': 200, 'seed': 0}},
    'run': {'warmup_batches': 5, 'max_batches': None, 'repeat': 0, 'ingestion': {'strategy': 'materialized_stream'}},
    'execution': {'executor': 'local', 'python': None, 'memory_budget_mib': None, 'budget_phases': ['online'],
                  'cpus': None,
                  'container': {'image': 'python:3.12-slim-bookworm', 'mounts': []}},
    'artifacts': {'root': 'results/bench/artifacts'},
    # M4. `purpose: engineering` runs are correctness and cost checks with placeholder settings; `final` runs need a
    # frozen pre-registration and, for alarm-triggered arms, an admitted drift calibration (architecture section 9).
    'purpose': 'engineering',
    'retraining': {'kind': 'full_refit',                    # incremental data collection + full refit (only kind)
                   'cooldown_batches': 20,                  # placeholder (engineering): 2 x delay, see m4 settings doc
                   'cooldown_after': 'deployed',            # existing semantics; 'attempt': a rejected fit also counts
                   'schedule': {'interval_batches': None},  # None: day boundary (B2)
                   'random_matched': {'match_arm': 'B3', 'count': None, 'seed': 0, 'min_gap': None},
                   'oracle': {'lag_batches': 0},
                   'selection': {'kind': 'base_plus_released', 'max_released_rows': None},
                   'cache_base': False, 'keep_published': False,
                   'recalibration_holdout_check': True,
                   'admission': {'holdout_null_max_factor': 1.5}},   # proposed rule; enforced only for purpose final
    'validation': {'criteria': {'min_validation_flows': 200, 'min_clusters': 10, 'min_macro_f1_gain': 0.01,
                                'max_class_recall_loss': 0.05, 'min_class_support': 30, 'confidence': 0.9,
                                'n_boot': 1000, 'seed': 0, 'cluster': 'origin_batch'}},
    # M5: PSI aggregation (pipeline/kernel/aggregation.py). The mode is the arm's drift.aggregation when it sets one
    # (B1m, B1d), otherwise `mode`; the worker count, executor, row source and partitions are separate settings.
    # The whole section is part of the cell identity only when the effective mode is not sequential.
    'psi_aggregation': {'mode': 'sequential', 'executor': 'process', 'workers': 1, 'source': 'memory',
                        'partitions': 4},
    # M5/M6: the retrieval backend of arms with the retrieval component (Rk: passive familiarity recording). Part of
    # the cell identity only when retrieval is enabled. `configs`: (k, r) pairs, r null = all features.
    'retrieval': {'backend': 'faiss', 'configs': [[1, None]], 'exactness_queries': 64,
                  'faiss': {'encoding': 'binary', 'strategy': 'knn-range', 'threads': 1, 'range_block': 64,
                            'max_results': 262144}},
}
COMPONENT_DEFAULTS = {'inference': False, 'labels': False,
                      'drift': {'enabled': False, 'mode': 'none', 'knn': False},
                      'retrieval': {'enabled': False, 'role': 'none', 'backend': 'none', 'prebuilt': True},
                      'retraining': {'enabled': False, 'trigger': 'none', 'withhold_validation': False},
                      'validation': {'enabled': False}}
# Execution settings that do not change what is measured (machine-local paths) are excluded from the cell id.
NON_IDENTITY = ('execution.python', 'execution.container.mounts', 'artifacts.root', 'description',
                'model.artifact',            # an adopted artifact is identified by model.artifact_sha256
                'runtime')                   # values resolved while running (B2r matched count), recorded separately
# Sections of components an arm leaves disabled do not change what is measured: they are left out of the identity,
# so adding them (M4) did not change the ids of existing B0 / B0L / B1 cells.
DISABLED_SECTIONS = {'retraining': ('retraining', 'purpose'), 'validation': ('validation',)}


class ConfigError(ValueError):
    pass


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def get(obj, dotted):
    for part in dotted.split('.'):
        obj = obj[part]
    return obj


def set_dotted(obj, dotted, value):
    parts = dotted.split('.')
    for part in parts[:-1]:
        obj = obj.setdefault(part, {})
    obj[parts[-1]] = value


def _drop(obj, dotted):
    parts = dotted.split('.')
    for part in parts[:-1]:
        if not isinstance(obj, dict) or part not in obj:
            return
        obj = obj[part]
    if isinstance(obj, dict):
        obj.pop(parts[-1], None)


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def registry(path=FAMILIES):
    reg = load_yaml(path)
    if reg.get('schema_version') != SCHEMA_VERSION:
        raise ConfigError('families.yaml: unsupported schema_version')
    for name, fam in reg['families'].items():
        missing = set(fam['arms']) - set(reg['arms'])
        if missing:
            raise ConfigError(f'family {name} names unknown arms {sorted(missing)}')
    return reg


def preregistered_conditions(path=PREREGISTRATION):
    if not Path(path).exists():
        return {}
    return {k: v for k, v in (load_yaml(path) or {}).get('conditions', {}).items() if v.get('status') == 'passed'}


def dependency_errors(c):
    """Architecture section 4.4: combinations that are scientifically meaningless or rejected."""
    errors = []
    if c['retraining']['trigger'] == 'drift' and not (c['drift']['enabled'] and c['drift']['mode'] == 'active'):
        errors.append('a drift trigger requires an active drift monitor')
    if c['drift']['knn'] and not (c['retrieval']['enabled'] and c['retrieval']['role'] == 'monitor'):
        errors.append('kNN familiarity requires retrieval with role=monitor')
    if c['retrieval']['role'] == 'training_selection':
        errors.append('retrieval-based training-data selection is a rejected direction (research roadmap)')
    if c['validation']['enabled'] and not c['retraining']['enabled']:
        errors.append('a validation gate requires retraining')
    if c['retraining']['enabled'] and not c['labels']:
        errors.append('retraining requires released labels')
    if (c['drift']['enabled'] or c['retraining']['enabled'] or c['labels']) and not c['inference']:
        errors.append('monitoring, label collection and retraining require inference')
    return errors


def resolve(config, reg=None, conditions=None):
    """Resolved cell configuration with `components` and a `disposition` (runnable / refused + reasons)."""
    reg = reg or registry()
    conditions = preregistered_conditions() if conditions is None else conditions
    cfg = _merge(DEFAULT_RUN, config)
    if cfg['schema_version'] != SCHEMA_VERSION:
        raise ConfigError('unsupported run-config schema_version')
    fam_name, arm_name = cfg['family'], cfg['arm']
    if fam_name not in reg['families']:
        raise ConfigError(f'unknown family {fam_name!r}')
    if arm_name not in reg['arms']:
        raise ConfigError(f'unknown arm {arm_name!r}')
    family, arm = reg['families'][fam_name], reg['arms'][arm_name]
    if arm_name not in family['arms']:
        raise ConfigError(f'arm {arm_name} is not part of family {fam_name}')
    components = _merge(COMPONENT_DEFAULTS, arm['components'])
    if 'components' in config:
        raise ConfigError('components come from the arm; select another arm instead of overriding them')
    cfg['components'] = components
    w = cfg['workload']
    if (w['path'] is None) == (w['spec'] is None):
        raise ConfigError('give exactly one of workload.path or workload.spec')
    if w['spec'] is not None and not w['source']:
        raise ConfigError('workload.spec requires workload.source')
    if cfg['model']['task'] not in ('APP', 'CATEGORY'):
        raise ConfigError('model.task must be APP or CATEGORY')
    if cfg['execution']['executor'] not in ('local', 'container', 'aws'):
        raise ConfigError('execution.executor must be local, container or aws')
    if set(cfg['execution']['budget_phases']) - {'workload', 'train', 'online', 'evaluate'}:
        raise ConfigError('execution.budget_phases must name phases (workload, train, online, evaluate)')
    enforcer = cfg['execution'].get('budget_enforcer', 'container')     # optional key: identities unchanged
    if enforcer not in ('container', 'external'):
        raise ConfigError("execution.budget_enforcer must be 'container' or 'external'")
    if cfg['execution']['memory_budget_mib'] is not None:
        if enforcer == 'container' and cfg['execution']['executor'] != 'container':
            raise ConfigError('memory budgets are enforced by the container executor (cgroup v2), or declare '
                              "execution.budget_enforcer: external (the job's cgroup, e.g. the AWS scheduler)")
        if enforcer == 'external' and cfg['execution']['executor'] != 'local':
            raise ConfigError('an external budget enforcer runs the phases with the local executor')
    if bool(cfg['model']['artifact']) != bool(cfg['model']['artifact_sha256']):
        raise ConfigError('model.artifact and model.artifact_sha256 go together (adopt a verified artifact)')
    d = cfg['drift']
    if not 0 < d['alpha'] < 1 or not 0 < d['q_feat'] < 1 or not 0 < d['confidence'] <= 1:
        raise ConfigError('drift.alpha and drift.q_feat must be in (0, 1); drift.confidence in (0, 1]')
    if not isinstance(d['calibration']['windows'], int) or d['calibration']['windows'] < 20:
        raise ConfigError('drift.calibration.windows must be an integer >= 20')
    if components['drift']['enabled'] and components['drift']['mode'] == 'active' and not components['retraining']['enabled']:
        raise ConfigError('an active drift monitor needs a retraining trigger; use mode passive (B1)')
    r = cfg['retraining']
    if r['kind'] != 'full_refit':
        raise ConfigError('retraining.kind: only full_refit (incremental data collection + full refit) is implemented; '
                          'incremental model training is not')
    # M5 optional keys (no defaults, so existing cell identities are unchanged)
    for path, value in (('labels.delay_days', cfg['labels'].get('delay_days')),
                        ('retraining.cooldown_days', r.get('cooldown_days'))):
        if value is not None and not (isinstance(value, (int, float)) and value > 0):
            raise ConfigError(f'{path} must be a positive number of synthetic days')
    if r['admission'].get('on_recalibration_failure', 'continue') not in ('continue', 'suspend'):
        raise ConfigError("retraining.admission.on_recalibration_failure must be 'continue' or 'suspend'")
    if r['admission'].get('on_recalibration_failure') == 'suspend' and not r['recalibration_holdout_check']:
        raise ConfigError('suspension on a failed recalibration needs retraining.recalibration_holdout_check')
    if r['cooldown_after'] not in ('deployed', 'attempt'):
        raise ConfigError("retraining.cooldown_after must be 'deployed' or 'attempt'")
    if not isinstance(r['cooldown_batches'], int) or r['cooldown_batches'] < 1:
        raise ConfigError('retraining.cooldown_batches must be an integer >= 1')
    if r['selection']['kind'] != 'base_plus_released':
        raise ConfigError('retraining.selection.kind: only base_plus_released is implemented (retrieval-based '
                          'selection is a rejected direction)')
    agg = cfg['psi_aggregation']
    from pipeline.kernel.aggregation import EXECUTORS, MODES, SOURCES, effective_mode
    if not isinstance(agg['workers'], int) or agg['workers'] < 1 or agg['executor'] not in EXECUTORS:
        raise ConfigError(f'psi_aggregation.workers must be an integer >= 1; executor one of {EXECUTORS}')
    if agg['mode'] not in MODES or agg['source'] not in SOURCES:
        raise ConfigError(f'psi_aggregation.mode must be one of {MODES}; source one of {SOURCES}')
    if not isinstance(agg['partitions'], int) or agg['partitions'] < 1:
        raise ConfigError('psi_aggregation.partitions must be an integer >= 1')
    try:
        mode = effective_mode(components, agg)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    if agg['mode'] != 'sequential' and not components['drift']['enabled']:
        raise ConfigError('psi_aggregation.mode needs an enabled drift monitor')
    if mode == 'mergeable' and agg['executor'] == 'spark':
        raise ConfigError("mergeable aggregation runs 'inline' or on a local 'process' pool; spark is B1d")
    if mode == 'distributed':
        if agg['executor'] != 'spark' or agg['source'] != 'store':
            raise ConfigError('distributed aggregation (B1d) needs psi_aggregation.executor spark and source store '
                              '(Spark workers read the exported psi_dev store)')
        spark = agg.get('spark') or {}                 # optional key: no default, so B1m identities are unchanged
        if spark.get('topology', 'local') not in ('local', 'standalone'):
            raise ConfigError('psi_aggregation.spark.topology must be local or standalone')
    cfg['psi_aggregation_mode'] = mode
    if components['retrieval']['enabled']:
        from pipeline.kernel.retrieval_backends import ALIASES, EXTERNAL, IMPLEMENTED
        arm_backend = ALIASES.get(components['retrieval'].get('backend', 'none'),
                                  components['retrieval'].get('backend', 'none'))
        asked = (config.get('retrieval') or {}).get('backend')
        if arm_backend != 'none':                      # an arm that names its backend (R1-R4) keeps it
            if asked not in (None, arm_backend):
                raise ConfigError(f'arm sets retrieval backend {arm_backend}, configuration says {asked}')
            cfg['retrieval']['backend'] = arm_backend
        backend = cfg['retrieval']['backend']
        if backend not in IMPLEMENTED + tuple(EXTERNAL):
            raise ConfigError(f'retrieval.backend must be one of {IMPLEMENTED + tuple(EXTERNAL)}')
        for pair in cfg['retrieval']['configs']:
            if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or not isinstance(pair[0], int) or pair[0] < 1
                    or not (pair[1] is None or isinstance(pair[1], int))):
                raise ConfigError('retrieval.configs must be [k, r] pairs (k >= 1, r an integer or null)')
        if not components['drift']['enabled']:
            raise ConfigError('retrieval is queried by the drift monitor (the familiarity recorder); enable drift')
    if cfg['purpose'] not in ('engineering', 'final'):
        raise ConfigError("purpose must be 'engineering' or 'final'")
    from pipeline.kernel.gate import MulticlassGateCriteria
    try:
        MulticlassGateCriteria.from_config(cfg['validation']['criteria'])
    except (TypeError, ValueError) as exc:
        raise ConfigError(f'validation.criteria: {exc}') from None
    if cfg['labels']['backend'] not in ('memory', 'disk'):
        raise ConfigError("labels.backend must be 'memory' or 'disk'")
    if not 0 < cfg['labels']['validation_fraction'] < 1:
        raise ConfigError('labels.validation_fraction must be in (0, 1)')
    from pipeline.workload.ingest import STRATEGIES
    strategy = cfg['run']['ingestion']['strategy']
    if strategy not in STRATEGIES:
        raise ConfigError(f'run.ingestion.strategy must be one of {STRATEGIES}')
    if strategy.startswith('raw') and not w.get('source'):
        raise ConfigError('raw ingestion strategies need workload.source (the raw file is read online)')
    reasons = dependency_errors(components)
    if reasons:
        raise ConfigError('; '.join(reasons))
    refused = []
    if family['status'] != 'implemented':
        refused.append(f'family {fam_name} is planned (not implemented yet)')
    if arm['status'] != 'implemented':
        refused.append(f'arm {arm_name} is planned (not implemented yet)')
    enabled = {k for k, v in components.items() if (v if isinstance(v, bool) else v.get('enabled'))}
    missing = sorted(enabled - IMPLEMENTED_COMPONENTS)
    if missing:
        refused.append(f'components not implemented: {missing}')
    for cond in filter(None, [arm.get('conditional'), family.get('conditional')]):
        if cond not in conditions:
            refused.append(f'condition {cond!r} has not passed (configs/bench/preregistration.yaml)')
    for req in family.get('requires', []):
        if req not in enabled:
            refused.append(f'family {fam_name} requires component {req}')
    if cfg['execution']['executor'] == 'aws':
        refused.append('aws executor: export jobs only (no provisioning from this repository)')
    if components['retrieval']['enabled'] and cfg['retrieval']['backend'] not in __import__(
            'pipeline.kernel.retrieval_backends', fromlist=['IMPLEMENTED']).IMPLEMENTED:
        refused.append(f"retrieval backend {cfg['retrieval']['backend']} is not integrated in this repository "
                       '(owned by the retrieval workstream; docs/developer/retrieval-integration.md)')
    if cfg['purpose'] == 'final' and components['retraining']['enabled']:
        register = load_yaml(PREREGISTRATION) if Path(PREREGISTRATION).exists() else {}
        if register.get('status') != 'frozen':
            refused.append('purpose final: the pre-registration is not frozen (configs/bench/preregistration.yaml); '
                           'final comparative runs wait for reviewed settings')
    cfg['disposition'] = {'runnable': not refused, 'reasons': refused}
    cfg['config_sha256'] = sha256_json(identity(cfg))
    cfg['cell_id'] = f"{arm_name}-{cfg['config_sha256'][:12]}"
    return cfg


def identity(cfg):
    """The configuration that determines a cell's measurements (no machine-local paths, no derived fields)."""
    ident = copy.deepcopy({k: v for k, v in cfg.items() if k not in ('disposition', 'config_sha256', 'cell_id', 'axes',
                                                                     'matrix')})
    for dotted in NON_IDENTITY:
        _drop(ident, dotted)
    components = cfg.get('components') or {}
    for component, sections in DISABLED_SECTIONS.items():
        if not (components.get(component) or {}).get('enabled'):
            for section in sections:
                if component == 'retraining' and section == 'purpose' and cfg.get('purpose') != 'engineering':
                    continue
                ident.pop(section, None)
    ident.pop('psi_aggregation_mode', None)            # derived
    if not (components.get('retrieval') or {}).get('enabled'):
        ident.pop('retrieval', None)                   # retrieval settings matter only when retrieval is enabled
    if cfg.get('psi_aggregation_mode', 'sequential') == 'sequential':
        ident.pop('psi_aggregation', None)            # B1 (sequential) cell ids are unchanged by this section
    return ident


def _axis_allowed(family, key):
    patterns = family.get('axes')
    return patterns is None or any(fnmatch.fnmatch(key, p) for p in patterns)


def expand(matrix_path, reg=None, conditions=None):
    """[(axes dict, resolved cell)] in deterministic order. Base path in the matrix is repository-relative."""
    reg = reg or registry()
    matrix = load_yaml(matrix_path)
    if matrix.get('schema_version') != SCHEMA_VERSION:
        raise ConfigError('matrix: unsupported schema_version')
    base = load_yaml(REPO / matrix['base']) if matrix.get('base') else {}
    base = _merge(base, matrix.get('set', {}))
    base['family'] = matrix.get('family', base.get('family'))
    family = reg['families'][base['family']]
    arms = matrix.get('arms') or [base.get('arm')]
    axes = matrix.get('axes', {})
    for key in axes:
        if not _axis_allowed(family, key):
            raise ConfigError(f'axis {key!r} is not meaningful for family {base["family"]} '
                              f'(allowed: {family.get("axes")})')
    keys = sorted(axes)
    cells = []
    for arm in arms:
        for values in itertools.product(*(axes[k] for k in keys)):
            cfg = copy.deepcopy(base)
            cfg['arm'] = arm
            for k, v in zip(keys, values):
                set_dotted(cfg, k, v)
            resolved = resolve(cfg, reg, conditions)
            resolved['axes'] = {'arm': arm, **dict(zip(keys, values))}
            resolved['matrix'] = matrix['name']
            cells.append(resolved)
    ids = [c['cell_id'] for c in cells]
    if len(set(ids)) != len(ids):
        raise ConfigError('two matrix cells resolve to the same configuration')
    return matrix, cells


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True, allow_nan=False)


__all__ = ['ConfigError', 'canonical', 'expand', 'identity', 'registry', 'resolve']
