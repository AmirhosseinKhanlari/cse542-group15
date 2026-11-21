"""Load and validate the YAML experiment configuration (configs/drift_experiment.yaml)."""
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / 'configs' / 'drift_experiment.yaml'

REQUIRED = {
    'seed': int,
    'inputs.data': str, 'inputs.app_groups': str, 'inputs.model': str,
    'degradation_limits.recall_drop': float, 'degradation_limits.benign_flag_rate_rise': float,
    'classifier.decision_threshold': float,
    'windows.size': int, 'windows.app_piece_flows': int,
    'windows.adware_share.min': float, 'windows.adware_share.max': float,
    'reference.benign_flows': int, 'reference.adware_flows': int,
    'detector.calibration_alpha': float, 'detector.uncertainty_confidence': float,
    'detector.psi_feature_quantile': float, 'detector.bootstrap_windows': int,
    'false_alarm_check.folds': int, 'false_alarm_check.bound_confidence': float,
    'false_alarm_check.acceptance_max_rate': float,
    'frozen_normal_check.app_groups': int,
    'paired_check.unseen_fractions': list, 'paired_check.batches': int,
    'benign_shift_check.shifted_benign_sets': list, 'benign_shift_check.fractions': list,
    'benign_shift_check.batches': int,
    'replay.schedule': list,
}


def _check_fractions(name, values):
    if not values:
        raise ValueError(f'{name} must not be empty')
    for i, value in enumerate(values):
        _check_type(f'{name}[{i}]', value, float)
        if not 0 < value <= 1:
            raise ValueError(f'{name}[{i}] must be in (0, 1], got {value}')
    if len(set(values)) != len(values):
        raise ValueError(f'{name} must not repeat a value')


def get(config, dotted):
    value = config
    for key in dotted.split('.'):
        if not isinstance(value, dict) or key not in value:
            raise KeyError(dotted)
        value = value[key]
    return value


def _check_type(name, value, kind):
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        return
    if isinstance(value, bool) or not isinstance(value, kind):
        raise ValueError(f'{name} must be {kind.__name__}, got {value!r}')


def validate(config):
    """Raise ValueError unless every required setting is present and sensible."""
    if not isinstance(config, dict):
        raise ValueError('configuration must be a mapping')
    for name, kind in REQUIRED.items():
        try:
            value = get(config, name)
        except KeyError:
            raise ValueError(f'missing setting: {name}') from None
        _check_type(name, value, kind)

    def between(name, lo, hi, *, open_low=False):
        value = get(config, name)
        if not (lo < value <= hi if open_low else lo <= value <= hi):
            raise ValueError(f'{name} must be in {"(" if open_low else "["}{lo}, {hi}], got {value}')

    between('classifier.decision_threshold', 0, 1)
    between('windows.adware_share.min', 0, 1)
    between('windows.adware_share.max', 0, 1)
    between('detector.calibration_alpha', 0, 1, open_low=True)
    between('false_alarm_check.acceptance_max_rate', 0, 1, open_low=True)
    between('detector.uncertainty_confidence', 0, 1, open_low=True)
    between('detector.psi_feature_quantile', 0, 1, open_low=True)
    between('false_alarm_check.bound_confidence', 0, 1, open_low=True)
    between('degradation_limits.recall_drop', 0, 1, open_low=True)
    between('degradation_limits.benign_flag_rate_rise', 0, 1, open_low=True)
    if get(config, 'windows.adware_share.min') > get(config, 'windows.adware_share.max'):
        raise ValueError('windows.adware_share.min must not exceed max')
    for name in ('windows.size', 'windows.app_piece_flows', 'reference.benign_flows',
                 'reference.adware_flows', 'detector.bootstrap_windows'):
        if get(config, name) < 1:
            raise ValueError(f'{name} must be positive')
    if get(config, 'false_alarm_check.folds') < 2:
        raise ValueError('false_alarm_check.folds must be at least 2')
    if get(config, 'frozen_normal_check.app_groups') < 1:
        raise ValueError('frozen_normal_check.app_groups must be positive')
    _check_fractions('paired_check.unseen_fractions', get(config, 'paired_check.unseen_fractions'))
    _check_fractions('benign_shift_check.fractions', get(config, 'benign_shift_check.fractions'))
    for name in ('paired_check.batches', 'benign_shift_check.batches'):
        if get(config, name) < 1:
            raise ValueError(f'{name} must be positive')
    sets = get(config, 'benign_shift_check.shifted_benign_sets')
    if not sets or not all(isinstance(s, str) and s for s in sets):
        raise ValueError('benign_shift_check.shifted_benign_sets must list benign collection names')
    schedule = get(config, 'replay.schedule')
    if not schedule:
        raise ValueError('replay.schedule must not be empty')
    for i, phase in enumerate(schedule):
        if not isinstance(phase, dict) or set(phase) != {'batches', 'unseen_fraction'}:
            raise ValueError(f'replay.schedule[{i}] needs exactly batches and unseen_fraction')
        _check_type(f'replay.schedule[{i}].batches', phase['batches'], int)
        _check_type(f'replay.schedule[{i}].unseen_fraction', phase['unseen_fraction'], float)
        if phase['batches'] < 1 or not 0 <= phase['unseen_fraction'] <= 1:
            raise ValueError(f'replay.schedule[{i}] has an invalid value')
    # One exposure episode: known-only phases first, then phases with the unseen family.
    # (Detection delay is measured from the first batch that actually contains unseen flows.)
    exposed = [phase['unseen_fraction'] > 0 for phase in schedule]
    if any(exposed[i] and not exposed[i + 1] for i in range(len(exposed) - 1)):
        raise ValueError('replay.schedule must not return to unseen_fraction 0 after the unseen family appears')
    placeholders = config.get('placeholders', [])
    if not isinstance(placeholders, list):
        raise ValueError('placeholders must be a list of setting names')
    for name in placeholders:
        try:
            get(config, name)
        except KeyError:
            raise ValueError(f'placeholder {name!r} is not a setting') from None
    return config


def load_config(path=DEFAULT_CONFIG):
    with Path(path).open() as stream:
        return validate(yaml.safe_load(stream))


DEFAULT_UPDATE_CONFIG = Path(__file__).resolve().parent.parent / 'configs' / 'update_comparison.yaml'

UPDATE_REQUIRED = {
    'base': str, 'plan.shifted_benign_sets': list, 'plan.phases': list,
    'labels.delay_batches': int, 'labels.per_batch': int, 'schedule.interval_batches': int,
    'strategies.incremental_new_trees': int, 'strategies.n_jobs': int,
}


def validate_update(config, base):
    """Validate the update-comparison config; `base` is the validated drift-experiment config it builds on."""
    if not isinstance(config, dict):
        raise ValueError('configuration must be a mapping')
    for name, kind in UPDATE_REQUIRED.items():
        try:
            value = get(config, name)
        except KeyError:
            raise ValueError(f'missing setting: {name}') from None
        _check_type(name, value, kind)
    phases = config['plan']['phases']
    if not phases:
        raise ValueError('plan.phases must not be empty')
    names = []
    for i, phase in enumerate(phases):
        keys = {'name', 'batches', 'unseen_fraction', 'benign_shift_fraction'}
        if not isinstance(phase, dict) or set(phase) != keys:
            raise ValueError(f'plan.phases[{i}] needs exactly {sorted(keys)}')
        _check_type(f'plan.phases[{i}].name', phase['name'], str)
        _check_type(f'plan.phases[{i}].batches', phase['batches'], int)
        for key in ('unseen_fraction', 'benign_shift_fraction'):
            _check_type(f'plan.phases[{i}].{key}', phase[key], float)
            if not 0 <= phase[key] <= 1:
                raise ValueError(f'plan.phases[{i}].{key} must be in [0, 1]')
        if phase['batches'] < 1:
            raise ValueError(f'plan.phases[{i}].batches must be positive')
        names.append(phase['name'])
    if len(set(names)) != len(names):
        raise ValueError('plan.phases names must be unique')
    sets = config['plan']['shifted_benign_sets']
    if not sets or not all(isinstance(s, str) and s for s in sets):
        raise ValueError('plan.shifted_benign_sets must list benign collection names')
    if config['labels']['delay_batches'] < 1:
        raise ValueError('labels.delay_batches must be at least 1, so each batch is predicted before its labels exist')
    if not 1 <= config['labels']['per_batch'] <= base['windows']['size']:
        raise ValueError('labels.per_batch must be between 1 and windows.size')
    if config['schedule']['interval_batches'] < 1:
        raise ValueError('schedule.interval_batches must be positive')
    if config['strategies']['incremental_new_trees'] < 1:
        raise ValueError('strategies.incremental_new_trees must be positive')
    if config['strategies']['n_jobs'] == 0:
        raise ValueError('strategies.n_jobs must not be 0')
    if not isinstance(config.get('placeholders', []), list):
        raise ValueError('placeholders must be a list of setting names')
    for name in config.get('placeholders', []):
        try:
            get(config, name)
        except KeyError:
            raise ValueError(f'placeholder {name!r} is not a setting') from None
    return config


def load_update_config(path=DEFAULT_UPDATE_CONFIG):
    """Return (base drift-experiment config, update-comparison config), both validated."""
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or 'base' not in config:
        raise ValueError('missing setting: base')
    if not isinstance(config['base'], str):
        raise ValueError('base must be a path to the drift-experiment config')
    base = load_config(config['base'])
    return base, validate_update(config, base)


DEFAULT_ALARM_CONFIG = Path(__file__).resolve().parent.parent / 'configs' / 'alarm_policy.yaml'


def validate_alarm(config):
    """Validate the step-2 (alarm-policy) config on its own; its update config is validated separately."""
    if not isinstance(config, dict):
        raise ValueError('configuration must be a mapping')
    for name, kind in {'update_config': str, 'policy.cooldown_batches': int,
                       'detector.recalibrate_after_update': bool}.items():
        try:
            value = get(config, name)
        except KeyError:
            raise ValueError(f'missing setting: {name}') from None
        if kind is bool:
            if not isinstance(value, bool):
                raise ValueError(f'{name} must be true or false, got {value!r}')
        else:
            _check_type(name, value, kind)
    if config['policy']['cooldown_batches'] < 1:
        raise ValueError('policy.cooldown_batches must be at least 1')
    if not isinstance(config.get('placeholders', []), list):
        raise ValueError('placeholders must be a list of setting names')
    for name in config.get('placeholders', []):
        try:
            get(config, name)
        except KeyError:
            raise ValueError(f'placeholder {name!r} is not a setting') from None
    return config


def load_alarm_config(path=DEFAULT_ALARM_CONFIG):
    """Return (base config, update config, alarm config), all validated."""
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or 'update_config' not in config:
        raise ValueError('missing setting: update_config')
    if not isinstance(config['update_config'], str):
        raise ValueError('update_config must be a path to the update-comparison config')
    base, update = load_update_config(config['update_config'])
    return base, update, validate_alarm(config)
