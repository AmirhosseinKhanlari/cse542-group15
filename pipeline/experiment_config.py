"""Load and validate the YAML experiment configuration (configs/drift_experiment.yaml)."""
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / 'configs' / 'drift_experiment.yaml'

REQUIRED = {
    'seed': int,
    'inputs.data': str, 'inputs.app_groups': str, 'inputs.model': str,
    'classifier.decision_threshold': float,
    'windows.size': int, 'windows.app_piece_flows': int,
    'windows.adware_share.min': float, 'windows.adware_share.max': float,
    'reference.benign_flows': int, 'reference.adware_flows': int,
    'detector.false_alarm_target': float, 'detector.uncertainty_confidence': float,
    'detector.psi_feature_quantile': float, 'detector.bootstrap_windows': int,
    'false_alarm_check.folds': int, 'false_alarm_check.bound_confidence': float,
    'paired_check.unseen_fractions': list, 'paired_check.batches': int,
    'replay.schedule': list,
}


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
    between('detector.false_alarm_target', 0, 1, open_low=True)
    between('detector.uncertainty_confidence', 0, 1, open_low=True)
    between('detector.psi_feature_quantile', 0, 1, open_low=True)
    between('false_alarm_check.bound_confidence', 0, 1, open_low=True)
    if get(config, 'windows.adware_share.min') > get(config, 'windows.adware_share.max'):
        raise ValueError('windows.adware_share.min must not exceed max')
    for name in ('windows.size', 'windows.app_piece_flows', 'reference.benign_flows',
                 'reference.adware_flows', 'detector.bootstrap_windows'):
        if get(config, name) < 1:
            raise ValueError(f'{name} must be positive')
    if get(config, 'false_alarm_check.folds') < 2:
        raise ValueError('false_alarm_check.folds must be at least 2')
    fractions = get(config, 'paired_check.unseen_fractions')
    if not fractions:
        raise ValueError('paired_check.unseen_fractions must not be empty')
    for i, fraction in enumerate(fractions):
        _check_type(f'paired_check.unseen_fractions[{i}]', fraction, float)
        if not 0 < fraction <= 1:
            raise ValueError(f'paired_check.unseen_fractions[{i}] must be in (0, 1], got {fraction}')
    if get(config, 'paired_check.batches') < 1:
        raise ValueError('paired_check.batches must be positive')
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
