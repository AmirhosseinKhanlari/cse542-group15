"""Mixed-batch drift checks, driven by configs/drift_experiment.yaml.

Steps:
1. Fit the PSI reference on training-app flows.
2. Score the detector calibration and replay apps once with the frozen model.
3. False-alarm check (development evidence): app-grouped K-fold on detector
   calibration apps, each batch's adware share drawn from the assumed normal range.
4. Calibrate final thresholds on all detector calibration apps (same range).
5. Frozen-detector check: those final thresholds on normal batches of replay
   apps, split into app groups.
6. Paired checks on replay apps: Selfmite substitution (adware side) and a
   benign-collection substitution (benign side). Alarms are compared with each
   batch's measured degradation against its own control.
7. Scheduled replay: known-only batches, then the unseen family mixed in.

The alarm means "traffic looks different from normal; check the classifier".
Detector alarms are not classifier false positives: the frozen classifier
itself flags a large share of benign flows. No retraining or decision engine
is run, and the final test group is never read.
"""
import argparse
import gc
import hashlib
import json
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from drift_detection.drift_psi import detection_delay
from experiments.threshold_drift_replay import training_reference
from pipeline.app_groups import AppGroups
from pipeline.classifier import BaselineClassifier
from pipeline.experiment_config import DEFAULT_CONFIG, load_config
from pipeline.mixed_windows import (SIGNALS, WindowSettings, build_pools, calibrate_range, false_alarm_check,
                                    frozen_normal_check, paired_substitution_check, scheduled_replay)
from pipeline.provenance import code_version, file_sha256

TABLES = {'far_table': 'false_alarm_batches', 'frozen_table': 'frozen_normal_batches',
          'replay_table': 'replay_batches', 'paired_table': 'paired_batches',
          'benign_shift_table': 'benign_shift_batches'}


def _jsonable(table):
    return json.loads(table.to_json(orient='records'))


def _clean(value):
    return None if isinstance(value, float) and np.isnan(value) else value


def replay_summary(table, stopped_early, window_size):
    """Alarm and classifier results before and after the first batch that contains unseen flows.

    The onset is the first batch with ACTUAL unseen flows (a small requested
    fraction can round to zero rows). The config allows a single exposure
    episode, so every later batch belongs to the exposure period.
    """
    out = {'batches': len(table), 'stopped_early': stopped_early}
    if table.empty:
        return out
    exposed = table.index[table.unseen_flows > 0]
    onset = int(table.loc[exposed[0], 'window']) if len(exposed) else None
    before = table if onset is None else table[table.window < onset]
    after = table.iloc[0:0] if onset is None else table[table.window >= onset]
    for name, part in (('before_unseen', before), ('with_unseen', after)):
        matrix = np.array(part.confusion_matrix.tolist()).sum(axis=0) if len(part) else np.zeros((2, 2), int)
        (tn, fp), (fn, tp) = matrix.tolist()
        out[name] = {'batches': len(part),
                     **{f'{s}_alarms': int(part[f'alarm_{s}'].sum()) for s in SIGNALS},
                     'confusion_matrix': matrix.tolist(),
                     'precision': tp / (tp + fp) if tp + fp else None,
                     'recall': tp / (tp + fn) if tp + fn else None,
                     'benign_flag_rate': fp / (tn + fp) if tn + fp else None,
                     'unseen_flows': int(part.unseen_flows.sum())}
    # The teammate's detection_delay finds the onset from an `unseen_share` column.
    marked = table.assign(unseen_share=(table.window >= onset).astype(float) if onset is not None else 0.0,
                          phase='monitor')
    delay = {k: _clean(v) for k, v in detection_delay(marked, window_size).items()}
    delay['note'] = ('First alarm at or after the first batch with unseen flows. It does not show that the '
                     'unseen family caused the alarm; compare with the alarm rate before onset.')
    out['first_post_onset_alarm'] = delay
    return out


def pool_report(pools, threshold):
    """Classifier flag rates per pool, per unseen capture, per benign collection and by routine traffic."""
    def rate(pool, mask=None):
        P = pool.P if mask is None else pool.P[mask]
        return float((P > threshold).mean()) if len(P) else None
    report = {'flows': {key: int(pool.n) for key, pool in pools.items()},
              'flag_rate': {key: rate(pool) for key, pool in pools.items()},
              'flag_rate_by_routine': {key: {'routine': rate(pool, pool.tags['routine']),
                                             'non_routine': rate(pool, ~pool.tags['routine'])}
                                       for key, pool in pools.items()},
              'benign_flag_rate_by_collection': {
                  name: rate(pools['benign'], pools['benign'].tags['benign_set'] == name)
                  for name in sorted(set(pools['benign'].tags['benign_set']))},
              'unseen_recall_by_capture': {
                  capture: rate(pools['unseen'], pools['unseen'].tags['capture'] == capture)
                  for capture in sorted(set(pools['unseen'].tags['capture']))}}
    report['note'] = ('flag_rate on adware pools is recall on flows from adware-labelled captures; on the '
                      'benign pool it is the classifier false-positive rate, not a detector false alarm.')
    return report


def prepare(config):
    """Load inputs, fit the reference and score the detector calibration and replay apps once.

    Only `reference.*`, `inputs.*` and `seed` affect this step, so one prepared
    result can be reused for different window, share-range and schedule settings.
    """
    data = config['inputs']['data']
    groups = AppGroups.load(config['inputs']['app_groups'])
    parts = groups.partitions(data)
    model = BaselineClassifier.load(config['inputs']['model'])
    groups.check_dataset(data)
    groups.check_model(model)
    unseen = sorted(groups.unseen_families)
    print('Fitting training reference', flush=True)
    reference = training_reference(parts, model, config['seed'], config['reference']['benign_flows'],
                                   config['reference']['adware_flows'])
    if not reference:
        raise ValueError('empty reference')
    print('Scoring detector calibration apps', flush=True)
    calibration = build_pools(groups.detector_calibration_batches(data), reference,
                              model.predict_adware_probability, unseen, identity=groups.identity)
    if calibration['unseen'].n:
        raise ValueError('unseen family present in detector calibration apps')
    print('Scoring replay apps', flush=True)
    replay_pools = build_pools(groups.replay_batches(data), reference, model.predict_adware_probability, unseen,
                               identity=groups.identity)
    del model
    gc.collect()
    return {'groups': groups, 'unseen': unseen, 'reference': reference, 'calibration': calibration,
            'replay': replay_pools, 'model_sha256': file_sha256(config['inputs']['model']),
            'groups_sha256': file_sha256(config['inputs']['app_groups'])}


def benign_shift_pools(replay, shifted_sets):
    """Control benign = replay benign apps outside `shifted_sets`; substitute = apps inside them."""
    shifted = np.isin(replay['benign'].tags['benign_set'], list(shifted_sets))
    if not shifted.any() or shifted.all():
        raise ValueError(f'benign collections {shifted_sets} must cover some, but not all, replay benign flows')
    return {'benign': replay['benign'].subset(~shifted), 'known': replay['known'],
            'substitute': replay['benign'].subset(shifted)}


def evaluate(config, prepared):
    """All checks for one set of settings, reusing the scored pools in `prepared`."""
    settings = WindowSettings.from_config(config)
    seed, detector, far_config = config['seed'], config['detector'], config['false_alarm_check']
    reference, calibration, replay = prepared['reference'], prepared['calibration'], prepared['replay']
    limits = config['degradation_limits']
    far_table, far = false_alarm_check(
        calibration['benign'], calibration['known'], reference, settings,
        folds=far_config['folds'], bootstrap_windows=detector['bootstrap_windows'],
        alpha=detector['calibration_alpha'], acceptance=far_config['acceptance_max_rate'],
        q_feat=detector['psi_feature_quantile'], bound_confidence=far_config['bound_confidence'], seed=seed)
    thresholds = calibrate_range(calibration['benign'], calibration['known'], reference, settings,
                                 bootstrap_windows=detector['bootstrap_windows'],
                                 alpha=detector['calibration_alpha'], q_feat=detector['psi_feature_quantile'],
                                 rng=np.random.default_rng(seed + 1))
    frozen_table, frozen = frozen_normal_check(
        replay['benign'], replay['known'], reference, thresholds, settings,
        groups=config['frozen_normal_check']['app_groups'], acceptance=far_config['acceptance_max_rate'],
        bound_confidence=far_config['bound_confidence'], seed=seed + 4)
    replay_table, stopped = scheduled_replay(replay, reference, thresholds, settings,
                                             config['replay']['schedule'], seed + 2)
    paired_table, paired = paired_substitution_check(
        {'benign': replay['benign'], 'known': replay['known'], 'substitute': replay['unseen']}, reference,
        thresholds, settings, replace='known', fractions=config['paired_check']['unseen_fractions'],
        batches=config['paired_check']['batches'], seed=seed + 3, limits=limits)
    shift = config['benign_shift_check']
    shift_table, shift_summary = paired_substitution_check(
        benign_shift_pools(replay, shift['shifted_benign_sets']), reference, thresholds, settings,
        replace='benign', fractions=shift['fractions'], batches=shift['batches'], seed=seed + 5, limits=limits)
    return {'far_table': far_table, 'far': far, 'thresholds': thresholds,
            'frozen_table': frozen_table, 'frozen': frozen,
            'replay_table': replay_table, 'replay': replay_summary(replay_table, stopped, settings.size),
            'paired_table': paired_table, 'paired': paired,
            'benign_shift_table': shift_table, 'benign_shift': shift_summary}


def provenance(config, config_text, prepared):
    return {'config_sha256': hashlib.sha256(config_text.encode()).hexdigest(),
            'app_groups': config['inputs']['app_groups'], 'app_groups_sha256': prepared['groups_sha256'],
            'identity_unit': prepared['groups'].identity_unit,
            'model_sha256': prepared['model_sha256'], 'dataset_sha256': prepared['groups'].dataset_sha256,
            'code_version': code_version()}


def run(config_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    config_text = Path(config_path).read_text()
    config = load_config(config_path)
    (output / 'config.yaml').write_text(config_text)
    (output / 'resolved_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    if config.get('placeholders'):
        print(f"NOTE: placeholder settings not yet agreed: {', '.join(config['placeholders'])}", flush=True)
    settings = WindowSettings.from_config(config)
    prepared = prepare(config)
    print('Running checks', flush=True)
    result = evaluate(config, prepared)
    far = result['far']
    print(f"  K-fold: {far['any_alarms']}/{far['batches']} normal batches alarmed; nominal upper bound "
          f"{far['any_rate_upper_bound']:.3f} vs acceptance {far['acceptance_max_rate']}", flush=True)
    summary = {
        'kind': 'mixed-batch drift checks; exploratory',
        'placeholders': config.get('placeholders', []),
        'degradation_limits': config['degradation_limits'],
        'provenance': provenance(config, config_text, prepared),
        'unseen_families': prepared['unseen'],
        'window_size': settings.size,
        'adware_share_range': [settings.share_min, settings.share_max],
        'decision_threshold': settings.decision_threshold,
        'detector_calibration_flows': {key: int(pool.n) for key, pool in prepared['calibration'].items()},
        'replay_pools': pool_report(prepared['replay'], settings.decision_threshold),
        'false_alarm_check': far,
        'frozen_normal_check': result['frozen'],
        'paired_check': result['paired'],
        'benign_shift_check': result['benign_shift'],
        'replay': result['replay'],
        'runtime_seconds': time.perf_counter() - started,
        'peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                              * (1 if sys.platform == 'darwin' else 1024)),
        'limitations': [
            'Batches are assembled from shuffled app pieces; they are not a natural deployment stream, and the '
            'adware share range is a simulation assumption.',
            'Labels come from the capture: every flow of an adware capture counts as adware, including routine '
            'traffic, so recall is recall on flows from adware-labelled captures.',
            'All adware was recorded 2017-06-13..16 and benign traffic mostly afterwards; features may carry '
            'recording-period differences that no batch construction removes.',
            'Per-batch degradation is measured against a paired control and is noisy; the unseen family has '
            'only a few replay captures.',
            'Nominal Clopper-Pearson bounds treat batches as independent; batches share apps.',
            'Placeholder settings above are not agreed values; results may change when they are set.',
            'One app split and one seed; replay captures were examined in earlier experiments.',
            'No retraining or decision engine is run.'],
    }
    (output / 'thresholds.json').write_text(json.dumps(asdict(result['thresholds']), indent=2, allow_nan=False) + '\n')
    (output / 'reference.json').write_text(json.dumps(prepared['reference'], indent=2, allow_nan=False) + '\n')
    for key, filename in TABLES.items():
        (output / f'{filename}.json').write_text(json.dumps(_jsonable(result[key]), indent=1) + '\n')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: summary[k] for k in ('false_alarm_check', 'frozen_normal_check', 'paired_check',
                                              'benign_shift_check')}, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--output', required=True, help='new output directory')
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == '__main__':
    main()
