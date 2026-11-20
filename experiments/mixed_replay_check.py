"""False-alarm check and scheduled mixed-batch replay, driven by configs/drift_experiment.yaml.

Steps:
1. Fit the PSI reference on training-app flows.
2. Score the detector calibration and replay apps once with the frozen model.
3. False-alarm check: app-grouped K-fold on detector calibration apps, with
   each batch's adware share drawn from the configured normal range.
4. Calibrate final thresholds on all detector calibration apps (same range).
5. Replay mixed batches of replay apps following the configured schedule
   (known families only, then the unseen family mixed in).

The alarm means "traffic looks different from normal; check the classifier".
No retraining or decision engine is run.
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

from drift_detection.drift_psi import detection_delay
from experiments.threshold_drift_replay import file_sha256, training_reference
from pipeline.app_groups import AppGroups
from pipeline.classifier import BaselineClassifier
from pipeline.experiment_config import DEFAULT_CONFIG, load_config
from pipeline.mixed_windows import (SIGNALS, WindowSettings, build_pools, calibrate_range, false_alarm_check,
                                    paired_unseen_check, scheduled_replay)


def _jsonable(table):
    return json.loads(table.to_json(orient='records'))


def replay_summary(table, stopped_early, window_size):
    """Alarm and classifier results before and after the unseen family arrives."""
    out = {'batches': len(table), 'stopped_early': stopped_early}
    if table.empty:
        return out
    for name, part in (('before_unseen', table[table.unseen_fraction == 0]),
                       ('with_unseen', table[table.unseen_fraction > 0])):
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
    delay = detection_delay(table.rename(columns={'unseen_fraction': 'unseen_share'}).assign(phase='monitor'),
                            window_size)
    out['detection_delay'] = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in delay.items()}
    return out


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
                              model.predict_adware_probability, unseen)
    if calibration['unseen'].n:
        raise ValueError('unseen family present in detector calibration apps')
    print('Scoring replay apps', flush=True)
    replay_pools = build_pools(groups.replay_batches(data), reference, model.predict_adware_probability, unseen)
    del model
    gc.collect()
    return {'groups': groups, 'unseen': unseen, 'reference': reference, 'calibration': calibration,
            'replay': replay_pools, 'model_sha256': file_sha256(config['inputs']['model'])}


def evaluate(config, prepared):
    """False-alarm check, final calibration, paired check and scheduled replay for one set of settings."""
    settings = WindowSettings.from_config(config)
    seed, detector = config['seed'], config['detector']
    reference, calibration = prepared['reference'], prepared['calibration']
    far_table, far = false_alarm_check(
        calibration['benign'], calibration['known'], reference, settings,
        folds=config['false_alarm_check']['folds'], bootstrap_windows=detector['bootstrap_windows'],
        alpha=detector['false_alarm_target'], q_feat=detector['psi_feature_quantile'],
        bound_confidence=config['false_alarm_check']['bound_confidence'], seed=seed)
    thresholds = calibrate_range(calibration['benign'], calibration['known'], reference, settings,
                                 bootstrap_windows=detector['bootstrap_windows'],
                                 alpha=detector['false_alarm_target'], q_feat=detector['psi_feature_quantile'],
                                 rng=np.random.default_rng(seed + 1))
    replay_table, stopped = scheduled_replay(prepared['replay'], reference, thresholds, settings,
                                             config['replay']['schedule'], seed + 2)
    paired_table, paired = paired_unseen_check(prepared['replay'], reference, thresholds, settings,
                                               config['paired_check']['unseen_fractions'],
                                               config['paired_check']['batches'], seed + 3)
    return {'far_table': far_table, 'far': far, 'thresholds': thresholds, 'replay_table': replay_table,
            'replay': replay_summary(replay_table, stopped, settings.size),
            'paired_table': paired_table, 'paired': paired}


def run(config_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    config_text = Path(config_path).read_text()
    config = load_config(config_path)
    (output / 'config.yaml').write_text(config_text)
    if config.get('placeholders'):
        print(f"NOTE: placeholder settings not yet agreed: {', '.join(config['placeholders'])}", flush=True)
    settings = WindowSettings.from_config(config)
    prepared = prepare(config)
    groups, unseen, reference = prepared['groups'], prepared['unseen'], prepared['reference']
    replay_pools = prepared['replay']
    calibration_counts = {key: int(pool.n) for key, pool in prepared['calibration'].items()}
    print('False-alarm check, calibration and scheduled replay', flush=True)
    result = evaluate(config, prepared)
    far, thresholds, replay = result['far'], result['thresholds'], result['replay']
    print(f"  {far['any_alarms']}/{far['test_batches']} normal batches alarmed; "
          f"upper bound {far['any_rate_upper_bound']:.3f} vs target {far['false_alarm_target']}", flush=True)

    summary = {
        'kind': 'mixed-batch false-alarm check and scheduled replay; exploratory',
        'placeholders': config.get('placeholders', []),
        'config_sha256': hashlib.sha256(config_text.encode()).hexdigest(),
        'model_sha256': prepared['model_sha256'],
        'dataset_sha256': groups.dataset_sha256,
        'unseen_families': unseen,
        'window_size': settings.size,
        'adware_share_range': [settings.share_min, settings.share_max],
        'decision_threshold': settings.decision_threshold,
        'detector_calibration_flows': calibration_counts,
        'replay_pool_flows': {key: int(pool.n) for key, pool in replay_pools.items()},
        'classifier_recall_by_pool': {key: float((pool.P > settings.decision_threshold).mean())
                                      for key, pool in replay_pools.items() if key != 'benign'},
        'false_alarm_check': far,
        'paired_check': result['paired'],
        'replay': replay,
        'runtime_seconds': time.perf_counter() - started,
        'peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                              * (1 if sys.platform == 'darwin' else 1024)),
        'limitations': [
            'Batches are assembled from shuffled app pieces; they are not a natural deployment stream.',
            f"The detector calibration group has only {far['known_adware_apps']} adware apps, so "
            'app-to-app variation of known adware is weakly represented.',
            'All adware was recorded 2017-06-13..16 and benign traffic afterwards; features may carry '
            'recording-period differences that no batch construction removes.',
            'Placeholder settings above are not agreed values; results may change when they are set.',
            'One app split, one seed and one unseen family; replay apps were examined in earlier experiments.',
            'No retraining or decision engine is run.'],
    }
    (output / 'thresholds.json').write_text(json.dumps(asdict(thresholds), indent=2, allow_nan=False) + '\n')
    (output / 'reference.json').write_text(json.dumps(reference, indent=2, allow_nan=False) + '\n')
    for name in ('far_table', 'replay_table', 'paired_table'):
        filename = {'far_table': 'false_alarm_batches', 'replay_table': 'replay_batches',
                    'paired_table': 'paired_batches'}[name]
        (output / f'{filename}.json').write_text(json.dumps(_jsonable(result[name]), indent=1) + '\n')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: summary[k] for k in ('false_alarm_check', 'paired_check', 'replay')}, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--output', required=True, help='new output directory')
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == '__main__':
    main()
