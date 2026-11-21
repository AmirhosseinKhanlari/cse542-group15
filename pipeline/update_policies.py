"""Step 2 of the update-strategy comparison: WHEN to update.

- `ScheduledPolicy` (in `pipeline.update_strategies`): an update opportunity after every
  `interval`-th batch.
- `AlarmPolicy`: an update opportunity after a batch on which the drift detector alarmed,
  at least `cooldown` batches after the last update that was actually performed.

`DetectorMonitor` applies the frozen v3 detector to each replay batch, using the strategy's
CURRENT model and decision threshold, because the flag-rate and uncertainty signals depend on
the model. Its initial thresholds are calibrated exactly as in the v3 detector baseline
(`experiments/mixed_replay_check.py`). After every performed update it can recalibrate on the
detector calibration apps scored by the updated model, so that "normal" means normal for the
current model. An alarm counts as one investigation.
"""
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from drift_detection.drift_psi import WindowStats, alarms, bin_indices, psi_from_bins
from pipeline.mixed_windows import TaggedPool, calibrate_range
from pipeline.run_cache import array_digest


class AlarmPolicy:
    """Update after an alarm, once `cooldown` batches have passed since the last performed update."""
    name = 'alarm'

    def __init__(self, cooldown):
        if cooldown < 1:
            raise ValueError('cooldown must be at least 1 batch')
        self.cooldown = cooldown
        self.last_update = None

    def opportunity(self, t, signals):
        if not signals or not signals['alarm']:
            return False
        return self.last_update is None or t - self.last_update >= self.cooldown

    def done(self, t, performed):
        if performed:
            self.last_update = t


def bins_for(reference, X, feature_names, chunk=100000):
    """PSI bin indices of every row (model-independent, so computed once)."""
    parts = [bin_indices(reference, pd.DataFrame(X[start:start + chunk], columns=list(feature_names)))
             for start in range(0, len(X), chunk)]
    return np.concatenate(parts) if parts else np.empty((0, len(reference)), dtype=np.int16)


class DetectorMonitor:
    """The frozen v3 detector applied to each batch with the strategy's current model and threshold."""

    def __init__(self, reference, replay_bins, calibration, calibration_bins, settings, *, bootstrap_windows,
                 alpha, q_feat, seed, recalibrate):
        self.reference = reference
        self.replay_bins = replay_bins
        self.calibration = calibration            # GroupData of detector calibration flows (known families only)
        self.calibration_bins = calibration_bins
        self.settings = settings
        self.bootstrap_windows, self.alpha, self.q_feat, self.seed = bootstrap_windows, alpha, q_feat, seed
        self.recalibrate = recalibrate
        self.thresholds = None
        self.calibrations = 0                    # initial calibration + recalibrations
        self.calibration_seconds = 0.0
        self.initial_calibration_seconds = 0.0
        self.recalibrations = 0
        self.recalibration_seconds = 0.0
        self.calibration_digest = None           # array_digest of the calibration flows, computed once

    def calibrate(self, strategy):
        """Thresholds from bootstrap normal batches of the calibration apps, scored by the strategy's model.

        With the frozen model and threshold 0.20 this reproduces the v3 baseline's final thresholds
        (same pools, same settings, same generator seed). Scoring is bitwise deterministic, so it does
        exactly, field for field. Loading or rebuilding the strategy's forest is not counted here.
        """
        started, loading = time.perf_counter(), strategy.materialize_seconds
        cal = self.calibration
        if strategy.fingerprint is not None and self.calibration_digest is None:
            self.calibration_digest = array_digest(cal.X)
        P = strategy.adware_probability(cal.X, digest=self.calibration_digest)
        pools = {}
        for key, mask in (('benign', cal.y == 0), ('known', cal.y == 1)):
            pools[key] = TaggedPool(self.calibration_bins[mask], P[mask], cal.y[mask].astype(bool), cal.family[mask],
                                    cal.identity[mask])
        settings = replace(self.settings, decision_threshold=strategy.threshold)
        self.thresholds = calibrate_range(pools['benign'], pools['known'], self.reference, settings,
                                          bootstrap_windows=self.bootstrap_windows, alpha=self.alpha,
                                          q_feat=self.q_feat, rng=np.random.default_rng(self.seed))
        self.calibrations += 1
        self.calibration_seconds += time.perf_counter() - started - (strategy.materialize_seconds - loading)

    def start(self, strategy):
        before = self.calibration_seconds
        self.calibrate(strategy)
        self.initial_calibration_seconds = self.calibration_seconds - before

    def check(self, rows, probability, threshold):
        stats = WindowStats(psi_from_bins(self.reference, self.replay_bins[rows]),
                            float((probability > threshold).mean()),
                            float((np.maximum(probability, 1 - probability) < self.settings.confidence).mean()),
                            float('nan'), float('nan'), len(rows))
        alarm = alarms(stats, self.thresholds)
        return {'alarm': bool(alarm['any']), 'alarm_psi': bool(alarm['psi']), 'alarm_flag': bool(alarm['flag']),
                'alarm_uncertain': bool(alarm['uncertain']), 'psi_k': int(alarm['k']),
                'flag_rate': stats.flag_rate, 'uncertain': stats.uncertain}

    def model_changed(self, strategy):
        if self.recalibrate:
            before = self.calibration_seconds
            self.calibrate(strategy)
            self.recalibrations += 1
            self.recalibration_seconds += self.calibration_seconds - before
