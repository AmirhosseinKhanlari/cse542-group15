"""Monitor recalibration after a model replacement (M4), with the PSI reference held fixed (team decision 6).

The B1 monitor (`pipeline.kernel.monitor`, unchanged) is calibrated once, offline, for the initial model. After an
accepted update the uncertainty signal is model-dependent (it is the share of flows whose max class probability is
below `confidence`), so its threshold must be recomputed for the new model; PSI is computed from features against
the fixed reference and does not depend on the model.

`Recalibrator` reruns the existing `drift_psi.calibrate` on **the same CAL null windows** (same rule, count and seed
as the offline calibration) with the new model's scores. Because PSI does not depend on the model, `calibrate`
returns the same per-feature thresholds and joint count m; this is asserted on every recalibration, and only the
uncertainty threshold (and its null mean / sd) can change. Only eligible calibration data is used: the CAL role
(day-disjoint from TRAIN and STREAM), features only. The null PSI of each window is computed once and reused; CAL
features are reloaded for every recalibration and released afterwards (bounded steady-state memory; the reload is
part of the measured recalibration cost). Optionally the HOLD-null check of the offline calibration is repeated for
the new model (reported, never used to tune).
"""
import time
from dataclasses import asdict

import pandas as pd

from drift_detection import drift_psi
from pipeline.kernel import monitor


class Recalibrator:
    def __init__(self, workload, names, reference, thresholds, cfg, holdout_check=True):
        self.workload, self.names, self.reference, self.cfg = workload, list(names), reference, cfg
        self.initial = thresholds
        self.holdout_check = holdout_check
        self._null_psi = None
        self._windows = None

    def _load_cal(self):
        X, days = monitor.features_only(self.workload, 'CAL', self.names)
        if self._windows is None:
            self._windows = monitor.null_windows(days, self.workload.spec['batches']['flows'],
                                                 self.cfg['calibration']['windows'], self.cfg['calibration']['seed'])
            B = monitor.bins(self.reference, X, self.names)
            self._null_psi = [drift_psi.psi_from_bins(self.reference, B[w]) for w in self._windows]
        return X

    def __call__(self, forest):
        started = time.perf_counter()
        X = self._load_cal()
        _, score = forest.predict_global(pd.DataFrame(X, columns=self.names))
        del X
        null = [drift_psi.WindowStats(psi, 0.0, float((score[w] < self.cfg['confidence']).mean()), float('nan'),
                                      float('nan'), int(len(w)))
                for psi, w in zip(self._null_psi, self._windows)]
        thresholds = drift_psi.calibrate(self.reference, null, alpha=self.cfg['alpha'], q_feat=self.cfg['q_feat'])
        if (list(thresholds.psi_feat.values()) != list(self.initial.psi_feat.values())
                or thresholds.psi_m != self.initial.psi_m):
            raise RuntimeError('recalibration changed the PSI thresholds: the PSI reference must stay fixed')
        seconds = time.perf_counter() - started
        record = {'seconds': seconds, 'unc_hi': thresholds.unc_hi, 'unc_mean': thresholds.unc_mean,
                  'psi_thresholds_unchanged': True, 'windows': len(null)}
        if self.holdout_check:
            t0 = time.perf_counter()
            record['holdout_null_check'] = monitor._holdout_null_check(self.workload, forest, self.reference,
                                                                       thresholds, self.names, self.cfg)
            record['holdout_check_seconds'] = time.perf_counter() - t0
        return thresholds, record


class AdaptivePsiMonitor(monitor.PsiMonitor):
    """The B1 monitor plus recalibration of the model-dependent uncertainty threshold after an accepted update.
    Used by every arm that both monitors and retrains (B2, B2r, B3, B4u, B4), with identical settings."""

    def __init__(self, reference, thresholds, names, confidence, recalibrator, psi_file=None, batches=0):
        super().__init__(reference, thresholds, names, confidence, psi_file=psi_file, batches=batches)
        self.recalibrator = recalibrator
        self.recalibrations = []

    def model_changed(self, model):
        before = self.thresholds.unc_hi
        self.thresholds, record = self.recalibrator(model.forest)
        self.recalibrations.append({'model_version_sha256': model.version_info().get('sha256'),
                                    'unc_hi_before': before, **record})

    def thresholds_dict(self):
        return asdict(self.thresholds)


__all__ = ['AdaptivePsiMonitor', 'Recalibrator']
