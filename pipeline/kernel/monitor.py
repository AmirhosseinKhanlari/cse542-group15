"""B1: the PSI drift monitor as a coordinator component, built only from the existing `drift_detection.drift_psi`.

Semantics preserved from the standalone detector (no new detection algorithm):
- **binning:** `bin_indices` with the workload schema's decile edges (`fit_reference` on EDGE rows, constants dropped);
- **reference distribution:** per-feature expected proportions of the REF rows, `_smooth(bincount)` exactly as
  `_proportions` computes them (the familiarity bridge's `psi_reference` rule);
- **PSI per feature:** `psi_from_bins` (equal to `score_window` to 1e-12, an existing drift_psi test);
- **thresholds:** `calibrate(reference, null windows, alpha, q_feat)`: per-feature quantile T_f, joint count m, the
  uncertainty quantile, each signal alpha/3;
- **alarm rule:** `alarms(WindowStats, Thresholds)`: PSI (>= m features over T_f), flag rate, uncertainty.

Multi-class adaptation (architecture section 4.3, the only deviations; both documented and configurable later):
- uncertainty = share of flows whose **max class probability** < confidence (the binary detector's max(p, 1-p) < c);
- the binary **flag rate** has no multi-class meaning: it is held at 0.0 in null and stream windows, so its
  calibrated band is [0, 0] and it never fires; its alpha/3 share of the false-alarm budget is unused.

Null windows for calibration come from the CAL role (day-disjoint from TRAIN and STREAM): each window is drawn
without replacement from one CAL day, with the stream's batch size. CESNET has no client identity, so the original
two-stage app-piece bootstrap is not available (a documented, configurable choice). Labels are never read: features
come from feature shards and the REF selection reads only the sidecar's `rank` column.
"""
import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from drift_detection import drift_psi
from pipeline.workload.generate import KEY
from pipeline.workload.spec import sha256_json

MONITOR_CODE = ('pipeline/kernel/monitor.py', 'drift_detection/drift_psi.py')
SIGNALS = ('psi', 'uncertainty')


SIDECAR_KEYS = ('rank', 'is_null')                     # split metadata; never APP / CATEGORY


def features_only(workload, role, columns, max_rank=None, where=None):
    """Float32 features of an offline role (the classifier's view), in day then replay order. Reads feature shards
    and, only for `max_rank` / `where=(flag, value)`, the sidecar's `rank` / split-flag column; never a label column."""
    parts, days = [], []
    keys = (['rank'] if max_rank is not None else []) + ([where[0]] if where is not None else [])
    if set(keys) - set(SIDECAR_KEYS):
        raise ValueError(f'features_only may read only {SIDECAR_KEYS} from the sidecar')
    for day in workload.days(role):
        feats = pq.ParquetFile(workload.path / 'features' / role / f'{day}.parquet')
        side = pq.ParquetFile(workload.path / 'labels' / role / f'{day}.parquet') if keys else None
        for g in range(feats.num_row_groups):
            table = feats.read_row_group(g, columns=columns)
            X = np.column_stack([table[c].to_numpy().astype(np.float32, copy=False) for c in columns])
            if side is not None:
                meta = side.read_row_group(g, columns=keys)
                keep = np.ones(len(X), bool)
                if max_rank is not None:
                    keep &= meta['rank'].to_numpy() < max_rank
                if where is not None:
                    keep &= meta[where[0]].to_numpy() == where[1]
                X = X[keep]
            parts.append(X)
            days.append(np.full(len(X), day, dtype=object))
    return np.concatenate(parts), np.concatenate(days)


def psi_reference(names, edges, reference_bins):
    """{feature: {'edges', 'expected'}} with expected proportions of the reference bins (`_smooth(bincount)`, the
    same as `_proportions`). Copied from the familiarity bridge (`fam/psi_bridge.py`, unmerged branch), unchanged."""
    B = np.asarray(reference_bins)
    if B.shape[1] != len(names) or (B < 0).any():
        raise ValueError('reference bins must be complete and match the feature list')
    ref = {}
    for j, n in enumerate(names):
        e = list(edges[n]['edges'] if isinstance(edges[n], dict) else edges[n])
        counts = np.bincount(B[:, j].astype(np.int64), minlength=len(e) + 1)
        if len(counts) != len(e) + 1:
            raise ValueError(f'bin index out of range for {n}')
        ref[n] = {'edges': e, 'expected': drift_psi._smooth(counts.astype(float)).tolist()}
    return ref


def bins(reference, X, names):
    return drift_psi.bin_indices(reference, pd.DataFrame(X, columns=names))


def window_stats(reference, B, max_probability, confidence):
    """The detector's WindowStats for one window (flag rate held at 0.0; F1/recall are evaluation-only: NaN)."""
    return drift_psi.WindowStats(drift_psi.psi_from_bins(reference, B), 0.0,
                                 float((np.asarray(max_probability) < confidence).mean()),
                                 float('nan'), float('nan'), int(len(B)))


def null_windows(days, size, count, seed):
    """Row indices of `count` null windows, each drawn without replacement from one CAL day (days in rotation)."""
    rng = np.random.default_rng(seed)
    by_day = {d: np.flatnonzero(days == d) for d in sorted(set(days.tolist()))}
    order = sorted(by_day)
    out = []
    for i in range(count):
        rows = by_day[order[i % len(order)]]
        out.append(np.sort(rng.choice(rows, size=min(size, len(rows)), replace=False)))
    return out


def monitor_key(workload, model_record, cfg):
    from pipeline.provenance import REPO, file_sha256
    return sha256_json({'content_id': workload.manifest['content_id'], 'schema_id': workload.schema_id,
                        'model_sha256': model_record['sha256'], 'drift': cfg,
                        'code': {n: file_sha256(REPO / n) for n in MONITOR_CODE}})


def calibrate(workload, forest, model_record, cfg, artifacts_root):
    """Offline (phase P3): reference from REF rows, thresholds from CAL null windows scored by the frozen model.
    Writes `<artifacts>/monitors/<key>/{reference,thresholds,calibration}.json`; reuses an existing key."""
    from pipeline.bench.measure import PhaseMeter
    key = monitor_key(workload, model_record, cfg)
    final = Path(artifacts_root) / 'monitors' / key
    if (final / 'calibration.json').exists():
        return {**json.loads((final / 'calibration.json').read_text()), 'reused': True, 'path': str(final)}
    names = workload.feature_columns(model_record['settings']['feature_set'])
    edges = workload.schema['binning']['edges']
    with PhaseMeter('P3_calibrate') as phase:
        t = time.perf_counter()
        ref_rows = workload.manifest['roles']['TRAIN']['subroles']['REF']['rows']
        X_ref, _ = features_only(workload, 'TRAIN', names, max_rank=ref_rows)
        reference = psi_reference(names, edges, bins({n: {'edges': edges[n]} for n in names}, X_ref, names))
        del X_ref
        X_cal, days = features_only(workload, 'CAL', names)
        _, score = forest.predict_global(pd.DataFrame(X_cal, columns=names))
        B_cal = bins(reference, X_cal, names)
        windows = null_windows(days, workload.spec['batches']['flows'], cfg['calibration']['windows'],
                               cfg['calibration']['seed'])
        null = [window_stats(reference, B_cal[w], score[w], cfg['confidence']) for w in windows]
        thresholds = drift_psi.calibrate(reference, null, alpha=cfg['alpha'], q_feat=cfg['q_feat'])
        holdout = _holdout_null_check(workload, forest, reference, thresholds, names, cfg)
        seconds = time.perf_counter() - t
    final.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'.{key}.partial-', dir=final.parent))
    drift_psi.save_json(reference, work / 'reference.json')
    drift_psi.save_json(asdict(thresholds), work / 'thresholds.json')
    from pipeline.provenance import file_sha256
    record = {'record_kind': 'monitor_calibration', 'schema_version': 1, 'monitor_key': key, 'config': cfg,
              'features': names, 'reference_rows': ref_rows, 'calibration_rows': int(len(days)),
              'null_windows': len(windows), 'window_size': workload.spec['batches']['flows'],
              'reference_sha256': file_sha256(work / 'reference.json'),
              'thresholds_sha256': file_sha256(work / 'thresholds.json'),
              'thresholds_summary': {'psi_m': thresholds.psi_m, 'flag_band': [thresholds.flag_lo, thresholds.flag_hi],
                                     'unc_hi': thresholds.unc_hi, 'alpha': thresholds.alpha},
              'provenance': {'workload_id': workload.workload_id, 'content_id': workload.manifest['content_id'],
                             'schema_id': workload.schema_id, 'model_sha256': model_record['sha256'],
                             'reference': f'TRAIN ranks < {ref_rows} (REF), features only',
                             'null': 'CAL role, one day per window, without replacement, stream batch size'},
              'holdout_null_check': holdout, 'seconds': seconds, 'phase': phase.record}
    (work / 'calibration.json').write_text(json.dumps(record, indent=1, allow_nan=False) + '\n')
    os.chmod(work, 0o755)
    if final.exists():
        shutil.rmtree(work)
        return calibrate(workload, forest, model_record, cfg, artifacts_root)
    os.rename(work, final)
    return {**record, 'reused': False, 'path': str(final)}


def _holdout_null_check(workload, forest, reference, thresholds, names, cfg):
    """Realized alarm rate of the calibrated rule on independent null windows from HOLD-null (day-disjoint from
    CAL), with a one-sided Clopper-Pearson upper bound (`drift_psi.cp_upper`). Reported, never used to tune."""
    if 'HOLD' not in workload.spec['roles']:
        return {'na': 'not_applicable', 'reason': 'workload has no HOLD role'}
    X, days = features_only(workload, 'HOLD', names, where=('is_null', True))
    if not len(X):
        return {'na': 'unavailable', 'reason': 'HOLD-null is empty'}
    _, score = forest.predict_global(pd.DataFrame(X, columns=names))
    B = bins(reference, X, names)
    windows = null_windows(days, workload.spec['batches']['flows'], cfg['calibration']['windows'],
                           cfg['calibration']['seed'] + 1)
    fired = [drift_psi.alarms(window_stats(reference, B[w], score[w], cfg['confidence']), thresholds) for w in windows]
    k = sum(bool(f['any']) for f in fired)
    return {'windows': len(windows), 'rows': int(len(X)), 'alarms': k, 'rate': k / len(windows),
            'cp_upper_95': drift_psi.cp_upper(k, len(windows)),
            'by_signal': {s: sum(bool(f[s]) for f in fired) for s in ('psi', 'flag', 'uncertain')},
            'nominal_alpha': cfg['alpha'],
            'note': 'HOLD-null windows overlap in rows (drawn with replacement across windows); not independent trials'}


def load(directory):
    directory = Path(directory)
    record = json.loads((directory / 'calibration.json').read_text())
    from pipeline.provenance import file_sha256
    for name in ('reference', 'thresholds'):
        if file_sha256(directory / f'{name}.json') != record[f'{name}_sha256']:
            raise ValueError(f'monitor {name}.json hash mismatch')
    reference = drift_psi.load_reference(directory / 'reference.json')
    thresholds = drift_psi.Thresholds(**json.loads((directory / 'thresholds.json').read_text()))
    return reference, thresholds, record


class PsiMonitor:
    """Coordinator monitor: observes features and the model's max probability, never labels or the model state.
    Writes per-batch, per-feature PSI to `psi.npy` (bounded: batches x features float64)."""

    def __init__(self, reference, thresholds, names, confidence, psi_file=None, batches=0):
        if list(reference) != list(thresholds.psi_feat) or list(reference) != list(names):
            raise ValueError('reference, thresholds and features must have the same feature order')
        self.reference, self.thresholds, self.names, self.confidence = reference, thresholds, list(names), confidence
        self.T = np.asarray(list(thresholds.psi_feat.values()))
        self.psi = (np.lib.format.open_memmap(psi_file, mode='w+', dtype=np.float64, shape=(batches, len(names)))
                    if psi_file is not None else None)
        self.alarms = []                     # (t, segment, psi_k, signals that fired): drift events for M4
        self.alarm_count = {'any': 0, 'psi': 0, 'flag': 0, 'uncertain': 0}

    def start(self, model):
        pass                                  # calibrated offline (phase P3)

    def observe(self, batch, output, context):
        stats = window_stats(self.reference, bins(self.reference, batch.X, self.names), output.score, self.confidence)
        fired = drift_psi.alarms(stats, self.thresholds)
        if self.psi is not None:
            self.psi[batch.t] = stats.psi
        over = [self.names[j] for j in np.flatnonzero(stats.psi > self.T)]
        for key in self.alarm_count:
            self.alarm_count[key] += bool(fired[key])
        if fired['any']:
            self.alarms.append({'t': batch.t, 'segment': batch.segment, 'psi_k': int(fired['k']),
                                'fired': [k for k in ('psi', 'flag', 'uncertain') if fired[k]]})
        return {'alarm': bool(fired['any']), 'alarm_psi': bool(fired['psi']), 'alarm_flag': bool(fired['flag']),
                'alarm_uncertain': bool(fired['uncertain']), 'psi_k': int(fired['k']), 'flag_rate': stats.flag_rate,
                'uncertain': stats.uncertain, 'psi_mean': float(np.nanmean(stats.psi)),
                'psi_max': float(np.nanmax(stats.psi)), 'features_over': over}

    def model_changed(self, model):
        raise NotImplementedError('B1 never changes the model; recalibration after updates is M4')

    def close(self):
        if self.psi is not None:
            self.psi.flush()

    def digest(self):
        return hashlib.sha256(np.ascontiguousarray(self.psi).tobytes()).hexdigest() if self.psi is not None else None
