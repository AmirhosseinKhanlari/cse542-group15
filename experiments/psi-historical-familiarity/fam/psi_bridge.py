"""PSI on the familiarity layer's own int8 bins, through the unchanged `drift_detection.drift_psi` functions.

The CESNET kNN matrices are `drift_psi.bin_indices` of the raw values with `drift_psi.fit_reference` edges, so
PSI needs no second encoding: a batch's PSI is `psi_from_bins(ref, bins)`. The only deviation from
`fit_reference` is where the expected proportions come from: here the kNN reference rows H (the same
`_smooth(bincount)` that `_proportions` computes), so both detectors share one historical population.
"""
import numpy as np

from drift_detection import drift_psi


def psi_reference(names, edges, reference_bins):
    """Ordered {feature: {'edges', 'expected'}} with expected proportions from the reference bins. `edges` maps a
    feature to its inner edges, or to a `fit_reference` entry holding them."""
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


def batch_psi(ref, bins):
    """Per-feature PSI of one batch (`drift_psi.psi_from_bins`)."""
    return drift_psi.psi_from_bins(ref, np.asarray(bins, dtype=np.int16))


def window(psi_values, n):
    """A PSI-only `WindowStats`: the model-dependent signals are constant and never used here."""
    return drift_psi.WindowStats(np.asarray(psi_values, dtype=float), 0.0, 0.0, float('nan'), float('nan'), int(n))


def calibrate(ref, null_psi, n, alpha=0.05, q_feat=0.99):
    """`drift_psi.calibrate` on PSI-only null windows (defaults as deployed). Only the PSI rule is used: per-feature
    thresholds T_f and the count m. Its share of the false-alarm budget is alpha / 3, as in the deployed detector."""
    return drift_psi.calibrate(ref, [window(p, n) for p in null_psi], alpha=alpha, q_feat=q_feat)


def exceed_count(psi_values, thresholds):
    """K = number of features over T_f (the deployed PSI statistic; NaN never exceeds)."""
    T = np.asarray(list(thresholds.psi_feat.values()))
    return int((np.asarray(psi_values) > T).sum())


def psi_alarm(psi_values, thresholds, n):
    """The deployed PSI decision, `drift_psi.alarms(...)['psi']`."""
    return bool(drift_psi.alarms(window(psi_values, n), thresholds)['psi'])


def _neglog_tables(ref):
    return [-np.log(np.asarray(r['expected'])) for r in ref.values()]


def marginal_surprise(ref, bins):
    """Per-flow marginal surprise S_NB(q) = -sum_j log p_j(b_qj), with p_j the (EPS-smoothed) PSI expected
    proportions of the reference. Missing cells (negative bins) contribute nothing."""
    B = np.asarray(bins)
    out = np.zeros(len(B))
    for j, t in enumerate(_neglog_tables(ref)):
        col = B[:, j].astype(np.int64)
        ok = col >= 0
        out[ok] += t[col[ok]]
    return out


def batch_marginal_surprise(ref, bins):
    """Mean S_NB of a batch computed from per-feature bin counts, so any within-batch permutation of a column leaves
    it bit-identical (as for PSI)."""
    B = np.asarray(bins)
    total = 0.0
    for j, t in enumerate(_neglog_tables(ref)):
        col = B[:, j].astype(np.int64)
        total += float(np.bincount(col[col >= 0], minlength=len(t)) @ t)
    return total / len(B)
