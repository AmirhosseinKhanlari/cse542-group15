"""Tie-aware ranking metrics, app-cluster bootstrap, matched-rate thresholds and Wilson intervals."""
import math

import numpy as np
from scipy.stats import rankdata


def auroc(scores, positive):
    """Mann-Whitney AUROC with mid-ranks (ties count one half); NaN if a class is empty."""
    s, y = np.asarray(scores, dtype=float), np.asarray(positive, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fpr_at_tpr(scores, positive, tpr=0.95):
    """FPR of the largest threshold t whose rule `score >= t` reaches the target TPR."""
    s, y = np.asarray(scores, dtype=float), np.asarray(positive, dtype=bool)
    if not y.any() or y.all():
        return float('nan')
    t = np.quantile(s[y], 1 - tpr, method='lower')
    return float((s[~y] >= t).mean())


def cluster_bootstrap_auroc(score_sets, positive, groups, n=1000, seed=0):
    """Resample groups (apps) with replacement, separately among positive and negative groups, and recompute
    AUROC for every score in `score_sets` (dict name -> scores). Returns name -> array of n AUROCs."""
    y = np.asarray(positive, dtype=bool)
    g = np.asarray(groups)
    pos_groups, neg_groups = np.unique(g[y]), np.unique(g[~y])
    index = {k: np.flatnonzero(g == k) for k in np.unique(g)}
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n) for k in score_sets}
    for b in range(n):
        pick = np.concatenate([index[k] for k in rng.choice(pos_groups, len(pos_groups))] +
                              [index[k] for k in rng.choice(neg_groups, len(neg_groups))])
        for name, s in score_sets.items():
            out[name][b] = auroc(np.asarray(s)[pick], y[pick])
    return out


def threshold_at_rate(null_values, rate):
    """Smallest t among the null values (or -inf) with mean(null > t) <= rate; alarms fire when value > t."""
    x = np.sort(np.asarray(null_values, dtype=float))
    for t in np.concatenate([[-np.inf], np.unique(x)]):
        if (x > t).mean() <= rate:
            return float(t)
    return float(x[-1])


def wilson(k, n, z=1.96):
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(flags):
    flags = np.asarray(flags, dtype=bool)
    k, n = int(flags.sum()), len(flags)
    lo, hi = wilson(k, n)
    return {'alarms': k, 'batches': n, 'rate': k / n if n else float('nan'), 'wilson95': [lo, hi]}
