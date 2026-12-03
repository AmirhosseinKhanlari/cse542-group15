"""Metrics and resampling for the selective-familiarity study.

The functions here are deliberately small and testable.  Selection is always deterministic given a score, the
row identifiers and a fixed seed; no metric silently drops rows or turns an undefined ratio into a number.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)


# ------------------------------------------------------------------------------------------------ deterministic order


def tie_key(row_uid: np.ndarray, seed: int) -> np.ndarray:
    """Stable 64-bit key from a row id and the frozen seed (splitmix64 finaliser).

    The key is independent of labels, predictions and scores.  It is used only to break exact score ties, so the
    selected set is deterministic and does not depend on the input row order.
    """
    x = np.asarray(row_uid, dtype=np.uint64) ^ np.uint64(seed & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over='ignore'):
        x = (x + np.uint64(0x9E3779B97F4A7C15)) & MASK64
        x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & MASK64
        x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & MASK64
        x = x ^ (x >> np.uint64(31))
    return x


def ranking(score: np.ndarray, row_uid: np.ndarray, tail: str, seed: int) -> np.ndarray:
    """Indices from most to least selected for ``tail='high'`` (or the reverse for ``'low'``)."""
    score = np.asarray(score, dtype=float)
    if len(score) != len(row_uid):
        raise ValueError('score and row_uid have different lengths')
    if not np.isfinite(score).all():
        raise ValueError('scores must be finite for deterministic ranking')
    key = tie_key(row_uid, seed)
    if tail == 'high':
        return np.lexsort((key, -score))
    if tail == 'low':
        return np.lexsort((key, score))
    raise ValueError("tail must be 'high' or 'low'")


def select_fraction(score: np.ndarray, row_uid: np.ndarray, coverage: float, tail: str, seed: int) -> np.ndarray:
    """Exact deterministic top-``m`` selection (fixed-budget ranking).

    ``m = round(coverage * n)`` is the same for every method given the same population and coverage.  Exact score
    ties are split by the frozen label-independent key, so the selected set does not depend on input row order.
    This is the matched-budget comparison used by the experiments.  It is not necessarily a pure threshold rule: if
    the budget falls inside an atom, the boundary atom is split.
    """
    n = len(score)
    if not 0 < coverage <= 1:
        raise ValueError('coverage must be in (0, 1]')
    m = matched_budget_count(n, coverage)
    order = ranking(score, row_uid, tail, seed)
    selected = np.zeros(n, dtype=bool)
    selected[order[:m]] = True
    return selected


def threshold_from_validation(score: np.ndarray, coverage: float, tail: str) -> float:
    """A deployable threshold whose *validation* selection rate is closest to ``coverage``.

    With discrete scores an exact coverage may be unattainable.  The candidates are the observed scores plus the
    two open ends; the selected threshold is the one whose validation coverage is closest to the target, with ties
    resolved toward the smaller selected set (a conservative rule fixed before evaluation).
    """
    score = np.asarray(score, dtype=float)
    if not 0 < coverage <= 1:
        raise ValueError('coverage must be in (0, 1]')
    if coverage == 1:
        return -np.inf if tail == 'high' else np.inf
    if len(score) == 0:
        raise ValueError('empty validation scores')
    values = np.unique(score)
    candidates = np.concatenate(([values[0] - 0.5], values, [values[-1] + 0.5]))
    if tail == 'high':
        rates = np.array([(score > v).mean() for v in candidates])
    elif tail == 'low':
        rates = np.array([(score < v).mean() for v in candidates])
    else:
        raise ValueError("tail must be 'high' or 'low'")
    err = np.abs(rates - coverage)
    best = np.flatnonzero(err == err.min())
    # Conservative tie-break: the candidate with the smaller realised validation rate.
    chosen = best[np.argmin(rates[best])]
    return float(candidates[chosen])


def select_threshold(score: np.ndarray, threshold: float, tail: str) -> np.ndarray:
    """Select the strict tail at a fixed threshold.

    The strict inequality is the pipeline convention: a high tail is ``S > tau`` and a low tail is ``S < tau``.
    Rows exactly at ``tau`` are *not* selected.  On a discrete score this means the threshold's atom is excluded;
    the caller must report the realised coverage and the size of the excluded atom.
    """
    score = np.asarray(score, dtype=float)
    if tail == 'high':
        return score > threshold
    if tail == 'low':
        return score < threshold
    raise ValueError("tail must be 'high' or 'low'")


def matched_budget_count(n: int, coverage: float) -> int:
    """The exact number of rows selected at a fixed budget (at least one, at most ``n``)."""
    if n <= 0:
        raise ValueError('n must be positive')
    if not 0 < coverage <= 1:
        raise ValueError('coverage must be in (0, 1]')
    return min(n, max(1, int(round(coverage * n))))


def attainable_coverages(score: np.ndarray, tail: str) -> np.ndarray:
    """Coverage values attainable by a strict threshold on a discrete score.

    For a high tail, a threshold ``tau`` selects ``S > tau``; for a low tail, ``S < tau``.  The returned values are
    the distinct realised coverages over all thresholds at the observed support points, plus 0 and 1.
    """
    score = np.asarray(score, dtype=float)
    if len(score) == 0:
        return np.array([0.0, 1.0])
    values = np.unique(score)
    if tail == 'high':
        rates = np.array([(score > v).mean() for v in values])
    elif tail == 'low':
        rates = np.array([(score < v).mean() for v in values])
    else:
        raise ValueError("tail must be 'high' or 'low'")
    return np.unique(np.concatenate(([0.0], rates, [1.0])))


def threshold_diagnostics(score: np.ndarray, threshold: float, tail: str) -> dict:
    """Describe a deployable strict-threshold policy, including the untouched boundary atom."""
    score = np.asarray(score, dtype=float)
    selected = select_threshold(score, threshold, tail)
    tie = score == threshold
    return {
        'threshold': float(threshold),
        'tail': tail,
        'n': int(len(score)),
        'selected': int(selected.sum()),
        'coverage': float(selected.mean()) if len(score) else 0.0,
        'boundary_atom': int(tie.sum()),
        'boundary_selected': 0,
        'boundary_fraction_selected': 0.0,
        'attainable_coverages': attainable_coverages(score, tail).tolist(),
    }


def fixed_budget_diagnostics(score: np.ndarray, selected: np.ndarray, tail: str) -> dict:
    """Describe a fixed-budget selection, including the split boundary atom.

    The fixed-budget rule can split an atom of a discrete score.  This reports the boundary value, the atom size,
    and the fraction of the atom that was selected.  It is diagnostic only; the selection itself is produced by
    :func:`select_fraction` with the frozen tie key.
    """
    score = np.asarray(score, dtype=float)
    selected = np.asarray(selected, dtype=bool)
    if score.shape != selected.shape:
        raise ValueError('score and selected differ in shape')
    if not selected.any():
        return {'boundary': None, 'tail': tail, 'boundary_atom': 0, 'boundary_selected': 0,
                'boundary_fraction_selected': 0.0}
    if tail == 'high':
        boundary = float(score[selected].min())
    elif tail == 'low':
        boundary = float(score[selected].max())
    else:
        raise ValueError("tail must be 'high' or 'low'")
    atom = score == boundary
    return {
        'boundary': boundary,
        'tail': tail,
        'boundary_atom': int(atom.sum()),
        'boundary_selected': int((atom & selected).sum()),
        'boundary_fraction_selected': float((atom & selected).sum() / atom.sum()) if atom.any() else 0.0,
    }


# ------------------------------------------------------------------------------------------------ core metrics


def safe_ratio(num: float, den: float) -> float | None:
    if den is None or den == 0 or not np.isfinite(den):
        return None
    return float(num) / float(den)


@dataclass(frozen=True)
class SelectionStats:
    n_population: int
    n_selected: int
    coverage: float
    n_errors_population: int
    n_errors_selected: int
    error_population: float | None
    error_selected: float | None
    enrichment: float | None
    captured: float | None
    captured_n: int
    sufficient: bool

    def as_dict(self) -> dict:
        return {
            'n_population': self.n_population,
            'n_selected': self.n_selected,
            'coverage': self.coverage,
            'n_errors_population': self.n_errors_population,
            'n_errors_selected': self.n_errors_selected,
            'error_population': self.error_population,
            'error_selected': self.error_selected,
            'enrichment': self.enrichment,
            'captured': self.captured,
            'captured_n': self.captured_n,
            'sufficient': self.sufficient,
        }


def selection_stats(error: np.ndarray, selected: np.ndarray, *, min_selected: int = 50,
                    min_errors: int = 10) -> SelectionStats:
    error = np.asarray(error, dtype=bool)
    selected = np.asarray(selected, dtype=bool)
    if error.shape != selected.shape:
        raise ValueError('error and selected have different shapes')
    n, m = len(error), int(selected.sum())
    e_all, e_sel = int(error.sum()), int(error[selected].sum())
    pi = safe_ratio(e_all, n)
    rate = safe_ratio(e_sel, m)
    enrich = safe_ratio(rate, pi) if rate is not None and pi else None
    captured = safe_ratio(e_sel, e_all) if e_all else None
    sufficient = m >= min_selected and e_sel >= min_errors and e_all >= min_errors
    return SelectionStats(n, m, m / n if n else 0.0, e_all, e_sel, pi, rate, enrich, captured, e_sel, sufficient)


def class_error_rates(y: np.ndarray, pred: np.ndarray, selected: np.ndarray) -> dict:
    """Per-true-class error rate among selected and population rows (classes with no selected rows are omitted)."""
    y = np.asarray(y)
    wrong = np.asarray(pred) != y
    selected = np.asarray(selected, dtype=bool)
    out = {}
    for c in np.unique(y):
        pop = y == c
        sel = pop & selected
        out[int(c)] = {
            'population': int(pop.sum()),
            'selected': int(sel.sum()),
            'error_population': safe_ratio(int(wrong[pop].sum()), int(pop.sum())),
            'error_selected': safe_ratio(int(wrong[sel].sum()), int(sel.sum())),
        }
    return out


def composition(labels: np.ndarray, selected: np.ndarray, *, top: int = 10) -> dict:
    """Selected vs population composition of an integer label (application or class)."""
    labels = np.asarray(labels)
    selected = np.asarray(selected, dtype=bool)
    vals, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    sel_vals, sel_counts = np.unique(labels[selected], return_counts=True)
    mapping = dict(zip(vals.tolist(), counts.tolist()))
    sel_mapping = dict(zip(sel_vals.tolist(), sel_counts.tolist()))
    shares = np.array([sel_mapping.get(int(v), 0) / max(1, selected.sum()) for v in vals])
    order = np.argsort(-counts)[:top]
    return {
        'n_labels_population': int(len(vals)),
        'n_labels_selected': int(len(sel_vals)),
        'entropy_population': float(-(p * np.log(p)).sum()) if len(p) else None,
        'entropy_selected': float(-(shares[shares > 0] * np.log(shares[shares > 0])).sum()) if selected.any() else None,
        'max_share_population': float(p.max()) if len(p) else None,
        'max_share_selected': float(shares.max()) if selected.any() else None,
        'top': [
            {'label': int(vals[i]), 'population': int(counts[i]), 'selected': int(sel_mapping.get(int(vals[i]), 0))}
            for i in order
        ],
    }


def roc_auc(y: np.ndarray, score: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, dtype=bool)
    if not len(y) or y.all() or not y.any():
        return None
    return float(roc_auc_score(y, np.asarray(score, dtype=float)))


def average_precision(y: np.ndarray, score: np.ndarray) -> float | None:
    from sklearn.metrics import average_precision_score
    y = np.asarray(y, dtype=bool)
    if not len(y) or y.all() or not y.any():
        return None
    return float(average_precision_score(y, np.asarray(score, dtype=float)))


def log_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-15) -> float | None:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    if not len(y):
        return None
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if not len(y):
        return None
    return float(np.mean((p - y) ** 2))


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    """Intercept/slope of the logit calibration and expected calibration error."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    if not len(y) or y.all() or not y.any():
        return {'intercept': None, 'slope': None, 'ece': None}
    z = np.log(p / (1 - p))
    A = np.column_stack([np.ones(len(z)), z])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    order = np.argsort(p)
    chunks = np.array_split(order, min(bins, len(order)))
    ece = 0.0
    for c in chunks:
        if not len(c):
            continue
        ece += len(c) / len(y) * abs(float(y[c].mean()) - float(p[c].mean()))
    return {'intercept': float(coef[0]), 'slope': float(coef[1]), 'ece': float(ece)}


# ------------------------------------------------------------------------------------------------ resampling


def cluster_index(clusters: Sequence, rows: np.ndarray | None = None) -> tuple[np.ndarray, list[np.ndarray]]:
    """Map arbitrary cluster labels to integer ids and row-index lists."""
    clusters = np.asarray(clusters)
    if rows is not None:
        clusters = clusters[rows]
    uniq, inv = np.unique(clusters, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    return inv, groups


def cluster_bootstrap_groups(n_rows: int, clusters: Sequence, n_boot: int, seed: int) -> list[np.ndarray]:
    """Row-index arrays for a cluster bootstrap (clusters sampled with replacement)."""
    clusters = np.asarray(clusters)
    if len(clusters) != n_rows:
        raise ValueError('cluster labels and rows differ')
    _, groups = cluster_index(clusters)
    rng = np.random.default_rng(seed)
    g = len(groups)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, g, size=g)
        out.append(np.concatenate([groups[i] for i in pick]))
    return out


def block_cluster_labels(batch: np.ndarray, day: np.ndarray, block: int = 20) -> np.ndarray:
    """Contiguous batch blocks within a day; useful where individual flows are not independent."""
    batch = np.asarray(batch)
    day = np.asarray(day)
    block_id = batch // int(block)
    _, labels = np.unique(np.column_stack([day.astype(str), block_id.astype(str)]), axis=0, return_inverse=True)
    return labels.ravel()


def fold_bootstrap(values: Iterable[float], n_boot: int, seed: int) -> dict:
    """Bootstrap the mean of per-fold/per-day values (the fold is the independent replicate)."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return {'mean': None, 'ci95_lo': None, 'ci95_hi': None, 'n': 0}
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(v, len(v), replace=True).mean() for _ in range(n_boot)])
    return {'mean': float(v.mean()), 'ci95_lo': float(np.quantile(means, 0.025)),
            'ci95_hi': float(np.quantile(means, 0.975)), 'n': int(len(v)), 'min': float(v.min()), 'max': float(v.max())}


def bootstrap_ratio(num: np.ndarray, den: np.ndarray, clusters: Sequence, n_boot: int, seed: int) -> dict:
    """Cluster-bootstrap a ratio of sums (enrichment or captured fraction) from per-row contributions."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    if len(num) != len(den):
        raise ValueError('num and den differ')
    _, groups = cluster_index(clusters)
    rng = np.random.default_rng(seed)
    vals = []
    g = len(groups)
    for _ in range(n_boot):
        pick = rng.integers(0, g, size=g)
        n = sum(num[groups[i]].sum() for i in pick)
        d = sum(den[groups[i]].sum() for i in pick)
        if d > 0:
            vals.append(n / d)
    if not vals:
        return {'point': None, 'ci95_lo': None, 'ci95_hi': None}
    return {'point': float(num.sum() / den.sum()) if den.sum() else None,
            'ci95_lo': float(np.quantile(vals, 0.025)), 'ci95_hi': float(np.quantile(vals, 0.975))}


def _cluster_aggregates(values: np.ndarray, clusters: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Sum of ``values`` and row count per cluster."""
    inv, _ = cluster_index(clusters)
    g = int(inv.max()) + 1 if len(inv) else 0
    return np.bincount(inv, weights=np.asarray(values, dtype=float), minlength=g), \
        np.bincount(inv, minlength=g).astype(float)


def bootstrap_enrichment(error: np.ndarray, selected: np.ndarray, clusters: Sequence, n_boot: int,
                         seed: int, *, min_selected: int = 50, min_errors: int = 10) -> dict:
    """Cluster bootstrap for ``P(E|selected)/P(E)`` using cluster sufficient statistics."""
    error = np.asarray(error, dtype=float)
    selected = np.asarray(selected, dtype=float)
    if error.shape != selected.shape:
        raise ValueError('error and selected differ in shape')
    inv, _ = cluster_index(clusters)
    g = int(inv.max()) + 1 if len(inv) else 0
    n_c = np.bincount(inv, minlength=g).astype(float)
    e_c = np.bincount(inv, weights=error, minlength=g)
    s_c = np.bincount(inv, weights=selected, minlength=g)
    se_c = np.bincount(inv, weights=error * selected, minlength=g)
    point = None
    if s_c.sum() > 0 and e_c.sum() > 0:
        point = float((se_c.sum() / s_c.sum()) / (e_c.sum() / n_c.sum()))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, g, size=g)
        n, e, s, se = n_c[pick].sum(), e_c[pick].sum(), s_c[pick].sum(), se_c[pick].sum()
        if s >= min_selected and e >= min_errors and se >= min_errors and e > 0:
            vals.append((se / s) / (e / n))
    if not vals:
        return {'point': point, 'ci95_lo': None, 'ci95_hi': None, 'n_boot': 0}
    return {'point': point, 'ci95_lo': float(np.quantile(vals, 0.025)),
            'ci95_hi': float(np.quantile(vals, 0.975)), 'n_boot': len(vals)}


def bootstrap_capture(error: np.ndarray, selected: np.ndarray, clusters: Sequence, n_boot: int,
                      seed: int, *, min_selected: int = 50, min_errors: int = 10) -> dict:
    """Cluster bootstrap for ``P(selected|E) = captured errors / all errors``."""
    error = np.asarray(error, dtype=float)
    selected = np.asarray(selected, dtype=float)
    if error.shape != selected.shape:
        raise ValueError('error and selected differ in shape')
    inv, _ = cluster_index(clusters)
    g = int(inv.max()) + 1 if len(inv) else 0
    e_c = np.bincount(inv, weights=error, minlength=g)
    se_c = np.bincount(inv, weights=error * selected, minlength=g)
    s_c = np.bincount(inv, weights=selected, minlength=g)
    point = float(se_c.sum() / e_c.sum()) if e_c.sum() > 0 else None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, g, size=g)
        e, se, s = e_c[pick].sum(), se_c[pick].sum(), s_c[pick].sum()
        if s >= min_selected and e >= min_errors and se >= min_errors and e > 0:
            vals.append(se / e)
    if not vals:
        return {'point': point, 'ci95_lo': None, 'ci95_hi': None, 'n_boot': 0}
    return {'point': point, 'ci95_lo': float(np.quantile(vals, 0.025)),
            'ci95_hi': float(np.quantile(vals, 0.975)), 'n_boot': len(vals)}



def bootstrap_metric_delta(y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray, clusters: Sequence,
                           metric, n_boot: int, seed: int) -> dict:
    """Paired cluster bootstrap for metric(a) - metric(b)."""
    _, groups = cluster_index(clusters)
    rng = np.random.default_rng(seed)
    diffs = []
    g = len(groups)
    for _ in range(n_boot):
        pick = rng.integers(0, g, size=g)
        ix = np.concatenate([groups[i] for i in pick])
        a, b = metric(y[ix], score_a[ix]), metric(y[ix], score_b[ix])
        if a is not None and b is not None:
            diffs.append(a - b)
    if not diffs:
        return {'point': None, 'ci95_lo': None, 'ci95_hi': None}
    point = metric(y, score_a)
    other = metric(y, score_b)
    return {'point': None if point is None or other is None else float(point - other),
            'ci95_lo': float(np.quantile(diffs, 0.025)),
            'ci95_hi': float(np.quantile(diffs, 0.975)),
            'n_boot': len(diffs)}


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (NaNs are passed through)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return out.tolist()
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * p[i])
        running = max(running, adj)
        out[i] = running
    return out.tolist()


# ------------------------------------------------------------------------------------------------ conditional MI


def stratified_mi(e: np.ndarray, s_bin: np.ndarray, u_bin: np.ndarray, *, correction: str = 'miller_madow',
                  min_rows: int = 200, min_errors: int = 20) -> dict:
    """Estimate ``I(E; S_bin | U_bin)`` with a per-stratum plug-in and an optional Miller-Madow correction.

    Both variables are already discretised on validation-quantile bins.  The estimand is the CMI of the
    *discretised* variables, which is at most the CMI of the underlying variables by the data-processing
    inequality.  The plug-in estimator is still finite-sample biased; the Miller-Madow correction subtracts
    ``(r - 1)(c - 1) / (2n)`` nats per stratum and clips at zero, but it is not a guarantee of unbiasedness.  The
    result is descriptive and is not used as a decision statistic.
    """
    e = np.asarray(e, dtype=bool)
    s_bin = np.asarray(s_bin)
    u_bin = np.asarray(u_bin)
    if not (len(e) == len(s_bin) == len(u_bin)):
        raise ValueError('e, s_bin and u_bin differ in length')
    total, weight, details = 0.0, 0.0, []
    for u in np.unique(u_bin):
        m = u_bin == u
        eu, su = e[m], s_bin[m]
        n = len(eu)
        if n < min_rows or eu.sum() < min_errors or (~eu).sum() < min_errors:
            details.append({'u': int(u), 'n': int(n), 'status': 'insufficient'})
            continue
        rows = np.unique(su)
        if len(rows) < 2:
            details.append({'u': int(u), 'n': int(n), 'status': 'constant_s'})
            continue
        p_s = np.array([(su == s).mean() for s in rows])
        p_es = np.array([[(eu & (su == s)).sum() / n for s in rows],
                         [((~eu) & (su == s)).sum() / n for s in rows]])
        pe = float(eu.mean())
        # MI in nats: sum p(e,s) log(p(e,s) / (p(e) p(s))).
        mi = 0.0
        for j, s in enumerate(rows):
            for k, val in enumerate(p_es[:, j]):
                if val > 0:
                    pe_k = pe if k == 0 else 1.0 - pe
                    mi += val * math.log(val / (p_s[j] * pe_k))
        if correction == 'miller_madow':
            mi = max(0.0, mi - (len(rows) - 1) * (2 - 1) / (2 * n))
        total += n * mi
        weight += n
        details.append({'u': int(u), 'n': int(n), 'mi_nats': float(mi), 'status': 'ok'})
    return {'cmi_nats': total / weight if weight else None, 'rows_used': int(weight),
            'share_used': float(weight / len(e)) if len(e) else None, 'strata': details,
            'correction': correction}


def permutation_cmi_pvalue(e: np.ndarray, s_bin: np.ndarray, u_bin: np.ndarray, observed: float | None,
                           n_perm: int = 200, seed: int = 20261203, **kwargs) -> float | None:
    """Within-``U_bin`` permutation p-value for the stratified MI.

    The null is ``E`` independent of ``S_bin`` given ``U_bin`` (the coarsened bin), not ``E`` independent of ``S``
    given ``U``.  Validity requires exchangeability of ``S_bin`` across ``E`` within each bin.  Coarsening ``U`` can
    induce dependence within a bin even when the full conditional independence holds, and can hide dependence that
    averages out.  The p-value is therefore a descriptive diagnostic for the chosen discretisation, not a test of
    ``I(E;S|U)=0``.
    """
    if observed is None:
        return None
    rng = np.random.default_rng(seed)
    e = np.asarray(e, dtype=bool)
    s_bin = np.asarray(s_bin)
    u_bin = np.asarray(u_bin)
    null = []
    for _ in range(n_perm):
        perm = s_bin.copy()
        for u in np.unique(u_bin):
            m = np.flatnonzero(u_bin == u)
            perm[m] = rng.permutation(perm[m])
        val = stratified_mi(e, perm, u_bin, **kwargs)['cmi_nats']
        if val is not None:
            null.append(val)
    if not null:
        return None
    return float((1 + np.sum(np.asarray(null) >= observed)) / (1 + len(null)))
