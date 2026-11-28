"""Support counts, application-level lift and the label-permutation control (P8, P13)."""
import numpy as np

TAUS = np.round(np.arange(0.50, 1.0001, 0.05), 2)
# Scores are ratios m/V with V <= 57 (distinct values differ by > 3e-4); the tolerance makes s >= tau exact for
# float64 ratios that equal tau mathematically (e.g. 19/20 >= 0.95).
EPS = 1e-9


def logit(p):
    return np.log(p) - np.log1p(-p)


def support(scores, labels, eligible, tau):
    """(k_A, k_B): eligible adware / benign apps with s_a(q) >= tau (NaN never counts)."""
    with np.errstate(invalid='ignore'):
        hit = (scores >= tau - EPS) & eligible[None, :]
    k_a = hit[:, labels == 1].sum(axis=1)
    k_b = hit[:, labels == 0].sum(axis=1)
    return k_a.astype(np.int64), k_b.astype(np.int64)


def prior(labels, eligible):
    n_a = int(((labels == 1) & eligible).sum())
    n_b = int(((labels == 0) & eligible).sum())
    if n_a == 0 or n_b == 0:
        raise ValueError('the eligible reference needs both classes')
    return n_a, n_b


def lift(k_a, k_b, n_a, n_b, alpha=1.0):
    """L = logit(p~) - logit(pi_A), p~ = (k_A + alpha pi_A) / (k_A + k_B + alpha), pi_A = n_A / (n_A + n_B).
    Zero matches give p~ = pi_A, so L = 0 exactly."""
    pi = n_a / (n_a + n_b)
    k_a = np.asarray(k_a, dtype=float)
    k_b = np.asarray(k_b, dtype=float)
    p = (k_a + alpha * pi) / (k_a + k_b + alpha)
    out = logit(p) - logit(pi)
    out[(k_a == 0) & (k_b == 0)] = 0.0
    return out


def lift_features(scores, labels, eligible, tau, alpha=1.0):
    n_a, n_b = prior(labels, eligible)
    k_a, k_b = support(scores, labels, eligible, tau)
    return {'k_A': k_a, 'k_B': k_b, 'n_A': n_a, 'n_B': n_b, 'L': lift(k_a, k_b, n_a, n_b, alpha)}


def hits(scores, eligible, taus=TAUS):
    """Boolean hit matrices per tau (queries x apps), restricted to eligible apps; reused by permutations."""
    with np.errstate(invalid='ignore'):
        return {float(t): (scores >= t - EPS) & eligible[None, :] for t in taus}


def lift_from_hits(hit, labels, eligible, alpha=1.0):
    n_a, n_b = prior(labels, eligible)
    a = (labels == 1).astype(np.int64)
    b = (labels == 0).astype(np.int64)
    k_a, k_b = hit @ a, hit @ b
    return lift(k_a, k_b, n_a, n_b, alpha)


def permute_labels(labels, eligible, rng):
    """Shuffle labels among eligible apps (class counts preserved); ineligible apps keep theirs."""
    out = labels.copy()
    idx = np.flatnonzero(eligible)
    out[idx] = labels[idx][rng.permutation(len(idx))]
    return out
