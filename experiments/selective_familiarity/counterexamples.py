"""Population counterexamples for the selective-familiarity note.

Each function returns a small dictionary of exact population quantities or a clearly labelled finite-sample
simulation.  The tests in ``tests/test_selective_familiarity.py`` check the exact values and the metric consistency
of the irrelevant-feature construction.
"""
from __future__ import annotations

import math

import numpy as np

from experiments.selective_familiarity.retrieval import exact_d1


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def covariate_shift_without_unfamiliarity() -> dict:
    """3.1: a prior shift between two reference modes leaves ``d_1`` and the error rate at zero.

    The reference has 50% mass at ``x=0`` (label 0) and 50% at ``x=1`` (label 1).  The deployed distribution is
    90% at ``x=0`` and 10% at ``x=1``.  The classifier predicts the mode label, so it is perfect on both.
    """
    reference = np.array([[0], [1]], dtype=np.int16)
    queries = np.array([[0], [1]], dtype=np.int16)
    d1 = exact_d1(reference, np.array([2], dtype=np.int64), queries)
    return {
        'reference': reference.ravel().tolist(),
        'deployed_weights': [0.9, 0.1],
        'd1': d1.tolist(),
        'error_rate': 0.0,
        'note': 'A prior shift inside the reference support; d1 is zero and the classifier is perfect.',
    }


def irrelevant_feature_distance(m: int = 10) -> dict:
    """3.2: ``m`` irrelevant features that differ from the reference raise ``d_1`` to ``m``.

    The label and the classifier depend only on ``x_1``.  The reference has two points with all irrelevant
    coordinates at zero; deployment sets every irrelevant coordinate to bin index 2, which is a different bin from
    zero.  The binned Hamming distance is therefore exactly ``m``, and the classifier is still perfect.
    """
    if m < 1:
        raise ValueError('m must be at least 1')
    reference = np.zeros((2, m + 1), dtype=np.int16)
    reference[1, 0] = 1
    queries = np.zeros((2, m + 1), dtype=np.int16)
    queries[0, 0] = 0
    queries[1, 0] = 1
    queries[:, 1:] = 2
    bin_counts = np.full(m + 1, 3, dtype=np.int64)
    d1 = exact_d1(reference, bin_counts, queries)
    return {
        'm_irrelevant_features': m,
        'd1': d1.tolist(),
        'accuracy': 1.0,
        'note': 'One changed feature contributes at most one; m changed irrelevant features contribute m.',
    }


def weak_tail_population() -> dict:
    """3.3: exact population quantities for the weak-global-AUROC / strong-tail mixture.

    Bulk: 99.5%, ``S ~ Uniform(0,1)``, ``E ~ Bernoulli(0.1)`` independent of ``S``.
    Tail: 0.5%, ``S = 2``, ``E = 1`` deterministically.
    """
    b, t, e_b = 0.995, 0.005, 0.1
    pi = t + b * e_b
    enrichment = 1.0 / pi
    capture = t / pi
    auroc = (t + b * e_b * 0.5) / pi

    # Average precision: tail first, then the bulk integrated over its uniform score.
    # AP = t/pi + (b e_b / pi) * integral_0^1 (t + b e_b u) / (t + b u) du.
    a, bb, c = t, b * e_b, b
    integral = bb / c + a * (c - bb) / (c * c) * math.log((a + c) / a)
    average_precision = t / pi + (bb / pi) * integral
    return {
        'bulk_share': b,
        'tail_share': t,
        'bulk_error': e_b,
        'pi': pi,
        'tail_error': 1.0,
        'enrichment': enrichment,
        'capture': capture,
        'auroc': auroc,
        'auprc': average_precision,
        'exact_fractions': {
            'pi': '209/2000',
            'enrichment': '2000/209',
            'capture': '10/209',
            'auroc': '219/418',
        },
        'note': 'Exact population values; a finite sample will differ.',
    }


def weak_tail_simulation(n: int = 200_000, seed: int = 20261203) -> dict:
    """Finite-sample estimate for 3.3, labelled as a simulation (not the definition)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(seed)
    tail = rng.random(n) < 0.005
    score = np.where(tail, 2.0, rng.random(n))
    error = np.where(tail, True, rng.random(n) < 0.1)
    selected = score > 1.5
    pi = float(error.mean())
    return {
        'n': n,
        'seed': seed,
        'pi': pi,
        'enrichment': float(error[selected].mean() / pi) if pi > 0 else None,
        'capture': float(error[selected].sum() / error.sum()) if error.any() else None,
        'auroc': float(roc_auc_score(error, score)),
        'auprc': float(average_precision_score(error, score)),
        'note': 'Finite-sample estimate; not used as the population value.',
    }


def conditional_independence_population() -> dict:
    """3.4: exact population AUROC values for the latent-uncertainty mixture.

    ``U=1`` with probability 0.2; ``E|U=1 ~ Bernoulli(0.9)`` and ``E|U=0 ~ Bernoulli(0.1)``; ``S|U=1 ~ N(2, 0.7)``
    and ``S|U=0 ~ N(0, 0.7)``.  ``S`` is independent of ``E`` given ``U``.
    """
    w1, w0 = 0.2 * 0.9, 0.8 * 0.1          # error mass in each stratum
    v1, v0 = 0.2 * 0.1, 0.8 * 0.9          # non-error mass in each stratum
    pi = w1 + w0
    sigma = math.sqrt(0.7 ** 2 + 0.7 ** 2)
    p11 = _normal_cdf(0.0 / sigma)          # P(S_1 > S_1)
    p10 = _normal_cdf((2.0 - 0.0) / sigma)  # P(S_1 > S_0)
    p01 = _normal_cdf((0.0 - 2.0) / sigma)  # P(S_0 > S_1)
    p00 = _normal_cdf(0.0 / sigma)          # P(S_0 > S_0)
    p1n = (v1 * p11 + v0 * p10) / (v1 + v0)
    p0n = (v1 * p01 + v0 * p00) / (v1 + v0)
    auroc_s = (w1 * p1n + w0 * p0n) / pi

    # AUROC of the binary U score.
    p_u1_e1 = w1 / pi
    p_u0_e0 = v0 / (v1 + v0)
    p_u1_e0 = v1 / (v1 + v0)
    p_u0_e1 = w0 / pi
    auroc_u = p_u1_e1 * p_u0_e0 + 0.5 * (p_u1_e1 * p_u1_e0 + p_u0_e1 * p_u0_e0)
    return {
        'pi': pi,
        'auroc_s': auroc_s,
        'auroc_u': auroc_u,
        'auroc_s_within_u0': 0.5,
        'auroc_s_within_u1': 0.5,
        'cmi': 0.0,
        'note': 'Exact population values; S is independent of E given U by construction.',
    }


def randomized_selection_example() -> dict:
    """A budget inside an atom requires randomised tie-breaking.

    ``U=1`` with probability 0.5; ``g(0)=0.1`` and ``g(1)=0.9``; budget ``c=0.25``.  No deterministic function of
    ``U`` attains coverage 0.25.  Selecting ``U=1`` with probability 0.5 attains it and has selected error
    probability 0.9, the population optimum.
    """
    return {
        'u_values': [0, 1],
        'u_probabilities': [0.5, 0.5],
        'g': [0.1, 0.9],
        'budget': 0.25,
        'deterministic': {
            'select_none': {'coverage': 0.0, 'selected_error': None},
            'select_u0': {'coverage': 0.5, 'selected_error': 0.1},
            'select_u1': {'coverage': 0.5, 'selected_error': 0.9},
            'select_both': {'coverage': 1.0, 'selected_error': 0.5},
        },
        'randomized': {'coverage': 0.25, 'selected_error': 0.9, 'select_u1_probability': 0.5},
        'note': 'Exact population values; randomisation is at the boundary atom of U.',
    }


def ratio_bias_approx(p: float, q: float, m: int, n: int) -> float:
    """Delta-method approximation to the finite-sample bias of the enrichment ratio.

    ``p`` is the selected error rate, ``q`` the complement error rate, ``m`` the selected count, ``n`` the population
    count.  The sign follows ``p - q``; the magnitude is ``O(1/n)``.  This is a diagnostic, not a universal
    upward-bias claim.
    """
    if not 0 < m < n:
        raise ValueError('need 0 < m < n')
    pi = (m * p + (n - m) * q) / n
    if pi <= 0:
        raise ValueError('pi must be positive')
    return p * (n - m) * q * (p - q) / (n * n * pi ** 3)
