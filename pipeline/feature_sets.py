"""Classifier feature subsets and the false-positive-budget threshold rule.

Used by `experiments/feature_set_comparison.py`, which compares the saved 57-feature Random Forest with
a forest trained on a nine-feature subset. Kept separate from the drift detector and the update
experiments.

- `PUBLISHED_NINE` is the feature list chosen in a public CICAndMal2017 implementation
  (https://github.com/locnguyen21/Android-Malware-Dectection, README). It is attributed to that
  implementation only; it is not claimed to be the feature set behind the original paper's reported results.
- `verify_feature_set` checks requested names against the repository's feature allowlist
  (`pipeline.partitioning.FEATURE_COLUMNS`) and a model's feature order. It never drops, renames or
  substitutes a column: any mismatch raises `FeatureSetError` listing every problem.
- `select_threshold` picks the decision threshold with the highest adware recall subject to flagging at
  most a given share of benign flows, under the strict rule P(adware) > threshold. It evaluates every
  distinct score cutoff plus a no-flags option, and breaks ties by the lower benign false-positive rate,
  then the higher threshold. It sees only the labels and scores it is given (validation, in the experiment).
"""
import difflib
from fractions import Fraction

import numpy as np

from .partitioning import FEATURE_COLUMNS

PUBLISHED_NINE = (
    'Total Length of Bwd Packets',
    'Fwd Packet Length Std',
    'Bwd Packet Length Min',
    'Bwd Packet Length Std',
    'Flow IAT Max',
    'Fwd IAT Min',
    'Init_Win_bytes_forward',
    'Init_Win_bytes_backward',
    'min_seg_size_forward',
)
PUBLISHED_NINE_SOURCE = {
    'url': 'https://github.com/locnguyen21/Android-Malware-Dectection',
    'file': 'README.md ("Choosing features below")',
    'commit': 'bc381827d7a5e248689cf75d7a6b4f1737e2b5bc',
    'attribution': 'Feature list chosen in this public CICAndMal2017 implementation. It is not claimed to be '
                   "the feature set behind the original CICAndMal2017 paper's reported results.",
}

NO_FLAGS_THRESHOLD = 1.0        # P(adware) > 1.0 never holds


class FeatureSetError(ValueError):
    """A requested feature set does not match the allowlist or the model; nothing is dropped or substituted."""


def verify_feature_set(requested, *, allowlist=FEATURE_COLUMNS, model_features=None, expected_count=None):
    """Column indices of `requested` in `model_features` (or the allowlist), in the requested order.

    Raises FeatureSetError if any name is not a string, is repeated, is not in the allowlist (exact,
    case-sensitive match), or is not a model feature, or if the count differs from `expected_count`.
    Close matches are mentioned in the message, never used.
    """
    requested = list(requested)
    allowlist = tuple(allowlist)
    problems = []
    if expected_count is not None and len(requested) != expected_count:
        problems.append(f'expected {expected_count} features, got {len(requested)}')
    not_strings = [name for name in requested if not isinstance(name, str)]
    if not_strings:
        problems.append(f'feature names must be strings: {not_strings!r}')
    names = [name for name in requested if isinstance(name, str)]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        problems.append(f'repeated features: {repeated}')

    def missing_from(reference, label):
        for name in names:
            if name not in reference:
                close = difflib.get_close_matches(name, reference, n=1, cutoff=0.6)
                hint = f' (closest allowed name: {close[0]!r}; not substituted)' if close else ''
                problems.append(f'{name!r} is not in the {label}{hint}')

    missing_from(allowlist, 'feature allowlist (pipeline.partitioning.FEATURE_COLUMNS)')
    if model_features is not None:
        model_features = tuple(model_features)
        missing_from(model_features, "model's features")
    if problems:
        raise FeatureSetError('feature set mismatch: ' + '; '.join(problems))
    reference = model_features if model_features is not None else allowlist
    return [reference.index(name) for name in names]


def budget_fraction(value):
    """An exact fraction for a budget such as 0.10, so 'at most 10%' has no floating-point slack."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Fraction)):
        raise ValueError(f'budget must be a number, got {value!r}')
    fraction = Fraction(str(value)) if isinstance(value, float) else Fraction(value)
    if not 0 <= fraction <= 1:
        raise ValueError(f'budget must be in [0, 1], got {value!r}')
    return fraction


def _check_scores(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.shape != labels.shape:
        raise ValueError('labels and scores must be 1-D arrays of the same length')
    if not np.isin(labels, (0, 1)).all():
        raise ValueError('labels must be 0 (benign) or 1 (adware)')
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError('scores must be finite probabilities in [0, 1]')
    return labels.astype(np.int8), scores


def flag(scores, threshold):
    """The repository's strict rule: flag a flow when P(adware) > threshold (a tie is not flagged)."""
    return np.asarray(scores) > threshold


def candidate_thresholds(scores):
    """Every distinct cutoff in [0, 1], sorted: 0.0, each distinct score, and 1.0 (no flags).

    With the strict rule, the flagged set changes only at score values: every threshold in
    [s_k, s_k+1) flags the same flows as s_k, and every threshold at or above the top score flags none.
    """
    scores = np.asarray(scores, dtype=np.float64)
    return np.unique(np.concatenate([[0.0], scores, [NO_FLAGS_THRESHOLD]]))


def select_threshold(labels, scores, max_benign_fpr):
    """Highest adware recall with benign false-positive rate <= `max_benign_fpr`, under P > threshold.

    Candidates are `candidate_thresholds(scores)`; the no-flags option (1.0) is always feasible. Ties
    in recall go to the lower benign false-positive rate, then to the higher threshold. Counts are
    exact integers and the budget an exact fraction, so ties and the budget boundary are exact.
    Returns a dict with the threshold and its counts on these labels.
    """
    labels, scores = _check_scores(labels, scores)
    budget = budget_fraction(max_benign_fpr)
    benign, adware = np.sort(scores[labels == 0]), np.sort(scores[labels == 1])
    if not len(benign) or not len(adware):
        raise ValueError('threshold selection needs both benign and adware flows')
    candidates = candidate_thresholds(scores)
    fp = len(benign) - np.searchsorted(benign, candidates, side='right')
    tp = len(adware) - np.searchsorted(adware, candidates, side='right')
    # Integer cap computed in Python ints: exact for any fraction, no int64 overflow.
    max_fp = (budget.numerator * len(benign)) // budget.denominator
    feasible = np.flatnonzero(fp <= max_fp)
    # Primary key last: most true positives, then fewest false positives, then the highest threshold.
    order = np.lexsort((candidates[feasible], -fp[feasible], tp[feasible]))
    best = feasible[order[-1]]
    threshold = float(candidates[best])
    above = scores[scores > threshold]
    return {
        'threshold': threshold,
        'rule': 'flag when P(adware) > threshold',
        'max_benign_fpr': str(budget),
        'tp': int(tp[best]), 'fp': int(fp[best]), 'fn': int(len(adware) - tp[best]),
        'tn': int(len(benign) - fp[best]),
        'benign_flows': int(len(benign)), 'adware_flows': int(len(adware)),
        'recall': float(tp[best] / len(adware)), 'benign_fpr': float(fp[best] / len(benign)),
        'no_flags': bool(tp[best] + fp[best] == 0),
        'candidates_evaluated': int(len(candidates)), 'candidates_within_budget': int(len(feasible)),
        # Any threshold in [threshold, next score) flags the same validation flows.
        'next_higher_validation_score': float(above.min()) if len(above) else None,
    }


def flow_metrics(labels, flagged):
    """Confusion matrix [[tn, fp], [fn, tp]], precision, recall, F1 and benign false-positive rate."""
    labels = np.asarray(labels) == 1
    flagged = np.asarray(flagged, dtype=bool)
    tp = int((flagged & labels).sum())
    fp = int((flagged & ~labels).sum())
    fn = int((~flagged & labels).sum())
    tn = int((~flagged & ~labels).sum())
    return {'confusion_matrix': [[tn, fp], [fn, tp]], 'flows': tn + fp + fn + tp,
            'benign_flows': tn + fp, 'adware_flows': fn + tp, 'benign_flagged': fp, 'adware_caught': tp,
            'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            'benign_fpr': fp / (tn + fp) if tn + fp else None}
