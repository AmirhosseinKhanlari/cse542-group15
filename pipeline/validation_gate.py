"""Validation gate: deploy a retrained candidate only if it beats the deployed model on independent labels.

Pipeline: drift or schedule -> candidate retraining -> validation -> accept / reject -> deploy or keep.
See docs/developer/validation-gate.md.

- `validation_packages(identity, fraction, salt)`: a deterministic, package-level split (by SHA-256 of
  salt + package). Labels of validation packages are used only to validate candidates, never to train
  them. Experiments comparing frozen, unconditional and gated retraining must report their final metrics on
  the complement (`evaluation_mask`), so validation and final evaluation never share a package.
- `evaluate(...)`: the decision for one candidate against the deployed model on the same validation flows,
  both at the deployed decision threshold. Pure: it receives scores, never trains anything.
- `GatedRetrain`: an update strategy for `pipeline.update_strategies.run_strategy`. At an update
  opportunity with sufficient released validation evidence it fits a candidate on the training data plus the
  released labels of non-validation packages, scores both models on the released labels of validation
  packages, and swaps the candidate in only if the gate accepts it. Batches are always scored by the
  deployed model. Every decision is returned in the update log.

Only released labels reach a strategy (`run_strategy` releases batch t's labels after batch t + delay), so
validation never uses future labels. The reserved final test is never involved.
"""
import hashlib
import time
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.base import clone

from pipeline.update_strategies import BaseForest, Strategy, describe_forest, forest_probability

ACCEPT_RECALL = 'accepted: recall improved'
ACCEPT_FPR = 'accepted: benign false positives reduced'


@dataclass(frozen=True)
class GateCriteria:
    """Acceptance criteria (placeholders until Part C provides evidence). Rates are fractions, not points."""
    min_adware_flows: int = 200            # validation evidence needed before any decision
    min_benign_flows: int = 1000
    min_adware_packages: int = 3            # flows of one package are not independent
    min_benign_packages: int = 10
    min_recall_gain: float = 0.02           # route 1: recall up by at least this ...
    max_fpr_increase: float = 0.005         # ... while benign FPR rises by at most this
    min_fpr_reduction: float = 0.02         # route 2: benign FPR down by at least this ...
    max_recall_loss: float = 0.005          # ... while recall falls by at most this
    confidence: float | None = 0.90         # package-bootstrap confidence for the accepted route; None = off
    n_boot: int = 1000
    seed: int = 0

    def __post_init__(self):
        for name in ('min_recall_gain', 'max_fpr_increase', 'min_fpr_reduction', 'max_recall_loss'):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f'{name} must be in [0, 1)')
        if self.confidence is not None and not 0.5 <= self.confidence < 1:
            raise ValueError('confidence must be in [0.5, 1) or None')


def validation_packages(identity, fraction, salt='validation-gate'):
    """Boolean mask: rows whose package falls in the validation share (deterministic, package-level)."""
    if not 0 < fraction < 1:
        raise ValueError('fraction must be in (0, 1)')
    identity = np.asarray(identity)
    keys = np.unique(identity.astype(str))
    chosen = {k for k in keys
              if int(hashlib.sha256(f'{salt}|{k}'.encode()).hexdigest()[:15], 16) / 16 ** 15 < fraction}
    return np.isin(identity.astype(str), list(chosen))


def evaluation_mask(identity, fraction, salt='validation-gate'):
    """Rows a gated-retraining comparison may use for final metrics: packages never used for validation."""
    return ~validation_packages(identity, fraction, salt)


def _rates(y, flagged):
    pos, neg = y == 1, y == 0
    recall = float(flagged[pos].mean()) if pos.any() else float('nan')
    fpr = float(flagged[neg].mean()) if neg.any() else float('nan')
    return recall, fpr


def _bootstrap(y, groups, flag_c, flag_d, criteria):
    """Package-bootstrap distributions of (recall difference, FPR difference), candidate minus deployed."""
    keys, inverse = np.unique(groups.astype(str), return_inverse=True)
    pos, neg = (y == 1), (y == 0)

    def sums(mask):
        return np.bincount(inverse, weights=mask.astype(float), minlength=len(keys))
    tp_c, tp_d, n_pos = sums(flag_c & pos), sums(flag_d & pos), sums(pos)
    fp_c, fp_d, n_neg = sums(flag_c & neg), sums(flag_d & neg), sums(neg)
    rng = np.random.default_rng(criteria.seed)
    draws = rng.integers(0, len(keys), size=(criteria.n_boot, len(keys)))
    counts = np.apply_along_axis(np.bincount, 1, draws, minlength=len(keys))
    with np.errstate(invalid='ignore', divide='ignore'):
        d_recall = (counts @ tp_c - counts @ tp_d) / (counts @ n_pos)
        d_fpr = (counts @ fp_c - counts @ fp_d) / (counts @ n_neg)
    return d_recall[np.isfinite(d_recall)], d_fpr[np.isfinite(d_fpr)]


def _evidence(y, groups, criteria):
    """Score-independent part of the gate; preserve the order of the original rejection reasons."""
    if not set(np.unique(y).tolist()) <= {0, 1}:
        return {'reason': 'invalid: labels must be 0 or 1'}
    pos, neg = y == 1, y == 0
    counts = {'adware_flows': int(pos.sum()), 'benign_flows': int(neg.sum()),
              'adware_packages': len(set(groups[pos].astype(str))),
              'benign_packages': len(set(groups[neg].astype(str)))}
    short = [key for key, value in counts.items() if value < getattr(criteria, 'min_' + key)]
    if short:
        return {'counts': counts, 'reason': f"insufficient evidence: too few {', '.join(short)}"}
    return {'counts': counts}


def evaluate(candidate_scores, deployed_scores, y, groups, threshold, criteria=GateCriteria()):
    """Accept or reject a candidate. Both models are judged on the same validation flows at `threshold`.

    Returns a JSON-ready dict: 'accepted', 'reason', counts, both models' recall and benign FPR, the
    differences (candidate minus deployed), bootstrap bounds when used, and the criteria.
    """
    c, d = np.asarray(candidate_scores, float), np.asarray(deployed_scores, float)
    y, groups = np.asarray(y), np.asarray(groups)
    out = {'accepted': False, 'criteria': asdict(criteria), 'threshold': float(threshold)}
    if not (len(c) == len(d) == len(y) == len(groups)):
        return {**out, 'reason': 'invalid: candidate, deployed scores, labels and packages differ in length'}
    if len(c) and (not np.all(np.isfinite(c)) or c.min() < 0 or c.max() > 1):
        return {**out, 'reason': 'invalid: candidate scores are not probabilities in [0, 1]'}
    out.update(_evidence(y, groups, criteria))
    if 'reason' in out:
        return out
    flag_c, flag_d = c > threshold, d > threshold
    (r_c, f_c), (r_d, f_d) = _rates(y, flag_c), _rates(y, flag_d)
    dr, df = r_c - r_d, f_c - f_d
    out.update({'deployed': {'recall': r_d, 'benign_fpr': f_d}, 'candidate': {'recall': r_c, 'benign_fpr': f_c},
                'recall_difference': dr, 'fpr_difference': df})
    recall_route = dr >= criteria.min_recall_gain and df <= criteria.max_fpr_increase
    fpr_route = -df >= criteria.min_fpr_reduction and -dr <= criteria.max_recall_loss
    if not (recall_route or fpr_route):
        if dr < -criteria.max_recall_loss or df > criteria.max_fpr_increase:
            return {**out, 'reason': 'rejected: regression'}
        return {**out, 'reason': 'rejected: negligible improvement'}
    if criteria.confidence is not None:
        b_r, b_f = _bootstrap(y, groups, flag_c, flag_d, criteria)
        lo, hi = 1 - criteria.confidence, criteria.confidence
        bounds = {'recall_difference': [float(np.quantile(b_r, lo)), float(np.quantile(b_r, hi))],
                  'fpr_difference': [float(np.quantile(b_f, lo)), float(np.quantile(b_f, hi))]}
        out['bootstrap'] = bounds
        if recall_route:
            sure = bounds['recall_difference'][0] > 0 and bounds['fpr_difference'][1] <= criteria.max_fpr_increase
        else:
            sure = bounds['fpr_difference'][1] < 0 and -bounds['recall_difference'][0] <= criteria.max_recall_loss
        if not sure:
            return {**out, 'reason': 'insufficient evidence: improvement not confirmed by the package bootstrap'}
    return {**out, 'accepted': True, 'reason': ACCEPT_RECALL if recall_route else ACCEPT_FPR}


class GatedRetrain(Strategy):
    """Full retraining behind the validation gate. The deployed model changes only when a candidate is accepted.

    `model`: the initially deployed forest (a `BaseForest` or a fitted forest). `template`: the candidate
    estimator (default: the base forest's hyperparameters). The cache is not used: candidate fits are
    not shared with other strategies.
    """
    name = 'gated_retrain'
    needs_groups = True                      # run_strategy passes the packages of the released labels

    def __init__(self, model, criteria=GateCriteria(), validation_fraction=0.3, salt='validation-gate',
                 template=None, n_jobs=-1):
        super().__init__(model, n_jobs, cache=None)
        self.criteria = criteria
        self.validation_fraction = validation_fraction
        self.salt = salt
        if template is not None:
            self.template = clone(template)
        elif isinstance(model, BaseForest):
            self.template = model.template()
        else:
            self.template = clone(model)
        self.decisions = []

    def update(self, new_X, new_y, train_X, train_y, all_X, all_y, all_groups=None):
        if all_groups is None or len(all_groups) != len(all_y):
            raise ValueError('GatedRetrain needs the package of every released label (all_groups)')
        val = validation_packages(all_groups, self.validation_fraction, self.salt)
        y_val, groups_val = all_y[val], np.asarray(all_groups)[val]
        evidence = _evidence(y_val, groups_val, self.criteria)
        if 'reason' in evidence:
            decision = {'accepted': False, 'criteria': asdict(self.criteria), 'threshold': float(self.threshold), **evidence}
            return self._record(decision, 0, 0.0, len(y_val), len(all_y))
        fit_X = np.concatenate([train_X, all_X[~val]])
        fit_y = np.concatenate([train_y, all_y[~val]])
        started = time.perf_counter()
        candidate = clone(self.template).set_params(n_jobs=self.n_jobs).fit(fit_X, fit_y)
        fit_seconds = time.perf_counter() - started
        candidate.set_params(n_jobs=1)
        deployed_scores = self.adware_probability(all_X[val]) if val.any() else np.empty(0)
        candidate_scores = (forest_probability(candidate, all_X[val], self.n_jobs)[:, list(candidate.classes_).index(1)]
                            if val.any() else np.empty(0))
        decision = evaluate(candidate_scores, deployed_scores, y_val, groups_val, self.threshold, self.criteria)
        if decision['accepted']:
            self._model = candidate
            self.described = describe_forest(candidate)
        return self._record(decision, len(fit_y), fit_seconds, len(y_val), len(all_y))

    def _record(self, decision, training_rows, fit_seconds, validation_rows, released_labels):
        decision.update(candidate_training_rows=training_rows, validation_rows=validation_rows, released_labels=released_labels)
        self.decisions.append(decision)
        # Consume the opportunity as before. All released labels remain available at the next one.
        return {'action': decision['reason'], 'training_rows': training_rows, 'consumed': True,
                'changed': decision['accepted'], 'fit_seconds': fit_seconds,
                'cache': 'off' if training_rows else 'skipped', 'gate': decision}
