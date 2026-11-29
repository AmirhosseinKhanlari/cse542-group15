"""Multi-class validation gate (arm B4): deploy a retrained candidate only if it beats the deployed model on the
store's validation labels.

Structure reused from the binary gate (`pipeline/validation_gate.py`, unchanged), with the criteria rewritten for
multi-class labels as the architecture prescribes (section 1.1, "rewrite the criteria for multi-class"):
1. **evidence precheck** before any fitting (`evidence`): enough validation flows and enough independent clusters;
2. **paired decision** (`evaluate`): candidate and deployed model judged on the same validation flows;
3. **cluster-bootstrap confirmation** of the accepted route at a fixed confidence, with the existing resampling
   scheme (clusters drawn with replacement, `rng.integers`, `bincount`).

Criteria (all placeholders until pre-registered; configs/bench/preregistration.yaml):
- **macro-F1 gain:** candidate minus deployed macro-F1 over the classes present in the validation labels
  (sklearn `f1_score(labels=..., average='macro', zero_division=0)`) must be >= `min_macro_f1_gain`;
- **per-class recall non-inferiority:** on every class with >= `min_class_support` validation flows, the recall loss
  (deployed minus candidate) must be <= `max_class_recall_loss`;
- **confirmation:** the `1 - confidence` quantile of the cluster-bootstrap macro-F1 gain must be > 0.

Clusters: CESNET has no client or package identity. The default cluster is the label's **origin batch** (flows
labelled from the same replay batch are drawn together); `none` treats flows as independent. The choice is
recorded in every decision. Pure: scores in, decision out; never fits or reads anything.
"""
from dataclasses import asdict, dataclass

import numpy as np

ACCEPTED = 'accepted: macro-F1 improved without a per-class recall regression'
CLUSTERS = ('origin_batch', 'none')


@dataclass(frozen=True)
class MulticlassGateCriteria:
    min_validation_flows: int = 200
    min_clusters: int = 10
    min_macro_f1_gain: float = 0.01
    max_class_recall_loss: float = 0.05
    min_class_support: int = 30
    confidence: float | None = 0.90
    n_boot: int = 1000
    seed: int = 0
    cluster: str = 'origin_batch'

    def __post_init__(self):
        if not -1 <= self.min_macro_f1_gain < 1:
            raise ValueError('min_macro_f1_gain must be in [-1, 1)')
        if not 0 <= self.max_class_recall_loss <= 1:
            raise ValueError('max_class_recall_loss must be in [0, 1]')
        if self.confidence is not None and not 0.5 <= self.confidence < 1:
            raise ValueError('confidence must be in [0.5, 1) or None')
        if self.cluster not in CLUSTERS:
            raise ValueError(f'cluster must be one of {CLUSTERS}')
        if self.min_validation_flows < 1 or self.min_clusters < 1 or self.min_class_support < 1 or self.n_boot < 1:
            raise ValueError('counts must be positive')

    @classmethod
    def from_config(cls, cfg):
        return cls(**{k: v for k, v in (cfg or {}).items()})


def clusters_for(groups, criteria):
    """Cluster id per validation flow: the origin batch (`groups`), or one cluster per flow."""
    if criteria.cluster == 'none':
        return np.arange(len(groups))
    if groups is None:
        raise ValueError("cluster='origin_batch' needs the origin batch of every validation label")
    return np.asarray(groups)


def evidence(y, clusters, criteria):
    """Score-independent precheck: {'counts': ...} or {'counts', 'reason'} (evaluated before any candidate is fit)."""
    counts = {'validation_flows': int(len(y)), 'clusters': int(len(np.unique(clusters))) if len(y) else 0,
              'classes': int(len(np.unique(y))) if len(y) else 0}
    short = [name for name, need in (('validation_flows', criteria.min_validation_flows),
                                     ('clusters', criteria.min_clusters)) if counts[name] < need]
    if counts['classes'] < 2 and not short:
        short.append('classes')
    if short:
        return {'counts': counts, 'reason': f"insufficient evidence: too few {', '.join(short)}"}
    return {'counts': counts}


def _confusion(y, pred, labels, inverse, k):
    """Per-cluster true positives, false positives and support for each label in `labels`: [k, L] each."""
    L = len(labels)
    yi = np.searchsorted(labels, y)                          # every y is in labels (labels = unique(y))
    pi = np.searchsorted(labels, pred)
    pi_valid = (pi < L) & (labels[np.minimum(pi, L - 1)] == pred)
    tp, fp, support = np.zeros((k, L)), np.zeros((k, L)), np.zeros((k, L))
    np.add.at(support, (inverse, yi), 1)
    hit = pi_valid & (pi == yi)
    np.add.at(tp, (inverse[hit], yi[hit]), 1)
    miss = pi_valid & (pi != yi)
    np.add.at(fp, (inverse[miss], pi[miss]), 1)
    return tp, fp, support


def _macro_f1(tp, fp, support):
    """Macro-F1 over the last axis with zero_division=0 (sklearn semantics for a fixed label list)."""
    fn = support - tp
    denominator = 2 * tp + fp + fn
    with np.errstate(invalid='ignore', divide='ignore'):
        f1 = np.where(denominator > 0, 2 * tp / np.where(denominator > 0, denominator, 1), 0.0)
    return f1.mean(axis=-1)


def scores(y, pred, labels):
    """(macro-F1, per-class recall [L]) on one sample, for the fixed label list `labels`."""
    inverse = np.zeros(len(y), dtype=np.int64)
    tp, fp, support = _confusion(y, pred, labels, inverse, 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        recall = np.where(support[0] > 0, tp[0] / np.where(support[0] > 0, support[0], 1), np.nan)
    return float(_macro_f1(tp, fp, support)[0]), recall


def _bootstrap_gain(y, pred_c, pred_d, clusters, labels, criteria):
    """Cluster-bootstrap distribution of the macro-F1 gain (candidate minus deployed); labels stay fixed."""
    keys, inverse = np.unique(clusters, return_inverse=True)
    k = len(keys)
    tp_c, fp_c, support = _confusion(y, pred_c, labels, inverse, k)
    tp_d, fp_d, _ = _confusion(y, pred_d, labels, inverse, k)
    rng = np.random.default_rng(criteria.seed)
    draws = rng.integers(0, k, size=(criteria.n_boot, k))               # as validation_gate._bootstrap
    counts = np.apply_along_axis(np.bincount, 1, draws, minlength=k).astype(float)
    S = counts @ support
    return _macro_f1(counts @ tp_c, counts @ fp_c, S) - _macro_f1(counts @ tp_d, counts @ fp_d, S)


def evaluate(candidate_pred, deployed_pred, y, groups, criteria=MulticlassGateCriteria()):
    """Accept or reject a candidate from hard predictions of both models on the same validation flows. Returns a
    JSON-ready decision: 'accepted', 'reason', counts, both models' macro-F1 and per-class recall, the differences,
    the bootstrap bound when used, the criteria and the cluster definition."""
    c, d, y = np.asarray(candidate_pred), np.asarray(deployed_pred), np.asarray(y)
    out = {'accepted': False, 'criteria': asdict(criteria)}
    if not (len(c) == len(d) == len(y)) or (groups is not None and len(groups) != len(y)):
        return {**out, 'reason': 'invalid: candidate, deployed predictions, labels and clusters differ in length'}
    clusters = clusters_for(groups if groups is not None else np.zeros(len(y)), criteria)
    out.update(evidence(y, clusters, criteria))
    if 'reason' in out:
        return out
    labels = np.unique(y)
    f1_c, recall_c = scores(y, c, labels)
    f1_d, recall_d = scores(y, d, labels)
    support = np.array([(y == label).sum() for label in labels])
    judged = support >= criteria.min_class_support
    loss = recall_d - recall_c
    worst = float(loss[judged].max()) if judged.any() else None
    gain = f1_c - f1_d
    out.update({'labels': labels.tolist(), 'deployed': {'macro_f1': f1_d}, 'candidate': {'macro_f1': f1_c},
                'macro_f1_gain': gain, 'classes_judged_for_recall': int(judged.sum()),
                'worst_class_recall_loss': worst,
                'worst_class': int(labels[judged][int(np.argmax(loss[judged]))]) if judged.any() else None,
                'per_class': {int(label): {'support': int(s), 'recall_deployed': float(rd), 'recall_candidate': float(rc)}
                              for label, s, rd, rc in zip(labels, support, recall_d, recall_c)}})
    recall_ok = worst is None or worst <= criteria.max_class_recall_loss
    if not recall_ok or gain < 0:
        return {**out, 'reason': 'rejected: regression'}
    if gain < criteria.min_macro_f1_gain:
        return {**out, 'reason': 'rejected: negligible improvement'}
    if criteria.confidence is not None:
        boot = _bootstrap_gain(y, c, d, clusters, labels, criteria)
        lower = float(np.quantile(boot, 1 - criteria.confidence))
        out['bootstrap'] = {'macro_f1_gain_lower': lower, 'confidence': criteria.confidence,
                            'clusters': int(len(np.unique(clusters))), 'cluster': criteria.cluster}
        if not lower > 0:
            return {**out, 'reason': 'insufficient evidence: improvement not confirmed by the cluster bootstrap'}
    return {**out, 'accepted': True, 'reason': ACCEPTED}
