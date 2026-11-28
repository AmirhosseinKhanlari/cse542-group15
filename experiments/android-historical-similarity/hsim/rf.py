"""The baseline Random Forest and the single app-weighted control (P3).

Baseline: `pipeline.classifier.BaselineClassifier` settings - RandomForestClassifier(n_estimators=100,
random_state=42), every other option at the scikit-learn default, float32 features. `n_jobs` does not change
the fitted forest (per-tree seeds are drawn from random_state before dispatch); Phase 0 checks this.

App-weighted control: w_i = 1 / n_flows(app_i), normalized to mean 1. In scikit-learn 1.7.2 a bootstrap
draws `n_samples_bootstrap` indices uniformly, ignoring sample_weight, and multiplies the weights by the
draw counts. max_samples is set to the integer n_train, the unweighted draw count, instead of a float.
"""
import time

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

SEED = 42
N_TREES = 100


def app_weights(app):
    counts = np.bincount(app)
    w = 1.0 / counts[app]
    return w / w.mean()


def fit_rf(X, y, *, app=None, weighted=False, n_jobs=4):
    params = dict(n_estimators=N_TREES, random_state=SEED, n_jobs=n_jobs)
    w = None
    if weighted:
        params['max_samples'] = int(len(y))
        w = app_weights(app)
    model = RandomForestClassifier(**params)
    t = time.perf_counter()
    model.fit(X, y, sample_weight=w)
    info = {'fit_seconds': time.perf_counter() - t, 'rows': int(len(y)), 'weighted': weighted,
            'sklearn': sklearn.__version__, 'params': {k: v for k, v in model.get_params().items()},
            'n_samples_bootstrap': int(model._n_samples_bootstrap),
            'tree_nodes': int(sum(e.tree_.node_count for e in model.estimators_))}
    if w is not None:
        info['weight_min_max'] = [float(w.min()), float(w.max())]
    return model, info


def proba(model, X):
    classes = list(model.classes_)
    return model.predict_proba(X)[:, classes.index(1)]


def tree_bytes(model):
    """In-memory bytes of the fitted trees' node and value arrays (not the Python object overhead)."""
    total = 0
    for e in model.estimators_:
        state = e.tree_.__getstate__()
        total += state['nodes'].nbytes + state['values'].nbytes
    return int(total)
