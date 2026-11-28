"""Fixed-spline L2 logistic combiners (P11) and inner-only tau selection (P9).

Model 0: spline(z_RF). Model 1: + S_global. Model 2: + L. z_RF = logit(clip(P_RF, 0.005, 0.995)); the cubic
B-spline basis has 6 uniform knots on [logit 0.005, logit 0.995] and does not depend on the data. Extra
features are standardized with the training mean/SD. LogisticRegression(C=1.0, lbfgs) with fixed settings.
"""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import SplineTransformer

P_CLIP = 0.005
Z_LO, Z_HI = float(np.log(P_CLIP / (1 - P_CLIP))), float(np.log((1 - P_CLIP) / P_CLIP))
KNOTS = np.linspace(Z_LO, Z_HI, 6).reshape(-1, 1)


def z_rf(p):
    p = np.clip(np.asarray(p, dtype=float), P_CLIP, 1 - P_CLIP)
    return np.log(p) - np.log1p(-p)


def _spline():
    s = SplineTransformer(degree=3, knots=KNOTS, extrapolation='constant')
    s.fit(KNOTS)
    return s


class Combiner:
    def __init__(self, C=1.0):
        self.C = C

    def _design(self, p_rf, extras, fit=False):
        basis = _spline().transform(z_rf(p_rf).reshape(-1, 1))
        if extras is None or extras.shape[1] == 0:
            return basis
        e = np.asarray(extras, dtype=float)
        if fit:
            self.mu = e.mean(axis=0)
            sd = e.std(axis=0)
            self.sd = np.where(sd > 0, sd, 1.0)
        return np.hstack([basis, (e - self.mu) / self.sd])

    def fit(self, p_rf, extras, y, weight=None):
        X = self._design(p_rf, extras, fit=True)
        w = None if weight is None else np.asarray(weight, dtype=float) / np.mean(weight)
        self.model = LogisticRegression(C=self.C, solver='lbfgs', max_iter=5000)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            self.model.fit(X, y, sample_weight=w)
        return self

    def predict(self, p_rf, extras):
        return self.model.predict_proba(self._design(p_rf, extras))[:, 1]


def extras_for(model, s_global=None, L=None):
    if model == 0:
        return None
    if model == 1:
        return np.nan_to_num(s_global, nan=0.0).reshape(-1, 1)
    if model == 2:
        return np.asarray(L, dtype=float).reshape(-1, 1)
    raise ValueError(model)


def select_tau(p_rf, y, weight, groups, L_by_tau):
    """tau minimizing the grouped-CV weighted log-loss of Model 2 on inner rows; ties -> larger tau.
    `groups` are the inner fold IDs. Returns (tau, {tau: loss})."""
    losses = {}
    folds = np.unique(groups)
    for tau, L in L_by_tau.items():
        total = 0.0
        for g in folds:
            tr, te = groups != g, groups == g
            m = Combiner().fit(p_rf[tr], extras_for(2, L=L[tr]), y[tr], weight[tr])
            p = m.predict(p_rf[te], extras_for(2, L=L[te]))
            total += log_loss(y[te], p, sample_weight=weight[te], labels=[0, 1]) * weight[te].sum()
        losses[tau] = total / weight.sum()
    best = min(losses.values())
    tau = max(t for t, v in losses.items() if v <= best + 1e-12)
    return tau, losses
