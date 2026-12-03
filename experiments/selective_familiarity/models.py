"""Capacity-matched error models for the selective-familiarity study.

The preregistered models are L2-penalised logistic regressions on natural cubic spline bases of the RF uncertainty
``U = 1 - max_probability`` and the familiarity score ``S = log1p(d_1)``.  A natural cubic spline with ``K`` knots has
``K - 1`` non-constant basis columns; adding the logistic intercept gives ``K`` coefficients.  The primary
capacity match is therefore ``U`` with 10 spline columns and ``U + S`` with 5 + 5, both with one intercept (11
coefficients).  The 5-column ``U``-only and linear ``U``-only models are sensitivity baselines.

The basis is the truncated-power natural spline

    f(x) = b0 + b1 x + sum_{k=1}^{K-2} b_{k+1} [d_k(x) - d_{K-1}(x)],
    d_k(x) = ((x - xi_k)_+^3 - (x - xi_K)_+^3) / (xi_K - xi_k),

with knots ``xi_1 < ... < xi_K`` at training quantiles.  It is linear outside the boundary knots and has zero second
derivative there, so it is a natural cubic spline rather than a generic B-spline.  Columns are standardised on the
training data; the L2 penalty is applied to the standardised coefficients.  Nothing is fitted on STREAM.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

MODEL_KINDS = ('U10', 'U5', 'linear', 'S10', 'US5+5')


class NaturalCubicSpline:
    """Natural cubic regression spline with a fixed number of non-constant basis columns."""

    def __init__(self, n_basis: int):
        if int(n_basis) < 1:
            raise ValueError('n_basis must be positive')
        self.n_basis = int(n_basis)
        self.knots_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> 'NaturalCubicSpline':
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or len(x) < 2:
            raise ValueError('x must be a one-dimensional array with at least two values')
        if not np.isfinite(x).all():
            raise ValueError('x must be finite')
        n_knots = self.n_basis + 1
        knots = np.unique(np.quantile(x, np.linspace(0.0, 1.0, n_knots)))
        if len(knots) < n_knots:
            # A discrete score can put several quantiles on the same atom (familiarity has mass at zero).  Falling
            # back to evenly spaced order statistics keeps the stated capacity exact instead of silently shrinking
            # the basis.
            values = np.unique(x)
            if len(values) < n_knots:
                raise ValueError('the training score has too few distinct values for a cubic spline')
            idx = np.round(np.linspace(0.0, len(values) - 1, n_knots)).astype(int)
            knots = values[idx]
        self.knots_ = knots
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.knots_ is None:
            raise ValueError('the spline is not fitted')
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError('x must be a finite one-dimensional array')
        knots = self.knots_

        def d(k: int) -> np.ndarray:
            return (np.maximum(x - knots[k], 0.0) ** 3 - np.maximum(x - knots[-1], 0.0) ** 3) / (
                knots[-1] - knots[k])

        columns = [x]
        for k in range(len(knots) - 2):
            columns.append(d(k) - d(len(knots) - 2))
        out = np.column_stack(columns)
        if out.shape[1] != self.n_basis:
            raise AssertionError(f'spline produced {out.shape[1]} columns, expected {self.n_basis}')
        return out


@dataclass
class StandardizedBasis:
    """One feature's spline basis plus the training standardisation."""

    n_basis: int
    spline: NaturalCubicSpline
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, n_basis: int) -> 'StandardizedBasis':
        spline = NaturalCubicSpline(n_basis).fit(x)
        basis = spline.transform(x)
        mean = basis.mean(axis=0)
        std = basis.std(axis=0)
        std = np.where(std > 0, std, 1.0)
        return cls(n_basis=n_basis, spline=spline, mean=mean, std=std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (self.spline.transform(x) - self.mean) / self.std

    @property
    def n_columns(self) -> int:
        return int(self.spline.transform(np.array([self.spline.knots_[0]])).shape[1])


def _spec(kind: str) -> tuple[tuple[str, int], ...]:
    """(feature, basis columns) blocks for each model kind."""
    if kind == 'U10':
        return (('u', 10),)
    if kind == 'U5':
        return (('u', 5),)
    if kind == 'linear':
        return (('u_linear', 1),)
    if kind == 'S10':
        return (('s', 10),)
    if kind == 'US5+5':
        return (('u', 5), ('s', 5))
    raise ValueError(f'unknown model kind {kind!r}; expected one of {MODEL_KINDS}')


def _transform(kind: str, blocks: list[StandardizedBasis | None], u: np.ndarray,
               s: np.ndarray) -> np.ndarray:
    spec = _spec(kind)
    parts = []
    for (name, _), block in zip(spec, blocks):
        if name == 'u':
            parts.append(block.transform(u))
        elif name == 's':
            parts.append(block.transform(s))
        elif name == 'u_linear':
            parts.append(np.asarray(u, dtype=float).reshape(-1, 1))
        else:
            raise AssertionError(name)
    return np.column_stack(parts)


class ErrorModel:
    """A fitted error-probability model with an explicit, auditable capacity."""

    def __init__(self, kind: str, *, C: float = 1.0, max_iter: int = 2000):
        if kind not in MODEL_KINDS:
            raise ValueError(f'unknown model kind {kind!r}')
        self.kind = kind
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.blocks: list[StandardizedBasis | None] = []
        self.model: LogisticRegression | None = None
        self.n_train: int = 0

    def fit(self, u: np.ndarray, s: np.ndarray, y: np.ndarray) -> 'ErrorModel':
        u = np.asarray(u, dtype=float)
        s = np.asarray(s, dtype=float)
        y = np.asarray(y, dtype=bool)
        if not (len(u) == len(s) == len(y)):
            raise ValueError('u, s and y differ in length')
        if len(y) == 0 or y.all() or not y.any():
            raise ValueError('the training labels must contain both classes')
        if not (np.isfinite(u).all() and np.isfinite(s).all()):
            raise ValueError('features must be finite')
        blocks = []
        for name, n_basis in _spec(self.kind):
            if name == 'u_linear':
                blocks.append(None)
                continue
            blocks.append(StandardizedBasis.fit(u if name == 'u' else s, n_basis))
        design = _transform(self.kind, blocks, u, s)
        model = LogisticRegression(C=self.C, solver='lbfgs', max_iter=self.max_iter, penalty='l2',
                                   fit_intercept=True)
        model.fit(design, y.astype(np.int8))
        self.blocks, self.model, self.n_train = blocks, model, int(len(y))
        return self

    def design_matrix(self, u: np.ndarray, s: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError('the model is not fitted')
        return _transform(self.kind, self.blocks, np.asarray(u, dtype=float), np.asarray(s, dtype=float))

    def predict_proba(self, u: np.ndarray, s: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self.design_matrix(u, s))[:, 1]

    @property
    def n_coefficients(self) -> int:
        if self.model is None:
            raise ValueError('the model is not fitted')
        return int(self.model.coef_.size + self.model.intercept_.size)

    @property
    def n_spline_columns(self) -> int:
        return int(sum(block.n_columns for block in self.blocks if block is not None))

    def diagnostics(self) -> dict:
        if self.model is None:
            raise ValueError('the model is not fitted')
        return {
            'kind': self.kind,
            'C': self.C,
            'n_train': self.n_train,
            'n_spline_columns': self.n_spline_columns,
            'n_coefficients': self.n_coefficients,
            'n_iter': int(np.max(self.model.n_iter_)),
            'converged': bool(np.max(self.model.n_iter_) < self.max_iter),
            'intercept': float(self.model.intercept_[0]),
            'coefficient_norm': float(np.linalg.norm(self.model.coef_)),
            'coefficient_signs': [int(np.sign(v)) for v in self.model.coef_[0]],
        }
