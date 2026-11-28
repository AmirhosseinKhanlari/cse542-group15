"""Batch constructions for the controlled experiments (PLAN section 10).

The two shuffles are CONTROLLED SYNTHETIC manipulations of real held-out rows. Both permute values within a batch
column by column (or block by block), so every per-feature histogram of the batch, and therefore its PSI, is
exactly unchanged. Only joint combinations change.
"""
import numpy as np


def _pick(n, p, rng):
    k = int(round(p * n))
    return np.sort(rng.choice(n, size=k, replace=False)) if k >= 2 else np.empty(0, dtype=np.int64)


def column_shuffle(bins, p, rng):
    """In a fraction p of the rows, permute every column independently among those rows.
    Returns (new bins, selected rows, per-column source rows): new[rows, j] = bins[sources[j], j]."""
    out = np.array(bins, copy=True)
    rows = _pick(len(out), p, rng)
    sources = []
    for j in range(out.shape[1]):
        src = rng.permutation(rows)
        out[rows, j] = np.asarray(bins)[src, j]
        sources.append(src)
    return out, rows, sources


def ppi_block_shuffle(bins, ppi_cols, ppi_len, p, rng):
    """In a fraction p of the rows, permute the whole PPI block among selected rows WITH EQUAL PPI_LEN, so lengths
    and padding stay consistent and only the association between the PPI block and the other features changes."""
    src = np.asarray(bins)
    out = src.copy()
    rows = _pick(len(out), p, rng)
    cols = np.asarray(ppi_cols)
    L = np.asarray(ppi_len)
    for length in np.unique(L[rows]):
        group = rows[L[rows] == length]
        if len(group) >= 2:
            out[np.ix_(group, cols)] = src[np.ix_(rng.permutation(group), cols)]
    return out, rows


def tempered_sample(categories, n, rng, exponent=0.5):
    """Row indices drawn with replacement so that the category distribution becomes proportional to
    share**exponent (exponent 1 reproduces the source mix; 0.5 tempers it toward uniform)."""
    c = np.asarray(categories)
    values, inverse, counts = np.unique(c, return_inverse=True, return_counts=True)
    share = counts / counts.sum()
    target = share ** exponent
    target /= target.sum()
    w = (target / counts)[inverse]
    return rng.choice(len(c), size=n, replace=True, p=w / w.sum())


def inject(known_idx, unknown_idx, n, share, rng):
    """Batch of n row indices: round(share * n) from `unknown_idx`, the rest from `known_idx` (with replacement).
    Returns (indices, is_unknown)."""
    u = int(round(share * n))
    idx = np.concatenate([rng.choice(unknown_idx, u, replace=True), rng.choice(known_idx, n - u, replace=True)])
    flag = np.concatenate([np.ones(u, bool), np.zeros(n - u, bool)])
    order = rng.permutation(n)
    return idx[order], flag[order]
