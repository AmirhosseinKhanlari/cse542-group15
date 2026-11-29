"""Application-holdout folds for injected unseen-app drift.

`holdout_folds` is copied verbatim (behaviour unchanged) from `experiments/psi-historical-familiarity/fam/data.py` on
the unmerged branch `experiment/psi-historical-familiarity-bitmap` (`ef13e5a`), so S1 workloads hold out exactly the
same applications per fold as the familiarity pilot. When that branch is merged, replace this copy with an import.
The equality was checked on the real data (docs/developer/workload-generator.md, "Differential checks").
"""
import numpy as np

from experiments import cesnet_tls22_prepare as prep

HOLDOUT_SEED = 20261128
FOLDS = 5


def holdout_folds(app, category, folds=FOLDS, seed=HOLDOUT_SEED):
    """Application folds: apps grouped by majority CATEGORY, ordered within a category by mix64(seed ^ APP) and dealt
    round-robin into `folds` folds, so every app is held out exactly once. Uses label metadata only.
    Returns ({app: fold}, {app: majority category})."""
    app, category = np.asarray(app, dtype=np.int64), np.asarray(category, dtype=np.int64)
    apps = np.unique(app)
    order = np.lexsort((category, app))
    a_sorted, c_sorted = app[order], category[order]
    starts = np.flatnonzero(np.r_[True, a_sorted[1:] != a_sorted[:-1]])
    majority = {}
    for s, e in zip(starts, np.r_[starts[1:], len(a_sorted)]):
        v, c = np.unique(c_sorted[s:e], return_counts=True)
        majority[int(a_sorted[s])] = int(v[np.argmax(c)])
    key = prep.mix64(np.uint64(seed) ^ apps.astype(np.uint64))
    fold_of = {}
    for cat in sorted(set(majority.values())):
        members = np.array([a for a in apps if majority[int(a)] == cat])
        ranked = members[np.argsort(key[np.searchsorted(apps, members)], kind='stable')]
        for i, a in enumerate(ranked):
            fold_of[int(a)] = i % folds
    return fold_of, majority
