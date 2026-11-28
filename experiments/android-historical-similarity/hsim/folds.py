"""Package-grouped, class-stratified folds and deterministic pilot query sampling (protocol P1, P2, P14)."""
import hashlib
from collections import defaultdict

import numpy as np

from . import SEED


def key(*parts):
    return hashlib.sha256('|'.join(str(p) for p in parts).encode()).hexdigest()


def package_folds(app_package, app_label, k, seed, apps=None):
    """Fold per app (array, -1 for apps not in `apps`). All captures of a package share a fold; within each
    class, packages are ordered by sha256(seed:package) and assigned round-robin."""
    n = len(app_package)
    apps = range(n) if apps is None else apps
    pkg_label, pkg_apps = {}, defaultdict(list)
    for a in apps:
        p = app_package[a]
        pkg_apps[p].append(a)
        pkg_label[p] = max(pkg_label.get(p, 0), int(app_label[a]))
    fold = np.full(n, -1, dtype=np.int16)
    for c in sorted(set(pkg_label.values())):
        pkgs = sorted((p for p in pkg_label if pkg_label[p] == c), key=lambda p: hashlib.sha256(f'{seed}:{p}'.encode()).hexdigest())
        for i, p in enumerate(pkgs):
            for a in pkg_apps[p]:
                fold[a] = i % k
    return fold


def nested_folds(app_package, app_label, k_outer=5, k_inner=4, seed=SEED):
    """(outer fold per app, {o: inner fold per app, -1 outside the outer-training set})."""
    outer = package_folds(app_package, app_label, k_outer, seed)
    inner = {}
    for o in range(k_outer):
        train = [a for a in range(len(app_package)) if outer[a] != o]
        inner[o] = package_folds(app_package, app_label, k_inner, f'{seed}-inner-{o}', apps=train)
    return outer, inner


def _equal_allocation(sizes, total):
    """Equal per-app quota (largest remainders by order), capped at app size; leftovers redistributed."""
    alloc = np.zeros(len(sizes), dtype=np.int64)
    remaining = min(int(total), int(sizes.sum()))
    open_ = np.ones(len(sizes), dtype=bool)
    while remaining > 0 and open_.any():
        idx = np.flatnonzero(open_)
        share = remaining // len(idx)
        extra = remaining - share * len(idx)
        give = np.full(len(idx), share, dtype=np.int64)
        give[:extra] += 1
        room = sizes[idx] - alloc[idx]
        give = np.minimum(give, room)
        alloc[idx] += give
        remaining -= int(give.sum())
        open_ = alloc < sizes
        if give.sum() == 0:
            break
    return alloc


def sample_queries(flow_app, flow_y, flow_id, app_label, apps, total, seed, tag):
    """Stratified pilot sample from the flows of `apps`: class allocation proportional to the class flow
    shares, equal per app within class, flows within an app by smallest sha256 key. Returns (row indices
    into the flow arrays, design weights n_app / n_sampled_app). total=None selects every flow (weight 1)."""
    apps = np.asarray(sorted(apps))
    rows = np.flatnonzero(np.isin(flow_app, apps))
    if total is None or total >= len(rows):
        return rows, np.ones(len(rows))
    sizes = np.bincount(flow_app[rows], minlength=len(app_label))
    chosen, weights = [], []
    class_flows = {c: int(sizes[apps[app_label[apps] == c]].sum()) for c in (0, 1)}
    n_all = sum(class_flows.values())
    quota = {1: int(round(total * class_flows[1] / n_all))}
    quota[0] = total - quota[1]
    by_app = defaultdict(list)
    for r in rows:
        by_app[int(flow_app[r])].append(r)
    for c in (0, 1):
        cls_apps = apps[app_label[apps] == c]
        if not len(cls_apps) or quota[c] <= 0:
            continue
        order = sorted(cls_apps, key=lambda a: key(seed, tag, 'app', a))
        alloc = _equal_allocation(sizes[order], quota[c])
        for a, m in zip(order, alloc):
            if m == 0:
                continue
            rs = sorted(by_app[int(a)], key=lambda r: key(seed, tag, int(flow_id[r])))[:m]
            chosen.extend(rs)
            weights.extend([sizes[a] / m] * m)
    order = np.argsort(np.asarray(chosen), kind='stable')
    return np.asarray(chosen, dtype=np.int64)[order], np.asarray(weights, dtype=float)[order]
