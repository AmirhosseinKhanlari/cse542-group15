"""Compare model-update strategies on one shared replay plan.

Step 1 of the update-strategy comparison: every strategy sees the same mixed
batches, the same delayed labels and the same scheduled update opportunities.
- keep: the frozen classifier, never updated;
- incremental: at each opportunity, add `new_trees` trees fitted only on the
  labels not yet used by an incremental update (scikit-learn warm start).
  Existing trees are not changed, and every tree has an equal vote;
- full_retrain: at each opportunity, refit a new forest with the baseline's
  hyperparameters on the original training data plus every released label;
- retune_threshold: keep the frozen forest, but at each opportunity re-pick the
  decision threshold on every released label, with the rule that chose 0.20 on
  validation. A control for how much of an update's effect is a threshold shift.

Each strategy predicts a batch before any of that batch's labels exist, and
scores later batches with its own current model. Labels of batch t are
released after batch t + delay. The plan (rows, order, labelled rows) is built
once and shared, so strategies differ only in how they update. Updated models
are scored on later flows from the same replay apps that supplied the labels,
as in deployment; per-app counts let results be split into flows from apps
with released labels and flows from apps without.

With a `RunCache` (pipeline/run_cache.py), strategies built from a `BaseForest`
look predictions up by an exact fingerprint of their current model and the rows
scored, and load or fit a forest only when a prediction is not cached. Results
are identical with and without the cache (docs/developer/caching.md).
"""
import functools
import gc
import importlib
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.base import clone

from drift_detection.drift_psi import SequentialStream
from pipeline.classifier import BaselineClassifier
from pipeline.mixed_windows import TaggedPool, mean_ci
from pipeline.provenance import file_sha256
from pipeline.run_cache import array_digest, key_for, library_versions, source_digest

STRATEGIES = ('keep', 'incremental', 'full_retrain', 'retune_threshold')
SUBPOPULATIONS = ('benign_normal', 'benign_shift', 'known', 'unseen')
SUBSETS = ('all', 'labelled_apps', 'unlabelled_apps')


@dataclass
class GroupData:
    """All flows of one app group in memory, in the group's chronological order."""
    X: np.ndarray                # float32 features, columns in the model's feature order
    y: np.ndarray                # 0 benign, 1 adware (from the capture)
    family: np.ndarray
    capture: np.ndarray
    identity: np.ndarray         # package (v3) or capture: keeps apps apart in pieces and statistics
    benign_set: np.ndarray
    routine: np.ndarray

    def __len__(self):
        return len(self.y)


def load_group(groups, data, name, feature_names, batch_size=50000):
    """Read one group's flows into a `GroupData` (features ordered as `feature_names`)."""
    parts = {key: [] for key in ('X', 'y', 'family', 'capture', 'benign_set', 'routine')}
    for batch in groups.batches(data, name, batch_size):
        parts['X'].append(batch.features.loc[:, list(feature_names)].to_numpy(dtype=np.float32))
        parts['y'].append(batch.labels.to_numpy(dtype=np.int8))
        meta = batch.metadata
        parts['family'].append(meta['family'].astype(str).to_numpy(object))
        parts['capture'].append(meta['app_id'].astype(str).to_numpy(object))
        parts['benign_set'].append(meta['benign_set'].astype(str).to_numpy(object))
        parts['routine'].append(meta['is_routine'].to_numpy(dtype=bool))
    joined = {key: np.concatenate(value) for key, value in parts.items()}
    identity = np.array([groups.identity(c) for c in joined['capture']], dtype=object)
    return GroupData(np.ascontiguousarray(joined['X']), joined['y'], joined['family'], joined['capture'],
                     identity, joined['benign_set'], joined['routine'])


@dataclass
class ReplayPlan:
    """Shared replay: rows of each batch, their phase, and which rows get labelled."""
    batches: list
    phases: list
    labelled: list
    delay: int
    counts: list = field(default_factory=list)

    def released_after(self, t):
        """Rows whose labels become available at the end of batch t (labelled rows of batch t - delay)."""
        source = t - self.delay
        return self.labelled[source] if source >= 0 else np.empty(0, dtype=np.int64)


def subpopulation_masks(data, unseen_families, shifted_benign_sets):
    benign = data.y == 0
    shifted = np.isin(data.benign_set, list(shifted_benign_sets))
    unseen = np.isin(data.family, list(unseen_families)) & ~benign
    return {'benign_normal': benign & ~shifted, 'benign_shift': benign & shifted,
            'known': ~benign & ~unseen, 'unseen': unseen}


def build_plan(data, settings, phases, *, unseen_families, shifted_benign_sets, labels_per_batch, delay, seed):
    """Mixed batches following `phases`, with no flow used twice.

    phases: list of {'name', 'batches', 'unseen_fraction', 'benign_shift_fraction'}.
    unseen_fraction is the fraction of each batch's adware flows from unseen
    families; benign_shift_fraction is the fraction of its benign flows from the
    shifted benign collections. Each batch gets `labels_per_batch` labelled rows,
    chosen at random with a separate generator, so the batches themselves do not
    depend on the label budget. Labels are released `delay` batches later.
    """
    if delay < 1:
        raise ValueError('delay must be at least 1 batch, so every batch is predicted before its labels exist')
    rng = np.random.default_rng(seed)
    label_rng = np.random.default_rng([seed, 1])
    masks = subpopulation_masks(data, unseen_families, shifted_benign_sets)
    pools, streams = {}, {}
    for key in SUBPOPULATIONS:
        rows = np.flatnonzero(masks[key])
        n = len(rows)
        pools[key] = TaggedPool(np.zeros((n, 0), dtype=np.int16), np.zeros(n), data.y[rows].astype(bool),
                                data.family[rows], data.identity[rows], {'row': rows})
        streams[key] = SequentialStream(pools[key], rng, settings.piece_flows)
    plan = ReplayPlan([], [], [], delay)
    for phase in phases:
        for index in range(phase['batches']):
            (nb, nk, nu), share = settings.counts(rng, phase['unseen_fraction'])
            ns = int(round(phase['benign_shift_fraction'] * nb))
            wanted = {'benign_normal': nb - ns, 'benign_shift': ns, 'known': nk, 'unseen': nu}
            rows = []
            for key, count in wanted.items():
                taken = streams[key].take(count)
                if taken is None:
                    raise ValueError(f"phase {phase['name']!r}: the {key} pool ran out at batch {index}; "
                                     'use fewer batches or a smaller fraction')
                rows.append(pools[key].tags['row'][taken])
            rows = np.concatenate(rows)
            plan.batches.append(rows)
            plan.phases.append(phase['name'])
            plan.labelled.append(np.sort(label_rng.choice(rows, size=min(labels_per_batch, len(rows)),
                                                          replace=False)))
            plan.counts.append({'drawn_adware_share': share, **{key: int(v) for key, v in wanted.items()}})
    return plan


def choose_threshold(labels, probabilities):
    """Highest F1 over thresholds 0.05, 0.10, ..., 0.95; ties broken by precision, then the higher threshold.

    The rule of `experiments.model_search.choose_threshold`, which picked 0.20 on validation. F1 is
    computed exactly as 2tp / (2tp + fp + fn), so exact F1 ties go to the precision tie-break as
    documented (model_search's floating-point 2pr / (p + r) can break such ties arbitrarily).
    """
    labels = np.asarray(labels) == 1
    best = None
    for threshold in np.arange(1, 20) / 20:
        pred = probabilities > threshold
        tp = int((pred & labels).sum())
        fp = int((pred & ~labels).sum())
        fn = int((~pred & labels).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        key = (f1, precision, float(threshold))
        if best is None or key > best:
            best = key
    return best[2]


# ----- deterministic parallel prediction ---------------------------------------------

_POOLS = {}


def _workers(n_jobs, tasks):
    if n_jobs is None or n_jobs == 1:
        return 1
    count = n_jobs if n_jobs > 0 else max(1, (os.cpu_count() or 1) + 1 + n_jobs)    # joblib's meaning of -1, -2, ...
    return max(1, min(count, tasks))


def _tree_probability(X, tree):
    return tree.predict_proba(X, check_input=False)


def forest_probability(model, X, n_jobs=1, max_chunk_bytes=64 * 2**20):
    """`model.predict_proba(X)` of a fitted scikit-learn forest, bit for bit as with n_jobs=1.

    The trees are scored on up to `n_jobs` threads, and their probabilities are then added in tree
    order, exactly as scikit-learn's single-threaded loop adds them. (scikit-learn's own n_jobs > 1 adds
    the trees in whatever order the threads finish, which can change the last bit of a probability and
    so the side of a threshold a flow falls on.) Rows are processed in chunks whose per-tree outputs
    take at most `max_chunk_bytes`.
    """
    if getattr(model, 'n_outputs_', 1) != 1:
        raise ValueError('only single-output forests are supported')
    X = model._validate_X_predict(X)
    trees = model.estimators_
    workers = _workers(n_jobs, len(trees))
    classes = model.n_classes_
    out = np.zeros((X.shape[0], classes), dtype=np.float64)
    step = max(1, max_chunk_bytes // (8 * classes * len(trees)))
    for start in range(0, X.shape[0], step):
        part = X[start:start + step]
        if workers == 1:
            outputs = (_tree_probability(part, tree) for tree in trees)
        else:
            if workers not in _POOLS:
                _POOLS[workers] = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='forest-predict')
            outputs = _POOLS[workers].map(functools.partial(_tree_probability, part), trees)
        total = np.zeros((part.shape[0], classes), dtype=np.float64)
        for probability in outputs:
            total += probability
        out[start:start + step] = total
    out /= len(trees)
    return out


def describe_forest(model):
    return {'trees': len(model.estimators_), 'nodes': int(sum(e.tree_.node_count for e in model.estimators_))}


def _class_path(estimator):
    return f'{type(estimator).__module__}.{type(estimator).__qualname__}'


def _plain_json(value):
    """True if `value` survives a JSON round trip unchanged (so a cached record can stand in for it)."""
    try:
        return json.loads(json.dumps(value, allow_nan=False)) == value
    except (TypeError, ValueError):
        return False


class BaseForest:
    """The frozen base forest of the experiments, identified by the SHA-256 of its file.

    Strategies built from a BaseForest load the 1.2 GB file only when they need the forest itself, and
    every `load` returns a fresh copy. With a cache, a description of the file (tree and node counts,
    hyperparameters, feature names, training-app signature) is stored under its hash, so a run whose
    predictions are all cached never loads it. `AppGroups.check_model(base)` works as with the classifier.
    """

    def __init__(self, path, cache=None, sha256=None):
        self.path = Path(path)
        self.sha256 = sha256 or file_sha256(self.path)
        self.fingerprint = key_for('base forest', {'sha256': self.sha256})
        cache = cache if cache is not None and cache.enabled else None
        info = cache.get_record('base', self.fingerprint) if cache is not None else None
        if info is None:
            classifier = BaselineClassifier.load(self.path)
            model = classifier.model
            params = model.get_params(deep=False)
            info = {'feature_names': list(classifier.feature_names),
                    'app_partition_signature': getattr(classifier, 'app_partition_signature', None),
                    'estimator': _class_path(model), 'params': params if _plain_json(params) else None,
                    **describe_forest(model)}
            del classifier, model
            gc.collect()
            if cache is not None and _plain_json(info):
                cache.put_record('base', self.fingerprint, info)
        self.info = info
        self.feature_names = tuple(info['feature_names'])
        self.app_partition_signature = info['app_partition_signature']

    def load(self):
        model = BaselineClassifier.load(self.path).model
        model.set_params(n_jobs=1)
        return model

    def template(self):
        """An unfitted forest with the base forest's hyperparameters, as `sklearn.base.clone` gives."""
        if self.info['params'] is None:
            return clone(self.load())
        module, _, name = self.info['estimator'].rpartition('.')
        return getattr(importlib.import_module(module), name)(**self.info['params'])


def _prediction_code():
    return source_digest(forest_probability, _tree_probability, Strategy.adware_probability, Strategy._score)


class Strategy:
    """A classifier plus an update rule. Subclasses implement `update`.

    `update` returns a dict with 'action', 'training_rows' and 'consumed' (whether the new labels were
    used; labels not consumed stay available for the next opportunity). Rules that fit trees also return
    'fit_seconds'. Predictions are bitwise reproducible: trees are scored on `n_jobs` threads and added
    in tree order (`forest_probability`). Fitting uses `n_jobs` cores.

    `model` is a fitted forest or a `BaseForest`. With a BaseForest and an enabled `RunCache`, the strategy
    keeps a fingerprint of its current model (`pipeline.run_cache`): predictions are looked up by that
    fingerprint and the exact rows scored, a fit already recorded in the cache is not repeated, and the
    forest is loaded or rebuilt only when a prediction is missing. A rebuilt forest must match the
    recorded tree and node counts.
    """
    name = None

    def __init__(self, model, n_jobs=-1, cache=None):
        self.base = model if isinstance(model, BaseForest) else None
        self._model = None if self.base is not None else model
        if self._model is not None:
            self._model.set_params(n_jobs=1)
        self.n_jobs = n_jobs
        self.cache = cache if cache is not None and cache.enabled else None
        self.fingerprint = self.base.fingerprint if self.base is not None and self.cache is not None else None
        self.described = ({k: self.base.info[k] for k in ('trees', 'nodes')} if self.base is not None else None)
        self.threshold = None               # decision threshold; set by run_strategy, changed by RetuneThreshold
        self.materializations = 0           # forests loaded or rebuilt on demand
        self.materialize_seconds = 0.0

    @property
    def model(self):
        """The current fitted forest; loaded or rebuilt on first use."""
        if self._model is None:
            started = time.perf_counter()
            model = self._materialize()
            model.set_params(n_jobs=1)
            expected = {k: self.described[k] for k in ('trees', 'nodes')}
            if describe_forest(model) != expected:
                raise RuntimeError(f'{self.name}: the rebuilt forest {describe_forest(model)} does not match the '
                                   f'recorded {expected}; delete the cache or run with --cache refresh')
            self._model = model
            self.materializations += 1
            self.materialize_seconds += time.perf_counter() - started
        return self._model

    def _materialize(self):
        return self.base.load()

    def adware_probability(self, X, digest=None):
        """P(adware) per row. `digest` may pass a precomputed `array_digest(X)` of a large, reused X."""
        if self.fingerprint is None:
            return self._score(X)
        key = key_for('proba', {'model': self.fingerprint, 'rows': digest or array_digest(X),
                                'libraries': library_versions(), 'code': _prediction_code()})
        probability = self.cache.get_array('proba', key, length=len(X))
        if probability is None:
            probability = self._score(X)
            self.cache.put_array('proba', key, probability)
        return probability

    def _score(self, X):
        model = self.model
        return forest_probability(model, X, self.n_jobs)[:, list(model.classes_).index(1)]

    @property
    def trees(self):
        return len(self._model.estimators_) if self._model is not None else self.described['trees']

    def tree_nodes(self):
        return describe_forest(self._model)['nodes'] if self._model is not None else self.described['nodes']

    def _reuse_or_fit(self, fingerprint, fit):
        """A recorded fit for `fingerprint` (then nothing is fitted now) or `fit()`'s result, recorded.

        `fit()` returns (fitted forest, seconds). Returns (record, cache outcome)."""
        record = self.cache.get_record('fit', fingerprint) if fingerprint is not None else None
        if record is not None:
            return record, 'reused'
        model, seconds = fit()
        record = {**describe_forest(model), 'fit_seconds': seconds}
        if fingerprint is not None:
            self.cache.put_record('fit', fingerprint, record)
        return record, 'fitted' if self.cache is not None else 'off'

    def update(self, new_X, new_y, train_X, train_y, all_X, all_y):
        raise NotImplementedError


class Keep(Strategy):
    name = 'keep'

    def update(self, *args):
        return {'action': 'none', 'training_rows': 0, 'consumed': True}


class Incremental(Strategy):
    name = 'incremental'

    def __init__(self, model, new_trees, n_jobs=-1, cache=None):
        super().__init__(model, n_jobs, cache)
        self.new_trees = new_trees
        self.history = []                   # (X, y) of every update, to rebuild a forest that is not in memory

    def _materialize(self):
        model = self.base.load()
        for X, y in self.history:
            self._add_trees(model, X, y)
        return model

    def _add_trees(self, model, X, y):
        """Warm start: fit `new_trees` more trees on (X, y); returns the fitting seconds."""
        model.set_params(warm_start=True, n_estimators=len(model.estimators_) + self.new_trees, n_jobs=self.n_jobs)
        started = time.perf_counter()
        model.fit(X, y)
        seconds = time.perf_counter() - started
        model.set_params(n_jobs=1)
        return seconds

    def update(self, new_X, new_y, *args):
        if len(np.unique(new_y)) < 2:
            # Fitting new trees on one class would also reset the forest's classes. Skip,
            # and keep these labels for the next opportunity.
            return {'action': 'skipped: new labels contain only one class', 'training_rows': 0, 'consumed': False}
        fingerprint = None
        if self.fingerprint is not None:
            # The new forest is fixed by the current one, the new labels and the warm-start code.
            fingerprint = key_for('incremental', {'parent': self.fingerprint, 'X': array_digest(new_X),
                                                  'y': array_digest(new_y), 'new_trees': self.new_trees,
                                                  'libraries': library_versions(),
                                                  'code': source_digest(Incremental._add_trees)})

        def fit():
            model = self.model                  # the current forest (rebuilt from the history if needed)
            return model, self._add_trees(model, new_X, new_y)

        if self._model is not None:             # in memory: adding trees is cheap, so always do it
            model, seconds = fit()
            record = {**describe_forest(model), 'fit_seconds': seconds}
            if fingerprint is not None:
                self.cache.put_record('fit', fingerprint, record)
            outcome = 'fitted' if self.cache is not None else 'off'
        else:
            record, outcome = self._reuse_or_fit(fingerprint, fit)
        self.history.append((new_X, new_y))
        self.fingerprint, self.described = fingerprint, {k: record[k] for k in ('trees', 'nodes')}
        return {'action': f'added {self.new_trees} trees', 'training_rows': int(len(new_y)), 'consumed': True,
                'fit_seconds': record['fit_seconds'], 'cache': outcome}


class FullRetrain(Strategy):
    name = 'full_retrain'

    def __init__(self, model, n_jobs=-1, cache=None):
        super().__init__(model, n_jobs, cache)
        # Same hyperparameters, unfitted.
        self.template = self.base.template() if self.base is not None else clone(model)
        self.fit_inputs = None              # inputs of the current forest's fit, to rebuild it when needed

    def _materialize(self):
        return self.base.load() if self.fit_inputs is None else self._fit(*self.fit_inputs)[0]

    def _fit(self, train_X, train_y, all_X, all_y):
        X, y = np.concatenate([train_X, all_X]), np.concatenate([train_y, all_y])
        model = clone(self.template).set_params(n_jobs=self.n_jobs)
        started = time.perf_counter()
        model.fit(X, y)
        seconds = time.perf_counter() - started
        model.set_params(n_jobs=1)
        return model, seconds

    def _fingerprint(self, train_X, train_y, all_X, all_y):
        """Everything the refit depends on, or None if it cannot be reproduced exactly."""
        params = {k: v for k, v in self.template.get_params(deep=False).items() if k not in ('n_jobs', 'verbose')}
        seed = params.get('random_state')
        if not isinstance(seed, int) or isinstance(seed, bool) or not _plain_json(params):
            return None                     # an unseeded forest differs on every fit, so it is never reused
        return key_for('full retrain', {'estimator': _class_path(self.template), 'params': params,
                                        'X': [array_digest(train_X), array_digest(all_X)],
                                        'y': [array_digest(train_y), array_digest(all_y)],
                                        'libraries': library_versions(), 'code': source_digest(FullRetrain._fit)})

    def update(self, new_X, new_y, train_X, train_y, all_X, all_y):
        self._model = None                  # release the old forest before building the new one (peak memory)
        gc.collect()
        self.fit_inputs = (train_X, train_y, all_X, all_y)
        fingerprint = self._fingerprint(*self.fit_inputs) if self.cache is not None else None

        def fit():
            self._model, seconds = self._fit(*self.fit_inputs)
            return self._model, seconds

        record, outcome = self._reuse_or_fit(fingerprint, fit)
        self.fingerprint, self.described = fingerprint, {k: record[k] for k in ('trees', 'nodes')}
        return {'action': 'refitted', 'training_rows': int(len(train_y) + len(all_y)), 'consumed': True,
                'fit_seconds': record['fit_seconds'], 'cache': outcome}


class RetuneThreshold(Strategy):
    name = 'retune_threshold'

    def update(self, new_X, new_y, train_X, train_y, all_X, all_y):
        if len(np.unique(all_y)) < 2:
            return {'action': 'skipped: released labels contain only one class', 'training_rows': 0,
                    'consumed': False}
        old, self.threshold = self.threshold, choose_threshold(all_y, self.adware_probability(all_X))
        return {'action': f'threshold {old:.2f} -> {self.threshold:.2f}', 'training_rows': int(len(all_y)),
                'consumed': True, 'threshold': self.threshold, 'changed': self.threshold != old}


def make_strategy(name, model, *, new_trees, n_jobs, cache=None):
    """`model`: a fitted forest (used as is) or a `BaseForest` (loaded only when needed)."""
    if name == 'keep':
        return Keep(model, n_jobs, cache)
    if name == 'incremental':
        return Incremental(model, new_trees, n_jobs, cache)
    if name == 'full_retrain':
        return FullRetrain(model, n_jobs, cache)
    if name == 'retune_threshold':
        return RetuneThreshold(model, n_jobs, cache)
    raise ValueError(f'unknown strategy {name!r}')


def _metrics(y, pred):
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    return [[tn, fp], [fn, tp]]


def _by_app(apps, y, pred, seen):
    """{app: [tn, fp, fn, tp, has released labels]} for one batch."""
    keys, inverse = np.unique(apps.astype(str), return_inverse=True)
    def count(mask):
        return np.bincount(inverse, weights=mask, minlength=len(keys)).astype(int)
    tn, fp = count(~pred & (y == 0)), count(pred & (y == 0))
    fn, tp = count(~pred & (y == 1)), count(pred & (y == 1))
    labelled = np.bincount(inverse, weights=seen, minlength=len(keys)) > 0
    return {str(k): [int(a), int(b), int(c), int(d), int(s)] for k, a, b, c, d, s in zip(keys, tn, fp, fn, tp, labelled)}


class ScheduledPolicy:
    """An update opportunity after every `interval`-th batch (step 1)."""
    name = 'scheduled'

    def __init__(self, interval):
        if interval < 1:
            raise ValueError('interval must be at least 1 batch')
        self.interval = interval

    def opportunity(self, t, signals):
        return (t + 1) % self.interval == 0

    def done(self, t, performed):
        pass


def run_strategy(strategy, plan, data, train_X, train_y, *, threshold, interval=None, policy=None, monitor=None,
                 probabilities=None):
    """Replay the plan with one strategy. Returns (per-batch rows, update log, timing).

    At batch t the strategy first predicts all rows of batch t (and, with a `monitor`,
    the drift detector checks the batch using the strategy's current model). Then the
    labels of batch t - delay are released. If the policy (default: scheduled every
    `interval` batches; see `pipeline.update_policies` for alarm-triggered) gives an
    opportunity and more batches follow, the strategy may update; the update affects
    batches t + 1 onward. An opportunity with no labels the strategy has not yet used is
    skipped for every strategy. After a performed update the monitor is told, so it can
    recalibrate. If `probabilities` is a list, each batch's P(adware) is appended to it.

    Training seconds are fitting time (for a fit reused from the cache, the time recorded when it
    was fitted); otherwise the update's own time. Loading or rebuilding a forest on demand is
    counted separately (`materialize_seconds`), not as training or inference.
    """
    if policy is None:
        if interval is None:
            raise ValueError('give an update interval or a policy')
        policy = ScheduledPolicy(interval)
    if strategy.threshold is None:
        strategy.threshold = threshold
    if monitor is not None:
        monitor.start(strategy)
    released, consumed_until = [], 0
    labelled_apps = set()
    rows_out, log = [], []
    inference_seconds = training_seconds = 0.0
    total = len(plan.batches)
    for t, rows in enumerate(plan.batches):
        loading, started = strategy.materialize_seconds, time.perf_counter()
        probability = strategy.adware_probability(data.X[rows])
        inference_seconds += time.perf_counter() - started - (strategy.materialize_seconds - loading)
        if probabilities is not None:
            probabilities.append(probability)
        pred = probability > strategy.threshold
        y, apps = data.y[rows], data.identity[rows]
        signals = monitor.check(rows, probability, strategy.threshold) if monitor is not None else None
        seen = np.fromiter((app in labelled_apps for app in apps), dtype=bool, count=len(apps))
        rows_out.append({'batch': t, 'phase': plan.phases[t], 'update_opportunities_so_far': len(log),
                         'trees': strategy.trees, 'threshold': strategy.threshold, 'flows': int(len(rows)),
                         'confusion_matrix': _metrics(y, pred),
                         'by_app': _by_app(apps, y, pred, seen),
                         'unseen_flows': plan.counts[t]['unseen'], 'benign_shift_flows': plan.counts[t]['benign_shift']})
        if signals is not None:
            rows_out[-1]['detector'] = signals
        newly = plan.released_after(t)
        if len(newly):
            released.append(newly)
            labelled_apps.update(data.identity[newly].tolist())
        if t + 1 < total and policy.opportunity(t, signals):
            all_rows = np.concatenate(released) if released else np.empty(0, dtype=np.int64)
            new_rows = all_rows[consumed_until:]
            if not len(new_rows):
                info, seconds, wall = {'action': 'skipped: no new labels', 'training_rows': 0, 'consumed': False}, 0.0, 0.0
            else:
                new_X, new_y = data.X[new_rows], data.y[new_rows]
                all_X, all_y = data.X[all_rows], data.y[all_rows]
                loading, started = strategy.materialize_seconds, time.perf_counter()
                # A gated strategy also needs each released label's package, to keep its validation packages
                # out of candidate training (pipeline/validation_gate.py). Other strategies are unchanged.
                extra = {'all_groups': data.identity[all_rows]} if getattr(strategy, 'needs_groups', False) else {}
                info = strategy.update(new_X, new_y, train_X, train_y, all_X, all_y, **extra)
                wall = time.perf_counter() - started
                fit = info.pop('fit_seconds', None)
                seconds = fit if fit is not None else wall - (strategy.materialize_seconds - loading)
            training_seconds += seconds
            if info['consumed']:
                consumed_until = len(all_rows)
            # An update that trained but left predictions unchanged (a threshold re-tune that kept the same
            # threshold) neither restarts the alarm cooldown nor triggers a detector recalibration.
            effective = info['training_rows'] > 0 and info.get('changed', True)
            policy.done(t, effective)
            if effective and monitor is not None:
                monitor.model_changed(strategy)
            log.append({'after_batch': t, 'trigger': policy.name, 'seconds': seconds, 'wall_seconds': wall,
                        'labels_released': int(len(all_rows)), 'new_labels': int(len(new_rows)),
                        'newest_labelled_batch': t - plan.delay, 'trees_after': strategy.trees, **info})
    return rows_out, log, {'inference_seconds': inference_seconds, 'training_seconds': training_seconds,
                           'materializations': strategy.materializations,
                           'materialize_seconds': strategy.materialize_seconds}


def pooled(rows):
    matrix = np.zeros((2, 2), dtype=np.int64)
    for row in rows:
        matrix += np.asarray(row['confusion_matrix'])
    (tn, fp), (fn, tp) = matrix.tolist()
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    return {'batches': len(rows), 'confusion_matrix': matrix.tolist(), 'recall': recall, 'precision': precision,
            'f1': f1, 'benign_flag_rate': fp / (tn + fp) if tn + fp else None}


def phase_segments(rows, log):
    """Batch numbers per phase: all of them, and those after the first update that used labels from the phase.

    The second segment ("with phase labels") is where an update could have learned
    from the phase itself: the first opportunity whose newest labelled batch lies in
    the phase and at which the strategy actually updated. Pass keep's or full
    retrain's log for a segment shared by every strategy (they act at the same
    opportunities); an incremental skip would only delay its own segment.
    """
    segments = {}
    for row in rows:
        segments.setdefault(row['phase'], {'all': [], 'with_phase_labels': []})['all'].append(row['batch'])
    for phase, seg in segments.items():
        start = min(seg['all'])
        first = next((u['after_batch'] for u in log
                      if u['newest_labelled_batch'] >= start and u['action'] != 'skipped: no new labels'), None)
        seg['with_phase_labels'] = [b for b in seg['all'] if first is not None and b > first]
    return segments


def phase_summary(rows, segments):
    """Pooled metrics per phase and segment."""
    by_batch = {r['batch']: r for r in rows}
    return {phase: {name: pooled([by_batch[b] for b in batches]) for name, batches in seg.items()}
            for phase, seg in segments.items()}


def _per_batch(row):
    (tn, fp), (fn, tp) = row['confusion_matrix']
    return {'recall': tp / (tp + fn) if tp + fn else float('nan'),
            'benign_flag_rate': fp / (tn + fp) if tn + fp else float('nan'),
            'f1': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float('nan')}


def app_totals(rows, batches, subset='all'):
    """Per-app [tn, fp, fn, tp] summed over `batches`; `subset` keeps flows from apps with or without
    released labels at the time each batch was scored."""
    by_batch = {r['batch']: r for r in rows}
    totals = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for b in batches:
        for app, (tn, fp, fn, tp, labelled) in by_batch[b]['by_app'].items():
            if (subset == 'labelled_apps' and not labelled) or (subset == 'unlabelled_apps' and labelled):
                continue
            totals[app] += (tn, fp, fn, tp)
    return totals


MIN_APPS_FOR_CI = 10


def clustered_difference(mine, keep, metric, rng, n_boot=2000, conf=0.95, min_apps=MIN_APPS_FOR_CI):
    """Pooled difference (strategy minus reference) in recall or benign flag rate over the same flows.

    The 95% CI is a percentile bootstrap that resamples apps (packages), given only when at least
    `min_apps` apps carry the metric: with fewer clusters the bootstrap just echoes the per-app
    values, which are reported instead. Also reported: the app with the largest absolute
    contribution, its signed contribution in metric units, the concentration
    |largest contribution| / sum of |contributions|, and the range of the difference when any
    single app is left out.
    """
    numerator_column, positive_columns = {'recall': (3, (2, 3)), 'benign_flag_rate': (1, (0, 1))}[metric]
    apps = [a for a in sorted(keep) if keep[a][list(positive_columns)].sum() > 0]
    if not apps:
        return None
    K = np.array([keep[a] for a in apps])
    M = np.array([mine[a] for a in apps])
    num = (M[:, numerator_column] - K[:, numerator_column]).astype(float)
    den = K[:, list(positive_columns)].sum(axis=1).astype(float)
    total_num, total_den = num.sum(), den.sum()
    ci = None
    if len(apps) >= min_apps:
        idx = rng.integers(0, len(apps), size=(n_boot, len(apps)))
        boots = num[idx].sum(axis=1) / den[idx].sum(axis=1)
        ci = [float(q) for q in np.quantile(boots, [(1 - conf) / 2, 1 - (1 - conf) / 2])]
    top = int(np.argmax(np.abs(num)))
    rest = total_den - den
    leave_one_out = [(total_num - n) / r for n, r in zip(num, rest) if r > 0]
    magnitude = np.abs(num).sum()
    return {'difference': float(total_num / total_den), 'ci': ci, 'apps': len(apps), 'flows': int(total_den),
            'per_app': ({a: float(n / d) for a, n, d in zip(apps, num, den)} if len(apps) < min_apps else None),
            'top_app': apps[top], 'top_app_flows': int(den[top]),
            'top_app_contribution': float(num[top] / total_den),
            'concentration': float(abs(num[top]) / magnitude) if magnitude else None,
            'difference_without_top_app': float((total_num - num[top]) / rest[top]) if rest[top] > 0 else None,
            'leave_one_app_out_range': ([float(min(leave_one_out)), float(max(leave_one_out))]
                                        if leave_one_out else None)}


def format_difference(entry, digits=3):
    """'+0.012 [-0.003, +0.027]' with an app-resampled CI, or '+0.012 (2 apps: +0.010, +0.014)' without one."""
    if not entry:
        return '–'
    value = f"{entry['difference']:+.{digits}f}"
    if entry['ci'] is not None:
        return f"{value} [{entry['ci'][0]:+.{digits}f}, {entry['ci'][1]:+.{digits}f}]"
    per_app = ', '.join(f'{v:+.{digits}f}' for v in entry['per_app'].values())
    return f"{value} ({entry['apps']} app{'s' if entry['apps'] != 1 else ''}: {per_app}; too few for a CI)"


def compare_to_keep(rows_by_strategy, segments, seed, n_boot=2000):
    """Differences from `keep` on identical batches, per phase and segment.

    - pooled[subset][metric]: pooled difference with an app-clustered bootstrap CI,
      for all flows, flows from apps with released labels, and flows from apps without;
    - per_batch_mean[metric]: mean per-batch difference with a batch-level bootstrap
      CI (treats batches as independent; kept for reference).
    """
    keep_rows = rows_by_strategy['keep']
    keep_batch = {r['batch']: _per_batch(r) for r in keep_rows}
    out = {}
    for name, rows in rows_by_strategy.items():
        if name == 'keep':
            continue
        mine_batch = {r['batch']: _per_batch(r) for r in rows}
        rng = np.random.default_rng(seed)
        out[name] = {}
        for phase, seg in segments.items():
            out[name][phase] = {}
            for segment, batches in seg.items():
                entry = {'batches': len(batches), 'pooled': {}, 'per_batch_mean': {}}
                for subset in SUBSETS:
                    keep_totals = app_totals(keep_rows, batches, subset)
                    mine_totals = app_totals(rows, batches, subset)
                    entry['pooled'][subset] = {metric: clustered_difference(mine_totals, keep_totals, metric, rng, n_boot)
                                               for metric in ('recall', 'benign_flag_rate')}
                for metric in ('recall', 'benign_flag_rate', 'f1'):
                    diffs = [mine_batch[b][metric] - keep_batch[b][metric] for b in batches]
                    mean, ci = mean_ci(diffs, rng, n_boot) if batches else (None, None)
                    entry['per_batch_mean'][metric] = {'mean_difference': mean, 'ci': ci}
                out[name][phase][segment] = entry
    return out
