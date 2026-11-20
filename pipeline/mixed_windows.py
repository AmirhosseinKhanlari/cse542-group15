"""Mixed batches with a varying adware share, built from whole-app pools.

The recorded data is not usable as a time-ordered stream: all adware was
captured on 2017-06-13..16 and benign traffic afterwards, so time-ordered
batches are almost all-benign or all-adware. Here every batch mixes shuffled
pieces of many apps, and its adware share is drawn uniformly from an assumed
range of normal traffic (a simulation assumption, not measured prevalence).

Built on the teammate's detector (`drift_detection.drift_psi`): `Pool`,
`SequentialStream` (each flow used at most once), `bootstrap_take`,
`calibrate`, `alarms` and `cp_upper` are reused unchanged. What is new is
(1) a per-batch adware share drawn from a range instead of a fixed share,
(2) the classifier's own decision threshold for the flag-rate signal,
(3) pools built from the shared app groups, keyed by capture or package, and
(4) paired substitution checks that compare alarms with measured degradation.

Labels and families are used only to choose rows and to evaluate; the
detector sees PSI bins and model probabilities only. "Recall" is recall on
flows from adware-labelled captures: every flow of an adware capture is
labelled adware, including routine traffic recorded alongside it.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from drift_detection.drift_psi import (Pool, SequentialStream, WindowStats, _app_folds, alarms, bin_indices,
                                       bootstrap_take, calibrate, cp_upper, psi_from_bins)

SIGNALS = ('psi', 'flag', 'uncertain', 'any')


@dataclass(frozen=True)
class WindowSettings:
    size: int
    piece_flows: int
    share_min: float
    share_max: float
    decision_threshold: float
    confidence: float

    @classmethod
    def from_config(cls, config):
        return cls(config['windows']['size'], config['windows']['app_piece_flows'],
                   config['windows']['adware_share']['min'], config['windows']['adware_share']['max'],
                   config['classifier']['decision_threshold'], config['detector']['uncertainty_confidence'])

    def counts(self, rng, unseen_fraction=0.0):
        """(benign, known adware, unseen adware) flows for one batch, and the drawn adware share.

        The adware count follows the drawn share. `unseen_fraction` is the fraction
        of the ADWARE flows that come from the unseen family (e.g. 0.2 of 10 adware
        flows = 2 unseen + 8 known). So the class mix never depends on the unseen
        request, and the family mix within adware is the same in every batch.
        (The teammate's `window_counts` uses a share of the whole batch instead.)
        """
        share = float(rng.uniform(self.share_min, self.share_max))
        adware = int(round(share * self.size))
        unseen = int(round(unseen_fraction * adware))
        return (self.size - adware, adware - unseen, unseen), share


class TaggedPool(Pool):
    """The teammate's `Pool`, plus per-row tags (capture ID, benign collection, routine flag).

    `app` is the identity used for app pieces and folds: the capture ID, or the
    package when captures of one package must stay together.
    """

    def __init__(self, B, P, y, family, app, tags=None):
        super().__init__(B, P, y, family, app)
        self.tags = tags or {}

    def subset(self, mask):
        return TaggedPool(self.B[mask], self.P[mask], self.y[mask], self.family[mask], self.app[mask],
                          {key: value[mask] for key, value in self.tags.items()})


def build_pools(batches, reference, probability, unseen_families, identity=None):
    """Score a group's flows once and split them into benign / known / unseen pools.

    `batches` yields `Batch` objects (e.g. `AppGroups.batches(data, name)`);
    `probability(features)` returns P(adware) per flow, and only ever receives
    the feature columns. `identity(capture_id)` gives the key that keeps apps
    apart (default: the capture itself; `AppGroups.identity` for packages).

    The pools cache this model's probabilities. A strategy that updates the
    model must score flows again; reusing these pools would evaluate the old model.
    """
    keys = ('benign', 'known', 'unseen')
    names = ('B', 'P', 'family', 'app', 'capture', 'benign_set', 'routine')
    parts = {key: {name: [] for name in names} for key in keys}
    cache = {}
    for batch in batches:
        labels = batch.labels.to_numpy()
        meta = batch.metadata
        family = meta['family'].astype(str).to_numpy(object)
        unseen = np.isin(family, list(unseen_families)) & (labels == 1)
        masks = {'benign': labels == 0, 'known': (labels == 1) & ~unseen, 'unseen': unseen}
        capture = meta['app_id'].astype(str).to_numpy(object)
        if identity is None:
            app = capture
        else:
            app = np.array([cache.setdefault(c, identity(c)) for c in capture], dtype=object)
        values = {'B': bin_indices(reference, batch.features),
                  'P': np.asarray(probability(batch.features), dtype=float),
                  'family': family, 'app': app, 'capture': capture,
                  'benign_set': meta['benign_set'].astype(str).to_numpy(object),
                  'routine': meta['is_routine'].to_numpy(dtype=bool)}
        for key, mask in masks.items():
            if mask.any():
                for name in names:
                    parts[key][name].append(values[name][mask])
    pools = {}
    width = len(reference)
    for key, p in parts.items():
        if p['B']:
            data = {name: np.concatenate(p[name]) for name in names}
        else:
            data = {name: np.empty(0, dtype=object) for name in names}
            data.update(B=np.empty((0, width), dtype=np.int16), P=np.empty(0), routine=np.empty(0, dtype=bool))
        pools[key] = TaggedPool(data['B'], data['P'], np.full(len(data['P']), key != 'benign'), data['family'],
                                data['app'], {name: data[name] for name in ('capture', 'benign_set', 'routine')})
    return pools


def batch_stats(reference, parts, settings):
    """Detector signals for one batch, with the classifier's decision threshold.

    parts: list of (Pool, row positions). F1 and recall use labels and are for evaluation only.
    """
    parts = [(pool, ix) for pool, ix in parts if len(ix)]
    B = np.vstack([pool.B[ix] for pool, ix in parts])
    P = np.concatenate([pool.P[ix] for pool, ix in parts])
    y = np.concatenate([pool.y[ix] for pool, ix in parts])
    pred = P > settings.decision_threshold
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float('nan')
    recall = tp / (tp + fn) if (tp + fn) else float('nan')
    stats = WindowStats(psi_from_bins(reference, B), float(pred.mean()),
                        float((np.maximum(P, 1 - P) < settings.confidence).mean()), f1, recall, len(P))
    tn = int((~pred & ~y).sum())
    return stats, [[tn, fp], [fn, tp]]


def normal_bootstrap(benign, known, reference, settings, count, rng):
    """`count` resampled normal batches (benign + known adware, varying share)."""
    out = []
    for _ in range(count):
        (nb, nk, _), _ = settings.counts(rng)
        parts = [(benign, bootstrap_take(benign, nb, rng, settings.piece_flows)),
                 (known, bootstrap_take(known, nk, rng, settings.piece_flows))]
        out.append(batch_stats(reference, parts, settings)[0])
    return out


def calibrate_range(benign, known, reference, settings, *, bootstrap_windows, alpha, q_feat, rng):
    """Alarm thresholds from normal batches whose adware share varies over the assumed range.

    `alpha` is the calibration budget: the share of normal batches allowed to alarm when
    the thresholds are SET. Whether a measured rate is acceptable is a separate setting.
    """
    null = normal_bootstrap(benign, known, reference, settings, bootstrap_windows, rng)
    return calibrate(reference, null, alpha, q_feat)


def _record(index, stats, matrix, alarm, share, counts, substituted=0):
    nb, nk, nu = counts
    return {'batch': index, 'flows': stats.n, 'drawn_adware_share': share,
            'adware_share': (nk + nu) / stats.n, 'unseen_flow_share': nu / stats.n, 'benign_flows': nb,
            'known_adware_flows': nk, 'unseen_flows': nu, 'substituted_flows': substituted,
            'psi_k': alarm['k'], 'psi_mean': stats.psi_mean, 'flag_rate': stats.flag_rate,
            'uncertain': stats.uncertain, **{f'alarm_{s}': bool(alarm[s]) for s in SIGNALS},
            'f1': stats.f1, 'adware_recall': stats.recall, 'confusion_matrix': matrix}


def _normal_batches(benign, known, reference, thresholds, settings, rng):
    """Distinct normal batches (no flow reused) from two pools, until either runs out."""
    streams = (SequentialStream(benign, rng, settings.piece_flows), SequentialStream(known, rng, settings.piece_flows))
    index = 0
    while True:
        counts, share = settings.counts(rng)
        taken = [stream.take(n) for stream, n in zip(streams, counts[:2])]
        if any(ix is None for ix in taken):
            return
        stats, matrix = batch_stats(reference, [(benign, taken[0]), (known, taken[1])], settings)
        yield _record(index, stats, matrix, alarms(stats, thresholds), share, counts)
        index += 1


def _rate_summary(table, group_column, *, acceptance, bound_confidence):
    """Alarm counts per signal, a one-sided upper bound, and per-group counts."""
    batches = len(table)
    out = {'batches': batches, 'acceptance_max_rate': acceptance, 'bound_confidence': bound_confidence}
    for signal in SIGNALS:
        hits = int(table[f'alarm_{signal}'].sum()) if batches else 0
        out[f'{signal}_alarms'] = hits
        out[f'{signal}_rate'] = hits / batches if batches else None
    upper = cp_upper(out['any_alarms'], batches, bound_confidence) if batches else None
    out['any_rate_upper_bound'] = upper
    out['meets_acceptance'] = bool(upper is not None and upper <= acceptance)
    out['batches_needed_with_zero_alarms'] = int(np.ceil(np.log(1 - bound_confidence) / np.log(1 - acceptance)))
    out['by_group'] = ([{group_column: int(g), 'batches': int(len(part)), 'alarms': int(part.alarm_any.sum())}
                        for g, part in table.groupby(group_column)] if batches else [])
    out['note'] = ('The bound treats batches as independent trials with one common rate. Batches share '
                   'apps, so it is a nominal bound, not a guarantee.')
    return out


def false_alarm_check(benign, known, reference, settings, *, folds, bootstrap_windows, alpha, acceptance, q_feat,
                      bound_confidence, seed):
    """App-grouped K-fold false-alarm check on normal traffic with a varying adware share.

    For each fold: thresholds are calibrated (budget `alpha`) on the other folds'
    apps, then tested on distinct, non-overlapping batches of the held-out apps.
    Apps are grouped by the pools' identity (`Pool.app`), so with package identity
    all captures of a package fall in one fold. Each fold has its own thresholds,
    so this is development evidence about the procedure, not a check of the final
    thresholds. Mirrors the teammate's `cross_validated_far`, with a varying share.
    Returns (per-batch DataFrame, summary dict).
    """
    rng = np.random.default_rng(seed)
    fold_b, fold_k = _app_folds(benign, folds, rng), _app_folds(known, folds, rng)
    rows = []
    for fold in range(folds):
        thresholds = calibrate_range(benign.subset(fold_b != fold), known.subset(fold_k != fold), reference,
                                     settings, bootstrap_windows=bootstrap_windows, alpha=alpha, q_feat=q_feat,
                                     rng=rng)
        for row in _normal_batches(benign.subset(fold_b == fold), known.subset(fold_k == fold), reference,
                                   thresholds, settings, rng):
            rows.append({'fold': fold, **row})
    table = pd.DataFrame(rows)
    summary = {'folds': folds, 'calibration_alpha': alpha, 'benign_apps': benign.n_apps,
               'known_adware_apps': known.n_apps,
               **_rate_summary(table, 'fold', acceptance=acceptance, bound_confidence=bound_confidence)}
    summary['test_batches'] = summary['batches']
    return table, summary


def frozen_normal_check(benign, known, reference, thresholds, settings, *, groups, acceptance, bound_confidence,
                        seed):
    """Alarms of ONE frozen detector on normal batches from independent apps.

    `thresholds` are fixed (e.g. calibrated on all detector calibration apps);
    `benign`/`known` come from apps never used for calibration. Apps are split
    into `groups` by identity, and each group yields its own distinct batches, so
    the summary shows variation across app groups next to the pooled rate.
    """
    rng = np.random.default_rng(seed)
    group_b, group_k = _app_folds(benign, groups, rng), _app_folds(known, groups, rng)
    rows = []
    for group in range(groups):
        for row in _normal_batches(benign.subset(group_b == group), known.subset(group_k == group), reference,
                                   thresholds, settings, rng):
            rows.append({'app_group': group, **row})
    table = pd.DataFrame(rows)
    summary = {'app_groups': groups, 'benign_apps': benign.n_apps, 'known_adware_apps': known.n_apps,
               **_rate_summary(table, 'app_group', acceptance=acceptance, bound_confidence=bound_confidence)}
    return table, summary


def scheduled_replay(pools, reference, thresholds, settings, schedule, seed):
    """Replay mixed batches from replay-group pools following `schedule`.

    schedule: list of {'batches': N, 'unseen_fraction': f}, where f is the fraction
    of each batch's adware flows taken from the unseen family. No flow is reused;
    the replay stops early if a pool runs out.
    """
    rng = np.random.default_rng(seed)
    order = ('benign', 'known', 'unseen')
    streams = [SequentialStream(pools[key], rng, settings.piece_flows) for key in order]
    rows, index, stopped_early = [], 0, False
    for phase_number, phase in enumerate(schedule):
        for _ in range(phase['batches']):
            counts, share = settings.counts(rng, phase['unseen_fraction'])
            taken = [stream.take(n) for stream, n in zip(streams, counts)]
            if any(ix is None for ix in taken):
                stopped_early = True
                break
            stats, matrix = batch_stats(reference, [(pools[k], ix) for k, ix in zip(order, taken)], settings)
            row = _record(index, stats, matrix, alarms(stats, thresholds), share, counts, substituted=counts[2])
            rows.append({'phase': phase_number, 'window': index, 'unseen_fraction': phase['unseen_fraction'], **row})
            index += 1
        if stopped_early:
            break
    return pd.DataFrame(rows), stopped_early


def recall_of(matrix):
    (_, _), (fn, tp) = matrix
    return tp / (tp + fn) if tp + fn else float('nan')


def benign_flag_rate_of(matrix):
    (tn, fp), _ = matrix
    return fp / (tn + fp) if tn + fp else float('nan')


def pooled(matrices):
    return np.asarray(list(matrices), dtype=np.int64).sum(axis=0).tolist()


def mean_ci(values, rng, n_boot=2000, conf=0.95):
    """Mean of paired differences with a percentile bootstrap CI over pairs (as the teammate's delta_f1)."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if not len(values):
        return None, None
    boots = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [(1 - conf) / 2, 1 - (1 - conf) / 2])
    return float(values.mean()), [float(lo), float(hi)]


def paired_substitution_check(pools, reference, thresholds, settings, *, replace, fractions, batches, seed,
                              limits=None, n_boot=2000):
    """Paired batches that differ only in a substituted sub-population.

    pools: {'benign', 'known', 'substitute'}. For every level f the streams restart
    with the same seed, so batch i always has the same benign rows, the same
    known-adware rows and the same adware count as the control (f = 0).
    - replace='known': a fraction f of the batch's ADWARE flows is taken from the
      substitute pool (e.g. an unseen family) instead of known families.
    - replace='benign': a fraction f of the batch's BENIGN flows is taken from the
      substitute pool (e.g. another benign collection).

    Summaries use the windows completed at every level (a common prefix), so
    levels stay comparable when a pool runs out. With `limits`
    ({'recall_drop', 'benign_flag_rate_rise'}), each treated batch is compared with
    its own control batch: it is "degraded" if its recall dropped, or its benign
    flag rate rose, by at least the limit. Alarms are then counted separately for
    degraded and non-degraded batches. Per-batch measurements are noisy.
    Returns (per-batch table, list of per-level summaries).
    """
    if replace not in ('known', 'benign'):
        raise ValueError("replace must be 'known' or 'benign'")
    if len(set(fractions)) != len(fractions) or any(not 0 < f <= 1 for f in fractions):
        raise ValueError('fractions must be unique and in (0, 1]')
    rows, completed, exhausted = [], {}, {}
    for level in [0.0, *fractions]:
        rng = np.random.default_rng(seed)
        streams = {key: SequentialStream(pools[key], rng, settings.piece_flows)
                   for key in ('benign', 'known', 'substitute')}
        completed[level] = 0
        for index in range(batches):
            (nb, nk, _), share = settings.counts(rng)          # control counts: nothing substituted
            ns = int(round(level * (nk if replace == 'known' else nb)))
            taken = {'benign': streams['benign'].take(nb), 'known': streams['known'].take(nk),
                     'substitute': streams['substitute'].take(ns)}
            empty = [key for key, ix in taken.items() if ix is None]
            if empty:
                exhausted[level] = empty[0]
                break
            ib, ik, isub = taken['benign'], taken['known'], taken['substitute']
            if replace == 'known':
                parts = [(pools['benign'], ib), (pools['known'], ik[:nk - ns]), (pools['substitute'], isub)]
                counts = (nb, nk - ns, ns)
            else:
                parts = [(pools['benign'], ib[:nb - ns]), (pools['substitute'], isub), (pools['known'], ik)]
                counts = (nb, nk, 0)
            stats, matrix = batch_stats(reference, parts, settings)
            rows.append({'fraction': level, 'window': index,
                         **_record(index, stats, matrix, alarms(stats, thresholds), share, counts, substituted=ns)})
            completed[level] += 1
    table = pd.DataFrame(rows)
    common = min(completed.values())
    rng = np.random.default_rng(seed)
    summary = []
    if common:
        control = table[(table.fraction == 0) & (table.window < common)].set_index('window')
    for level in fractions:
        row = {'replace': replace, 'fraction': level, 'requested_pairs': batches, 'completed_pairs': completed[level],
               'pairs': common, 'exhausted_pool': exhausted.get(level)}
        if not common:
            summary.append(row)
            continue
        treated = table[(table.fraction == level) & (table.window < common)].set_index('window')
        c, t = control.alarm_any, treated.alarm_any
        only_treated, only_control = int((t & ~c).sum()), int((c & ~t).sum())
        discordant = only_treated + only_control
        recall_c = control.confusion_matrix.map(recall_of)
        recall_t = treated.confusion_matrix.map(recall_of)
        fp_c = control.confusion_matrix.map(benign_flag_rate_of)
        fp_t = treated.confusion_matrix.map(benign_flag_rate_of)
        drop, drop_ci = mean_ci(recall_c - recall_t, rng, n_boot)
        rise, rise_ci = mean_ci(fp_t - fp_c, rng, n_boot)
        f1_change, f1_ci = mean_ci(treated.f1 - control.f1, rng, n_boot)
        row.update({
            'mean_substituted_share': float((treated.substituted_flows / treated.flows).mean()),
            'control_alarms': int(c.sum()), 'treated_alarms': int(t.sum()),
            'alarm_only_treated': only_treated, 'alarm_only_control': only_control,
            'mcnemar_p': float(binomtest(only_treated, discordant, 0.5).pvalue) if discordant else None,
            'recall_control_mean': float(np.nanmean(recall_c)), 'recall_treated_mean': float(np.nanmean(recall_t)),
            'recall_control_pooled': recall_of(pooled(control.confusion_matrix)),
            'recall_treated_pooled': recall_of(pooled(treated.confusion_matrix)),
            'recall_drop_mean': drop, 'recall_drop_ci': drop_ci,
            'benign_flag_rate_control_pooled': benign_flag_rate_of(pooled(control.confusion_matrix)),
            'benign_flag_rate_treated_pooled': benign_flag_rate_of(pooled(treated.confusion_matrix)),
            'benign_flag_rate_rise_mean': rise, 'benign_flag_rate_rise_ci': rise_ci,
            'f1_change_mean': f1_change, 'f1_change_ci': f1_ci})
        if limits is not None:
            degraded = (((recall_c - recall_t) >= limits['recall_drop'])
                        | ((fp_t - fp_c) >= limits['benign_flag_rate_rise']))
            row.update({'degraded_batches': int(degraded.sum()),
                        'alarms_when_degraded': int(t[degraded].sum()),
                        'missed_degraded': int((~t[degraded]).sum()),
                        'not_degraded_batches': int((~degraded).sum()),
                        'alarms_when_not_degraded': int(t[~degraded].sum()),
                        'mean_crosses_limit': bool((drop or 0) >= limits['recall_drop']
                                                   or (rise or 0) >= limits['benign_flag_rate_rise'])})
        summary.append(row)
    return table, summary
