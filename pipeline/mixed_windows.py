"""Mixed batches with a varying adware share, built from whole-app pools.

The recorded data is not usable as a time-ordered stream: all adware was
captured on 2017-06-13..16 and benign traffic afterwards, so time-ordered
batches are almost all-benign or all-adware. Here every batch mixes shuffled
pieces of many apps, and its adware share is drawn uniformly from an agreed
range of normal traffic.

Built on the teammate's detector (`drift_detection.drift_psi`): `Pool`,
`SequentialStream` (each flow used at most once), `bootstrap_take`,
`calibrate`, `alarms` and `cp_upper` are reused unchanged. What is new is
(1) a per-batch adware share drawn from a range instead of a fixed share,
(2) the classifier's own decision threshold for the flag-rate signal, and
(3) pools built from the shared app groups.

Labels and families are used only to choose rows and to evaluate; the
detector sees PSI bins and model probabilities only.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from scipy.stats import binomtest

from drift_detection.drift_psi import (Pool, SequentialStream, WindowStats, _app_folds, alarms, bin_indices,
                                       bootstrap_take, calibrate, cp_upper, delta_f1, psi_from_bins)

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


def build_pools(batches, reference, probability, unseen_families):
    """Score a group's flows once and split them into benign / known / unseen pools.

    `batches` yields `Batch` objects (e.g. `AppGroups.batches(data, name)`);
    `probability(features)` returns P(adware) per flow.
    """
    keys = ('benign', 'known', 'unseen')
    parts = {key: {'B': [], 'P': [], 'family': [], 'app': []} for key in keys}
    for batch in batches:
        labels = batch.labels.to_numpy()
        family = batch.metadata['family'].astype(str).to_numpy(object)
        unseen = np.isin(family, list(unseen_families)) & (labels == 1)
        masks = {'benign': labels == 0, 'known': (labels == 1) & ~unseen, 'unseen': unseen}
        B = bin_indices(reference, batch.features)
        P = np.asarray(probability(batch.features), dtype=float)
        app = batch.metadata['app_id'].astype(str).to_numpy(object)
        for key, mask in masks.items():
            if mask.any():
                parts[key]['B'].append(B[mask])
                parts[key]['P'].append(P[mask])
                parts[key]['family'].append(family[mask])
                parts[key]['app'].append(app[mask])
    pools = {}
    width = len(reference)
    for key, p in parts.items():
        if p['B']:
            B, P = np.concatenate(p['B']), np.concatenate(p['P'])
            family, app = np.concatenate(p['family']), np.concatenate(p['app'])
        else:
            B, P = np.empty((0, width), dtype=np.int16), np.empty(0)
            family = app = np.empty(0, dtype=object)
        pools[key] = Pool(B, P, np.full(len(P), key != 'benign'), family, app)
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
    """Alarm thresholds from normal batches whose adware share varies over the agreed range."""
    null = normal_bootstrap(benign, known, reference, settings, bootstrap_windows, rng)
    return calibrate(reference, null, alpha, q_feat)


def _record(index, stats, matrix, alarm, share, counts):
    nb, nk, nu = counts
    return {'batch': index, 'flows': stats.n, 'drawn_adware_share': share,
            'adware_share': (nk + nu) / stats.n, 'unseen_flow_share': nu / stats.n, 'benign_flows': nb,
            'known_adware_flows': nk, 'unseen_flows': nu,
            'psi_k': alarm['k'], 'psi_mean': stats.psi_mean, 'flag_rate': stats.flag_rate,
            'uncertain': stats.uncertain, **{f'alarm_{s}': bool(alarm[s]) for s in SIGNALS},
            'f1': stats.f1, 'adware_recall': stats.recall, 'confusion_matrix': matrix}


def false_alarm_check(benign, known, reference, settings, *, folds, bootstrap_windows, alpha, q_feat,
                      bound_confidence, seed):
    """App-grouped K-fold false-alarm check on normal traffic with a varying adware share.

    For each fold: thresholds are fitted on the other folds' apps, then tested on
    distinct, non-overlapping batches of the held-out apps (no flow reused).
    Mirrors the teammate's `cross_validated_far`, with a varying share.
    Returns (per-batch DataFrame, summary dict).
    """
    rng = np.random.default_rng(seed)
    fold_b, fold_k = _app_folds(benign, folds, rng), _app_folds(known, folds, rng)
    rows = []
    for fold in range(folds):
        thresholds = calibrate_range(benign.subset(fold_b != fold), known.subset(fold_k != fold), reference,
                                     settings, bootstrap_windows=bootstrap_windows, alpha=alpha, q_feat=q_feat,
                                     rng=rng)
        streams = (SequentialStream(benign.subset(fold_b == fold), rng, settings.piece_flows),
                   SequentialStream(known.subset(fold_k == fold), rng, settings.piece_flows))
        index = 0
        while True:
            counts, share = settings.counts(rng)
            taken = [stream.take(n) for stream, n in zip(streams, counts[:2])]
            if any(ix is None for ix in taken):
                break
            stats, matrix = batch_stats(reference, list(zip((s.pool for s in streams), taken)), settings)
            rows.append({'fold': fold, **_record(index, stats, matrix, alarms(stats, thresholds), share, counts)})
            index += 1
    table = pd.DataFrame(rows)
    windows = len(table)
    summary = {'folds': folds, 'test_batches': windows,
               'benign_apps': benign.n_apps, 'known_adware_apps': known.n_apps,
               'false_alarm_target': alpha, 'bound_confidence': bound_confidence}
    for signal in SIGNALS:
        hits = int(table[f'alarm_{signal}'].sum()) if windows else 0
        summary[f'{signal}_alarms'] = hits
        summary[f'{signal}_rate'] = hits / windows if windows else None
    upper = cp_upper(summary['any_alarms'], windows, bound_confidence) if windows else None
    summary['any_rate_upper_bound'] = upper
    summary['meets_target'] = bool(upper is not None and upper <= alpha)
    summary['batches_needed_with_zero_alarms'] = int(np.ceil(np.log(1 - bound_confidence) / np.log(1 - alpha)))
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
            row = _record(index, stats, matrix, alarms(stats, thresholds), share, counts)
            rows.append({'phase': phase_number, 'window': index, 'unseen_fraction': phase['unseen_fraction'], **row})
            index += 1
        if stopped_early:
            break
    return pd.DataFrame(rows), stopped_early


def paired_unseen_check(pools, reference, thresholds, settings, unseen_fractions, batches, seed):
    """Paired batches: same benign flows and total adware count; only the family mix differs.

    For every level f in `unseen_fractions` the streams restart with the same seed,
    so batch i always has the same benign flows, the same adware count and the
    same known-adware flows as the control (f = 0). A fraction f of the batch's
    adware flows is replaced by unseen-family flows. Returns (per-batch table, summary).
    """
    rows = []
    for level in [0.0, *unseen_fractions]:
        rng = np.random.default_rng(seed)
        benign, known, unseen = (SequentialStream(pools[key], rng, settings.piece_flows)
                                 for key in ('benign', 'known', 'unseen'))
        for index in range(batches):
            (nb, nk, _), share = settings.counts(rng)          # control counts: no unseen flows
            adware = nk
            nu = int(round(level * adware))
            ib, ik, iu = benign.take(nb), known.take(adware), unseen.take(nu)
            if ib is None or ik is None or iu is None:
                break
            parts = [(pools['benign'], ib), (pools['known'], ik[:adware - nu]), (pools['unseen'], iu)]
            stats, matrix = batch_stats(reference, parts, settings)
            rows.append({'unseen_fraction': level, 'window': index,
                         **_record(index, stats, matrix, alarms(stats, thresholds), share, (nb, adware - nu, nu))})
    table = pd.DataFrame(rows)
    control = table[table.unseen_fraction == 0].set_index('window')
    # The teammate's delta_f1 keys levels by an `unseen_share` column.
    deltas = (delta_f1(table.rename(columns={'unseen_fraction': 'unseen_share'}), seed=seed)
              .set_index('unseen_share') if len(table) else pd.DataFrame())
    summary = []
    for level in unseen_fractions:
        treated = table[table.unseen_fraction == level].set_index('window')
        common = control.index.intersection(treated.index)
        c, t = control.loc[common, 'alarm_any'], treated.loc[common, 'alarm_any']
        only_unseen, only_control = int((t & ~c).sum()), int((c & ~t).sum())
        discordant = only_unseen + only_control
        row = {'unseen_fraction': level, 'pairs': len(common),
               'mean_actual_unseen_share': float(treated.loc[common, 'unseen_flow_share'].mean()) if len(common) else None,
               'control_alarms': int(c.sum()), 'unseen_alarms': int(t.sum()),
               'alarm_only_with_unseen': only_unseen, 'alarm_only_in_control': only_control,
               'mcnemar_p': float(binomtest(only_unseen, discordant, 0.5).pvalue) if discordant else None}
        if level in deltas.index:
            d = deltas.loc[level]
            row.update({'recall_control': float(control.loc[common, 'adware_recall'].mean()),
                        'recall_with_unseen': float(treated.loc[common, 'adware_recall'].mean()),
                        'delta_recall': float(d['delta_recall']), 'delta_f1': float(d['delta_f1']),
                        'delta_f1_ci': [float(d['ci_lo']), float(d['ci_hi'])]})
        summary.append(row)
    return table, summary
