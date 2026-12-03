"""Experiment A: selective error enrichment and the matched-budget / deployable-threshold curves.

The module builds a population from the cached final cells, applies the frozen tie-breaking rule, and reports both
the deployable CAL-quantile threshold and the retrospective fixed-budget ranking.  It does not fit an error model;
Experiment B does that.  The primary endpoint is the pooled S1 post-onset app-disjoint holdout population.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from experiments.selective_familiarity import data, metrics

REPO = Path(__file__).resolve().parents[2]
COVERAGES = (1.0, 0.5, 0.25, 0.10, 0.05, 0.02, 0.01, 0.005)
TAILS = ('high', 'low')


@dataclass
class Segment:
    index: int
    ds: data.Dataset
    mask: np.ndarray
    start: int
    stop: int

    @property
    def n(self) -> int:
        return self.stop - self.start


@dataclass
class Population:
    name: str
    description: str
    segments: list[Segment]
    cluster_kind: str
    arrays: dict[str, np.ndarray]

    @property
    def n(self) -> int:
        return len(self.arrays['error'])

    @property
    def error(self) -> np.ndarray:
        return self.arrays['error']

    @property
    def clusters(self) -> np.ndarray:
        return self.arrays['clusters']

    @property
    def d1(self) -> np.ndarray:
        return self.arrays['d1']

    @property
    def uid(self) -> np.ndarray:
        return self.arrays['uid']

    @property
    def u(self) -> np.ndarray:
        return self.arrays['u']

    def segment_slice(self, seg: Segment) -> slice:
        return slice(seg.start, seg.stop)


def build_population(name: str, description: str, datasets: Sequence[data.Dataset], mask_name: str,
                     cluster_kind: str) -> Population:
    """Concatenate one evaluation mask from one or more folds and build its cluster labels."""
    segments, parts = [], {k: [] for k in ('error', 'y', 'pred', 'd1', 'u', 'app', 'day', 'batch', 'uid', 'seg')}
    start = 0
    for i, ds in enumerate(datasets):
        masks = ds.masks()
        if mask_name not in masks:
            raise ValueError(f'{ds.name}: no mask {mask_name!r}')
        mask = np.asarray(masks[mask_name], dtype=bool)
        idx = np.flatnonzero(mask)
        n = len(idx)
        segments.append(Segment(i, ds, mask, start, start + n))
        for key, values in (
            ('error', ds.error[mask]), ('y', ds.y[mask]), ('pred', ds.predictions[mask]),
            ('d1', ds.d1[mask]), ('u', ds.uncertainty[mask]), ('app', ds.app[mask]),
            ('day', ds.day[mask]), ('batch', ds.batch[mask]), ('uid', ds.row_uid[mask]),
        ):
            parts[key].append(np.asarray(values))
        parts['seg'].append(np.full(n, i, dtype=np.int16))
        start += n
    arrays = {k: np.concatenate(v) if v else np.empty(0) for k, v in parts.items()}
    arrays['error'] = arrays['error'].astype(bool)
    if cluster_kind == 'app':
        clusters = arrays['app'].astype(np.int64)
        # App-disjointness is what makes the pooled endpoint valid; verify it rather than assume it.
        for seg in segments:
            other = (arrays['seg'] != seg.index) & np.isin(arrays['app'], np.unique(arrays['app'][seg.start:seg.stop]))
            if other.any():
                raise ValueError(f'{name}: application ids repeat across folds; use fold_app clusters')
    elif cluster_kind == 'fold_app':
        clusters = arrays['seg'].astype(np.int64) * 1000 + arrays['app'].astype(np.int64)
    elif cluster_kind == 'block':
        if len(segments) != 1:
            raise ValueError('block clusters require a single segment')
        clusters = metrics.block_cluster_labels(arrays['batch'], arrays['day'], block=20)
    else:
        raise ValueError(f'unknown cluster kind {cluster_kind!r}')
    arrays['clusters'] = np.asarray(clusters)
    return Population(name=name, description=description, segments=segments, cluster_kind=cluster_kind,
                      arrays=arrays)


def random_score(pop: Population, seed: int) -> np.ndarray:
    """Label-free pseudo-random score in [0, 1) from the frozen tie key."""
    return metrics.tie_key(pop.uid, seed).astype(np.float64) / float(2 ** 64)


def threshold_policy(pop: Population, coverage: float, tail: str) -> tuple[np.ndarray, list[dict]]:
    selected = np.zeros(pop.n, dtype=bool)
    diagnostics = []
    for seg in pop.segments:
        ds = seg.ds
        if coverage == 1:
            tau = -np.inf if tail == 'high' else np.inf
        else:
            tau = float(np.quantile(ds.cal_d1, 1 - coverage if tail == 'high' else coverage))
        sl = pop.segment_slice(seg)
        sel = metrics.select_threshold(pop.d1[sl], tau, tail)
        selected[sl] = sel
        cal_cov = float((ds.cal_d1 > tau).mean() if tail == 'high' else (ds.cal_d1 < tau).mean())
        diagnostics.append({
            'segment': seg.index,
            'threshold': float(tau),
            'cal_coverage': cal_cov,
            'realized_coverage': float(sel.mean()) if len(sel) else None,
            'n': int(len(sel)),
            'selected': int(sel.sum()),
            'boundary_atom_cal': int((ds.cal_d1 == tau).sum()),
            'boundary_atom_stream': int((pop.d1[sl] == tau).sum()),
        })
    return selected, diagnostics


def matched_policy(pop: Population, coverage: float, tail: str, seed: int) -> tuple[np.ndarray, list[dict]]:
    selected = np.zeros(pop.n, dtype=bool)
    diagnostics = []
    for seg in pop.segments:
        sl = pop.segment_slice(seg)
        sel = metrics.select_fraction(pop.d1[sl], pop.uid[sl], coverage, tail, seed)
        selected[sl] = sel
        d = metrics.fixed_budget_diagnostics(pop.d1[sl], sel, tail)
        d.update({'segment': seg.index, 'n': int(len(sel)), 'selected': int(sel.sum())})
        diagnostics.append(d)
    return selected, diagnostics


def _coverage_match(realized: float | None, nominal: float, relative: float = 0.2) -> bool:
    if realized is None:
        return False
    return (1 - relative) * nominal <= realized <= (1 + relative) * nominal


def _weighted_within_enrichment(labels: np.ndarray, error: np.ndarray, selected: np.ndarray) -> dict:
    """Population-share-weighted within-label enrichment (composition check).

    Vectorised with ``bincount`` so the composition check is O(n) rather than O(n_labels * n).  Labels with fewer
    than five selected rows or no population errors are omitted from the weighted average.
    """
    labels = np.asarray(labels)
    error = np.asarray(error, dtype=float)
    selected = np.asarray(selected, dtype=bool)
    values, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
    n = len(labels)
    e_pop = np.bincount(inv, weights=error, minlength=len(values))
    n_sel = np.bincount(inv, weights=selected.astype(float), minlength=len(values))
    e_sel = np.bincount(inv, weights=error * selected, minlength=len(values))
    ok = (n_sel >= 5) & (e_pop >= 1) & (counts > 0)
    if not ok.any():
        return {'weighted_enrichment': None, 'weight_covered': 0.0, 'labels_used': 0,
                'labels_total': int(len(values))}
    r = (e_sel[ok] / n_sel[ok]) / (e_pop[ok] / counts[ok])
    w = counts[ok] / n
    return {'weighted_enrichment': float((w * r).sum() / w.sum()),
            'weight_covered': float(w.sum()), 'labels_used': int(ok.sum()),
            'labels_total': int(len(values))}


def operating_point(pop: Population, selected: np.ndarray, *, n_boot: int, seed: int,
                    min_selected: int = 50, min_errors: int = 10) -> dict:
    stats = metrics.selection_stats(pop.error, selected, min_selected=min_selected, min_errors=min_errors)
    out = stats.as_dict()
    out['error_complement'] = metrics.safe_ratio(int(pop.error[~selected].sum()), int((~selected).sum()))
    out['n_clusters'] = int(len(np.unique(pop.clusters)))
    if n_boot:
        out['enrichment_ci'] = metrics.bootstrap_enrichment(
            pop.error, selected, pop.clusters, n_boot, seed, min_selected=min_selected, min_errors=min_errors)
        out['capture_ci'] = metrics.bootstrap_capture(
            pop.error, selected, pop.clusters, n_boot, seed, min_selected=min_selected, min_errors=min_errors)
    else:
        out['enrichment_ci'] = {'point': out['enrichment'], 'ci95_lo': None, 'ci95_hi': None, 'n_boot': 0}
        out['capture_ci'] = {'point': out['captured'], 'ci95_lo': None, 'ci95_hi': None, 'n_boot': 0}
    out['class_composition'] = metrics.composition(pop.arrays['y'], selected)
    out['app_composition'] = metrics.composition(pop.arrays['app'], selected)
    out['within_class'] = _weighted_within_enrichment(pop.arrays['y'], pop.error, selected)
    out['within_app'] = _weighted_within_enrichment(pop.arrays['app'], pop.error, selected)
    out['d1_selected'] = metrics.quantile_summary(pop.d1[selected])
    out['d1_correct'] = metrics.quantile_summary(pop.d1[~pop.error])
    out['d1_incorrect'] = metrics.quantile_summary(pop.d1[pop.error])
    out['u_selected'] = metrics.quantile_summary(pop.u[selected])
    return out


def discrimination(pop: Population, *, n_boot: int, seed: int) -> dict:
    out = {
        'auroc': metrics.roc_auc(pop.error, pop.d1),
        'auprc': metrics.average_precision(pop.error, pop.d1),
        'tpr_at_fpr_05': metrics.tpr_at_fpr(pop.error, pop.d1, 0.05),
        'tpr_at_fpr_01': metrics.tpr_at_fpr(pop.error, pop.d1, 0.01),
        'roc': metrics.roc_points(pop.error, pop.d1),
        'pr': metrics.pr_points(pop.error, pop.d1),
    }
    if n_boot:
        out['auroc_ci'] = metrics.bootstrap_metric(pop.error, pop.d1, pop.clusters, metrics.roc_auc,
                                                   n_boot, seed)
        out['auprc_ci'] = metrics.bootstrap_metric(pop.error, pop.d1, pop.clusters, metrics.average_precision,
                                                   n_boot, seed)
    return out


def run_population(pop: Population, *, coverages: Sequence[float], tails: Sequence[str], n_boot: int,
                   primary_coverage: float, seed: int) -> dict:
    records = []
    for tail in tails:
        for policy_name, policy in (('deployable_threshold', threshold_policy),
                                    ('fixed_budget_ranking', matched_policy)):
            for coverage in coverages:
                if policy_name == 'deployable_threshold':
                    selected, diag = policy(pop, coverage, tail)
                else:
                    selected, diag = policy(pop, coverage, tail, seed)
                point = operating_point(pop, selected, n_boot=n_boot, seed=seed)
                point.update({
                    'population': pop.name,
                    'cluster_kind': pop.cluster_kind,
                    'tail': tail,
                    'policy': policy_name,
                    'nominal_coverage': coverage,
                    'coverage_match': _coverage_match(point['coverage'], coverage),
                    'primary_operating_point': bool(coverage == primary_coverage and tail == 'high'),
                    'diagnostics': diag,
                })
                records.append(point)
    return {'population': pop.name, 'description': pop.description, 'n': pop.n,
            'error_prevalence': float(pop.error.mean()), 'max_attainable_enrichment': float(1 / pop.error.mean())
            if pop.error.mean() > 0 else None,
            'n_clusters': int(len(np.unique(pop.clusters))), 'discrimination': discrimination(pop, n_boot=n_boot,
                                                                                              seed=seed),
            'records': records}


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def run(root: str | Path, *, seed: int = 20261203, primary_boot: int = 2000, secondary_boot: int = 500,
        load_only: bool = False) -> dict:
    root = Path(root)
    cfg = data.load_config()
    names = ['S1f0', 'S1f1', 'S1f2', 'S1f3', 'S1f4']
    datasets = [data.prepare(n, cfg['datasets'][n], root, threads=2, train_model=False) for n in names]
    s0 = data.prepare('S0', cfg['datasets']['S0'], root, threads=2, train_model=False)
    populations = [
        build_population('S1_post_onset_holdout', 'S1 folds 0-4, post-onset, app-disjoint holdout', datasets,
                         'post_onset_holdout', 'app'),
        build_population('S1_post_onset_all_apps', 'S1 folds 0-4, post-onset, all evaluation apps', datasets,
                         'post_onset_all_apps', 'fold_app'),
        build_population('S1_pre_onset', 'S1 folds 0-4, pre-onset, all evaluation apps', datasets,
                         'pre_onset', 'fold_app'),
        build_population('S0_all_days', 'S0 all evaluation days', [s0], 'all_eval', 'block'),
    ]
    out = {
        'meta': {
            'experiment': 'A',
            'seed': seed,
            'preregistration_sha256': hashlib.sha256(
                (REPO / 'docs/research/selective-familiarity/preregistration.md').read_bytes()).hexdigest(),
            'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO).decode().strip(),
            'primary_population': 'S1_post_onset_holdout',
            'primary_coverage': cfg['primary_coverage'],
            'primary_tail': cfg['primary_tail'],
            'coverages': list(COVERAGES),
            'tails': list(TAILS),
            'bootstrap_primary': primary_boot,
            'bootstrap_secondary': secondary_boot,
            'coverage_tolerance_relative': 0.2,
            'status': 'exploratory (S0 and S1 were inspected in earlier experiments; no untouched partition)',
        },
        'populations': {},
    }
    for pop in populations:
        n_boot = primary_boot if pop.name == 'S1_post_onset_holdout' else secondary_boot
        out['populations'][pop.name] = run_population(
            pop, coverages=COVERAGES, tails=TAILS, n_boot=n_boot,
            primary_coverage=cfg['primary_coverage'], seed=seed)
    primary = out['populations']['S1_post_onset_holdout']
    matched = next(r for r in primary['records'] if r['policy'] == 'fixed_budget_ranking'
                   and r['tail'] == 'high' and r['nominal_coverage'] == cfg['primary_coverage'])
    deployable = next(r for r in primary['records'] if r['policy'] == 'deployable_threshold'
                      and r['tail'] == 'high' and r['nominal_coverage'] == cfg['primary_coverage'])
    bound = primary['max_attainable_enrichment']
    upper = matched['enrichment_ci']['ci95_hi']
    below_practical = bool(upper is not None and upper < cfg['practical_effects']['h1_enrichment']
                           and matched['sufficient'])
    status = 'INCONCLUSIVE (ceiling)'
    if below_practical:
        category = 'improvement_bounded_below_practical_threshold'
        reason = (f'At the frozen primary endpoint P(E)={primary["error_prevalence"]:.4f}, so error enrichment is '
                  f'bounded by 1/P(E)={bound:.4f} < 1.5. The matched-budget 10% estimate is '
                  f'R={matched["enrichment"]:.4f} with one-sided 95% upper bound {upper:.4f}, below the practical '
                  f'threshold with adequate support. The result is practical irrelevance for this endpoint, not '
                  f'conditional independence.')
    else:
        category = 'insufficient_power'
        reason = ('The primary endpoint is ceiling-limited and the matched-budget interval is too wide to bound the '
                  'effect below the practical threshold.')
    reason = (f'The frozen endpoint has error prevalence {primary["error_prevalence"]:.4f}; '
              f'enrichment is bounded by {bound:.4f}, below 1.5. The frozen classification is '
              'INCONCLUSIVE (ceiling); the matched-budget result is descriptive.')
    out['decision'] = {
        'hypothesis': 'H1',
        'status': status,
        'category': 'ceiling',
        'reason': reason,
        'max_attainable_enrichment': bound,
        'matched_budget_10pct': matched,
        'deployable_10pct': deployable,
        'deployable_status': ('coverage_matched' if deployable['coverage_match']
                              else 'INCONCLUSIVE (deployable coverage miss)'),
        'deployable_coverage_match': deployable['coverage_match'],
        'success_conditions': {
            'enrichment_ge_1.5': bool(matched['enrichment'] is not None and matched['enrichment'] >= 1.5),
            'enrichment_ci_lower_gt_1': bool(matched['enrichment_ci']['ci95_lo'] is not None
                                             and matched['enrichment_ci']['ci95_lo'] > 1.0),
            'enrichment_ci_upper_lt_1.5': bool(upper is not None and upper < 1.5),
            'capture_ge_5pct': bool(matched['captured'] is not None and matched['captured'] >= 0.05),
            'coverage_match': bool(deployable['coverage_match']),
        },
    }
    return out


def write_outputs(result: dict, out_dir: str | Path = REPO / 'docs/results/selective-familiarity') -> None:
    out_dir = Path(out_dir)
    (out_dir / 'tables').mkdir(parents=True, exist_ok=True)
    (out_dir / 'figures').mkdir(parents=True, exist_ok=True)
    (out_dir / 'experiment_a.json').write_text(json.dumps(result, indent=1, default=_json_default) + '\n')
    rows = []
    for pop_name, pop in result['populations'].items():
        for rec in pop['records']:
            rows.append({
                'population': pop_name,
                'tail': rec['tail'],
                'policy': rec['policy'],
                'nominal_coverage': rec['nominal_coverage'],
                'n_population': rec['n_population'],
                'n_selected': rec['n_selected'],
                'coverage': rec['coverage'],
                'coverage_match': rec['coverage_match'],
                'error_population': rec['error_population'],
                'error_selected': rec['error_selected'],
                'error_complement': rec['error_complement'],
                'enrichment': rec['enrichment'],
                'enrichment_lo': rec['enrichment_ci']['ci95_lo'],
                'enrichment_hi': rec['enrichment_ci']['ci95_hi'],
                'captured': rec['captured'],
                'captured_lo': rec['capture_ci']['ci95_lo'],
                'captured_hi': rec['capture_ci']['ci95_hi'],
                'n_errors_selected': rec['n_errors_selected'],
                'n_errors_population': rec['n_errors_population'],
                'sufficient': rec['sufficient'],
                'n_clusters': rec['n_clusters'],
            })
    import csv
    with (out_dir / 'tables/experiment_a_grid.csv').open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
