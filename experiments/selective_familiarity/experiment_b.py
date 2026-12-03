"""Experiment B: conditional error prediction beyond RF uncertainty.

The experiment fits capacity-matched L2 logistic models on CAL and evaluates them on the frozen STREAM endpoint.  It
reports (i) matched-budget selection by familiarity, uncertainty and the combined model, (ii) held-out AUROC,
log-loss, Brier and calibration, (iii) conditional enrichment within uncertainty strata, (iv) a coarsened CMI
estimate with its permutation diagnostic, and (v) the errors caught by familiarity but missed by uncertainty.

No coefficient, knot, threshold or hyperparameter is fitted on STREAM labels.  The STREAM labels are used only for
evaluation; the uncertainty score and familiarity score are available at prediction time.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np

from experiments.selective_familiarity import data, experiment_a as A, metrics
from experiments.selective_familiarity.models import ErrorModel

REPO = Path(__file__).resolve().parents[2]
KINDS = ('U10', 'U5', 'linear', 'S10', 'US5+5')
SELECTION_COVERAGES = (0.01, 0.02, 0.05, 0.10, 0.25)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(type(value))


def fit_population_models(pop: A.Population, *, C: float = 1.0, max_iter: int = 2000) -> dict:
    """Fit each model kind on each fold's CAL and predict that fold's STREAM rows."""
    out = {kind: {'pred': np.full(pop.n, np.nan), 'models': [], 'diagnostics': []} for kind in KINDS}
    for seg in pop.segments:
        ds = seg.ds
        cal_u = np.asarray(ds.cal_uncertainty, dtype=float)
        cal_s = np.log1p(np.asarray(ds.cal_d1, dtype=float))
        cal_y = np.asarray(ds.cal_error, dtype=bool)
        sl = pop.segment_slice(seg)
        stream_u = pop.u[sl]
        stream_s = np.log1p(pop.d1[sl])
        for kind in KINDS:
            model = ErrorModel(kind, C=C, max_iter=max_iter).fit(cal_u, cal_s, cal_y)
            pred = model.predict_proba(stream_u, stream_s)
            out[kind]['pred'][sl] = pred
            out[kind]['models'].append(model)
            out[kind]['diagnostics'].append(model.diagnostics())
    for kind in KINDS:
        if not np.isfinite(out[kind]['pred']).all():
            raise RuntimeError(f'{kind}: some STREAM rows were not predicted')
    return out


def model_metrics(error: np.ndarray, pred: np.ndarray) -> dict:
    return {
        'auroc': metrics.roc_auc(error, pred),
        'auprc': metrics.average_precision(error, pred),
        'log_loss': metrics.log_loss(error, pred),
        'brier': metrics.brier(error, pred),
        'calibration': metrics.calibration(error, pred, bins=10),
    }


def raw_score_metrics(pop: A.Population) -> dict:
    out = {}
    for name, score, probability in (
        ('raw_U', pop.u, True),
        ('raw_S', pop.d1, False),
    ):
        rec = {'auroc': metrics.roc_auc(pop.error, score),
               'auprc': metrics.average_precision(pop.error, score)}
        if probability:
            rec.update({'log_loss': metrics.log_loss(pop.error, score),
                        'brier': metrics.brier(pop.error, score),
                        'calibration': metrics.calibration(pop.error, score, bins=10)})
        out[name] = rec
    return out


def matched_selection(pop: A.Population, score: np.ndarray, coverage: float, seed: int) -> np.ndarray:
    selected = np.zeros(pop.n, dtype=bool)
    for seg in pop.segments:
        sl = pop.segment_slice(seg)
        selected[sl] = metrics.select_fraction(score[sl], pop.uid[sl], coverage, 'high', seed)
    return selected


def selection_row(pop: A.Population, selected: np.ndarray, *, method: str, coverage: float,
                  n_boot: int, seed: int) -> dict:
    stats = metrics.selection_stats(pop.error, selected, min_selected=50, min_errors=10)
    row = {'method': method, 'nominal_coverage': coverage, **stats.as_dict()}
    row['enrichment_ci'] = metrics.bootstrap_enrichment(pop.error, selected, pop.clusters, n_boot, seed)
    row['capture_ci'] = metrics.bootstrap_capture(pop.error, selected, pop.clusters, n_boot, seed)
    return row


def selection_curve(pop: A.Population, models: dict, *, n_boot: int, seed: int) -> list[dict]:
    scores = {
        'random': A.random_score(pop, seed),
        'S': pop.d1,
        'U': pop.u,
        'U+S': models['US5+5']['pred'],
    }
    rows = []
    for method, score in scores.items():
        for coverage in SELECTION_COVERAGES:
            selected = matched_selection(pop, score, coverage, seed)
            rows.append(selection_row(pop, selected, method=method, coverage=coverage, n_boot=n_boot, seed=seed))
    return rows


def delta_models(pop: A.Population, models: dict, *, n_boot: int, seed: int) -> dict:
    pred_u = models['U10']['pred']
    pred_us = models['US5+5']['pred']
    auroc = metrics.bootstrap_metric_delta(pop.error, pred_us, pred_u, pop.clusters, metrics.roc_auc,
                                           n_boot, seed)
    # Positive values mean the combined model is better: loss(U) - loss(U+S), Brier(U) - Brier(U+S).
    logloss = metrics.bootstrap_metric_delta(pop.error, pred_u, pred_us, pop.clusters, metrics.log_loss,
                                             n_boot, seed)
    brier = metrics.bootstrap_metric_delta(pop.error, pred_u, pred_us, pop.clusters, metrics.brier,
                                           n_boot, seed)
    pvals = [auroc['p_one_sided'], logloss['p_one_sided'], brier['p_one_sided']]
    adjusted = metrics.holm(pvals)
    for name, rec, adj in zip(('auroc', 'log_loss', 'brier'), (auroc, logloss, brier), adjusted):
        rec['holm_p'] = adj
        rec['metric'] = name
    return {'delta_auroc': auroc, 'delta_log_loss_improvement': logloss,
            'delta_brier_improvement': brier}


def _quantile_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    edges = np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1))
    return np.unique(edges)


def _bin_indices(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    if len(edges) <= 2:
        return np.zeros(len(values), dtype=np.int16)
    return np.searchsorted(edges[1:-1], np.asarray(values, dtype=float), side='right').astype(np.int16)


def conditional_enrichment(pop: A.Population, *, cal_u: np.ndarray, cal_s: np.ndarray,
                           coverages: Sequence[float] = (0.10,), n_boot: int = 500, seed: int = 20261203) -> dict:
    """Within-uncertainty-bin and high-confidence-stratum selection by familiarity."""
    u_edges = _quantile_edges(cal_u, 10)
    u_bin = _bin_indices(pop.u, u_edges)
    bins = []
    for b in np.unique(u_bin):
        m = u_bin == b
        if not m.any():
            continue
        for coverage in coverages:
            selected = np.zeros(pop.n, dtype=bool)
            selected[m] = metrics.select_fraction(pop.d1[m], pop.uid[m], coverage, 'high', seed)
            stats = metrics.selection_stats(pop.error[m], selected[m], min_selected=50, min_errors=10)
            rec = {'u_bin': int(b), 'nominal_coverage': coverage, **stats.as_dict(),
                   'u_low': float(u_edges[b]) if b < len(u_edges) - 1 else None,
                   'u_high': float(u_edges[b + 1]) if b + 1 < len(u_edges) else None}
            rec['enrichment_ci'] = metrics.bootstrap_enrichment(pop.error[m], selected[m], pop.clusters[m],
                                                                n_boot, seed)
            bins.append(rec)
    strata = []
    for threshold in (0.2, 0.1):
        m = pop.u <= threshold
        for coverage in coverages:
            selected = np.zeros(pop.n, dtype=bool)
            if m.any():
                selected[m] = metrics.select_fraction(pop.d1[m], pop.uid[m], coverage, 'high', seed)
            stats = metrics.selection_stats(pop.error[m], selected[m], min_selected=50, min_errors=10)
            rec = {'u_threshold': threshold, 'nominal_coverage': coverage, **stats.as_dict()}
            rec['enrichment_ci'] = metrics.bootstrap_enrichment(pop.error[m], selected[m], pop.clusters[m],
                                                                n_boot, seed) if m.any() else None
            # Error rate by familiarity quintile within the stratum, for the monotonicity check.
            if m.any():
                s_edges = _quantile_edges(cal_s, 5)
                s_bin = _bin_indices(np.log1p(pop.d1[m]), s_edges)
                rec['s_quintiles'] = [
                    {'bin': int(b), 'n': int((s_bin == b).sum()),
                     'error_rate': float(pop.error[m][s_bin == b].mean()) if (s_bin == b).any() else None}
                    for b in np.unique(s_bin)
                ]
            strata.append(rec)
    return {'u_edges': u_edges.tolist(), 'u_bin_counts': np.bincount(u_bin).tolist(),
            'bins': bins, 'strata': strata}


def cmi(pop: A.Population, *, cal_u: np.ndarray, cal_s: np.ndarray, n_perm: int = 200,
        seed: int = 20261203) -> dict:
    u_edges = _quantile_edges(cal_u, 10)
    s_edges = _quantile_edges(cal_s, 5)
    u_bin = _bin_indices(pop.u, u_edges)
    s_bin = _bin_indices(np.log1p(pop.d1), s_edges)
    estimate = metrics.stratified_mi(pop.error, s_bin, u_bin, min_rows=200, min_errors=20)
    pvalue = metrics.permutation_cmi_pvalue(pop.error, s_bin, u_bin, estimate['cmi_nats'],
                                           n_perm=n_perm, seed=seed, min_rows=200, min_errors=20)
    return {
        'estimate': estimate,
        'permutation_pvalue': pvalue,
        'permutation_null': 'E independent of S_bin given U_bin (coarsened; descriptive only)',
        'u_edges': u_edges.tolist(), 's_edges': s_edges.tolist(),
        'u_bin_counts': np.bincount(u_bin, minlength=len(u_edges) - 1).tolist(),
        's_bin_counts': np.bincount(s_bin, minlength=len(s_edges) - 1).tolist(),
        'n_bins_u': int(len(u_edges) - 1), 'n_bins_s': int(len(s_edges) - 1),
    }


def _stratified_cv_indices(y: np.ndarray, folds: int, seed: int) -> list[np.ndarray]:
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y.astype(np.int8)))


def cal_cross_fit(pop: A.Population, *, folds: int = 5, seed: int = 20261203) -> dict:
    """In-distribution cross-fitted diagnostics on CAL, separate from the STREAM decision."""
    preds = {kind: np.full(0, np.nan) for kind in KINDS}
    ys, u_all, s_all, clusters = [], [], [], []
    for seg in pop.segments:
        ds = seg.ds
        cal_u = np.asarray(ds.cal_uncertainty, dtype=float)
        cal_s = np.log1p(np.asarray(ds.cal_d1, dtype=float))
        cal_y = np.asarray(ds.cal_error, dtype=bool)
        local = {kind: np.full(len(cal_y), np.nan) for kind in KINDS}
        for train, test in _stratified_cv_indices(cal_y, folds, seed + seg.index):
            for kind in KINDS:
                model = ErrorModel(kind).fit(cal_u[train], cal_s[train], cal_y[train])
                local[kind][test] = model.predict_proba(cal_u[test], cal_s[test])
        for kind in KINDS:
            preds[kind] = np.concatenate([preds[kind], local[kind]])
        ys.append(cal_y)
        u_all.append(cal_u)
        s_all.append(cal_s)
        clusters.append(seg.index * 1000 + np.asarray(ds.cal_app, dtype=np.int64))
    error = np.concatenate(ys)
    out = {kind: model_metrics(error, preds[kind]) for kind in KINDS}
    delta = {
        'delta_auroc': metrics.roc_auc(error, preds['US5+5']) - metrics.roc_auc(error, preds['U10']),
        'delta_log_loss_improvement': metrics.log_loss(error, preds['U10']) - metrics.log_loss(error,
                                                                                                 preds['US5+5']),
        'delta_brier_improvement': metrics.brier(error, preds['U10']) - metrics.brier(error, preds['US5+5']),
    }
    return {'models': out, 'delta': delta, 'n': int(len(error)), 'folds': folds,
            'note': 'in-distribution cross-fitted diagnostic; not the STREAM primary endpoint'}


def error_overlap(pop: A.Population, models: dict, *, coverage: float = 0.10, seed: int = 20261203) -> dict:
    sel_s = matched_selection(pop, pop.d1, coverage, seed)
    sel_u = matched_selection(pop, pop.u, coverage, seed)
    sel_us = matched_selection(pop, models['US5+5']['pred'], coverage, seed)
    err_s, err_u = sel_s & pop.error, sel_u & pop.error
    s_only = err_s & ~err_u
    u_only = err_u & ~err_s
    union = err_s | err_u
    inter = err_s & err_u
    out = {
        'coverage': coverage,
        'selected_s': int(sel_s.sum()), 'selected_u': int(sel_u.sum()), 'selected_us': int(sel_us.sum()),
        'errors_s': int(err_s.sum()), 'errors_u': int(err_u.sum()),
        'errors_us': int((sel_us & pop.error).sum()),
        'errors_intersection': int(inter.sum()), 'errors_union': int(union.sum()),
        's_only_errors': int(s_only.sum()), 'u_only_errors': int(u_only.sum()),
        'jaccard_selected': float((sel_s & sel_u).sum() / max(1, (sel_s | sel_u).sum())),
        'jaccard_errors': float(inter.sum() / max(1, union.sum())),
        'share_s_errors_unique_to_s': float(s_only.sum() / max(1, err_s.sum())),
        'share_all_errors_unique_to_s': float(s_only.sum() / max(1, pop.error.sum())),
        's_only_u': metrics.quantile_summary(pop.u[s_only]),
        's_only_d1': metrics.quantile_summary(pop.d1[s_only]),
        'both_u': metrics.quantile_summary(pop.u[inter]),
        'both_d1': metrics.quantile_summary(pop.d1[inter]),
        's_only_apps': metrics.composition(pop.arrays['app'], s_only) if s_only.any() else None,
        's_only_classes': metrics.composition(pop.arrays['y'], s_only) if s_only.any() else None,
    }
    return out


def diagnostics(pop: A.Population, models: dict, *, cal_u: np.ndarray, cal_s: np.ndarray,
                delta: dict) -> dict:
    u_model = models['U10']['models']
    s_model = models['US5+5']['models']
    converged = all(d['converged'] for kind in KINDS for d in models[kind]['diagnostics'])
    return {
        'all_models_converged': bool(converged),
        'n_iter_max': int(max(d['n_iter'] for kind in KINDS for d in models[kind]['diagnostics'])),
        'cal_u_quantiles': metrics.quantile_summary(cal_u),
        'stream_u_quantiles': metrics.quantile_summary(pop.u),
        'cal_s_quantiles': metrics.quantile_summary(cal_s),
        'stream_s_quantiles': metrics.quantile_summary(np.log1p(pop.d1)),
        'ks_u': metrics.ks_statistic(cal_u, pop.u),
        'ks_s': metrics.ks_statistic(cal_s, np.log1p(pop.d1)),
        'us_calibration': metrics.calibration(pop.error, models['US5+5']['pred'], bins=10),
        'u10_calibration': metrics.calibration(pop.error, models['U10']['pred'], bins=10),
        'delta_auroc_point': delta['delta_auroc']['point'],
        'us_worse_than_u': bool(delta['delta_auroc']['point'] is not None
                                and delta['delta_auroc']['point'] < -0.01),
        'coefficient_norms': {kind: [float(np.linalg.norm(m.model.coef_)) for m in models[kind]['models']]
                              for kind in KINDS},
        'n_models': {kind: len(models[kind]['models']) for kind in KINDS},
        'note': 'calibration is evaluated on STREAM labels and is diagnostic only; it never tunes a model.',
    }


def decide(delta: dict, conditional: dict, diagnostics_rec: dict, practical: dict) -> dict:
    """Apply the frozen H2 success rule and the negative-result categories."""
    da = delta['delta_auroc']
    dl = delta['delta_log_loss_improvement']
    db = delta['delta_brier_improvement']
    cond = next((r for r in conditional['strata'] if r['u_threshold'] == 0.2
                 and r['nominal_coverage'] == 0.10), None)
    auroc_ok = bool(da['point'] is not None and da['point'] >= practical['h2_auroc_delta']
                    and da['ci95_lo'] is not None and da['ci95_lo'] > 0)
    loss_ok = bool((dl['point'] is not None and dl['point'] >= practical['h2_logloss_delta']
                    and dl['ci95_lo'] is not None and dl['ci95_lo'] > 0
                    and dl.get('holm_p') is not None and dl['holm_p'] < 0.05) or
                   (db['point'] is not None and db['point'] >= practical['h2_brier_delta']
                    and db['ci95_lo'] is not None and db['ci95_lo'] > 0
                    and db.get('holm_p') is not None and db['holm_p'] < 0.05))
    cond_ok = bool(cond is not None and cond['enrichment'] is not None
                   and cond['enrichment'] >= practical['h2_conditional_enrichment']
                   and cond['enrichment_ci'] is not None
                   and cond['enrichment_ci'].get('ci95_lo') is not None
                   and cond['enrichment_ci']['ci95_lo'] > 1.0)
    if not diagnostics_rec['all_models_converged']:
        category, status = 'model_failure', 'INCONCLUSIVE (model failure)'
    elif auroc_ok and loss_ok and cond_ok:
        category, status = 'incremental_value_demonstrated', 'PASS'
    else:
        # Is there evidence that the effect is below every practical threshold?
        upper_auroc = da['ci95_hi']
        upper_loss = dl['ci95_hi']
        upper_brier = db['ci95_hi']
        upper_cond = cond['enrichment_ci'].get('ci95_hi') if cond and cond.get('enrichment_ci') else None
        bounded = bool(upper_auroc is not None and upper_auroc < practical['h2_auroc_delta']
                       and upper_loss is not None and upper_loss < practical['h2_logloss_delta']
                       and upper_brier is not None and upper_brier < practical['h2_brier_delta']
                       and upper_cond is not None and upper_cond < practical['h2_conditional_enrichment']
                       and da['n_boot'] >= 200)
        if bounded:
            category, status = 'improvement_below_practical_threshold', 'NO-GO'
        else:
            category, status = 'insufficient_power', 'INCONCLUSIVE'
    if cond is not None and cond['error_population'] and 1 / cond['error_population'] < practical['h2_conditional_enrichment']:
        category, status = 'ceiling', 'INCONCLUSIVE (ceiling)'
    return {
        'hypothesis': 'H2', 'status': status, 'category': category,
        'success_conditions': {
            'delta_auroc_ge_threshold_and_ci_lower_gt_0': auroc_ok,
            'log_loss_or_brier_improvement': loss_ok,
            'conditional_enrichment_u_le_0.2': cond_ok,
        },
        'delta_auroc': da, 'delta_log_loss_improvement': dl, 'delta_brier_improvement': db,
        'conditional_stratum_u_le_0.2': cond,
        'practical_thresholds': practical,
        'note': ('Failure to demonstrate incremental value is not evidence of conditional independence; see the '
                 'mathematical note, section 2.'),
    }


def run_population(pop: A.Population, *, seed: int, n_boot: int, n_cmi_perm: int,
                   cross_fit: dict | None = None) -> dict:
    models = fit_population_models(pop)
    cal_u = np.concatenate([np.asarray(seg.ds.cal_uncertainty, dtype=float) for seg in pop.segments])
    cal_s = np.concatenate([np.log1p(np.asarray(seg.ds.cal_d1, dtype=float)) for seg in pop.segments])
    model_rows = {kind: model_metrics(pop.error, models[kind]['pred']) for kind in KINDS}
    model_rows.update(raw_score_metrics(pop))
    delta = delta_models(pop, models, n_boot=n_boot, seed=seed)
    conditional = conditional_enrichment(pop, cal_u=cal_u, cal_s=cal_s, n_boot=min(n_boot, 500), seed=seed)
    cmi_rec = cmi(pop, cal_u=cal_u, cal_s=cal_s, n_perm=n_cmi_perm, seed=seed)
    diag = diagnostics(pop, models, cal_u=cal_u, cal_s=cal_s, delta=delta)
    curve = selection_curve(pop, models, n_boot=min(n_boot, 500), seed=seed)
    cross = cross_fit if cross_fit is not None else cal_cross_fit(pop, seed=seed)
    overlap = error_overlap(pop, models, coverage=0.10, seed=seed)
    practical = data.load_config()['practical_effects']
    decision = decide(delta, conditional, diag, practical)
    return {
        'population': pop.name, 'description': pop.description, 'n': pop.n,
        'error_prevalence': float(pop.error.mean()), 'n_clusters': int(len(np.unique(pop.clusters))),
        'models': model_rows, 'delta': delta, 'conditional': conditional, 'cmi': cmi_rec,
        'diagnostics': diag, 'selection_curve': curve, 'cal_cross_fit': cross, 'error_overlap': overlap,
        'decision': decision, 'model_diagnostics': {kind: models[kind]['diagnostics'] for kind in KINDS},
    }


def run(root: str | Path, *, seed: int = 20261203, primary_boot: int = 2000, secondary_boot: int = 500,
        n_cmi_perm: int = 200) -> dict:
    root = Path(root)
    cfg = data.load_config()
    names = ['S1f0', 'S1f1', 'S1f2', 'S1f3', 'S1f4']
    datasets = [data.prepare(n, cfg['datasets'][n], root, threads=2, train_model=False) for n in names]
    s0 = data.prepare('S0', cfg['datasets']['S0'], root, threads=2, train_model=False)
    specs = [
        ('S1_post_onset_holdout', 'S1 folds 0-4, post-onset, app-disjoint holdout', datasets,
         'post_onset_holdout', 'app'),
        ('S1_post_onset_all_apps', 'S1 folds 0-4, post-onset, all evaluation apps', datasets,
         'post_onset_all_apps', 'fold_app'),
        ('S1_pre_onset', 'S1 folds 0-4, pre-onset, all evaluation apps', datasets, 'pre_onset', 'fold_app'),
        ('S0_all_days', 'S0 all evaluation days', [s0], 'all_eval', 'block'),
    ]
    out = {
        'meta': {
            'experiment': 'B', 'seed': seed,
            'bootstrap_p_note': ('Bootstrap sign fractions and Holm transformations are descriptive diagnostics, '
                                 'not calibrated null p-values or confirmatory inference.'),
            'secondary_decision_note': ('Secondary population decisions are exploratory; the registered H2 decision '
                                        'is defined only for the primary population.'),
            'preregistration_sha256': hashlib.sha256(
                (REPO / 'docs/research/selective-familiarity/preregistration.md').read_bytes()).hexdigest(),
            'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO).decode().strip(),
            'primary_population': 'S1_post_onset_holdout',
            'model_kinds': list(KINDS),
            'selection_coverages': list(SELECTION_COVERAGES),
            'bootstrap_primary': primary_boot, 'bootstrap_secondary': secondary_boot,
            'cmi_permutations': n_cmi_perm,
            'status': 'exploratory (no untouched partition); models fitted on CAL only',
        },
        'populations': {},
    }
    cross_s0 = None
    cross_s1 = None
    for name, description, dss, mask, cluster in specs:
        pop = A.build_population(name, description, dss, mask, cluster)
        n_boot = primary_boot if name == 'S1_post_onset_holdout' else secondary_boot
        cross = None
        if name == 'S0_all_days':
            if cross_s0 is None:
                cross_s0 = cal_cross_fit(pop, seed=seed)
            cross = cross_s0
        else:
            if cross_s1 is None:
                cross_s1 = cal_cross_fit(pop, seed=seed)
            cross = cross_s1
        out['populations'][name] = run_population(pop, seed=seed, n_boot=n_boot, n_cmi_perm=n_cmi_perm,
                                                  cross_fit=cross)
    out['decision'] = out['populations']['S1_post_onset_holdout']['decision']
    return out


def write_outputs(result: dict, out_dir: str | Path = REPO / 'docs/results/selective-familiarity') -> None:
    out_dir = Path(out_dir)
    (out_dir / 'tables').mkdir(parents=True, exist_ok=True)
    (out_dir / 'experiment_b.json').write_text(json.dumps(result, indent=1, default=_json_default) + '\n')
    model_rows, selection_rows, conditional_rows = [], [], []
    for pop_name, pop in result['populations'].items():
        for kind, rec in pop['models'].items():
            model_rows.append({
                'population': pop_name, 'model': kind, 'auroc': rec.get('auroc'),
                'auprc': rec.get('auprc'), 'log_loss': rec.get('log_loss'), 'brier': rec.get('brier'),
                'calibration_intercept': (rec.get('calibration') or {}).get('intercept'),
                'calibration_slope': (rec.get('calibration') or {}).get('slope'),
                'ece': (rec.get('calibration') or {}).get('ece'),
            })
        for rec in pop['selection_curve']:
            selection_rows.append({
                'population': pop_name, 'method': rec['method'], 'nominal_coverage': rec['nominal_coverage'],
                'n_selected': rec['n_selected'], 'coverage': rec['coverage'],
                'error_selected': rec['error_selected'], 'enrichment': rec['enrichment'],
                'enrichment_lo': rec['enrichment_ci'].get('ci95_lo'),
                'enrichment_hi': rec['enrichment_ci'].get('ci95_hi'),
                'captured': rec['captured'], 'captured_lo': rec['capture_ci'].get('ci95_lo'),
                'captured_hi': rec['capture_ci'].get('ci95_hi'), 'sufficient': rec['sufficient'],
            })
        for rec in pop['conditional']['bins']:
            conditional_rows.append({
                'population': pop_name, 'kind': 'u_bin', 'u_bin': rec['u_bin'], 'u_threshold': None,
                'coverage': rec['nominal_coverage'], 'n_selected': rec['n_selected'],
                'coverage_realized': rec['coverage'],
                'error_selected': rec['error_selected'], 'enrichment': rec['enrichment'],
                'enrichment_lo': rec['enrichment_ci'].get('ci95_lo'),
                'enrichment_hi': rec['enrichment_ci'].get('ci95_hi'), 'sufficient': rec['sufficient'],
            })
        for rec in pop['conditional']['strata']:
            conditional_rows.append({
                'population': pop_name, 'kind': 'stratum', 'u_bin': None, 'u_threshold': rec['u_threshold'],
                'coverage': rec['nominal_coverage'], 'n_selected': rec['n_selected'],
                'coverage_realized': rec['coverage'],
                'error_selected': rec['error_selected'], 'enrichment': rec['enrichment'],
                'enrichment_lo': (rec.get('enrichment_ci') or {}).get('ci95_lo'),
                'enrichment_hi': (rec.get('enrichment_ci') or {}).get('ci95_hi'), 'sufficient': rec['sufficient'],
            })
    for rows, name in ((model_rows, 'experiment_b_models.csv'),
                       (selection_rows, 'experiment_b_selection.csv'),
                       (conditional_rows, 'experiment_b_conditional.csv')):
        if not rows:
            continue
        with (out_dir / 'tables' / name).open('w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
