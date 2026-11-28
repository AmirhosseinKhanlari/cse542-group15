"""Cross-fitted analysis from stored fold arrays (no retrieval reruns): tau selection, Models 0/1/2, global
control statistics, threshold-lowering control, permutation control, metrics and app-cluster bootstrap."""
import numpy as np

from . import SEED
from .combine import Combiner, extras_for, select_tau
from .lift import TAUS, hits, lift_features, lift_from_hits, permute_labels
from .metrics import (app_metrics, cluster_bootstrap, flow_metrics, matched_threshold, rate, rescue,
                      threshold_for_fpr)
from .similarity import global_max, scores_from_counts


def scores(arr, variant):
    if f'{variant}_S' in arr:
        return arr[f'{variant}_S']
    return scores_from_counts(arr[f'{variant}_max'], arr[f'{variant}_valid'], arr[f'{variant}_rows'])


def fold_features(arr, variant, tau=None):
    """Per-query S matrix, eligibility, labels; L for every tau grid value (or one tau)."""
    S = scores(arr, variant)
    lab, el = arr[f'{variant}_ref_labels'], arr[f'{variant}_eligible']
    H = hits(S, el, TAUS if tau is None else [tau])
    return S, lab, el, H


def global_stats(S, el):
    s = np.where(el[None, :], S, np.nan)
    g = global_max(S, el)
    with np.errstate(invalid='ignore'):
        at_max = (np.abs(s - g[:, None]) < 1e-12).sum(axis=1)
    ok = ~np.isnan(g)
    return {'queries': int(len(g)), 'fraction_equal_1': float((g[ok] >= 1 - 1e-12).mean()) if ok.any() else float('nan'),
            'distinct_values': int(len(np.unique(np.round(g[ok], 12)))),
            'tie_fraction': float((at_max[ok] >= 2).mean()) if ok.any() else float('nan'),
            'median_apps_at_max': float(np.median(at_max[ok])) if ok.any() else float('nan'),
            'fraction_no_valid': float((~ok).mean()),
            'quantiles': {str(p): float(np.quantile(g[ok], p)) for p in (0, .1, .5, .9, 1)} if ok.any() else {}}


class OuterFold:
    """Inner (cross-fitted) training rows and outer held-out rows of one outer fold for one variant."""

    def __init__(self, folds, o, variant, k_inner=4):
        self.o, self.variant = o, variant
        inner = [folds[f'o{o}i{i}'] for i in range(k_inner)]
        self.inner_hits, self.inner_ref, sg = [], [], []
        for arr in inner:
            S, lab, el, H = fold_features(arr, variant)
            self.inner_hits.append(H)
            self.inner_ref.append((lab, el))
            sg.append(global_max(S, el))
        cat = lambda k: np.concatenate([a[k] for a in inner])
        self.iy, self.iw, self.ip = cat('y'), cat('weight'), cat('p_rf')
        self.igroup = np.concatenate([np.full(len(a['y']), i) for i, a in enumerate(inner)])
        self.iSg = np.concatenate(sg)
        out = folds[f'o{o}']
        S, lab, el, H = fold_features(out, variant)
        self.oS, self.olab, self.oel, self.ohits = S, lab, el, H
        self.oy, self.ow, self.op, self.oapp = out['y'], out['weight'], out['p_rf'], out['app']
        self.op_w = out.get('p_rf_w')
        self.oSg = global_max(S, el)

    def inner_L(self, labels_list=None):
        out = {}
        for t in TAUS:
            t = float(t)
            parts = []
            for i, H in enumerate(self.inner_hits):
                lab, el = self.inner_ref[i] if labels_list is None else labels_list[i]
                parts.append(lift_from_hits(H[t], lab, el))
            out[t] = np.concatenate(parts)
        return out

    def fit_predict(self, labels_list=None, outer_labels=None, models=(0, 1, 2)):
        """tau on inner rows only; Models 0/1/2 fitted on inner rows; predictions on outer rows."""
        L_in = self.inner_L(labels_list)
        tau, losses = select_tau(self.ip, self.iy, self.iw, self.igroup, L_in)
        olab = self.olab if outer_labels is None else outer_labels
        L_out = lift_from_hits(self.ohits[tau], olab, self.oel)
        res = {'tau': tau, 'tau_losses': losses, 'L_out': L_out, 'L_in': L_in[tau]}
        for m in models:
            c = Combiner().fit(self.ip, extras_for(m, self.iSg, L_in[tau]), self.iy, self.iw)
            res[f'p_in{m}'] = c.predict(self.ip, extras_for(m, self.iSg, L_in[tau]))
            res[f'p{m}'] = c.predict(self.op, extras_for(m, self.oSg, L_out))
        return res


def analyze(folds, variant='capped', k_outer=5, permutations=100, bootstrap=1000, seed=SEED):
    ofs = [OuterFold(folds, o, variant) for o in range(k_outer)]
    fits = [of.fit_predict() for of in ofs]
    cat = lambda xs: np.concatenate(xs)
    y, w, app = cat([of.oy for of in ofs]), cat([of.ow for of in ofs]), cat([of.oapp for of in ofs])
    p_rf = cat([of.op for of in ofs])
    preds = {'RF': p_rf, 'M0': cat([f['p0'] for f in fits]), 'M1': cat([f['p1'] for f in fits]),
             'M2': cat([f['p2'] for f in fits])}
    if all(of.op_w is not None for of in ofs):
        preds['RF_app_weighted'] = cat([of.op_w for of in ofs])
    report = {'variant': variant, 'outer_queries': int(len(y)), 'outer_apps': int(len(np.unique(app))),
              'tau': [f['tau'] for f in fits],
              'tau_losses': [{str(k): v for k, v in f['tau_losses'].items()} for f in fits]}
    report['flow'] = {k: flow_metrics(y, p, w) for k, p in preds.items()}
    report['app'] = {k: app_metrics(y, p > 0.5, app) for k, p in preds.items()}
    # Lift / support diagnostics on outer rows.
    Ls = cat([f['L_out'] for f in fits])
    report['lift'] = {'fraction_zero': float((Ls == 0).mean()), 'quantiles': {str(q): float(np.quantile(Ls, q)) for q in (0, .1, .5, .9, 1)},
                      'mean_by_class': {'adware': float(np.average(Ls[y == 1], weights=w[y == 1])), 'benign': float(np.average(Ls[y == 0], weights=w[y == 0]))}}
    supp = []
    for of, f in zip(ofs, fits):
        lf = lift_features(of.oS, of.olab, of.oel, f['tau'])
        supp.append({'outer': of.o, 'tau': f['tau'], 'n_A': lf['n_A'], 'n_B': lf['n_B'],
                     'k_A_mean': float(lf['k_A'].mean()), 'k_B_mean': float(lf['k_B'].mean()),
                     'no_support_fraction': float(((lf['k_A'] + lf['k_B']) == 0).mean())})
    report['support'] = supp
    report['global'] = [dict(outer=of.o, **global_stats(of.oS, of.oel)) for of in ofs]
    # Threshold-lowering control (thresholds from inner rows only) and recall at matched FPR.
    resc, fprm = [], {k: [] for k in ('RF', 'M0', 'M1', 'M2')}
    for of, f in zip(ofs, fits):
        t, lfp, tfp = matched_threshold(of.iy, of.iw, of.ip, f['p_in2'])
        r = rescue(of.oy, of.ow, of.oapp, of.op, f['p2'], t)
        r.update(outer=of.o, t_matched=t, inner_lift_fp_rate=lfp, inner_threshold_fp_rate=tfp)
        resc.append(r)
        target = rate(of.iy, of.ip > 0.5, of.iw, 0)
        for k, pin, pout in (('RF', of.ip, of.op), ('M0', f['p_in0'], f['p0']), ('M1', f['p_in1'], f['p1']), ('M2', f['p_in2'], f['p2'])):
            thr = threshold_for_fpr(of.iy, pin, of.iw, target)
            fprm[k].append(np.asarray(pout > thr))
    report['rescue_by_fold'] = resc
    tot = {}
    for name in ('lift', 'threshold'):
        tp = sum(r[name]['recovered_tp'] for r in resc)
        fp = sum(r[name]['extra_fp'] for r in resc)
        apps = {}
        for r in resc:
            apps.update(r[name]['per_app_recovered_tp'])
        vals = sorted(apps.values(), reverse=True)
        P = float((w * (y == 1)).sum())
        tot[name] = {'recovered_tp': tp, 'extra_fp': fp, 'tp_per_fp': tp / fp if fp else float('nan'),
                     'recall_gain': tp / P, 'apps_with_recovered_tp': len(apps),
                     'top_app_share': vals[0] / sum(vals) if vals else float('nan'),
                     'top3_app_share': sum(vals[:3]) / sum(vals) if vals else float('nan')}
    report['rescue'] = tot
    flags = {k: np.concatenate(v) for k, v in fprm.items()}
    report['recall_at_matched_fpr'] = {k: {'recall': rate(y, f_, w, 1), 'fpr': rate(y, f_, w, 0)} for k, f_ in flags.items()}

    # App-cluster bootstrap of the deltas.
    def stat(idx):
        out = {}
        m = {k: flow_metrics(y[idx], p[idx], w[idx]) for k, p in preds.items()}
        for a, b in (('M2', 'M0'), ('M1', 'M0'), ('M2', 'M1'), ('M0', 'RF')) + ((('RF_app_weighted', 'RF'),) if 'RF_app_weighted' in preds else ()):
            for key in ('pr_auc', 'log_loss', 'brier', 'recall_at_precision_0.80'):
                out[f'{a}-{b}:{key}'] = m[a][key] - m[b][key]
        for k in preds:
            out[f'{k}:pr_auc'] = m[k]['pr_auc']
            out[f'{k}:log_loss'] = m[k]['log_loss']
        return out
    report['observed_deltas'] = stat(np.arange(len(y)))
    report['bootstrap_ci95'] = cluster_bootstrap(app, y, stat, reps=bootstrap, seed=seed)

    # Permutation control: shuffle eligible reference-app labels, recompute L / tau / Model 2.
    if permutations:
        obs = report['observed_deltas']
        null = []
        for p in range(permutations):
            rng = np.random.default_rng([seed, p])
            p2 = []
            for of in ofs:
                lab_in = [(permute_labels(lab, el, rng), el) for lab, el in of.inner_ref]
                olab = permute_labels(of.olab, of.oel, rng)
                p2.append(of.fit_predict(lab_in, olab, models=(2,))['p2'])
            p2 = np.concatenate(p2)
            m2, m0 = flow_metrics(y, p2, w), report['flow']['M0']
            null.append({'d_log_loss': m2['log_loss'] - m0['log_loss'], 'd_pr_auc': m2['pr_auc'] - m0['pr_auc']})
        d_ll = np.array([n['d_log_loss'] for n in null])
        d_ap = np.array([n['d_pr_auc'] for n in null])
        o_ll, o_ap = obs['M2-M0:log_loss'], obs['M2-M0:pr_auc']
        report['permutation'] = {
            'permutations': permutations,
            'observed': {'d_log_loss': o_ll, 'd_pr_auc': o_ap},
            'null_quantiles_d_log_loss': {str(q): float(np.quantile(d_ll, q)) for q in (0, .05, .5, .95, 1)},
            'null_quantiles_d_pr_auc': {str(q): float(np.quantile(d_ap, q)) for q in (0, .05, .5, .95, 1)},
            # Improvement = lower log-loss / higher PR-AUC.
            'p_log_loss': float((1 + (d_ll <= o_ll).sum()) / (permutations + 1)),
            'p_pr_auc': float((1 + (d_ap >= o_ap).sum()) / (permutations + 1)),
        }
    return report
