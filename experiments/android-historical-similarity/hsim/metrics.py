"""Design-weighted flow metrics, app-level metrics, app-cluster bootstrap and the threshold-lowering control
(P12, P15). Every score is a probability; decisions are `score > threshold` (the baseline rule is P > 0.5)."""
import numpy as np
from sklearn.metrics import average_precision_score, log_loss


def _curve(y, s, w):
    """Weighted TP/FP for the rule s > t at every distinct t (descending), plus the totals."""
    order = np.argsort(-s, kind='stable')
    s, y, w = s[order], y[order], w[order]
    tp = np.cumsum(w * (y == 1))
    fp = np.cumsum(w * (y == 0))
    last = np.r_[s[1:] != s[:-1], True]       # end of each tie block: the rule s >= s_block
    return s[last], tp[last], fp[last], tp[-1], fp[-1]


def recall_at_precision(y, s, w, target):
    vals, tp, fp, P, _ = _curve(y, s, w)
    prec = tp / np.maximum(tp + fp, 1e-300)
    ok = prec >= target
    return float(tp[ok].max() / P) if ok.any() else 0.0


def threshold_for_fpr(y, s, w, target):
    """Smallest t among the distinct scores (rule s > t; +inf flags nothing) whose weighted FPR <= target.
    FP(s > t) is nonincreasing in t, so this is the most permissive admissible threshold."""
    vals = np.unique(s)
    neg = w * (y == 0)
    N = neg.sum()
    fp_gt = N - np.cumsum(np.bincount(np.searchsorted(vals, s), weights=neg, minlength=len(vals)))
    ok = np.flatnonzero(fp_gt / N <= target + 1e-15)
    return float(vals[ok[0]]) if len(ok) else float('inf')


def rate(y, flag, w, cls):
    m = y == cls
    return float((w * (flag & m)).sum() / (w * m).sum())


def flow_metrics(y, p, w, decision=0.5):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    flag = p > decision
    tp = (w * (flag & (y == 1))).sum()
    fp = (w * (flag & (y == 0))).sum()
    return {
        'pr_auc': float(average_precision_score(y, p, sample_weight=w)),
        'log_loss': float(log_loss(y, p, sample_weight=w, labels=[0, 1])),
        'brier': float(np.average((p - y) ** 2, weights=w)),
        'recall_at_precision_0.80': recall_at_precision(y, p, w, 0.80),
        'recall@0.5': rate(y, flag, w, 1),
        'precision@0.5': float(tp / (tp + fp)) if tp + fp > 0 else 0.0,
        'fpr@0.5': rate(y, flag, w, 0),
    }


def app_metrics(y, flag, app):
    """Macro adware-app recall, adware-app detection rate (recall >= 0.5), mean benign-app FPR."""
    rec, fpr = [], []
    for a in np.unique(app):
        m = app == a
        (rec if y[m][0] == 1 else fpr).append(flag[m].mean())
    rec = np.asarray(rec)
    return {'macro_app_recall': float(rec.mean()) if len(rec) else float('nan'),
            'app_detection_rate': float((rec >= 0.5).mean()) if len(rec) else float('nan'),
            'mean_benign_app_fpr': float(np.mean(fpr)) if fpr else float('nan'),
            'adware_apps': int(len(rec)), 'benign_apps': int(len(fpr))}


def cluster_bootstrap(app, y, stat, reps=1000, seed=0):
    """Percentile 95% CIs of `stat(rows) -> dict` under resampling held-out apps with replacement within
    class (each draw keeps every row of the drawn app; design weights are kept)."""
    rng = np.random.default_rng(seed)
    apps = np.unique(app)
    rows = {a: np.flatnonzero(app == a) for a in apps}
    cls = {a: int(y[rows[a][0]]) for a in apps}
    by_cls = {c: np.array([a for a in apps if cls[a] == c]) for c in (0, 1)}
    draws = []
    for _ in range(reps):
        pick = np.concatenate([rng.choice(by_cls[c], len(by_cls[c]), replace=True) for c in (0, 1) if len(by_cls[c])])
        idx = np.concatenate([rows[a] for a in pick])
        draws.append(stat(idx))
    keys = draws[0].keys()
    return {k: [float(np.percentile([d[k] for d in draws], 2.5)), float(np.percentile([d[k] for d in draws], 97.5))]
            for k in keys}


def rescue(y, w, app, p_rf, p_m2, t_matched, base=0.5):
    """RF-benign flows (P_RF <= base) flagged by the lift rescue (p_M2 > 0.5) and by threshold lowering
    (P_RF > t_matched). Reports weighted TPs recovered, extra FPs, recovered-FN per FP, total recall and
    the per-app distribution of recovered FNs."""
    benign_rf = p_rf <= base
    out = {}
    P = (w * (y == 1)).sum()
    base_tp = (w * ((p_rf > base) & (y == 1))).sum()
    for name, flag in (('lift', benign_rf & (p_m2 > 0.5)), ('threshold', benign_rf & (p_rf > t_matched))):
        tp = (w * (flag & (y == 1))).sum()
        fp = (w * (flag & (y == 0))).sum()
        per_app = {}
        for a in np.unique(app[flag & (y == 1)]):
            per_app[int(a)] = float((w * (flag & (y == 1) & (app == a))).sum())
        vals = sorted(per_app.values(), reverse=True)
        out[name] = {'recovered_tp': float(tp), 'extra_fp': float(fp),
                     'tp_per_fp': float(tp / fp) if fp > 0 else (float('inf') if tp > 0 else float('nan')),
                     'recall_total': float((base_tp + tp) / P), 'recovered_flags_unweighted': int(flag.sum()),
                     'apps_with_recovered_tp': len(per_app),
                     'top_app_share': float(vals[0] / sum(vals)) if vals else float('nan'),
                     'per_app_recovered_tp': per_app}
    return out


def matched_threshold(y, w, p_rf, p_m2, base=0.5):
    """On inner rows: the lowest RF threshold whose extra-FP rate among RF-benign flows does not exceed the
    lift rescue's. Returns (t', inner lift extra-FP rate, inner threshold extra-FP rate)."""
    benign_rf = p_rf <= base
    N = (w * (y == 0)).sum()
    lift_fp = (w * (benign_rf & (p_m2 > 0.5) & (y == 0))).sum() / N
    cands = np.unique(np.r_[p_rf[benign_rf], base])
    best, best_fp = base, 0.0
    for t in cands[::-1]:
        fp = (w * (benign_rf & (p_rf > t) & (y == 0))).sum() / N
        if fp <= lift_fp + 1e-15:
            best, best_fp = float(t), float(fp)
        else:
            break
    return best, float(lift_fp), best_fp
