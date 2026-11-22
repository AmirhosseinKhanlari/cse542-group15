"""Temporal feasibility: does window ORDER add capture-level information beyond order-independent aggregation?

Preregistration: docs/developer/temporal-feasibility.md. Settings: configs/temporal_feasibility.yaml.

Three capture-level scores on the same eligible development captures, from the same frozen-forest flow scores
and the same 10 windows of 30 s over each capture's first 5 minutes:
- A, aggregation: the mean of the window mean-P values (order-independent, nothing fitted);
- B, ordered HMM: log P(seq | adware HMM) - log P(seq | benign HMM), 2-state categorical HMMs on per-window
  symbols (empty, or the tertile of the window's mean P), fitted on training folds only;
- C, shuffled HMM: B with the window order permuted within every capture (training and test), so the window
  contents and symbol counts are unchanged and only the order differs.
Cross-fitted over 5 folds that keep each adware family and each benign package in one fold. Capture-level
metrics with a two-level bootstrap (adware families, benign packages). Exploratory; the final test is never read.

Subcommands: `prepare --output POPULATIONS`, `check`, `run --output DIR`, `report DIR`.
"""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import yaml

from experiments import retraining_part_a as pa
from experiments.retraining_stage0 import operating_point

REPO = pa.REPO
DEFAULT_CONFIG = REPO / 'configs' / 'temporal_feasibility.yaml'
METHODS = ('A_aggregation', 'B_hmm_ordered', 'C_hmm_shuffled')


# ----- sequences -----------------------------------------------------------------------

def window_stats(t, p, t0, seconds, count):
    """(mean P per window, flows per window) over [t0, t0 + seconds * count); empty windows give NaN."""
    idx = np.floor((np.asarray(t, float) - t0) / seconds).astype(int)
    keep = (idx >= 0) & (idx < count)
    n = np.bincount(idx[keep], minlength=count)[:count]
    s = np.bincount(idx[keep], weights=np.asarray(p, float)[keep], minlength=count)[:count]
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return mean, n


def cutpoints(window_means):
    """Tertile cut points of non-empty window means (from training captures only)."""
    v = np.asarray(window_means, float).ravel()
    v = v[np.isfinite(v)]
    return np.quantile(v, [1 / 3, 2 / 3])


def symbols(window_means, cuts):
    """0 = empty window; 1, 2, 3 = tertile of the window mean."""
    m = np.asarray(window_means, float)
    out = 1 + np.searchsorted(cuts, np.where(np.isfinite(m), m, 0.0), side='right')
    return np.where(np.isfinite(m), out, 0).astype(int)


def shuffled(seq, capture, seed):
    """The same symbols in a permuted order, deterministic per capture."""
    h = int(hashlib.sha256(f'{seed}|{capture}'.encode()).hexdigest()[:15], 16)
    return np.asarray(seq)[np.random.default_rng(h).permutation(len(seq))]


# ----- HMM -----------------------------------------------------------------------------

def fit_hmm(seqs, cfg):
    """Best of the fixed restarts (training log-likelihood) of a categorical HMM; emissions floored."""
    from hmmlearn.hmm import CategoricalHMM
    X = np.concatenate(seqs).reshape(-1, 1)
    lengths = [len(s) for s in seqs]
    best, best_ll = None, -np.inf
    for seed in cfg['hmm']['restarts']:
        model = CategoricalHMM(n_components=cfg['hmm']['states'], n_features=cfg['observation']['symbols'],
                               n_iter=cfg['hmm']['n_iter'], tol=cfg['hmm']['tol'], random_state=seed)
        model.fit(X, lengths)
        ll = model.score(X, lengths)
        if ll > best_ll:
            best, best_ll = model, ll
    e = best.emissionprob_ + cfg['hmm']['emission_floor']
    best.emissionprob_ = e / e.sum(axis=1, keepdims=True)
    return best


def llr(seq, adware_hmm, benign_hmm):
    x = np.asarray(seq).reshape(-1, 1)
    return float(adware_hmm.score(x) - benign_hmm.score(x))


# ----- folds and scores ----------------------------------------------------------------

def assign_folds(captures, y, family, identity, k, seed):
    """{capture: fold}: each adware family and each benign package entirely in one fold."""
    rng = np.random.default_rng(seed)
    fams = sorted(set(family[y == 1]))
    fam_order = [fams[i] for i in rng.permutation(len(fams))]
    fam_fold = {f: i % k for i, f in enumerate(fam_order)}
    pkgs = sorted(set(identity[y == 0]))
    pkg_fold = {p: int(f) for p, f in zip(pkgs, rng.integers(0, k, len(pkgs)))}
    return {c: (fam_fold[f] if yy == 1 else pkg_fold[i]) for c, yy, f, i in zip(captures, y, family, identity)}


def capture_scores(caps, cfg):
    """A, B, C scores per capture (cross-fitted). `caps`: list of dicts with capture, y, fold, means."""
    k = cfg['folds']['count']
    out = {m: np.full(len(caps), np.nan) for m in METHODS}
    timing = {'hmm_fit_seconds': 0.0, 'hmm_score_seconds': 0.0}
    for i, c in enumerate(caps):
        m = c['means'][np.isfinite(c['means'])]
        out['A_aggregation'][i] = float(m.mean()) if len(m) else np.nan
    for fold in range(k):
        train = [c for c in caps if c['fold'] != fold]
        test_idx = [i for i, c in enumerate(caps) if c['fold'] == fold]
        cuts = cutpoints(np.array([c['means'] for c in train]))
        for method, transform in (('B_hmm_ordered', lambda s, cap: s),
                                  ('C_hmm_shuffled', lambda s, cap: shuffled(s, cap, cfg['shuffle_seed']))):
            seqs = {cls: [transform(symbols(c['means'], cuts), c['capture']) for c in train if c['y'] == cls]
                    for cls in (0, 1)}
            t0 = time.perf_counter()
            hmms = {cls: fit_hmm(seqs[cls], cfg) for cls in (0, 1)}
            timing['hmm_fit_seconds'] += time.perf_counter() - t0
            t0 = time.perf_counter()
            for i in test_idx:
                s = transform(symbols(caps[i]['means'], cuts), caps[i]['capture'])
                out[method][i] = llr(s, hmms[1], hmms[0])
            timing['hmm_score_seconds'] += time.perf_counter() - t0
    return out, timing


# ----- metrics -------------------------------------------------------------------------

def weighted_auc(scores, y, w=None):
    """ROC AUC with row weights (ties count one half)."""
    s, y = np.asarray(scores, float), np.asarray(y)
    w = np.ones(len(s)) if w is None else np.asarray(w, float)
    u, inv = np.unique(s, return_inverse=True)
    wp = np.bincount(inv, weights=w * (y == 1), minlength=len(u))
    wn = np.bincount(inv, weights=w * (y == 0), minlength=len(u))
    below = np.cumsum(wn) - wn
    denom = wp.sum() * wn.sum()
    return float(np.sum(wp * (below + 0.5 * wn)) / denom) if denom else float('nan')


def threshold_metrics(scores, y, fpr):
    """Recall, precision and F1 at the threshold flagging at most `fpr` of benign captures (p > t)."""
    s, y = np.asarray(scores, float), np.asarray(y)
    benign = np.sort(s[y == 0])
    allowed = int(np.floor(fpr * len(benign)))
    t = benign[len(benign) - allowed - 1] if allowed < len(benign) else -np.inf
    flag = s > t
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    recall = tp / max(int((y == 1).sum()), 1)
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'threshold': float(t), 'recall': recall, 'precision': precision, 'f1': f1,
            'benign_fpr': fp / max(len(benign), 1), 'tp': tp, 'fp': fp}


def method_metrics(scores, y, cfg):
    out = {'auc': weighted_auc(scores, y)}
    for f in cfg['metrics']['capture_fpr']:
        out[f'recall_at_fpr_{f:g}'] = operating_point(scores[y == 1], scores[y == 0], f)['recall']
    out['at_fpr_0.1'] = threshold_metrics(scores, y, 0.10)
    return out


def bootstrap(scores, y, family, identity, flow_auc_parts, cfg):
    """Two-level bootstrap (adware families, benign packages): AUCs and paired differences."""
    rng = np.random.default_rng(cfg['metrics']['bootstrap']['seed'])
    fams, pkgs = sorted(set(family[y == 1])), sorted(set(identity[y == 0]))
    fam_idx = {f: np.flatnonzero((family == f) & (y == 1)) for f in fams}
    pkg_of = {p: i for i, p in enumerate(pkgs)}
    benign_pkg = np.array([pkg_of.get(i, -1) for i in identity])
    draws = {m: [] for m in METHODS}
    diffs = {'B-C': [], 'B-A': [], 'A-flow': []}
    flow_scores, flow_y, flow_cap = flow_auc_parts
    for _ in range(cfg['metrics']['bootstrap']['n_boot']):
        w = np.zeros(len(y))
        for f in rng.choice(fams, len(fams)):
            w[fam_idx[f]] += 1
        counts = np.bincount(rng.integers(0, len(pkgs), len(pkgs)), minlength=len(pkgs))
        w[y == 0] = counts[benign_pkg[y == 0]]
        aucs = {m: weighted_auc(scores[m], y, w) for m in METHODS}
        for m in METHODS:
            draws[m].append(aucs[m])
        diffs['B-C'].append(aucs['B_hmm_ordered'] - aucs['C_hmm_shuffled'])
        diffs['B-A'].append(aucs['B_hmm_ordered'] - aucs['A_aggregation'])
        diffs['A-flow'].append(aucs['A_aggregation'] - weighted_auc(flow_scores, flow_y, w[flow_cap]))
    lo, hi = (1 - cfg['metrics']['bootstrap']['confidence']) / 2, (1 + cfg['metrics']['bootstrap']['confidence']) / 2
    q = lambda v: [float(np.quantile(v, lo)), float(np.quantile(v, hi))]
    return {'auc': {m: q(v) for m, v in draws.items()}, 'diff': {k: q(v) for k, v in diffs.items()}}


def outcome(point, intervals, lofo, b17, rules):
    """Preregistered outcome: 1 (order adds value), 2 (aggregation helps, order does not) or 3 (neither)."""
    order_ok = all(point[k] >= rules['order_gain_auc'] and intervals[k][0] > 0 for k in ('B-C', 'B-A'))
    order_ok = order_ok and all(v['B-C'] > 0 and v['B-A'] > 0 for v in lofo.values())
    order_ok = order_ok and b17['B-C'] > 0 and b17['B-A'] > 0
    if order_ok:
        return 'Outcome 1: temporal order adds value'
    agg_ok = point['A-flow'] >= rules['aggregation_gain_auc'] and intervals['A-flow'][0] > 0 and b17['A-flow'] > 0
    if agg_ok:
        return 'Outcome 2: aggregation helps, ordering does not'
    return 'Outcome 3: neither helps reliably'


def analyze(caps, scores, flows, cfg):
    y = np.array([c['y'] for c in caps])
    family = np.array([c['family'] for c in caps], dtype=object)
    identity = np.array([c['identity'] for c in caps], dtype=object)
    bset = np.array([c['benign_set'] for c in caps], dtype=object)
    flow_scores, flow_cap = flows
    flow_y = y[flow_cap]
    metrics = {m: method_metrics(scores[m], y, cfg) for m in METHODS}
    flow_auc = weighted_auc(flow_scores, flow_y)
    point = {'B-C': metrics['B_hmm_ordered']['auc'] - metrics['C_hmm_shuffled']['auc'],
             'B-A': metrics['B_hmm_ordered']['auc'] - metrics['A_aggregation']['auc'],
             'A-flow': metrics['A_aggregation']['auc'] - flow_auc}
    boot = bootstrap(scores, y, family, identity, (flow_scores, flow_y, flow_cap), cfg)
    lofo = {}
    for f in sorted(set(family[y == 1])):
        keep = ~((family == f) & (y == 1))
        a = {m: weighted_auc(scores[m][keep], y[keep]) for m in METHODS}
        lofo[f] = {'B-C': a['B_hmm_ordered'] - a['C_hmm_shuffled'], 'B-A': a['B_hmm_ordered'] - a['A_aggregation']}
    keep = (y == 1) | (bset == 'Benign2017')
    a17 = {m: weighted_auc(scores[m][keep], y[keep]) for m in METHODS}
    fkeep = keep[flow_cap]
    b17 = {'auc': a17, 'flow_auc': weighted_auc(flow_scores[fkeep], flow_y[fkeep]),
           'B-C': a17['B_hmm_ordered'] - a17['C_hmm_shuffled'], 'B-A': a17['B_hmm_ordered'] - a17['A_aggregation']}
    b17['A-flow'] = a17['A_aggregation'] - b17['flow_auc']
    return {'counts': {'captures': int(len(y)), 'adware_captures': int(y.sum()), 'benign_captures': int((y == 0).sum()),
                       'adware_families': int(len(set(family[y == 1]))), 'benign_packages': int(len(set(identity[y == 0]))),
                       'flows': int(len(flow_scores))},
            'metrics': metrics, 'flow_level_auc': flow_auc, 'differences': point, 'bootstrap': boot,
            'leave_one_family_out': lofo, 'benign2017_only': b17,
            'outcome': outcome(point, boot['diff'], lofo, b17, cfg['rules'])}


# ----- data, populations, run -----------------------------------------------------------

def load_dev(groups, data, feature_names, cfg):
    """Per-capture flow arrays (features, label, metadata, time) for the development groups."""
    import pandas as pd
    shared = set(groups.identity(c) for c in groups.group('training'))
    caps = {}
    for name in cfg['groups']:
        for b in groups.batches(data, name, 100000):
            meta = b.metadata
            X = b.features.loc[:, list(feature_names)].to_numpy(dtype=np.float32)
            t = pd.to_datetime(meta['timestamp']).astype('int64').to_numpy() / 1e9
            for cap in pd.unique(meta['app_id'].astype(str)):
                if name == 'validation' and groups.identity(cap) in shared:
                    continue
                sel = (meta['app_id'].astype(str) == cap).to_numpy()
                d = caps.setdefault(cap, {'X': [], 't': [], 'y': int(b.labels.to_numpy()[sel][0]),
                                          'family': str(meta['family'].astype(str).to_numpy()[sel][0]),
                                          'benign_set': str(meta['benign_set'].astype(str).to_numpy()[sel][0]),
                                          'identity': groups.identity(cap), 'group': name})
                d['X'].append(X[sel])
                d['t'].append(t[sel])
    for d in caps.values():
        d['X'], d['t'] = np.concatenate(d['X']), np.concatenate(d['t'])
    return caps


def eligible(caps, v2, cfg):
    e = cfg['eligibility']
    out, reasons = [], {}
    for cap, d in sorted(caps.items()):
        t = np.sort(d['t'])
        if (t[-1] - t[0]) / 60 < e['min_duration_minutes']:
            reasons[cap] = 'short'
        elif len(t) > 1 and np.diff(t).max() > e['max_internal_gap_seconds']:
            reasons[cap] = 'clock-reordered'
        elif v2.get(cap, {}).get('reboot_minute') and float(v2[cap]['reboot_minute']) < e['min_reboot_minute']:
            reasons[cap] = 'reboot inside window'
        else:
            out.append(cap)
    return out, reasons


def prepare_populations(caps, v2, groups, cfg):
    keep, reasons = eligible(caps, v2, cfg)
    y = np.array([caps[c]['y'] for c in keep])
    fam = np.array([caps[c]['family'] for c in keep], dtype=object)
    ident = np.array([caps[c]['identity'] for c in keep], dtype=object)
    folds = assign_folds(keep, y, fam, ident, cfg['folds']['count'], cfg['folds']['seed'])
    for cls in (0, 1):                                      # isolation: no family / package in two folds
        key = fam if cls == 1 else ident
        for g in set(key[y == cls]):
            if len({folds[c] for c, k, yy in zip(keep, key, y) if k == g and yy == cls}) != 1:
                raise ValueError(f'{g} spans folds')
    return {'dataset_sha256': groups.dataset_sha256, 'settings_sha256': settings_digest(cfg),
            'eligible': {c: {'y': caps[c]['y'], 'family': caps[c]['family'], 'identity': caps[c]['identity'],
                             'benign_set': caps[c]['benign_set'], 'fold': folds[c]} for c in keep},
            'excluded': dict(sorted(reasons.items())),
            'counts': {'adware': int(y.sum()), 'benign': int((y == 0).sum()), 'families': int(len(set(fam[y == 1])))}}


def settings_digest(cfg):
    keep = {k: cfg[k] for k in ('groups', 'eligibility', 'windows', 'observation', 'hmm', 'shuffle_seed', 'folds')}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()


def load_cfg(path):
    cfg = yaml.safe_load(Path(path).read_text())
    base = yaml.safe_load((REPO / cfg['base']).read_text())
    cfg['inputs'] = base['inputs']
    return cfg


def _inputs(cfg):
    from pipeline.app_groups import AppGroups
    from pipeline.update_strategies import BaseForest
    groups = AppGroups.load(cfg['inputs']['app_groups'])
    groups.check_dataset(cfg['inputs']['data'])
    base = BaseForest(cfg['inputs']['model'])
    groups.check_model(base)
    caps = load_dev(groups, cfg['inputs']['data'], base.feature_names, cfg)
    return groups, base, caps, pa.read_v2_summary()


def prepare(config_path, output):
    cfg = load_cfg(config_path)
    if Path(output).exists():
        raise SystemExit(f'{output} exists')
    groups, _, caps, v2 = _inputs(cfg)
    pop = prepare_populations(caps, v2, groups, cfg)
    Path(output).write_text(json.dumps(pop, indent=1, sort_keys=True) + '\n')
    print(json.dumps(pop['counts']), '| excluded:', {r: list(pop['excluded'].values()).count(r)
                                                     for r in set(pop['excluded'].values())})
    print(f'wrote {output}; sha256 {pa.file_sha(output)}')


def run(config_path, output, *, allow_unlocked=False, check_only=False):
    from pipeline import snapshots
    if os.environ.get('CSE542_ALLOW_FINAL_TEST'):
        raise SystemExit('refusing to run with CSE542_ALLOW_FINAL_TEST set')
    cfg = load_cfg(config_path)
    pop_path = REPO / cfg['populations_file']
    locked, problems = pa.lock_status([config_path, pop_path, REPO / 'docs' / 'developer' / 'temporal-feasibility.md'])
    if not locked and not allow_unlocked:
        raise SystemExit('preregistration not locked: ' + '; '.join(problems))
    if cfg['populations_sha256'] != pa.file_sha(pop_path):
        raise SystemExit('populations file hash differs from the config')
    if output and Path(output).exists():
        raise SystemExit(f'{output} exists')
    pop = json.loads(pop_path.read_text())
    started = time.perf_counter()
    groups, base, caps, v2 = _inputs(cfg)
    if json.dumps(prepare_populations(caps, v2, groups, cfg), sort_keys=True) != json.dumps(pop, sort_keys=True):
        raise SystemExit('populations rebuilt from the data differ from the preregistered file')
    if check_only:
        print(f"check passed: locked={locked} {problems or ''}; {pop['counts']}; machine {platform.machine()}")
        return None
    work = snapshots.begin(Path(output))
    model = base.load()
    w = cfg['windows']
    t0 = time.perf_counter()
    rows, flow_scores, flow_cap = [], [], []
    for i, (cap, info) in enumerate(sorted(pop['eligible'].items())):
        d = caps[cap]
        start = float(d['t'].min())
        inside = d['t'] < start + w['seconds'] * w['count']
        p = pa.score(model, d['X'][inside], -1)
        means, counts = window_stats(d['t'][inside], p, start, w['seconds'], w['count'])
        rows.append({'capture': cap, 'y': info['y'], 'family': info['family'], 'identity': info['identity'],
                     'benign_set': d['benign_set'], 'fold': info['fold'], 'means': means, 'counts': counts})
        flow_scores.append(p)
        flow_cap.append(np.full(len(p), i))
    rf_seconds = time.perf_counter() - t0
    del model
    scores, timing = capture_scores(rows, cfg)
    flows = (np.concatenate(flow_scores), np.concatenate(flow_cap))
    analysis = analyze(rows, scores, flows, cfg)
    timing['rf_scoring_seconds'] = rf_seconds
    np.savez_compressed(work / 'scores.npz', **scores, y=np.array([r['y'] for r in rows]),
                        captures=np.array([r['capture'] for r in rows]), flow_scores=flows[0], flow_capture=flows[1],
                        window_means=np.array([r['means'] for r in rows]), window_counts=np.array([r['counts'] for r in rows]))
    (work / 'config.yaml').write_text(Path(config_path).read_text())
    summary = {'kind': 'temporal feasibility; exploratory', 'locked': locked, 'analysis': analysis, 'timing': timing,
               'machine': {'platform': platform.platform(), 'machine': platform.machine(), 'cpus': os.cpu_count()},
               'hmmlearn': __import__('hmmlearn').__version__, 'runtime_seconds': time.perf_counter() - started}
    (work / 'summary.json').write_text(json.dumps(summary, indent=1, default=pa._json_default) + '\n')
    (work / 'report.md').write_text(report(summary))
    snapshots.finish(work, Path(output), experiment='experiments.temporal_feasibility',
                     configs={'config': config_path, 'populations': pop_path}, resolved={'config': cfg},
                     seeds={'folds': cfg['folds']['seed'], 'shuffle': cfg['shuffle_seed'], 'hmm': cfg['hmm']['restarts']},
                     inputs={'dataset': {'path': cfg['inputs']['data'], 'sha256': groups.dataset_sha256},
                             'model': {'path': cfg['inputs']['model'], 'sha256': base.sha256},
                             'populations': {'path': str(pop_path), 'sha256': pa.file_sha(pop_path)}})
    print(report(summary), flush=True)
    return summary


def report(summary):
    a, t = summary['analysis'], summary['timing']
    c, m, b = a['counts'], a['metrics'], a['bootstrap']
    lines = ['# Temporal feasibility: aggregation vs ordered HMM vs shuffled HMM', '',
             f"Locked: **{summary['locked']}**. Machine: {summary['machine']['platform']}. Capture-level evaluation on "
             f"{c['adware_captures']} adware captures ({c['adware_families']} families) and {c['benign_captures']} "
             f"benign captures ({c['benign_packages']} packages), cross-fitted. Exploratory.", '',
             f"**{a['outcome']}**", '',
             '| Method | AUC [90% CI] | Recall at 5% benign FPR | Recall at 10% benign FPR | At 10% FPR: precision / F1 (TP, FP) |',
             '| --- | --- | --- | --- | --- |']
    for name in METHODS:
        mm, ci = m[name], b['auc'][name]
        tm = mm['at_fpr_0.1']
        lines.append(f"| {name} | {mm['auc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {mm['recall_at_fpr_0.05']:.3f} | "
                     f"{mm['recall_at_fpr_0.1']:.3f} | {tm['precision']:.3f} / {tm['f1']:.3f} ({tm['tp']}, {tm['fp']}) |")
    d = a['differences']
    lines += ['', f"Flow-level AUC of the same flows (reference): {a['flow_level_auc']:.3f}.", '',
              '| Difference (AUC) | Point | 90% CI | Benign2017-only negatives |', '| --- | --- | --- | --- |']
    for k in ('B-C', 'B-A', 'A-flow'):
        lines.append(f"| {k} | {d[k]:+.3f} | [{b['diff'][k][0]:+.3f}, {b['diff'][k][1]:+.3f}] | "
                     f"{a['benign2017_only'][k]:+.3f} |")
    lofo = a['leave_one_family_out']
    lines += ['', 'Leave-one-family-out (B-C / B-A): ' + ', '.join(f"{f} {v['B-C']:+.3f} / {v['B-A']:+.3f}"
                                                                   for f, v in lofo.items()),
              '', f"Overhead: RF scoring {t['rf_scoring_seconds']:.1f}s; HMM fitting {t['hmm_fit_seconds']:.1f}s; "
                  f"HMM scoring {t['hmm_score_seconds']:.2f}s (all folds, both HMM methods)."]
    return '\n'.join(lines) + '\n'


def report_from(directory):
    directory = Path(directory)
    cfg = yaml.safe_load((directory / 'config.yaml').read_text())
    summary = json.loads((directory / 'summary.json').read_text())
    f = np.load(directory / 'scores.npz', allow_pickle=False)
    pop = json.loads((REPO / cfg['populations_file']).read_text())
    rows = []
    for cap, means in zip(f['captures'], f['window_means']):
        info = pop['eligible'][str(cap)]
        rows.append({'capture': str(cap), 'y': info['y'], 'family': info['family'], 'identity': info['identity'],
                     'benign_set': info['benign_set'],
                     'fold': info['fold'], 'means': means})
    scores = {m: f[m] for m in METHODS}
    summary['analysis'] = analyze(rows, scores, (f['flow_scores'], f['flow_capture']), cfg)
    return report(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--config', default=str(DEFAULT_CONFIG))
    p.add_argument('--output', required=True)
    for name in ('check', 'run'):
        q = sub.add_parser(name)
        q.add_argument('--config', default=str(DEFAULT_CONFIG))
        q.add_argument('--allow-unlocked', action='store_true')
        if name == 'run':
            q.add_argument('--output', required=True)
    r = sub.add_parser('report')
    r.add_argument('directory')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.config, args.output)
    elif args.command == 'check':
        run(args.config, None, allow_unlocked=args.allow_unlocked, check_only=True)
    elif args.command == 'run':
        run(args.config, args.output, allow_unlocked=args.allow_unlocked)
    else:
        print(report_from(args.directory), end='')


if __name__ == '__main__':
    main()
