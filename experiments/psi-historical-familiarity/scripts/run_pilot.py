"""Historical kNN familiarity versus PSI on CESNET-TLS22: the protocol-v2 100K pilot (PLAN.md sections 5-7).

    D=~/data/cesnet-tls22; F=$D/familiarity; B=rust/flow_index/target/release/mantis_bench
    python run_pilot.py restage --raw $D/raw/CESNET-TLS22-XS.h5 --rows 70000 --out $F/w41_70k
    python run_pilot.py prepare --sample $D/runs/m2_sample --w41 $F/w41_70k --stage $D/runs/m2_stage \\
                                --orig-edges $D/runs/m2_edges/edges.json --h-rows 100000 --out $F/prep_100k
    python run_pilot.py score   --prepared $F/prep_100k --rust-bin $B --out $F/score_100k
    python run_pilot.py gate    --prepared $F/prep_100k --scores $F/score_100k --out $F/gate_100k.json
    python run_pilot.py batches --prepared $F/prep_100k --scores $F/score_100k --gate $F/gate_100k.json \\
                                --rust-bin $B --out $F/batches_100k

Every output path must be new. APP and CATEGORY select folds and score results; they are never features. The gate
has three outcomes (PASS / FAIL / INCONCLUSIVE); `batches` runs the PSI comparison only when the gate allows it
(PLAN section 7) and otherwise only the labelled synthetic sanity checks.
"""
import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fam  # noqa: F401  (sets sys.path for the repository and hsim)
from fam import data, familiarity as F, metrics as M, psi_bridge as P, scenarios as S

BATCH = 500
QUANTILES = (0.90, 0.95, 0.99)
SHARES = (0.02, 0.05, 0.10, 0.25)
GATE = {'beyond_length_min': 0.05, 'beyond_snb_min': 0.02, 'fold_sign_min': 4, 'fail_length_ci_hi': 0.55}


def _new(path):
    path = Path(path)
    if path.exists():
        raise SystemExit(f'{path} exists; use a new output path')
    return path


def _dump(path, obj):
    def conv(o):
        if hasattr(o, 'item'):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    Path(path).write_text(json.dumps(obj, indent=2, default=conv) + '\n')


def _env():
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    return {'commit': commit, 'worktree_dirty': bool(dirty), 'python': sys.version.split()[0], 'numpy': np.__version__,
            'platform': platform.platform(), 'peak_rss_bytes_python': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def _folds(root):
    return sorted(int(p.name[4:]) for p in Path(root).glob('fold*') if p.is_dir())


# ------------------------------------------------------------------------------------- per-flow scores

def length_rarity(h_len, ppi_len):
    """Length-only baseline: -log((n_H(L) + 1) / (|H| + 28)), L in 3..30 (28 possible lengths)."""
    n = np.bincount(np.asarray(h_len, dtype=np.int64), minlength=31)
    return -np.log((n[np.asarray(ppi_len, dtype=np.int64)] + 1) / (len(h_len) + 28))


def residual_model(d1_c1, len_c1, min_rows=30):
    """Per exact PPI_LEN mean and sd of calibration d1 (band values where a length has < min_rows rows)."""
    d1_c1, len_c1 = np.asarray(d1_c1, dtype=float), np.asarray(len_c1)
    bands = F.length_band(len_c1)
    band_stats = {int(b): (d1_c1[bands == b].mean(), d1_c1[bands == b].std()) for b in np.unique(bands)}
    table = {}
    for L in range(3, 31):
        x = d1_c1[len_c1 == L]
        table[L] = (x.mean(), x.std()) if len(x) >= min_rows else band_stats.get(int(F.length_band([L])[0]), (np.nan, np.nan))
    return table


def residualize(d1, ppi_len, table):
    mu = np.array([table[int(L)][0] for L in ppi_len])
    sd = np.array([table[int(L)][1] for L in ppi_len])
    return (np.asarray(d1, dtype=float) - mu) / np.maximum(sd, 1.0)


# ------------------------------------------------------------------------------------------- commands

def cmd_restage(a):
    t = time.perf_counter()
    info = data.restage_w41(a.raw, _new(a.out), a.rows)
    info['seconds'] = time.perf_counter() - t
    print(json.dumps(info, indent=2, default=str))


def cmd_prepare(a):
    root = _new(a.out)
    root.mkdir(parents=True)
    summary = {}
    for f in range(a.folds):
        t = time.perf_counter()
        h_rows = None if a.h_rows == 'all' else int(a.h_rows)
        meta = data.prepare(a.sample, a.w41, a.stage, a.orig_edges, root / f'fold{f}', h_rows, f, a.folds)
        summary[f] = {'seconds': time.perf_counter() - t, 'roles': {k: v['rows'] for k, v in meta['roles'].items()},
                      'h_sampling': meta['h_sampling'],
                      'E_classes': meta['E_classes'], 'holdout_apps': len(meta['holdout']['apps']),
                      'holdout_rows_in_roles': meta['holdout']['rows_in_roles'], 'cross_checks': meta['cross_checks']}
        if not all(meta['cross_checks'].values()) or any(meta['holdout']['rows_in_roles'].values()):
            raise SystemExit(f'fold {f}: encoding cross-check or holdout exclusion failed: {summary[f]}')
        print(f'fold {f}:', json.dumps(summary[f]))
    _dump(root / 'prepare.json', {'env': _env(), 'folds': summary})


def cmd_score(a):
    root = _new(a.out)
    root.mkdir(parents=True)
    report = {'env': _env(), 'folds': {}}
    for f in _folds(a.prepared):
        arr, meta = data.load(Path(a.prepared) / f'fold{f}')
        names = meta['features']['B']
        sets = {'B': np.arange(len(names)), 'A': np.asarray(meta['features']['A_columns'])}
        out, rep = {}, {}
        for fs, cols in sets.items():
            H = arr['H_bins'][:, cols]
            ref = P.psi_reference([names[c] for c in cols], meta['edges'], H)
            t = time.perf_counter()
            index = F.Familiarity(a.rust_bin, root / f'work_f{f}_{fs}', H, arr['counts'][cols], tag=f'f{f}{fs}')
            build_wall = time.perf_counter() - t
            for role in ('C1', 'C2', 'E'):
                X = arr[f'{role}_bins'][:, cols]
                out[f'{fs}_d1_{role}'] = index.d1(X, f'{fs}_{role}')
                t = time.perf_counter()
                out[f'{fs}_snb_{role}'] = P.marginal_surprise(ref, X)
                rep.setdefault('snb_seconds', {})[f'{fs}_{role}'] = time.perf_counter() - t
            if fs == 'B':
                top, first = index.mean_topk(arr['E_bins'], 'B_E_top10', k=10)
                out['B_top10_E'] = top
                rep['top10_first_level_equals_appmax_d1'] = bool(np.array_equal(first, out['B_d1_E']))
            oq = np.concatenate([arr['C1_bins'][:a.oracle, cols], arr['E_bins'][:a.oracle, cols]])
            got = np.concatenate([out[f'{fs}_d1_C1'][:a.oracle], out[f'{fs}_d1_E'][:a.oracle]])
            t = time.perf_counter()
            expected = F.d1_oracle(H, oq)
            oracle = {'queries': int(len(oq)), 'mismatches': int((expected != got).sum()), 'seconds': time.perf_counter() - t}
            if fs == 'B':
                from experiments.cesnet_tls22_knn_bench import distance_histogram
                h = distance_histogram(H, arr['E_bins'][:a.oracle_top10])
                want = F.topk_from_cells(h[:, None, :], 10)[0]
                oracle['top10_queries'] = int(len(want))
                oracle['top10_mismatches'] = int((want != out['B_top10_E'][:a.oracle_top10]).sum())
            rep[fs] = {'features': int(len(cols)), 'reference_rows': int(len(H)), 'oracle': oracle,
                       'build': {**index.built['build'], 'python_wall_seconds': build_wall}, 'index': index.built,
                       'calls': index.calls,
                       'statuses': {r: {'no_valid': int((out[f'{fs}_d1_{r}'] == F.NO_VALID).sum()),
                                        'no_neighbor': int((out[f'{fs}_d1_{r}'] == F.NO_NEIGHBOR).sum())}
                                    for r in ('C1', 'C2', 'E')}}
            if oracle['mismatches'] or oracle.get('top10_mismatches') or (fs == 'B' and not rep['top10_first_level_equals_appmax_d1']):
                np.savez(root / f'fold{f}.npz', **out)
                report['folds'][f] = rep
                _dump(root / 'score.json', report)
                raise SystemExit(f'fold {f} FS-{fs}: exactness check failed: {oracle}')
        np.savez(root / f'fold{f}.npz', **out)
        report['folds'][f] = rep
        print(f'fold {f}:', json.dumps({fs: rep[fs]['oracle'] for fs in ('B', 'A')}))
    _dump(root / 'score.json', report)


# --------------------------------------------------------------------------------------------- gate

def pooled_table(prepared, scores):
    """One row per (fold, evaluated E flow): positives = the fold's held-out apps, negatives = apps in its H."""
    cols = {k: [] for k in ('fold', 'rank', 'app', 'day', 'L', 'y', 'd1', 'snb', 'top10', 'len', 'resid', 'd1_A', 'snb_A',
                            'len_A')}
    thr = {}
    excluded = {}
    for f in _folds(prepared):
        arr, _ = data.load(Path(prepared) / f'fold{f}')
        with np.load(Path(scores) / f'fold{f}.npz') as z:
            s = {k: z[k] for k in z.files}
        cls = arr['E_class']
        use = cls != 'other'
        excluded[f] = int((~use).sum())
        L = arr['E_ppi_len'][use].astype(int)
        for k, v in (('fold', np.full(use.sum(), f)), ('rank', arr['E_rank'][use]), ('app', arr['E_app'][use]), ('day', arr['E_day'][use]), ('L', L),
                     ('y', cls[use] == 'unknown'), ('d1', s['B_d1_E'][use].astype(float)), ('snb', s['B_snb_E'][use]),
                     ('top10', s['B_top10_E'][use]), ('len', length_rarity(arr['H_ppi_len'], L)),
                     ('resid', residualize(s['B_d1_E'][use], L, residual_model(s['B_d1_C1'], arr['C1_ppi_len']))),
                     ('d1_A', s['A_d1_E'][use].astype(float)), ('snb_A', s['A_snb_E'][use]),
                     ('len_A', length_rarity(arr['H_ppi_len'], L))):
            cols[k].append(v)
        thr[f] = threshold_rules(arr, s, use)
    t = {k: np.concatenate(v) for k, v in cols.items()}
    if (t['d1'] < 0).any():
        raise SystemExit('unexpected d1 status in a full-scan run')
    return t, thr, excluded


def threshold_rules(arr, s, use):
    """Counts for OOD rules at controlled false-positive rates, tau from C1 only (global = paper-faithful; band)."""
    y = arr['E_class'][use] == 'unknown'
    L = {r: arr[f'{r}_ppi_len'] for r in ('H', 'C1', 'C2', 'E')}
    scores = {'d1': {r: s[f'B_d1_{r}'].astype(float) for r in ('C1', 'C2', 'E')},
              'snb': {r: s[f'B_snb_{r}'] for r in ('C1', 'C2', 'E')},
              'len': {r: length_rarity(L['H'], L[r]) for r in ('C1', 'C2', 'E')}}
    out = {}
    for name, sc in scores.items():
        for q in QUANTILES:
            for mode in ('global', 'band'):
                if mode == 'global':
                    tau = np.quantile(sc['C1'], q, method='higher')
                    t_e, t_c2 = np.full(len(sc['E']), tau), np.full(len(sc['C2']), tau)
                else:
                    taus = F.band_thresholds(sc['C1'], F.length_band(L['C1']), q)
                    t_e, t_c2 = taus[F.length_band(L['E'])], taus[F.length_band(L['C2'])]
                fe = (sc['E'] > t_e)[use]
                out[f'{name}_{mode}_q{q}'] = {'tp': int((fe & y).sum()), 'pos': int(y.sum()), 'fp': int((fe & ~y).sum()),
                                              'neg': int((~y).sum()), 'c2_exceed': int((sc['C2'] > t_c2).sum()),
                                              'c2': int(len(sc['C2']))}
    return out


def boot_ci(values):
    v = np.asarray(values)
    return [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]


def cmd_gate(a):
    out = _new(a.out)
    t, thr, excluded = pooled_table(a.prepared, a.scores)
    score_meta = json.loads((Path(a.scores) / 'score.json').read_text())
    mismatches = sum(r[fs]['oracle']['mismatches'] + r[fs]['oracle'].get('top10_mismatches', 0)
                     for r in score_meta['folds'].values() for fs in ('B', 'A'))
    y, fold, L = t['y'], t['fold'], t['L']
    wl_strata, gl_strata = fold * 100 + L, fold
    names = ('d1', 'snb', 'top10', 'len', 'resid', 'd1_A', 'snb_A')
    WL = {k: M.StratifiedAUC(t[k], y, wl_strata) for k in names}
    GL = {k: M.StratifiedAUC(t[k], y, gl_strata) for k in names}
    point = {k: {'within_length': WL[k].value(), 'global': GL[k].value()} for k in names}
    # App-weighted sensitivity: every (fold, app, role) carries total weight 1.
    key = np.array([f'{f}|{ap}|{yy}' for f, ap, yy in zip(fold, t['app'], y)])
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    w_app = 1.0 / cnt[inv]
    for k in names:
        point[k]['within_length_app_weighted'] = WL[k].value(w_app)
    boots = {}
    for label, groups, seed in (('app_cluster', t['app'], a.seed), ('day_block', t['day'], a.seed + 1)):
        rec = {f'wl_{k}': [] for k in names} | {f'gl_{k}': [] for k in ('d1', 'snb', 'len', 'top10')}
        for w in M.cluster_weights(groups, a.boot, seed):
            for k in names:
                rec[f'wl_{k}'].append(WL[k].value(w))
            for k in ('d1', 'snb', 'len', 'top10'):
                rec[f'gl_{k}'].append(GL[k].value(w))
        rec = {k: np.asarray(v) for k, v in rec.items()}
        boots[label] = {
            **{k: boot_ci(v) for k, v in rec.items()},
            'wl_d1_minus_0.5': boot_ci(rec['wl_d1'] - 0.5),
            'wl_d1_minus_wl_snb': boot_ci(rec['wl_d1'] - rec['wl_snb']),
            'wl_top10_minus_wl_snb': boot_ci(rec['wl_top10'] - rec['wl_snb']),
            'wl_d1A_minus_wl_snbA': boot_ci(rec['wl_d1_A'] - rec['wl_snb_A']),
            'gl_d1_minus_gl_len': boot_ci(rec['gl_d1'] - rec['gl_len']),
        }
    # Per fold, per exact length, per band and per day (point estimates).
    per_fold = {}
    for k in ('d1', 'snb', 'top10'):
        num, den = WL[k].parts()
        st = WL[k].strata
        for f in np.unique(fold):
            m = st // 100 == f
            per_fold.setdefault(int(f), {})[k] = float(num[m].sum() / den[m].sum())
    for f, r in per_fold.items():
        r['d1_minus_snb'] = r['d1'] - r['snb']
        r['positives'] = int((y & (fold == f)).sum())
        r['negatives'] = int((~y & (fold == f)).sum())
        r['positive_apps'] = int(len(np.unique(t['app'][y & (fold == f)])))
    per_length = []
    parts = {k: WL[k].parts() for k in ('d1', 'snb', 'top10')}
    for Lv in range(3, 31):
        row = {'L': Lv, 'positives': int((y & (L == Lv)).sum()), 'negatives': int((~y & (L == Lv)).sum())}
        for k, (num, den) in parts.items():
            m = WL[k].strata % 100 == Lv
            row[k] = float(num[m].sum() / den[m].sum()) if den[m].sum() > 0 else None
        per_length.append(row)
    per_band = []
    for b, (lo, hi) in enumerate(F.BANDS):
        row = {'band': F.BAND_NAMES[b], 'positives': int((y & (L >= lo) & (L <= hi)).sum()),
               'negatives': int((~y & (L >= lo) & (L <= hi)).sum())}
        for k, (num, den) in parts.items():
            m = (WL[k].strata % 100 >= lo) & (WL[k].strata % 100 <= hi)
            row[k] = float(num[m].sum() / den[m].sum()) if den[m].sum() > 0 else None
        per_band.append(row)
    per_day = {str(d): {k: WL[k].value((t['day'] == d).astype(float)) for k in ('d1', 'snb')} for d in np.unique(t['day'])}
    rules = {}
    for f, r in thr.items():
        for k, v in r.items():
            acc = rules.setdefault(k, {x: 0 for x in v})
            for x in v:
                acc[x] += v[x]
    for k, v in rules.items():
        v['tpr'], v['fpr'], v['c2_exceedance'] = v['tp'] / v['pos'], v['fp'] / v['neg'], v['c2_exceed'] / v['c2']
    # Decision (PLAN section 7, with the approved requirement: beyond BOTH flow length and S_NB).
    ci_len = boots['app_cluster']['wl_d1']
    ci_diff = boots['app_cluster']['wl_d1_minus_wl_snb']
    wl_d1, diff = point['d1']['within_length'], point['d1']['within_length'] - point['snb']['within_length']
    folds_pos = sum(r['d1_minus_snb'] > 0 for r in per_fold.values())
    beyond_length = wl_d1 - 0.5 >= GATE['beyond_length_min'] and ci_len[0] > 0.5
    beyond_snb = diff >= GATE['beyond_snb_min'] and ci_diff[0] > 0
    if beyond_length and beyond_snb and folds_pos >= GATE['fold_sign_min'] and mismatches == 0:
        decision = 'PASS'
    elif ci_len[1] < GATE['fail_length_ci_hi'] or ci_diff[1] < GATE['beyond_snb_min']:
        decision = 'FAIL'
    else:
        decision = 'INCONCLUSIVE'
    stability = {k: v['c2_exceedance'] for k, v in rules.items() if k.startswith('d1_band_q0.95') or k.startswith('d1_global_q0.95')}
    result = {
        'env': _env(), 'gate_rule': GATE, 'decision': decision,
        'criteria': {'wl_d1': wl_d1, 'wl_d1_app_ci95': ci_len, 'beyond_length': bool(beyond_length),
                     'wl_d1_minus_wl_snb': diff, 'diff_app_ci95': ci_diff, 'beyond_snb': bool(beyond_snb),
                     'folds_with_positive_diff': int(folds_pos), 'oracle_mismatches': int(mismatches),
                     'calibration_stability_c2_exceedance_q0.95': stability,
                     'calibration_stability_ok': bool(all(0.025 <= v <= 0.10 for v in stability.values()))},
        'flows': {'positives': int(y.sum()), 'negatives': int((~y).sum()), 'excluded_other_by_fold': excluded,
                  'apps': int(len(np.unique(t['app'])))},
        'point': point, 'bootstrap': boots, 'n_boot': a.boot, 'per_fold': per_fold, 'per_length': per_length,
        'per_band': per_band, 'per_day': per_day, 'threshold_rules': rules,
    }
    _dump(out, result)
    print(json.dumps({'decision': decision, 'criteria': result['criteria'],
                      'point': {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in point.items()}}, indent=2))


# --------------------------------------------------------------------------------------------- batches

class Detectors:
    """PSI alone (deployed rule), kNN, S_NB-batch, length-only and the combined OR rule, calibrated on C1 batches."""

    STATS = ('knn', 'snb', 'len')

    def __init__(self, ref, null):
        self.thr = P.calibrate(ref, [b['psi'] for b in null], BATCH)
        self.r = float(np.mean([P.psi_alarm(b['psi'], self.thr, BATCH) for b in null]))
        vals = {k: np.array([b[k] for b in null]) for k in self.STATS}
        self.t = {k: M.threshold_at_rate(v, self.r) for k, v in vals.items()}
        K = np.array([P.exceed_count(b['psi'], self.thr) for b in null])
        budget, nf = self.r / 2, len(ref)
        while True:
            self.m_c = next((m for m in range(1, nf + 1) if (K >= m).mean() <= budget), nf + 1)
            self.t_c = M.threshold_at_rate(vals['knn'], budget)
            joint = float(((K >= self.m_c) | (vals['knn'] > self.t_c)).mean())
            if joint <= self.r or budget < 1e-6:
                break
            budget /= 2
        self.calibration = {'target_rate_r': self.r, 'psi_m': self.thr.psi_m, 'thresholds': self.t,
                            'combined': {'budget_each': budget, 'm_c': self.m_c, 't_c': self.t_c, 'joint_C1_rate': joint},
                            'C1_rates': {'psi': self.r, **{k: float((vals[k] > self.t[k]).mean()) for k in self.STATS}}}

    def decide(self, b):
        K = P.exceed_count(b['psi'], self.thr)
        out = {'psi': P.psi_alarm(b['psi'], self.thr, BATCH), 'combined': (K >= self.m_c) or (b['knn'] > self.t_c), 'K': K}
        out.update({k: b[k] > self.t[k] for k in self.STATS})
        return out


DETECTORS = ('psi', 'knn', 'combined', 'snb', 'len')


def summarize(det, batches):
    dec = [det.decide(b) for b in batches]
    out = {k: M.rate([d[k] for d in dec]) for k in DETECTORS}
    out['quadrants'] = {}
    for d in dec:
        q = f"{'high' if d['psi'] else 'low'}_drift/{'low' if d['knn'] else 'high'}_familiarity"
        out['quadrants'][q] = out['quadrants'].get(q, 0) + 1
    return out, dec


def cmd_batches(a):
    gate = json.loads(Path(a.gate).read_text())
    allowed = gate['decision'] == 'PASS' or gate['criteria']['beyond_length']
    label = 'stop gate PASS: threshold-free paired AUROC is the batch evidence' if gate['decision'] == 'PASS' else (
        'EXPLORATORY: beyond length but not beyond S_NB' if allowed else 'synthetic sanity only (gate did not allow)')
    root = _new(a.out)
    root.mkdir(parents=True)
    rng = np.random.default_rng(a.seed)
    results = {'env': _env(), 'gate_decision': gate['decision'], 'label': label, 'batch_size': BATCH, 'folds': {},
               'thresholded_detection_status': 'EXPLORATORY (PLAN 10c, decision 2): thresholds calibrated on C1 did not '
                                               'hold on the independent C2 day in the 100K pilot; no threshold is changed '
                                               'post hoc; alarm rates are reported, not claimed'}
    pooled = {}
    psi_times = []
    for f in _folds(a.prepared):
        if not allowed and f != 0:
            break
        arr, meta = data.load(Path(a.prepared) / f'fold{f}')
        with np.load(Path(a.scores) / f'fold{f}.npz') as z:
            s = {k: z[k] for k in z.files}
        names = meta['features']['B']
        ref = P.psi_reference(names, meta['edges'], arr['H_bins'])
        tau = F.band_thresholds(s['B_d1_C1'], F.length_band(arr['C1_ppi_len']), 0.95)
        len_t = np.quantile(length_rarity(arr['H_ppi_len'], arr['C1_ppi_len']), 0.95, method='higher')
        rows = {}
        for r in ('C1', 'C2', 'E'):
            L = arr[f'{r}_ppi_len']
            rows[r] = {'bins': arr[f'{r}_bins'], 'u': F.unfamiliar(s[f'B_d1_{r}'], tau[F.length_band(L)]),
                       'lf': length_rarity(arr['H_ppi_len'], L) > len_t, 'len': L}

        def stats(bins, u, lf):
            t0 = time.perf_counter()
            p = P.batch_psi(ref, bins)
            psi_times.append(time.perf_counter() - t0)
            return {'psi': p, 'psi_mean': float(np.nanmean(p)), 'knn': float(np.mean(u)), 'len': float(np.mean(lf)),
                    'snb': P.batch_marginal_surprise(ref, bins)}

        def take(r, idx):
            x = rows[r]
            return stats(x['bins'][idx], x['u'][idx], x['lf'][idx])

        null = [take('C1', rng.integers(0, len(rows['C1']['u']), BATCH)) for _ in range(a.null_batches)]
        det = Detectors(ref, null)
        fold_res = {'calibration': det.calibration}
        if allowed:
            c2, _ = summarize(det, [take('C2', rng.integers(0, len(rows['C2']['u']), BATCH)) for _ in range(a.c2_batches)])
            fold_res['C2_null'] = c2
            cls, day = arr['E_class'], arr['E_day']
            natural, contaminated = [], {sh: [] for sh in SHARES}
            per_day = {}
            for d in sorted(set(day.tolist())):
                known = np.flatnonzero((day == d) & (cls == 'known'))
                unknown = np.flatnonzero((day == d) & (cls == 'unknown'))
                for i in range(0, len(known) - BATCH + 1, BATCH):
                    idx = known[i:i + BATCH]
                    b = take('E', idx)
                    natural.append(b)
                    per_day.setdefault(d, []).append(b)
                    for sh in SHARES:
                        m = int(round(sh * BATCH))
                        j = idx.copy()
                        pos = rng.choice(BATCH, m, replace=False)
                        j[pos] = rng.choice(unknown, m, replace=len(unknown) < m)
                        contaminated[sh].append(take('E', j))
            nat, nat_dec = summarize(det, natural)
            fold_res['E_natural_known'] = nat
            fold_res['E_natural_by_day'] = {d: summarize(det, v)[0] for d, v in per_day.items()}
            for sh, bs in contaminated.items():
                res, dec = summarize(det, bs)
                res['paired_auroc'] = {k: M.auroc(np.r_[[b[k] for b in bs], [b[k] for b in natural]],
                                                  np.r_[np.ones(len(bs), bool), np.zeros(len(natural), bool)])
                                       for k in ('psi_mean', 'knn', 'snb', 'len')}
                res['paired_auroc']['psi_K'] = M.auroc(np.r_[[d['K'] for d in dec], [d['K'] for d in nat_dec]],
                                                       np.r_[np.ones(len(bs), bool), np.zeros(len(natural), bool)])
                res['paired_win_rate'] = {k: float(np.mean([c[k] > n[k] for c, n in zip(bs, natural)]))
                                          for k in ('psi_mean', 'knn', 'snb', 'len')}
                fold_res[f'E_contaminated_{sh}'] = res
            for key in ['C2_null', 'E_natural_known'] + [f'E_contaminated_{sh}' for sh in SHARES]:
                acc = pooled.setdefault(key, {k: [0, 0] for k in DETECTORS})
                for k in DETECTORS:
                    acc[k][0] += fold_res[key][k]['alarms']
                    acc[k][1] += fold_res[key][k]['batches']
        if f == 0:
            fold_res['synthetic'] = synthetic(a, arr, s, meta, ref, det, rows, rng, root)
        results['folds'][f] = fold_res
    results['pooled'] = {key: {k: {'alarms': v[0], 'batches': v[1], 'rate': v[0] / v[1] if v[1] else None,
                                   'wilson95': list(M.wilson(v[0], v[1]))} for k, v in acc.items()}
                         for key, acc in pooled.items()}
    results['resources'] = {'psi_seconds_per_batch_median': float(np.median(psi_times))}
    _dump(root / 'batches.json', results)
    print(json.dumps({'label': label, 'pooled': {k: {d: round(v[d]['rate'], 4) for d in DETECTORS}
                                                 for k, v in results['pooled'].items()}}, indent=2))


def synthetic(a, arr, s, meta, ref, det, rows, rng, root):
    """CONTROLLED SYNTHETIC (fold 0): within-batch shuffles of C2 rows. PSI and batch S_NB must be bit-identical."""
    index = F.Familiarity(a.rust_bin, root / 'work_synthetic', built=json.loads(
        (Path(a.scores) / 'score.json').read_text())['folds']['0']['B']['index'])
    names = meta['features']['B']
    ppi_cols = np.asarray(meta['features']['ppi_columns'])
    j_len = names.index('PPI_LEN')
    tau = F.band_thresholds(s['B_d1_C1'], F.length_band(arr['C1_ppi_len']), 0.95)
    d1_c2, L_c2 = s['B_d1_C2'], rows['C2']['len']
    out = {'label': 'CONTROLLED SYNTHETIC: not realistic traffic'}
    for kind, p in (('column', 0.25), ('column', 1.0), ('ppi_block', 0.25), ('ppi_block', 1.0)):
        built, all_rows = [], []
        for _ in range(a.shuffle_batches):
            idx = rng.integers(0, len(d1_c2), BATCH)
            b, L = rows['C2']['bins'][idx], L_c2[idx].copy()
            if kind == 'column':
                nb, sel, sources = S.column_shuffle(b, p, rng)
                Lsrc = L[sources[j_len]]
                consistent = np.all([L[sources[j]] == Lsrc for j in ppi_cols], axis=0)
                L[sel] = Lsrc
            else:
                nb, sel = S.ppi_block_shuffle(b, ppi_cols, L, p, rng)
                consistent = np.ones(len(sel), bool)
            built.append((idx, b, nb, sel, L, consistent))
            all_rows.append(nb[sel])
        q = np.concatenate(all_rows)
        dq = index.d1(q, f'syn_{kind}_{p}')
        at, batches, identical, snb_identical, before, after, consistent_share, twins = 0, [], 0, 0, [], [], [], 0
        for idx, b, nb, sel, L, consistent in built:
            d = d1_c2[idx].copy()
            d[sel] = dq[at:at + len(sel)]
            at += len(sel)
            u = F.unfamiliar(d, tau[F.length_band(L)])
            lf = length_rarity(arr['H_ppi_len'], L) > np.quantile(length_rarity(arr['H_ppi_len'], arr['C1_ppi_len']), .95, method='higher')
            p0, p1 = P.batch_psi(ref, b), P.batch_psi(ref, nb)
            identical += int(p0.tobytes() == p1.tobytes())
            snb_identical += int(P.batch_marginal_surprise(ref, b) == P.batch_marginal_surprise(ref, nb))
            before.append(float(rows['C2']['u'][idx][sel].mean()))
            after.append(float(u[sel].mean()))
            consistent_share.append(float(consistent.mean()))
            twins += int((d[sel] == 0).sum())
            batches.append({'psi': p1, 'psi_mean': float(np.nanmean(p1)), 'knn': float(u.mean()), 'len': float(lf.mean()),
                            'snb': P.batch_marginal_surprise(ref, nb)})
        if identical != len(built) or snb_identical != len(built):
            raise SystemExit(f'{kind} p={p}: PSI or batch S_NB changed under a within-batch permutation')
        res, _ = summarize(det, batches)
        res.update(psi_bit_identical=f'{identical}/{len(built)}', snb_batch_bit_identical=f'{snb_identical}/{len(built)}',
                   shuffled_rows=int(len(q)), shuffled_rows_unfamiliar_before=float(np.mean(before)),
                   shuffled_rows_unfamiliar_after=float(np.mean(after)),
                   shuffled_rows_length_consistent=float(np.mean(consistent_share)),
                   shuffled_rows_with_exact_twin=int(twins))
        out[f'{kind}_p{p}'] = res
    out['calls'] = index.calls
    return out


def cmd_compare(a):
    """Paired comparison across reference sizes: the same E flows and the same app-cluster bootstrap draws."""
    out = _new(a.out)
    runs = []
    for spec in a.run:
        label, dirs = spec.split('=', 1)
        prepared, scores = dirs.split(',')
        t, thr, _ = pooled_table(prepared, scores)
        runs.append((label, prepared, scores, t, thr))
    # Pair on (fold, W-41 rank): a flow is 'other' (excluded) when its app is absent from H, which can change with
    # the size of H. Only flows evaluated in every run enter the paired comparison; the rest are counted.
    keys = [t['fold'].astype(np.int64) * 10**7 + t['rank'] for _, _, _, t, _ in runs]
    common = keys[0]
    for k in keys[1:]:
        common = np.intersect1d(common, k)
    dropped = {lab: int(len(k) - len(common)) for (lab, *_), k in zip(runs, keys)}
    aligned = []
    for (label, prepared, scores_dir, t, thr), k in zip(runs, keys):
        order = np.argsort(k)
        sel = order[np.isin(k[order], common)]
        aligned.append((label, prepared, scores_dir, {c: v[sel] for c, v in t.items()}, thr))
    runs = aligned
    base = runs[0][3]
    for label, _, _, t, _ in runs[1:]:
        for k in ('fold', 'rank', 'app', 'L', 'y'):
            if not np.array_equal(t[k], base[k]):
                raise SystemExit(f'{label}: evaluation rows differ from the base run ({k})')
    y, strata = base['y'], base['fold'] * 100 + base['L']
    scores = ('d1', 'top10', 'snb')
    auc = {(lab, k): M.StratifiedAUC(t[k], y, strata) for lab, _, _, t, _ in runs for k in scores}
    point = {lab: {k: auc[(lab, k)].value() for k in scores} for lab, *_ in runs}
    reps = {key: [] for key in auc}
    for w in M.cluster_weights(base['app'], a.boot, a.seed):
        for key, A in auc.items():
            reps[key].append(A.value(w))
    reps = {k: np.asarray(v) for k, v in reps.items()}
    b0 = runs[0][0]
    res = {'env': _env(), 'base': b0, 'n_boot': a.boot, 'paired_rows': int(len(common)),
           'rows_not_in_every_run': dropped, 'runs': {}}
    for lab, prepared, scores_dir, t, thr in runs:
        r = {'within_length': point[lab], 'ci95': {k: boot_ci(reps[(lab, k)]) for k in scores},
             'd1_minus_snb': point[lab]['d1'] - point[lab]['snb'], 'd1_minus_snb_ci95': boot_ci(reps[(lab, 'd1')] - reps[(lab, 'snb')]),
             'd1_minus_top10': point[lab]['d1'] - point[lab]['top10'],
             'd1_minus_top10_ci95': boot_ci(reps[(lab, 'd1')] - reps[(lab, 'top10')])}
        if lab != b0:
            for k in scores:
                r[f'{k}_minus_base'] = point[lab][k] - point[b0][k]
                r[f'{k}_minus_base_ci95'] = boot_ci(reps[(lab, k)] - reps[(b0, k)])
        A = M.StratifiedAUC(t['d1'], y, strata)
        S = M.StratifiedAUC(t['snb'], y, strata)
        nd, dd = A.parts()
        ns, ds = S.parts()
        r['per_fold_d1_minus_snb'] = {int(f): float(nd[A.strata // 100 == f].sum() / dd[A.strata // 100 == f].sum()
                                                    - ns[S.strata // 100 == f].sum() / ds[S.strata // 100 == f].sum())
                                      for f in np.unique(base['fold'])}
        r['gate_criteria_hold'] = bool(point[lab]['d1'] - 0.5 >= GATE['beyond_length_min'] and boot_ci(reps[(lab, 'd1')])[0] > 0.5
                                       and r['d1_minus_snb'] >= GATE['beyond_snb_min'] and r['d1_minus_snb_ci95'][0] > 0)
        rules = {}
        for f, rr in thr.items():
            for k, v in rr.items():
                acc = rules.setdefault(k, {x: 0 for x in v})
                for x in v:
                    acc[x] += v[x]
        r['rules_q0.95'] = {k: {'tpr': v['tp'] / v['pos'], 'fpr': v['fp'] / v['neg'], 'c2_exceedance': v['c2_exceed'] / v['c2']}
                            for k, v in rules.items() if 'q0.95' in k}
        sm = json.loads((Path(scores_dir) / 'score.json').read_text())
        perf = {}
        for f, v in sm['folds'].items():
            calls = [c for c in v['B']['calls'] if c.get('kind') is None]
            kst = [c for c in v['B']['calls'] if c.get('kind')]
            q, ns_ = sum(int(c['queries']) for c in calls), sum(int(c['query_ns']) for c in calls)
            perf[f] = {'reference_rows': v['B']['reference_rows'], 'appmax_qps': q / (ns_ / 1e9),
                       'appmax_load_ms': float(np.median([int(c['load_ns']) / 1e6 for c in calls])),
                       'index_file_bytes': int(calls[0]['index_file_bytes']), 'index_heap_bytes': int(calls[0]['index_heap_bytes']),
                       'appmax_max_rss_bytes': max(int(c.get('max_rss_bytes', 0)) for c in calls),
                       'kstop_top10_qps': float(kst[0]['qps']) if kst else None,
                       'kstop_max_rss_bytes': None,
                       'build_ns': int(v['B']['build']['build_ns']),
                       'build_max_rss_bytes': int(v['B']['build'].get('max_rss_bytes', 0)),
                       'oracle_mismatches': v['B']['oracle']['mismatches'] + v['A']['oracle']['mismatches']
                       + v['B']['oracle'].get('top10_mismatches', 0)}
        r['performance'] = perf
        res['runs'][lab] = r
    _dump(out, res)
    print(json.dumps({lab: {k: v for k, v in r.items() if k not in ('performance', 'rules_q0.95')} for lab, r in res['runs'].items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('restage')
    s.add_argument('--raw', required=True); s.add_argument('--rows', type=int, default=70_000); s.add_argument('--out', required=True)
    s = sub.add_parser('prepare')
    for k in ('sample', 'w41', 'stage', 'orig-edges', 'out'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--h-rows', default='100000', help="history rows per fold, or 'all' eligible rows")
    s.add_argument('--folds', type=int, default=data.FOLDS)
    s = sub.add_parser('score')
    s.add_argument('--prepared', required=True); s.add_argument('--rust-bin', required=True); s.add_argument('--out', required=True)
    s.add_argument('--oracle', type=int, default=250, help='C1 and E queries per fold checked against the NumPy oracle')
    s.add_argument('--oracle-top10', type=int, default=100)
    s = sub.add_parser('gate')
    s.add_argument('--prepared', required=True); s.add_argument('--scores', required=True); s.add_argument('--out', required=True)
    s.add_argument('--boot', type=int, default=1000); s.add_argument('--seed', type=int, default=20261128)
    s = sub.add_parser('batches')
    for k in ('prepared', 'scores', 'gate', 'rust-bin', 'out'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--seed', type=int, default=20261129)
    s.add_argument('--null-batches', type=int, default=1000); s.add_argument('--c2-batches', type=int, default=500)
    s.add_argument('--shuffle-batches', type=int, default=40)
    s = sub.add_parser('compare', help='paired comparison of runs at different reference sizes (PLAN 10c)')
    s.add_argument('--run', action='append', required=True, help='LABEL=PREPARED_DIR,SCORES_DIR (first = base)')
    s.add_argument('--out', required=True); s.add_argument('--boot', type=int, default=1000)
    s.add_argument('--seed', type=int, default=20261130)
    a = ap.parse_args()
    {'restage': cmd_restage, 'prepare': cmd_prepare, 'score': cmd_score, 'gate': cmd_gate, 'batches': cmd_batches,
     'compare': cmd_compare}[a.cmd](a)


if __name__ == '__main__':
    main()
