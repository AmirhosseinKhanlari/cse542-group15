"""Historical kNN familiarity versus PSI on CESNET-TLS22: the pre-registered pilot (PLAN.md section 10).

    D=~/data/cesnet-tls22; F=$D/familiarity
    python run_pilot.py restage --raw $D/raw/CESNET-TLS22-XS.h5 --rows 35000 --out $F/w41_35k
    python run_pilot.py prepare --sample $D/runs/m2_sample --w41 $F/w41_35k --stage $D/runs/m2_stage \\
                                --orig-edges $D/runs/m2_edges/edges.json --h-rows 100000 --out $F/prep_100k
    python run_pilot.py score   --prepared $F/prep_100k --rust-bin BIN --out $F/score_100k
    python run_pilot.py gate    --prepared $F/prep_100k --scores $F/score_100k --out $F/gate_100k.json
    python run_pilot.py batches --prepared $F/prep_100k --scores $F/score_100k --gate $F/gate_100k.json \\
                                --rust-bin BIN --out $F/batches_100k [--controlled-only]

Every output path must be new. Labels (APP, CATEGORY) select the holdout and score results; they are never
features. `batches` refuses to run the PSI-integration scenarios unless the stop gate passed; with
`--controlled-only` it runs only the controlled synthetic shuffle verification (S2a, S2b).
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


def _new(path):
    path = Path(path)
    if path.exists():
        raise SystemExit(f'{path} exists; use a new output path')
    return path


def _dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o)) + '\n')


def _env():
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    return {'commit': commit, 'python': sys.version.split()[0], 'numpy': np.__version__, 'platform': platform.platform(),
            'peak_rss_bytes_python': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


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
    t = time.perf_counter()
    meta = data.prepare(a.sample, a.w41, a.stage, a.orig_edges, _new(a.out), a.h_rows)
    print(json.dumps({'seconds': time.perf_counter() - t, 'roles': meta['roles'], 'E_classes': meta['E_classes'],
                      'holdout_apps': len(meta['holdout']['apps']), 'cross_checks': meta['cross_checks']}, indent=2))
    if not all(meta['cross_checks'].values()):
        raise SystemExit('encoding cross-check failed')


def cmd_score(a):
    arr, meta = data.load(a.prepared)
    out = _new(a.out)
    out.mkdir(parents=True)
    feature_sets = {'B': np.arange(len(meta['features']['B'])), 'A': np.asarray(meta['features']['A_columns'])}
    d1, report = {}, {'env': _env(), 'feature_sets': {}}
    for fs, cols in feature_sets.items():
        H = arr['H_bins'][:, cols]
        t = time.perf_counter()
        index = F.Familiarity(a.rust_bin, out / f'work_{fs}', H, arr['counts'][cols], tag=fs)
        build_wall = time.perf_counter() - t
        for role in ('C1', 'C2', 'E'):
            d1[f'{fs}_{role}'] = index.d1(arr[f'{role}_bins'][:, cols], f'{fs}_{role}')
        # Independent oracle on a fixed subset: the first a.oracle C1 and a.oracle E queries.
        oq = np.concatenate([arr['C1_bins'][:a.oracle, cols], arr['E_bins'][:a.oracle, cols]])
        got = np.concatenate([d1[f'{fs}_C1'][:a.oracle], d1[f'{fs}_E'][:a.oracle]])
        t = time.perf_counter()
        expected = F.d1_oracle(H, oq)
        report['feature_sets'][fs] = {
            'features': int(len(cols)), 'reference_rows': int(len(H)),
            'oracle': {'queries': int(len(oq)), 'mismatches': int((expected != got).sum()), 'seconds': time.perf_counter() - t},
            'statuses': {k: {'no_valid': int((v == F.NO_VALID).sum()), 'no_neighbor': int((v == F.NO_NEIGHBOR).sum())}
                         for k, v in d1.items() if k.startswith(fs)},
            'build': {**index.built['build'], 'python_wall_seconds': build_wall}, 'index': index.built,
            'queries': index.calls}
        if (expected != got).any():
            np.savez(out / 'd1.npz', **d1)
            _dump(out / 'score.json', report)
            raise SystemExit(f'FS-{fs}: appmax d1 differs from the oracle on {(expected != got).sum()} queries')
    np.savez(out / 'd1.npz', **d1)
    _dump(out / 'score.json', report)
    print(json.dumps({fs: r['oracle'] for fs, r in report['feature_sets'].items()}, indent=2))


def cmd_gate(a):
    arr, meta = data.load(a.prepared)
    with np.load(Path(a.scores) / 'd1.npz') as z:
        d1 = {k: z[k] for k in z.files}
    out = _new(a.out)
    cls = arr['E_class']
    use = cls != 'other'
    y = cls[use] == 'unknown'
    app = arr['E_app'][use]
    L_e, L_c1, L_h = arr['E_ppi_len'][use], arr['C1_ppi_len'], arr['H_ppi_len']
    bands_e = F.length_band(L_e)
    len_score = length_rarity(L_h, L_e)
    result = {'env': _env(), 'flows': {'positives': int(y.sum()), 'negatives': int((~y).sum()), 'excluded_other': int((~use).sum()),
                                      'positive_apps': int(len(np.unique(app[y]))), 'negative_apps': int(len(np.unique(app[~y])))},
              'feature_sets': {}}
    for fs in ('B', 'A'):
        e, c1 = d1[f'{fs}_E'][use], d1[f'{fs}_C1']
        if (e < 0).any() or (c1 < 0).any():
            raise SystemExit('unexpected d1 status in a full-scan run')
        table = residual_model(c1, L_c1)
        resid = residualize(e, L_e, table)
        scores = {'d1': e.astype(float), 'd1_length_residualized': resid, 'length_only': len_score}
        tau = F.band_thresholds(c1, F.length_band(L_c1), 0.95)
        flags = F.unfamiliar(e, tau[bands_e])
        per_band = []
        for b, name in enumerate(F.BAND_NAMES):
            s = bands_e == b
            n1, n0 = int((s & y).sum()), int((s & ~y).sum())
            per_band.append({'band': name, 'positives': n1, 'negatives': n0, 'eligible': n1 >= 30 and n0 >= 30, 'tau95': tau[b],
                             **{f'auroc_{k}': M.auroc(v[s], y[s]) for k, v in scores.items()},
                             'tpr_at_tau': float(flags[s & y].mean()) if n1 else None,
                             'fpr_at_tau': float(flags[s & ~y].mean()) if n0 else None,
                             'mean_d1_pos': float(e[s & y].mean()) if n1 else None, 'mean_d1_neg': float(e[s & ~y].mean()) if n0 else None})
        boot = M.cluster_bootstrap_auroc(scores, y, app, n=a.boot, seed=a.seed)
        diff = boot['d1_length_residualized'] - boot['length_only']
        res = {
            'global': {k: {'auroc': M.auroc(v, y), 'fpr_at_95tpr': M.fpr_at_tpr(v, y),
                           'bootstrap95': np.nanquantile(boot[k], [0.025, 0.975]).tolist()} for k, v in scores.items()},
            'residualized_minus_length': {'auroc_diff': M.auroc(resid, y) - M.auroc(len_score, y),
                                          'bootstrap95': np.nanquantile(diff, [0.025, 0.975]).tolist()},
            'tau_rule': {'tpr': float(flags[y].mean()), 'fpr': float(flags[~y].mean()), 'tau95_by_band': tau.tolist()},
            'per_band': per_band,
            'descriptive': {'C1_mean_d1': float(c1.mean()), 'C2_mean_d1': float(d1[f'{fs}_C2'].mean()),
                            'E_known_mean_d1': float(e[~y].mean()), 'E_unknown_mean_d1': float(e[y].mean()),
                            'E_known_frac_above_tau': float(flags[~y].mean()),
                            'C2_frac_above_tau': float(F.unfamiliar(d1[f'{fs}_C2'], tau[F.length_band(arr['C2_ppi_len'])]).mean())},
        }
        eligible = [p for p in per_band if p['eligible']]
        g1 = sum(p['auroc_d1'] >= 0.60 for p in eligible) > len(eligible) / 2 if eligible else False
        g2 = res['residualized_minus_length']['auroc_diff'] >= 0.05 and res['residualized_minus_length']['bootstrap95'][0] > 0
        res['gate'] = {'G1_bands_with_d1_auroc_ge_0.60': sum(p['auroc_d1'] >= 0.60 for p in eligible),
                       'G1_eligible_bands': len(eligible), 'G1': bool(g1), 'G2': bool(g2), 'pass': bool(g1 and g2),
                       'binding': fs == 'B'}
        result['feature_sets'][fs] = res
    result['decision'] = 'PASS' if result['feature_sets']['B']['gate']['pass'] else 'STOP'
    _dump(out, result)
    print(json.dumps({fs: {'gate': r['gate'], 'global': {k: round(v['auroc'], 4) for k, v in r['global'].items()},
                           'diff': r['residualized_minus_length']} for fs, r in result['feature_sets'].items()}, indent=2))
    print('decision:', result['decision'])


# --------------------------------------------------------------------------------------------- batches

class Detectors:
    """PSI alone (deployed rule), kNN alone, length-only and the combined OR rule, all calibrated on C1 batches."""

    def __init__(self, ref, null):
        self.ref = ref
        self.thr = P.calibrate(ref, [b['psi'] for b in null], BATCH)
        psi_flags = np.array([P.psi_alarm(b['psi'], self.thr, BATCH) for b in null])
        self.r = float(psi_flags.mean())
        s = np.array([b['knn'] for b in null])
        ln = np.array([b['len'] for b in null])
        K = np.array([P.exceed_count(b['psi'], self.thr) for b in null])
        self.t_knn, self.t_len = M.threshold_at_rate(s, self.r), M.threshold_at_rate(ln, self.r)
        budget, F_ = self.r / 2, len(ref)
        while True:
            self.m_c = next((m for m in range(1, F_ + 1) if (K >= m).mean() <= budget), F_ + 1)
            self.t_c = M.threshold_at_rate(s, budget)
            joint = float(((K >= self.m_c) | (s > self.t_c)).mean())
            if joint <= self.r or budget < 1e-6:
                break
            budget /= 2
        self.calibration = {'target_rate_r': self.r, 'psi_m': self.thr.psi_m, 'knn_t': self.t_knn, 'len_t': self.t_len,
                            'combined': {'budget_each': budget, 'm_c': self.m_c, 't_c': self.t_c, 'joint_C1_rate': joint},
                            'C1_rates': {'psi': self.r, 'knn': float((s > self.t_knn).mean()), 'len': float((ln > self.t_len).mean())}}

    def decide(self, b):
        K = P.exceed_count(b['psi'], self.thr)
        return {'psi': P.psi_alarm(b['psi'], self.thr, BATCH), 'knn': b['knn'] > self.t_knn, 'len': b['len'] > self.t_len,
                'combined': (K >= self.m_c) or (b['knn'] > self.t_c), 'K': K}


def summarize(det, batches, extra=None):
    dec = [det.decide(b) for b in batches]
    out = {k: M.rate([d[k] for d in dec]) for k in ('psi', 'knn', 'len', 'combined')}
    out['mean_knn_unfamiliar_share'] = float(np.mean([b['knn'] for b in batches]))
    out['mean_K'] = float(np.mean([d['K'] for d in dec]))
    q = {}
    for d in dec:
        key = f"{'high' if d['psi'] else 'low'}_drift/{'low' if d['knn'] else 'high'}_familiarity"
        q[key] = q.get(key, 0) + 1
    out['quadrants'] = q
    if extra:
        out.update(extra)
    return out


def cmd_batches(a):
    gate = json.loads(Path(a.gate).read_text())
    if gate['decision'] != 'PASS' and not a.controlled_only:
        raise SystemExit('stop gate did not pass: only --controlled-only (S2a/S2b verification) may run')
    arr, meta = data.load(a.prepared)
    with np.load(Path(a.scores) / 'd1.npz') as z:
        d1 = {k: z[k] for k in z.files}
    score_meta = json.loads((Path(a.scores) / 'score.json').read_text())
    out = _new(a.out)
    out.mkdir(parents=True)
    rng = np.random.default_rng(a.seed)
    names = meta['features']['B']
    ref = P.psi_reference(names, meta['edges'], arr['H_bins'])
    tau = F.band_thresholds(d1['B_C1'], F.length_band(arr['C1_ppi_len']), 0.95)
    len_c1 = length_rarity(arr['H_ppi_len'], arr['C1_ppi_len'])
    len_t = np.quantile(len_c1, 0.95, method='higher')
    roles = {}
    for role in ('C1', 'C2', 'E'):
        L = arr[f'{role}_ppi_len']
        roles[role] = {'bins': arr[f'{role}_bins'], 'len': L, 'd1': d1[f'B_{role}'],
                       'u': F.unfamiliar(d1[f'B_{role}'], tau[F.length_band(L)]),
                       'lf': length_rarity(arr['H_ppi_len'], L) > len_t}
    psi_times = []

    def stats(bins, u, lf):
        t = time.perf_counter()
        p = P.batch_psi(ref, bins)
        psi_times.append(time.perf_counter() - t)
        return {'psi': p, 'knn': float(np.mean(u)), 'len': float(np.mean(lf))}

    def from_rows(role, idx):
        r = roles[role]
        return stats(r['bins'][idx], r['u'][idx], r['lf'][idx])

    null = [from_rows('C1', rng.choice(len(roles['C1']['d1']), BATCH)) for _ in range(a.null_batches)]
    det = Detectors(ref, null)
    results = {'env': _env(), 'gate_decision': gate['decision'], 'calibration': det.calibration,
               'tau95_by_band': tau.tolist(), 'length_rarity_t95': float(len_t), 'batch_size': BATCH}
    results['S0_C2_null'] = summarize(det, [from_rows('C2', rng.choice(len(roles['C2']['d1']), BATCH)) for _ in range(a.c2_batches)])

    index = F.Familiarity(a.rust_bin, out / 'work', built=score_meta['feature_sets']['B']['index'])
    ppi_cols = np.asarray(meta['features']['ppi_columns'])
    j_len = names.index('PPI_LEN')

    def shuffled(kind, p, n_batches, base_sampler):
        """Controlled synthetic: shuffled batches built from held-out C2 rows. PSI must be bit-identical."""
        base, new, rows_all, lens = [], [], [], []
        for _ in range(n_batches):
            idx = base_sampler()
            b = roles['C2']['bins'][idx]
            L = roles['C2']['len'][idx].copy()
            if kind == 'column':
                nb, rows, sources = S.column_shuffle(b, p, rng)
                L[rows] = roles['C2']['len'][idx][sources[j_len]]
            else:
                nb, rows = S.ppi_block_shuffle(b, ppi_cols, L, p, rng)
            base.append(idx)
            new.append(nb)
            rows_all.append(rows)
            lens.append(L)
        q = np.concatenate([nb[rows] for nb, rows in zip(new, rows_all)])
        dq = index.d1(q, f'{kind}_{p}') if len(q) else np.empty(0, np.int16)
        batches, identical, frac_new, frac_old, twins = [], 0, [], [], 0
        at = 0
        for idx, nb, rows, L in zip(base, new, rows_all, lens):
            d = roles['C2']['d1'][idx].copy()
            d[rows] = dq[at:at + len(rows)]
            at += len(rows)
            u = F.unfamiliar(d, tau[F.length_band(L)])
            lf = length_rarity(arr['H_ppi_len'], L) > len_t
            before, after = P.batch_psi(ref, roles['C2']['bins'][idx]), stats(nb, u, lf)
            identical += int(before.tobytes() == after['psi'].tobytes())
            if len(rows):
                frac_new.append(float(u[rows].mean()))
                frac_old.append(float(roles['C2']['u'][idx][rows].mean()))
                twins += int((d[rows] == 0).sum())
            batches.append(after)
        if identical != n_batches:
            raise SystemExit(f'{kind} p={p}: PSI changed in {n_batches - identical} batches')
        return summarize(det, batches, {
            'label': 'CONTROLLED SYNTHETIC', 'psi_bit_identical_batches': f'{identical}/{n_batches}',
            'shuffled_rows': int(len(q)), 'shuffled_rows_unfamiliar_before': float(np.mean(frac_old)) if frac_old else None,
            'shuffled_rows_unfamiliar_after': float(np.mean(frac_new)) if frac_new else None,
            'shuffled_rows_with_exact_historical_twin': twins})

    c2_sampler = lambda: rng.choice(len(roles['C2']['d1']), BATCH)
    for p in (0.1, 0.25, 0.5, 1.0):
        results[f'S2a_column_shuffle_p{p}'] = shuffled('column', p, a.shuffle_batches, c2_sampler)
    for p in (0.25, 1.0):
        results[f'S2b_ppi_block_shuffle_p{p}'] = shuffled('ppi_block', p, a.shuffle_batches, c2_sampler)

    if not a.controlled_only:
        cats = arr['C2_category']
        temper = lambda: S.tempered_sample(cats, BATCH, rng)
        results['S1_composition_tempered'] = summarize(det, [from_rows('C2', temper()) for _ in range(a.scenario_batches)])
        results['S3_composition_plus_ppi_block_p0.25'] = shuffled('ppi_block', 0.25, a.shuffle_batches, temper)
        cls = arr['E_class']
        known, unknown = np.flatnonzero(cls == 'known'), np.flatnonzero(cls == 'unknown')
        for share in (0.0, 0.02, 0.05, 0.10, 0.25):
            results[f'S4_unknown_share_{share}'] = summarize(
                det, [from_rows('E', S.inject(known, unknown, BATCH, share, rng)[0]) for _ in range(a.scenario_batches)])
        replay = {}
        for day in sorted(set(arr['E_day'].tolist())):
            rows = np.flatnonzero((arr['E_day'] == day) & (cls == 'known'))
            chunks = [rows[i:i + BATCH] for i in range(0, len(rows) - BATCH + 1, BATCH)]
            replay[day] = summarize(det, [from_rows('E', c) for c in chunks])
        results['S5_real_replay_known_apps'] = replay

    calls = index.calls
    q_ns = sum(int(c.get('query_ns', 0)) for c in calls)
    nq = sum(c['queries'] for c in calls)
    results['resources'] = {
        'psi_seconds_per_batch_median': float(np.median(psi_times)),
        'knn_query_seconds_per_flow': q_ns / 1e9 / nq if nq else None,
        'knn_seconds_per_500_flow_batch_excluding_load': q_ns / 1e9 / nq * BATCH if nq else None,
        'index_load_seconds_median': float(np.median([int(c['load_ns']) / 1e9 for c in calls])) if calls else None,
        'index_heap_bytes': calls[0].get('index_heap_bytes') if calls else None,
        'appmax_calls': calls}
    _dump(out / 'batches.json', results)
    print(json.dumps({k: ({d: v[d]['rate'] for d in ('psi', 'knn', 'len', 'combined')} if isinstance(v, dict) and 'psi' in v else None)
                      for k, v in results.items() if k.startswith('S')}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('restage')
    s.add_argument('--raw', required=True); s.add_argument('--rows', type=int, default=35_000); s.add_argument('--out', required=True)
    s = sub.add_parser('prepare')
    for k in ('sample', 'w41', 'stage', 'orig-edges', 'out'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--h-rows', type=int, default=100_000)
    s = sub.add_parser('score')
    s.add_argument('--prepared', required=True); s.add_argument('--rust-bin', required=True); s.add_argument('--out', required=True)
    s.add_argument('--oracle', type=int, default=250, help='C1 and E queries each checked against the NumPy oracle')
    s = sub.add_parser('gate')
    s.add_argument('--prepared', required=True); s.add_argument('--scores', required=True); s.add_argument('--out', required=True)
    s.add_argument('--boot', type=int, default=1000); s.add_argument('--seed', type=int, default=20261128)
    s = sub.add_parser('batches')
    for k in ('prepared', 'scores', 'gate', 'rust-bin', 'out'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--controlled-only', action='store_true')
    s.add_argument('--seed', type=int, default=20261129)
    s.add_argument('--null-batches', type=int, default=1000); s.add_argument('--c2-batches', type=int, default=500)
    s.add_argument('--scenario-batches', type=int, default=200); s.add_argument('--shuffle-batches', type=int, default=40)
    a = ap.parse_args()
    if a.cmd != 'restage':
        raise SystemExit('protocol v1 (weekend calibration, single fold, absolute gate) is superseded by PLAN.md '
                         'protocol v2; update this runner before scoring any pilot data')
    {'restage': cmd_restage, 'prepare': cmd_prepare, 'score': cmd_score, 'gate': cmd_gate, 'batches': cmd_batches}[a.cmd](a)


if __name__ == '__main__':
    main()
