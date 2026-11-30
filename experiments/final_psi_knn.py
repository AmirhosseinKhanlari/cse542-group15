"""Pre-registered offline analysis `analysis_psi_knn` (configs/bench/preregistration.yaml): does kNN familiarity (d1)
carry information about classification degradation beyond PSI? Threshold-free; nothing is fitted on STREAM except the
cross-validated regressions themselves (leave one STREAM day out).

Inputs, from a final_collect collection: passive Rk (FAISS) cells, S0 = `e4-retrieval` repeat 0 and S1 =
`e4-retrieval-s1` folds 0-4. Per batch: events.jsonl signals (psi_k, psi_mean, psi_max, uncertain, knn_d1_mean,
knn_d1_p90), evaluation_batches.npz (evaluation-only error), familiarity_d1.npy. The kNN share predictor (share of
flows with d1 above the CAL 0.99 quantile of d1) needs CAL d1, which the cells do not record. It is reconstructed by
`experiments.final_cal_d1` (validated byte-identical on STREAM). Without that file the share predictor is reported as
missing and the other predictors still run.

Batch level, per workload: target = evaluation-only error rate per batch. Predictor sets
  psi      = psi_k, psi_mean, psi_max
  knn      = knn_d1_mean, knn_d1_p90, d1_share_above_cal_q99
  psi+knn  = both
each without and with `uncertain` (the max-probability uncertainty share, B1's own signal), plus `maxprob` alone.
OLS on standardized predictors, leave-one-day-out CV over the 7 STREAM days; out-of-fold R2 and AUROC of the out-of-fold
prediction for (S0) worst-decile batches by error and (S1) post-onset batches. CIs: day-block bootstrap (S0; 1,000);
S1 per fold plus a fold bootstrap of the mean (1,000). Primary contrast: psi+knn - psi.
Flow level (needs workload labels): AUROC of d1, of 1 - max_probability, and of both combined (logistic, leave one day
out) for misclassification on evaluation-only rows; day-block bootstrap with 200 resamples.

    python -m experiments.final_psi_knn --collection results/final-evaluation/collected \
        --cal-d1 results/final-evaluation/cal-d1 --workloads results/final-evaluation/workloads \
        --out results/final-evaluation/tables
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

PSI = ['psi_k', 'psi_mean', 'psi_max']
KNN = ['knn_d1_mean', 'knn_d1_p90', 'd1_share_above_cal_q99']
SETS = {'psi': PSI, 'knn': KNN, 'psi+knn': PSI + KNN}
N_BOOT, N_BOOT_FLOW, SEED = 1000, 200, 0


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, dtype=bool)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def r2(y, p):
    sst = float(((y - y.mean()) ** 2).sum())
    return 1 - float(((y - p) ** 2).sum()) / sst if sst > 0 else None


def lodo_ols(X, y, day):
    pred = np.full(len(y), np.nan)
    for d in np.unique(day):
        tr, te = day != d, day == d
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1
        A = np.column_stack([np.ones(tr.sum()), (X[tr] - mu) / sd])
        beta, *_ = np.linalg.lstsq(A, y[tr], rcond=None)
        pred[te] = np.column_stack([np.ones(te.sum()), (X[te] - mu) / sd]) @ beta
    return pred


def find_cells(collection, s0_repeat=0):
    cells = {}
    for col in Path(collection).glob('*/collection.json'):
        rep = json.loads(col.read_text())
        for job_id, rec in rep['jobs'].items():
            if not job_id.startswith('Rk-') or rec.get('outcome') not in ('verified', 'envelope_verified'):
                continue
            cell = col.parent / 'attempts' / job_id / str(rec['attempt']) / 'results' / rec['cell_id']
            run = json.loads((cell / 'run.json').read_text())
            matrix, axes = run['cell']['matrix'], run['cell']['axes']
            if matrix == 'e4-retrieval' and axes.get('run.repeat', 0) == s0_repeat:
                cells[('S0', run['reproducibility']['workload']['workload_id'])] = (cell, run)
            elif matrix == 'e4-retrieval-s1':
                cells[('S1', run['reproducibility']['workload']['workload_id'])] = (cell, run)
    return cells


def batch_table(cell, run, cal_q99):
    ev = [json.loads(x) for x in (cell / 'events.jsonl').read_text().splitlines()]
    sig = {e['t']: (e.get('signals') or {}, e.get('segment')) for e in ev}
    b = np.load(cell / 'evaluation_batches.npz')
    t, rows, er, ec = b['t'], b['rows'], b['evaluation_rows'], b['evaluation_correct']
    d1 = np.load(cell / 'familiarity_d1.npy')
    offs = np.concatenate([[0], np.cumsum(rows)])
    out = {k: [] for k in PSI + KNN + ['uncertain', 'error', 'day', 'eval_rows']}
    for i, ti in enumerate(t):
        s, day = sig[int(ti)]
        seg = d1[offs[i]:offs[i + 1]]
        valid = seg[seg >= 0]
        for k in PSI + ['knn_d1_mean', 'knn_d1_p90', 'uncertain']:
            out[k].append(s.get(k))
        out['d1_share_above_cal_q99'].append(float((valid > cal_q99).mean()) if cal_q99 is not None and len(valid)
                                             else None)
        out['error'].append(1 - ec[i] / er[i] if er[i] else None)
        out['day'].append(day)
        out['eval_rows'].append(int(er[i]))
    return out


def analyse_workload(scenario, wid, cell, run, cal):
    q99 = (cal or {}).get('cal_all_flows', {}).get('d1_q99')
    tab = batch_table(cell, run, q99)
    keep = np.array([e is not None and all(tab[k][i] is not None for k in PSI + ['knn_d1_mean', 'knn_d1_p90', 'uncertain'])
                     for i, e in enumerate(tab['error'])])
    y = np.array([e for e, k in zip(tab['error'], keep) if k], dtype=float)
    day = np.array(tab['day'], dtype=object)[keep]
    if scenario == 'S0':
        target = y >= np.quantile(y, 0.9)
        target_def = 'worst-decile batches by evaluation-only error'
    else:
        onset = run['reproducibility']['config']['workload']['spec']
        from pipeline.workload import spec as spec_mod
        onset_day = spec_mod.load(onset)['scenario']['onset_day']
        target = np.array([str(d) >= onset_day for d in day])
        target_def = f'post-onset batches (day >= {onset_day})'
    preds, rows = {}, []
    for name, cols in list(SETS.items()) + [('maxprob', [])]:
        for with_mp in ((False, True) if name != 'maxprob' else (True,)):
            use = cols + (['uncertain'] if with_mp else [])
            if 'd1_share_above_cal_q99' in use and q99 is None:
                rows.append({'scenario': scenario, 'workload_id': wid, 'model': name, 'with_maxprob': with_mp,
                             'predictors': '+'.join(use), 'status': 'missing: CAL d1 q0.99 not available'})
                continue
            X = np.array([[tab[c][i] for c in use] for i in np.flatnonzero(keep)], dtype=float)
            p = lodo_ols(X, y, day)
            preds[(name, with_mp)] = p
            rows.append({'scenario': scenario, 'workload_id': wid, 'model': name, 'with_maxprob': with_mp,
                         'predictors': '+'.join(use), 'status': 'ok', 'batches': len(y), 'days': len(set(day)),
                         'r2_oof': r2(y, p), 'auroc_oof': auroc(target, p), 'target': target_def,
                         'cal_d1_q99': q99})
    # day-block bootstrap for S0 (resample whole days); S1 CIs come from the fold bootstrap
    rng = np.random.default_rng(SEED)
    days = sorted(set(day.tolist()), key=str)
    idx_by_day = {d: np.flatnonzero(day == d) for d in days}
    boots = [np.concatenate([idx_by_day[d] for d in rng.choice(days, len(days))]) for _ in range(N_BOOT)]
    for r in rows:
        if r['status'] != 'ok' or scenario != 'S0':
            continue
        p = preds[(r['model'], r['with_maxprob'])]
        a = [auroc(target[ix], p[ix]) for ix in boots]
        q = [r2(y[ix], p[ix]) for ix in boots]
        a, q = [v for v in a if v is not None], [v for v in q if v is not None]
        r.update(auroc_ci95_lo=float(np.quantile(a, 0.025)), auroc_ci95_hi=float(np.quantile(a, 0.975)),
                 r2_ci95_lo=float(np.quantile(q, 0.025)), r2_ci95_hi=float(np.quantile(q, 0.975)),
                 ci_method=f'day-block bootstrap ({N_BOOT}, seed {SEED}) over out-of-fold predictions')
    contrasts = []
    for with_mp in (False, True):
        a, b = preds.get(('psi+knn', with_mp)), preds.get(('psi', with_mp))
        if a is None or b is None:
            contrasts.append({'scenario': scenario, 'workload_id': wid, 'with_maxprob': with_mp,
                              'contrast': 'psi+knn - psi', 'status': 'missing'})
            continue
        rec = {'scenario': scenario, 'workload_id': wid, 'with_maxprob': with_mp, 'contrast': 'psi+knn - psi',
               'status': 'ok', 'd_r2': r2(y, a) - r2(y, b), 'd_auroc': (auroc(target, a) or np.nan) - (auroc(target, b) or np.nan)}
        if scenario == 'S0':
            da = [auroc(target[ix], a[ix]) - auroc(target[ix], b[ix]) for ix in boots
                  if auroc(target[ix], a[ix]) is not None]
            dq = [r2(y[ix], a[ix]) - r2(y[ix], b[ix]) for ix in boots]
            rec.update(d_auroc_ci95_lo=float(np.quantile(da, 0.025)), d_auroc_ci95_hi=float(np.quantile(da, 0.975)),
                       d_r2_ci95_lo=float(np.quantile(dq, 0.025)), d_r2_ci95_hi=float(np.quantile(dq, 0.975)),
                       ci_method=f'paired day-block bootstrap ({N_BOOT})')
        contrasts.append(rec)
    return rows, contrasts


def flow_level(scenario, wid, cell, run, workloads):
    root = Path(workloads) / wid if workloads else None
    if not root or not (root / 'manifest.json').exists():
        return [{'scenario': scenario, 'workload_id': wid, 'status': 'missing: workload labels not rebuilt'}]
    from pipeline.workload.reader import EvaluationLabels, Workload
    task = run['reproducibility']['config']['model']['task']
    lab = EvaluationLabels(Workload(root, verify=False), task)
    pred = np.load(cell / 'predictions.npy')
    uid = np.load(cell / 'row_uid.npy')
    n = len(pred)
    if not np.array_equal(uid, np.asarray(lab.row_uid)[:n]):
        return [{'scenario': scenario, 'workload_id': wid, 'status': 'missing: row_uid mismatch with rebuilt labels'}]
    ev = ~np.asarray(lab.eligible)[:n].astype(bool)
    d1 = np.load(cell / 'familiarity_d1.npy').astype(float)[:n]
    mp = np.load(cell / 'max_probability.npy')[:n]
    ok = ev & (d1 >= 0)
    wrong = (pred != np.asarray(lab.y)[:n])[ok]
    day = np.asarray(lab.day, dtype=object)[:n][ok]
    s_d1, s_mp = d1[ok], 1 - mp[ok]
    from sklearn.linear_model import LogisticRegression
    comb = np.full(len(wrong), np.nan)
    X = np.column_stack([s_d1, s_mp])
    for d in np.unique(day):
        tr, te = day != d, day == d
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1
        m = LogisticRegression(max_iter=200).fit((X[tr] - mu) / sd, wrong[tr])
        comb[te] = m.decision_function((X[te] - mu) / sd)
    rng = np.random.default_rng(SEED)
    days = sorted(set(day.tolist()), key=str)
    by = {d: np.flatnonzero(day == d) for d in days}
    boots = [np.concatenate([by[d] for d in rng.choice(days, len(days))]) for _ in range(N_BOOT_FLOW)]
    out = []
    for name, s in (('d1', s_d1), ('1-max_probability', s_mp), ('d1+maxprob (logistic, LODO)', comb)):
        b = [auroc(wrong[ix], s[ix]) for ix in boots]
        b = [v for v in b if v is not None]
        out.append({'scenario': scenario, 'workload_id': wid, 'score': name, 'status': 'ok', 'flows': int(ok.sum()),
                    'misclassified_share': float(wrong.mean()), 'auroc': auroc(wrong, s),
                    'auroc_ci95_lo': float(np.quantile(b, 0.025)), 'auroc_ci95_hi': float(np.quantile(b, 0.975)),
                    'ci_method': f'day-block bootstrap ({N_BOOT_FLOW}, seed {SEED})'})
    return out


def write(path, rows):
    keys = sorted({k for r in rows for k in r})
    first = [k for k in ('scenario', 'workload_id', 'model', 'with_maxprob', 'contrast', 'score', 'status') if k in keys]
    keys = first + [k for k in keys if k not in first]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval='NA')
        w.writeheader()
        for r in rows:
            w.writerow({k: 'NA' if r.get(k) is None else r[k] for k in keys})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--collection', default='results/final-evaluation/collected')
    ap.add_argument('--cal-d1', default='results/final-evaluation/cal-d1')
    ap.add_argument('--workloads', default='results/final-evaluation/workloads')
    ap.add_argument('--out', default='results/final-evaluation/tables')
    ap.add_argument('--no-flow', action='store_true')
    ap.add_argument('--s0-repeat', type=int, default=0, help='pre-registered: 0 (repeats are byte-identical)')
    a = ap.parse_args(argv)
    batch, contrasts, flows, cal_rows = [], [], [], []
    cells = find_cells(a.collection, a.s0_repeat)
    for (scenario, wid), (cell, run) in sorted(cells.items()):
        cal_path = Path(a.cal_d1) / f'{wid}.json'
        cal = json.loads(cal_path.read_text()) if cal_path.exists() else None
        cal_rows.append({'scenario': scenario, 'workload_id': wid, 'source_cell': run['cell']['cell_id'],
                         'status': 'ok' if cal else 'missing', **({'d1_q99_cal_all': cal['cal_all_flows']['d1_q99'],
                                                                   'd1_q99_cal_null_windows': cal['cal_null_windows']['d1_q99'],
                                                                   'cal_flows': cal['cal_all_flows']['flows'],
                                                                   'validated_stream_flows': cal['validation']['stream_flows_checked']}
                                                                  if cal else {})})
        r, c = analyse_workload(scenario, wid, cell, run, cal)
        batch += r
        contrasts += c
        if not a.no_flow:
            flows += flow_level(scenario, wid, cell, run, a.workloads)
    s1 = [c for c in contrasts if c['scenario'] == 'S1' and c['status'] == 'ok']
    rng = np.random.default_rng(SEED)
    for with_mp in (False, True):
        vals = np.array([c['d_auroc'] for c in s1 if c['with_maxprob'] == with_mp], dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            bm = [rng.choice(vals, len(vals)).mean() for _ in range(N_BOOT)]
            contrasts.append({'scenario': 'S1', 'workload_id': 'all folds', 'with_maxprob': with_mp,
                              'contrast': 'psi+knn - psi', 'status': 'ok', 'folds': len(vals),
                              'd_auroc': float(vals.mean()), 'd_auroc_ci95_lo': float(np.quantile(bm, 0.025)),
                              'd_auroc_ci95_hi': float(np.quantile(bm, 0.975)),
                              'ci_method': f'fold bootstrap of the mean ({N_BOOT})'})
    out = Path(a.out) / 'summary'
    write(out / 'psi_knn_batch.csv', batch)
    write(out / 'psi_knn_contrast.csv', contrasts)
    write(out / 'psi_knn_flow.csv', flows)
    write(out / 'psi_knn_cal_d1.csv', cal_rows)
    print(json.dumps({'workloads': len(cells), 'batch_rows': len(batch), 'contrasts': len(contrasts),
                      'flow_rows': len(flows), 'cal_d1_available': sum(r['status'] == 'ok' for r in cal_rows)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
