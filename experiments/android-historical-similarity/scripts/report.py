"""Render the pilot tables (Markdown) and a compact evidence JSON from analysis.json, the fold infos,
full_estimate.json and (optionally) systems.json. Figures in RESULTS.md are copied from this output.

    python experiments/android-historical-similarity/scripts/report.py --run ~/data/android-hsim/pilot_YYYYMMDD \
        [--systems ~/data/android-hsim/systems_YYYYMMDD/systems.json] --out experiments/android-historical-similarity/evidence/pilot_YYYYMMDD
"""
import argparse
import json
from pathlib import Path

MODELS = ('RF', 'RF_app_weighted', 'M0', 'M1', 'M2')


def pct(x, d=2):
    return f'{100 * x:.{d}f}%'


def f4(x):
    return f'{x:.4f}'


def ci(c, k, scale=1.0, d=4):
    lo, hi = c[k]
    return f'[{lo * scale:.{d}f}, {hi * scale:.{d}f}]'


def flow_table(r):
    rows = ['| Model | PR-AUC | Log-loss | Brier | Recall @ precision ≥ 0.80 | Recall @ 0.5 | Precision @ 0.5 | FPR @ 0.5 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for m in MODELS:
        if m in r['flow']:
            x = r['flow'][m]
            rows.append(f"| {m} | {f4(x['pr_auc'])} | {f4(x['log_loss'])} | {f4(x['brier'])} | {pct(x['recall_at_precision_0.80'])} | "
                        f"{pct(x['recall@0.5'])} | {pct(x['precision@0.5'])} | {pct(x['fpr@0.5'])} |")
    return '\n'.join(rows)


def delta_table(r):
    o, c = r['observed_deltas'], r['bootstrap_ci95']
    pairs = [('M2-M0', 'lift vs spline-only'), ('M1-M0', 'global max vs spline-only'), ('M2-M1', 'lift vs global max'),
             ('M0-RF', 'spline recalibration vs raw RF')]
    if 'RF_app_weighted-RF:pr_auc' in o:
        pairs.append(('RF_app_weighted-RF', 'app-weighted vs unweighted RF (raw)'))
    rows = ['| Difference | Meaning | ΔPR-AUC [95% app-bootstrap CI] | ΔLog-loss [CI] | ΔBrier [CI] | ΔRecall@P≥0.80 [CI] |',
            '| --- | --- | ---: | ---: | ---: | ---: |']
    for p, meaning in pairs:
        cells = [f"{o[f'{p}:{k}']:+.4f} {ci(c, f'{p}:{k}')}" for k in ('pr_auc', 'log_loss', 'brier', 'recall_at_precision_0.80')]
        rows.append(f'| {p} | {meaning} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(rows)


def app_table(r):
    rows = ['| Model | Macro adware-app recall | Adware-app detection rate (recall ≥ 0.5) | Mean benign-app FPR |', '| --- | ---: | ---: | ---: |']
    for m in MODELS:
        if m in r['app']:
            x = r['app'][m]
            rows.append(f"| {m} | {pct(x['macro_app_recall'])} | {pct(x['app_detection_rate'])} | {pct(x['mean_benign_app_fpr'])} |")
    a = r['app']['RF']
    rows.append(f"\nHeld-out apps: {a['adware_apps']} adware, {a['benign_apps']} benign (pooled over 5 outer folds).")
    return '\n'.join(rows)


def rescue_table(r):
    rows = ['| Rescue of RF-benign flows (thresholds from inner rows) | Recovered TPs (weighted) | Extra FPs (weighted) | Recovered TP per FP | Recall gain | Apps with recovered TPs | Top-1 / top-3 app share |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for k, name in (('lift', 'Lift (Model 2 p > 0.5)'), ('threshold', 'Lower RF threshold t′ (matched inner FP rate)')):
        x = r['rescue'][k]
        rows.append(f"| {name} | {x['recovered_tp']:.0f} | {x['extra_fp']:.0f} | {x['tp_per_fp']:.3f} | {pct(x['recall_gain'])} | "
                    f"{x['apps_with_recovered_tp']} | {pct(x['top_app_share'], 1)} / {pct(x['top3_app_share'], 1)} |")
    rows.append('\n| Outer fold | t′ | Inner lift extra-FP rate | Inner threshold extra-FP rate | Lift flags (unweighted) | Threshold flags (unweighted) |')
    rows.append('| --- | ---: | ---: | ---: | ---: | ---: |')
    for f in r['rescue_by_fold']:
        rows.append(f"| {f['outer']} | {f['t_matched']:.2f} | {pct(f['inner_lift_fp_rate'], 3)} | {pct(f['inner_threshold_fp_rate'], 3)} | "
                    f"{f['lift']['recovered_flags_unweighted']} | {f['threshold']['recovered_flags_unweighted']} |")
    rows.append('\n| Recall at the inner-matched FPR of RF@0.5 | Recall | FPR (outer) |')
    rows.append('| --- | ---: | ---: |')
    for k, x in r['recall_at_matched_fpr'].items():
        rows.append(f"| {k} | {pct(x['recall'])} | {pct(x['fpr'])} |")
    return '\n'.join(rows)


def lift_table(r):
    rows = [f"Selected τ per outer fold: {', '.join(f'{t:.2f}' for t in r['tau'])}.",
            f"L on outer queries: {pct(r['lift']['fraction_zero'], 1)} exactly 0; weighted mean {r['lift']['mean_by_class']['adware']:+.3f} (adware) vs "
            f"{r['lift']['mean_by_class']['benign']:+.3f} (benign); quantiles " + ', '.join(f'{k}: {v:+.2f}' for k, v in r['lift']['quantiles'].items()) + '.',
            '', '| Outer fold | τ | n_A | n_B | mean k_A | mean k_B | No support |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for s in r['support']:
        rows.append(f"| {s['outer']} | {s['tau']:.2f} | {s['n_A']} | {s['n_B']} | {s['k_A_mean']:.2f} | {s['k_B_mean']:.2f} | {pct(s['no_support_fraction'], 1)} |")
    return '\n'.join(rows)


def global_table(r):
    rows = ['| Outer fold | Queries | S_global = 1.0 | Distinct values | Ties (≥ 2 apps at max) | Median apps at max | No valid comparison | Median S_global |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for g in r['global']:
        rows.append(f"| {g['outer']} | {g['queries']} | {pct(g['fraction_equal_1'], 1)} | {g['distinct_values']} | {pct(g['tie_fraction'], 1)} | "
                    f"{g['median_apps_at_max']:.0f} | {pct(g['fraction_no_valid'], 1)} | {g['quantiles'].get('0.5', float('nan')):.3f} |")
    return '\n'.join(rows)


def perm_table(r):
    p = r['permutation']
    return '\n'.join([
        f"| Statistic (Model 2 − Model 0, outer) | Observed | Null 5% / 50% / 95% ({p['permutations']} label shuffles) | p |",
        '| --- | ---: | ---: | ---: |',
        f"| ΔLog-loss (lower is better) | {p['observed']['d_log_loss']:+.4f} | {p['null_quantiles_d_log_loss']['0.05']:+.4f} / {p['null_quantiles_d_log_loss']['0.5']:+.4f} / {p['null_quantiles_d_log_loss']['0.95']:+.4f} | {p['p_log_loss']:.3f} |",
        f"| ΔPR-AUC (higher is better) | {p['observed']['d_pr_auc']:+.4f} | {p['null_quantiles_d_pr_auc']['0.05']:+.4f} / {p['null_quantiles_d_pr_auc']['0.5']:+.4f} / {p['null_quantiles_d_pr_auc']['0.95']:+.4f} | {p['p_pr_auc']:.3f} |"])


def fold_table(folds):
    rows = ['| Fold | RF train apps (adware) | RF train flows | Queries (apps) | Cap C | Eligible A / B | Excluded A / B | Capped rows | Uncapped rows | RF fit s | Fold s |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name in sorted(folds, key=lambda n: (int(n[1]), n)):
        f = folds[name]
        c, u = f['capped'], f['uncapped']
        rows.append(f"| {name} | {f['train_apps']} ({f['train_adware_apps']}) | {f['train_flows']:,} | {f['queries']:,} ({f['query_apps']}) | {c['cap']} | "
                    f"{c['eligible']['adware']} / {c['eligible']['benign']} | {c['excluded']['adware']} / {c['excluded']['benign']} | {c['rows']:,} | {u['rows']:,} | "
                    f"{(f['rf_fit_seconds'] or 0):.0f} | {f['seconds']:.0f} |")
    return '\n'.join(rows)


def systems_pilot(folds):
    rows = ['| Fold | Variant | Backend | Index file bytes | Groups | Query peak RSS | Build peak RSS | Queries/s | Equal to plain |', '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for name, f in folds.items():
        for v in ('capped', 'uncapped'):
            c = f[v]
            if 'compressed' in c:
                rows.append(f"| {name} | {v} | plain (tokens) | {c['index_file_bytes']:,} | {c['plain_groups']} | {c['query_max_rss_bytes'] / 2**20:.1f} MiB | {c['build_max_rss_bytes'] / 2**20:.1f} MiB | {c['queries_per_s']:.0f} | — |")
                x = c['compressed']
                rows.append(f"| {name} | {v} | class-grouped RRR | {x['index_file_bytes']:,} | {x['groups']} | {x['query_max_rss_bytes'] / 2**20:.1f} MiB | {x['build_max_rss_bytes'] / 2**20:.1f} MiB | {x['queries_per_s']:.0f} | maxima {x['maxima_equal']}, valid {x['valid_equal']} |")
    oc = [(n, v, f[v]['oracle_check']) for n, f in folds.items() for v in ('capped', 'uncapped') if f[v].get('oracle_check')]
    ok = sum(1 for *_, o in oc if o['equal'])
    rows.append(f"\nNumPy-oracle cross-check: {ok} / {len(oc)} fold-variants identical ({oc[0][2]['queries'] if oc else 0} queries each).")
    qps = [f[v]['queries_per_s'] for f in folds.values() for v in ('capped', 'uncapped')]
    rss = [f[v]['query_max_rss_bytes'] for f in folds.values() for v in ('capped', 'uncapped') if f[v]['query_max_rss_bytes']]
    rows.append(f"Plain backend over all 50 fold-variants: {min(qps):.0f}–{max(qps):.0f} queries/s; query-process peak RSS {min(rss) / 2**20:.1f}–{max(rss) / 2**20:.1f} MiB.")
    py = max(f['python_maxrss_bytes'] for f in folds.values())
    rows.append(f"Python driver peak RSS (whole pilot, including RF fits): {py / 2**30:.2f} GiB.")
    return '\n'.join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--systems')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    run = Path(a.run).expanduser()
    an = json.loads((run / 'analysis.json').read_text())
    est = json.loads((run / 'full_estimate.json').read_text()) if (run / 'full_estimate.json').exists() else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md = ['# Pilot tables (generated by scripts/report.py; do not edit by hand)', '']
    for v in ('capped', 'uncapped'):
        r = an[v]
        md += [f'## {v} reference' + (' (primary)' if v == 'capped' else ' (sensitivity)'), '',
               f"{r['outer_queries']:,} outer queries from {r['outer_apps']} held-out apps; design-weighted flow metrics.", '',
               '### Flow-level metrics', '', flow_table(r), '', '### Differences', '', delta_table(r), '',
               '### App-level metrics (decision 0.5)', '', app_table(r), '', '### Lift and support', '', lift_table(r), '',
               '### Global-similarity control', '', global_table(r), '', '### Threshold-lowering control', '', rescue_table(r), '']
        if 'permutation' in r:
            md += ['### Permutation control', '', perm_table(r), '']
    md += ['## Folds', '', fold_table(an['folds']), '', '## Pilot systems', '', systems_pilot(an['folds']), '']
    if est:
        md += ['## Full out-of-fold estimate', '', '```json', json.dumps(est, indent=1), '```', '']
    if a.systems:
        s = json.loads(Path(a.systems).expanduser().read_text())
        md += ['## Full-reference systems (579 apps)', '', '```json', json.dumps({k: s[k] for k in ('reference', 'representations_bytes', 'rf_model')}, indent=1), '```', '']
        rows = ['| Reference | Rows | Backend | Mode | Index file | Index heap | Query peak RSS | Queries/s |', '| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |']
        for name, v in s['variants'].items():
            for layout in ('plain', 'rrr'):
                for mode in ('heap', 'mmap'):
                    q = v[f'{layout}_{mode}_query']
                    rows.append(f"| {name} | {v['rows']:,} | {layout} | {mode} | {int(q['index_file_bytes']) / 1e6:.2f} MB | {int(q['index_heap_bytes']) / 2**20:.2f} MiB | "
                                f"{q['max_rss_bytes'] / 2**20:.1f} MiB | {float(q['queries_per_s']):.0f} |")
            rows.append(f"| {name} | | build plain / rrr peak RSS | | {v['plain_build']['max_rss_bytes'] / 2**20:.1f} / {v['rrr_build']['max_rss_bytes'] / 2**20:.1f} MiB | | all backends identical: {v['all_backends_identical']} | |")
        md += rows + ['']
    (out / 'tables.md').write_text('\n'.join(md))
    compact = {v: {k: an[v][k] for k in an[v] if k not in ('tau_losses',)} for v in ('capped', 'uncapped')}
    compact['folds'] = an['folds']
    compact['analysis_seconds'] = an['analysis_seconds']
    (out / 'analysis_summary.json').write_text(json.dumps(compact, indent=1, default=float))
    if est:
        (out / 'full_estimate.json').write_text(json.dumps(est, indent=1))
    print(f'wrote {out / "tables.md"}')


if __name__ == '__main__':
    main()
