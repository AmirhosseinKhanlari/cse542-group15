"""Extrapolate the full out-of-fold (OOF) run from a pilot's measured fold timings and sizes.

    python experiments/android-historical-similarity/scripts/estimate_full.py --run ~/data/android-hsim/pilot_YYYYMMDD

Full OOF = every training flow is an outer query once and an inner query once per outer fold it trains.
RF fits do not depend on the query count, so they are reused from the pilot as measured. Retrieval and
storage scale with queries; the combiner/permutation analysis scales with inner rows.
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    a = ap.parse_args()
    run = Path(a.run).expanduser()
    man = json.loads((run / 'manifest.json').read_text())
    infos = {p.stem: json.loads(p.read_text()) for p in (run / 'folds').glob('*.json')}
    ana = json.loads((run / 'analysis.json').read_text()) if (run / 'analysis.json').exists() else None
    n = man['training_flows']
    rf = sum(i.get('rf', {}).get('fit_seconds', 0) + i.get('rf_weighted', {}).get('fit_seconds', 0) for i in infos.values())
    est = {'pilot_queries': sum(i['queries'] for i in infos.values()), 'rf_fit_seconds_total': rf}
    q_full = {'outer': n, 'inner': 0}
    for name, i in infos.items():
        if 'i' in name:
            q_full['inner'] += 0  # filled below from fold sizes
    # Inner query apps of outer fold o = its training apps; every training flow of fold o is an inner query.
    outer_train = {name: i['train_flows'] for name, i in infos.items() if 'i' not in name}
    q_full['inner'] = sum(outer_train.values())
    est['full_queries'] = q_full
    # Measured Rust query time per query (excludes index build and the NumPy oracle cross-check, which the
    # pilot's retrieval_seconds include); index builds are a fixed cost per fold, the same in the full run.
    per_q, build_s, stage_s = {}, {}, {}
    for v in ('capped', 'uncapped'):
        per_q[v] = sum(int(i[v]['rust_query']['query_ns']) for i in infos.values()) / 1e9 / sum(i['queries'] for i in infos.values())
        build_s[v] = sum(i[v]['rust_build']['wall_seconds'] for i in infos.values())
        stage_s[v] = sum(i[v]['retrieval_seconds'] for i in infos.values())
    est['rust_query_seconds_per_query'] = per_q
    est['index_build_seconds_total'] = build_s
    est['pilot_retrieval_stage_seconds_incl_build_and_oracle'] = stage_s
    total_q = q_full['outer'] + q_full['inner']
    est['retrieval_hours_full'] = {v: (per_q[v] * total_q + build_s[v]) / 3600 for v in per_q}
    apps = max(len(json.loads((run / 'manifest.json').read_text())['app_ids']), 1)
    est['stored_maxima_bytes_full'] = {'per_variant_uint8': total_q * apps, 'both_variants': 2 * total_q * apps}
    if ana:
        inner_rows_pilot = sum(i['queries'] for k, i in infos.items() if 'i' in k)
        est['analysis_seconds_pilot'] = ana['analysis_seconds']
        est['analysis_scale_factor_inner_rows'] = q_full['inner'] / inner_rows_pilot
        est['analysis_hours_full_linear'] = ana['analysis_seconds'] * est['analysis_scale_factor_inner_rows'] / 3600
    est['rf_hours'] = rf / 3600
    print(json.dumps(est, indent=1))
    (run / 'full_estimate.json').write_text(json.dumps(est, indent=1))


if __name__ == '__main__':
    main()
