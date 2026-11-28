"""Analysis of a pilot (or full) run from its stored fold arrays only (no RF refits, no retrieval reruns).

    python experiments/android-historical-similarity/scripts/analyze_pilot.py --run ~/data/android-hsim/pilot_YYYYMMDD \
        [--permutations 100] [--bootstrap 1000]

Writes RUN/analysis.json: capped (primary) and uncapped (sensitivity) reports, and a fold/systems summary.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsim.analysis import analyze  # noqa: E402


def load(run):
    folds, infos = {}, {}
    for npz in sorted((run / 'folds').glob('*.npz')):
        with np.load(npz) as z:
            folds[npz.stem] = {k: z[k] for k in z.files}
        infos[npz.stem] = json.loads(npz.with_suffix('.json').read_text())
    return folds, infos


def fold_summary(infos):
    out = {}
    for name, i in infos.items():
        row = {k: i[k] for k in ('train_apps', 'train_flows', 'train_adware_apps', 'query_apps', 'queries', 'features_binned', 'seconds')}
        row['rf_fit_seconds'] = i.get('rf', {}).get('fit_seconds')
        row['rf_weighted_fit_seconds'] = i.get('rf_weighted', {}).get('fit_seconds')
        row['rf_tree_array_bytes'] = i.get('rf', {}).get('tree_array_bytes')
        row['python_maxrss_bytes'] = i['python_maxrss_bytes']
        for v in ('capped', 'uncapped'):
            c = i[v]
            q, b = c.get('rust_query', {}), c.get('rust_build', {})
            row[v] = {'cap': c['cap'], 'rows': c['rows'], 'eligible': c['eligible'], 'excluded': c['excluded'],
                      'distinct_quantiles': c['distinct_quantiles'], 'distinct_by_class_median': c['distinct_by_class_median'],
                      'index_file_bytes': int(q.get('index_file_bytes', -1)), 'query_ns': int(q.get('query_ns', -1)),
                      'queries_per_s': float(q.get('queries_per_s', 'nan')),
                      'query_max_rss_bytes': q.get('max_rss_bytes'), 'build_max_rss_bytes': b.get('max_rss_bytes'),
                      'build_wall_seconds': b.get('wall_seconds'), 'oracle_check': c.get('oracle_check'),
                      'retrieval_seconds': c['retrieval_seconds']}
            if 'compressed' in c:
                cq, cb = c['compressed']['query'], c['compressed']['build']
                row[v]['compressed'] = {'maxima_equal': c['compressed']['maxima_equal'], 'valid_equal': c['compressed']['valid_equal'],
                                        'index_file_bytes': int(cq['index_file_bytes']), 'query_ns': int(cq['query_ns']),
                                        'queries_per_s': float(cq['queries_per_s']), 'query_max_rss_bytes': cq.get('max_rss_bytes'),
                                        'build_max_rss_bytes': cb.get('max_rss_bytes'), 'groups': int(cq['groups'])}
                row[v]['plain_groups'] = int(q['groups'])
        out[name] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--permutations', type=int, default=100)
    ap.add_argument('--bootstrap', type=int, default=1000)
    a = ap.parse_args()
    run = Path(a.run).expanduser()
    folds, infos = load(run)
    if len(folds) != 25:
        raise SystemExit(f'expected 25 folds, found {len(folds)}')
    t = time.perf_counter()
    rep = {'folds': fold_summary(infos)}
    rep['capped'] = analyze(folds, 'capped', permutations=a.permutations, bootstrap=a.bootstrap)
    rep['uncapped'] = analyze(folds, 'uncapped', permutations=0, bootstrap=a.bootstrap)
    rep['analysis_seconds'] = time.perf_counter() - t
    (run / 'analysis.json').write_text(json.dumps(rep, indent=1, default=float))
    print(f'wrote {run / "analysis.json"} in {rep["analysis_seconds"]:.0f}s')


if __name__ == '__main__':
    main()
