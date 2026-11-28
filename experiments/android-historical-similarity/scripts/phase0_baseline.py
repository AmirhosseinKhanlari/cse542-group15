"""Phase 0: verify the saved RF baseline without reopening the reserved final test, reproduce the RF exactly,
and record scikit-learn bootstrap / sample_weight behaviour and the app-weighted control's weights.

    python experiments/android-historical-similarity/scripts/phase0_baseline.py \
        --data <shared checkout>/data-cleaning/output/flows_sorted.parquet \
        --saved-results <shared checkout>/results --out ~/data/android-hsim/phase0_YYYYMMDD

1. The saved v1-replay metrics (75.05 / 53.44 / 33.06 / 40.85%) are recomputed from the per-batch confusion
   matrices in results/app_disjoint.json. v1 replay contains the reserved final test, so the flows themselves
   are not re-read (CSE542_ALLOW_FINAL_TEST stays unset).
2. The 579-capture training group is loaded (guarded) and checked against the saved counts.
3. The saved model (results/app_disjoint.joblib, a trusted artifact of this repository) scores every flow of
   the validation group; it is then freed. A new RF with the baseline settings is trained (n_jobs=4) and must
   give bit-identical probabilities on the same flows.
4. Per-flow probabilities, app IDs, flow IDs and labels go to OUT/validation_predictions.npz (outside Git);
   the decision threshold of the reproduced metrics is the default rule P(adware) > 0.5.
"""
import argparse
import gc
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsim import guard  # noqa: E402
from hsim.data import load_group  # noqa: E402
from hsim.rf import app_weights, fit_rf, proba, tree_bytes  # noqa: E402


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def maxrss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def verify_saved(results):
    full = json.loads((results / 'app_disjoint.json').read_text())
    summ = json.loads((results / 'app_disjoint_summary.json').read_text())
    cm = np.zeros((2, 2), dtype=np.int64)
    flows = 0
    for b in full['batches']:
        cm += np.asarray(b['confusion_matrix'], dtype=np.int64)
        flows += b['flows']
    (tn, fp), (fn, tp) = cm
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    rec_ = {'replay_flows_from_batches': int(flows), 'confusion_matrix_from_batches': cm.tolist(),
            'accuracy': float((tp + tn) / cm.sum()), 'precision': float(prec), 'recall': float(rec),
            'f1': float(2 * prec * rec / (prec + rec))}
    checks = {
        'confusion_matrix_matches_summary': cm.tolist() == summ['confusion_matrix'],
        'metrics_match_summary': all(abs(rec_[k] - summ[k]) < 1e-12 for k in ('accuracy', 'precision', 'recall', 'f1')),
        'training_485936_579': (summ['training']['flows'], summ['training']['apps']) == (485936, 579),
        'replay_1132166_1225': (summ['replay']['flows'], summ['replay']['apps']) == (1132166, 1225),
        'rounded_75.05_53.44_33.06_40.85': [round(100 * rec_[k], 2) for k in ('accuracy', 'precision', 'recall', 'f1')] == [75.05, 53.44, 33.06, 40.85],
        'n_estimators_100_seed_42': (full['n_estimators'], full['random_state']) == (100, 42),
        'feature_count_57': len(full['feature_names']) == 57,
    }
    return {'files': {n: sha256(results / n) for n in ('app_disjoint.json', 'app_disjoint_summary.json')},
            'recomputed': rec_, 'checks': checks, 'feature_names': full['feature_names'],
            'partition_signature': full['partition_signature'],
            'model_training_seconds': full['model_training_seconds'], 'model_bytes': summ.get('model_bytes')}


def sklearn_behaviour():
    """Bootstrap draws ignore sample_weight; max_samples=int(n) draws exactly what None draws."""
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5)).astype(np.float32)
    y = (X[:, 0] + rng.normal(size=400) > 0).astype(int)
    a = RandomForestClassifier(n_estimators=20, random_state=42).fit(X, y)
    b = RandomForestClassifier(n_estimators=20, random_state=42, max_samples=400).fit(X, y)
    c = RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=4).fit(X, y)
    w = rng.uniform(0.5, 2.0, size=400)
    d = RandomForestClassifier(n_estimators=20, random_state=42, max_samples=400).fit(X, y, sample_weight=w)
    e = RandomForestClassifier(n_estimators=20, random_state=42, max_samples=400).fit(X, y, sample_weight=w * 3.7)
    same = lambda m1, m2: bool(np.array_equal(m1.predict_proba(X), m2.predict_proba(X)))
    # Same bootstrap indices regardless of weights: per-tree draws come from the tree's own random_state.
    from sklearn.ensemble._forest import _generate_sample_indices
    idx_same = all(np.array_equal(_generate_sample_indices(t1.random_state, 400, 400), _generate_sample_indices(t2.random_state, 400, 400))
                   for t1, t2 in zip(a.estimators_, d.estimators_))
    return {'max_samples_int_n_equals_none': same(a, b), 'n_jobs_4_equals_1': same(a, c),
            'weighted_uses_same_bootstrap_indices': idx_same, 'weighted_differs_from_unweighted': not same(b, d),
            'weight_scale_invariant': same(d, e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--saved-results', required=True)
    ap.add_argument('--groups', default=str(Path(__file__).resolve().parents[3] / 'splits/app_groups_v3.json'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-jobs', type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=False)
    results = Path(a.saved_results)
    import sklearn
    rep = {'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'python': platform.python_version(),
           'sklearn': sklearn.__version__, 'numpy': np.__version__, 'platform': platform.platform(),
           'data_sha256': None, 'groups_sha256': sha256(a.groups)}
    rep['saved'] = verify_saved(results)
    rep['sklearn_behaviour'] = sklearn_behaviour()
    guard(1.0)
    t = time.perf_counter()
    tr, groups = load_group(a.data, a.groups, 'training')
    rep['load_training_seconds'] = time.perf_counter() - t
    rep['training'] = {'flows': len(tr), 'apps': len(tr.app_ids), 'benign_flows': int((tr.y == 0).sum()),
                       'adware_flows': int((tr.y == 1).sum()), 'adware_apps': int((tr.app_label == 1).sum()),
                       'packages': len(set(tr.app_package)), 'nonfinite_cells': int((~np.isfinite(tr.X)).sum())}
    w = app_weights(tr.app)
    rep['app_weights'] = {'min': float(w.min()), 'max': float(w.max()), 'mean': float(w.mean()),
                          'effective_sample_size': float(w.sum() ** 2 / (w ** 2).sum()),
                          'adware_weight_share': float(w[tr.y == 1].sum() / w.sum()),
                          'adware_flow_share': float((tr.y == 1).mean()),
                          'max_samples_int': len(tr)}
    va, _ = load_group(a.data, a.groups, 'validation')
    rep['validation'] = {'flows': len(va), 'apps': len(va.app_ids), 'adware_flows': int((va.y == 1).sum())}
    # Saved model.
    import joblib
    guard(1.5)
    t = time.perf_counter()
    saved = joblib.load(results / 'app_disjoint.joblib')
    rep['saved_model'] = {'load_seconds': time.perf_counter() - t, 'class': type(saved).__name__,
                          'params': {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in saved.model.get_params().items()},
                          'feature_names_match': list(saved.feature_names) == rep['saved']['feature_names'],
                          'training_rows': saved.training_rows,
                          'tree_nodes': int(sum(e.tree_.node_count for e in saved.model.estimators_)),
                          'tree_array_bytes': tree_bytes(saved.model),
                          'app_partition_signature_matches_results': getattr(saved, 'app_partition_signature', None) == rep['saved']['partition_signature']}
    p_saved = proba(saved.model, va.X)
    p_saved_train_sample = proba(saved.model, tr.X[:: 97])
    rep['rss_after_saved_model_bytes'] = maxrss()
    del saved
    gc.collect()
    # Reproduction.
    guard(1.5)
    model, info = fit_rf(tr.X, tr.y, n_jobs=a.n_jobs)
    p_new = proba(model, va.X)
    rep['reproduced'] = dict(info, tree_array_bytes=tree_bytes(model),
                             validation_probabilities_identical=bool(np.array_equal(p_new, p_saved)),
                             training_sample_probabilities_identical=bool(np.array_equal(proba(model, tr.X[:: 97]), p_saved_train_sample)),
                             max_abs_difference=float(np.abs(p_new - p_saved).max()),
                             tree_nodes_equal=info['tree_nodes'] == rep['saved_model']['tree_nodes'])
    y = va.y
    flag = p_new > 0.5
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
    rep['validation_at_0.5_exploratory'] = {'confusion_matrix': [[tn, fp], [fn, tp]],
                                            'note': 'validation was used historically to choose the model and the 0.20 threshold; '
                                                    'reported only as a reproduction record, not as an evaluation'}
    np.savez_compressed(out / 'validation_predictions.npz', flow_id=va.flow_id, app=va.app, app_ids=np.array(va.app_ids),
                        y=va.y, p_saved=p_saved, p_reproduced=p_new, threshold=np.float64(0.5))
    rep['python_maxrss_bytes'] = maxrss()
    rep['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    (out / 'phase0.json').write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps({k: rep[k] for k in ('training', 'reproduced', 'sklearn_behaviour')}, indent=2, default=str))
    print(json.dumps(rep['saved']['checks'], indent=2))


if __name__ == '__main__':
    main()
