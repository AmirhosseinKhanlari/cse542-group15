"""Focused probe: sklearn RandomForest size on staged CESNET FS-B bins (M2 stage), APP vs CATEGORY labels.

Indicative only: 4 trees, one seed, int8 bins cast to float32 (not raw floats), accuracy on the 2,000 staged
W-41 queries. Writes JSON lines to stdout. See docs/plans/pipeline-ablation-architecture.md, appendix A.

    python -I rf_capacity_probe.py ~/data/cesnet-tls22/runs/m2_stage > rf_capacity.jsonl
"""
import json, pickle, resource, sys, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier

stage = sys.argv[1]
X_all = np.load(f'{stage}/B_reference.i8.npy', mmap_mode='r')          # hash-rank order = W-40 random sample
L_all = np.load(f'{stage}/labels_reference.i16.npy', mmap_mode='r')    # [APP, CATEGORY]
Xq = np.load(f'{stage}/B_queries.i8.npy').astype(np.float32)
Lq = np.load(f'{stage}/labels_queries.i16.npy')
runs = [(25_000, 0, {}), (25_000, 1, {}), (100_000, 0, {}), (100_000, 1, {}),
        (100_000, 0, {'min_samples_leaf': 5}), (100_000, 0, {'min_samples_leaf': 20}),
        (100_000, 0, {'max_leaf_nodes': 2048})]
for n, col, params in runs:
    X = np.asarray(X_all[:n], dtype=np.float32)
    y = np.asarray(L_all[:n, col])
    rf = RandomForestClassifier(n_estimators=4, random_state=42, n_jobs=1, **params)
    t = time.perf_counter(); rf.fit(X, y); fit = time.perf_counter() - t
    pk = len(pickle.dumps(rf, protocol=5))
    print(json.dumps({'rows': n, 'task': ('APP', 'CATEGORY')[col], 'params': params, 'classes': int(len(rf.classes_)),
                      'trees': 4, 'fit_s': round(fit, 2),
                      'mean_nodes_per_tree': float(np.mean([e.tree_.node_count for e in rf.estimators_])),
                      'value_bytes_per_tree': sum(e.tree_.value.nbytes for e in rf.estimators_) // 4,
                      'pickle_bytes_per_tree': pk // 4, 'extrapolated_100_trees_MB': round(pk / 4 * 100 / 1e6, 1),
                      'w41_query_accuracy_2000': round(float((rf.predict(Xq) == Lq[:, col]).mean()), 3)}), flush=True)
print(json.dumps({'ru_maxrss_MiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}))
