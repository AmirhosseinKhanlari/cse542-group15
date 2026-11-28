"""Feasibility gate for a Mantis-MST port: exact complete-graph MST (rooted at the all-zero class) over the exact
color classes of the 1M staged bitmaps; delta storage at Mantis widths vs the RRR-63 class-table estimate."""
import json, math, sys
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
stage = sys.argv[1]; man = json.load(open(f'{stage}/stage.json')); N = 1_000_000; RC = 64512
out = []
for fs in ('A', 'B'):
    counts = np.array(man['feature_sets'][fs]['bin_counts']); off = np.r_[0, np.cumsum(counts)]; T = int(off[-1])
    m = np.load(f"{stage}/{man['files'][fs + '_reference']}", mmap_mode='r')
    # Exact classes: identical token postings (via exact row-chunk fingerprint of membership, verified below by Gram).
    gram = np.zeros((T, T), np.float64); tok = np.zeros(T, np.int64)
    for a in range(0, N, 65536):
        b = np.asarray(m[a:a + 65536]).astype(np.int64)
        X = np.zeros((len(b), T), np.float32)
        X[np.arange(len(b))[:, None], b + off[:-1]] = 1.0
        gram += (X.T @ X).astype(np.float64); tok += X.sum(axis=0).astype(np.int64)
    nz = np.flatnonzero(tok)
    G = gram[np.ix_(nz, nz)]; d = np.diag(G)
    ham = d[:, None] + d[None, :] - 2 * G
    # tokens with identical postings have Hamming 0 -> one class (exact: Hamming 0 iff equal sets)
    cls = -np.ones(len(nz), int); reps = []
    for i in range(len(nz)):
        if cls[i] < 0:
            same = np.flatnonzero(ham[i] == 0); cls[same] = len(reps); reps.append(i)
    reps = np.array(reps); H = ham[np.ix_(reps, reps)]; size = d[reps]; C = len(reps)
    W = np.zeros((C + 1, C + 1)); W[:C, :C] = H; W[C, :C] = size; W[:C, C] = size   # node C = empty root
    W[W == 0] = 0  # distinct classes never have weight 0 except the diagonal
    mst = minimum_spanning_tree(W).toarray(); total = int(round(mst.sum()))
    root_edges = int(((mst[C, :] > 0) | (mst[:, C] > 0)).sum())
    w_global, w_local, w_parent = math.ceil(math.log2(N)), math.ceil(math.log2(RC)), math.ceil(math.log2(C + 1))
    mst_bits_global = total * w_global + C * w_parent + (total + C)          # deltas + parents + boundary bit vector
    mst_bits_local = total * w_local + C * w_parent + (total + C)
    out.append({'fs': fs, 'classes': C, 'tokens_nonempty': int(len(nz)), 'mst_total_weight': total,
                'mst_root_children': root_edges, 'sum_class_sizes': int(size.sum()),
                'mst_bits_per_row_global_width': round(mst_bits_global / N, 1),
                'mst_bits_per_row_chunk_local_width': round(mst_bits_local / N, 1),
                'delta_positions_per_row': round(total / N, 2)})
    print(json.dumps(out[-1]), flush=True)
