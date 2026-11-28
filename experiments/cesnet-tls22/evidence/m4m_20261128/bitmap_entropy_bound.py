"""Zero-order entropy bound for per-bitmap lossless compression of the C (token) and D (color) bitmaps."""
import json, math, sys
import numpy as np
stage = sys.argv[1]
man = json.load(open(f'{stage}/stage.json'))
def hb(p):
    p = p[(p > 0) & (p < 1)]
    return float((-(p * np.log2(p) + (1 - p) * np.log2(1 - p))).sum())
for fs in ('A', 'B'):
    meta = man['feature_sets'][fs]; counts = np.array(meta['bin_counts']); off = np.r_[0, np.cumsum(counts)]
    path = f"{stage}/{man['files'][fs + '_reference']}"
    m = np.load(path, mmap_mode='r')[:1_000_000]
    n = len(m); tok = np.zeros(off[-1], np.int64)
    for a in range(0, n, 100_000):
        b = np.asarray(m[a:a + 100_000]).astype(np.int64)
        tok += np.bincount((b + off[:-1]).ravel(), minlength=off[-1])
    nonempty = tok[tok > 0]
    stats = json.load(open(sys.argv[2]))
    snap = next(s for s in stats['results'] if s['feature_set'] == fs and s['population'] == 'main' and s['rows'] == n)
    # Color classes: merged token groups share one posting list (same count); drop the duplicates.
    merged = snap['merged_classes']
    dup_counts = []
    names = [f['name'] for f in meta['features']]
    for group in merged:
        for t in group[1:]:
            f, b = t.split('#bin'); dup_counts.append(tok[off[names.index(f)] + int(b)])
    color_counts = list(nonempty)
    for c in dup_counts: color_counts.remove(c)
    p_tok, p_col = nonempty / n, np.array(color_counts) / n
    # RRR-style block-class overhead (block 63: 6 class bits per 63 bits) is about 0.095 bits per bit, before samples.
    print(json.dumps({'fs': fs, 'rows': n, 'bitmaps_C': int(len(nonempty)), 'bitmaps_D': int(len(color_counts)),
        'plain_bits_per_row_C': int(len(nonempty)), 'plain_bits_per_row_D': int(len(color_counts)),
        'H0_bits_per_row_C': round(hb(p_tok), 2), 'H0_bits_per_row_D': round(hb(p_col), 2),
        'rrr63_class_overhead_bits_per_row_D': round(len(color_counts) * 6 / 63, 2),
        'packed_bits_per_row': 64 * math.ceil(len(counts) / 16),
        'per_feature_entropy_bits_per_row': round(snap['per_feature_entropy_bits_per_row'], 2)}))
