"""Label-free padding diagnostic for the CESNET familiarity metric (RESPONSE-TO-GEMINI.md, items 1 and 2).

Uses only W-2021-40 rows: the existing staged FS-B bins (`runs/m2_stage`, M2 edges), raw values from
`runs/m2_sample`, PPI_LEN and day. No W-41 row, no APP or CATEGORY label and no OOD outcome is read, so nothing
here can tune the OOD evaluation.

    python -I padding_diagnostic.py audit     --data ~/data/cesnet-tls22 --out AUDIT.json [--rows 200000]
    python -I padding_diagnostic.py distances --data ~/data/cesnet-tls22 --out DIST.json [--ref 30000 --queries 1000]

audit:     for every PPI cell, the bin a padding zero falls into, and the share of REAL (non-padding) values that
           fall into the same bin (collisions make padding indistinguishable from real traffic).
distances: brute-force nearest-neighbour distances under three metrics, plus mean top-10 distance:
           hamming          - the current metric (padding cells are ordinary values);
           masked_hamming   - the query's padding cells are missing (existing kernel semantics for negative bins);
           masked_ordinal   - sum over valid query features of |bin_q - bin_x| (bins are ordered deciles). It equals
                              Hamming on a thermometer (unary) encoding, so the existing bitmap kernel can compute it.
           Reference: W-40 ranks < 1M on Mon/Tue/Wed/Sat. Queries: W-40 draw ranks on Thu/Fri/Sun.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

PPI = re.compile(r'^PPI_(IPT|DIR|SIZE)_(\d+)$')
REF_DAYS = ('D20211004', 'D20211005', 'D20211006', 'D20211009')
QUERY_DAYS = ('D20211007', 'D20211008', 'D20211010')


def _new(path):
    path = Path(path)
    if path.exists():
        raise SystemExit(f'{path} exists')
    return path


def _stage(data):
    stage = json.loads((data / 'runs/m2_stage/stage.json').read_text())
    names = [f['name'] for f in stage['feature_sets']['B']['features']]
    counts = np.asarray(stage['feature_sets']['B']['bin_counts'])
    return stage, names, counts


def audit(data, out, rows):
    import pyarrow.parquet as pq
    edges = json.loads((data / 'runs/m2_edges/edges.json').read_text())['reference']
    _, names, _ = _stage(data)
    ppi = [n for n in names if PPI.match(n)]
    f = pq.ParquetFile(data / 'runs/m2_sample/reference_features.parquet')
    cols = {n: [] for n in ppi + ['PPI_LEN']}
    got = 0
    for b in f.iter_batches(batch_size=65536, columns=list(cols)):
        for n in cols:
            cols[n].append(b.column(n).to_numpy())
        got += b.num_rows
        if got >= rows:
            break
    cols = {n: np.concatenate(v)[:rows].astype(float) for n, v in cols.items()}
    L = cols['PPI_LEN']
    per = []
    for n in ppi:
        ch, k = PPI.match(n).groups()
        k = int(k)
        e = np.asarray(edges[n]['edges'])
        pad = k > L
        b = np.searchsorted(e, cols[n], side='left')
        b0 = int(np.searchsorted(e, 0.0, side='left'))
        real = ~pad
        if pad.any() and not (cols[n][pad] == 0).all():
            raise SystemExit(f'{n}: a padding cell is not zero')
        per.append({'feature': n, 'channel': ch, 'position': k, 'bins': len(e) + 1, 'padding_bin': b0,
                    'padding_share': float(pad.mean()),
                    'real_share_in_padding_bin': float((b[real] == b0).mean()) if real.any() else None,
                    'real_zero_share': float((cols[n][real] == 0).mean()) if real.any() else None,
                    'padding_bin_is_padding_only': bool(not (b[real] == b0).any())})
    summary = {}
    for ch in ('IPT', 'DIR', 'SIZE'):
        rs = [p for p in per if p['channel'] == ch]
        summary[ch] = {'cells': len(rs), 'padding_only_bin': sum(p['padding_bin_is_padding_only'] for p in rs),
                       'max_real_share_in_padding_bin': max(p['real_share_in_padding_bin'] or 0 for p in rs),
                       'mean_padding_share': float(np.mean([p['padding_share'] for p in rs]))}
    res = {'rows': int(rows), 'source': 'runs/m2_sample/reference_features.parquet (W-40, first rows in file order)',
           'edges': 'runs/m2_edges/edges.json', 'summary': summary, 'per_feature': per}
    out.write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


def thermometer(bins, counts):
    """Unary encoding: feature j with c bins becomes c-1 binary features [b > 0, b > 1, ...]; missing stays -1."""
    parts = []
    for j, c in enumerate(counts):
        b = bins[:, j:j + 1].astype(np.int16)
        t = (b > np.arange(c - 1)[None, :]).astype(np.int8)
        t[np.broadcast_to(b < 0, t.shape)] = -1
        parts.append(t)
    return np.concatenate(parts, axis=1)


def nn_stats(ref, q, metric, chunk=4096, k=10):
    """Exact d1 and mean of the k smallest distances per query (brute force; ties do not change the multiset)."""
    valid = q >= 0
    best = np.full((len(q), k), np.iinfo(np.int32).max, dtype=np.int64)
    for a in range(0, len(ref), chunk):
        r = ref[a:a + chunk].astype(np.int16)
        for i in range(0, len(q), 16):
            qb, vb = q[i:i + 16].astype(np.int16), valid[i:i + 16]
            diff = (r[None] != qb[:, None]) if metric == 'hamming' else np.abs(r[None] - qb[:, None])
            d = (diff * vb[:, None]).sum(axis=2)
            cand = np.concatenate([best[i:i + 16], d], axis=1)
            best[i:i + 16] = np.partition(cand, k - 1, axis=1)[:, :k]
    best.sort(axis=1)
    return best[:, 0], best.mean(axis=1), valid.sum(axis=1)


def distances(data, out, n_ref, n_q, seed):
    import pyarrow.parquet as pq
    from scipy.stats import spearmanr
    stage, names, counts = _stage(data)
    lab = pq.read_table(data / 'runs/m2_sample/reference_labels.parquet', columns=['rank', 'day']).to_pandas().sort_values('rank')
    day = lab['day'].to_numpy().astype(str)
    rank = lab['rank'].to_numpy()
    ref_rank = np.flatnonzero((rank < 1_000_000) & np.isin(day, REF_DAYS))[:n_ref]
    rng = np.random.default_rng(seed)
    q_pool = np.flatnonzero((rank >= 1_100_000) & np.isin(day, QUERY_DAYS))
    q_rank = np.sort(rng.choice(q_pool, n_q, replace=False))
    st = data / 'runs/m2_stage'
    ref_all = np.load(st / stage['files']['B_reference'], mmap_mode='r')
    ref = np.asarray(ref_all[ref_rank])
    draws = [np.load(st / stage['files'][f'B_draw{k}'], mmap_mode='r') for k in range(3)]
    lens_d = [np.load(st / stage['files'][f'ppi_len_draw{k}']) for k in range(3)]
    q = np.stack([np.asarray(draws[(r - 1_100_000) // 100_000][(r - 1_100_000) % 100_000]) for r in q_rank])
    Lq = np.array([lens_d[(r - 1_100_000) // 100_000][(r - 1_100_000) % 100_000] for r in q_rank]).astype(int)
    pos = np.array([int(PPI.match(n).group(2)) if PPI.match(n) else 0 for n in names])
    qm = q.copy()
    qm[pos[None, :] > Lq[:, None]] = -1                       # query padding cells -> missing
    # Thermometer equivalence: ordinal distance == Hamming over unary codes (checked on a subset).
    tq, tr = thermometer(qm[:40], counts), thermometer(ref[:3000], counts)
    o1, _, _ = nn_stats(ref[:3000], qm[:40], 'ordinal', k=1)
    h1, _, _ = nn_stats(tr, tq, 'hamming', k=1)
    equivalent = bool(np.array_equal(o1, h1))
    res = {'reference': {'rows': int(len(ref)), 'days': REF_DAYS}, 'queries': {'rows': int(n_q), 'days': QUERY_DAYS, 'seed': seed},
           'thermometer_equals_ordinal_on_subset': equivalent, 'metrics': {}}
    bands = ((3, 5), (6, 9), (10, 19), (20, 29), (30, 30))
    for name, qq, metric in (('hamming', q, 'hamming'), ('masked_hamming', qm, 'hamming'), ('masked_ordinal', qm, 'ordinal')):
        d1, d10, valid = nn_stats(ref, qq, metric)
        norm = d1 / np.maximum(valid, 1)
        m = {'distinct_d1_values': int(len(np.unique(d1))), 'share_d1_zero': float((d1 == 0).mean()),
             'spearman_d1_ppi_len': float(spearmanr(d1, Lq).statistic),
             'spearman_d1_per_valid_ppi_len': float(spearmanr(norm, Lq).statistic),
             'spearman_mean_top10_ppi_len': float(spearmanr(d10, Lq).statistic),
             'spearman_d1_mean_top10': float(spearmanr(d1, d10).statistic),
             'by_band': []}
        for a, b in bands:
            s = (Lq >= a) & (Lq <= b)
            if s.any():
                m['by_band'].append({'band': f'{a}-{b}', 'n': int(s.sum()), 'mean_d1': float(d1[s].mean()),
                                     'p90_d1': float(np.quantile(d1[s], .9)), 'share_zero': float((d1[s] == 0).mean()),
                                     'mean_valid': float(valid[s].mean()), 'mean_d1_per_valid': float(norm[s].mean()),
                                     'mean_top10': float(d10[s].mean())})
        res['metrics'][name] = m
    out.write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps({k: {x: v[x] for x in v if x != 'by_band'} for k, v in res['metrics'].items()}, indent=2))
    print('thermometer equivalence:', equivalent)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('audit', 'distances'))
    ap.add_argument('--data', default=str(Path.home() / 'data/cesnet-tls22'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--rows', type=int, default=200_000)
    ap.add_argument('--ref', type=int, default=30_000)
    ap.add_argument('--queries', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=20261130)
    a = ap.parse_args()
    out = _new(a.out)
    if a.cmd == 'audit':
        audit(Path(a.data), out, a.rows)
    else:
        distances(Path(a.data), out, a.ref, a.queries, a.seed)


if __name__ == '__main__':
    main()
