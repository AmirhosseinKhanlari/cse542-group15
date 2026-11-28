"""Roles, the held-out application folds, the strict edge refit and binning (PLAN.md protocol v2, section 6).

All inputs are the existing local CESNET-TLS22 artifacts: the M2 sample (`runs/m2_sample`: 1.4M hash-ranked
W-2021-40 rows with day, APP and CATEGORY) and a W-2021-41 restage made with the same keyed hash ranks as the M2
queries (`restage_w41`; ranks 0-1,999 must reproduce the M2 queries). Binning is `drift_psi.fit_reference` /
`drift_psi.bin_indices`, exactly as `cesnet_tls22_prepare.edges` / `stage` do, refit per fold on history-day rows
that exclude the fold's held-out APPs. Labels never become features.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments import cesnet_tls22_prepare as prep

HOLDOUT_SEED = 20261128
QUERY_SEED = 20261127 + 1           # `prep.sample` default seed + 1: the M2 query ranks
# Protocol v2: history and calibration are day-disjoint and both mix weekdays with weekend; E (W-41) is later.
H_DAYS = ('D20211004', 'D20211005', 'D20211006', 'D20211009')      # Mon, Tue, Wed, Sat
C1_DAYS = ('D20211007', 'D20211010')                                # Thu, Sun: thresholds
C2_DAYS = ('D20211008',)                                            # Fri: independent null
C_CAP = 20_000
FOLDS = 5
REF_RANKS, EDGE_RANKS, DRAW_RANKS = (0, 1_000_000), (1_000_000, 1_100_000), (1_100_000, 1_400_000)
ROLES = ('H', 'C1', 'C2', 'E')


def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def holdout_folds(app, category, folds=FOLDS, seed=HOLDOUT_SEED):
    """Application folds: apps grouped by majority CATEGORY, ordered within a category by mix64(seed ^ APP) and dealt
    round-robin into `folds` folds, so every app is held out exactly once. Uses label metadata only.
    Returns ({app: fold}, {app: majority category})."""
    app, category = np.asarray(app, dtype=np.int64), np.asarray(category, dtype=np.int64)
    apps = np.unique(app)
    order = np.lexsort((category, app))
    a_sorted, c_sorted = app[order], category[order]
    starts = np.flatnonzero(np.r_[True, a_sorted[1:] != a_sorted[:-1]])
    majority = {}
    for s, e in zip(starts, np.r_[starts[1:], len(a_sorted)]):
        v, c = np.unique(c_sorted[s:e], return_counts=True)
        majority[int(a_sorted[s])] = int(v[np.argmax(c)])
    key = prep.mix64(np.uint64(seed) ^ apps.astype(np.uint64))
    fold_of = {}
    for cat in sorted(set(majority.values())):
        members = np.array([a for a in apps if majority[int(a)] == cat])
        ranked = members[np.argsort(key[np.searchsorted(apps, members)], kind='stable')]
        for i, a in enumerate(ranked):
            fold_of[int(a)] = i % folds
    return fold_of, majority


# ------------------------------------------------------------------------------------- W-41 restage

def restage_w41(raw, out, rows, chunk_rows=prep.CHUNK_ROWS):
    """The `rows` smallest-hash W-2021-41 rows (seed QUERY_SEED, as `prep.sample`), raw projected features plus
    labels. Bounded chunk reads of the local HDF5; nothing is downloaded."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    cols = prep.feature_columns()
    writers, written = {}, 0
    with prep._open(raw) as h5:
        sorted_h, population = prep._rank_population(h5, prep.TEST_DAYS, QUERY_SEED, rows, chunk_rows)
        for t in prep._day_tables(h5):
            day = t._v_pathname.rsplit('/', 1)[1]
            if day not in prep.TEST_DAYS:
                continue
            for a, b in prep._chunks(t.nrows, chunk_rows):
                h = prep.row_keys(prep.TEST_DAYS.index(day), a, b, QUERY_SEED)
                rank = np.searchsorted(sorted_h, h)
                keep = (rank < len(sorted_h)) & (sorted_h[np.minimum(rank, len(sorted_h) - 1)] == h)
                if not keep.any():
                    continue
                idx = np.flatnonzero(keep)
                rec = t.read(a, b)[idx]
                feats = prep.project(rec)
                tables = {
                    'features': pa.table({'rank': pa.array(rank[idx].astype(np.int64)), **{n: pa.array(feats[n]) for n, *_ in cols}}),
                    'labels': pa.table({'rank': pa.array(rank[idx].astype(np.int64)), 'day': pa.array(np.full(len(idx), day)),
                                        'row': pa.array((idx + a).astype(np.int64)), 'ID': pa.array(rec['ID']),
                                        'APP': pa.array(rec['APP']), 'CATEGORY': pa.array(rec['CATEGORY'])}),
                }
                for kind, tbl in tables.items():
                    if kind not in writers:
                        writers[kind] = pq.ParquetWriter(out / f'w41_{kind}.parquet', tbl.schema, compression='zstd')
                    writers[kind].write_table(tbl)
                written += len(idx)
    for w in writers.values():
        w.close()
    if written != rows:
        raise ValueError(f'wrote {written} rows, expected {rows}')
    info = {'rows': rows, 'population_rows': population, 'days': prep.TEST_DAYS, 'seed': QUERY_SEED,
            'hash': 'prep.row_keys (as experiments.cesnet_tls22_prepare.sample queries)',
            'files_sha256': {p.name: prep._sha256(p) for p in sorted(out.glob('*.parquet'))}}
    (out / 'restage.json').write_text(json.dumps(info, indent=2, default=str) + '\n')
    return info


# ------------------------------------------------------------------------------------------ prepare

def assign_roles(rank, day, app, holdout, h_rows, c_cap=C_CAP):
    """Edge-fit mask and the H / C1 / C2 ranks of the W-40 sample (row i has rank i). Every role excludes the
    held-out APPs. `h_rows=None` takes every eligible history row; otherwise the first `h_rows` in hash-rank order
    (nested across sizes). H and the edge fit use H_DAYS; C1 and C2 are the first `c_cap` eligible draw ranks on C1_DAYS and
    C2_DAYS (hash-rank order is a fixed pseudo-random order)."""
    rank, day, app = np.asarray(rank), np.asarray(day).astype(str), np.asarray(app)
    if not np.array_equal(rank, np.arange(len(rank))):
        raise ValueError('expected rows in rank order')
    known_rows = ~np.isin(app, holdout)
    in_h_days = np.isin(day, H_DAYS)
    edge_mask = (rank >= EDGE_RANKS[0]) & (rank < EDGE_RANKS[1]) & in_h_days & known_rows
    eligible = np.flatnonzero((rank < REF_RANKS[1]) & in_h_days & known_rows)
    h_ranks = eligible if h_rows is None else eligible[:h_rows]
    if h_rows is not None and len(h_ranks) != h_rows:
        raise ValueError(f'only {len(h_ranks)} eligible history rows')
    draws = (rank >= DRAW_RANKS[0]) & (rank < DRAW_RANKS[1]) & known_rows
    return edge_mask, {'H': h_ranks, 'C1': np.flatnonzero(draws & np.isin(day, C1_DAYS))[:c_cap],
                       'C2': np.flatnonzero(draws & np.isin(day, C2_DAYS))[:c_cap]}


def _labels(path, columns=('rank', 'day', 'APP', 'CATEGORY')):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=list(columns)).to_pandas()
    t = t.sort_values('rank', kind='stable').reset_index(drop=True)
    if not np.array_equal(t['rank'].to_numpy(), np.arange(len(t))):
        raise ValueError(f'{path}: ranks are not 0..n-1')
    return t


def _feature_batches(path, names, batch_rows=prep.CHUNK_ROWS):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    for b in f.iter_batches(batch_size=batch_rows, columns=['rank'] + list(names)):
        yield b.column('rank').to_numpy(), {n: b.column(n).to_numpy() for n in names}


def _bin(ref, raw_cols, names):
    import pandas as pd
    from drift_detection.drift_psi import bin_indices
    bins = bin_indices({n: ref[n] for n in names}, pd.DataFrame({n: raw_cols[n] for n in names}))
    if bins.min(initial=0) < 0 or bins.max(initial=0) > 127:
        raise ValueError('incomplete or out-of-range bins')
    return bins.astype(np.int8)


def prepare(sample_dir, w41_dir, stage_dir, orig_edges, out, h_rows, fold, folds=FOLDS):
    """For one held-out fold: build H, C1, C2 and E (FS-B bins, PPI_LEN, APP, CATEGORY, day, rank) and write
    `prepared.npz` plus `prepared.json` into a new directory."""
    import pandas as pd
    from drift_detection.drift_psi import fit_reference
    sample_dir, w41_dir, stage_dir, out = map(Path, (sample_dir, w41_dir, stage_dir, out))
    out.mkdir(parents=True, exist_ok=False)
    raw_names = [c[0] for c in prep.feature_columns()]
    lab = _labels(sample_dir / 'reference_labels.parquet')
    rank, day = lab['rank'].to_numpy(), lab['day'].to_numpy().astype(str)
    app, cat = lab['APP'].to_numpy().astype(np.int64), lab['CATEGORY'].to_numpy().astype(np.int64)
    fold_of, majority = holdout_folds(app, cat, folds)
    U = np.array(sorted(a for a, f in fold_of.items() if f == fold), dtype=np.int64)
    edge_mask, role_ranks = assign_roles(rank, day, app, U, h_rows)
    pool = (rank < REF_RANKS[1]) & np.isin(day, H_DAYS) & ~np.isin(app, U)
    hr = role_ranks['H']
    h_sampling = {
        'requested': 'all' if h_rows is None else int(h_rows), 'rows': int(len(hr)), 'eligible_rows': int(pool.sum()),
        'rule': 'first eligible ranks in hash-rank order (deterministic, nested across sizes)',
        'day_share_H': {d: float(np.mean(day[hr] == d)) for d in H_DAYS},
        'day_share_eligible': {d: float(np.mean(day[pool] == d)) for d in H_DAYS},
        'apps_H': int(len(np.unique(app[hr]))), 'apps_eligible': int(len(np.unique(app[pool]))),
    }

    # Pass 1: strict edge refit (deciles; constants dropped), as cesnet_tls22_prepare.edges.
    pos = np.full(len(rank), -1, dtype=np.int64)
    pos[edge_mask] = np.arange(edge_mask.sum())
    values = np.empty((int(edge_mask.sum()), len(raw_names)), dtype=np.float64)
    for r, cols in _feature_batches(sample_dir / 'reference_features.parquet', raw_names):
        sel = pos[r] >= 0
        if sel.any():
            for j, n in enumerate(raw_names):
                values[pos[r[sel]], j] = cols[n][sel]
    edges = fit_reference(pd.DataFrame(values, columns=raw_names, copy=False), raw_names)
    del values
    names = [n for n in raw_names if n in edges]
    fs_a = [i for i, n in enumerate(names) if n in prep.FEATURE_SETS['A']]
    ppi_cols = [i for i, n in enumerate(names) if prep.PPI_COLUMN.match(n)]
    counts = np.array([len(edges[n]['edges']) + 1 for n in names], dtype=np.int64)

    # Pass 2: bin the history and calibration roles.
    role_of = np.full(len(rank), -1, dtype=np.int8)
    slot = np.full(len(rank), -1, dtype=np.int64)
    data = {}
    for k, role in enumerate(('H', 'C1', 'C2')):
        rr = role_ranks[role]
        role_of[rr], slot[rr] = k, np.arange(len(rr))
        data[role] = {'bins': np.full((len(rr), len(names)), -1, dtype=np.int8), 'ppi_len': np.zeros(len(rr), np.int16),
                      'app': app[rr], 'category': cat[rr], 'day': day[rr], 'rank': rr.astype(np.int64)}
    stage = json.loads((stage_dir / 'stage.json').read_text())
    orig = json.loads(Path(orig_edges).read_text())['reference']
    stage_names = [f['name'] for f in stage['feature_sets']['B']['features']]
    n_check = min(1000, len(role_ranks['H']))
    orig_h = np.full((n_check, len(stage_names)), -1, dtype=np.int8)     # first H rows under the M2 edges
    for r, cols in _feature_batches(sample_dir / 'reference_features.parquet', raw_names):
        for k, role in enumerate(('H', 'C1', 'C2')):
            sel = role_of[r] == k
            if sel.any():
                data[role]['bins'][slot[r[sel]]] = _bin(edges, {n: cols[n][sel] for n in names}, names)
                data[role]['ppi_len'][slot[r[sel]]] = cols['PPI_LEN'][sel]
        sub = (role_of[r] == 0) & (slot[r] >= 0) & (slot[r] < n_check)
        if sub.any():
            orig_h[slot[r[sub]]] = _bin(orig, {n: cols[n][sub] for n in stage_names}, stage_names)
    for role in ('H', 'C1', 'C2'):
        if (data[role]['bins'] < 0).any():
            raise ValueError(f'{role}: rows not filled')

    # Evaluation rows: the W-41 restage, binned with the same edges.
    wl = _labels(w41_dir / 'w41_labels.parquet')
    w_raw = {n: np.empty(len(wl)) for n in raw_names}
    for r, cols in _feature_batches(w41_dir / 'w41_features.parquet', raw_names):
        for n in raw_names:
            w_raw[n][r] = cols[n]
    data['E'] = {'bins': _bin(edges, w_raw, names), 'ppi_len': w_raw['PPI_LEN'].astype(np.int16),
                 'app': wl['APP'].to_numpy().astype(np.int64), 'category': wl['CATEGORY'].to_numpy().astype(np.int64),
                 'day': wl['day'].to_numpy().astype(str), 'rank': wl['rank'].to_numpy().astype(np.int64)}
    h_apps = np.unique(data['H']['app'])
    e_class = np.where(np.isin(data['E']['app'], U), 'unknown', np.where(np.isin(data['E']['app'], h_apps), 'known', 'other'))

    checks = _cross_checks(sample_dir, stage_dir, stage, orig, w_raw, raw_names)
    staged_ref = np.load(stage_dir / stage['files']['B_reference'], mmap_mode='r')
    checks['first_1000_H_rows_rebinned_with_m2_edges_equal_staged_B_reference'] = bool(
        np.array_equal(orig_h, np.asarray(staged_ref[data['H']['rank'][:n_check]])))
    arrays = {f'{role}_{k}': v for role, d in data.items() for k, v in d.items()}
    arrays.update(E_class=e_class, counts=counts, holdout_apps=U)
    np.savez(out / 'prepared.npz', **arrays)
    meta = {
        'h_rows': h_sampling['rows'], 'h_sampling': h_sampling, 'roles': {role: {'rows': int(len(d['rank'])), 'days': sorted(set(d['day'].tolist())),
                                                'apps': int(len(np.unique(d['app']))), 'rank_sha256': sha256_array(d['rank'])}
                                         for role, d in data.items()},
        'holdout': {'seed': HOLDOUT_SEED, 'fold': int(fold), 'folds': int(folds), 'apps': U.tolist(),
                    'apps_in_w40_sample': int(len(majority)),
                    'excluded_from': ['edge fit', 'H', 'C1', 'C2'],
                    'rows_in_roles': {r: int(np.isin(data[r]['app'], U).sum()) for r in ('H', 'C1', 'C2')}},
        'E_classes': {c: int((e_class == c).sum()) for c in ('known', 'unknown', 'other')},
        'edge_fit': {'ranks': list(EDGE_RANKS), 'days': list(H_DAYS), 'rows': int(edge_mask.sum()),
                     'dropped_constant': [n for n in raw_names if n not in edges]},
        'features': {'B': names, 'A_columns': fs_a, 'ppi_columns': ppi_cols, 'bin_counts': counts.tolist()},
        'days': {'edge_fit_and_H': list(H_DAYS), 'C1': list(C1_DAYS), 'C2': list(C2_DAYS), 'E': list(prep.TEST_DAYS)},
        'edges': {n: edges[n]['edges'] for n in names},
        'cross_checks': checks,
    }
    (out / 'prepared.json').write_text(json.dumps(meta, indent=2, default=str) + '\n')
    return meta


def _cross_checks(sample_dir, stage_dir, stage, orig, w_raw, raw_names):
    """The restage and this module's binning reproduce the existing M2 artifacts bit for bit."""
    import pyarrow.parquet as pq
    names = [f['name'] for f in stage['feature_sets']['B']['features']]
    first = 2000
    q = pq.read_table(Path(sample_dir) / 'queries_features.parquet').to_pandas().sort_values('rank')
    raw_equal = all(np.array_equal(q[n].to_numpy(dtype=float), w_raw[n][:first]) for n in raw_names)
    staged_q = np.load(Path(stage_dir) / stage['files']['B_queries'])
    rebinned_q = _bin(orig, {n: w_raw[n][:first] for n in names}, names)
    return {'w41_first_2000_raw_equal_m2_queries': bool(raw_equal),
            'w41_first_2000_rebinned_with_m2_edges_equal_staged_B_queries': bool(np.array_equal(rebinned_q, staged_q))}


def load(prepared_dir):
    """(arrays dict, metadata dict) of a prepared directory."""
    d = Path(prepared_dir)
    with np.load(d / 'prepared.npz', allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, json.loads((d / 'prepared.json').read_text())
