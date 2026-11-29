"""Extend the frozen fold-0 familiarity reference with full-W40 historical flows (bounded memory).

The 447,000-row base (archived physical order, XS HDF5 rows) is kept byte-for-byte. Suffix rows are
real flows from the complete W40 ``flows-*.csv.gz`` members of the fold's H days, binned with the
*frozen* fold-0 edges. The full CSV ``ID`` is a different namespace from the XS ``ID``, so the two are
joined by a 128-bit fingerprint of every raw field except ``ID`` and APP/CATEGORY.

Partition rules (fail closed):
* only H days (``prepared.json`` ``days.edge_fit_and_H``); C1/C2 days and W41 are never read here;
* rows of the 47 held-out APPs are excluded (APP names are mapped to XS codes through the join);
* every CSV row whose content equals *any* row of the prior XS W40 sample (global hash ranks
  0..1,399,999: the M2 sample, the 447K base, edge-fit rows and C1/C2 draws, on any W40 day) is
  excluded, including content-identical twins (conservative);
* every XS row of each H day must be found in that day's CSV with identical bins.

Suffix order is ascending ``mix64(seed, H-day index, CSV ID)``; sizes are nested prefixes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from experiments import cesnet_tls22_prepare as prep  # noqa: E402
from drift_detection.drift_psi import bin_indices  # noqa: E402
import w40csv  # noqa: E402

XS = 'b8292b4033a2f2a11945a8206e0cd9ccf8842e1ac07a6b95c334ca2eae570fdd'
META = '2b674aa5a58f19f9f8b12eb3d6645b7680323c3f00ed7dc5d4a6eb0bdc2d8bcc'
NPZ = None  # pinned at runtime against the provenance record below (not previously pinned)
TRAIN_KEYS = 'd69cc2e0bc3eeba1ca9b3533d11ce71007d1feedc0df742aa880fb947a52ba35'
TEST_KEYS = '8616029bc3344bd3c0b754ea4f9c03fcd0ea4e9f703ed595d3c26b76127eeca1'
PKG = {'A': '09370bf398a4c1183d03cdaee0db7797752abfe29b5cb884c2c91415f5eeb6f3',
       'B': '41e36bfcbb7aa782d281fcc2c38d2b3ee49484a78f4f1c44b54338e50760ea3d'}
BASE = 447_000
TARGETS = (BASE, 1_000_000, 2_000_000, 5_000_000)
SHARD_STOPS = (1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000)
SEED = 20261129
CHUNK = 65_536
BUCKETS = 256
CSV_SOURCE = np.int64(1) << np.int64(32)   # row_uid = CSV_SOURCE | csv ID for full-CSV rows
IDENTITY = np.dtype([('row_uid', '<i8'), ('day', '<i4'), ('source_position', '<i8')])
LABELS = np.dtype([('APP', '<i2'), ('CATEGORY', '<i2')])
FP_FIELDS = [f for f in w40csv.record_dtype().names if f != 'ID']


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pin(path, expected):
    got = sha(path)
    if got != expected:
        raise ValueError(f'wrong SHA-256 for {path}: {got}')
    return got


def dump(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def peak_rss():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == 'darwin' else r * 1024)


def as_csv_records(rec):
    out = np.empty(len(rec), w40csv.record_dtype())
    for f in out.dtype.names:
        out[f] = rec[f]
    return out


def fingerprint(rec):
    """Two independent 64-bit mix64 chains over the raw bytes of every field except ID."""
    sub = np.empty(len(rec), np.dtype([(f, rec.dtype.fields[f][0]) for f in FP_FIELDS]))
    for f in FP_FIELDS:
        sub[f] = rec[f]
    raw = sub.view(np.uint8).reshape(len(rec), -1)
    pad = (-raw.shape[1]) % 8
    if pad:
        raw = np.concatenate([raw, np.zeros((len(rec), pad), np.uint8)], axis=1)
    words = np.ascontiguousarray(raw).view(np.uint64)
    h1 = np.full(len(rec), 0x243F6A8885A308D3, np.uint64)
    h2 = np.full(len(rec), 0x13198A2E03707344, np.uint64)
    salt = np.uint64(0xA4093822299F31D0)
    for j in range(words.shape[1]):
        h1 = prep.mix64(h1 ^ words[:, j])
        h2 = prep.mix64(h2 ^ prep.mix64(words[:, j] ^ salt))
    return h1, h2


class FpIndex:
    """Sorted unique fingerprints; h1 must itself be unique among the unique pairs (fail closed)."""

    def __init__(self, h1, h2):
        order = np.lexsort((h2, h1))
        h1, h2 = h1[order], h2[order]
        first = np.ones(len(h1), bool)
        first[1:] = (h1[1:] != h1[:-1]) | (h2[1:] != h2[:-1])
        self.h1, self.h2 = h1[first], h2[first]
        if len(self.h1) > 1 and (self.h1[1:] == self.h1[:-1]).any():
            raise ValueError('64-bit fingerprint prefix collision; change the fingerprint salt')
        self.group = np.diff(np.append(np.flatnonzero(first), len(h1)))   # multiplicity per unique
        self.order = order
        self.unique_of_row = np.empty(len(order), np.int64)
        self.unique_of_row[order] = np.cumsum(first) - 1

    def lookup(self, h1, h2):
        idx = np.searchsorted(self.h1, h1)
        idx[idx == len(self.h1)] = 0
        hit = (self.h1[idx] == h1) & (self.h2[idx] == h2) if len(self.h1) else np.zeros(len(h1), bool)
        return hit, idx


def bins_of(rec, edges):
    values = bin_indices(edges, pd.DataFrame(prep.project(rec)))
    if (values < 0).any():
        raise ValueError('incomplete (NaN/inf) raw value in a reference row')
    return values.astype(np.int8)


def csv_name(day):
    return f'flows-{day[1:]}.csv.gz'


def load_inputs(data, package_a, package_b, raw_csv):
    meta_path = data / 'familiarity/prep_447k/fold0/prepared.json'
    paths = dict(xs=data / 'raw/CESNET-TLS22-XS.h5', meta=meta_path,
                 npz=data / 'familiarity/prep_447k/fold0/prepared.npz',
                 train_keys=data / 'runs/m2_sample/reference_labels.parquet',
                 test_keys=data / 'familiarity/w41_70k/w41_labels.parquet')
    pins = dict(xs=pin(paths['xs'], XS), meta=pin(meta_path, META),
                train_keys=pin(paths['train_keys'], TRAIN_KEYS), test_keys=pin(paths['test_keys'], TEST_KEYS),
                npz=sha(paths['npz']))
    for fs, package in (('A', package_a), ('B', package_b)):
        pin(package / 'package.json', PKG[fs])
        stage = package / 'stage'
        pin(stage / 'manifest.txt', json.loads((package / 'package.json').read_text())['manifest_sha256'])
        legacy = dict(line.split(' ', 1) for line in (stage / 'manifest.txt').read_text().splitlines())
        for path, key in [(stage / 'worker-0000/reference.npy', 'shard.0.reference_sha256'),
                          (stage / 'worker-0000/positions.npy', 'shard.0.positions_sha256'),
                          (stage / 'queries.npy', 'query_sha256')]:
            pin(path, legacy[key])
    fetch = json.loads((raw_csv / 'fetch-manifest.json').read_text())
    members = {Path(f['name']).name: f for f in fetch['files']}
    return paths, pins, fetch, members


def prior_sample(train_keys):
    """All 1.4M prior XS W40 sample rows (ranks 0..1,399,999) as {day: sorted positions}."""
    table = pq.read_table(train_keys, columns=['rank', 'day', 'row', 'ID', 'APP', 'CATEGORY']).to_pandas()
    if len(table) != 1_400_000 or not np.array_equal(np.sort(table['rank'].to_numpy()), np.arange(1_400_000)):
        raise ValueError('prior sample ranks are not exactly 0..1,399,999')
    return table


def prior_fingerprints(raw, table):
    h1s, h2s = [], []
    for day, group in table.groupby('day'):
        group = group.sort_values('row')
        rows, all_ids = group['row'].to_numpy(), group['ID'].to_numpy()
        t = raw.get_node('/flows/' + day)
        for a in range(0, len(rows), CHUNK):
            rec = t.read_coordinates(rows[a:a + CHUNK])
            if not np.array_equal(rec['ID'], all_ids[a:a + CHUNK]):
                raise ValueError(f'prior sample ID mismatch on {day}')
            h1, h2 = fingerprint(as_csv_records(rec))
            h1s.append(h1)
            h2s.append(h2)
    return FpIndex(np.concatenate(h1s), np.concatenate(h2s))


def xs_day(raw, day, edges):
    """Fingerprints, bins and codes for every XS row of one H day."""
    t = raw.get_node('/flows/' + day)
    n = t.nrows
    h1, h2 = np.empty(n, np.uint64), np.empty(n, np.uint64)
    bins = np.empty((n, len(edges)), np.int8)
    app, cat = np.empty(n, np.int16), np.empty(n, np.int16)
    for a, b in prep._chunks(n, CHUNK):
        rec = t.read(a, b)
        h1[a:b], h2[a:b] = fingerprint(as_csv_records(rec))
        bins[a:b] = bins_of(rec, edges)
        app[a:b], cat[a:b] = rec['APP'], rec['CATEGORY']
    return FpIndex(h1, h2), bins, app, cat


class Names:
    def __init__(self):
        self.ids = {}

    def encode(self, values):
        codes, uniq = pd.factorize(pd.Series(values, dtype=object), sort=False)
        local = np.array([self.ids.setdefault(str(u), len(self.ids)) for u in uniq], np.int64)
        return local[codes].astype(np.uint16)

    def names(self):
        return [n for n, _ in sorted(self.ids.items(), key=lambda kv: kv[1])]


def spool_dtype(width):
    return np.dtype([('key', '<u8'), ('csv_id', '<u4'), ('day', 'u1'), ('line', '<u4'),
                     ('app', '<u2'), ('cat', '<u2'), ('bins', 'i1', (width,))])


def pair_mapping(xs_index, xs_codes, matched_unique, matched_local, kind):
    """Code<->name pairs from content groups whose XS rows all carry one code and whose CSV matches all carry one
    name (any multiplicity). Ambiguous groups (identical content, different labels) give no evidence."""
    if not len(matched_unique):
        return {}
    xs = pd.DataFrame(dict(u=xs_index.unique_of_row, c=xs_codes)).groupby('u')['c'].agg(['min', 'max'])
    frame = pd.DataFrame(dict(u=matched_unique, n=matched_local))
    per = frame.groupby('u')['n'].agg(['min', 'max'])
    per = per[(per['min'] == per['max'])]
    codes = xs.loc[per.index]
    per = per[(codes['min'] == codes['max']).to_numpy()]
    pairs = {}
    for code, local in zip(xs.loc[per.index, 'min'].tolist(), per['min'].tolist()):
        pairs.setdefault(int(code), set()).add(int(local))
    return pairs


def merge_pairs(total, new):
    for code, locals_ in new.items():
        total.setdefault(code, set()).update(locals_)


def bijection(pairs, names, kind):
    code_to_name = {}
    for code, locals_ in pairs.items():
        if len(locals_) != 1:
            raise ValueError(f'{kind} code {code} maps to several CSV names: {[names[i] for i in locals_]}')
        code_to_name[code] = names[next(iter(locals_))]
    if len(set(code_to_name.values())) != len(code_to_name):
        raise ValueError(f'{kind} names are not a bijection with XS codes')
    return code_to_name


def write_small(out, name, array):
    np.save(out / name, np.ascontiguousarray(array))
    return name


def stage_fixed(out, raw, npz, meta, edges, train_table, test_keys, a_columns, queries_b):
    """Calibration C1/C2 and evaluation E (features, identities, *separate* label sidecars)."""
    test = pq.read_table(test_keys, columns=['rank', 'day', 'row', 'ID', 'APP', 'CATEGORY']).to_pandas()
    files = {}
    by_rank = train_table.set_index('rank')
    for role, table in (('C1', by_rank), ('C2', by_rank), ('E', test.set_index('rank'))):
        ranks = npz[f'{role}_rank']
        rows = table.loc[ranks]
        bins_b = npz[f'{role}_bins']
        if not np.array_equal(rows['APP'].to_numpy(), npz[f'{role}_app']):
            raise ValueError(f'{role}: APP differs between prepared.npz and the rank table')
        if not set(rows['day']) <= set(meta['roles'][role]['days']):
            raise ValueError(f'{role}: rows outside the role days')
        for day, g in rows.reset_index().groupby('day'):
            order = np.argsort(g['row'].to_numpy())
            rec = raw.get_node('/flows/' + day).read_coordinates(g['row'].to_numpy()[order])
            if not np.array_equal(rec['ID'], g['ID'].to_numpy()[order]):
                raise ValueError(f'{role}: raw ID mismatch')
            pos = g.index.to_numpy()[order]
            if not np.array_equal(bin_indices(edges, pd.DataFrame(prep.project(rec))), bins_b[pos]):
                raise ValueError(f'{role}: frozen bins do not reproduce from raw XS rows')
        keys = np.empty(len(rows), IDENTITY)
        keys['row_uid'], keys['day'] = rows['ID'].to_numpy(), [int(d[1:]) for d in rows['day']]
        keys['source_position'] = rows['row'].to_numpy()
        labels = np.empty(len(rows), LABELS)
        labels['APP'], labels['CATEGORY'] = rows['APP'].to_numpy(), rows['CATEGORY'].to_numpy()
        prefix = 'cal' if role != 'E' else 'eval'
        files[role] = dict(bins_A=write_small(out, f'{prefix}-{role}-A.npy', bins_b[:, a_columns].astype(np.int8)),
                           bins_B=write_small(out, f'{prefix}-{role}-B.npy', bins_b.astype(np.int8)),
                           keys=write_small(out, f'{prefix}-{role}-keys.npy', keys),
                           labels=write_small(out, f'{prefix}-{role}-labels.npy', labels),
                           rows=int(len(rows)), days=meta['roles'][role]['days'])
        if role == 'E':
            known = (npz['E_class'] == 'known').astype(np.uint8)
            files[role]['known'] = write_small(out, 'eval-E-known.npy', known)
            if not np.array_equal(bins_b[:1024], queries_b):
                raise ValueError('fixed queries are not the first 1,024 E rows')
    return files


def prepare(data, package_a, package_b, raw_csv, out, limit_rows=None, targets=TARGETS, shard_stops=SHARD_STOPS):
    started = time.time()
    paths, pins, fetch, members = load_inputs(data, package_a, package_b, raw_csv)
    meta = json.loads(paths['meta'].read_text())
    npz = np.load(paths['npz'], allow_pickle=False)
    features = meta['features']
    a_columns = np.asarray(features['A_columns'], np.int64)
    edges = {n: {'edges': meta['edges'][n]} for n in features['B']}
    width = len(edges)
    h_days = meta['days']['edge_fit_and_H']
    holdout = np.asarray(meta['holdout']['apps'], np.int64)
    stage_a, stage_b = package_a / 'stage', package_b / 'stage'
    counts_a = np.load(stage_a / 'worker-0000/counts.npy')
    counts_b = np.load(stage_b / 'worker-0000/counts.npy')
    if not np.array_equal(counts_b, [len(meta['edges'][n]) + 1 for n in features['B']]):
        raise ValueError('B counts are not len(edges)+1')
    if not np.array_equal(counts_a, counts_b[a_columns]):
        raise ValueError('archived FS-A counts differ from the selected FS-B schema')
    csv_pins = {}
    for day in h_days:
        member = members[csv_name(day)]
        csv_pins[day] = pin(raw_csv / csv_name(day), member['sha256'])
    out.mkdir(parents=True, exist_ok=False)
    spool_dir = out / '.spool'
    spool_dir.mkdir()
    timings = {}
    sd = spool_dtype(width)

    # Base package: archived physical order, archived bytes.
    shutil.copyfile(stage_a / 'worker-0000/reference.npy', out / 'ref-A-0000000.npy')
    shutil.copyfile(stage_b / 'worker-0000/reference.npy', out / 'ref-B-0000000.npy')
    shutil.copyfile(stage_a / 'queries.npy', out / 'queries-A.npy')
    shutil.copyfile(stage_b / 'queries.npy', out / 'queries-B.npy')
    np.save(out / 'counts-A.npy', counts_a)
    np.save(out / 'counts-B.npy', counts_b)
    # schema.json is byte-identical to the XS-only prepare.py schema for the same fold.
    dump(out / 'schema.json', dict(features=features, edges=meta['edges'], missing=-1, side='left',
         feature_sets={'A': [features['B'][i] for i in a_columns], 'B': features['B']},
         counts={'A': counts_a.tolist(), 'B': counts_b.tolist()},
         edge_fit=meta['edge_fit'], holdout=meta['holdout'], days=meta['days']))

    train_table = prior_sample(paths['train_keys'])
    import prepare as xs_prepare   # reuse the verified query identity capture
    t0 = time.time()
    with prep._open(paths['xs']) as raw:
        xs_prepare.capture_queries(raw, paths['test_keys'], edges, np.load(out / 'queries-B.npy'), out)
        fixed = stage_fixed(out, raw, npz, meta, edges, train_table, paths['test_keys'], a_columns,
                            np.load(out / 'queries-B.npy'))
        # Base identities and label sidecar in archived physical order.
        perm = np.load(stage_b / 'worker-0000/positions.npy')
        base_rows = train_table.set_index('rank').loc[npz['H_rank']]
        base_ref_b = np.load(out / 'ref-B-0000000.npy', mmap_mode='r')
        if not np.array_equal(npz['H_bins'][perm], base_ref_b):
            raise ValueError('prepared.npz H rows do not reproduce the archived base order')
        base_rows = base_rows.iloc[perm]
        keys = np.empty(BASE, IDENTITY)
        keys['row_uid'] = base_rows['ID'].to_numpy()
        keys['day'] = [int(d[1:]) for d in base_rows['day']]
        keys['source_position'] = base_rows['row'].to_numpy()
        np.save(out / 'keys-0000000.npy', keys)
        labels = np.empty(BASE, LABELS)
        labels['APP'], labels['CATEGORY'] = base_rows['APP'].to_numpy(), base_rows['CATEGORY'].to_numpy()
        np.save(out / 'labels-0000000.npy', labels)
        if np.isin(labels['APP'], holdout).any() or not set(base_rows['day']) <= set(h_days):
            raise ValueError('base reference violates its own partition')
        prior = prior_fingerprints(raw, train_table)
        timings['xs_index_s'] = time.time() - t0

        names, cats = Names(), Names()
        app_pairs, cat_pairs = {}, {}
        inventory = {}
        spools = [open(spool_dir / f'{b:03d}.bin', 'wb') for b in range(BUCKETS)]
        seed_mix = prep.mix64(np.full(1, SEED, np.uint64))[0]
        for di, day in enumerate(h_days):
            t1 = time.time()
            xs_index, xs_bins, xs_app, xs_cat = xs_day(raw, day, edges)
            found = np.zeros(len(xs_index.h1), np.int64)
            mu, ma, mc = [], [], []
            inv = dict(csv_rows=0, xs_rows=int(len(xs_app)), xs_unique=int(len(xs_index.h1)), prior_excluded=0,
                       csv_matching_xs_day=0, spooled=0, ids_strictly_increasing=True)
            day_mix = prep.mix64(np.uint64(di) ^ seed_mix)
            last_id = -1
            for rec, app, cat, first in w40csv.chunks(raw_csv / csv_name(day), CHUNK):
                ids = rec['ID'].astype(np.int64)
                if ids[0] <= last_id or (np.diff(ids) <= 0).any():
                    inv['ids_strictly_increasing'] = False
                last_id = int(ids[-1])
                h1, h2 = fingerprint(rec)
                bins = bins_of(rec, edges)
                hit, idx = xs_index.lookup(h1, h2)
                if hit.any():
                    first_rows = xs_index.order[np.searchsorted(xs_index.unique_of_row[xs_index.order], idx[hit])]
                    if not np.array_equal(xs_bins[first_rows], bins[hit]):
                        raise ValueError(f'{day}: CSV and XS bins differ for content-identical rows')
                    np.add.at(found, idx[hit], 1)
                    mu.append(idx[hit])
                    inv['csv_matching_xs_day'] += int(hit.sum())
                app_local, cat_local = names.encode(app), cats.encode(cat)
                if hit.any():
                    ma.append(app_local[hit])
                    mc.append(cat_local[hit])
                excluded, _ = prior.lookup(h1, h2)
                keep = np.flatnonzero(~excluded)
                inv['prior_excluded'] += int(excluded.sum())
                rows = np.empty(len(keep), sd)
                rows['key'] = prep.mix64(rec['ID'][keep].astype(np.uint64) ^ day_mix)
                rows['csv_id'] = rec['ID'][keep]
                rows['day'] = di
                rows['line'] = first + keep
                rows['app'], rows['cat'] = app_local[keep], cat_local[keep]
                rows['bins'] = bins[keep]
                bucket = (rows['key'] >> np.uint64(56)).astype(np.int64)
                order = np.argsort(bucket, kind='stable')
                bounds = np.searchsorted(bucket[order], np.arange(BUCKETS + 1))
                for b in np.flatnonzero(np.diff(bounds)):
                    rows[order[bounds[b]:bounds[b + 1]]].tofile(spools[b])
                inv['spooled'] += len(keep)
                inv['csv_rows'] += len(rec)
                if limit_rows and inv['csv_rows'] >= limit_rows:
                    break
            missing = int(np.maximum(xs_index.group - found, 0).sum())
            inv['xs_rows_not_found'] = missing
            if missing and not limit_rows:
                raise ValueError(f'{day}: {missing} XS rows have no content-identical CSV row')
            if mu:
                mu_all = np.concatenate(mu)
                merge_pairs(app_pairs, pair_mapping(xs_index, xs_app, mu_all, np.concatenate(ma), 'APP'))
                merge_pairs(cat_pairs, pair_mapping(xs_index, xs_cat, mu_all, np.concatenate(mc), 'CATEGORY'))
            inv['seconds'] = time.time() - t1
            inv['peak_rss_bytes'] = peak_rss()
            inventory[day] = inv
            print(json.dumps({day: inv}), flush=True)
            del xs_index, xs_bins, xs_app, xs_cat, found
        for s in spools:
            s.close()
    app_names, cat_names = names.names(), cats.names()
    app_map = bijection(app_pairs, app_names, 'APP')
    cat_map = bijection(cat_pairs, cat_names, 'CATEGORY')
    name_to_app = {v: k for k, v in app_map.items()}
    name_to_cat = {v: k for k, v in cat_map.items()}
    unmapped_apps = sorted(set(app_names) - set(name_to_app))
    unmapped_cats = sorted(set(cat_names) - set(name_to_cat))
    missing_holdout = sorted(set(holdout.tolist()) - set(app_map))
    if missing_holdout and not limit_rows:
        raise ValueError(f'held-out APP codes without a CSV name: {missing_holdout}')
    if unmapped_cats and not limit_rows:
        raise ValueError(f'CSV CATEGORY names without an XS code: {unmapped_cats}')
    # Every held-out code has a name and the mapping is a bijection, so an unmapped CSV name is provably not
    # held out: its rows stay eligible with APP code -1 (name kept in provenance). Smoke runs (partial maps)
    # instead treat unmapped names as held out.
    local_app = np.array([name_to_app.get(n, -1) for n in app_names], np.int16)
    local_cat = np.array([name_to_cat.get(n, -1) for n in cat_names], np.int16)
    unmapped_local = np.array([n not in name_to_app for n in app_names])
    unmapped_rows = {}
    if limit_rows:
        holdout = np.append(holdout, -1)

    # Bucket pass: drop held-out APPs, sort by key, fill nested suffix shards.
    t2 = time.time()
    max_rows = max(targets)
    stops = [s for s in shard_stops if s <= max_rows]
    shard_plan = list(zip([BASE] + stops[:-1], stops))
    shards = [dict(start=0, stop=BASE, bins_A='ref-A-0000000.npy', bins_B='ref-B-0000000.npy',
                   keys='keys-0000000.npy', labels='labels-0000000.npy')]
    writer = None
    cursor = BASE
    eligible = 0
    held = np.zeros(len(h_days), np.int64)
    elig_day = np.zeros(len(h_days), np.int64)
    day_at_target = {}
    day_running = np.zeros(len(h_days), np.int64)
    base_day = pd.Series(keys['day']).value_counts()
    for i, d in enumerate(h_days):
        day_running[i] = int(base_day.get(int(d[1:]), 0))
    day_at_target[BASE] = day_running.copy()
    last_key = None

    def open_shard(start, stop):
        n = stop - start
        files = dict(bins_A=f'ref-A-{start:07}.npy', bins_B=f'ref-B-{start:07}.npy',
                     keys=f'keys-{start:07}.npy', labels=f'labels-{start:07}.npy')
        arrays = dict(
            bins_A=np.lib.format.open_memmap(out / files['bins_A'], 'w+', np.int8, (n, len(a_columns))),
            bins_B=np.lib.format.open_memmap(out / files['bins_B'], 'w+', np.int8, (n, width)),
            keys=np.lib.format.open_memmap(out / files['keys'], 'w+', IDENTITY, (n,)),
            labels=np.lib.format.open_memmap(out / files['labels'], 'w+', LABELS, (n,)))
        return dict(start=start, stop=stop, files=files, arrays=arrays)

    plan = iter(shard_plan)
    for b in range(BUCKETS):
        rows = np.fromfile(spool_dir / f'{b:03d}.bin', dtype=sd)
        apps = local_app[rows['app']]
        for li in np.flatnonzero(unmapped_local):
            n_rows = int((rows['app'] == li).sum())
            if n_rows:
                unmapped_rows[app_names[li]] = unmapped_rows.get(app_names[li], 0) + n_rows
        is_held = np.isin(apps, holdout)
        np.add.at(held, rows['day'][is_held], 1)
        rows, apps = rows[~is_held], apps[~is_held]
        order = np.argsort(rows['key'], kind='stable')
        rows, apps = rows[order], apps[order]
        if len(rows) > 1 and (np.diff(rows['key']) == 0).any():
            raise ValueError('duplicate (H day, CSV ID) rank key')
        if len(rows) and last_key is not None and rows['key'][0] <= last_key:
            raise ValueError('bucket order violated')
        if len(rows):
            last_key = rows['key'][-1]
        np.add.at(elig_day, rows['day'], 1)
        eligible += len(rows)
        pos = 0
        while pos < len(rows) and cursor < max_rows:
            if writer is None:
                nxt = next(plan, None)
                if nxt is None:
                    break
                writer = open_shard(*nxt)
            take = min(len(rows) - pos, writer['stop'] - cursor)
            seg, seg_app = rows[pos:pos + take], apps[pos:pos + take]
            o = cursor - writer['start']
            arr = writer['arrays']
            arr['bins_B'][o:o + take] = seg['bins']
            arr['bins_A'][o:o + take] = seg['bins'][:, a_columns]
            arr['keys']['row_uid'][o:o + take] = CSV_SOURCE | seg['csv_id'].astype(np.int64)
            arr['keys']['day'][o:o + take] = np.array([int(d[1:]) for d in h_days], np.int32)[seg['day']]
            arr['keys']['source_position'][o:o + take] = seg['line']
            arr['labels']['APP'][o:o + take] = seg_app
            arr['labels']['CATEGORY'][o:o + take] = local_cat[seg['cat']]
            np.add.at(day_running, seg['day'], 1)
            for t in targets:
                if cursor < t <= cursor + take:
                    extra = np.bincount(seg['day'][:t - cursor], minlength=len(h_days))
                    day_at_target[t] = day_running - np.bincount(seg['day'], minlength=len(h_days)) + extra
            cursor += take
            pos += take
            if cursor == writer['stop']:
                for a in writer['arrays'].values():
                    a.flush()
                shards.append(dict(start=writer['start'], stop=writer['stop'], **writer['files']))
                writer = None
        (spool_dir / f'{b:03d}.bin').unlink()
    if writer is not None:   # truncated last shard: drop it, the size is not reached
        for name in writer['files'].values():
            (out / name).unlink()
        writer = None
    spool_dir.rmdir()
    timings['bucket_pass_s'] = time.time() - t2
    available = BASE + eligible
    reached = [t for t in targets if t <= available and t <= (shards[-1]['stop'])]
    for day, inv in zip(h_days, inventory.values()):
        i = h_days.index(day)
        inv['holdout_excluded'] = int(held[i])
        inv['eligible_new'] = int(elig_day[i])
    day_share = {str(t): {d: round(float(day_at_target[t][i]) / t, 6) for i, d in enumerate(h_days)}
                 for t in reached if t in day_at_target}
    eligible_share = {d: round(float(elig_day[i] + day_at_target[BASE][i]) / available, 6) for i, d in enumerate(h_days)}
    commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', '--', str(HERE)], text=True).strip())
    provenance = dict(
        version=1, inputs=dict(pins=pins, csv_members={d: dict(name=csv_name(d), zip_member=members[csv_name(d)]['name'],
                                                               sha256=csv_pins[d], zip_crc32=members[csv_name(d)]['zip_crc32'],
                                                               bytes=members[csv_name(d)]['compressed_bytes'])
                                                       for d in h_days},
                              zip_md5_asserted=False, doi=fetch['doi']),
        partition=dict(reference_days=h_days, excluded_days=meta['days']['C1'] + meta['days']['C2'] + meta['days']['E'],
                       holdout_apps=holdout.tolist(), holdout_app_names=[app_map.get(int(c)) for c in holdout],
                       holdout_codes_absent_from_mapping=missing_holdout,
                       prior_sample='XS W40 global hash ranks 0..1,399,999 (all days): any content-identical CSV row is excluded',
                       prior_unique_fingerprints=int(len(prior.h1))),
        app_code_to_name={str(k): v for k, v in sorted(app_map.items())},
        app_names_without_xs_code=dict(sorted(unmapped_rows.items())),
        app_unmapped_rule='not held out (all held-out codes are mapped; bijection); label APP=-1; rows counted before '
                          'any size cut',
        category_code_to_name={str(k): v for k, v in sorted(cat_map.items())},
        inventory=inventory, eligible_new=int(eligible), available_total=int(available),
        fingerprint='two mix64 chains over raw bytes of all fields except ID/APP/CATEGORY, XS dtypes',
        rank_rule=f'ascending mix64(CSV_ID ^ mix64(H-day index ^ mix64({SEED})))',
        row_uid_rule='XS rows: XS ID; full-CSV rows: (1<<32) | CSV ID (separate namespaces)',
        day_share_at_size=day_share, day_share_available=eligible_share,
        limit_rows_per_day=limit_rows, timings=timings,
        peak_rss_bytes=peak_rss(), preparation_commit=commit, preparation_dirty=dirty,
        preparation_files={p.name: sha(p) for p in (HERE / 'prepare_w40.py', HERE / 'w40csv.py', HERE / 'prepare.py')})
    provenance['timings']['total_s'] = time.time() - started
    dump(out / 'w40-provenance.json', provenance)
    aux = sorted({v for f in fixed.values() for k, v in f.items() if isinstance(v, str) and v.endswith('.npy')}
                 | {'w40-provenance.json'})
    dump(out / 'manifest.json', dict(
        version=2, name='cesnet-tls22-familiarity-fold0-w40full', rows=reached, eligible=int(available),
        shards=[s for s in shards if s['stop'] <= max(reached)],
        queries={'A': 'queries-A.npy', 'B': 'queries-B.npy'}, query_keys='query-keys.npy',
        counts={'A': 'counts-A.npy', 'B': 'counts-B.npy'}, fixed_roles=fixed, auxiliary=aux,
        schema_sha256=sha(out / 'schema.json'), source_sha256=XS, prepared_metadata_sha256=META,
        source='https://doi.org/10.5281/zenodo.10610895', license='CC BY 4.0',
        attribution='Jan Luxemburk and Tomas Cejka, CESNET-TLS22. Derived binned and selected flows.',
        reference_order='archived physical order to 447000; thereafter ascending rank key over eligible full-W40 H rows',
        label_policy='labels-*.npy and *-labels.npy are evaluation metadata only; never retrieval features',
        preparation_commit=commit, preparation_dirty=dirty,
        files={p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}))
    print(json.dumps(dict(reached=reached, available=available, eligible_new=eligible,
                          seconds=time.time() - started, peak_rss_bytes=peak_rss()), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('package_a', type=Path)
    p.add_argument('package_b', type=Path)
    p.add_argument('raw_csv', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--limit-rows', type=int, default=None, help='smoke only: CSV rows per day (relaxes completeness)')
    p.add_argument('--targets', type=lambda s: tuple(int(x) for x in s.split(',')), default=TARGETS)
    p.add_argument('--shard-stops', type=lambda s: tuple(int(x) for x in s.split(',')), default=SHARD_STOPS)
    a = p.parse_args()
    prepare(a.data, a.package_a, a.package_b, a.raw_csv, a.out, a.limit_rows, a.targets, a.shard_stops)
