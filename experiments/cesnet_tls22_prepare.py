"""CESNET-TLS22 milestones M1-M2: verify, inspect, sample, fit bin edges and stage int8 bin matrices.

Every stage is a separate process with a new output directory and a ``memory_<stage>_<mode>.json`` from
``experiments.cesnet_tls22_memory.StageMeter``; run it once plainly (RSS) and once with ``--trace`` (heap).
All reads of the HDF5 input are bounded row ranges (``--chunk-rows``); nothing loads a whole table.

    python -m experiments.cesnet_tls22_prepare verify  RAW.h5 HEADERS.txt OUT
    python -m experiments.cesnet_tls22_prepare inspect RAW.h5 OUT
    python -m experiments.cesnet_tls22_prepare sample  RAW.h5 OUT  [--sizes ...] [--edge-rows N] [--seed S]
    python -m experiments.cesnet_tls22_prepare edges   SAMPLE_DIR OUT
    python -m experiments.cesnet_tls22_prepare stage   SAMPLE_DIR EDGES_DIR OUT

The dataset's labels (APP, CATEGORY) and the record key are written to separate files and are never
feature columns. Duplicate rows are retained.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from experiments.cesnet_tls22_memory import StageMeter

PART_BYTES = 8 * 2**20                      # S3 multipart part size that reproduces the server's 154-part ETag
CHUNK_ROWS = 65536
PPI_LEN = 30
TRAIN_DAYS = tuple(f'D202110{d:02d}' for d in range(4, 11))      # W-2021-40: 4-10 Oct 2021
TEST_DAYS = tuple(f'D202110{d:02d}' for d in range(11, 18))      # W-2021-41: 11-17 Oct 2021
LABEL_COLUMNS = ('APP', 'CATEGORY')
KEY_COLUMNS = ('ID',)
STAT_COLUMNS = ('BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV', 'DURATION', 'PPI_LEN', 'PPI_DURATION', 'PPI_ROUNDTRIPS')
FLAG_COLUMNS = ('TCP_FLAGS', 'TCP_FLAGS_REV') + tuple(
    f'FLAG_{f}{s}' for f in ('CWR', 'ECE', 'URG', 'ACK', 'PSH', 'RST', 'SYN', 'FIN') for s in ('', '_REV'))
PPI_CHANNELS = ('IPT', 'DIR', 'SIZE')       # row order of the (3, 30) PPI array [verified by `inspect`]
PPI_COLUMN = re.compile(r'^PPI_(IPT|DIR|SIZE)_(\d+)$')


def _json(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
        f.write('\n')


def _sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _open(path):
    import tables
    tables.set_blosc_max_threads(1)
    return tables.open_file(str(path), mode='r')


def _day_tables(h5):
    return sorted((t for t in h5.walk_nodes('/', classname='Table')), key=lambda t: t._v_pathname)


def _chunks(n, chunk_rows):
    for start in range(0, n, chunk_rows):
        yield start, min(n, start + chunk_rows)


# ------------------------------------------------------------------------------------------ verify (M1)

def verify(raw, headers, out):
    """Size, SHA-256, MD5 and the locally recomputed S3 multipart ETag against the server's ETag header."""
    raw, out = Path(raw), Path(out)
    text = Path(headers).read_text(errors='replace')
    final = text.split('HTTP/')[-1]
    etag = re.search(r'(?im)^etag:\s*"?([^"\r\n]+)"?', final)
    length = re.search(r'(?im)^content-length:\s*(\d+)', final)
    modified = re.search(r'(?im)^last-modified:\s*(.+?)\s*$', final)
    location = re.search(r'(?im)^location:\s*(\S+)', text)
    with StageMeter('verify', out, trace=TRACE) as meter:
        sha, md5, parts = hashlib.sha256(), hashlib.md5(), []
        size = 0
        with raw.open('rb') as f:
            while block := f.read(PART_BYTES):
                sha.update(block)
                md5.update(block)
                parts.append(hashlib.md5(block).digest())
                size += len(block)
        multipart = f'{hashlib.md5(b"".join(parts)).hexdigest()}-{len(parts)}'
        server = etag.group(1) if etag else None
        report = {
            'file': raw.name, 'bytes': size, 'sha256': sha.hexdigest(), 'md5': md5.hexdigest(),
            'computed_s3_multipart_etag': multipart, 'part_bytes': PART_BYTES,
            'server_etag': server, 'server_content_length': int(length.group(1)) if length else None,
            'server_last_modified': modified.group(1) if modified else None,
            # The signed redirect's query string is a temporary credential; record only host and path.
            'redirect_target': location.group(1).split('?')[0] if location else None,
            'etag_matches': server == multipart,
            'length_matches': length is not None and int(length.group(1)) == size,
        }
        meter.extra.update(report)
    _json(out / 'verify.json', report)
    if not (report['etag_matches'] and report['length_matches']):
        raise SystemExit(f'verification failed: {report}')
    print(json.dumps(report, indent=2))


# ----------------------------------------------------------------------------------------- inspect (M1)

def _describe(table):
    return {
        'path': table._v_pathname, 'rows': int(table.nrows),
        'columns': {name: {'dtype': str(table.coldtypes[name]), 'shape': list(table.coldescrs[name].shape)}
                    for name in table.colnames},
        'filters': str(table.filters), 'chunkshape': list(table.chunkshape) if table.chunkshape else None,
    }


def inspect(raw, out, chunk_rows=CHUNK_ROWS):
    """Bounded full scan: schema, per-day rows, NaN counts, ID uniqueness, labels and PPI padding checks."""
    out = Path(out)
    with StageMeter('inspect', out, trace=TRACE) as meter, _open(raw) as h5:
        tables_ = _day_tables(h5)
        schema = [_describe(t) for t in tables_]
        nan = {}
        app, cat = {}, {}
        ids = []
        id_is_row_position = {}
        ppi = {'rows': 0, 'ppi_len_hist': np.zeros(PPI_LEN + 1, np.int64),
               'dir_zero_beyond_len': 0, 'dir_nonzero_beyond_len': 0, 'size_zero_beyond_len': 0,
               'size_nonzero_beyond_len': 0, 'ipt_zero_beyond_len': 0, 'ipt_nonzero_beyond_len': 0,
               'dir_zero_within_len': 0, 'size_zero_within_len': 0, 'ipt_zero_within_len': 0,
               'ipt_zero_within_len_after_first': 0, 'cells_within_len': 0, 'cells_beyond_len': 0,
               'dir_values': {}, 'ppi_len_gt_packets_total': 0}
        for t in tables_:
            for a, b in _chunks(t.nrows, chunk_rows):
                rec = t.read(a, b)
                for name in rec.dtype.names:
                    col = rec[name]
                    if col.dtype.kind == 'f':
                        nan[name] = nan.get(name, 0) + int(np.count_nonzero(~np.isfinite(col)))
                ids.append(np.asarray(rec['ID']).astype(np.int64, copy=False).copy())
                same = bool(np.array_equal(rec['ID'], np.arange(a, b)))
                id_is_row_position[t._v_pathname] = id_is_row_position.get(t._v_pathname, True) and same
                for counts, name in ((app, 'APP'), (cat, 'CATEGORY')):
                    values, c = np.unique(rec[name], return_counts=True)
                    for v, n in zip(values.tolist(), c.tolist()):
                        counts[v] = counts.get(v, 0) + n
                if 'PPI' in rec.dtype.names:
                    p = np.asarray(rec['PPI'])
                    length = np.asarray(rec['PPI_LEN']).astype(np.int64)
                    ppi['rows'] += len(rec)
                    ppi['ppi_len_hist'] += np.bincount(np.clip(length, 0, PPI_LEN), minlength=PPI_LEN + 1)
                    pos = np.arange(PPI_LEN)
                    beyond = pos[None, :] >= length[:, None]
                    within = ~beyond
                    ipt, dirs, size = p[:, 0, :], p[:, 1, :], p[:, 2, :]
                    ppi['cells_within_len'] += int(within.sum())
                    ppi['cells_beyond_len'] += int(beyond.sum())
                    for chan, arr in (('dir', dirs), ('size', size), ('ipt', ipt)):
                        z = arr == 0
                        ppi[f'{chan}_zero_beyond_len'] += int((z & beyond).sum())
                        ppi[f'{chan}_nonzero_beyond_len'] += int((~z & beyond).sum())
                        ppi[f'{chan}_zero_within_len'] += int((z & within).sum())
                    ppi['ipt_zero_within_len_after_first'] += int(((ipt == 0) & within & (pos[None, :] > 0)).sum())
                    v, c = np.unique(dirs, return_counts=True)
                    for x, n in zip(v.tolist(), c.tolist()):
                        ppi['dir_values'][x] = ppi['dir_values'].get(x, 0) + n
                    if 'PACKETS' in rec.dtype.names:
                        total = np.asarray(rec['PACKETS']).astype(np.int64) + np.asarray(rec['PACKETS_REV']).astype(np.int64)
                        ppi['ppi_len_gt_packets_total'] += int((length > total).sum())
            meter.extra.setdefault('tables_scanned', []).append(t._v_pathname)
        all_ids = np.concatenate(ids)
        del ids
        all_ids.sort(kind='stable')
        duplicate_ids = int(np.count_nonzero(all_ids[1:] == all_ids[:-1]))
        report = {
            'file': Path(raw).name, 'tables': schema, 'total_rows': int(sum(s['rows'] for s in schema)),
            'nonfinite_counts': nan, 'id': {'min': int(all_ids[0]), 'max': int(all_ids[-1]),
                                            'duplicate_values_global': duplicate_ids,
                                            'equals_row_position_per_table': id_is_row_position},
            'app_counts': {str(k): v for k, v in sorted(app.items())},
            'category_counts': {str(k): v for k, v in sorted(cat.items())},
            'ppi': {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ppi.items()},
        }
        meter.extra.update(total_rows=report['total_rows'], duplicate_ids=duplicate_ids)
    _json(out / 'inspect.json', report)
    print(json.dumps({k: report[k] for k in ('total_rows', 'id', 'nonfinite_counts')}, indent=2))


# ------------------------------------------------------------------------------------- sample (M2)

MAIN_SIZES = (30_000, 100_000, 500_000, 1_000_000)
EDGE_ROWS = 100_000
DRAWS, DRAW_ROWS = 3, 100_000
QUERY_ROWS = 2_000
_M1, _M2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


def mix64(x):
    """SplitMix64 finalizer (vectorized, wrapping uint64): a fixed, documented, non-cryptographic mixer."""
    with np.errstate(over='ignore'):
        z = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
        return z ^ (z >> np.uint64(31))


def row_keys(day_index, start, stop, seed):
    """Stable record key: (day table, row position). Hash = mix64(seed, day, position)."""
    pos = np.arange(start, stop, dtype=np.uint64)
    return mix64(pos ^ mix64(np.uint64(day_index) ^ mix64(np.full(1, seed, np.uint64)))[0])


def feature_columns():
    """Projected raw feature columns in fixed order: (name, source column, ppi channel, ppi position)."""
    cols = [(c, c, None, None) for c in STAT_COLUMNS + FLAG_COLUMNS]
    for ch, channel in enumerate(PPI_CHANNELS):
        cols += [(f'PPI_{channel}_{i + 1}', 'PPI', ch, i) for i in range(PPI_LEN)]
    return cols


def project(rec):
    """Structured HDF5 records -> dict of 1-D raw feature arrays (booleans as uint8; values unchanged)."""
    out = {}
    for name, src, ch, pos in feature_columns():
        v = rec[src] if ch is None else rec[src][:, ch, pos]
        out[name] = v.astype(np.uint8) if v.dtype == np.bool_ else v
    return out


def _rank_population(h5, days, seed, need, chunk_rows):
    """Hash every row of the given day tables; return the threshold hash of the ``need``-th smallest."""
    hashes = []
    for t in _day_tables(h5):
        day = t._v_pathname.rsplit('/', 1)[1]
        if day in days:
            hashes.append(row_keys(days.index(day), 0, t.nrows, seed))
    allh = np.concatenate(hashes)
    if len(np.unique(allh)) != len(allh):
        raise ValueError('hash collision in the population; choose another seed')
    if need > len(allh):
        raise ValueError(f'population has {len(allh)} rows, {need} needed')
    order = np.sort(allh)
    return order[:need], len(allh)


def sample(raw, out, sizes=MAIN_SIZES, edge_rows=EDGE_ROWS, seed=20261127, chunk_rows=CHUNK_ROWS):
    """Select reference, edge-fit, draw and query rows by keyed hash rank; write raw projected rows.

    Reference population: W-2021-40 (TRAIN_DAYS). Ranks [0, max(sizes)) are the nested reference sizes,
    then ``edge_rows`` edge-fit rows, then DRAWS disjoint draws of DRAW_ROWS. Queries: the QUERY_ROWS
    smallest hashes of W-2021-41 (TEST_DAYS). Every row is real; nothing is replicated.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    out = Path(out)
    n_ref = max(sizes)
    need = n_ref + edge_rows + DRAWS * DRAW_ROWS
    with StageMeter('sample', out, trace=TRACE) as meter, _open(raw) as h5:
        out.mkdir(parents=True, exist_ok=True)
        ref_sorted, ref_pop = _rank_population(h5, TRAIN_DAYS, seed, need, chunk_rows)
        q_sorted, q_pop = _rank_population(h5, TEST_DAYS, seed + 1, QUERY_ROWS, chunk_rows)
        cols = feature_columns()
        writers = {}
        written = {'reference': 0, 'queries': 0}
        for t in _day_tables(h5):
            day = t._v_pathname.rsplit('/', 1)[1]
            if day in TRAIN_DAYS:
                role, days, sorted_h = 'reference', TRAIN_DAYS, ref_sorted
            elif day in TEST_DAYS:
                role, days, sorted_h = 'queries', TEST_DAYS, q_sorted
            else:
                continue
            for a, b in _chunks(t.nrows, chunk_rows):
                h = row_keys(days.index(day), a, b, seed if role == 'reference' else seed + 1)
                rank = np.searchsorted(sorted_h, h)
                keep = (rank < len(sorted_h)) & (sorted_h[np.minimum(rank, len(sorted_h) - 1)] == h)
                if not keep.any():
                    continue
                idx = np.flatnonzero(keep)
                rec = t.read(a, b)[idx]
                feats = project(rec)
                table = pa.table({'rank': pa.array(rank[idx].astype(np.int64)), **{n: pa.array(feats[n]) for n, *_ in cols}})
                labels = pa.table({'rank': pa.array(rank[idx].astype(np.int64)),
                                   'day': pa.array(np.full(len(idx), day)), 'row': pa.array((idx + a).astype(np.int64)),
                                   'ID': pa.array(rec['ID']), 'APP': pa.array(rec['APP']), 'CATEGORY': pa.array(rec['CATEGORY'])})
                for kind, tbl in (('features', table), ('labels', labels)):
                    key = (role, kind)
                    if key not in writers:
                        writers[key] = pq.ParquetWriter(out / f'{role}_{kind}.parquet', tbl.schema, compression='zstd')
                    writers[key].write_table(tbl)
                written[role] += len(idx)
        for w in writers.values():
            w.close()
        layout = {'reference': {'population_rows': ref_pop, 'days': TRAIN_DAYS, 'seed': seed,
                                'ranks': {'reference_sizes': list(sizes), 'reference': [0, n_ref],
                                          'edge_fit': [n_ref, n_ref + edge_rows],
                                          'draws': [[n_ref + edge_rows + k * DRAW_ROWS, n_ref + edge_rows + (k + 1) * DRAW_ROWS]
                                                    for k in range(DRAWS)]},
                                'rows_written': written['reference']},
                  'queries': {'population_rows': q_pop, 'days': TEST_DAYS, 'seed': seed + 1, 'rows_written': written['queries']},
                  'hash': 'mix64 (SplitMix64 finalizer) of (seed, day index, row position); rank = position in sorted hashes',
                  'key': '(day table, row position); see inspect.json for ID uniqueness',
                  'feature_columns': [c[0] for c in cols], 'label_columns': list(LABEL_COLUMNS),
                  'chunk_rows': chunk_rows}
        if written['reference'] != need or written['queries'] != QUERY_ROWS:
            raise ValueError(f'wrote {written}, expected {need} reference and {QUERY_ROWS} query rows')
        meter.extra.update(rows=written)
    layout['files_sha256'] = {p.name: _sha256(p) for p in sorted(out.glob('*.parquet'))}
    _json(out / 'sample.json', layout)
    print(json.dumps({k: layout[k] for k in ('reference', 'queries')}, indent=2, default=str))


# -------------------------------------------------------------------------------------- edges (M2)

def edges(sample_dir, out):
    """Decile bin edges from the edge-fit rows only, with the existing ``drift_psi.fit_reference``."""
    import pandas as pd
    import pyarrow.parquet as pq
    from drift_detection.drift_psi import fit_reference
    sample_dir, out = Path(sample_dir), Path(out)
    layout = json.loads((sample_dir / 'sample.json').read_text())
    lo, hi = layout['reference']['ranks']['edge_fit']
    names = layout['feature_columns']
    with StageMeter('edges', out, trace=TRACE) as meter:
        # Bounded batches: a filtered read_table decodes the whole file in Arrow's pool before filtering
        # (measured 928 MB VmHWM for 1.4M rows). Rows are placed by rank, so the frame order is deterministic.
        values = np.empty((hi - lo, len(names)), dtype=np.float64)
        seen = np.zeros(hi - lo, dtype=bool)
        source = pq.ParquetFile(sample_dir / 'reference_features.parquet')
        for batch in source.iter_batches(batch_size=CHUNK_ROWS, columns=['rank'] + names):
            rank = batch.column('rank').to_numpy()
            sel = (rank >= lo) & (rank < hi)
            if sel.any():
                pos = rank[sel] - lo
                for j, n in enumerate(names):
                    values[pos, j] = batch.column(n).to_numpy()[sel]
                seen[pos] = True
        if not seen.all():
            raise ValueError(f'edge-fit rows {int(seen.sum())} != {hi - lo}')
        frame = pd.DataFrame(values, columns=names, copy=False)
        ref = fit_reference(frame, names)
        dropped = [n for n in names if n not in ref]
        meter.extra.update(rows=hi - lo, kept=len(ref), dropped=dropped)
    if True:
        report = {'edge_fit_ranks': [lo, hi], 'method': 'drift_detection.drift_psi.fit_reference (deciles, merged '
                  'duplicate edges, constant features dropped); applied to every feature', 'dropped_constant': dropped,
                  'reference': {n: {'edges': ref[n]['edges']} for n in ref}}
        _json(out / 'edges.json', report)
    print(json.dumps({'kept': len(ref), 'dropped_constant': dropped}, indent=2))


# --------------------------------------------------------------------------------------- stage (M2)

FEATURE_SETS = {
    'A': STAT_COLUMNS + FLAG_COLUMNS,
    'B': STAT_COLUMNS + FLAG_COLUMNS + tuple(f'PPI_{c}_{i + 1}' for c in PPI_CHANNELS for i in range(PPI_LEN)),
}


def _write_npy(path, array):
    with open(path, 'xb') as f:
        np.lib.format.write_array(f, np.ascontiguousarray(array), allow_pickle=False)


def _parts(layout):
    n_ref = layout['reference']['ranks']['reference'][1]
    draws = layout['reference']['ranks']['draws']
    return [('reference', n_ref, 0)] + [(f'draw{k}', hi - lo, lo) for k, (lo, hi) in enumerate(draws)]


def stage(sample_dir, edges_dir, out, batch_rows=CHUNK_ROWS):
    """Bin the sampled raw rows into int8 matrices in hash-rank order (row r = rank r), labels separate.

    Binning is the existing ``drift_detection.drift_psi.bin_indices`` with the edges from ``edges``.
    Matrices are placed by rank, so the first N rows of ``{A,B}_reference`` are the size-N sample. The
    staged matrices are the only allocations that grow with the sample (rows x features int8).
    """
    import pandas as pd
    import pyarrow.parquet as pq
    from drift_detection.drift_psi import bin_indices
    sample_dir, edges_dir, out = Path(sample_dir), Path(edges_dir), Path(out)
    layout = json.loads((sample_dir / 'sample.json').read_text())
    ref = json.loads((edges_dir / 'edges.json').read_text())['reference']
    names_b = [n for n in FEATURE_SETS['B'] if n in ref]
    names_a = [n for n in FEATURE_SETS['A'] if n in ref]
    cols_a = [names_b.index(n) for n in names_a]
    ref_b = {n: ref[n] for n in names_b}
    parts = _parts(layout) + [('queries', QUERY_ROWS, 0)]
    n_ref = layout['reference']['ranks']['reference'][1]
    with StageMeter('stage', out, trace=TRACE) as meter:
        out.mkdir(parents=True, exist_ok=True)
        mats = {part: np.full((n, len(names_b)), -1, dtype=np.int8) for part, n, _ in parts}
        ppi_len = {part: np.zeros(n, dtype=np.uint8) for part, n, _ in parts}
        labels = {part: np.zeros((n, 2), dtype=np.int16) for part, n, _ in parts}
        raw_fp = {part: np.zeros((n, 2), dtype=np.uint64) for part, n, _ in parts if part != 'queries'}
        filled = {part: 0 for part, _, _ in parts}
        for role in ('reference', 'queries'):
            feats = pq.ParquetFile(sample_dir / f'{role}_features.parquet')
            labs = pq.ParquetFile(sample_dir / f'{role}_labels.parquet')
            for fb, lb in zip(feats.iter_batches(batch_size=batch_rows), labs.iter_batches(batch_size=batch_rows)):
                rank = fb.column('rank').to_numpy()
                if not np.array_equal(rank, lb.column('rank').to_numpy()):
                    raise ValueError('feature and label files are not row-aligned')
                raw = {n: fb.column(n).to_numpy() for n in layout['feature_columns']}
                bins = bin_indices(ref_b, pd.DataFrame({n: raw[n] for n in names_b}))
                if bins.max(initial=-1) > 127:
                    raise ValueError('bin index exceeds int8')
                bins = bins.astype(np.int8)
                fp = _fingerprint([raw[n] for n in layout['feature_columns']]) if role == 'reference' else None
                app, cat = lb.column('APP').to_numpy(), lb.column('CATEGORY').to_numpy()
                if role == 'queries':
                    selections = [('queries', np.ones(len(rank), bool), rank)]
                else:
                    selections = [(part, (rank >= lo) & (rank < lo + n), rank - lo)
                                  for part, n, lo in _parts(layout)]
                for part, sel, pos in selections:
                    if not sel.any():
                        continue
                    p = pos[sel]
                    mats[part][p] = bins[sel]
                    ppi_len[part][p] = np.minimum(raw['PPI_LEN'][sel], 255).astype(np.uint8)
                    labels[part][p, 0], labels[part][p, 1] = app[sel], cat[sel]
                    if fp is not None:
                        raw_fp[part][p] = fp[sel]
                    filled[part] += int(sel.sum())
        expected = {part: n for part, n, _ in parts}
        if filled != expected:
            raise ValueError(f'filled {filled}, expected {expected}')
        files = {}
        for part, m in mats.items():
            for fs, idx in (('B', None), ('A', cols_a)):
                key = f'{fs}_{part}'
                files[key] = f'{key}.i8.npy'
                _write_npy(out / files[key], m if idx is None else m[:, idx])
            files[f'ppi_len_{part}'] = f'ppi_len_{part}.u8.npy'
            _write_npy(out / files[f'ppi_len_{part}'], ppi_len[part])
            files[f'labels_{part}'] = f'labels_{part}.i16.npy'                # [APP, CATEGORY]; never features
            _write_npy(out / files[f'labels_{part}'], labels[part])
            if part in raw_fp:
                files[f'raw_fp_{part}'] = f'raw_fp_{part}.u64.npy'
                _write_npy(out / files[f'raw_fp_{part}'], raw_fp[part])
        meter.extra.update(staged_matrix_bytes=int(sum(m.nbytes for m in mats.values())), rows=filled)
    features = []
    for n in names_b:
        m = PPI_COLUMN.match(n)                  # PPI_{IPT,DIR,SIZE}_{1..30}; not PPI_LEN/PPI_DURATION/...
        features.append({'name': n, 'ppi_position': int(m.group(2)) - 1 if m else None,
                         'ppi_channel': m.group(1) if m else None})
    counts = [len(ref[n]['edges']) + 1 for n in names_b]
    sizes = layout['reference']['ranks']['reference_sizes']
    analyses = []
    for fs in ('A', 'B'):
        analyses.append({'matrix': f'{fs}_reference', 'feature_set': fs, 'population': 'main', 'sizes': sizes,
                         'ppi_len': 'ppi_len_reference' if fs == 'B' else None, 'raw_fp': 'raw_fp_reference'})
        for part, n, _ in _parts(layout)[1:]:
            analyses.append({'matrix': f'{fs}_{part}', 'feature_set': fs, 'population': part,
                             'sizes': [30_000, n], 'ppi_len': f'ppi_len_{part}' if fs == 'B' else None,
                             'raw_fp': f'raw_fp_{part}'})
    manifest = {
        'sample': str(sample_dir), 'edges': str(edges_dir), 'files': files,
        'feature_sets': {'B': {'features': features, 'bin_counts': counts},
                         'A': {'features': [features[i] for i in cols_a], 'bin_counts': [counts[i] for i in cols_a]}},
        'analyses': analyses, 'row_order': 'hash rank (row r has rank r within its part)',
        'files_sha256': {f: _sha256(out / f) for f in sorted(files.values())},
    }
    _json(out / 'stage.json', manifest)
    print(json.dumps({'features': {'A': len(names_a), 'B': len(names_b)}, 'reference_rows': n_ref,
                      'max_bins': max(counts)}))


def _fingerprint(columns):
    """Two independent 64-bit polynomial fingerprints of each row's raw projected values (exact bytes)."""
    h1 = np.full(len(columns[0]), np.uint64(0x243F6A8885A308D3))
    h2 = np.full(len(columns[0]), np.uint64(0x13198A2E03707344))
    with np.errstate(over='ignore'):
        for i, c in enumerate(columns):
            v = np.ascontiguousarray(c)
            bits = v.view(np.uint64) if v.dtype.itemsize == 8 else v.view(f'u{v.dtype.itemsize}').astype(np.uint64)
            h1 = mix64(h1 ^ bits ^ np.uint64(i))
            h2 = mix64(h2 + bits * np.uint64(0x9E3779B97F4A7C15) + np.uint64(2 * i + 1))
    return np.stack([h1, h2], axis=1)


TRACE = False


def main():
    global TRACE
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--trace', action='store_true', help='heap run (tracemalloc); writes only memory JSON')
    sub = p.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('verify')
    v.add_argument('raw'), v.add_argument('headers'), v.add_argument('out')
    i = sub.add_parser('inspect')
    i.add_argument('raw'), i.add_argument('out'), i.add_argument('--chunk-rows', type=int, default=CHUNK_ROWS)
    s = sub.add_parser('sample')
    s.add_argument('raw'), s.add_argument('out')
    s.add_argument('--sizes', type=int, nargs='+', default=list(MAIN_SIZES))
    s.add_argument('--edge-rows', type=int, default=EDGE_ROWS)
    s.add_argument('--seed', type=int, default=20261127)
    s.add_argument('--chunk-rows', type=int, default=CHUNK_ROWS)
    e = sub.add_parser('edges')
    e.add_argument('sample'), e.add_argument('out')
    g = sub.add_parser('stage')
    g.add_argument('sample'), g.add_argument('edges'), g.add_argument('out')
    a = p.parse_args()
    TRACE = a.trace
    if a.cmd == 'verify':
        verify(a.raw, a.headers, a.out)
    elif a.cmd == 'inspect':
        inspect(a.raw, a.out, a.chunk_rows)
    elif a.cmd == 'sample':
        sample(a.raw, a.out, tuple(a.sizes), a.edge_rows, a.seed, a.chunk_rows)
    elif a.cmd == 'edges':
        edges(a.sample, a.out)
    elif a.cmd == 'stage':
        stage(a.sample, a.edges, a.out)


if __name__ == '__main__':
    main()
