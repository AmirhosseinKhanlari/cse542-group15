"""Bounded two-pass workload generator.

Pass A reads only the label columns (APP, CATEGORY) of every day table in bounded chunks. It derives the label
space, the optional application-holdout fold and, per role, the keyed hash ranks that select capped rows.
Pass B streams full records again in bounded chunks, projects them with the unchanged
`cesnet_tls22_prepare.project`, and writes them to per-role, per-day Parquet shards in replay order through
bounded on-disk buckets. The features and the label sidecar are written as separate files with identical row-group
cuts.

Memory: O(source rows) for the 2-byte label columns and the 8-byte keys of the role days (about 120 MB for the full
10M-row XS file), plus one chunk, one bucket and the edge-fit matrix (`edges.rows` x 116 float64). Feature volume
never accumulates in memory. Measured numbers: docs/developer/workload-generator.md.

What reuse guarantees: row keys, hash ranks, projection and edge fitting are the M2 functions
(`row_keys`, `project`, `drift_psi.fit_reference`), so the TRAIN and STREAM rows of a workload equal the M2 staged
reference and query rows of the same hash ranks, bit for bit (tests/test_workload_generator.py).
"""
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from drift_detection.drift_psi import N_BINS, fit_reference
from experiments import cesnet_tls22_prepare as prep
from pipeline.drift_adapter import _RESERVED_COLUMNS
from pipeline.workload import manifest as mf
from pipeline.workload.folds import holdout_folds
from pipeline.workload.spec import ROLES, TASKS, sha256_json

KEY = 'row_uid'                         # the dataset's globally unique ID (u4); never a feature
LABEL_SIDECAR = ('row_uid', 'rank', 'APP', 'CATEGORY', 'source_position')
# Never allowed in a feature shard: dataset labels, keys, provenance and every reserved Android column.
FORBIDDEN_FEATURES = frozenset(_RESERVED_COLUMNS | {'ID', 'APP', 'CATEGORY', 'rank', 'eligible', 'is_null',
                                                   'source_position', 'day'})
TAG_ELIGIBLE, TAG_HOLD_NULL, TAG_LABEL = 0xE11, 0xB01, 0x1AB
MISSING_RULE = 'non-finite value -> bin -1 (drift_psi.bin_indices); no missing cells in CESNET-TLS22 XS'


class BuildError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------- hashing

def salt(seed, tag):
    return prep.mix64(np.array([np.uint64(seed) ^ np.uint64(tag)], dtype=np.uint64))[0]


def uid_hash(row_uid, salt_value):
    return prep.mix64(np.asarray(row_uid, dtype=np.uint64) ^ salt_value)


def uid_fraction_below(row_uid, salt_value, fraction):
    """Deterministic per-row Bernoulli(fraction) from the row's own ID (independent of caps and order)."""
    return (uid_hash(row_uid, salt_value) >> np.uint64(11)).astype(np.float64) / 2.0**53 < fraction


def day_keys(spec, day, rows):
    """M2-compatible keyed hash of every row position of one day table."""
    for week_number, week in enumerate(spec['weeks']):
        if day in week:
            return prep.row_keys(week.index(day), 0, rows, spec['seed'] + week_number)
    raise BuildError(f'{day} is not in any week')


def feature_names():
    return [name for name, *_ in prep.feature_columns()]


# ----------------------------------------------------------------------------------------------- pass A

def _scan_labels(source, chunk_rows):
    out = {}
    for day, rows in source.days():
        app = np.empty(rows, np.int16)
        cat = np.empty(rows, np.int16)
        for a, b in prep._chunks(rows, chunk_rows):
            app[a:b] = source.read(day, a, b, field='APP')
            cat[a:b] = source.read(day, a, b, field='CATEGORY')
        out[day] = (app, cat)
    return out


def _select(spec, days, labels, holdout):
    """Per role: hash-rank selection of capped rows. Returns {role: {day: (positions, ranks)}} and a summary."""
    onset = spec['scenario'].get('onset_day')
    selection, summary = {}, {}
    for role, cfg in spec['roles'].items():
        keys, day_index, positions = [], [], []
        excluded = 0
        for i, day in enumerate(cfg['days']):
            k = day_keys(spec, day, days[day])
            keep = np.ones(days[day], bool)
            if holdout is not None and (role != 'STREAM' or day < onset):
                novel = np.isin(labels[day][0], holdout)
                excluded += int(novel.sum())
                keep &= ~novel
            pos = np.flatnonzero(keep)
            keys.append(k[pos])
            day_index.append(np.full(len(pos), i, np.int32))
            positions.append(pos.astype(np.int64))
        keys, day_index, positions = np.concatenate(keys), np.concatenate(day_index), np.concatenate(positions)
        if len(np.unique(keys)) != len(keys):
            raise BuildError(f'{role}: row-key collision; choose another seed')
        population, cap = len(keys), cfg['cap']
        chosen = np.argpartition(keys, cap - 1)[:cap] if cap is not None and cap < population else np.arange(population)
        chosen = chosen[np.argsort(keys[chosen], kind='stable')]          # rank r = r-th smallest key
        rank = np.empty(population, np.int64)
        rank[chosen] = np.arange(len(chosen))
        per_day = {}
        chosen_mask = np.zeros(population, bool)
        chosen_mask[chosen] = True
        del keys, chosen
        for i, day in enumerate(cfg['days']):
            idx = np.flatnonzero(chosen_mask & (day_index == i))          # ascending source position
            per_day[day] = (positions[idx], rank[idx])
        del chosen_mask, positions, rank, day_index
        selection[role] = per_day
        summary[role] = {'population_rows': population, 'cap': cap, 'rows': int(sum(len(v[0]) for v in per_day.values())),
                         'cap_reached': cap is not None and population >= cap,
                         'holdout_rows_excluded': excluded}
    return selection, summary


# ----------------------------------------------------------------------------------------------- pass B

def _arrow_schema(source, day):
    feats = prep.project(source.read(day, 0, 1))
    fields = [pa.field(KEY, pa.uint32())] + [pa.field(n, pa.from_numpy_dtype(feats[n].dtype)) for n in feature_names()]
    return pa.schema(fields)


def _label_schema(role):
    fields = [pa.field('row_uid', pa.uint32()), pa.field('rank', pa.int64()), pa.field('APP', pa.int16()),
              pa.field('CATEGORY', pa.int16()), pa.field('source_position', pa.int64())]
    if role == 'HOLD':
        fields.append(pa.field('is_null', pa.bool_()))
    if role == 'STREAM':
        fields.append(pa.field('eligible', pa.bool_()))
    return pa.schema(fields)


def _write_day(source, spec, role, day, positions, ranks, feature_schema, paths, tmp):
    """Write one role-day in replay order through on-disk buckets. Returns (row_uid in order, extras, fingerprints)."""
    n = len(positions)
    if spec['order'] == 'keyed_permutation':
        out_index = np.empty(n, np.int64)
        out_index[np.argsort(ranks, kind='stable')] = np.arange(n)       # within the day, ascending key
    else:
        out_index = np.arange(n, dtype=np.int64)                           # source (ID) order: sensitivity only
    flows = spec['batches']['flows']
    group_rows = flows if role == 'STREAM' else spec['chunk_rows']
    bucket_rows = max(group_rows, spec['bucket_rows'] // group_rows * group_rows)
    bucket = out_index // bucket_rows
    names = feature_names()
    tmp_schema = pa.schema([pa.field('_out', pa.int64()), *feature_schema,
                            *[f for f in _label_schema('TRAIN') if f.name != 'row_uid']])
    writers = {}
    try:
        for a, b in prep._chunks(source_rows(source, day), spec['chunk_rows']):
            lo, hi = np.searchsorted(positions, [a, b])
            if lo == hi:
                continue
            rec = source.read(day, a, b)[positions[lo:hi] - a]
            feats = prep.project(rec)
            cols = {'_out': out_index[lo:hi], KEY: rec['ID'].astype(np.uint32), **{m: feats[m] for m in names},
                    'rank': ranks[lo:hi], 'APP': rec['APP'].astype(np.int16), 'CATEGORY': rec['CATEGORY'].astype(np.int16),
                    'source_position': positions[lo:hi]}
            table = pa.table({f.name: pa.array(cols[f.name], type=f.type) for f in tmp_schema}, schema=tmp_schema)
            for k in np.unique(bucket[lo:hi]):
                if k not in writers:
                    writers[k] = pq.ParquetWriter(tmp / f'{role}-{day}-{k}.parquet', tmp_schema, compression='none')
                writers[k].write_table(table.filter(pa.array(bucket[lo:hi] == k)))
    finally:
        for w in writers.values():
            w.close()
    label_schema = _label_schema(role)
    feat_writer = pq.ParquetWriter(paths[0], feature_schema, compression='zstd')
    label_writer = pq.ParquetWriter(paths[1], label_schema, compression='zstd')
    order_uid, order_pos, extras, fps, written = [], [], [], [], 0
    try:
        for k in sorted(writers):
            table = pq.read_table(tmp / f'{role}-{day}-{k}.parquet')
            table = table.take(np.argsort(table['_out'].to_numpy(), kind='stable'))
            if not np.array_equal(table['_out'].to_numpy(), np.arange(written, written + table.num_rows)):
                raise BuildError(f'{role} {day}: bucket order is not contiguous')
            uid = table[KEY].to_numpy()
            extra = {}
            if role == 'HOLD':
                extra['is_null'] = uid_fraction_below(uid, salt(spec['seed'], TAG_HOLD_NULL),
                                                      spec['roles']['HOLD']['null_fraction'])
            if role == 'STREAM':
                extra['eligible'] = uid_fraction_below(uid, salt(spec['seed'], TAG_ELIGIBLE),
                                                       spec['roles']['STREAM']['eligible_fraction'])
            feats = table.select([f.name for f in feature_schema])
            labs = pa.table({f.name: (pa.array(extra[f.name]) if f.name in extra else table[f.name])
                             for f in label_schema}, schema=label_schema)
            for start in range(0, table.num_rows, group_rows):
                stop = min(table.num_rows, start + group_rows)
                feat_writer.write_table(feats.slice(start, stop - start))
                label_writer.write_table(labs.slice(start, stop - start))
            order_uid.append(uid)
            order_pos.append(table['source_position'].to_numpy())
            extras.append(extra)
            if role in ('TRAIN', 'STREAM'):
                fps.append(prep._fingerprint([table[m].to_numpy() for m in names]))
            written += table.num_rows
            (tmp / f'{role}-{day}-{k}.parquet').unlink()
    finally:
        feat_writer.close()
        label_writer.close()
    if written != n:
        raise BuildError(f'{role} {day}: wrote {written} of {n} rows')
    uid = np.concatenate(order_uid) if order_uid else np.empty(0, np.uint32)
    pos = np.concatenate(order_pos) if order_pos else np.empty(0, np.int64)
    eligible = np.concatenate([e['eligible'] for e in extras]) if role == 'STREAM' and extras else np.empty(0, bool)
    fp = np.concatenate(fps) if fps else np.empty((0, 2), np.uint64)
    return uid, pos, eligible, fp


def source_rows(source, day):
    return dict(source.days())[day]


# ----------------------------------------------------------------------------------------------- edges / schema

def _fit_edges(spec, work, train_days, train_rows_by_day):
    start, rows = spec['edges'].get('start', 0), spec['edges']['rows']
    names = feature_names()
    values = np.empty((rows, len(names)), dtype=np.float64)
    seen = np.zeros(rows, bool)
    for day in train_days:
        if not train_rows_by_day[day]:
            continue
        feats = pq.ParquetFile(work / 'features' / 'TRAIN' / f'{day}.parquet')
        labs = pq.ParquetFile(work / 'labels' / 'TRAIN' / f'{day}.parquet')
        for g in range(feats.num_row_groups):
            rank = labs.read_row_group(g, columns=['rank'])['rank'].to_numpy()
            sel = (rank >= start) & (rank < start + rows)
            if sel.any():
                table = feats.read_row_group(g, columns=names)
                for j, name in enumerate(names):
                    values[rank[sel] - start, j] = table[name].to_numpy()[sel]
                seen[rank[sel] - start] = True
    if not seen.all():
        raise BuildError(f'edge-fit rows: {int(seen.sum())} of {rows} TRAIN ranks [{start}, {start + rows}) exist')
    ref = fit_reference(pd.DataFrame(values, columns=names, copy=False), names)
    return ref, [n for n in names if n not in ref]


def _schema(spec, feature_schema, ref, dropped, vocab):
    columns = []
    for name, src, channel, position in prep.feature_columns():
        columns.append({'name': name, 'type': str(feature_schema.field(name).type), 'source': src,
                        'ppi_channel': None if channel is None else prep.PPI_CHANNELS[channel],
                        'ppi_position': position})
    schema = {
        'schema_version': 1, 'dataset': spec['dataset']['name'], 'key_column': KEY, 'raw_columns': columns,
        'feature_sets': {fs: [n for n in prep.FEATURE_SETS[fs] if n in ref] for fs in ('A', 'B')},
        'binning': {'method': 'drift_detection.drift_psi.fit_reference (deciles, merged duplicate edges, '
                              'constant features dropped)', 'n_bins': N_BINS,
                    'edge_rows': {'role': 'TRAIN', 'rank_start': spec['edges'].get('start', 0),
                                  'rows': spec['edges']['rows']},
                    'edges': {n: ref[n]['edges'] for n in ref}, 'dropped_constant': dropped,
                    'missing_rule': MISSING_RULE},
        'label_space': {task: vocab[task] for task in TASKS},
        'label_space_note': 'fixed output space: every label value present anywhere in the source file',
    }
    schema['schema_id'] = sha256_json(schema)
    return schema


# ----------------------------------------------------------------------------------------------- schedule / plan

def _schedule(stream_days, stream_uid, flows):
    rows, offset = [], 0
    for i, day in enumerate(stream_days):
        n = len(stream_uid[day])
        for g, start in enumerate(range(0, n, flows)):
            size = min(flows, n - start)
            rows.append((len(rows), i, g, size, offset))
            offset += size
    return np.array(rows, dtype=np.int64).reshape(-1, 5)


def _label_plan(spec, schedule, uid, eligible):
    per_batch = spec['labels']['per_batch']
    s = salt(spec['labels']['seed'], TAG_LABEL)
    batches, positions = [], []
    for t, _, _, size, offset in schedule:
        cand = offset + np.flatnonzero(eligible[offset:offset + size])
        if per_batch and len(cand):
            take = cand[np.argsort(uid_hash(uid[cand], s), kind='stable')[:per_batch]]
            positions.append(np.sort(take))
            batches.append(np.full(len(take), t, np.int32))
    if positions:
        return np.concatenate(batches), np.concatenate(positions).astype(np.int64)
    return np.empty(0, np.int32), np.empty(0, np.int64)


# ----------------------------------------------------------------------------------------------- checks

def check(work, spec, schema, holdout):
    """Leakage and consistency checks from the written files only. Returns {name: bool}."""
    work = Path(work)
    results = {}
    uids, names = {}, ['row_uid'] + feature_names()
    schema_ok = align_ok = days_ok = True
    for role, cfg in spec['roles'].items():
        files = sorted(p.stem for p in (work / 'features' / role).glob('*.parquet'))
        days_ok &= files == cfg['days']
        parts = []
        for day in cfg['days']:
            feats = pq.ParquetFile(work / 'features' / role / f'{day}.parquet')
            labs = pq.ParquetFile(work / 'labels' / role / f'{day}.parquet')
            schema_ok &= feats.schema_arrow.names == names and not FORBIDDEN_FEATURES & set(feats.schema_arrow.names)
            align_ok &= feats.num_row_groups == labs.num_row_groups
            for g in range(min(feats.num_row_groups, labs.num_row_groups)):
                a = feats.read_row_group(g, columns=['row_uid'])['row_uid'].to_numpy()
                b = labs.read_row_group(g, columns=['row_uid'])['row_uid'].to_numpy()
                align_ok &= np.array_equal(a, b)
            lab = pq.read_table(work / 'labels' / role / f'{day}.parquet')
            parts.append(lab)
            if holdout is not None and (role != 'STREAM' or day < spec['scenario']['onset_day']):
                results.setdefault('holdout_absent_outside_stream_and_before_onset', True)
                results['holdout_absent_outside_stream_and_before_onset'] &= \
                    not np.isin(lab['APP'].to_numpy(), holdout).any()
        table = pa.concat_tables(parts) if parts else None
        uid = table['row_uid'].to_numpy() if table is not None else np.empty(0, np.uint32)
        results[f'{role}_row_uid_unique'] = len(np.unique(uid)) == len(uid)
        results[f'{role}_cap_respected'] = cfg['cap'] is None or len(uid) <= cfg['cap']
        rank = np.sort(table['rank'].to_numpy()) if table is not None else np.empty(0)
        results[f'{role}_ranks_contiguous'] = np.array_equal(rank, np.arange(len(rank)))
        uids[role] = np.sort(uid)
    results['feature_shards_have_no_label_or_key_columns'] = bool(schema_ok)
    results['features_and_labels_row_aligned'] = bool(align_ok)
    results['role_files_match_spec_days'] = bool(days_ok)
    roles = list(uids)
    results['roles_pairwise_disjoint'] = all(
        len(np.intersect1d(uids[a], uids[b], assume_unique=True)) == 0
        for i, a in enumerate(roles) for b in roles[i + 1:])
    earlier = [d for r, c in spec['roles'].items() if r != 'STREAM' for d in c['days']]
    results['stream_strictly_later'] = not earlier or min(spec['roles']['STREAM']['days']) > max(earlier)
    # Stream schedule and label plan.
    schedule = np.load(work / 'stream' / 'schedule.npy')
    plan_batch = np.load(work / 'stream' / 'label_plan_batch.npy')
    plan_pos = np.load(work / 'stream' / 'label_plan_position.npy')
    plan_uid = np.load(work / 'stream' / 'label_plan_row_uid.npy')
    flows = spec['batches']['flows']
    stream_parts = [pq.read_table(work / 'labels' / 'STREAM' / f'{d}.parquet', columns=['row_uid', 'eligible'])
                    for d in spec['roles']['STREAM']['days']]
    stream = pa.concat_tables(stream_parts)
    s_uid, s_elig = stream['row_uid'].to_numpy(), stream['eligible'].to_numpy()
    batches_ok = bool((schedule[:, 3] <= flows).all() and (schedule[:, 3] > 0).all()
                      and int(schedule[:, 3].sum()) == len(s_uid)
                      and np.array_equal(schedule[:, 4], np.r_[0, np.cumsum(schedule[:-1, 3])].astype(np.int64)))
    for i, day in enumerate(spec['roles']['STREAM']['days']):
        meta = pq.ParquetFile(work / 'features' / 'STREAM' / f'{day}.parquet').metadata
        sizes = [meta.row_group(g).num_rows for g in range(meta.num_row_groups)]
        mine = schedule[schedule[:, 1] == i]
        batches_ok &= sizes == mine[:, 3].tolist() and mine[:, 2].tolist() == list(range(len(mine)))
    results['batches_are_row_groups_within_one_day'] = bool(batches_ok)
    in_batch = (plan_pos >= schedule[plan_batch, 4]) & (plan_pos < schedule[plan_batch, 4] + schedule[plan_batch, 3]) \
        if len(plan_pos) else np.array([True])
    results['label_plan_rows_in_their_batch'] = bool(in_batch.all())
    results['label_plan_only_eligible_rows'] = bool(s_elig[plan_pos].all()) if len(plan_pos) else True
    results['label_plan_uid_matches_stream'] = bool(np.array_equal(s_uid[plan_pos], plan_uid))
    pos_parts = [pq.read_table(work / 'labels' / 'STREAM' / f'{d}.parquet', columns=['source_position'])
                 for d in spec['roles']['STREAM']['days']]
    results['stream_key_arrays_match_sidecar'] = bool(
        np.array_equal(np.load(work / 'stream' / 'row_uid.npy'), s_uid)
        and np.array_equal(np.load(work / 'stream' / 'source_position.npy'),
                           np.concatenate([t['source_position'].to_numpy() for t in pos_parts])))
    results['label_plan_per_batch_budget'] = bool(
        len(plan_batch) == 0 or np.bincount(plan_batch).max() <= spec['labels']['per_batch'])
    results['eval_only_rows_never_labelled'] = not bool((~s_elig[plan_pos]).any()) if len(plan_pos) else True
    results['label_delay_at_least_one_batch'] = spec['labels']['delay_batches'] >= 1
    results['schema_id_matches'] = sha256_json({k: v for k, v in schema.items() if k != 'schema_id'}) == schema['schema_id']
    return {k: bool(v) for k, v in sorted(results.items())}


# ----------------------------------------------------------------------------------------------- build

def build(spec, source, out, *, meter=None):
    """Generate a workload into `out` (must not exist) atomically. Returns the manifest."""
    from pipeline.bench.measure import PhaseMeter
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'{out} exists; workloads are immutable')
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'.{out.name}.partial-', dir=out.parent))
    os.chmod(work, 0o755)
    timings = {}
    with PhaseMeter('P0_workload_build') as phase:
        manifest = _build(spec, source, work, timings)
    record = {'record_kind': 'workload_build', 'schema_version': 1, 'workload_id': manifest['workload_id'],
              'content_id': manifest['content_id'], 'phase': phase.record, 'subphase_wall_seconds': timings}
    (work / mf.BUILD_RECORD).write_text(json.dumps(record, indent=1, allow_nan=False) + '\n')
    if out.exists():
        raise FileExistsError(f'{out} appeared during the build; the completed workload is in {work}')
    os.rename(work, out)
    return manifest


def _timed(timings, name, started):
    timings[name] = time.perf_counter() - started


def _build(spec, source, work, timings):
    t = time.perf_counter()
    days = dict(source.days())
    for role, cfg in spec['roles'].items():
        missing = [d for d in cfg['days'] if d not in days]
        if missing:
            raise BuildError(f'{role}: source has no day tables {missing}')
    src = source.describe()
    expected = spec['dataset'].get('source_sha256')
    if expected is not None and src['sha256'] != expected:
        raise BuildError(f'source SHA-256 {src["sha256"]} != spec {expected}')
    code = mf.generator_code()
    wid = mf.workload_id(spec, src['sha256'], code['sha256'])
    labels = _scan_labels(source, spec['chunk_rows'])
    _timed(timings, 'pass_a_label_scan', t)
    pairs = np.unique(np.concatenate([np.unique(app.astype(np.int64) * 65536 + (cat.astype(np.int64) + 32768))
                                      for app, cat in labels.values()]))        # per-day unique (APP, CATEGORY)
    pair_app, pair_cat = pairs // 65536, pairs % 65536 - 32768
    vocab = {'APP': sorted(int(v) for v in np.unique(pair_app)), 'CATEGORY': sorted(int(v) for v in np.unique(pair_cat))}
    category_function_of_app = len(np.unique(pair_app)) == len(pairs)
    holdout, scenario = None, dict(spec['scenario'])
    if spec['scenario']['kind'] == 'app_holdout':
        # The fold rule depends on the rows only through each app's majority CATEGORY. When CATEGORY is a function of
        # APP (verified above; true for CESNET-TLS22 XS), one row per (APP, CATEGORY) pair gives identical folds
        # without sorting every source row (tests/test_workload_generator.py checks the equality).
        if category_function_of_app:
            fold_of, _ = holdout_folds(pair_app, pair_cat, spec['scenario']['folds'], spec['scenario']['seed'])
        else:
            all_app = np.concatenate([labels[d][0] for d in sorted(labels)])
            all_cat = np.concatenate([labels[d][1] for d in sorted(labels)])
            fold_of, _ = holdout_folds(all_app, all_cat, spec['scenario']['folds'], spec['scenario']['seed'])
            del all_app, all_cat
        holdout = np.array(sorted(a for a, f in fold_of.items() if f == spec['scenario']['fold']), dtype=np.int64)
        scenario['holdout_apps'] = holdout.tolist()
        scenario['fold_sizes'] = [sum(1 for f in fold_of.values() if f == k) for k in range(spec['scenario']['folds'])]
    t = time.perf_counter()
    selection, summary = _select(spec, days, labels, holdout)
    del labels
    _timed(timings, 'selection', t)
    t = time.perf_counter()
    first_day = next(d for d, n in source.days() if n)
    feature_schema = _arrow_schema(source, first_day)
    stream_uid, stream_eligible, stream_pos, fingerprints = {}, {}, {}, {'TRAIN': [], 'STREAM': []}
    with tempfile.TemporaryDirectory(prefix='.buckets-', dir=work.parent) as tmp:
        for role in ROLES:
            if role not in spec['roles']:
                continue
            (work / 'features' / role).mkdir(parents=True)
            (work / 'labels' / role).mkdir(parents=True)
            for day in spec['roles'][role]['days']:
                positions, ranks = selection[role][day]
                paths = (work / 'features' / role / f'{day}.parquet', work / 'labels' / role / f'{day}.parquet')
                uid, pos, eligible, fp = _write_day(source, spec, role, day, positions, ranks, feature_schema, paths,
                                                    Path(tmp))
                if role == 'STREAM':
                    stream_uid[day], stream_eligible[day], stream_pos[day] = uid, eligible, pos
                if role in fingerprints:
                    fingerprints[role].append(fp)
    _timed(timings, 'pass_b_write_shards', t)
    t = time.perf_counter()
    train_rows = {d: len(selection['TRAIN'][d][0]) for d in spec['roles']['TRAIN']['days']}
    ref, dropped = _fit_edges(spec, work, spec['roles']['TRAIN']['days'], train_rows)
    schema = _schema(spec, feature_schema, ref, dropped, vocab)
    (work / 'schema.json').write_text(json.dumps(schema, indent=1, sort_keys=True, allow_nan=False) + '\n')
    _timed(timings, 'edge_fit_and_schema', t)
    t = time.perf_counter()
    stream_days = spec['roles']['STREAM']['days']
    (work / 'stream').mkdir()
    schedule = _schedule(stream_days, stream_uid, spec['batches']['flows'])
    uid_all = np.concatenate([stream_uid[d] for d in stream_days])
    eligible_all = np.concatenate([stream_eligible[d] for d in stream_days])
    plan_batch, plan_pos = _label_plan(spec, schedule, uid_all, eligible_all)
    pos_all = np.concatenate([stream_pos[d] for d in stream_days]).astype(np.int64)
    # Keys for raw-source replay (ingestion strategies raw_*): source row position and ID of every stream row, in
    # replay order. Keys only; labels stay in the sidecar.
    for name, array in (('schedule', schedule), ('label_plan_batch', plan_batch), ('label_plan_position', plan_pos),
                        ('label_plan_row_uid', uid_all[plan_pos].astype(np.uint32)),
                        ('source_position', pos_all), ('row_uid', uid_all.astype(np.uint32))):
        with (work / 'stream' / f'{name}.npy').open('xb') as f:
            np.lib.format.write_array(f, np.ascontiguousarray(array), allow_pickle=False)
    _timed(timings, 'schedule_and_label_plan', t)
    t = time.perf_counter()
    checks = check(work, spec, schema, holdout)
    if not all(checks.values()):
        raise BuildError(f'leakage/consistency checks failed: {[k for k, v in checks.items() if not v]}')
    _timed(timings, 'checks', t)
    t = time.perf_counter()
    disclosure = {}
    if fingerprints['TRAIN'] and fingerprints['STREAM']:
        train_fp = np.concatenate(fingerprints['TRAIN'])
        stream_fp = np.concatenate(fingerprints['STREAM'])
        candidate = np.isin(stream_fp[:, 0], train_fp[:, 0])           # first 64-bit fingerprint
        second = {}
        for h1, h2 in train_fp[np.isin(train_fp[:, 0], stream_fp[candidate, 0])].tolist():
            second.setdefault(h1, set()).add(h2)
        twins = sum(1 for h1, h2 in stream_fp[candidate].tolist() if h2 in second.get(h1, ()))   # both must match
        disclosure = {'stream_rows_with_exact_raw_twin_in_train': twins, 'stream_rows': int(len(stream_fp)),
                      'note': 'natural duplicates (flows identical in every projected raw value); disclosed, not removed'}
    files = [str(p.relative_to(work)) for p in sorted(work.rglob('*')) if p.is_file()]
    hashed = mf.hash_files(work, files)
    novel_by_day = {}
    if holdout is not None:
        for day in stream_days:
            app = pq.read_table(work / 'labels' / 'STREAM' / f'{day}.parquet', columns=['APP'])['APP'].to_numpy()
            novel_by_day[day] = int(np.isin(app, holdout).sum())
        scenario['novel_rows_by_stream_day'] = novel_by_day
    roles = {}
    for role, cfg in spec['roles'].items():
        uid = np.concatenate([pq.read_table(work / 'labels' / role / f'{d}.parquet', columns=['row_uid'])['row_uid']
                              .to_numpy() for d in cfg['days']])
        counts = {}
        for task in TASKS:
            y = np.concatenate([pq.read_table(work / 'labels' / role / f'{d}.parquet', columns=[task])[task].to_numpy()
                                for d in cfg['days']])
            v, c = np.unique(y, return_counts=True)
            counts[task] = {'classes': int(len(v)), 'min_rows': int(c.min()) if len(c) else 0}
        roles[role] = {**summary[role], 'days': {d: {'rows': int(len(selection[role][d][0])),
                                                     'features': f'features/{role}/{d}.parquet',
                                                     'labels': f'labels/{role}/{d}.parquet'} for d in cfg['days']},
                       'row_uid_sha256': mf.sorted_uid_sha256(uid), 'label_counts': counts}
    if 'HOLD' in roles:
        null = np.concatenate([pq.read_table(work / 'labels' / 'HOLD' / f'{d}.parquet', columns=['is_null'])['is_null']
                               .to_numpy() for d in spec['roles']['HOLD']['days']])
        roles['HOLD']['subroles'] = {'null': int(null.sum()), 'sel': int((~null).sum()),
                                     'rule': 'is_null = mix64(row_uid ^ salt) fraction < null_fraction'}
    roles['TRAIN']['subroles'] = {
        'EDGE': {'rank_start': spec['edges'].get('start', 0), 'rows': spec['edges']['rows']},
        'REF': {'rank_start': 0, 'rows': min(spec['reference']['rows'], roles['TRAIN']['rows'])}}
    manifest = {
        'manifest_version': mf.MANIFEST_VERSION, 'workload_id': wid, 'content_id': mf.content_id(hashed),
        'name': spec.get('name'), 'spec': spec, 'spec_sha256': sha256_json(spec), 'source': src,
        'source_days': {d: int(n) for d, n in days.items()}, 'generator': code,
        'schema': {'path': 'schema.json', 'schema_id': schema['schema_id'],
                   'feature_sets': {k: len(v) for k, v in schema['feature_sets'].items()},
                   'dropped_constant': dropped},
        'label_space': {task: len(v) for task, v in vocab.items()},
        'category_is_function_of_app': bool(category_function_of_app),
        'roles': roles, 'scenario': scenario,
        'semantics': {
            'time_unit': 'day table (the source has no timestamps)',
            'within_day_order': ('synthetic keyed permutation: ascending mix64 row key (M2-compatible); '
                                 'NOT traffic arrival order' if spec['order'] == 'keyed_permutation'
                                 else 'source ID order: a dataset artifact, NOT traffic arrival order'),
            'arrival_rate': 'not defined by the workload; replay rate is chosen by the consumer and is synthetic',
            'labels': 'every flow has a label in the source; availability, budget and delay are simulated',
            'drift': 'natural day-to-day change' if holdout is None else
                     'natural change plus INJECTED unseen-app arrival (artificial) from onset_day'},
        'stream': {'batches': int(len(schedule)), 'rows': int(len(uid_all)), 'flows_per_batch': spec['batches']['flows'],
                   'batches_by_day': {d: int((schedule[:, 1] == i).sum()) for i, d in enumerate(stream_days)},
                   'schedule': 'stream/schedule.npy',
                   'replay_keys': ['stream/row_uid.npy', 'stream/source_position.npy'],
                   'schedule_columns': ['batch', 'stream_day_index', 'row_group', 'rows', 'stream_offset']},
        'labels': {'per_batch': spec['labels']['per_batch'], 'delay_batches': spec['labels']['delay_batches'],
                   'planned_rows': int(len(plan_pos)), 'eligible_rows': int(eligible_all.sum()),
                   'eval_only_rows': int((~eligible_all).sum()),
                   'release_rule': 'labels of batch t are released after batch t + delay_batches '
                                   '(pipeline.update_strategies.ReplayPlan.released_after)',
                   'files': ['stream/label_plan_batch.npy', 'stream/label_plan_position.npy',
                             'stream/label_plan_row_uid.npy']},
        'checks': checks, 'disclosure': disclosure, 'files': hashed,
    }
    _timed(timings, 'hash_and_manifest', t)
    mf.write(work, manifest)
    return manifest


def planned_workload_id(spec, source):
    """The workload_id a build would produce, without building (for caches and dry runs)."""
    return mf.workload_id(spec, source.describe()['sha256'], mf.generator_code()['sha256'])


def remove_partial(path):
    shutil.rmtree(path, ignore_errors=True)
