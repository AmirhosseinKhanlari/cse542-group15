"""CESNET-TLS22 milestone M3: redundancy statistics and exact layout sizes, without building an index.

    python -m experiments.cesnet_tls22_stats [--trace] run STAGE_DIR OUT [--chunk-rows 65536] [--crosscheck 30000]

For every staged int8 bin matrix (rows in hash-rank order, so the first N rows are the size-N sample):

* tokens: vocabulary ``T`` (sum of bin counts), nonempty tokens ``V``, present and missing cells;
* color classes ``C``: tokens whose posting lists (sets of row positions) are identical. Each row chunk
  is summarized exactly (byte equality of each token's packed membership bits within the chunk) and
  chunks are combined with the repository's exact ``pipeline.partition_refinement.merge_summaries``.
  ``--crosscheck N`` recomputes the size-N partition with the existing ``refine_partition_word`` and the
  existing ``InvertedIndex(colors=True)``, requires identical classes, and compares the computed layout
  bytes with the actual ``arrays()`` bytes of ``BoundedBruteForce`` and ``InvertedIndex``;
* padding attribution (feature set B): a class is padding-induced when it contains a token whose posting
  list equals "flows padded at packet position i" for some i; plus the same counts with padded cells
  encoded as missing (-1) instead of the dataset's zero value (analysis only; changes the semantics);
* distinct binned rows (exact ``np.unique``) and distinct raw projected rows (128-bit row fingerprints),
  multiplicity histograms, and distinct binned rows by packet-sequence length;
* exact persistent ``arrays()`` bytes of the existing layouts (``BoundedBruteForce``; Rust ``BitmapIndex``
  ``bitmap-opt``; ``InvertedIndex`` with and without colors) and of the same bitmap layout with one bitmap
  per color class (the Mantis-inspired representation; computed from C, not built), and the threshold
  ``C < 64 * ceil(F / 16)`` for the color bitmaps to be smaller than the packed matrix.

Snapshots are taken at every configured size in one pass. Duplicate rows are counted, never removed.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments.cesnet_tls22_memory import StageMeter
from pipeline.partition_refinement import PartitionSummary, canonical_summary, merge_summaries

PPI_LEN = 30


# ------------------------------------------------------------------------------------------- inputs

def npy_header(path):
    with open(path, 'rb') as f:
        version = np.lib.format.read_magic(f)
        shape, fortran, dtype = np.lib.format._read_array_header(f, version)
        return shape, fortran, dtype, f.tell()


def read_rows(path, start, stop):
    """Rows [start, stop) of a C-order .npy via plain reads (no memory-mapped pages in RSS)."""
    shape, fortran, dtype, offset = npy_header(path)
    if fortran:
        raise ValueError('expected a C-order array')
    width = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    stop = min(stop, shape[0])
    with open(path, 'rb') as f:
        f.seek(offset + start * width * dtype.itemsize)
        data = np.fromfile(f, dtype=dtype, count=(stop - start) * width)
    return data.reshape((stop - start,) + tuple(shape[1:]))


# ------------------------------------------------------------------------------- partition summaries

def chunk_summary(block, offsets):
    """Exact partition of all tokens of one row block by identical membership (posting) bit vectors.

    Tokens absent from the block share the all-zero class, as in ``refine_partition_word``; counts are the
    posting lengths within the block. Combined across blocks with ``merge_summaries``.
    """
    widths = np.diff(offsets)
    n_tokens = int(offsets[-1])
    width = max((len(block) + 7) // 8, 1)
    bits = np.zeros((n_tokens, width), dtype=np.uint8)
    count = np.zeros(n_tokens, dtype=np.uint32)
    for f, w in enumerate(widths):
        col = block[:, f]
        base = int(offsets[f])
        for b in range(int(w)):
            member = col == b
            c = int(np.count_nonzero(member))
            if c:
                count[base + b] = c
                bits[base + b] = np.packbits(member)
    _, inverse = np.unique(bits.view(np.dtype((np.void, width))).ravel(), return_inverse=True)
    return PartitionSummary(inverse.astype(np.uint32), count)


def nonempty_classes(summary):
    nonempty = np.flatnonzero(summary.token_count > 0)
    cls, first, sizes = np.unique(summary.token_class[nonempty], return_index=True, return_counts=True)
    return nonempty, cls, first, sizes


# ------------------------------------------------------------------------------------- layout bytes

def layout_bytes(rows, features, total_tokens, nonempty, colors, color_entries, present_cells,
                 missing_features, missing_cells, max_bins):
    """Exact ``arrays()`` byte counts of the existing layouts (constructors cited inline)."""
    words64 = math.ceil(rows / 64)
    packed_ok = missing_cells == 0 and max_bins <= 15
    # BoundedBruteForce / rust brute.rs arrays_of: bin_counts u32 + packed u64 words x rows (else int16 bins).
    packed = 4 * features + (8 * math.ceil(features / 16) * rows if packed_ok else 2 * features * rows)

    # rust bitmap.rs BitmapIndex::arrays (bitmap-opt): row_count u32, feature_offsets u32 (F+1), bin_counts
    # u32, bitmaps u64 (n x words), missing_features u16, missing_feature_to_bitmap i32 (F), missing_bitmaps
    # u64, token_to_bitmap u32 (T). The color variant only changes n_bitmaps (one per color class).
    def bitmap_index(n_bitmaps):
        return (4 + 4 * (features + 1) + 4 * features + 8 * n_bitmaps * words64 + 2 * missing_features
                + 4 * features + 8 * missing_features * words64 + 4 * total_tokens)

    # pipeline.flow_retrieval.InvertedIndex.arrays: row_count, feature_offsets, postings u32, posting_offsets
    # (lists + 1), [token_to_color u32 (T)], [missing u32, missing_offsets u32 (F + 1)].
    missing_part = 4 * missing_cells + 4 * (features + 1) if missing_cells else 0
    inverted = 4 + 4 * (features + 1) + 4 * present_cells + 4 * (total_tokens + 1) + missing_part
    color_postings = 4 + 4 * (features + 1) + 4 * color_entries + 4 * (colors + 1) + 4 * total_tokens + missing_part
    return {
        'packed': packed, 'bitmap': bitmap_index(nonempty), 'color_bitmap': bitmap_index(colors),
        'inverted_postings': inverted, 'color_postings': color_postings,
    }


# ------------------------------------------------------------------------------------- statistics

def entropy_bits(token_counts, offsets, rows):
    """Sum over features of the empirical bin entropy (bits per row); context, not a layout."""
    total = 0.0
    for f in range(len(offsets) - 1):
        c = token_counts[offsets[f]:offsets[f + 1]].astype(np.float64)
        c = c[c > 0]
        if rows and len(c):
            p = c / rows
            total += float(-(p * np.log2(p)).sum())
    return total


def row_view(matrix):
    m = np.ascontiguousarray(matrix)
    return m.view(np.dtype((np.void, m.dtype.itemsize * m.shape[1]))).ravel()


def multiplicity(rows_view):
    _, counts = np.unique(rows_view, return_counts=True)
    hist = np.bincount(np.minimum(counts, 1000)) if len(counts) else np.zeros(1, int)
    n = int(counts.sum())
    return {
        'rows': n, 'distinct': int(len(counts)), 'distinct_fraction': len(counts) / n if n else None,
        'rows_in_duplicate_groups': int(counts[counts > 1].sum()),
        'groups_with_multiplicity_ge_2': int((counts > 1).sum()),
        'max_multiplicity': int(counts.max()) if len(counts) else 0,
        'multiplicity_histogram_capped_1000': {str(i): int(v) for i, v in enumerate(hist) if v and i},
    }


def token_name(names, offsets, t):
    f = int(np.searchsorted(offsets, t, side='right') - 1)
    return f'{names[f]}#bin{int(t - offsets[f])}'


def analyze(stage, files, fsmeta, job, chunk_rows):
    path = stage / files[job['matrix']]
    shape = npy_header(path)[0]
    rows_total, features = shape
    counts = np.asarray(fsmeta['bin_counts'], dtype=np.int64)
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
    total_tokens = int(offsets[-1])
    names = [f['name'] for f in fsmeta['features']]
    ppi_cols = np.array([i for i, f in enumerate(fsmeta['features']) if f['ppi_position'] is not None], dtype=np.int64)
    ppi_pos = np.array([fsmeta['features'][i]['ppi_position'] for i in ppi_cols], dtype=np.int64)
    padded_job = job.get('ppi_len') is not None and len(ppi_cols) > 0
    pad_offsets = np.r_[offsets, offsets[-1] + 2 * np.arange(1, PPI_LEN + 1)] if padded_job else None

    state = {'summary': None, 'aug': None, 'masked': None,
             'token_counts': np.zeros(total_tokens, np.int64), 'masked_counts': np.zeros(total_tokens, np.int64),
             'missing_cells': 0, 'missing_by_feature': np.zeros(features, np.int64),
             'masked_missing_by_feature': np.zeros(features, np.int64)}

    def add(key, s):
        state[key] = s if state[key] is None else merge_summaries(state[key], s)

    targets = sorted(n for n in job['sizes'] if n <= rows_total)
    results = []
    start = 0
    for target in targets:
        while start < target:
            stop = min(start + chunk_rows, target)
            block = read_rows(path, start, stop).astype(np.int16)
            add('summary', chunk_summary(block, offsets))
            valid = block >= 0
            state['token_counts'] += np.bincount((block + offsets[:-1])[valid], minlength=total_tokens)
            state['missing_cells'] += int((~valid).sum())
            state['missing_by_feature'] += (~valid).sum(axis=0)
            if padded_job:
                plen = read_rows(stage / files[job['ppi_len']], start, stop).astype(np.int64)
                pad = (np.arange(PPI_LEN)[None, :] >= plen[:, None])                 # True = padded position
                add('aug', chunk_summary(np.hstack([block, pad.astype(np.int16)]), pad_offsets))
                masked = block.copy()
                masked[:, ppi_cols] = np.where(pad[:, ppi_pos], -1, block[:, ppi_cols])
                add('masked', chunk_summary(masked, offsets))
                mv = masked >= 0
                state['masked_counts'] += np.bincount((masked + offsets[:-1])[mv], minlength=total_tokens)
                state['masked_missing_by_feature'] += (~mv).sum(axis=0)
            start = stop
        results.append(snapshot(stage, files, job, target, names, counts, offsets, total_tokens, state,
                                ppi_cols if padded_job else None))
    return results


def snapshot(stage, files, job, n, names, counts, offsets, total_tokens, state, ppi_cols):
    summary = state['summary']
    nonempty, cls, first, sizes = nonempty_classes(summary)
    colors = len(cls)
    color_entries = int(summary.token_count[nonempty[first]].astype(np.int64).sum())
    present = int(state['token_counts'].sum())
    features = len(names)
    missing_features = int((state['missing_by_feature'] > 0).sum())
    out = {
        'matrix': job['matrix'], 'population': job['population'], 'feature_set': job['feature_set'],
        'rows': n, 'features': features, 'total_tokens': total_tokens, 'nonempty_tokens': int(len(nonempty)),
        'colors': colors, 'excess_duplicate_lists': int(len(nonempty) - colors),
        'tokens_in_shared_classes': int(sizes[sizes > 1].sum()), 'shared_classes': int((sizes > 1).sum()),
        'present_cells': present, 'missing_cells': state['missing_cells'], 'features_with_missing': missing_features,
        'max_bins': int(counts.max()), 'per_feature_entropy_bits_per_row': entropy_bits(state['token_counts'], offsets, n),
        'merged_classes': [[token_name(names, offsets, t) for t in nonempty[summary.token_class[nonempty] == c]]
                           for c in cls[sizes > 1]],
    }
    b = layout_bytes(n, features, total_tokens, len(nonempty), colors, color_entries, present, missing_features,
                     state['missing_cells'], int(counts.max()))
    out['bytes'] = b
    out['bytes_per_row'] = {k: v / n for k, v in b.items()}
    out['threshold'] = {
        'packed_nibble_layout': state['missing_cells'] == 0 and int(counts.max()) <= 15,
        'colors_needed_below': 64 * math.ceil(features / 16), 'colors': colors,
        'satisfied': colors < 64 * math.ceil(features / 16),
        'color_bitmap_over_packed': b['color_bitmap'] / b['packed'],
        'color_bitmap_over_bitmap': b['color_bitmap'] / b['bitmap'],
        'color_postings_over_inverted': b['color_postings'] / b['inverted_postings'],
    }
    mat = read_rows(stage / files[job['matrix']], 0, n)
    out['binned_rows'] = multiplicity(row_view(mat))
    if job.get('raw_fp'):
        out['raw_rows'] = multiplicity(row_view(read_rows(stage / files[job['raw_fp']], 0, n)))
        out['raw_rows']['method'] = 'two independent 64-bit fingerprints of the exact raw projected values'
    # Analytic only (future extension, not built): distinct rows packed once + a row -> distinct-row id map.
    u = out['binned_rows']['distinct']
    out['bytes']['multiplicity_map_analytic'] = (4 * features + 8 * math.ceil(features / 16) * u
                                                + math.ceil(n * max(math.ceil(math.log2(max(u, 2))), 1) / 8))
    out['bytes_per_row']['multiplicity_map_analytic'] = out['bytes']['multiplicity_map_analytic'] / n
    if ppi_cols is not None:
        out['padding'] = padding_report(state, offsets, total_tokens, names, summary,
                                        [i in set(ppi_cols.tolist()) for i in range(len(names))])
        plen = read_rows(stage / files[job['ppi_len']], 0, n).astype(np.int64)
        out['ppi_len_histogram'] = np.bincount(np.minimum(plen, PPI_LEN), minlength=PPI_LEN + 1).tolist()
        by_len = {}
        for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 30), (30, 31)):
            sel = (plen >= lo) & (plen < hi)
            if sel.any():
                d = multiplicity(row_view(mat[sel]))
                by_len[f'ppi_len_{lo}_{hi - 1}'] = {'rows': d['rows'], 'distinct': d['distinct'],
                                                     'distinct_fraction': d['distinct_fraction']}
        out['binned_rows_by_ppi_len'] = by_len
    return out


def padding_report(state, offsets, total_tokens, names, summary, ppi_feature):
    aug, masked = state['aug'], state['masked']
    # Indicator tokens: "position i is padded" (value 1) and "position i is a real packet" (value 0). A class
    # is padding-induced when its posting list equals either set for some i; sets covering no row or every
    # row are excluded (a constant column would otherwise match "position 0 is a real packet").
    n = int(aug.token_count[total_tokens:total_tokens + 2].sum())
    indicator = total_tokens + np.arange(2 * PPI_LEN)
    pad_classes = {int(aug.token_class[t]) for t in indicator if 0 < aug.token_count[t] < n}
    real = np.arange(total_tokens)
    nonempty = summary.token_count[real] > 0
    is_pad = np.isin(aug.token_class[real], list(pad_classes)) & nonempty
    pad_tok, other_tok = real[is_pad], real[nonempty & ~is_pad]
    pad_cls = len(np.unique(summary.token_class[pad_tok])) if len(pad_tok) else 0
    other_cls = len(np.unique(summary.token_class[other_tok])) if len(other_tok) else 0
    groups = {}
    for t in other_tok:
        groups.setdefault(int(summary.token_class[t]), []).append(int(t))
    merged = [ts for ts in groups.values() if len(ts) > 1]
    is_ppi = [ppi_feature[int(np.searchsorted(offsets, t, side='right') - 1)] for t in real]
    masked_nonempty = int((masked.token_count > 0).sum())
    masked_colors = len(np.unique(masked.token_class[masked.token_count > 0]))
    return {
        'padding_tokens': int(len(pad_tok)), 'padding_classes': int(pad_cls),
        'excess_duplicates_from_padding': int(len(pad_tok) - pad_cls),
        'padding_token_names': [token_name(names, offsets, t) for t in pad_tok],
        'other_tokens': int(len(other_tok)), 'other_classes': int(other_cls),
        'excess_duplicates_other': int(len(other_tok) - other_cls),
        'excess_duplicates_other_involving_ppi': int(sum(len(ts) - 1 for ts in merged if any(is_ppi[t] for t in ts))),
        'excess_duplicates_other_flow_stats_only': int(sum(len(ts) - 1 for ts in merged if not any(is_ppi[t] for t in ts))),
        'colors_without_padding_classes': int(other_cls),
        'padding_as_missing': {
            'nonempty_tokens': masked_nonempty, 'colors': int(masked_colors),
            'excess_duplicate_lists': int(masked_nonempty - masked_colors),
            'features_with_missing': int((state['masked_missing_by_feature'] > 0).sum()),
            'missing_cells': int(state['masked_missing_by_feature'].sum()),
            'note': 'analysis only: missing cells change the score denominator and force packed arms to int16',
        },
    }


# ------------------------------------------------------------------------------------- cross-check

def crosscheck(stage, files, fsmeta, job, n, computed):
    """Size-n classes from chunked summaries == refine_partition_word == InvertedIndex(colors=True), and
    computed layout bytes == actual arrays() bytes of BoundedBruteForce and InvertedIndex."""
    from pipeline.flow_retrieval import BoundedBruteForce, InvertedIndex
    from pipeline.partition_refinement import refine_partition_word
    counts = np.asarray(fsmeta['bin_counts'], dtype=np.int64)
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
    mat = read_rows(stage / files[job['matrix']], 0, n).astype(np.int16)
    chunked = None
    for a in range(0, n, 4096):
        s = chunk_summary(mat[a:a + 4096], offsets)
        chunked = s if chunked is None else merge_summaries(chunked, s)
    canon = canonical_summary(chunked.token_class, chunked.token_count).token_class
    word = refine_partition_word(mat, offsets.astype(np.uint32)).token_class
    index = InvertedIndex(mat, counts, colors=True)
    actual = {
        'packed': sum(a.nbytes for a in BoundedBruteForce(mat, counts).arrays().values()),
        'inverted_postings': sum(a.nbytes for a in InvertedIndex(mat, counts).arrays().values()),
        'color_postings': sum(a.nbytes for a in index.arrays().values()),
    }
    return {
        'matrix': job['matrix'], 'rows': n,
        'chunked_equals_refine_partition_word': bool(np.array_equal(canon, word)),
        'chunked_equals_inverted_index_colors': bool(np.array_equal(canon, index.token_to_color)),
        'actual_arrays_bytes': actual, 'computed_bytes': {k: computed[k] for k in actual},
        'bytes_match': all(actual[k] == computed[k] for k in actual),
    }


def run(stage, out, chunk_rows, crosscheck_rows):
    stage, out = Path(stage), Path(out)
    manifest = json.loads((stage / 'stage.json').read_text())
    files = manifest['files']
    report = {'stage_dir': str(stage), 'stage_files_sha256': manifest['files_sha256'], 'results': [], 'crosscheck': []}
    with StageMeter('stats', out, trace=TRACE) as meter:
        for job in manifest['analyses']:
            fsmeta = manifest['feature_sets'][job['feature_set']]
            for s in analyze(stage, files, fsmeta, job, chunk_rows):
                if crosscheck_rows and s['rows'] == crosscheck_rows and job['population'] == 'main':
                    report['crosscheck'].append(crosscheck(stage, files, fsmeta, job, crosscheck_rows, s['bytes']))
                report['results'].append(s)
                print(json.dumps({k: s[k] for k in ('population', 'feature_set', 'rows', 'features', 'nonempty_tokens',
                                                    'colors')} | {'distinct_rows': s['binned_rows']['distinct']}), flush=True)
        meter.extra['snapshots'] = len(report['results'])
    with (out / 'stats.json').open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    bad = [c for c in report['crosscheck'] if not (c['chunked_equals_refine_partition_word']
                                                   and c['chunked_equals_inverted_index_colors'] and c['bytes_match'])]
    if bad:
        raise SystemExit(f'cross-check failed: {bad}')


TRACE = False


def main():
    global TRACE
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--trace', action='store_true', help='heap run (tracemalloc)')
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('stage'), r.add_argument('out')
    r.add_argument('--chunk-rows', type=int, default=65536)
    r.add_argument('--crosscheck', type=int, default=0)
    a = p.parse_args()
    TRACE = a.trace
    run(a.stage, a.out, a.chunk_rows, a.crosscheck)


if __name__ == '__main__':
    main()
