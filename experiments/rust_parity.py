"""Export exact-parity fixtures for the Rust port in rust/flow_index/.

Every case stores its inputs (`reference.npy`, `counts.npy`, optional `queries.npy`), a `variants.txt`
listing and each Python implementation's outputs under `expected/<variant>/`: the `arrays()` layout,
float64 scores, inverted-index work counters, partition summaries and merged summaries. Error variants
record inputs that Python rejects with ValueError. The Rust runner must reproduce every file's dtype,
shape and bytes, and reject every error variant:

    python -m experiments.rust_parity export OUT [--workload ROOT --sizes 1000 30000] [--cases PREFIX ...]
    cargo run --release --manifest-path rust/flow_index/Cargo.toml -- parity OUT

The index arms are built with `experiments.brute_memory_benchmark.make`, so names and defaults match the
benchmark harness. OUT must be new; nothing is overwritten.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from experiments.brute_memory_benchmark import METHODS, make
from pipeline.flow_retrieval import Work
from pipeline.partition_refinement import merge_summaries, refine_partition_direct, refine_partition_word

WORK_METHODS = ('inverted', 'color', 'bounded-inverted', 'bounded-color-word', 'bounded-color-direct')
ABBREVIATIONS = {'query_block': 'qb', 'ref_chunk': 'rc', 'build_chunk': 'bc'}
REPO = Path(__file__).resolve().parents[1]


def layout(counts):
    return np.r_[np.uint32(0), np.cumsum(np.asarray(counts, dtype=np.uint32), dtype=np.uint32)]


def variant_id(method, config):
    return method + ''.join(f'-{ABBREVIATIONS[k]}{v}' for k, v in config.items())


def index_variants(rows, queries, full=True):
    """All seven arms; bounded arms also at small, odd and oversized blocks and chunks."""
    out = [(m, 'index', {'method': m}) for m in METHODS]
    if not full:
        return out
    nq = 0 if queries is None else len(queries)
    bounded = [dict(query_block=3, ref_chunk=7, build_chunk=5),
               dict(query_block=64, ref_chunk=100000, build_chunk=100000)]
    if rows * max(nq, 1) <= 20000:
        bounded.insert(0, dict(query_block=1, ref_chunk=1, build_chunk=1))
    out += [(variant_id('bounded', c), 'index', {'method': 'bounded', **c}) for c in bounded]
    for method in ('bounded-inverted', 'bounded-color-word', 'bounded-color-direct'):
        for chunk in (1, 5, 100000):
            c = dict(build_chunk=chunk)
            out.append((variant_id(method, c), 'index', {'method': method, **c}))
    return out


def partition_variants(rows, word_bits=(1, 7, 63, 64)):
    out = [('partition-direct', 'partition', {'strategy': 'direct'})]
    out += [(f'partition-word-b{b}', 'partition', {'strategy': 'word', 'word_bits': b}) for b in word_bits]
    q = rows // 4
    # Four shards, one of them empty, alternating strategies, merged left to right.
    out.append(('merge-word-direct', 'merge', {'splits': f'{q},{q},{rows // 2}', 'strategies': 'word,direct'}))
    out.append(('merge-direct-word', 'merge', {'splits': f'{q},{rows // 2},{rows}', 'strategies': 'direct,word'}))
    return out


def summary_files(summary):
    return {'token_class': np.asarray(summary.token_class), 'token_count': np.asarray(summary.token_count)}


def expected(kind, params, ref, counts, queries):
    """Python outputs of one variant, as {relative name: array}; None for a rejected error variant."""
    if kind in ('index', 'error'):
        config = {k: int(v) for k, v in params.items() if k in ABBREVIATIONS}
        try:
            index = make(params['method'], ref, counts, config)
            files = {f'arrays/{k}': v for k, v in index.arrays().items()}
            if queries is not None:
                if params['method'] in WORK_METHODS:
                    work = Work()
                    scores = index.score(queries, work)
                    files['work'] = np.array([work.traversals, work.entries, work.missing_traversals,
                                              work.missing_entries], dtype='<i8')
                else:
                    scores = index.score(queries)
                files['scores'] = np.asarray(scores, dtype='<f8')
        except ValueError:
            if kind == 'error':
                return None
            raise
        if kind == 'error':
            raise AssertionError(f'Python accepted error variant {params}')
        return files
    offsets = layout(counts)
    if kind == 'partition':
        if params['strategy'] == 'direct':
            return summary_files(refine_partition_direct(ref, offsets))
        return summary_files(refine_partition_word(ref, offsets, word_bits=int(params['word_bits'])))
    if kind == 'merge':
        bounds = [0, *map(int, params['splits'].split(',')), len(ref)]
        strategies = params['strategies'].split(',')
        merged = None
        for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
            refine = refine_partition_direct if strategies[i % len(strategies)] == 'direct' else refine_partition_word
            summary = refine(ref[a:b], offsets)
            merged = summary if merged is None else merge_summaries(merged, summary)
        return summary_files(merged)
    raise ValueError(f'unknown variant kind {kind}')


def synthetic_cases():
    """(name, reference, counts, queries or None, variants): the edge cases of the Python test suites."""
    def case(name, ref, counts, queries, extra=(), full=True):
        ref = np.asarray(ref)
        variants = index_variants(len(ref), queries, full) + partition_variants(len(ref)) + list(extra)
        return name, ref, counts, queries, variants

    yield case('repeated_colors', [[0, 0, 1], [1, 1, 0], [1, 1, 0]], [2, 2, 2],
               np.array([[0, 0, 0], [1, 1, 0], [0, 1, 0]]))
    ref = np.array([[0, -1, 0], [0, 1, 1], [-1, -1, -1], [-1, 0, -1]])
    queries = np.array([[0, 1, 2], [-1, 0, -1], [-1, 1, -1], [2, -1, -1], [-1, -1, -1], [91000, -1, -1]])
    yield case('missing_denominator', ref, [3, 2, 3], queries)
    yield case('missing_first_row', ref[:1], [3, 2, 3], queries)
    yield case('missing_second_row', ref[1:2], [3, 2, 3], queries)
    yield case('empty_reference_int64', ref[:0], [3, 2, 3], queries)
    yield case('empty_reference_int16', np.empty((0, 3), np.int16), [3, 2, 3], queries)

    rng = np.random.default_rng(5)
    q = rng.integers(-1, 4, (11, 4))
    zeros = np.zeros((7, 4), np.int16)
    zeros[:, 2] = -1
    yield case('empty_tokens_missing_column', zeros, [3, 3, 3, 3], q)
    yield case('empty_reference_4', np.empty((0, 4), np.int16), [3] * 4, q)

    rng = np.random.default_rng(1907)
    ref = rng.integers(0, 7, (2053, 23), dtype=np.int16)
    ref[:, 7] = ref[:, 2]
    ref[:, 9] = ref[:, 4]
    ref[::13] = -1
    queries = np.r_[ref[rng.choice(len(ref), 29, replace=False)], rng.integers(-1, 9, (23, 23))]
    yield case('duplicates_missing_rows_2053x23', ref, [7] * 23, queries)

    rng = np.random.default_rng(542)
    for features in (1, 15, 16, 17, 57, 64):
        ref = rng.integers(0, 10, (300, features), dtype=np.int16)
        queries = np.r_[ref[rng.choice(300, 20)], rng.integers(-1, 12, (30, features))].astype(np.int64)
        queries[-1] = -1
        yield case(f'packed_{features}_features', ref, [10] * features, queries)

    rng = np.random.default_rng(7)
    ref = rng.integers(0, 10, (257, 23), dtype=np.int16)
    ref[rng.random(ref.shape) < .2] = -1
    ref[5] = -1
    queries = rng.integers(-1, 11, (41, 23))
    queries[3] = -1
    yield case('unpacked_missing_257x23', ref, [10] * 23, queries)
    yield case('unpacked_wide_bins_90x9', rng.integers(0, 40, (90, 9)), [40] * 9, rng.integers(-1, 45, (13, 9)))

    rng = np.random.default_rng(3)
    ref = rng.integers(0, 3, (50, 300), dtype=np.int16)
    yield case('packed_300_features_u16_accumulator', ref, [3] * 300,
               np.r_[ref[:4], rng.integers(-1, 4, (6, 300))])

    rng = np.random.default_rng(790)
    ref = rng.integers(0, 10, (2053, 57), dtype=np.int16)
    q = ref[rng.choice(len(ref), 37, replace=False)].astype(np.int64)
    q[::2, :16], q[::2, 16:21], q[-1] = 11, -1, -1
    yield case('packed_unseen_missing_2053x57', ref, [10] * 57, q)

    rng = np.random.default_rng(4217)
    for rows in (1, 63, 64, 65, 129):
        ref = rng.integers(0, 6, (rows, 11), dtype=np.int16)
        ref[:, 7] = ref[:, 2]
        ref[:, 9] = ref[:, 4]
        ref[rng.random(ref.shape) < .1] = -1
        queries = np.r_[ref[:5], rng.integers(-1, 7, (9, 11))]
        yield case(f'word_boundary_{rows}_rows', ref, [6] * 11, queries)

    rng = np.random.default_rng(420)
    ref = rng.integers(0, 5, (129, 7), dtype=np.int16)
    ref[rng.random(ref.shape) < .1] = -1
    yield case('word_bits_129x7', ref, [5] * 7, None)

    rng = np.random.default_rng(811)
    ref = rng.integers(0, 5, (70, 7), dtype=np.int16)
    ref[rng.random(ref.shape) < .12] = -1
    yield case('merge_shards_70x7', ref, [5] * 7, None,
               [('merge-paper-shards', 'merge', {'splits': '17,17,40', 'strategies': 'word,direct'})])

    rng = np.random.default_rng(99)
    yield case('uint8_reference_int32_queries', rng.integers(0, 4, (97, 5)).astype(np.uint8), [4] * 5,
               rng.integers(-1, 6, (40, 5)).astype(np.int32))
    rng = np.random.default_rng(12)
    counts = [2, 31, 15, 300, 4]
    ref = np.stack([rng.integers(0, c, 400) for c in counts], axis=1).astype(np.int32)
    ref[rng.random(ref.shape) < .05] = -1
    yield case('mixed_widths_int32', ref, counts, np.r_[ref[:10], rng.integers(-1, 320, (30, 5))].astype(np.int16))


def error_cases():
    """Inputs every arm rejects, and parameters the bounded arms reject."""
    def rejected(name, ref, counts, queries=None, methods=METHODS, config=None):
        variants = [(variant_id(m, config or {}), 'error', {'method': m, **(config or {})}) for m in methods]
        return name, np.asarray(ref), np.asarray(counts), queries, variants

    yield rejected('error_bin_equals_count', [[2]], [2])
    yield rejected('error_below_missing', [[-2]], [3])
    yield rejected('error_float_reference', [[0.0]], [2])
    yield rejected('error_width_mismatch', [[0, 1]], [2])
    yield rejected('error_zero_count', [[0]], [0])
    yield rejected('error_count_above_int16', [[0]], [70000])
    yield rejected('error_counts_2d', [[0]], [[2]])
    yield rejected('error_ref_chunk_0', [[0]], [2], methods=('bounded',), config={'ref_chunk': 0})
    yield rejected('error_query_block_0', [[0]], [2], methods=('bounded',), config={'query_block': 0})
    for method in ('bounded', 'bounded-inverted', 'bounded-color-word', 'bounded-color-direct'):
        yield rejected(f'error_build_chunk_0_{method}', [[0]], [2], methods=(method,), config={'build_chunk': 0})
    for name, queries in (('1d', np.array([1])), ('wide', np.array([[1, 2]])), ('below_missing', np.array([[-2]])),
                          ('float', np.array([[1.0]]))):
        yield rejected(f'error_queries_{name}', [[0]], [2], queries=queries)


def workload_cases(root, sizes, max_queries):
    """Cases for the verified benchmark workload (the harness's `load` rows) and the workload SHA-256."""
    from experiments.benchmark_flow_retrieval import load, sha
    metadata = json.loads((root / 'workload.json').read_text())
    if sha(root / 'workload.npz') != metadata['sha256']:
        raise ValueError('staged workload hash mismatch')
    cases = []
    for n in sizes:
        ref, queries, counts = load(root, n)
        queries = queries[:max_queries] if max_queries else queries
        variants = index_variants(n, queries, full=False) + partition_variants(n, word_bits=(64,))
        cases.append((f'workload_{n}', ref, counts, queries, variants))
    return cases, metadata['sha256']


def write_case(out, name, ref, counts, queries, variants):
    case = out / name
    case.mkdir()
    np.save(case / 'reference.npy', ref)
    np.save(case / 'counts.npy', np.asarray(counts))
    if queries is not None:
        np.save(case / 'queries.npy', queries)
    lines = []
    for vid, kind, params in variants:
        files = expected(kind, params, ref, counts, queries)
        for rel, array in (files or {}).items():
            path = case / 'expected' / vid / f'{rel}.npy'
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, array)
        lines.append(' '.join([vid, kind, *(f'{k}={v}' for k, v in params.items())]))
    (case / 'variants.txt').write_text('\n'.join(lines) + '\n')
    return len(variants)


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def export(out, workload=None, sizes=(), max_queries=None, prefixes=(), log=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    cases = [*synthetic_cases(), *error_cases()]
    workload_sha = None
    if workload is not None:
        extra, workload_sha = workload_cases(Path(workload), sizes, max_queries)
        cases += extra
    if prefixes:
        cases = [c for c in cases if c[0].startswith(tuple(prefixes))]
    summary = {}
    for name, ref, counts, queries, variants in cases:
        summary[name] = write_case(out, name, ref, counts, queries, variants)
        log(f'{name}: {summary[name]} variant(s)')
    manifest = {'numpy': np.__version__, 'python': platform.python_version(), 'git_commit': git_commit(),
                'workload_sha256': workload_sha, 'workload_sizes': list(sizes), 'max_queries': max_queries,
                'cases': summary}
    with (out / 'manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2)
        f.write('\n')
    log(f'{len(summary)} case(s), {sum(summary.values())} variant(s) -> {out}')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    e = sub.add_parser('export', help='write fixtures and Python outputs to a new directory')
    e.add_argument('out')
    e.add_argument('--workload', help='verified workload root (workload.npz + workload.json)')
    e.add_argument('--sizes', type=int, nargs='+', default=[1000, 30000], help='reference sizes from the workload')
    e.add_argument('--max-queries', type=int, help='use only the first N workload queries')
    e.add_argument('--cases', nargs='+', default=(), help='only cases whose names start with these prefixes')
    args = parser.parse_args()
    export(args.out, args.workload, args.sizes if args.workload else (), args.max_queries, args.cases,
           log=lambda line: print(line, flush=True))


if __name__ == '__main__':
    main()
