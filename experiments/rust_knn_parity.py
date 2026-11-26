"""Export exact-parity fixtures for the Rust kNN and bitmap ports (rust/flow_index/src/{knn,bitmap}.rs).

The Python reference implementations are not on this branch. Point --reference-tree at a read-only
snapshot of the reference commit, for example:

    git archive 09d1243 pipeline experiments | tar -x -C /tmp/ref     # experiment/bitmap-knn
    python -m experiments.rust_knn_parity export OUT --reference-tree /tmp/ref \
        [--workload ROOT --sizes 1000 4000 30000] [--cases PREFIX ...]
    cargo run --release --manifest-path rust/flow_index/Cargo.toml --bin flow-index -- parity OUT

Every `pipeline` import resolves inside the reference tree, so the fixtures record that commit's
behavior. The format is the one `experiments/rust_parity.py` writes (inputs, `variants.txt`,
`expected/<variant>/*.npy`), with these variant kinds:

* `index method=bitmap-opt`: `OptimizedBitmapIndex` arrays, scores (optimized path) and `Work`
  (original exact path, which the optimized class falls back to when instrumented).
* `knn`: `retrieve_many` votes `[configuration, query, class]` and `wire` = [bytes, messages, largest].
* `knn-histogram`: `build_histogram` cells, or merged `build_shard_histograms` cells.
* `error` / `knn-error`: inputs the reference rejects with ValueError.

OUT must be new; nothing is overwritten.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

REFERENCE_REVISION = '09d1243518883cc77bd7481da8a5f5415feee4c8'


def load_reference(tree):
    """Import the reference `pipeline` package from `tree`, refusing a different, already-imported one."""
    tree = Path(tree).resolve()
    if not (tree / 'pipeline' / 'class_distance_knn.py').is_file():
        raise ValueError(f'{tree} has no pipeline/class_distance_knn.py')
    loaded = sys.modules.get('pipeline')
    if loaded is not None and Path(loaded.__file__).resolve().parent != tree / 'pipeline':
        raise RuntimeError('a different pipeline package is already imported')
    sys.path.insert(0, str(tree))
    import pipeline.class_distance_knn as knn
    import pipeline.optimized_bitmap_indexing as bitmap
    from pipeline.flow_retrieval import Work
    return knn, bitmap, Work


def spec_configs(cfg):
    return '/'.join(f'{k}:{r}' for k, r in cfg)


def spec_shards(parts):
    if parts is None:
        return 'none'
    return '/'.join(f'{p.start or 0}:{p.stop}:{p.step or 1}' for p in parts)


class Exporter:
    def __init__(self, tree):
        self.knn, self.bitmap, self.Work = load_reference(tree)

    # ------------------------------------------------------------------ expected outputs
    def expected(self, kind, params, ref, counts, queries, labels):
        knn, bitmap, Work = self.knn, self.bitmap, self.Work
        if kind == 'bitmap-knn':
            classes = int(params['classes'])
            radius = int(params['radius'])
            cfg = [tuple(map(int, c.split(':'))) for c in params['configs'].split('/')]
            cells = np.zeros((len(queries), classes, radius + 1), dtype='<i8')
            for qi, query in enumerate(queries):
                valid = query >= 0
                if not valid.any():
                    continue
                for row, label in zip(ref, labels):
                    d = int(np.count_nonzero((row != query) & valid))
                    if d <= radius:
                        cells[qi, label, d] += 1
            votes = np.zeros((len(cfg), len(queries), classes), dtype='<i8')
            for a, (k, r) in enumerate(cfg):
                for qi in range(len(queries)):
                    for d in range(min(r, radius) + 1):
                        votes[a, qi] += cells[qi, :, d]
                        if votes[a, qi].sum() >= k:
                            break
            return {'counts': cells, 'votes': votes}
        if kind in ('index', 'error') and params['method'] == 'bitmap-opt':
            try:
                index = bitmap.OptimizedBitmapIndex(ref, counts, build_chunk=int(params.get('build_chunk', 4096)),
                                                    query_word_chunk=int(params.get('query_word_chunk', 256)))
                files = {f'arrays/{k}': v for k, v in index.arrays().items()}
                if queries is not None:
                    work = Work()
                    scores = index.score(queries)
                    instrumented = index.score(queries, work)
                    assert scores.tobytes() == instrumented.tobytes(), 'optimized and original paths differ'
                    files['scores'] = np.asarray(scores, dtype='<f8')
                    files['work'] = np.array([work.traversals, work.entries, work.missing_traversals,
                                              work.missing_entries], dtype='<i8')
            except ValueError:
                if kind == 'error':
                    return None
                raise
            if kind == 'error':
                raise AssertionError(f'reference accepted error variant {params}')
            return files
        if kind in ('knn', 'knn-histogram', 'knn-error'):
            classes = None if params.get('classes', 'none') == 'none' else int(params['classes'])
            shards = self.shards(params.get('shards', 'none'))
            try:
                scanner = knn.PackedMismatchScanner(ref, counts, query_block=int(params.get('query_block', 32)),
                                                    ref_chunk=int(params.get('ref_chunk', 2048)),
                                                    build_chunk=int(params.get('build_chunk', 4096)))
                if kind == 'knn-histogram':
                    limit = None if params['max_distance'] == 'none' else int(params['max_distance'])
                    if shards is None:
                        hist = knn.build_histogram(scanner, labels, queries, max_distance=limit, classes=classes)
                    else:
                        if classes is not None:
                            raise ValueError('shard histograms take the class vocabulary from the labels')
                        hist = knn.merge_histograms(knn.build_shard_histograms(scanner, labels, queries, shards,
                                                                               max_distance=limit))
                    return {'counts': np.ascontiguousarray(hist.counts, dtype='<i8')}
                cfg = [tuple(map(int, c.split(':'))) for c in params['configs'].split('/')]
                stats = knn.RetrievalStats()
                votes = knn.retrieve_many(scanner, labels, queries, cfg, method=params.get('method', 'partition'),
                                          shards=shards, classes=classes, stats=stats)
            except ValueError:
                if kind == 'knn-error':
                    return None
                raise
            if kind == 'knn-error':
                raise AssertionError(f'reference accepted error variant {params}')
            # The three Python arms must agree before their answer is used as the expected output.
            for other in knn.METHODS:
                again = knn.retrieve_many(scanner, labels, queries, cfg, method=other, shards=shards, classes=classes)
                assert np.array_equal(again, votes), f'Python {other} differs from {params["method"]}'
            return {'votes': np.ascontiguousarray(votes, dtype='<i8'),
                    'wire': np.array([stats.wire_bytes, stats.messages, stats.largest_message_bytes], '<i8')}
        raise ValueError(f'unknown variant kind {kind}')

    @staticmethod
    def shards(spec):
        if spec == 'none':
            return None
        return [slice(*map(int, p.split(':'))) for p in spec.split('/')] if spec else []

    # ------------------------------------------------------------------ cases
    def knn_variants(self, n, cfgs, shard_sets, blocks=((32, 2048),), methods=('histogram', 'partition'), classes=None):
        out = []
        for cfg in cfgs:
            for parts in shard_sets:
                for qb, rc in blocks:
                    for method in methods:
                        params = {'method': method, 'configs': spec_configs(cfg), 'shards': spec_shards(parts),
                                  'query_block': qb, 'ref_chunk': rc, 'build_chunk': 3}
                        if classes is not None:
                            params['classes'] = classes
                        out.append(params)
        return [(f'knn-{i}', 'knn', p) for i, p in enumerate(out)]

    def cases(self):
        knn = self.knn
        contiguous, interleaved = knn.contiguous_shards, knn.interleaved_shards

        rng = np.random.default_rng(1542)
        for n in (0, 1, 63, 64, 65, 129, 1025):
            ref = rng.integers(0, 3, (n, 9), dtype=np.int16)
            if n:
                ref[:, 1:4] = ref[:, :1]
            labels = rng.integers(0, 3, n, dtype=np.uint8)
            q = rng.integers(-1, 6, (8, 9), dtype=np.int16)
            q[0], q[1] = -1, 5
            variants = [(f'color-{color}', 'bitmap-knn',
                         {'color': color, 'classes': 3, 'radius': 9,
                          'configs': '1:-1/1:0/3:5/1000:9'}) for color in (0, 1)]
            yield f'bitmap_knn_oracle_{n}', ref, [3] * 9, q, labels, variants

        def layouts(n, counts=(1, 2, 4, 8)):
            sets = [None]
            for s in counts:
                for parts in (contiguous(n, s), interleaved(n, s)):
                    sets += [parts, parts[::-1]]
            return sets

        # Boundary evictions and resets (k=3: overflow at 4, evictions at 4, drop to 3, ties at 3, drop to 1).
        ds = np.array([4, 4, 4, 4, 4, 3, 3, 3, 3, 1, 1, 1, 1, 0])
        ref = (np.arange(5) < ds[:, None]).astype(np.int16)
        y = (np.arange(len(ds)) % 4).astype(np.uint8)
        q = np.array([[0] * 5, [99, -1, 1, -1, 0], [-1] * 5])
        orders = {'identity': np.arange(len(y)), 'reversed': np.arange(len(y))[::-1],
                  'permuted': np.random.default_rng(542).permutation(len(y))}
        for name, order in orders.items():
            cfgs = [[(3, 4)], [(1, -1), (1, 0), (2, 1), (3, 4), (90, 99)]]
            v = self.knn_variants(len(y), cfgs, [None, contiguous(len(y), 3)], blocks=((2, 1), (2, 2), (2, 5)), classes=4)
            yield f'knn_boundary_{name}', ref[order], [4] * 5, q, y[order], v
        for stop in (1, 4, 6, 9, 13):
            v = self.knn_variants(stop, [[(3, 4)]], [None], blocks=((2, 2),), classes=4)
            yield f'knn_boundary_prefix_{stop}', ref[:stop], [4] * 5, q[:1], y[:stop], v

        # Summing local vote vectors is wrong: only the second shard's ties are at the global boundary.
        ref = np.array([[1, 1], [1, 1], [1, 0], [0, 1], [0, 1]])
        y = np.array([0, 0, 1, 1, 2], np.uint8)
        uneven = [slice(0, 2), slice(2, 2), slice(2, 5)]
        v = self.knn_variants(5, [[(1, 2)], [(1, 0), (2, 1), (13, 2)]], [None, uneven, uneven[::-1]], blocks=((2, 3),), classes=3)
        yield 'knn_global_boundary', ref, [4, 4], np.zeros((1, 2), int), y, v

        # Simulated shards and arrival orders, with histogram cells direct and merged.
        rng = np.random.default_rng(15)
        ref = rng.integers(0, 3, (7, 17), dtype=np.int16)
        y = np.array([4, 0, 2, 1, 0, 1, 3], np.uint8)
        q = np.vstack([ref[:2], np.full(17, -1), rng.integers(-1, 5, 17)])
        sets = layouts(7)
        v = self.knn_variants(7, [[(2, 16)], [(1, -1), (1, 0), (3, 16), (11, 17)]], sets, blocks=((2, 2),), classes=5)
        for limit in ('none', 3, 0):
            v.append((f'hist-direct-{limit}', 'knn-histogram', {'max_distance': limit, 'shards': 'none', 'query_block': 2,
                                                               'ref_chunk': 2, 'classes': 5}))
            for i, parts in enumerate(sets[1:]):
                v.append((f'hist-shards-{limit}-{i}', 'knn-histogram', {'max_distance': limit, 'shards': spec_shards(parts),
                                                                        'query_block': 2, 'ref_chunk': 2}))
        yield 'knn_simulated_shards', ref, [4] * 17, q, y, v

        # Ties on several full shards.
        ref = np.zeros((21, 1), np.int16)
        y = np.arange(21, dtype=np.uint16) % 3
        v = self.knn_variants(21, [[(1, 0)], [(3, 0)], [(6, 0)]], [None, interleaved(21, 4)], blocks=((2, 3),), classes=3)
        yield 'knn_tied_full_shards', ref, [4], ref[:1], y, v

        # Empty references, empty query batches, all-missing and unseen queries, empty shards.
        ref = np.zeros((3, 2), np.int16)
        y = np.array([0, 2, 1], np.uint64)
        q = np.array([[-1, -1], [9, -1], [0, 0]])
        for n in (0, 3):
            for qname, queries in (('queries', q), ('no_queries', q[:0])):
                v = self.knn_variants(n, [[(3, 1), (1, -1)]], [None, contiguous(n, 4)], blocks=((2, 3),), classes=4)
                v.append(('hist', 'knn-histogram', {'max_distance': 'none', 'shards': 'none', 'classes': 4}))
                yield f'knn_empty_{n}_{qname}', ref[:n], [4, 4], queries, y[:n], v

        # Wide symbols: 257 features (u16 accumulator), 300 classes.
        ref = np.array([[0] * 257, [1] * 257, [1] * 257], np.uint8)
        y = np.array([0, 299, 299], np.uint16)
        v = self.knn_variants(3, [[(1, 0), (2, 257)]], [None, contiguous(3, 2)], blocks=((32, 2048), (1, 1)), classes=300)
        yield 'knn_wide_symbols', ref, [2] * 257, ref[:1], y, v

        # Python's wire-size fixture: one query, one shard, all 116 histogram cells occupied.
        ds = np.r_[np.arange(269) % 57, np.full(31, 57)]
        ref = (np.arange(57) < ds[:, None]).astype(np.uint8)
        y = ((np.arange(300) // 57) % 2).astype(np.uint8)
        y[-31:] = np.arange(31) % 2
        v = self.knn_variants(300, [[(1, 57)], [(270, 57)]], [[slice(None)]])
        for _, _, p in v:
            p['shards'] = '0:300:1'
        yield 'knn_wire_fixture', ref, [2] * 57, ref[:1], y, v

        # Randomized: long enough references for mid-scan selections, duplicates, cross-class ties.
        rng = np.random.default_rng(57057)
        for trial, (rows, features, bins, classes) in enumerate(((700, 57, 10, 2), (450, 23, 3, 3), (333, 57, 15, 2), (200, 9, 2, 4))):
            ref = rng.integers(0, bins, (rows, features), dtype=np.int16)
            ref[: rows // 5] = ref[rng.integers(0, rows, rows // 5)]
            y = rng.integers(0, classes, rows).astype(np.uint8)
            q = ref[rng.integers(0, rows, 24)].astype(np.int64)
            q[rng.random(q.shape) < .1] = -1
            q[rng.random(q.shape) < .05] = bins + 1
            q[0] = -1
            cfgs = [[(1, 5)], [(128, 57)], [(1, 5), (10, 17), (128, 57), (1000, 57), (3, 0), (2, -1)]]
            sets = [None, contiguous(rows, 4), interleaved(rows, 3)[::-1]]
            yield f'knn_random_{trial}', ref, [bins] * features, q, y, self.knn_variants(rows, cfgs, sets, blocks=((32, 2048), (3, 7)))

        # Rejections.
        ok_ref, ok_q = np.array([[0], [1]]), np.array([[1]])
        rejected = [('missing_reference', np.array([[-1]]), [4], np.array([0]), ok_q, {}),
                    ('sixteen_bins', np.array([[0]]), [16], np.array([0]), ok_q, {}),
                    ('negative_label', ok_ref, [2], np.array([-1, 0]), ok_q, {}),
                    ('short_labels', ok_ref, [2], np.array([0]), ok_q, {}),
                    ('label_outside_classes', ok_ref, [2], np.array([0, 2]), ok_q, {'classes': 2}),
                    ('query_below_missing', ok_ref, [2], np.array([0, 2]), np.array([[-2]]), {}),
                    ('k_zero', ok_ref, [2], np.array([0, 2]), ok_q, {'configs': '0:0'}),
                    ('partial_cover', ok_ref, [2], np.array([0, 2]), ok_q, {'shards': '1:2:1'}),
                    ('overlap', ok_ref, [2], np.array([0, 2]), ok_q, {'shards': '0:2:1/1:2:1'}),
                    ('mixed_stride', ok_ref, [2], np.array([0, 2]), ok_q, {'shards': '0:2:2/1:2:1'}),
                    ('no_shards', ok_ref, [2], np.array([0, 2]), ok_q, {'shards': ''})]
        for name, ref, counts, y, q, extra in rejected:
            v = [(f'reject-{m}', 'knn-error', {'method': m, 'configs': '1:0', 'shards': 'none', **extra})
                 for m in ('histogram', 'partition')]
            yield f'knn_error_{name}', ref, counts, q, y, v

        # Bitmap: word boundaries, partial words, missing and complete references.
        def bitmap_variants(chunks):
            return [(f'bitmap-k{b}-w{w}', 'index', {'method': 'bitmap-opt', 'build_chunk': b, 'query_word_chunk': w})
                    for b, w in chunks]

        rng = np.random.default_rng(7441)
        counts = np.array([4, 3, 5, 2])
        queries = np.array([[0, 1, 2, 0], [3, 2, 1, 1], [-1, -1, -1, -1], [99, 0, -1, 1]], dtype=np.int16)
        for rows in (0, 1, 63, 64, 65, 127, 128, 129, 257):
            reference = np.column_stack([rng.integers(0, c, rows, dtype=np.int16) for c in counts]).astype(np.int16)
            yield f'bitmap_complete_{rows}', reference, counts, queries, None, bitmap_variants(((1, 1), (13, 2), (4096, 256)))
            if rows:
                reference[::11, 1] = -1
                reference[::17, 3] = -1
            yield f'bitmap_missing_{rows}', reference, counts, queries, None, bitmap_variants(((1, 1), (13, 2), (4096, 3)))
        reference = np.array([[0, 0, 1, 2, -1, 1], [1, 1, 0, 0, 1, 0], [1, 1, 0, 0, -1, 0], [0, 0, 1, 2, 2, 1],
                              [-1, -1, -1, -1, 1, -1]], dtype=np.int16)
        queries = np.array([[0, 0, 1, 2, 2, 1], [1, 1, 0, 0, 1, 0], [9, 0, -1, 2, 9, 1], [-1] * 6], dtype=np.int16)
        yield 'bitmap_duplicate_lists', reference, [2, 2, 2, 3, 3, 2], queries, None, bitmap_variants(((2, 1), (4096, 256)))
        rng = np.random.default_rng(841)
        for rows in (0, 1, 63, 64, 65, 129, 300):
            for missing in (False, True):
                ref = rng.integers(0, 4, (rows, 12), dtype=np.int16)
                ref[:, 1:5] = ref[:, :1]
                if missing:
                    ref[::7, ::3] = -1
                q = rng.integers(-1, 7, (31, 12), dtype=np.int16)
                q[0], q[1] = -1, 0
                yield (f'bitmap_optimized_{rows}_{"missing" if missing else "complete"}', ref, [4] * 12, q, None,
                       bitmap_variants(((7, 1), (7, 2), (7, 5))))
        yield ('bitmap_all_missing', np.full((65, 2), -1, np.int16), [2, 3], np.array([[0, 1], [-1, -1]], np.int16),
               None, bitmap_variants(((5, 1),)))
        yield ('bitmap_wide_bins', rng.integers(0, 40, (90, 9)), [40] * 9, rng.integers(-1, 45, (13, 9)), None,
               bitmap_variants(((4096, 256),)))
        for name, ref, counts, extra in (('bitmap_error_build_chunk', [[0, 0]], [2, 3], {'build_chunk': 0}),
                                         ('bitmap_error_word_chunk', [[0, 0]], [2, 3], {'query_word_chunk': 0}),
                                         ('bitmap_error_bin', [[2, 0]], [2, 3], {}),
                                         ('bitmap_error_width', [[0]], [2, 3], {})):
            yield name, np.asarray(ref), counts, None, None, [('reject', 'error', {'method': 'bitmap-opt', **extra})]

    def workload_cases(self, root, sizes, max_queries):
        """kNN and bitmap fixtures on the verified benchmark workload (the harness `load` prefixes)."""
        from experiments.benchmark_flow_retrieval import load, sha
        metadata = json.loads((root / 'workload.json').read_text())
        if sha(root / 'workload.npz') != metadata['sha256']:
            raise ValueError('staged workload hash mismatch')
        cases = []
        grid = [(1, 5), (128, 5), (1000, 5), (1, 57), (128, 57), (1000, 57)]
        for n in sizes:
            ref, queries, counts = load(root, n)
            labels = np.zeros(n, np.uint8)
            labels[n - n // 10:] = 1
            q = queries[:max_queries]
            v = self.knn_variants(n, [grid] + [[c] for c in grid], [None, self.knn.contiguous_shards(n, 4)])
            v.append(('hist', 'knn-histogram', {'max_distance': 'none', 'shards': 'none'}))
            cases.append((f'workload_knn_{n}', ref, counts, q, labels, v))
            cases.append((f'workload_bitmap_{n}', ref, counts, queries, None,
                          [('bitmap-opt', 'index', {'method': 'bitmap-opt'})]))
        return cases, metadata['sha256']


def write_case(exporter, out, name, ref, counts, queries, labels, variants):
    case = out / name
    case.mkdir()
    np.save(case / 'reference.npy', ref)
    np.save(case / 'counts.npy', np.asarray(counts))
    if queries is not None:
        np.save(case / 'queries.npy', queries)
    if labels is not None:
        np.save(case / 'labels.npy', np.asarray(labels))
    lines = []
    for vid, kind, params in variants:
        files = exporter.expected(kind, params, ref, counts, queries, labels)
        for rel, array in (files or {}).items():
            path = case / 'expected' / vid / f'{rel}.npy'
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, array)
        lines.append(' '.join([vid, kind, *(f'{k}={v}' for k, v in params.items())]))
    (case / 'variants.txt').write_text('\n'.join(lines) + '\n')
    return len(variants)


def tree_revision(tree):
    marker = Path(tree) / 'REVISION'
    if marker.is_file():
        return marker.read_text().strip()
    try:
        return subprocess.run(['git', '-C', str(tree), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def export(out, tree, workload=None, sizes=(), max_queries=128, prefixes=(), log=print):
    out = Path(out)
    exporter = Exporter(tree)
    cases = list(exporter.cases())
    workload_sha = None
    if workload is not None:
        extra, workload_sha = exporter.workload_cases(Path(workload), sizes, max_queries)
        cases += extra
    if prefixes:
        cases = [c for c in cases if c[0].startswith(tuple(prefixes))]
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for name, ref, counts, queries, labels, variants in cases:
        summary[name] = write_case(exporter, out, name, ref, counts, queries, labels, variants)
        log(f'{name}: {summary[name]} variant(s)')
    revision = tree_revision(tree)
    manifest = {'reference_tree': str(tree), 'reference_revision': revision,
                'expected_reference_revision': REFERENCE_REVISION, 'numpy': np.__version__,
                'python': platform.python_version(), 'workload_sha256': workload_sha, 'workload_sizes': list(sizes),
                'max_queries': max_queries, 'cases': summary}
    with (out / 'manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2)
        f.write('\n')
    if revision != REFERENCE_REVISION:
        log(f'warning: reference tree is at {revision}, not {REFERENCE_REVISION}')
    log(f'{len(summary)} case(s), {sum(summary.values())} variant(s) -> {out}')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    e = sub.add_parser('export', help='write fixtures and reference outputs to a new directory')
    e.add_argument('out')
    e.add_argument('--reference-tree', required=True, help='snapshot of experiment/bitmap-knn (pipeline/, experiments/)')
    e.add_argument('--workload', help='verified workload root (workload.npz + workload.json)')
    e.add_argument('--sizes', type=int, nargs='+', default=[1000, 4000, 30000])
    e.add_argument('--max-queries', type=int, default=128, help='workload query prefix for the kNN cases')
    e.add_argument('--cases', nargs='+', default=(), help='only cases whose names start with these prefixes')
    args = parser.parse_args()
    export(args.out, args.reference_tree, args.workload, args.sizes if args.workload else (), args.max_queries,
           args.cases, log=lambda line: print(line, flush=True))


if __name__ == '__main__':
    main()
