"""Small in-memory fixtures only; the oracle neither packs features nor shares a production reducer."""
import unittest

import numpy as np

from pipeline.class_distance_knn import (
    METHODS, ClassDistanceHistogram, PackedMismatchScanner, RetrievalStats, TopK, _labels, build_histogram,
    build_shard_histograms, contiguous_shards, interleaved_shards, merge_histograms, retrieve_many, two_pass_knn_counts,
)
from pipeline.flow_retrieval import BoundedBruteForce, BruteForce
from pipeline.knn_wire import Frame, HEADER


def exhaustive(reference, labels, queries, configurations, classes):
    result = np.zeros((len(configurations), len(queries), classes), np.int64)
    for i, query in enumerate(queries):
        if all(v == -1 for v in query):
            continue
        pairs = [(sum(1 for x, v in zip(row, query) if v >= 0 and x != v), c)
                 for row, c in zip(reference, labels)]
        for a, (k, radius) in enumerate(configurations):
            eligible = sorted(d for d, _ in pairs if d <= radius)
            if eligible:
                cutoff = eligible[min(k, len(eligible)) - 1]
                for d, c in pairs:
                    result[a, i, c] += d <= cutoff
    return result


class ClassDistanceKNNTest(unittest.TestCase):
    def assert_methods(self, ref, y, q, cfg, classes, chunks=3, shards=None):
        index = PackedMismatchScanner(ref, [4] * ref.shape[1], query_block=2, ref_chunk=chunks, build_chunk=3)
        expected = exhaustive(ref, y, q, cfg, classes)
        for method in METHODS:
            got = retrieve_many(index, y, q, cfg, method=method, classes=classes, shards=shards)
            np.testing.assert_array_equal(got, expected, err_msg=method)

    def test_boundary_evictions_and_resets(self):
        # k=3: overflow at 4, evictions still at 4, drop to 3, overflow at 3,
        # then a drop to 1. All these transitions also occur across chunk boundaries.
        ds = np.array([4, 4, 4, 4, 4, 3, 3, 3, 3, 1, 1, 1, 1, 0])
        ref = (np.arange(5) < ds[:, None]).astype(np.int16)
        y = (np.arange(len(ds)) % 4).astype(np.uint8)
        q = np.array([[0] * 5, [99, -1, 1, -1, 0], [-1] * 5])
        # Check intermediate cutoffs too: a later threshold drop can hide an earlier evicted tie.
        for stop in range(1, len(ds) + 1):
            self.assert_methods(ref[:stop], y[:stop], q[:1], [(3, 4)], 4, chunks=2)
        for order in (np.arange(len(y)), np.arange(len(y))[::-1], np.random.default_rng(542).permutation(len(y))):
            for chunk in (1, 5):
                self.assert_methods(ref[order], y[order], q, [(3, 4)], 4, chunk)
                self.assert_methods(ref[order], y[order], q, [(1, -1), (1, 0), (2, 1), (3, 4), (90, 99)], 4, chunk)

    def test_global_boundary_not_local_vote_sum(self):
        # Shard 1 has only class 0 at distance 2. Shard 2 has many ties at 1.
        # Their local k=1 vectors are [2,0,0] and [0,2,1]; only the latter contributes globally.
        ref = np.array([[1, 1], [1, 1], [1, 0], [0, 1], [0, 1]])
        y, q = np.array([0, 0, 1, 1, 2], np.uint8), np.zeros((1, 2), int)
        np.testing.assert_array_equal(exhaustive(ref, y, q, [(1, 2)], 3)[0, 0], [0, 2, 1])
        uneven = [slice(0, 2), slice(2, 2), slice(2, 5)]
        for shards in (uneven, uneven[::-1]):
            self.assert_methods(ref, y, q, [(1, 2)], 3, shards=shards)
            self.assert_methods(ref, y, q, [(1, 0), (2, 1), (13, 2)], 3, shards=shards)

    def test_simulated_shards_and_arrival_orders(self):
        rng = np.random.default_rng(15)
        ref = rng.integers(0, 3, (7, 17), dtype=np.int16)
        y = np.array([4, 0, 2, 1, 0, 1, 3], np.uint8)
        q = np.vstack([ref[:2], np.full(17, -1), rng.integers(-1, 5, 17)])
        scanner = PackedMismatchScanner(ref, [4] * 17, ref_chunk=2, query_block=2)
        single = build_histogram(scanner, y, q)
        for s in (1, 2, 4, 8):
            for parts in (contiguous_shards(len(ref), s), interleaved_shards(len(ref), s)):
                for order in (parts, parts[::-1]):
                    merged = merge_histograms(build_shard_histograms(scanner, y, q, order))
                    np.testing.assert_array_equal(merged.counts, single.counts)
                    self.assert_methods(ref, y, q, [(2, 16)], 5, shards=order)
                    self.assert_methods(ref, y, q, [(1, -1), (1, 0), (3, 16), (11, 17)], 5, shards=order)

    def test_tied_records_on_multiple_full_shards(self):
        ref = np.zeros((21, 1), np.int16)
        y = np.arange(21, dtype=np.uint16) % 3
        for k in (1, 3, 6):
            self.assert_methods(ref, y, ref[:1], [(k, 0)], 3, shards=interleaved_shards(21, 4))

    def test_reduction_of_already_merged_summaries(self):
        d = np.array([4, 4, 2, 3, 3, 2, 2, 1, 1, 1, 0, 2, 2, 3, 4, 1], np.uint8)
        y = np.arange(len(d), dtype=np.uint8) % 5
        cfg = [(1, 4), (3, 4), (2, 1)]
        expected = exhaustive((np.arange(4) < d[:, None]), y, [[0]*4], cfg, 5)[:, 0]
        nodes = []
        for sl in contiguous_shards(len(d), 4):
            leaf = TopK.empty(3, 4, 5, y.dtype)
            leaf.update(d[sl], y[sl])
            nodes.append(leaf)
        a, b, c, e = nodes
        a.merge(b)
        e.merge(c)
        e.merge(a)
        np.testing.assert_array_equal([e.counts(*pair) for pair in cfg], expected)

    def test_empty_and_missing_inputs(self):
        ref = np.zeros((3, 2), np.int16)
        y = np.array([0, 2, 1], np.uint64)
        q = np.array([[-1, -1], [9, -1], [0, 0]])
        for n in (0, 3):
            for queries in (q, q[:0]):
                for parts in (None, contiguous_shards(n, 4)):
                    self.assert_methods(ref[:n], y[:n], queries, [(3, 1), (1, -1)], 4, shards=parts)

    def test_slices_and_tiles_borrow_storage_and_preserve_scores(self):
        rng = np.random.default_rng(57)
        for width in (17, 260):
            ref = rng.integers(0, 4, (7, width), dtype=np.uint8)
            q = rng.integers(-1, 7, (5, width), dtype=np.int32)
            counts = [4] * width
            scanner = PackedMismatchScanner(ref, counts, query_block=2, ref_chunk=3)
            view = scanner.restrict(slice(1, None, 2))
            self.assertTrue(np.shares_memory(view.data, scanner.data))
            self.assertIs(scanner._scratch(), view._scratch())
            for i, j, b, n, d, _ in view.mismatch_chunks(q):
                self.assertTrue(np.shares_memory(d, scanner._scratch()[2]))
                self.assertEqual(d.itemsize, 1 if width == 17 else 2)
                expected = np.count_nonzero((q[i:i+b, None] >= 0) & (q[i:i+b, None] != ref[1::2][None, j:j+n]), axis=2)
                np.testing.assert_array_equal(d, expected)
            np.testing.assert_array_equal(scanner.score(q), BruteForce(ref, counts).score(q))
            np.testing.assert_array_equal(BoundedBruteForce(ref, counts).score(q), scanner.score(q))

    def test_wire_size_crossovers_actual_bytes(self):
        ds = np.r_[np.arange(269) % 57, np.full(31, 57)]
        ref = (np.arange(57) < ds[:, None]).astype(np.uint8)
        y = ((np.arange(300) // 57) % 2).astype(np.uint8)
        y[-31:] = np.arange(31) % 2
        scanner = PackedMismatchScanner(ref, [2] * 57)
        for k, heap_bytes in ((1, 1 + 1 + 1 + 2*2), (270, 2 + 270 + 1 + 2*2)):
            for method in METHODS:
                stats = RetrievalStats()
                votes = retrieve_many(scanner, y, ref[:1], [(k, 57)], method=method,
                                      shards=[slice(None)], stats=stats)
                cutoff = 0 if k == 1 else 57
                np.testing.assert_array_equal(votes[0, 0], np.bincount(y[ds <= cutoff], minlength=2))
                self.assertEqual(stats.wire_bytes, HEADER.size + (1 + 2*58*2 if method == 'histogram' else heap_bytes))
                self.assertEqual(stats.messages, 1)

    def test_grouped_boundary_roundtrip_keeps_only_k_representatives(self):
        k = 200
        frame = Frame(1, 2, 10000, k, 5)
        state = TopK(k, 5, np.full(k, 3, np.uint8), np.ones(k, np.uint8), np.array([5000, 4800]))
        packet = frame.pack_top([state])
        self.assertEqual(len(packet), HEADER.size + 1 + 1 + 1 + 1 + 2*2)
        other, = frame.unpack_top(packet, TopK)
        self.assertEqual(len(other.d), k)
        np.testing.assert_array_equal(other.counts(1, 3), [5000, 5000])
        np.testing.assert_array_equal(other.counts(k, 2), [0, 0])

    def test_wide_symbols_and_invalid_frames(self):
        ref = np.array([[0]*257, [1]*257, [1]*257], np.uint8)
        y = np.array([0, 299, 299], np.uint16)
        self.assert_methods(ref, y, ref[:1], [(1, 0), (2, 257)], 300, shards=contiguous_shards(3, 2))
        frame = Frame(1, 2, 3, 1, 1)
        state = TopK(1, 1, np.array([1]), np.array([0]), np.array([0, 2]))
        packet = frame.pack_top([state])
        for bad in (packet[:-1], packet + b'x', b'bad', packet[:HEADER.size] + b'\x02'):
            with self.assertRaises(ValueError):
                frame.unpack_top(bad, TopK)

    def test_increment_without_packed_backend_and_truncation(self):
        h = ClassDistanceHistogram.empty(1, 7, 2, features=57)
        h.update(0, np.array([[2, 0, 3]], np.uint64), np.array([6, 6, 0], np.uint8), [57])
        np.testing.assert_array_equal(h.knn_counts(3, 2), [[0, 0, 0, 0, 0, 0, 2]])
        with self.assertRaises(ValueError):
            h.knn_counts(3, 3)

    def test_streaming_reuse_consumes_each_tile_once_and_bounds_live_query_rows(self):
        y = np.arange(8, dtype=np.uint8) % 3
        ref = np.zeros((len(y), 3), np.int16)
        q = np.zeros((5, 3), np.int16)
        self.assertTrue(np.shares_memory(_labels(y, len(y))[0], y))

        class Scanner(PackedMismatchScanner):
            def mismatch_chunks(self, block):
                self.blocks.append(len(block))
                yield from super().mismatch_chunks(block)

        scanner = Scanner(ref, [3]*3, ref_chunk=2, query_block=2)
        cfg = [(1, 0), (4, 1), (8, 3)]
        expected = exhaustive(ref, y, q, cfg, 3)
        for method in METHODS:
            scanner.blocks = []
            out = np.empty_like(expected)
            self.assertIs(retrieve_many(scanner, y, q, cfg, method=method, out=out), out)
            self.assertEqual(scanner.blocks, [2, 2, 1])
            np.testing.assert_array_equal(out, expected)
        np.testing.assert_array_equal(two_pass_knn_counts(scanner, y, q, 1, 0), expected[0])

        def locals_using_same_storage():
            local = ClassDistanceHistogram.empty(1, 1, 0)
            for n in (1, 2, 3):
                local.counts.fill(n)
                yield local

        self.assertEqual(merge_histograms(locals_using_same_storage()).counts.item(), 6)

    def test_rejects_invalid_inputs_and_partitions(self):
        for ref, bins in (([[-1]], [4]), ([[0]], [16])):
            with self.assertRaises(ValueError):
                PackedMismatchScanner(ref, bins)
        scanner = PackedMismatchScanner([[0], [1]], [2])
        for y, q, cfg, parts in (([-1, 0], [[1]], [(1, 0)], None), ([0], [[1]], [(1, 0)], None),
                                 ([0, 2], [[-2]], [(1, 0)], None), ([0, 2], [[1]], [(0, 0)], None),
                                 ([0, 2], [[1]], [(1, 0)], [slice(1, 2)]),
                                 ([0, 2], [[1]], [(1, 0)], [slice(0, 2), slice(1, 2)])):
            with self.assertRaises(ValueError):
                retrieve_many(scanner, y, q, cfg, method='heap', shards=parts)
        with self.assertRaises(ValueError):
            merge_histograms([])
