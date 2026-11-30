import unittest

import numpy as np

from pipeline.bitmap_histogram_knn import BitmapHistogramIndex
from pipeline.class_distance_knn import (PackedMismatchScanner, build_histogram, contiguous_shards,
                                         interleaved_shards, retrieve_many)
from pipeline.knn_wire import Frame
from tests.test_class_distance_knn import exhaustive


class BitmapHistogramTest(unittest.TestCase):
    def test_histograms_votes_and_shards(self):
        rng = np.random.default_rng(542)
        cfg = [(1, -1), (1, 0), (3, 3), (1000, 9)]
        for n in (0, 1, 63, 64, 65, 129):
            ref = rng.integers(0, 3, (n, 9), dtype=np.int16)
            if n > 2:
                ref[1] = ref[0]
                # Force identical postings across features, exercising weighted color increments.
                ref[:, 1:4] = ref[:, :1]
            labels = rng.integers(0, 3, n, dtype=np.uint8)
            q = rng.integers(-1, 6, (5, 9), dtype=np.int16)
            q[0] = -1
            q[1] = 0
            packed = PackedMismatchScanner(ref, [3]*9, query_block=2)
            expected = build_histogram(packed, labels, q, classes=3).counts
            independent = np.zeros_like(expected)
            for i, query in enumerate(q):
                if np.any(query >= 0):
                    for row, label in zip(ref, labels):
                        d = sum(a != b for a, b in zip(row, query) if b >= 0)
                        independent[i, label, d] += 1
            np.testing.assert_array_equal(expected, independent)
            votes = exhaustive(ref, labels, q, cfg, 3)
            for color in (False, True):
                index = BitmapHistogramIndex(ref, labels, [3]*9, classes=3, color=color,
                                             query_word_chunk=1, query_block=2)
                np.testing.assert_array_equal(build_histogram(index, labels, q, classes=3).counts, independent)
                np.testing.assert_array_equal(retrieve_many(index, labels, q, cfg, method='histogram',
                                                           classes=3), votes)
                for s in (1, 2, 4, 8):
                    for parts in (contiguous_shards(n, s), interleaved_shards(n, s)):
                        cells = np.zeros_like(independent)
                        for part in parts:
                            local = index.restrict(part)
                            counts = build_histogram(local, labels[part], q, classes=3).counts
                            frame = Frame(len(q), 3, local.rows, 0, 9)
                            cells += frame.unpack_hist(frame.pack_hist(counts))
                        np.testing.assert_array_equal(cells, independent)
                        got = retrieve_many(index, labels, q, cfg, method='histogram', classes=3,
                                            shards=parts[::-1])
                        np.testing.assert_array_equal(got, votes)

    def test_alignment_and_incomplete_reference_rejected(self):
        ref = np.array([[0, 0], [1, 1]], np.int16)
        labels = np.array([0, 1])
        for color in (False, True):
            with self.assertRaises(ValueError):
                BitmapHistogramIndex([[-1, 0]], [0], [2, 2], color=color)
            index = BitmapHistogramIndex(ref, labels, [2, 2], color=color)
            with self.assertRaisesRegex(ValueError, 'labels'):
                retrieve_many(index, labels[::-1], ref, [(1, 2)], method='histogram')
            with self.assertRaises(ValueError):
                retrieve_many(index, labels, ref, [(1, 2)], method='partition')
