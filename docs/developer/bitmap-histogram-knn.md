# Direct bitmap class-distance histograms

`pipeline/bitmap_histogram_knn.py` implements experimental direct histogram
generation using ordinary postings or optimized color-deduplicated postings.
Reference flows must be complete. Labels are separate row-aligned metadata and
are validated against the index, not distance features. The existing bitmap
score API is unchanged.

For each valid query token, the index adds its posting to bit-sliced match
counters in bounded word chunks. Color postings are added with their exact
query multiplicity using binary-weight ripple carries. Each required match
count is turned into an equality mask, intersected with each class bitmap and
population-counted into its mismatch-distance cell. No per-reference distance
array is produced. An unseen query value is valid but matches no reference;
missing query values are ignored. All-missing queries have no eligible rows.
Class masks contain only actual rows, including in a partial last word.

The output is the existing integer `ClassDistanceHistogram`: radius truncation,
inclusive boundary ties, grid reuse and serialized shard reduction use the
existing kNN code. Basic-slice shard simulation masks the global class bitmaps;
it scans the global posting layout, not a separately built physical shard.
Consequently simulated shard timings and memory do not represent a distributed
deployment. Incomplete references are rejected; their variable joint-valid
denominators require a future explicitly different distance contract.

For `N` references, `D` features, `W=ceil(N/64)`, `P=ceil(log2(D+1))`,
`C` label classes and radius `R`, counter construction costs up to
`O(DPW)` word operations, followed by `O((R+1)(P+C)W)` equality/intersection
work. Persistent class masks add `8CW` bytes and the implementation retains a
copy of labels to check alignment. Histogram state costs
`8 * active_queries * C * (R+1)` bytes; bitmap-counter scratch is chunked by
`query_word_chunk`. Shard selection also creates row-position and class-mask
temporaries. Python and NumPy overhead, inputs, output and process RSS are
additional. The color bitmap index has its existing partition-refinement
construction cost.

## Reproduction

Use the pinned environment and the frozen development workload. A new output
directory is required for every run. The existing controller verifies workload
and certificate hashes, refuses the final-test override, checks available memory,
uses isolated single-threaded children and a 512 MiB RSS watchdog, and verifies
each answer against a separately computed unpacked oracle. `--comparison`
selects packed partition, packed histogram, ordinary bitmap histogram and color
bitmap histogram. `--shards 0 4` compares direct retrieval with four *simulated*
serialized shards. The `packed_layout_bytes` record for a bitmap arm includes
the bitmap index, class masks and its label copy; `label_bytes` is the separate
input label array. `pack_ns` includes bitmap and class-mask construction.

```sh
PY=/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3
ROOT=results/flow_retrieval_workload_extended_20261125
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
ID=$("$PY" -c 'import uuid; print(uuid.uuid4().hex)')
"$PY" -m experiments.class_distance_knn "$ROOT" "results/bitmap_hist_single_$ID" \
  --comparison --mode single --sizes 4000 16000 30000 --queries 32 \
  --k 1 1000 --radius 5 57 --shards 0 4 --repeats 3
"$PY" -m experiments.class_distance_knn "$ROOT" "results/bitmap_hist_reuse_$ID" \
  --comparison --mode reuse --sizes 4000 16000 30000 --queries 32 \
  --k 1 1000 --radius 5 57 --shards 0 4 --repeats 3
```

The independent tests in `tests/test_bitmap_histogram_knn.py` compare every
cell against unpacked row comparisons and packed histograms, and votes against
an independent sort oracle. They include random data, duplicate rows, weighted
colors, unseen/missing query values, partial words, class alignment and 1, 2,
4 and 8 contiguous and interleaved shards, including serialized histogram
roundtrips. The full suite passed 350 tests (8 skipped), the focused suite
passed 30 tests, and `drift_detection/test_drift_psi.py` passed 20/20 with the
pinned interpreter and one numeric thread. The full suite emitted an existing
unclosed-file warning and timestamp-format warning.

## Local comparison: single configurations

On the pinned development workload, `results/bitmap_hist_feasibility_20261126_a1`
completed all eight feasibility trials, and
`results/bitmap_hist_single_20261126_a1` completed **288** trials: four
methods, 4k/16k/30k reference positions, 32 fixed query appearances, `k=1`
and `1000`, radius 5 and 57, direct or four simulated contiguous shards, and
three repetitions. All final answers matched the separate unpacked oracle.
The watchdog/admission and hash checks described above were active. Numbers
below are three-repeat medians; construction and loading are excluded from
retrieval. The 30k historical workload has 29,992 distinct source IDs, not
30,000 independently sampled flows. This is one host and one short query
prefix, not distributed performance.

Direct retrieval throughput in query appearances per second:

| Rows | k, radius | Packed partition | Packed histogram | Ordinary bitmap histogram | Color bitmap histogram |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,000 | 1, 5 | 4,938 | 5,042 | 1,514 | 1,667 |
| 4,000 | 1000, 57 | 3,161 | 4,969 | 498 | 515 |
| 16,000 | 1, 5 | 1,833 | 1,859 | 998 | 1,041 |
| 16,000 | 1000, 57 | 1,108 | 1,856 | 209 | 215 |
| 30,000 | 1, 5 | 1,073 | 1,065 | 524 | 570 |
| 30,000 | 1000, 57 | 662 | 1,048 | 112 | 114 |

At 30k, direct construction medians for `(1000,57)` were 13.56 ms packed
partition, 13.45 ms packed histogram, 66.30 ms ordinary bitmap, and 797.63 ms
color bitmap. Persistent layout bytes were 960,228 packed, 1,206,332 ordinary
and 1,120,036 color. The bitmap figures include class masks and the label copy;
each arm also has the separate 30,000-byte input label array. Median sampled
whole-process retrieval RSS was respectively 49.62, 48.47, 41.80 and 41.62
MiB. RSS includes the interpreter, inputs and allocator state, is sampled rather
than a hard phase high-water mark, and is not index-only memory.

With four serial simulated shards at 30k, `(1,5)` throughput was 780, 846,
135 and 142 q/s in the same arm order; actual serialized reply totals for
32 queries were 640 B for partition and 1,718 B for each histogram arm.
At `(1000,57)`, throughput was 415, 855, 29 and 29 q/s, and reply totals
were 118,257 B for partition and 21,841 B for each histogram arm. These are
encoded in-process messages, not network measurements. The bitmap simulator
scans the global posting words for each shard, so its sharded throughput is
especially unsuitable as a prediction for physically partitioned workers.

### Four-configuration reuse

`results/bitmap_hist_reuse_20261126_a1` completed **72** additional
oracle-checked trials with the same sizes, queries, repetitions and shard
choices. Each query reuses one summary to answer the full Cartesian grid
`k={1,1000}`, `radius={5,57}`. Direct median throughput in queries per second
(one query includes all four answers):

| Rows | Packed partition | Packed histogram | Ordinary bitmap histogram | Color bitmap histogram |
| ---: | ---: | ---: | ---: | ---: |
| 4,000 | 2,896 | 4,878 | 491 | 503 |
| 16,000 | 1,074 | 1,860 | 214 | 216 |
| 30,000 | 655 | 1,025 | 111 | 112 |

At 30k and four simulated shards the corresponding rates were 417, 858, 28
and 28 q/s. Reply totals were 118,257 B for partition and 21,841 B for each
histogram. Reuse avoids rescanning for each configuration for all arms; it
does not remove the cost of computing the full-radius bitmap histogram.

On this local comparison, packed histogram is the recommended starting backend
for AWS histogram evaluation, with packed partition retained as a comparator
for small `k` and communication-sensitive settings. Neither bitmap path won
throughput or persistent layout size here; color construction was particularly
costly. These findings do not establish an AWS winner or distributed speedup.
