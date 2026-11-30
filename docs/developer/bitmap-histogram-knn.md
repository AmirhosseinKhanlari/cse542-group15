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

The recorded environment was macOS 15.8.3 ARM64, Python 3.12.0, NumPy 1.26.4
and psutil 7.2.2. Admission required 4.50 GiB available and the child budget
was 512 MiB. The plans identify the pre-commit worktree as dirty on `a8c21a8`;
their recorded hashes of all listed benchmark source files match the committed
implementation at `c3af752`. They are ignored local artifacts, not files
shipped with the repository.

Direct retrieval throughput in query appearances per second:

| Rows | k, radius | Packed partition | Packed histogram | Ordinary bitmap histogram | Color bitmap histogram |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,000 | 1, 5 | 4,938 | 5,042 | 1,514 | 1,667 |
| 4,000 | 1000, 57 | 3,161 | 4,969 | 498 | 515 |
| 16,000 | 1, 5 | 1,833 | 1,859 | 998 | 1,041 |
| 16,000 | 1000, 57 | 1,108 | 1,856 | 209 | 215 |
| 30,000 | 1, 5 | 1,073 | 1,065 | 524 | 570 |
| 30,000 | 1000, 57 | 662 | 1,048 | 112 | 114 |

The other two single-configuration combinations were:

| Rows | k, radius | Packed partition | Packed histogram | Ordinary bitmap histogram | Color bitmap histogram |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,000 | 1, 57 | 4,593 | 5,058 | 477 | 517 |
| 4,000 | 1000, 5 | 5,205 | 5,088 | 1,589 | 1,692 |
| 16,000 | 1, 57 | 1,784 | 1,865 | 213 | 213 |
| 16,000 | 1000, 5 | 1,877 | 1,848 | 994 | 1,078 |
| 30,000 | 1, 57 | 1,051 | 1,068 | 112 | 113 |
| 30,000 | 1000, 5 | 1,087 | 1,063 | 527 | 566 |

The following **amortized latency** is median time to answer the 32-query
batch divided by 32, in ms/query. It is derived from measured retrieval time,
not an individually measured request latency or a p50/p95:

| Rows | k, radius | Packed partition | Packed histogram | Ordinary bitmap | Color bitmap |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,000 | 1, 5 | 0.203 | 0.198 | 0.660 | 0.600 |
| 4,000 | 1000, 57 | 0.316 | 0.201 | 2.010 | 1.942 |
| 16,000 | 1, 5 | 0.546 | 0.538 | 1.002 | 0.961 |
| 16,000 | 1000, 57 | 0.902 | 0.539 | 4.783 | 4.654 |
| 30,000 | 1, 5 | 0.932 | 0.939 | 1.907 | 1.756 |
| 30,000 | 1000, 57 | 1.510 | 0.954 | 8.902 | 8.793 |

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

## Memory and construction accounting

The table uses the **same direct `(1000,57)` single-configuration trials**
as the throughput table, with three-repeat medians. Before construction is
`rss_after_load_bytes`, after construction is `rss_after_pack_bytes` before
releasing the unpacked reference, query peak is the sampled retrieval-phase
peak including its endpoints, and process peak is the OS-reported lifetime
`ru_maxrss`. RSS values are whole-process MiB, not index-only measurements.
Construction includes class bitmap and label-copy creation in bitmap arms.
The layouts column includes the separately held input label array for every
arm; bitmap layouts additionally contain their alignment-check label copy and
class masks. Thus it is `packed_layout_bytes + label_bytes`, not an RSS delta.

| Rows | Method | Build ms | Before MiB | After MiB | Query peak MiB | Process peak MiB | Layout + input labels B |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | Packed partition | 2.10 | 35.48 | 42.20 | 42.62 | 42.62 | 132,228 |
| 4,000 | Packed histogram | 2.10 | 35.48 | 42.20 | 42.39 | 42.39 | 132,228 |
| 4,000 | Ordinary bitmap | 9.10 | 35.48 | 36.14 | 36.20 | 36.20 | 167,708 |
| 4,000 | Color bitmap | 107.78 | 35.48 | 36.69 | 36.72 | 36.72 | 156,116 |
| 16,000 | Packed partition | 7.39 | 36.80 | 44.11 | 45.23 | 45.23 | 528,228 |
| 16,000 | Packed histogram | 7.26 | 38.39 | 45.78 | 45.94 | 45.94 | 528,228 |
| 16,000 | Ordinary bitmap | 35.59 | 37.17 | 39.53 | 39.58 | 39.58 | 659,956 |
| 16,000 | Color bitmap | 423.23 | 37.69 | 39.64 | 39.69 | 39.69 | 613,956 |
| 30,000 | Packed partition | 13.56 | 38.33 | 47.00 | 49.62 | 49.62 | 990,228 |
| 30,000 | Packed histogram | 13.45 | 38.33 | 48.16 | 48.47 | 48.47 | 990,228 |
| 30,000 | Ordinary bitmap | 66.30 | 38.33 | 41.72 | 41.80 | 41.80 | 1,236,332 |
| 30,000 | Color bitmap | 797.63 | 38.33 | 41.52 | 41.62 | 41.62 | 1,150,036 |

**Construction allocation peak: unavailable for all four methods and all
three sizes. Temporary query allocations: unavailable for all four methods
and all three sizes.** The feasibility, single and reuse plans record
`trace=false`; no `traced_pack_peak_bytes` or `traced_auxiliary_peak_bytes`
was collected in this comparison. RSS differences are not substitutes for
allocation peaks, and `retained_tile_bytes` is an implementation estimate,
not a measurement of temporary allocations. Previously published traces for
the separate bitmap score and packed-kNN experiments are not measurements
of these four combined arms.

**Interpretation:** bitmap arms had lower sampled whole-process RSS in these
trials: at 30k, about 6.7–6.9 MiB below packed histogram at query peak, with
similarly lower reported lifetime peaks. That is potentially useful under a
tight process-memory budget, but does not prove an index-only memory advantage
or a reproducible hard limit: interpreter, loaded inputs, build temporaries,
allocator retention, sampling, host noise and RSS baselines contribute.
Their persistent layouts including labels were actually **larger** than
packed (about 25% ordinary and 16% color at 30k). These measurements do not
establish the minimum feasible memory budget or an RSS/throughput Pareto
winner on other systems. The complexity and byte formulas above are theoretical
bounds, not these measured peaks.

## Interpretation and final recommendation

**Measured evidence:** packed histogram was close to partition at tight radius
and decisively faster for the measured broad-radius, large-`k` cases. Bitmap
histograms were slower across the measured configurations; color construction
was particularly expensive. Color deduplication reduced bitmap persistent
storage, but not enough to beat the packed layout. Four-shard histogram
replies matched in size across the three histogram producers; the conventional
reply was smaller at the measured small `k` and larger at large `k`.

**Mechanistic interpretation, not an ablation:** packed histogram uses a
vectorized packed scan and aggregates a bounded number of distance bins,
avoiding retention and selection of up to `k` candidates; this can pay off
when many neighbors qualify. Partition can discard candidates quickly at
small `k` or tight radii and avoids a full histogram summary, making it
competitive and sometimes smaller on the wire. The bitmap path avoids
per-row distances, but builds bit-sliced counters, creates equality masks for
each covered distance, intersects class masks and performs population counts;
its current Python/NumPy dispatch and Python word-popcount loops can outweigh
the saved distance materialization. Broad radii require more masks, and the
serial shard simulator repeats global-word scans. These are plausible causes,
not independently timed optimization ablations.

For AWS, start with **packed histogram** for exact broad-radius or large-`k`
evaluation, and retain **packed partition** as a first-class comparator for
small `k`, tight radii and communication-sensitive workloads. Bitmap arms
remain useful research baselines, especially if a hard process-memory limit
is empirically shown to favor them, posting layouts are already resident, or
data have much greater posting redundancy. None of the local results proves
an AWS winner, a production deployment, or distributed speedup. Larger
references, class counts, feature widths, posting densities, duplicate-posting
rates, query sparsity, radii, tie distributions and `k` can change the
storage, compute and wire tradeoffs; that is a hypothesis to test, not a
measured crossover.

## Future investigations — not implemented

- Compare native Rust bitmap and packed baselines under equivalent contracts;
  avoid attributing implementation-language differences to the algorithms.
- Fuse counter updates, equality-mask generation and popcounts, then measure
  them against equally optimized packed histogram and partition kernels.
- Explore adaptive sparse/dense postings where density and metadata costs
  justify the extra representation and branching complexity.
- Evaluate larger, independently sourced reference populations with validated
  provenance and splits; do not count replicated positions as independent flows.
- Specify and test incomplete-reference distance and radius semantics before
  adding support; the current integer-mismatch contract rejects those inputs.
- Implement and measure actual distributed execution, physical shard placement,
  query fan-out, transport framing and network traffic; the current serial codec
  simulator is not a distributed benchmark.
