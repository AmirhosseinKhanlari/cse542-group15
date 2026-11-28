# Experimental bitmap histogram kNN — initial native evaluation

This page documents the **completed local campaign** at `753f385`, not a
claim that every planned evaluation is complete. All four implementations
remain available; the bitmap implementations are experimental. The separate
[AWS handoff](../plans/rust-knn-aws-handoff.md) describes proposed integration
and does not imply that Rust has been deployed.

## Contract and architecture

All four arms answer the same full kNN question. References must be complete
and have at most 15 bins per feature; labels are row-aligned metadata, not
features. For a query with `V` non-missing features, distance is the integer
number of mismatching query-valid bins. A missing query value (`-1`) is
ignored; a valid unseen value contributes a mismatch. Duplicate reference
positions remain distinct. For each `(k, radius)`, include all eligible
positions through the kth eligible distance, **including every boundary
tie**. If fewer than `k` qualify, include all eligible positions. No eligible
rows or no valid query features gives zero votes. Results are `int64`
`[configuration, query, class]` counts; they are not neighbor identities.

| Arm | Entry point and data path | Storage and query trade-off |
| --- | --- | --- |
| Packed + partition | `KnnIndex::retrieve_many(..., Method::Partition, ...)` in `rust/flow_index/src/knn.rs` uses the shared packed mismatch tiles, then buffered `select_nth_unstable` with a boundary and per-class overflow counts. | Holds a bounded top-K summary rather than a full distance matrix; supports tie-inclusive voting and reuse for smaller k/radii. Selection and merge costs grow with K and candidate distribution. |
| Packed + histogram | The same `KnnIndex` and `brute::packed_mismatch_tile`, with `Method::Histogram`, accumulate class-by-distance cells up to the largest requested radius; prefix sums extract all configurations. | Shares the compact nibble-packed reference and reusable distance tile with partition. Histogram storage and aggregation depend on classes and radius, not k. |
| Ordinary bitmap + histogram | `BitmapKnnIndex::new(..., color=false)` in `bitmap_knn.rs` builds token postings and row-aligned class masks. For each query and word block, `BlockCounter` accumulates matching postings into bit-sliced count planes; equality masks for each covered distance are ANDed with each class mask and popcounted. | Avoids a per-reference distance tile, but its histogram API currently materializes `queries × classes × (radius+1)` `u64` cells. Class masks are additional persistent storage. |
| Mantis-inspired color bitmap + histogram | `BitmapKnnIndex::new(..., color=true)` uses exact word-based partition refinement to map tokens with identical postings to one bitmap; class-mask extraction is otherwise shared with the ordinary bitmap. | Saves duplicate posting rows. The current query loop **re-adds a shared posting once per matching token** to preserve multiplicity; weighted grouped adds are not implemented. Color IDs are local to the index. This is not the full Mantis system or MST compression. |

The packed kernel stores 16 four-bit codes per `u64`, traverses word-major
reference chunks, collapses XORs to one mismatch bit per nibble, and uses
`count_ones`; its default reusable tile is 32 queries by 2,048 reference
positions. The bitmap counter works on 16 `u64` lanes (1,024 positions) at a
time using carry-save additions and a final ripple of pending carries.
Compiler auto-vectorization is used; neither an intrinsic SIMD implementation
nor a proven per-ISA speedup is implied. The existing `bitmap-opt` score
index and the Rust `color`/`bounded-color-*` **posting-list** indexes are
separate score-only implementations, not these two bitmap kNN arms. Do not
compare their score-only throughput directly with full vote throughput.

The packed `shards` option is an in-process **serial simulation**: each
shard summary is encoded, decoded and merged. `HST1` histogram summaries
retain all class-distance cells through the common maximum radius, so
disjoint histograms can be added before finding the global cutoff. `TOP1`
retains candidate records plus boundary overflow, which must be included
only when its boundary survives the merge. Summing local final vote vectors
is not equivalent. The bitmap index can be constructed over a physical
reference slice and produce a local materialized histogram, but the benchmark
does not yet wire those summaries or execute them in parallel.

## Certified development-workload results (2026-11-26)

All **108 direct runs** (4 arms × 3 sizes × 3 configurations × 3 repeats)
matched the independent unpacked Python vote oracle for all 2,000 queries.
The checked development workload hash is
`2f85c844d26aded451ca139aa51d6386b63e4114f04bb9e19012cf19d7b7b0fc`;
the 30,000 reference positions include 29,992 distinct source rows. The
queries are appearances, not independent applications. In addition, 14
bitmap variants / 28 output arrays matched independently computed Python
cells and votes at 0, 1, 63, 64, 65, 129 and 1025 rows. This is not yet a
complete Python-oracle test of serialized physical-shard bitmap summaries.

The single-threaded release runs used the same reference, query prefix,
output contract, warmup and 200-query windows on an Apple M2 MacBook Air,
macOS 15.8.3, with no affinity control. The counting allocator was disabled; the
50 ms external RSS watchdog and native sampler were active for every arm.
The exact profiling overhead has **not** been quantified. Three rotated
repetitions per cell; rates are median queries/s with min–max in parentheses.
Grid means all six `(k,r)` pairs in one request, not six separate queries.

| N | Configuration | Packed partition | Packed histogram | Bitmap histogram | Color bitmap histogram |
|---:|---|---:|---:|---:|---:|
| 4,000 | 1, 5 | 66,588 (54,823–66,755) | 74,505 (74,337–74,785) | 183,571 (182,386–183,795) | 184,994 (184,430–185,104) |
| 4,000 | 1000, 57 | 26,467 (26,459–26,637) | 67,670 (67,633–67,686) | 39,603 (39,566–39,621) | 39,658 (39,613–39,695) |
| 4,000 | grid | 22,980 (22,953–22,996) | 67,802 (67,735–67,820) | 39,535 (39,494–39,644) | 39,637 (39,609–39,649) |
| 16,000 | 1, 5 | 17,244 (17,235–17,267) | 18,708 (18,698–18,713) | 50,158 (50,084–50,191) | 50,364 (50,259–50,413) |
| 16,000 | 1000, 57 | 8,621 (8,614–8,631) | 17,069 (17,059–17,100) | 10,198 (10,197–10,216) | 10,202 (10,071–10,203) |
| 16,000 | grid | 8,280 (8,275–8,280) | 17,050 (17,033–17,061) | 10,181 (10,176–10,184) | 10,196 (10,189–10,203) |
| 30,000 | 1, 5 | 9,302 (9,297–9,307) | 9,983 (9,976–9,986) | 26,601 (26,575–26,626) | 26,826 (26,785–26,877) |
| 30,000 | 1000, 57 | 5,499 (5,498–5,503) | 9,109 (9,105–9,114) | 5,421 (5,419–5,425) | 5,433 (5,427–5,442) |
| 30,000 | grid | 5,359 (5,357–5,363) | 9,108 (9,107–9,113) | 5,420 (5,418–5,423) | 5,434 (5,430–5,442) |

At 30k, construction medians for the grid were 3.12 / 3.10 / 5.26 /
11.52 ms in the above arm order; logical persistent bytes including labels
or class masks were 990,228 / 990,228 / 1,176,100 / 1,089,804. For
`(1,5)` single-query p50/p95/p99, in microseconds, were 110.3/114.3/120.2,
100.6/113.4/121.8, 38.1/41.7/50.5, and 37.7/44.6/48.0. For `(1000,57)`
they were 183.3/198.1/206.2, 113.7/123.5/126.9, 183.6/194.0/206.4,
and 183.0/191.4/205.0. Each percentile is the median of three trial
percentiles, each based on only 256 individual calls; the p99 is tentative.

### Construction and logical resident payload

Build times below are medians of the same three **grid** trials, from decoded
reference inputs to a query-ready index, including validation and building
labels or class masks. Payload includes packed labels or bitmap class masks,
respectively. It is not RSS, allocated capacity, input size, or a peak.

| N | Packed partition ms / bytes | Packed histogram ms / bytes | Ordinary bitmap ms / bytes | Color bitmap ms / bytes |
| ---: | ---: | ---: | ---: | ---: |
| 4,000 | 0.413 / 132,228 | 0.434 / 132,228 | 0.710 / 159,476 | 1.577 / 147,884 |
| 16,000 | 1.651 / 528,228 | 1.648 / 528,228 | 2.833 / 627,724 | 6.195 / 581,724 |
| 30,000 | 3.123 / 990,228 | 3.097 / 990,228 | 5.263 / 1,176,100 | 11.518 / 1,089,804 |

The two packed arms construct the same layout; small build differences are
trial variation, not an architectural distinction. More complete construction
and per-trial timing values are in the committed `trials.json`.

### Crossover: evidence and mechanism

**Measured:** at 30k and `(1,5)`, ordinary bitmap reached 26,601 queries/s
versus packed histogram's 9,983; at `(1000,57)`, packed histogram reached
9,109 versus bitmap's 5,421. The same ordering is present at the three
measured sizes. At the full-radius six-configuration grid, packed histogram
also leads and answers all six configurations from one scan. These trials
change **both k and radius**, and only the two endpoint configurations and
the grid were measured individually in this campaign; they do not locate an
exact radius or k crossover, nor prove a universal ordering.

**Code-based explanation, not a measured ablation:** the bitmap path pays
to accumulate postings once per query block of rows and then tests each
distance through `min(radius,V)`. A tight radius requires few equality masks,
class intersections and popcounts, processing many rows per word. A broad
radius requires many more masks and popcounts, increasing extraction work.
The packed histogram computes each row's distance using the same packed scan
at either radius and bins the resulting distances; it avoids one bitmap
equality-mask construction per covered distance. These mechanisms plausibly
explain the observed reversal, but the benchmark does not separately time
bitmap accumulation versus extraction and does not isolate the effect of k.
Different feature widths, class counts, bin densities, tie distributions or
hardware may move or eliminate the crossover. Color deduplication lowers
posting storage, but repeated additions mean its query-rate gain should not be
attributed to a measured weighted-color optimization.

**Follow-up (branch `experiment/local-research-followups`):** the extraction above
evaluates every distance level with no stop on k. An opt-in k-aware variant
(arms `Ck`/`Dk`, `BitmapKnnIndex::histogram_kstop`) stops once every configuration's
cutoff is settled and keeps the votes exact; factorial k and radius sweeps locate
the crossover instead of comparing endpoints. See
[local research follow-ups](local-research-followups.md); the baseline arms and
the results above are unchanged.

**Separate RSS runs:** 5 ms external samples, 512 MiB sampled watchdog,
one fresh process per arm/size, six-configuration grid. Raw timestamped
samples and the exact phase markers are in
`results/rust_eval_rss_20261126_a3/`. Query statistics below are unweighted
sample means/quantiles, in MiB, including the sustained batch calls and
individual-query calls after warmup. Samples are attributed when the parent
receives phase markers, so phase boundaries are approximate.

| N | Arm | Query mean / median / p95 / sampled max MiB | Query samples | OS lifetime HWM through build / through query MiB |
|---:|---|---|---:|---|
| 4,000 | partition | 3.94 / 3.94 / 3.98 / 3.98 | 19 | 3.20 / 3.98 |
| 4,000 | histogram | 3.30 / 3.30 / 3.30 / 3.30 | 6 | 3.20 / 3.30 |
| 4,000 | bitmap | 3.44 / 3.44 / 3.45 / 3.45 | 11 | 3.19 / 3.45 |
| 4,000 | color bitmap | 3.47 / 3.47 / 3.48 / 3.48 | 11 | 3.23 / 3.48 |
| 16,000 | partition | 6.55 / 6.55 / 6.55 / 6.55 | 49 | 5.95 / 6.55 |
| 16,000 | histogram | 6.05 / 6.05 / 6.05 / 6.05 | 24 | 5.95 / 6.05 |
| 16,000 | bitmap | 5.99 / 5.98 / 6.00 / 6.00 | 40 | 5.94 / 6.00 |
| 16,000 | color bitmap | 7.07 / 7.15 / 7.27 / 7.27 | 40 | 6.66 / 7.28 |
| 30,000 | partition | 9.71 / 9.69 / 9.84 / 9.84 | 75 | 9.11 / 9.86 |
| 30,000 | histogram | 9.24 / 9.27 / 9.27 / 9.27 | 45 | 9.11 / 9.27 |
| 30,000 | bitmap | 9.14 / 9.14 / 9.16 / 9.16 | 75 | 9.09 / 9.16 |
| 30,000 | color bitmap | 9.17 / 9.17 / 9.19 / 9.19 | 74 | 9.14 / 9.19 |

Only 1–3 samples fell in construction. **Sampled build maxima are not true
construction peaks.** macOS lifetime high-water marks include input loading
and cannot isolate phase peaks or allocation live bytes. Raw inputs remain
resident; allocator retention, input files, output buffers and page state
affect RSS. These are one profiling run per cell, not memory confidence
intervals or enforced memory-budget results. All profiling outputs were
separately compared to the oracle. `allocation_tracking_enabled false` means
zero-valued allocator counters in the throughput files are unavailable,
not evidence of zero allocations.

For communication, 54 **serial, in-process simulated** 4-shard packed trials
also matched the oracle. At 30k, for all 2,000 queries, the partition and
histogram frames respectively totaled 44,596 / 117,809 bytes for `(1,5)`,
and 7,266,087 / 1,367,614 bytes for `(1000,57)` and for the grid. Median
reduction-only times for the latter were 44.22 / 0.20 ms. These are encoded
reply lengths including frame headers, not network traffic or physical-worker
measurements. Bitmap serialization has not been measured; do not treat its
direct-arm zero byte counter as a transmitted result.

**Recommendation for these data:** among the measured arms, packed
histogram is the fastest broad-radius/grid arm and has the smallest logical
layout; ordinary/color bitmap wins for tight radius, using a larger layout.
Color saved about 86 kB versus ordinary bitmap at 30k but its build took
longer and its query rates were close; repeated additions mean no optimized
weighted-color claim is warranted. RSS is too noisy and unreplicated to
choose a hard-memory winner. These are systems findings, not evidence about
classification or retraining quality.

Reproduction (the staging and every trial call the unchanged 4.50 GiB
admission guard; outputs must be new):

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
WORKLOAD=results/flow_retrieval_workload_extended_20261125
RUN_ROOT="results/rust_eval_reproduction_$(date -u +%Y%m%d_%H%M%S)"
cargo build --release --manifest-path rust/flow_index/Cargo.toml --bin native_bench
python3 -m experiments.rust_native_stage "$WORKLOAD" "$RUN_ROOT/stage" --sizes 4000 16000 30000 --knn-queries 2000
python3 -m experiments.rust_matched_trials rust/flow_index/target/release/native_bench "$RUN_ROOT/stage" "$RUN_ROOT/direct" --repeats 3
python3 -m experiments.rust_matched_trials rust/flow_index/target/release/native_bench "$RUN_ROOT/stage" "$RUN_ROOT/wire" --repeats 3 --shards 4
python3 -m experiments.rust_rss_profile rust/flow_index/target/release/native_bench "$RUN_ROOT/stage" "$RUN_ROOT/profile-histogram" --method histogram --size 30000 --configs 1:5/128:5/1000:5/1:57/128:57/1000:57
```

`WORKLOAD` must point to the separately obtained certified development-only
workload. The command above profiles one arm; use fresh output paths and each
of `partition`, `histogram`, `bitmap-histogram`, and
`color-bitmap-histogram` to collect all four. The guard can stop a run when
the host lacks memory. A 512 MiB sampled watchdog is not a hard memory limit.
The host's Rust release configuration and CPU affect results; save the actual
toolchain, binary hash and host information with a reproduction.

To reproduce the independent Python edge fixtures using the pinned reference
revision already in Git, without modifying that branch:

```sh
PARITY_ROOT="$(mktemp -d "${TMPDIR:-/tmp/}rust-knn-parity.XXXXXX")"
mkdir "$PARITY_ROOT/reference"
git archive 09d1243 pipeline experiments | tar -x -C "$PARITY_ROOT/reference"
printf '%s\n' 09d1243518883cc77bd7481da8a5f5415feee4c8 > "$PARITY_ROOT/reference/REVISION"
python3 -m experiments.rust_knn_parity export "$PARITY_ROOT/fixtures" --reference-tree "$PARITY_ROOT/reference" --cases bitmap_knn_oracle
cargo run --release --manifest-path rust/flow_index/Cargo.toml --bin flow-index -- parity "$PARITY_ROOT/fixtures"
```

Direct and simulated wire trial records are retained in
`results/rust_eval_{matched,wire}_20261126_a1/trials.json`; raw profiles and
individual worker measurements are retained alongside them. The trial JSON
and RSS CSV/summary/worker text files are committed; staged `.npy` files and
profile vote files remain local, Git-ignored artifacts. The certified
`verified.json` hash is `b028b41cac74757b758209392d71f3ff3886b532678e6aab224b8afe10f7c426`.
The full Python suite rerun passed 325 tests with 10 skips; the detector
suite passed 20/20. A future agent must add
separate phase-reset high-water marks on Linux, statistically characterize
profiling overhead, test bitmap wire serialization, and complete the full
P0–P2 matrix before claiming a hard memory frontier.

This experimental branch adds `BitmapKnnIndex`, a correctness-first ordinary
or color-deduplicated bitmap index for complete references with at most 15
bins per feature. It preserves the packed kNN missing-query, unseen-bin,
radius and tie-inclusive vote contract. Labels are row-aligned metadata used
only to build class masks, not distance features. Color equivalence uses the
existing exact word refinement and is local to each constructed index.

`histogram` returns materialized per-query, per-class distance counts, and
`retrieve_many` extracts multiple configurations from that histogram. It
reuses the existing carry-save counter; repeated color IDs are added once per
occurrence, preserving exact multiplicity. This is **not yet the optimized
weighted-color implementation**. Both arms allocate a full output histogram
for the requested query block; unlike the packed arm, they do not currently
stream summaries within the call. `persistent_bytes` counts logical owned
arrays including class masks, not capacity, allocator overhead, or RSS.

`Histogram::add` now checks all additions before mutation, so overflow is
reported without partially updating the destination. The test
`rust/flow_index/tests/bitmap_knn.rs` checks individual cells against an
independent scalar oracle on seeded small inputs, compares votes and cells to
the packed implementations at word boundaries, and merges independently
constructed uneven and empty physical shards.

The existing `native_bench` has preliminary direct-only
`bitmap-histogram` and `color-bitmap-histogram` arms, alongside packed
histogram and partition. Their benchmark outputs are checked against the same
staged unpacked oracle. For the kNN suite `persistent_bytes` now includes
packed labels as well as bitmap class masks; earlier campaign figures used a
separate packed label field and must not be silently mixed with these.
Bitmap simulated-shard timings are not supported and are skipped. The current
benchmark retains an internal sampler, and cannot measure current RSS on
macOS. The bitmap time-component fields are not separately instrumented.
The external profiler described above supplies sampled RSS separately; its
overhead still needs a controlled comparison.

Verification in this worktree:

```sh
cargo test --manifest-path rust/flow_index/Cargo.toml
cargo test --release --manifest-path rust/flow_index/Cargo.toml
python3 -m unittest discover -s tests
python3 drift_detection/test_drift_psi.py
```

Debug and release Cargo tests passed. The earlier run at `a9f5dd7` had
two memory-admission errors; on the later `753f385` run the full Python suite
passed 325 tests with 10 skips, without relaxing the guard. The detector
suite passed 20/20. The prior audit's Python oracle parity
checks applied to the existing packed and score paths. The new bitmap-arm
oracle and development workload results are reported above.

Remaining P0–P2 work: extend Python-oracle verification to randomized
physical shards and serialized bitmap histograms; characterize profiling
overhead and OS phase high-water marks; evaluate bounded histogram output and
color multiplicity only after correctness. The existing
`results` artifacts are Git-ignored and must not be overwritten. Final-test
data must not be accessed. Multiprocess execution and AWS integration are
explicitly deferred.

## Additions on `experiment/cesnet-tls22-worktree` (2026-11-28, uncommitted)

- `BitmapKnnIndex::histogram_kstop` and `retrieve_many_kstop` (k-aware extraction) were ported unchanged from `experiment/local-research-followups` `91f35cd`. The baseline `histogram` and `retrieve_many` are unchanged. Tests are in `rust/flow_index/tests/kstop.rs`, covering 3–120 features.
- `native_bench worker knn` accepts two new methods, `bitmap-histogram-kstop` (Ck) and `color-bitmap-histogram-kstop` (Dk). It also reports `kstop_levels`, `posting_groups` and heap-phase fields; these read `-1` without `--features profile-alloc`.
- Two new environment variables, `FLOW_BENCH_CLASSES` and `FLOW_BENCH_CELLS_OUT`:
  - `FLOW_BENCH_CLASSES` sets the vote classes. It defaults to 2, so the certified stages above behave as before.
  - `FLOW_BENCH_CELLS_OUT` writes the arm's class-by-distance cells after timing, for oracle checks.
- The weighted (Bw) arm was not ported.
- CESNET-TLS22 results: [M4-Q-RESULTS.md](../../experiments/cesnet-tls22/M4-Q-RESULTS.md).
