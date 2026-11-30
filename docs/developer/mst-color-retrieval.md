# MST-compressed color postings: local experiment

**Decision: do not adopt this prototype for latency-sensitive retrieval.** At 30,000 references it reduces persistent color-index array bytes by **56.9%**, but median query throughput is **7.7× lower**, construction is **22.3× slower**, and sampled whole-process peaks are higher than for the uncompressed color index. The experiment is an exact local storage/time study, not an optimization of PSI, adaptive detection or AWS.

## Feasibility and layout

The prior [color feasibility study](color-class-feasibility.md) deduplicated identical sorted posting lists. This experiment makes each unique color a node of a complete graph whose edge weight is the exact symmetric-difference cardinality between its postings. `experiments/mst_feasibility.py` computes distances using XOR of bitsets with byte-popcount, then a SciPy minimum spanning tree. It fixes color 0 as root; its posting IDs form the root vector. Each child stores its parent index and sorted uint32 row IDs to XOR-toggle relative to its parent. The estimate includes root and delta IDs, a uint32 delta-offset table, int32 parents, token-to-color map, feature offsets, row count, and any missing-value postings.

| Reference rows | Classes | Root IDs | Delta IDs | Existing color array bytes | Estimated MST array bytes | Reduction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 279 | 202 | 4,553 | 47,016 | 22,756 | 51.6% |
| 500 | 284 | 396 | 9,476 | 93,844 | 43,264 | 53.9% |
| 1,000 | 285 | 797 | 18,784 | 184,904 | 82,108 | 55.6% |
| 4,000 | 288 | 3,138 | 76,790 | 751,280 | 323,520 | 56.9% |
| 16,000 | 288 | 12,581 | 309,147 | 2,991,048 | 1,290,720 | 56.8% |
| 30,000 | 288 | 23,500 | 578,900 | 5,603,972 | 2,413,408 | 56.9% |

The nonempty list comparisons are exact, not digest-only. The root is fixed, not optimized for workload access or path depth. The estimate covers persistent arrays, not tree construction graph, bitsets, Python objects, retrieval scratch, serialization headers or process RSS.

## Implementation and exactness

`pipeline/mst_color_retrieval.py` builds the ordinary color layout, constructs the MST and converts it to XOR deltas, discarding the original full postings after construction. On every class visit it allocates/reuses **one boolean mask**, toggles delta IDs while following the parent chain, and materializes just that reconstructed posting; no reconstructed color-class cache persists. The query preserves color multiplicities and the existing common-valid-feature denominator, including sparse missing-reference postings. Peak construction still includes both the uncompressed intermediate and tree-building scratch. The root and delta arrays are uncompressed uint32; there is no bit-packed delta or MST cache optimization.

Before timing, `experiments/benchmark_mst_color.py verify` checked **exact four-way score equality**—packed brute force, conventional inverted, ordinary color and MST—on the same 128 evenly spaced archived queries at each of five sizes (250, 1,000, 4,000, 16,000, 30,000). The previously verified full retrieval workload contains 16,000 query appearances; this MST experiment uses only the fixed 128-query subset, so its timings are not the earlier 200-query-window timings. Synthetic unit tests also check reconstructed posting lists against their exact originals, missing reference/query values, unseen tokens, repeated color classes, denominators and empty references.

## Matched local benchmark

One host: Apple M2 MacBook Air, 8 cores, 16 GiB, macOS 15.8.3, Python 3.12.0, NumPy 1.26.4; all numerical-library threads set to one. Each method/size/trial ran in a fresh process, rotating method order, with three trials per cell; the run resumed after two admissions were refused when available memory dipped below the unchanged **4.50 GiB** guard. The 60 completed trials use the same code and workload; interruptions mean conditions were not perfectly matched in time. Data loading and verification are excluded from build time. Each process warms eight queries, then times 128 individual queries. Exact scores are checked again before its trial is saved.

Array bytes sum persistent NumPy buffers; `.npz` bytes include headers. RSS columns are whole-process samples observed **during** build/query, sampled every 10 ms—not memory uniquely attributable to the index. A dash means that a fast phase had no sample. Both include interpreter, data and scratch; the post-build process may retain allocator pages. `reconstruct ms/q` is separately instrumented over 32 queries and includes all per-color list reconstructions, not a separately controlled speedup experiment. Table numbers are medians across three trial-level metrics; p50/p95 are not pooled over trials.

| References | Method | Build ms | Array bytes | File bytes | Build RSS MiB | Query RSS MiB | p50 / p95 ms per query | Queries/s | Reconstruct ms/q |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 250 | Brute | .29 | 8,228 | 8,746 | 50.6 | — | .101 / .115 | 9,637 | — |
| 250 | Inverted | 1.43 | 58,504 | 59,548 | 50.9 | 51.6 | .289 / .315 | 3,411 | — |
| 250 | Color | 1.58 | 47,016 | 48,320 | 50.6 | 51.2 | .230 / .257 | 4,255 | — |
| 250 | MST | 32.24 | 22,756 | 24,304 | 56.1 | 56.6 | 3.299 / 4.653 | 298 | 2.808 |
| 1,000 | Brute | .63 | 32,228 | 32,746 | 50.6 | 52.8 | .116 / .134 | 8,394 | — |
| 1,000 | Inverted | 2.21 | 229,504 | 230,548 | 51.0 | 52.1 | .375 / .406 | 2,668 | — |
| 1,000 | Color | 2.45 | 184,904 | 186,208 | 51.0 | 52.0 | .297 / .328 | 3,314 | — |
| 1,000 | MST | 53.39 | 82,108 | 83,656 | 54.7 | 55.6 | 4.148 / 5.531 | 244 | 3.627 |
| 4,000 | Brute | 2.13 | 128,228 | 128,746 | 51.1 | 58.3 | .242 / .261 | 4,079 | — |
| 4,000 | Inverted | 5.51 | 913,504 | 914,548 | 51.1 | 53.9 | .690 / .791 | 1,460 | — |
| 4,000 | Color | 6.21 | 751,280 | 752,584 | 51.1 | 54.6 | .540 / .588 | 1,840 | — |
| 4,000 | MST | 130.64 | 323,520 | 325,068 | 57.5 | 58.3 | 5.816 / 7.560 | 172 | 5.067 |
| 16,000 | Brute | 8.60 | 512,228 | 512,746 | 52.4 | 80.0 | .887 / .935 | 1,120 | — |
| 16,000 | Inverted | 17.42 | 3,649,504 | 3,650,548 | 55.2 | 59.8 | 2.068 / 2.471 | 492 | — |
| 16,000 | Color | 19.78 | 2,991,048 | 2,992,352 | 55.2 | 64.2 | 1.551 / 1.758 | 645 | — |
| 16,000 | MST | 442.43 | 1,290,720 | 1,292,268 | 65.8 | 66.2 | 13.131 / 16.525 | 77 | 11.272 |
| 30,000 | Brute | 15.79 | 960,228 | 960,746 | 97.3 | 104.6 | 1.637 / 1.695 | 607 | — |
| 30,000 | Inverted | 32.02 | 6,841,504 | 6,842,548 | 59.1 | 70.7 | 3.713 / 4.412 | 278 | — |
| 30,000 | Color | 36.58 | 5,603,972 | 5,605,276 | 60.2 | 75.2 | 2.797 / 3.201 | 361 | — |
| 30,000 | MST | 815.36 | 2,413,408 | 2,414,956 | 78.0 | 81.2 | 21.546 / 26.624 | 47 | 18.394 |

At 30,000, saved MST `.npz` is **56.9% smaller than color** but still **2.51×** the packed brute artifact. Sampled build/query peaks are 78.0/81.2 MiB for MST vs 60.2/75.2 MiB for color; this experiment does **not** demonstrate lower actual process memory. MST visits on average **45.2 reconstructed lists and 764.8 tree nodes per query** in the 32-query instrumentation. Its median p50 latency is **7.7×** color's and its throughput is about **7.7× lower**. Packed brute wins throughput on this individual-query workload too. The earlier flow-retrieval report's higher throughput is for **200-query vectorized calls**, so do not compare its rates directly to this table.

## Reproduction

Use the [retrieval environment and staged input instructions](flow-retrieval-benchmark.md#reproduce-on-another-machine). The workload hash is `2f85c844d26aded451ca139aa51d6386b63e4114f04bb9e19012cf19d7b7b0fc`; no forest or original/raw dataset is loaded. Use unique destinations:

```sh
python3 -m unittest tests.test_flow_retrieval tests.test_mst_color_retrieval
python3 -m experiments.mst_feasibility --workload results/flow_retrieval_workload_extended_20261125 --output results/mst_feasibility_unique.json
python3 -m experiments.benchmark_mst_color verify results/flow_retrieval_workload_extended_20261125 results/mst_verified_unique.json
python3 -m experiments.benchmark_mst_color benchmark results/flow_retrieval_workload_extended_20261125 results/mst_verified_unique.json results/mst_benchmark_unique
```

`verify` must finish before `benchmark`; the driver enforces a 4.50 GiB availability check for every child. If interrupted, `resume` accepts an existing incomplete output directory, validates complete trial metadata/digests and refuses partial file pairs or overwritten results. Run `python3 -m experiments.benchmark_mst_color resume WORKLOAD CERTIFICATE OUTPUT`. Retain the original and recovery artifacts. Local ignored artifacts: feasibility SHA-256 `1ab33fe875aa3fcc8071c4dfc18765ac418b3ac3adf584dec0e1758ac79158e6`, verification `0cce281a5506b1ffbd2b6984b6b18dec453e6b73a3f66257123ce613c8296c76`, benchmark summary `a3f08fa49866aff68701cbb911890d2e4483c811cefa84c0e53e0107f79105a5`.

## Limits

The query subset is small, single-threaded and sample-specific; repeated flows are not independent applications. Filesystem warmth, no CPU affinity, phase sampling granularity and interrupted runs limit timing comparisons. No MPI/Spark, network, AWS, complete original Mantis framework, novelty-policy integration or later ML improvement is measured. Other root/encoding/cache strategies are untested and could change the space/time trade-off; do not infer they outperform this fixed prototype.
