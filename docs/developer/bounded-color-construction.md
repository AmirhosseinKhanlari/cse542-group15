# Bounded inverted and color-class construction

**Status:** implemented, covered by focused correctness tests and measured with the completed `index-*` benchmark campaign on 2026-11-26. All 204 index trials finished with exact-score certificates and none exceeded the 4.50 GiB admission guard or the 512 MiB watchdog. The existing `main`, `chunks`, `batch`, `scale` and `diagnose` plans and their recorded results are unchanged; the new measurements are a separate campaign and should not be pooled with those earlier tables.

The current color index is the repository's Mantis-inspired exact posting-list grouping: `InvertedIndex(..., colors=True)`. This work adds bounded construction for that layout and for the conventional `InvertedIndex` layout. Exact persistent bitmap indexes are now documented separately in [bitmap flow indexes](bitmap-indexing.md); this guide's CSR layouts and completed campaign remain unchanged. The separate MST-compression prototype is not implemented.

## Implemented interfaces

- `pipeline/bounded_indexing.py`: `BoundedInvertedIndex(InvertedIndex)` builds either conventional CSR postings (`colors=False`) or color-class postings (`colors=True`). Construction is chunked by `build_chunk`; color construction selects `strategy='word'` (default) or `strategy='direct'`.
- `pipeline/partition_refinement.py`: exact color-partition summaries:
  - `refine_partition_direct(reference, feature_offsets)`
  - `refine_partition_word(reference, feature_offsets, word_bits=64)`
  - `canonical_summary(token_class, token_count)`
  - `summarize_partition(reference, feature_offsets, strategy)`
  - `merge_summaries(left, right)`
- `BoundedInvertedIndex.arrays()` and `score()` are inherited from `InvertedIndex`, so the query path, missing-value denominator and work counters are unchanged.
- `BoundedInvertedIndex.scratch_bytes()` returns a conservative construction-scratch estimate, not a measured peak.

## Exactness contract

The bounded constructor must reproduce the original `InvertedIndex` contract exactly:

- The same `arrays()` keys, dtypes and values, including `token_to_color` for colors and the optional `missing`/`missing_offsets` arrays.
- The same posting order: ascending reference rows within each posting list.
- The same canonical color IDs: the first nonempty token in vocabulary order gets color 0, the next new color gets 1, and empty tokens keep `uint32` max. Repeated identical posting lists share one color.
- Byte-identical scores, including NaN positions and missing-value denominators.
- The same `Work` traversal/entry counters when a `Work` object is passed to `score()`.
- No dependency on the reference row count in construction scratch. Persistent postings necessarily grow with the number of present cells and missing cells.

Vocabulary offsets and each CSR offset array must fit in `uint32`. The combined present-plus-missing posting count is checked before allocation; otherwise a present array could be allocated before the later missing array reveals an overflow. The conventional, color and missing arrays use the same little-endian `uint32` postings as the original layout.

## Conventional bounded CSR

The conventional path performs:

1. A chunked validation/count pass over the reference.
2. A chunked fill pass in vocabulary order, using `np.flatnonzero` per `(feature, bin)` and a cursor into the final posting array.
3. A chunked missing-cell pass into the separate missing CSR.

Only the final postings and offset arrays persist. The largest temporary is bounded by `build_chunk` plus the width of one feature's bin domain; it does not grow with the reference or query batch. This is bounded construction scratch, not a constant-memory final index: postings, missing rows and vocabulary metadata still scale with the workload.

## Color construction

### Direct refinement

`refine_partition_direct` processes one reference row at a time. It keeps token-to-class IDs, class sizes, token occurrence counts, present counts per class, a touched-class list and a split map in preallocated arrays. Each row uses separate passes:

1. Collect the present tokens for the row.
2. Count their occurrences and find touched classes.
3. Split each touched class whose present subset is smaller than the class.
4. Reassign present tokens that belong to a split group.
5. Reset the touched-class counters and split map.

It does **not** sort rows, use linked lists, apply smaller-half rules or use probabilistic hashing. The work is linear in the reference's present cells plus the vocabulary and the number of class splits. Scratch is bounded by the vocabulary and feature count, not by the reference row count. The final postings are still proportional to the number of present cells.

### Word-parallel refinement

`refine_partition_word` processes up to `word_bits` rows at a time (default 64). For each token it builds a `uint64` membership mask for the block, computes the occurrence count with a popcount, and refines exact `(previous_class_id, membership_mask)` pairs. Tokens with the same previous class but different masks split into new classes; the zero-mask group keeps the old class when one exists.

The implementation uses vectorized sorting and exact pair grouping. It is an engineering adaptation of classical partition refinement / color refinement for this fixed equality workload, not a new theoretical algorithm. For `B = word_bits` and `V` vocabulary tokens, the actual time includes one mask-building pass over the block plus `O(V log V)` sorting per block; the number of blocks is `ceil(R / B)`. The sort and masks are vocabulary-bounded, while postings and missing arrays still scale with the workload. `word_bits` is validated to be between 1 and 64; tests exercise small, non-power-of-two and full-width values.

### Canonicalization

Both strategies end with `canonical_summary`. It ignores zero-count tokens, assigns IDs by first nonempty token order and writes `uint32` max for empty tokens. This is required for exact `arrays()` and score parity with `InvertedIndex`.

## Distributed partition merging

`merge_summaries` combines summaries produced from disjoint reference shards. It forms the exact pair of each token's local class in the left and right summaries, maps each distinct pair to a canonical class ID in first-token order, and adds the occurrence counts elementwise. Count overflow is rejected.

The merge uses `O(V)` auxiliary state and does not revisit reference rows. It is a construction-side merge for sharded summaries; it is **not** a distributed query engine, Spark job or AWS integration. The benchmark harness does not yet execute distributed shards, and no distributed performance claim follows from the local merge tests.

## Complexity and memory summary

Let `R` be reference rows, `F` features, `V` vocabulary tokens, `P` present postings, `M` missing postings and `B` the build/word block size.

| Path | Time | Construction scratch | Persistent index |
| --- | --- | --- | --- |
| Conventional bounded CSR | `O(RF + P + V)` plus chunk scans | `O(B + max feature width)` | `O(V + P + M + F)` |
| Direct color refinement | `O(RF + P + V + splits)` | `O(V + F)` | `O(V + P + M + F)` |
| Word color refinement | mask passes plus `O((R/B) · V log V)` sorting | `O(V)` masks/order plus block temporaries | `O(V + P + M + F)` |
| Summary merge | `O(V)` per merge | `O(V)` | same summary size |

The final index is not constant-memory; only construction temporaries are bounded by the chunk/vocabulary settings. `scratch_bytes()` is an estimate for the construction path and should not be treated as an independently measured peak.

## Verification

Focused tests are in `tests/test_partition_refinement.py`, `tests/test_bounded_inverted.py` and `tests/test_brute_memory_benchmark.py` (17 tests). The retrieval parity tests in `tests/test_flow_retrieval.py` and `tests/test_flow_retrieval_bounded.py` bring the focused run to 27 tests. They cover:

- direct and word parity with the original color IDs and counts;
- duplicate posting lists, missing cells, empty references, empty tokens and unseen tokens;
- chunk boundaries and `word_bits` values 1, 7, 63 and 64;
- exact `arrays()` and score bytes for conventional and color bounded indexes;
- the combined posting-overflow check;
- distributed merge associativity, count addition, empty shards and occurrence overflow;
- benchmark plan arm coverage and bounded-index arm parity.

On 2026-11-26 the focused checks passed (27 tests), the full regression passed (318 tests, 7 skipped) and the drift detector passed 20/20. The first full-suite attempt hit two environmental admission-guard errors with 4.02 GiB free against the 4.50 GiB requirement; the rerun passed without code changes. The memory-scratch regression also passes after the word-mask fix and a `try/finally` around the tracing test; no baseline assertion was weakened.

Run the focused checks with the pinned retrieval environment:

```sh
python3 -m unittest tests.test_flow_retrieval tests.test_flow_retrieval_bounded tests.test_partition_refinement tests.test_bounded_inverted tests.test_brute_memory_benchmark
```

The broader regression commands remain:

```sh
python3 -m unittest discover -s tests
python3 drift_detection/test_drift_psi.py
```

## Index benchmark plans and campaign

The original `index-*` plans in `experiments/brute_memory_benchmark.py` preserve seven arms:

- `brute`, `bounded`, `inverted`, `color`;
- `bounded-inverted`;
- `bounded-color-word`;
- `bounded-color-direct`.

Separate `bitmap-*` plans add `bitmap` and `bitmap-color` as arms eight and nine; see the [bitmap guide](bitmap-indexing.md) for the exact representation and results.

The original five plans are unchanged for comparability. The new plans are:

- `index-light`: all seven arms at 4,000 and 16,000 references.
- `index-main`: all seven arms at the existing six `SIZES`; 126 trials over three repeats.
- `index-diagnose`: all seven arms at 4,000, 16,000 and 30,000 references with `--trace` and `--trim`; 42 trials.
- `index-chunks`: 30,000 references with `inverted`/`color` baselines and bounded variants at `build_chunk` 512, 4,096 and 32,768; 22 trials over two repeats.

Each trial ran in a fresh process with the existing 4.50 GiB admission guard, 512 MiB watchdog, verified workload certificate, score check and output-directory refusal. The four plans were run sequentially on the verified Mac workload. All 204 trials completed with `scores_equal_certificate=True`; no trial was over budget.

### Host and methodology

Apple M2 MacBook Air (Mac14,2), 8 physical/logical CPU cores, 16 GiB unified memory, macOS 15.8.3 (24H241), Python 3.12.0, NumPy 1.26.4 and psutil 7.2.2, with all numeric-library thread limits set to one. The workload SHA-256 is `2f85c844d26aded451ca139aa51d6386b63e4114f04bb9e19012cf19d7b7b0fc`; exactness was checked against the saved per-size score certificate. Build allocation is the `tracemalloc` peak from `index-diagnose`; the other columns are medians from `index-main`. `tracemalloc` reports NumPy buffer allocations but not all process memory.

macOS does not expose the Linux per-phase RSS high-water reset, so sampled query peak is whole-process RSS sampled every 5 ms. It includes the interpreter, imported libraries, workload arrays, allocator retention and query scratch. These are not clean index-only measurements.

### Main comparison at 30,000 references

Medians over three isolated `index-main` trials per arm. The bounded conventional arm uses the default `query_block=32`, `ref_chunk=2048`, `build_chunk=4096`; bounded index arms use `build_chunk=4096`.

| Arm | Build ms | Build allocation MiB | Resident arrays | RSS before query MiB | Sampled query peak MiB | Throughput q/s | 1-row p50/p95 ms | 200-row p50/p95 ms | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Brute | 10.01 | 43.32 | 960,228 B | 92.69 | 101.95 | 2,358 | .946/.989 | 84.724/85.886 | yes |
| Bounded | 8.03 | 6.89 | 960,228 B | 50.86 | 52.59 | 2,278 | .820/.875 | 87.591/88.862 | yes |
| Inverted | 18.93 | 14.73 | 6,841,504 B | 59.62 | 61.44 | 480 | 2.098/2.525 | 415.916/427.028 | yes |
| Bounded inverted | 40.00 | 6.61 | 6,841,504 B | 50.20 | 52.33 | 484 | 2.097/2.516 | 412.894/422.008 | yes |
| Color | 21.74 | 17.73 | 5,603,972 B | 60.75 | 62.62 | 628 | 1.605/1.873 | 317.303/324.489 | yes |
| Bounded color word | 469.96 | 5.45 | 5,603,972 B | 49.73 | 51.56 | 640 | 1.558/1.803 | 311.943/317.755 | yes |
| Bounded color direct | 4,105.95 | 5.44 | 5,603,972 B | 48.94 | 51.12 | 639 | 1.560/1.815 | 312.428/318.017 | yes |

The persistent arrays are byte-for-byte the same size as the corresponding original layout: bounded brute matches brute, bounded inverted matches inverted, and both bounded color strategies match color. The bounded constructors change build scratch and retained build state, not the final index representation.

### Trade-offs versus original implementations

Positive improvement means lower resource use or higher throughput. Build-time improvement is positive when the bounded build is faster, so the negative values for the bounded postings layouts mean they are slower. Throughput and latency changes are small and are consistent with the inherited query path and run-to-run noise, not a controlled query optimization.

| Comparison | Build time | Build allocation | RSS before query | Query peak | Throughput | 1-row p50 | 200-row p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bounded vs brute | +19.8% | +84.1% | +45.1% | +48.4% | -3.4% | +13.4% | -3.4% |
| Bounded inverted vs inverted | -111.3% | +55.1% | +15.8% | +14.8% | +1.0% | +0.1% | +0.7% |
| Bounded color word vs color | -2,061.6% | +69.3% | +18.1% | +17.7% | +2.0% | +2.9% | +1.7% |
| Bounded color direct vs color | -18,785.6% | +69.3% | +19.4% | +18.4% | +1.7% | +2.8% | +1.5% |

At 30,000 references, bounded color word is 21.6x slower to build than color (469.96 ms vs 21.74 ms), direct is 188.9x slower (4,105.95 ms), and bounded inverted is 2.11x slower (40.00 ms vs 18.93 ms). Bounded brute is 19.8% faster to build (8.03 ms vs 10.01 ms). Bounded brute's throughput deficit was larger at smaller references in this campaign: -41.4% at 4,000 and -9.8% at 16,000, narrowing to -3.4% at 30,000.

### Build-allocation scaling

`tracemalloc` peak during build, MiB, from `index-diagnose`. The final live allocations are not reduced: at 30,000 references the live-after-build values are 0.92 MiB for brute/bounded, 6.53 MiB for inverted/bounded inverted, and 5.35/5.36 MiB for color/bounded color.

| References | Brute | Bounded | Inverted | Bounded inverted | Color | Bounded color word | Bounded color direct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 5.83 | 5.96 | 2.01 | 0.96 | 2.43 | 0.82 | 0.81 |
| 16,000 | 23.14 | 6.46 | 7.88 | 3.57 | 9.49 | 2.96 | 2.94 |
| 30,000 | 43.32 | 6.89 | 14.73 | 6.61 | 17.73 | 5.45 | 5.44 |

Bounded brute stays near 6–7 MiB while the original brute grows from 5.83 to 43.32 MiB. Bounded color's build peak is almost the final index size, whereas original color peaks at 17.73 MiB for a 5.35 MiB final index. Bounded inverted peaks at 6.61 MiB versus 14.73 MiB for original inverted, with the same 6.53 MiB live after build. Bounded color word and direct have nearly identical allocation; word is preferred because it is much faster.

### Chunk-size trade-offs

Medians over two repeats at 30,000 references from `index-chunks`. Persistent arrays are unchanged across chunks: 6,841,504 B for inverted variants and 5,603,972 B for color variants.

| Arm / build chunk | Build ms | RSS before query MiB | Sampled query peak MiB | Throughput q/s | 1-row p50 ms | 200-row p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Inverted baseline | 19.94 | 57.71 | 59.61 | 474 | 2.144 | 419.356 |
| Color baseline | 21.62 | 60.12 | 62.20 | 615 | 1.628 | 324.214 |
| Bounded inverted / 512 | 95.71 | 49.73 | 52.03 | 486 | 2.082 | 410.891 |
| Bounded inverted / 4,096 | 39.82 | 50.24 | 52.34 | 478 | 2.086 | 412.615 |
| Bounded inverted / 32,768 | 29.97 | 52.03 | 53.99 | 480 | 2.118 | 415.964 |
| Bounded color word / 512 | 512.16 | 49.01 | 51.00 | 642 | 1.552 | 311.339 |
| Bounded color word / 4,096 | 467.19 | 49.29 | 50.52 | 643 | 1.550 | 310.669 |
| Bounded color word / 32,768 | 460.77 | 51.73 | 53.40 | 629 | 1.603 | 317.608 |
| Bounded color direct / 512 | 4,188.28 | 48.66 | 50.99 | 641 | 1.552 | 311.273 |
| Bounded color direct / 4,096 | 4,163.64 | 49.18 | 51.30 | 639 | 1.551 | 311.385 |
| Bounded color direct / 32,768 | 4,128.31 | 50.77 | 52.65 | 643 | 1.545 | 310.775 |

Larger `build_chunk` trades build time against retained RSS. Bounded inverted at 32,768 builds in 30.0 ms versus 39.8 ms at 4,096 and 95.7 ms at 512, but RSS before query rises from 49.7 MiB (512) or 50.2 MiB (4,096) to 52.0 MiB. Bounded color word at 4,096 is the best balance (467 ms, 49.3 MiB RSS before query, 50.5 MiB sampled query peak); 32,768 is only 1.4% faster but 2.4 MiB higher before query and 2.9 MiB higher at the query peak. Direct is insensitive to `build_chunk` (about 4.13–4.19 s) because its refinement loop is row-wise; 4,096 is a reasonable balance. Query metrics are effectively unchanged, as expected.

### Interpretation

Bounded color and inverted construction reduces build-time allocations and process RSS, not persistent index size. At 30,000 references, bounded color word/direct reduce build allocation by 69.3% and sampled query peak by 17.7/18.4% versus color, but cost 21.6x/188.9x in build time and keep the same 5.60 MB persistent arrays. Bounded inverted costs 2.11x in build time, reduces build allocation by 55.1% and query peak by 14.8%, and keeps 6.84 MB. Bounded brute reduces build allocation by 84.1% and query peak by 48.4%, builds 19.8% faster, and keeps the smallest 0.96 MB index.

Query throughput is essentially layout-equivalent: bounded color (639–640 q/s) is within noise of color (628 q/s), and bounded inverted (484 q/s) is within noise of inverted (480 q/s). Both remain far below bounded brute (2,278 q/s). Bounded color's sampled query peak (51.1–51.6 MiB) is slightly below bounded brute's 52.6 MiB, but its persistent arrays are 5.60 MB versus 0.96 MB and throughput is about 3.6x lower.

The original brute query peak (102.0 MiB) largely reflects retained build allocations: the `index-diagnose` trim run lowers its RSS after build from 92.7 to 50.4 MiB, while bounded stays at 50.9 MiB. Without trim the bounded peak is much lower; with trim, no bounded-brute memory advantage over the original brute build state is established. For this exact-score workload, bounded brute remains the best default. Bounded color word is the only plausible bounded color constructor when build latency can be traded for lower allocation; direct is a correctness/reference path, not a production choice. Bounded inverted is an intermediate trade-off.

### Reproduction and raw outputs

The campaign used the pinned retrieval environment, thread limits and these commands; rerun into fresh output directories:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
python3 -m experiments.brute_memory_benchmark run results/flow_retrieval_workload_extended_20261125 results/index_opt_light_YYYYMMDD --plan index-light --repeats 1
python3 -m experiments.brute_memory_benchmark run results/flow_retrieval_workload_extended_20261125 results/index_opt_main_YYYYMMDD --plan index-main --repeats 3
python3 -m experiments.brute_memory_benchmark run results/flow_retrieval_workload_extended_20261125 results/index_opt_diagnose_YYYYMMDD --plan index-diagnose --repeats 1
python3 -m experiments.brute_memory_benchmark run results/flow_retrieval_workload_extended_20261125 results/index_opt_chunks_YYYYMMDD --plan index-chunks --repeats 2
```

The completed local outputs are `results/index_opt_light_20261126/`, `results/index_opt_diagnose_20261126/`, `results/index_opt_main_20261126/` and `results/index_opt_chunks_20261126/`; each contains per-trial JSON plus `summary.json` and `summary.md`. The `results/` directory is Git-ignored, so these are retained local artifacts, not committed files. `run` refuses an existing output directory; use a new name when rerunning.

## Scope and open work

- The color index remains the current Mantis-inspired baseline. MST/delta compression is separate and has no implementation in this change.
- Query accumulator reuse and full-batch accumulation are unchanged; there is no profiling evidence yet for changing them.
- Persistent bitmap indexing is implemented separately; see [bitmap flow indexes](bitmap-indexing.md) for its bounded construction, exact query semantics, small archived-workload feasibility results and remaining evaluation needs.
- Larger independent reference subsets, class-mix sensitivity and cross-host scaling are untested.
- The distributed merge is tested only as a local exact operation. It is not evidence of AWS, Spark or multi-worker integration.
- A Rust port of all seven arms and both refinement strategies is in `rust/flow_index/` ([Rust port and native evaluation](rust-port.md)). The measurements above remain Python-only; native results are reported separately.
