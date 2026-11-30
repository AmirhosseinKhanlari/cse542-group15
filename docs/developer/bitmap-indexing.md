# Exact bitmap flow indexes

**Status:** the original bitmap indexes remain available. An experimental optimized scorer uses bounded scratch, weighted color contributions and a bit-sliced maximum for complete references; missing references use the original exact path. See the experimental section below for scope and measurements.

## Final findings and decision

**Decision:** retain all existing implementations and benchmark arms. Keep the
original bitmap implementations as baselines and the optimized versions as
experimental alternatives. Do not change the default retrieval backend or add
further optimizations as part of this experiment. The immediate priority is
distributed evaluation, followed by final pipeline integration. These local
results do not establish distributed retrieval performance.

The following are **measured local findings**, not general guarantees. The
4k/16k full-query `bitmap-light` run used one repeat; the optimized comparison
at 4k/16k/30k used three repeats on a 2,000-query prefix and a separately
computed brute-force prefix oracle. See the tables below for host, certificates,
sampling and other methodological limitations.

- **Persistent storage:** at 16k references, ordinary bitmap arrays used
  623,956 B versus 3,649,504 B for inverted CSR, and color bitmap arrays used
  577,956 B versus 2,991,048 B for color CSR: reductions of 82.9% and 80.7%.
  Bitmap storage substantially reduced CSR storage on this workload, but
  bounded packed brute used only 512,228 B. At 30k, the repeated comparison
  measured 1,168,828 B ordinary bitmap, 1,082,532 B color bitmap and 960,228 B
  bounded brute. The earlier, separate 30k CSR campaign measured 6,841,504 B
  inverted and 5,603,972 B color; comparing these separately run layouts gives
  about 82.9% and 80.7% less bitmap storage, respectively.
- **Deduplication:** at 4k, 16k and 30k, 311 nonempty token postings produced
  288 unique color classes, only 23 fewer bitmap rows. At 30k, color
  deduplication saved 86,296 B, or about 7.4%, compared with ordinary bitmap.
  The additional saving is limited by this dataset's measured redundancy and
  should not be assumed for other vocabularies or populations.
- **Query performance:** at 30k, median throughput was 746 q/s for original
  color bitmap and 1,053 q/s for optimized color bitmap, an improvement of
  about 41%; bounded packed brute still reached 1,323 q/s. Optimized color
  reached 36.5%, 88.6% and 79.6% of bounded-brute throughput at 4k, 16k and
  30k: the gap did not keep narrowing at 30k. The 30k optimized query's median
  single-query latency was lower, 0.931 ms versus 1.426 ms, despite lower
  200-row-call throughput. The combined optimization has not been ablated.
- **Construction:** at 30k, the median optimized color bitmap build took
  800.06 ms, ordinary optimized bitmap 66.83 ms and bounded brute 13.55 ms.
  Partition refinement dominates the color construction trade-off. Separate
  traced runs measure build-allocation peaks; they are not build-time or RSS
  measurements.
- **Sampled RSS:** at 30k, median sampled whole-process query-phase RSS was
  45.8 MiB for optimized color bitmap, 48.5 MiB for original color bitmap and
  52.5 MiB for bounded brute. These samples include the interpreter, loaded
  workload and allocator state; they are not index-only memory or exact
  macOS phase peaks. `tracemalloc` peaks and persistent array bytes measure
  different things and cannot be substituted for RSS.

The bitmap/CSR density crossover and the earlier 30k bitmap byte calculation
below are **theoretical estimates**, not measured allocation or process RSS.
The subsequent 30k experiment measured the actual 311 nonempty tokens,
288 colors and 1,168,828 B ordinary bitmap layout, agreeing with that
estimate for this workload. The 30k color layout was measured at 1,082,532 B
and did not beat bounded brute's persistent storage.

## Interfaces and representation

`pipeline/bitmap_indexing.py` implements:

- `BitmapIndex`: an ordinary inverted index, with one packed `uint64` row bitmap for every nonempty `(feature, bin)` token.
- `ColorBitmapIndex`: one bitmap for every exact posting-list equivalence class. It calls the existing `summarize_partition` implementation from `pipeline/partition_refinement.py`, stores its canonical `token_to_color` mapping, and uses repeated counter increments to preserve each query's color multiplicity.

Both constructors accept `build_chunk` (default 4,096) and `query_word_chunk` (default 256 bitmap words). The color constructor also accepts the existing `strategy='word'|'direct'` refinement choice. The benchmark uses `word` by default.

For row `r`, the bitmap word is `r // 64` and bit `r % 64`. Construction first validates/counts in chunks, allocates the final bitmap arrays, then scatters set bits directly from reference chunks. It does not construct a CSR index first and does not materialize a vocabulary-by-row Boolean matrix. Color refinement returns only token classes/counts; one bitmap per class is then filled directly from reference chunks.

The returned `arrays()` includes the bitmap data and persistent NumPy metadata: row count, feature offsets, bin counts, token-to-bitmap or token-to-color mapping, and mappings/bitmaps for nonempty missing-feature lists. Benchmark `persistent_index_bytes` sums all of these arrays. Python object headers and allocator overhead are not included; process RSS is reported separately.

## Exact query semantics

For each query, the scorer:

1. Counts all non-missing query features in the denominator, including valid but out-of-vocabulary values.
2. Adds the bitmap of each known token to a bit-sliced integer counter. Repeated query tokens that map to one color class add that same bitmap repeatedly, exactly implementing the color weight.
3. Adds the bitmaps for missing reference values at the query's valid feature positions to a second bit-sliced counter.
4. Uses `valid_query_features - missing_count[row]` as the per-reference denominator and returns the maximum numerator/denominator over rows with a positive denominator.

A query with no valid features, an empty reference, or no reference with a shared valid feature returns `NaN`, matching `BruteForce`. Unknown tokens add no matches but retain the existing denominator behavior. Bitmap arrays start at zero and only in-range reference rows are set. Scoring clips the decoded final word to `row_count`, so padding positions cannot affect results. `score(queries, work=...)` also preserves the existing `Work` traversal/entry counters; color-class counters count a shared class once, while the score counter still applies its query multiplicity.

The bit-sliced counter has `ceil(log2(F+1))` planes for `F` features. Adding a token bitmap is a ripple-carry sequence of word-parallel `AND`/`XOR` operations. Query processing works a single query at a time and a configurable number of bitmap words at a time. It decodes the counter planes in that bounded word chunk to calculate exact per-row ratios; it is not approximate retrieval.

## Complexity and storage

Let `R` be reference rows, `F` features, `V` possible tokens, `N` nonempty tokens, `C` unique nonempty color classes, `M` features with at least one missing row, `W = ceil(R/64)`, `P = ceil(log2(F+1))`, `B` the construction row chunk and `Q` the query word chunk.

| Operation | Ordinary bitmap | Color bitmap |
| --- | --- | --- |
| Construction time | `O(RF + V + N·W)` including counting and chunked scatter | Existing exact partition-refinement cost, plus `O(RF + C·W)` chunked scatter |
| Construction scratch | Bounded by chunk validation/missing masks (`O(BF)`) plus per-column scatter; the reported estimate is conservative, not a measured peak | Same, plus the existing vocabulary-bounded partition-refinement scratch |
| Persistent bitmap data | `8NW` bytes | `8CW` bytes |
| Persistent mapping/metadata | `O(V + F)` | `O(V + F)` including token-to-color mapping |
| Query work per query | `O(FPW)` word operations plus exact decode/reduction | Same, with repeated class increments for token multiplicity |
| Query scratch | `O(PQ)` counter words plus `O(64PQ)` decoded temporary bytes | Same |

Nonempty missing-feature masks add `8MW` bytes and their metadata. The final partial word uses the same fixed storage as a full word; the zeroed padding is never scored. Persistent storage still grows linearly with reference size and token/class count. `construction_scratch_bytes()` and `query_scratch_bytes()` are estimates; `tracemalloc` and sampled process RSS are separate measurements.

A rough storage crossover for an individual posting is at density `1/32`: a bitmap uses `R/8` bytes, while uint32 CSR row IDs use about `4pR` bytes for posting density `p`, before offsets and mapping metadata. Thus bitmap storage benefits from denser postings and larger references, but fixed per-token word arrays can lose badly for sparse or very small workloads. Color deduplication reduces bitmap count from `N` to `C`; it does not eliminate the `O(V)` token mapping.

## Verification

Focused tests are in `tests/test_bitmap_indexing.py` and benchmark integration checks in `tests/test_brute_memory_benchmark.py`. They compare scores with the packed brute-force oracle across:

- 0, 1, 63, 64, 65, 127, 128 and 129 reference rows, including partial final words;
- missing reference/query values, unseen values, all-missing queries and empty inputs;
- duplicate posting lists, repeated color classes and weighted class contributions;
- randomized and adversarial references, and different construction/query chunk sizes.

The existing seven benchmark arms remain unchanged in the `index-*` plans. New `bitmap-*` plans add `bitmap` and `bitmap-color` as arms eight and nine. For full archived query batches, trials compare their score digest with the saved `verified.json` certificate. The 128-query smoke plan instead checks its prefix exactly against `BruteForce` because the archive stores a full-batch digest, not a prefix digest; it still verifies the archived input hash and does not change the certificate.

## Feasibility measurements

The archived workload was read-only from `/Users/kalvinliang/projects/cse542/cse542-group15/results/flow_retrieval_workload_extended_20261125/` (also exposed by a symlink in the neighboring index-optimization project). Its `workload.npz` SHA-256 is `2f85c844d26aded451ca139aa51d6386b63e4114f04bb9e19012cf19d7b7b0fc`; `verified.json` SHA-256 is `b028b41cac74757b758209392d71f3ff3886b532678e6aab224b8afe10f7c426`. The benchmark outputs were written outside the repository under `/private/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/`; no shared artifact was changed.

Host/environment: Apple M2 MacBook Air, macOS 15.8.3, Python 3.12.0, NumPy 1.26.4 and psutil 7.2.2. All five numerical thread limits were one. Each arm ran in an isolated child process with the existing 4.50 GiB admission guard and 512 MiB watchdog. One repeat, 250 reference rows, 128 archived query appearances, 32-row timing calls, `build_chunk=4096`, `query_word_chunk=256`. Scores matched the brute-force prefix oracle for all nine arms. The process samples below include runtime, workload and allocator state; they are not index-only RSS.

| 250-row arm | Persistent bytes (all NumPy metadata included) | Build ms | Query/s | Single-query p50 ms | Sampled RSS before/query MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Packed brute | 8,228 | 0.24 | 110,135 | 0.107 | 41.5 / sampling missed |
| Inverted CSR | 58,504 | 1.47 | 3,431 | 0.290 | 41.2 / 41.4 |
| Color CSR | 47,016 | 1.52 | 4,264 | 0.234 | 41.5 / 42.0 |
| Ordinary bitmap | 11,876 | 1.93 | 1,829 | 0.563 | 41.4 / 41.5 |
| Color bitmap | 10,884 | 14.82 | 1,844 | 0.480 | 42.8 / 42.9 |

The 250-row archive had 316 possible tokens, 310 nonempty token postings and 279 unique color classes (31 exact duplicate postings). Bitmap posting densities were 0.1839 ordinary and 0.1591 after color deduplication. At this size, ordinary bitmap used **79.7% less** persistent storage than CSR inverted; color bitmap used **76.8% less** than color CSR and **8.4% less** than ordinary bitmap. Both bitmap layouts still used more than packed brute force: +44.3% ordinary and +32.3% color. Ordinary bitmap construction was 1.31× the inverted build time; color bitmap was 9.75× the color-CSR build time in this single run. Query throughput was about 60× below packed brute force and below the corresponding CSR indexes. Build timings are especially noisy for the short 250-row single-repeat measurement. This is a negative query-speed result for the current NumPy implementation, not evidence that bitmaps intrinsically cannot be faster.

The separate `bitmap-smoke-trace` run measured a `tracemalloc` build peak of about 0.2 MiB for each bitmap index at 250 rows. The conservative construction scratch estimate is 71,912 bytes with the effective 250-row chunk; query scratch estimate is 10,080 bytes. Traced query increment rounded to 0.0 MiB at one decimal place. These short single-repeat measurements do not establish full-size allocation or RSS behavior; macOS sampled RSS is particularly coarse for these brief queries.

### Historical 30,000-row theoretical comparison

The archived workload has 316 possible tokens; prior measurements report 311 nonempty postings at 16,000 rows, while the 30,000-row CSR and packed-brute layouts use 6,841,504 B and 960,228 B. Assuming 311 nonempty tokens also at 30,000 rows, with `W=ceil(30000/64)=469`, no missing reference values, and all bitmap metadata arrays counted, ordinary bitmap storage is estimated as:

- Posting bitmaps: `311 × 469 × 8 = 1,166,872 B`.
- Token/feature/count/row metadata: 1,956 B.
- Total: **1,168,828 B** (theoretical), about **82.9% below CSR inverted** but **21.7% above packed brute**.

This was a storage estimate, not a measured allocation or RSS result. It excludes Python object/allocator overhead and assumes 311 nonempty tokens and no missing reference cells. Each feature with missing rows adds one more 3,752-byte missing bitmap at this size. For color bitmap to beat 960,228 B under the same no-missing assumption, its class count must be at most **255** (`C × 3,752 B + 1,956 B <= 960,228 B`). The later 30k experiment measured 288 classes, confirming that color bitmap did not beat packed brute on this workload.

## Historical smoke interpretation and limitations

- Bitmap storage substantially compresses CSR postings at the measured 250-row point, but packed brute remains smaller and dramatically faster.
- The original exact bit-sliced query path loops over query rows and performs several NumPy operations per token and word chunk. Its Python/NumPy dispatch overhead dominates the small smoke case. Subsequent results at larger references are reported below.
- Color bitmap construction inherits the cost of exact partition refinement. The 250-row build trails color CSR; the later 30k measurement is reported below.
- The default query-word chunk and build chunk are configurable and bounded, but `score()` handles one query at a time. A batched bit-sliced kernel, fused native popcount/counter implementation, and query-density sensitivity are open optimizations; none should change exact semantics.
- The smoke run is one repeat, one reference size and a 128-query prefix. It is not a performance claim for the full 16,000-query workload or 30,000 references. Later 4k/16k/30k results are separate runs.

## Reproduction and prepared experiments

The full archive is Git-ignored and is not included in this repository. Use its existing read-only location or transfer it as described in the [retrieval benchmark guide](flow-retrieval-benchmark.md). Do not use final-test data. Commands below write fresh outputs in this branch's `results/` directory, preserve the saved workload/certificate, set all numeric thread limits to one, and inherit the 4.50 GiB admission check and 512 MiB watchdog. Use a new output directory each time.

```sh
source /var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
ROOT=/Users/kalvinliang/projects/cse542/cse542-group15/results/flow_retrieval_workload_extended_20261125

# Small exact smoke and allocation diagnosis (already run at 250 rows above).
/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3 -m experiments.brute_memory_benchmark run "$ROOT" results/bitmap_smoke_YYYYMMDD --plan bitmap-smoke --repeats 1
/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3 -m experiments.brute_memory_benchmark run "$ROOT" results/bitmap_smoke_trace_YYYYMMDD --plan bitmap-smoke-trace --repeats 1

# Full-query bitmap-light was subsequently run; the remaining larger campaigns were not.
/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3 -m experiments.brute_memory_benchmark run "$ROOT" results/bitmap_light_YYYYMMDD --plan bitmap-light --repeats 1
/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3 -m experiments.brute_memory_benchmark run "$ROOT" results/bitmap_main_YYYYMMDD --plan bitmap-main --repeats 3
/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3 -m experiments.brute_memory_benchmark run "$ROOT" results/bitmap_diagnose_YYYYMMDD --plan bitmap-diagnose --repeats 1
/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3 -m experiments.brute_memory_benchmark run "$ROOT" results/bitmap_chunks_YYYYMMDD --plan bitmap-chunks --repeats 1
```

These historical reproduction commands are retained for reference, not a
request to run more local campaigns. Prioritize distributed evaluation and
then pipeline integration under the current decision.

## Experimental optimized scorer

`pipeline/optimized_bitmap_indexing.py` adds `OptimizedBitmapIndex` and
`OptimizedColorBitmapIndex`, leaving the original indexes intact. The
constructors and persistent arrays are inherited. Complete-reference scoring
allocates per-call, chunk-bounded bit-plane, carry and candidate buffers.
Color tokens are grouped and their multiplicities added by binary-weight
increments. A most-significant-plane-first candidate-mask reduction finds the
maximum without decoding each row; unused bits of the final word are masked.
The fixed query denominator is used only when the reference has no missing
features. With reference missingness or `Work` instrumentation the scorer
falls back to the original exact implementation. Scratch is local to the call.

Weighted addition is `O(popcount(weight) * P * W)` per distinct class, with
`P=ceil(log2(F+1))`, and bit-sliced maximum takes `O(PW)` word operations per
query. Scratch for this path is `O(PQ)` words per call plus token metadata and
output, where `Q` is the configured word chunk. Query batching was investigated
but is not implemented: a batch multiplies the scratch footprint and requires
a separate exact carry kernel; no performance claim is made for it. The combined
prototype is not a per-optimization ablation, so individual speedups are unknown.

### Representative archived-workload comparison

`bitmap-opt-repeat` used three fresh-process repeats with 2,000 archived
query appearances per size, 200-row calls, numeric thread limits of one,
the 4.50 GiB admission guard and 512 MiB watchdog. Each result was checked
against a freshly computed brute-force prefix oracle after verifying the
workload hash; these are not full-query certificate digests. Times below are
medians; RSS is sampled whole-process query-phase RSS on macOS, not exact
high-water RSS or index-only memory.

| Rows | Arm | Build ms | Resident B | q/s | 1-row p50/p95 ms | 200-row p50/p95 ms | Sampled query RSS MiB |
| ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| 4,000 | bounded brute | 2.24 | 128,228 | 6,065 | .219/.248 | 32.905/33.489 | 47.7 |
| 4,000 | bitmap | 9.04 | 158,700 | 1,897 | .510/.591 | 104.310/109.824 | 43.0 |
| 4,000 | optimized bitmap | 9.06 | 158,700 | 1,902 | .516/.617 | 104.417/109.772 | 41.1 |
| 4,000 | color bitmap | 108.01 | 147,108 | 1,927 | .511/.608 | 103.949/104.194 | 42.5 |
| 4,000 | optimized color bitmap | 109.93 | 147,108 | 2,216 | .448/.592 | 90.310/93.167 | 41.6 |
| 16,000 | bounded brute | 7.25 | 512,228 | 2,264 | .771/.821 | 88.470/90.702 | 49.8 |
| 16,000 | bitmap | 34.86 | 623,956 | 1,367 | .710/.772 | 145.156/153.919 | 46.8 |
| 16,000 | optimized bitmap | 34.81 | 623,956 | 1,776 | .580/.604 | 112.719/115.391 | 43.8 |
| 16,000 | color bitmap | 426.40 | 577,956 | 1,411 | .703/.769 | 141.886/143.370 | 45.8 |
| 16,000 | optimized color bitmap | 436.76 | 577,956 | 2,005 | .512/.596 | 99.710/104.219 | 45.4 |
| 30,000 | bounded brute | 13.55 | 960,228 | 1,323 | 1.426/1.480 | 150.830/152.885 | 52.5 |
| 30,000 | bitmap | 66.08 | 1,168,828 | 719 | 1.331/1.420 | 272.986/333.699 | 49.7 |
| 30,000 | optimized bitmap | 66.83 | 1,168,828 | 931 | 1.031/1.175 | 214.316/219.074 | 46.7 |
| 30,000 | color bitmap | 796.75 | 1,082,532 | 746 | 1.336/1.401 | 267.615/274.353 | 48.5 |
| 30,000 | optimized color bitmap | 800.06 | 1,082,532 | 1,053 | .931/1.096 | 190.279/193.291 | 45.8 |

All sizes had 311 nonempty tokens and 288 classes. Color optimization improves
median throughput about 15%, 42% and 41% at 4k, 16k and 30k respectively.
Ordinary optimization is effectively flat at 4k and about 30% faster at 16k
and 30k. Optimized color reaches 36.5%, 88.6% and 79.6% of bounded brute
throughput; the ratio does **not** continue increasing at 30k. Neither method
overtakes bounded brute. At 30k, the optimized color layout's 1,082,532 B
exceeds bounded brute's 960,228 B. The two bitmap word chunks needed at 30k add
Python-loop overhead; the run does not isolate that cause.

The single-repeat 512-query feasibility plan preceded this run; raw outputs are
in `results/bitmap_opt_light_20261126/` and `results/bitmap_opt_repeat_20261126/`.
Results do not establish performance for all 16,000 queries or other hardware.

Reproduce into fresh, non-shared paths, after setting the environment shown
above and verifying the workload hash:

```sh
/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3 -m experiments.brute_memory_benchmark run "$ROOT" results/bitmap_opt_light_NEW --plan bitmap-opt-light --repeats 1 --budget-mib 512
/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3 -m experiments.brute_memory_benchmark run "$ROOT" results/bitmap_opt_repeat_NEW --plan bitmap-opt-repeat --repeats 3 --budget-mib 512
/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3 -m experiments.brute_memory_benchmark run "$ROOT" results/bitmap_opt_trace_NEW --plan bitmap-opt-trace --repeats 1 --budget-mib 512
```

A separate one-repeat, 512-query `bitmap-opt-trace` run measured tracemalloc
peak allocation. At 4k/16k/30k, build peaks were 0.5/1.0/1.5 MiB for ordinary
bitmap and 0.5/0.9/1.4 MiB for color bitmap, essentially identical for their
optimized counterparts. Bounded-brute build peaks were 6.0/6.5/6.9 MiB.
Query peak above the live-after-build level was 0.2/0.4/0.5 MiB for both
original bitmap paths, 0.1/0.1/0.1 MiB for the optimized paths, and
1.3/1.3/1.3 MiB for bounded brute (rounded to 0.1 MiB). This incremental
measurement also includes benchmark outputs and timing machinery, not solely
kernel scratch. Tracing changes execution timing; do not use traced
throughput. Raw records: `results/bitmap_opt_trace_20261126/`.
The benchmark's `temporary_query_scratch_estimate_bytes` for optimized arms
is inherited from the original scorer and is not an optimized-kernel allocation
measurement; use the separate traced results above instead.

### Initial profiling

Before implementation, `cProfile` measured 128 archived query appearances for
ordinary bitmap at 4,000 and 16,000 references, in a process with the admission
guard and 512 MiB sampler. The archive has complete references. At 4,000 rows
`_increment` had 7,296 calls and 57 ms cumulative in 77 ms `_score_one`
cumulative; `_decode` took 7 ms. At 16,000 these were 84 ms in 118 ms and
17 ms. These are instrumented times, not benchmark throughput. `_score_one`
self time includes token lookup, looping and reduction and cannot isolate token
lookup alone. `_increment` includes NumPy carry operations and copies, so it
does not isolate allocation time. Its explicit `copy` calls took about 4–5 ms.

For a diagnostic fixture only, every 17th reference row had every fifth feature
set missing; the first eight scores matched brute force. This injected
missingness is not archived traffic. The missing fixture added 1,536 increment
calls and a second decode per query. `_decode` cumulative time was 13 ms at
4,000 and 32 ms at 16,000 in the instrumented sample. These timings do not
separately attribute denominator calculation from other reduction work.

## Potential future investigations

These are possibilities, not implemented improvements or evidence of future
speedups. They are deferred behind distributed evaluation and integration.

- **Bounded query batching and fused bit-sliced operations:** combine work
  across a configurable number of queries or fuse carry steps to amortize
  Python/NumPy dispatch while keeping scratch bounded; measure whether the
  additional buffers and memory traffic are worthwhile.
- **Independent optimization ablations:** benchmark scratch reuse, weighted
  color addition and bit-sliced maximum separately against the preserved
  original implementation, so their individual costs and benefits are known.
- **Native Rust implementation and native baselines:** investigate a native
  bitmap kernel to reduce interpreter/ufunc overhead, and compare it with
  equivalently optimized native packed brute and CSR implementations; this
  prevents attributing language-runtime differences to an index algorithm.
- **Missing-value path:** investigate bounded, exact denominator counting
  and maximum reduction for incomplete references instead of the current
  fallback. This could avoid decoding and repeated allocations, but must retain
  the joint-valid denominator and zero-common-feature semantics.
- **Adaptive dense/sparse representations:** select packed bitmaps or compact
  sparse postings per list based on density. This may reduce storage or
  traversal work for skewed vocabularies, at the cost of representation
  metadata, branching and more complicated weighted queries.
- **Direct class-distance histograms:** the complete-reference prototype is
  implemented; see [its measured comparison](bitmap-histogram-knn.md).
  Incomplete-reference support remains future work. Labels remain evaluation
  metadata, not model features.
- **Larger independent datasets:** test different reference sizes, vocabulary
  widths, posting densities and duplicate-list rates. This would reveal where
  storage and throughput crossovers hold without treating replicated rows or
  repeated query appearances as independent new flows.

### Histogram kNN integration

The complete-reference direct bitmap histogram kNN described in
[its guide](bitmap-histogram-knn.md) is now implemented experimentally.
The missing-reference rational-distance extension below remains unimplemented.

For complete references, form a class-membership bitmap per class and intersect
it with bit-sliced equality masks for each match count, popcounting each
intersection to obtain exact class-distance histograms. Equality masks can be
formed by intersecting each counter plane or its complement for each possible
count. Straightforward cost is `O(C * F * P * W)` word work for `C` classes,
`F+1` bins and `P` planes (plus counter construction); reusable masks or a
partitioning traversal could reduce repeated work. Class labels must stay
separate from model features. With missing references, distance is determined
by both matches and jointly valid features, so intersect masks for **both**
numerator and denominator and aggregate identical rational distances exactly;
ignore rows with zero common-valid features. This adds potentially `O(F²)`
count pairs and is not implemented or benchmarked.
