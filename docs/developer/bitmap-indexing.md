# Exact bitmap flow indexes

**Status:** both bitmap indexes are implemented and pass focused exact-score tests. A small isolated feasibility run on the archived workload was completed at 250 references. It is not a full-size performance campaign; the 4,000–30,000-reference plans are prepared but were not launched.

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

### 30,000-row theoretical comparison (not measured bitmap results)

The archived workload has 316 possible tokens; prior measurements report 311 nonempty postings at 16,000 rows, while the 30,000-row CSR and packed-brute layouts use 6,841,504 B and 960,228 B. Assuming 311 nonempty tokens also at 30,000 rows, with `W=ceil(30000/64)=469`, no missing reference values, and all bitmap metadata arrays counted, ordinary bitmap storage is estimated as:

- Posting bitmaps: `311 × 469 × 8 = 1,166,872 B`.
- Token/feature/count/row metadata: 1,956 B.
- Total: **1,168,828 B** (theoretical), about **82.9% below CSR inverted** but **21.7% above packed brute**.

This is a storage estimate, not a measured allocation or RSS result. It excludes Python object/allocator overhead and assumes the documented 311 nonempty tokens and no missing reference cells. Each feature with missing rows adds one more 3,752-byte missing bitmap at this size. For color bitmap to beat 960,228 B under the same no-missing assumption, its class count must be at most **255** (`C × 3,752 B + 1,956 B <= 960,228 B`). The archived full-size color-class count was not measured in this smoke run, so whether actual 30,000-row color bitmaps beat packed brute remains unanswered.

## Interpretation and limitations

- Bitmap storage substantially compresses CSR postings at the measured 250-row point, but packed brute remains smaller and dramatically faster.
- The current exact bit-sliced query path loops over query rows and performs several NumPy operations per token and word chunk. Its Python/NumPy dispatch overhead dominates the small smoke case. Larger references may amortize some overhead, but that is untested.
- Color bitmap construction inherits the cost of exact partition refinement. The 250-row build already trails color CSR; full-size build time needs measurement.
- The default query-word chunk and build chunk are configurable and bounded, but `score()` handles one query at a time. A batched bit-sliced kernel, fused native popcount/counter implementation, and query-density sensitivity are open optimizations; none should change exact semantics.
- The smoke run is one repeat, one reference size and a 128-query prefix. It is not a performance claim for the full 16,000-query workload or 30,000 references. No larger benchmark was launched.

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

# Prepared but not launched; obtain approval before these larger campaigns.
/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3 -m experiments.brute_memory_benchmark run "$ROOT" results/bitmap_light_YYYYMMDD --plan bitmap-light --repeats 1
/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3 -m experiments.brute_memory_benchmark run "$ROOT" results/bitmap_main_YYYYMMDD --plan bitmap-main --repeats 3
/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3 -m experiments.brute_memory_benchmark run "$ROOT" results/bitmap_diagnose_YYYYMMDD --plan bitmap-diagnose --repeats 1
/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3 -m experiments.brute_memory_benchmark run "$ROOT" results/bitmap_chunks_YYYYMMDD --plan bitmap-chunks --repeats 1
```

Recommended order after approval: `bitmap-light`, inspect correctness/storage/build/query and memory, then decide whether the full `bitmap-main`/diagnostic/chunk campaigns are worth the cost. The next research priorities are the actual color count and density at 30,000 rows, a query-batched bit-sliced implementation, and controlled density/reference-size sweeps before making any claim of retrieval speedup.
