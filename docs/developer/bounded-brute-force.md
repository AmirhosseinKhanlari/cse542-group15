# Memory-bounded packed brute force: local evaluation

All five benchmark plans completed on the verified Mac workload: 72 `main`, 24 `diagnose`, 36 `chunks`, 16 `batch` and 32 `scale` trials; all 180 finished with exact-score checks. The teammate's `BoundedBruteForce` removes most of the original packed baseline's RSS disadvantage while retaining bit-identical scores and nearly all of its throughput. Exact similarity search on 57-feature windows still favors packed representations over inverted/color layouts in these tests.

## Host and methodology

Apple M2 MacBook Air (Mac14,2), 8 physical/logical CPU cores, 16 GiB unified memory, macOS 15.8.3 (24H241). Python 3.12.0, NumPy 1.26.4, psutil 7.2.2; all numeric-library thread limits set to one. The real workload `results/flow_retrieval_workload_extended_20261125/` has SHA-256 `2f85c844d26aded451ca139aa51d6386b63e4114f04bb9e19012cf19d7b7b0fc` and its score certificate is `b028b41cac74757b758209392d71f3ff3886b532678e6aab224b8afe10f7c426`. No reserved capture or saved forest was used.

Every trial ran in a fresh process with a 4.50 GiB admission guard and a 512 MiB watchdog for `main`/`diagnose`/`chunks`/`batch`; `scale` used the same guard with a 1,024 MiB watchdog because replicated references are larger. The benchmark resets numeric thread limits and warms eight queries before timing 16,000 queries in 200-row calls plus 256 fixed single-row queries; `scale` uses 2,000 queries because its references are replicated. Exactness is checked against the saved per-size certificate. All **180 trials** finished with `scores_equal_certificate=True`; no trial was over budget.

**macOS measurement limitation:** `/proc/self/clear_refs` does not exist, so `exact_phase_peaks_available()` is `False` in every trial. On Linux the harness resets and reads the kernel RSS high-water mark separately for build and query; that exact phase peak is **not available on macOS**. Every build/query peak in the tables below is a whole-process RSS value sampled every 5 ms. The OS-process peak column includes allocation retained before the phase began. The `diagnose` plan's `trim` summary table displays `query peak MiB = 0.0` because its formatter reads a Linux-only field; use the sampled peaks in the per-trial records instead. `tracemalloc` does report NumPy buffer allocations. These measurements include interpreter, imported libraries, workload arrays, allocator retention and scratch, so they are not a clean accounting of index memory alone.

## How the implementations differ

`BruteForce` stores packed references as a `words × rows` uint64 array (4 words for 57 features per row). Its constructor calls `_pack` on **all references at once**; that helper builds several full-size boolean, int and uint64 temporaries. Its scorer packs an entire query batch into another full matrix and, for each query block and reference chunk, allocates a fresh `diff`, `bits`, `pairs` and `matches` array. At larger references these transient arrays and the allocator pages they leave behind dominate RSS. The persistent packed layout is small only because those temporaries are discarded.

`BoundedBruteForce` keeps the same persistent layout and exact XOR/popcount arithmetic. It packs references in `build_chunk=4096` row slices, packs one `query_block=32` queries at a time, reuses three preallocated `(query_block × ref_chunk)` uint64 buffers with NumPy `out=` operations, and reduces a running integer minimum mismatches per query. Scratch size is set by the block/chunk knobs, not the total reference or query size. Existing unit tests compare packed data and score bytes against the original across missing values, wide bins, block boundaries and empty inputs.

## Main comparison

Medians over three isolated trials per arm; sampled query peak is at 200-row batches. `query RSS increase` below is the **paired** difference (sampled query peak minus RSS immediately before query) from matched trial repeats, not a difference between separately aggregated medians.

| References | Arm | Build ms | Resident arrays | RSS before query | Sampled peak query RSS | Paired query-RSS increase | Throughput |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | Brute | .30 | 8,228 B | 40.9 MiB | 41.4 MiB | 1.0 / 0.5 / 1.1 MiB | 108,176 q/s |
| 250 | Bounded | .27 | 8,228 B | 40.2 MiB | 41.1 MiB | 0.9 / 0.5 / 0.6 MiB | 106,391 q/s |
| 250 | Inverted | 1.43 | 58,504 B | 39.8 MiB | 41.1 MiB | 0.8 / 1.4 / 1.7 MiB | 3,529 q/s |
| 250 | Color | 1.57 | 47,016 B | 39.8 MiB | 40.6 MiB | 0.8 / 0.7 / 0.8 MiB | 4,493 q/s |
| 1,000 | Brute | .66 | 32,228 B | 41.3 MiB | 45.8 MiB | 7.8 / 2.0 / 4.0 MiB | 41,003 q/s |
| 1,000 | Bounded | .65 | 32,228 B | 41.2 MiB | 42.2 MiB | 0.6 / 1.0 / 0.6 MiB | 39,455 q/s |
| 4,000 | Brute | 2.18 | 128,228 B | 46.7 MiB | 56.6 MiB | 11.2 / 13.0 / 4.1 MiB | 10,192 q/s |
| 4,000 | Bounded | 2.15 | 128,228 B | 46.8 MiB | 48.0 MiB | 2.4 / 1.2 / 1.1 MiB | 6,028 q/s |
| 16,000 | Brute | 8.51 | 512,228 B | 68.3 MiB | 77.8 MiB | 18.8 / 8.6 / 9.5 MiB | 2,528 q/s |
| 16,000 | Bounded | 7.07 | 512,228 B | 48.5 MiB | 49.6 MiB | 1.2 / 1.2 / 1.1 MiB | 2,289 q/s |
| 16,000 | Inverted | 17.69 | 3,649,504 B | 49.6 MiB | 50.7 MiB | 1.6 / 1.0 / 1.8 MiB | 494 q/s |
| 16,000 | Color | 20.05 | 2,991,048 B | 51.6 MiB | 53.1 MiB | 2.0 / 1.5 / 1.2 MiB | 649 q/s |
| 30,000 | Brute | 15.62 | 960,228 B | **92.7 MiB** | **106.4 MiB** | 13.8 / 8.2 / 14.6 MiB | **1,377 q/s** |
| 30,000 | Bounded | 13.42 | 960,228 B | 56.8 MiB | 59.4 MiB | 2.7 / 0.8 / 1.8 MiB | 1,328 q/s |
| 30,000 | Inverted | 32.22 | 6,841,504 B | 56.6 MiB | 58.5 MiB | 2.2 / 1.5 / 1.9 MiB | 273 q/s |
| 30,000 | Color | 36.06 | 5,603,972 B | 61.5 MiB | 63.2 MiB | 1.7 / 2.0 / 2.3 MiB | 363 q/s |

At 30,000 references bounded brute reduces sampled query peak from **106.4 to 59.4 MiB**, a 44% reduction, and RSS immediately before query from 92.7 to 56.8 MiB. Throughput falls about 3.6% (1,377 to 1,328 q/s); its p50 single-query latency is 1.413 ms vs 1.630 ms for the original. Bounded brute has the smallest persistent bytes and highest throughput here. Its sampled peak RSS is 0.9 MiB **higher** than inverted indexing's 58.5 MiB, so this measurement does not show a memory advantage over the conventional postings layout at 30k. It is about 3.8 MiB below color's 63.2 MiB.

## Diagnosis: retained build allocations

`diagnose` ran `tracemalloc` and macOS heap-pressure relief separately at 4,000, 16,000 and 30,000 references.

| References | Arm | tracemalloc peak during build | tracemalloc query above build | RSS after build | RSS after `malloc_zone_pressure_relief` |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,000 | Brute | 5.8 MiB | 2.4 MiB | 46.7 MiB | 46.7 MiB |
| 4,000 | Bounded | 6.0 MiB | 1.4 MiB | 46.8 MiB | 46.8 MiB |
| 16,000 | Brute | 23.1 MiB | 2.4 MiB | 68.3 MiB | 68.3 MiB |
| 16,000 | Bounded | 6.5 MiB | 1.4 MiB | 48.5 MiB | 48.5 MiB |
| 30,000 | Brute | **43.3 MiB** | 2.4 MiB | **93.0 MiB** | **50.7 MiB** |
| 30,000 | Bounded | **6.9 MiB** | 1.4 MiB | 50.8 MiB | 50.8 MiB |

The original build allocation grows roughly linearly with references (5.8 → 23.1 → 43.3 MiB), while bounded stays near 6–7 MiB. At 30,000 rows, returning freed heap pages to the OS reduces brute's RSS by 42.3 MiB but leaves bounded unchanged. Query-time tracemalloc allocation is only 2.4 MiB for brute vs 1.4 MiB for bounded and does not grow with reference size. This supports the conclusion that the earlier high "peak query RSS" was **primarily retained build-time allocator state**, not a fundamentally memory-hungry query algorithm. At 4,000 and 16,000 the trim call did not reduce RSS, so the effect is size/allocator dependent; the sampled peaks remain approximate.

## Chunk and batch trade-offs

`chunks` tested 17 bounded configurations plus one brute baseline at 30,000 rows with two repeats (36 trials). Persistent arrays are 960,228 bytes for every setting; retained scratch differs.

| Configuration (query block / ref chunk / build chunk) | Build ms | Query peak RSS | Throughput | Single-row p50 |
| --- | ---: | ---: | ---: | ---: |
| Brute baseline | 15.76 | 106.3 MiB | 1,375 q/s | 1.636 ms |
| Default 32 / 2048 / 4096 | 13.18 | 52.3 MiB | 1,332 q/s | 1.424 ms |
| 32 / 2048 / 512 | 11.02 | 47.5 MiB | 1,330 q/s | 1.428 ms |
| 32 / 2048 / 32768 | 15.61 | 94.0 MiB | 1,329 q/s | 1.424 ms |
| 32 / 256 / 4096 | 13.51 | 53.2 MiB | 1,025 q/s | 6.959 ms |
| 32 / 8192 / 4096 | 13.00 | 54.0 MiB | 1,240 q/s | 0.928 ms |
| 32 / 32768 / 4096 | 13.94 | 66.7 MiB | 1,581 q/s | 0.689 ms |
| 8 / 32768 / 4096 | 13.49 | 56.0 MiB | 1,610 q/s | 0.688 ms |
| 8 / 256 / 4096 | 13.12 | 53.3 MiB | 693 q/s | 6.997 ms |
| 128 / 32768 / 4096 | 13.22 | 112.5 MiB | 1,335 q/s | 0.797 ms |

Larger `ref_chunk` improves single-query latency but allocates more `(query_block × ref_chunk)` scratch; the 128/32768 combination reaches 112.5 MiB because its preallocated buffers are larger. Very small chunks (256) reduce memory slightly but sharply reduce throughput. `build_chunk=512` lowers both build time and RSS relative to the default; `build_chunk=32768` recreates much of the original build-time RSS penalty. Default 32/2048/4096 is a reasonable balance among the tested configurations.

`batch` varied only the timing-call batch size at 30,000 references, two repeats. Query peak is sampled; each row gives brute / bounded.

| Query call rows | Build RSS before query | Sampled peak query RSS | Throughput |
| ---: | --- | --- | --- |
| 1 | 92.6 / 50.8 MiB | 97.6 / 52.6 MiB | 601 / 702 q/s |
| 200 | 93.0 / 53.1 MiB | 104.4 / 54.5 MiB | 1,377 / 1,333 q/s |
| 2,000 | 92.8 / 51.7 MiB | 101.1 / 53.8 MiB | 1,383 / 1,334 q/s |
| 16,000 | 93.1 / 50.8 MiB | 133.2 / 52.6 MiB | 1,373 / 1,308 q/s |

Brute's additional peak at 16,000 comes from packing the entire query batch at once; bounded's peak is flat because it packs only one 32-query block. Per-call overhead makes single-query throughput appear lower for both methods.

## Scaling with replicated real references

`scale` tiled the verified 30,000-row reference into replicated copies at 1×, 2×, 4× and 8× (30k, 60k, 120k and 240k rows). The copies have new row positions but **identical feature-bin values and existing duplicates**; every row still contains real recorded traffic, but the 240k workload is not 240k independent flows or applications. The 2,000 sampled queries are unchanged. This is reproducible synthetic **systems scaling**, not more independent traffic. Two repeats; sampled peaks.

| References | Arm | Resident arrays | Sampled peak query RSS | Throughput |
| ---: | --- | ---: | ---: | ---: |
| 30,000 | Brute | 0.96 MB | 101.2 MiB | 1,378 q/s |
| 30,000 | Bounded | 0.96 MB | 52.1 MiB | 1,328 q/s |
| 30,000 | Color | 5.60 MB | 61.9 MiB | 362 q/s |
| 30,000 | Inverted | 6.84 MB | 57.8 MiB | 279 q/s |
| 60,000 | Brute | 1.92 MB | 160.2 MiB | 691 q/s |
| 60,000 | Bounded | 1.92 MB | 59.9 MiB | 697 q/s |
| 120,000 | Brute | 3.84 MB | 274.0 MiB | 327 q/s |
| 120,000 | Bounded | 3.84 MB | 73.4 MiB | 352 q/s |
| 240,000 | Brute | 7.68 MB | **489.2 MiB** | 172 q/s |
| 240,000 | Bounded | 7.68 MB | **90.0 MiB** | 179 q/s |
| 240,000 | Color | 44.81 MB | 229.0 MiB | 48 q/s |
| 240,000 | Inverted | 54.72 MB | 195.3 MiB | 37 q/s |

Bounded brute's sampled RSS grows only about 38 MiB from 30k to 240k references (52.1 → 90.0 MiB), while brute grows about 388 MiB. The persistent packed array necessarily scales linearly (0.96 → 7.68 MB), so this is not constant-memory retrieval; the improvement is removal of size-dependent *temporary* state. Even at 240k, color and inverted have much larger persistent and process memory and lower throughput. These tests provide no evidence that Mantis becomes advantageous at larger reference sizes for this exact-score workload.

## Reproduction

From the repository root, using the core uv environment (`uv sync --frozen`; the measured runs used the archived `configs/archive/environments/requirements-flow-retrieval.txt`) and the verified Git-ignored workload (see the [retrieval benchmark guide](flow-retrieval-benchmark.md)), set thread limits and run each plan into a fresh output directory:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
python3 -m unittest tests.test_flow_retrieval tests.test_flow_retrieval_bounded
python3 -m experiments.brute_memory_benchmark run results/flow_retrieval_workload_extended_20261125 results/brute_plan_main_new --plan main --repeats 3
python3 -m experiments.brute_memory_benchmark run results/flow_retrieval_workload_extended_20261125 results/brute_plan_diagnose_new --plan diagnose --repeats 1
python3 -m experiments.brute_memory_benchmark run results/flow_retrieval_workload_extended_20261125 results/brute_plan_chunks_new --plan chunks --repeats 2
python3 -m experiments.brute_memory_benchmark run results/flow_retrieval_workload_extended_20261125 results/brute_plan_batch_new --plan batch --repeats 2
python3 -m experiments.retrieval_scaling verify results/flow_retrieval_workload_extended_20261125 --factors 1 2 4 8 --queries 2000
python3 -m experiments.brute_memory_benchmark run results/flow_retrieval_workload_extended_20261125 results/brute_plan_scale_new --plan scale --repeats 2 --budget-mib 1024
```

`run` writes machine-readable per-trial JSON plus `summary.json` and `summary.md`; `python3 -m experiments.brute_memory_benchmark summarize OUT` regenerates the markdown. Output directories must be new. The `scale` plan requires `scaled_verified.json`, which the `retrieval_scaling verify` command above creates from the real workload. Local ignored outputs: `results/brute_review_main_full_20261125/`, `results/brute_review_diagnose_20261125/`, `results/brute_review_chunks_20261125/`, `results/brute_review_batch_20261125/`, `results/brute_review_scale_20261125/`. The failed first `main` attempt left only four trials in `results/brute_review_main_20261125/`; preserve it as the record of the admission refusal and do not pool it with the complete plan.

## Conclusion for AWS

Carry forward **bounded brute force as the primary exact-retrieval baseline**, with the original brute force retained as a correctness/throughput control when memory allows. In these local tests it removes most of the original packed baseline's RSS penalty, keeps the smallest persistent representation, and remains faster than inverted and color methods. Its sampled peak at 30k was slightly above inverted indexing, so a universal memory advantage over conventional postings is not established. Include inverted/color only as comparison arms for the systems study, not as candidate defaults. Distributed PSI remains the separate primary AWS benchmark. No claim about multi-machine network scalability follows from these single-host results; larger budgets, different thread settings, independent larger references and worker distribution are untested.

The newer [bounded inverted and color-class construction](bounded-color-construction.md) guide reports the completed 204-trial `index-*` campaign. That campaign is separate from the measurements above. It found that bounded color/inverted construction reduced build allocations and process RSS but was slower to build: at 30,000 references, bounded color word was 21.6x slower and direct 188.9x slower than the original color build, while bounded inverted was 2.11x slower. Query throughput was effectively unchanged, so bounded brute remains the default exact-retrieval baseline and the bounded postings layouts remain comparison arms.
