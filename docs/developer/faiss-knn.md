# Optional FAISS kNN backend

**Status (2026-11-27, branch `experiment/faiss-baseline`):** implemented as an optional Python backend
(`pipeline/faiss_knn.py`), verified exactly against the independent vote oracle on adversarial fixtures and on
the certified 4K / 16K / 30K development workload, and measured locally beside the four native Rust arms
([results](#preliminary-local-results-2026-11-27)). It has **not** been run on AWS. The Rust algorithms,
the staged oracle and the archived baselines are unchanged.

## Contract it must reproduce

The FAISS backend answers the question of the native arms in [the four-arm evaluation](rust-bitmap-knn-evaluation.md)
(`rust/flow_index/src/knn.rs`, `bitmap_knn.rs`) and of the staged oracle
`experiments.rust_native_stage.knn_oracle`. Inspected in those sources:

| Aspect | Semantics (Rust `KnnIndex` / `BitmapKnnIndex`, oracle) |
| --- | --- |
| Distance | Number of the query's **valid** features (`>= 0`) whose bin differs from the reference row. |
| Missing query value (`-1`) | Ignored: contributes nothing to any row. |
| OOV query value (`>= counts[f]`, any size) | Valid and never matches: contributes 1 to every row. |
| No valid feature | Zero votes (Rust skips the query; the oracle `continue`s). |
| Reference | Must be complete (`0 <= value < counts[f]`); Rust's packed and bitmap kNN arms reject anything else. |
| Labels | One non-negative class per row, metadata only; `classes` defaults to `max + 1`. |
| `k` | Positive uint32; `k <= 0` is an error. |
| Radius | Clamped to `[-1, features]`; a negative radius gives zero votes; inclusive (`distance <= radius`). |
| Cutoff | `t = min(radius, k-th smallest distance over all rows)`; when fewer than `k` rows exist, `t = radius`. |
| Votes | Every row with distance `<= t`, per class, **including all ties at `t`**; `int64 [configuration, query, class]`. |

## Can FAISS reproduce the metric?

FAISS has no "number of mismatching categorical features, ignoring missing query values" metric, and its
k-NN search returns exactly `k` identities with arbitrary tie-breaking. Investigated options (FAISS 1.12.0):

| Index / function | Exact? | Fit for this contract |
| --- | --- | --- |
| `IndexBinaryFlat` (Hamming, exhaustive) | Yes | **Chosen.** One-hot bits make Hamming an affine function of the mismatch count per query (below). Has exact `search` and `range_search`. |
| `IndexFlatIP` / `IndexFlatL2` (float, exhaustive) | Yes for these integers | **Also implemented** (`flat-ip`): the inner product of one-hot vectors counts matches; all values are integers `<= 57`, exact in float32 under any BLAS summation order. 32× larger codes than binary. |
| `generalized_hammings_knn_hc` (differing bytes) | Yes | One byte per feature gives the mismatch count directly, but it is a k-NN heap function only: no index, no range search, so tie inclusion would need `k = N`. Not chosen. |
| `IndexBinaryHash`, `IndexBinaryMultiHash` | Only within the hashed prefix / flip budget | Exact range search only for small radii on the hashed bits; not exact for radius up to 57. Rejected. |
| `IndexBinaryIVF`, `IndexBinaryHNSW`, `IndexIVF*`, `IndexHNSW*`, PQ, LSH | No (approximate) | Rejected: the task forbids approximation. |

**Semantic limitations found, and how each is handled:**

1. *No native mismatch metric, and no way to ignore a query feature.* Hamming / inner product cannot mask a
   feature; a missing query feature still meets the reference's bit. The contribution is the same for every
   reference row, so it becomes a **per-query integer offset**, removed exactly (encoding below).
2. *`search(k)` drops boundary ties* (it returns exactly `k` identities, ties broken arbitrarily). The backend
   never uses identities from `search`; only the k-th **distance**, which is unique even when identities are not.
   A mutation test that counts FAISS top-k identities instead fails 19 fixture checks.
3. *`range_search` is strict and takes one scalar radius per call.* Measured: `IndexBinaryFlat` keeps `H < R`,
   `IndexFlatIP` keeps `IP > R`. The backend converts the inclusive per-query cutoff to the strict FAISS radius
   (`2t + offset + 1`, or `V - t - 0.5`) and issues one call per group of queries with the same FAISS radius.
   It then asserts that every returned distance is `<= t` (a mutation to an exclusive radius fails 21 checks).
4. *`search(k)` with `k > ntotal` pads with `-1` / `INT_MAX`.* The backend searches `min(k, N)` and treats
   `k > N` as "fewer than `k` rows", giving `t = radius`, as the contract requires.
5. *Incomplete references are not representable* (the one-hot block of a missing reference cell would be
   empty). This is the same restriction as the Rust kNN arms; such references are rejected.
6. *Broader domain than Rust:* bins per feature are not limited to 15 (the Rust packed/bitmap kNN limit).
   Fixtures cover up to 300 bins; the benchmark data have at most 10.

Exact equivalence is therefore possible for the **full** workload, including missing and OOV query values; no
complete-query-only comparison was needed. Note that the certified development workload has **no** missing or
OOV query values at 4K/16K/30K (checked): those paths are exercised only by the synthetic fixtures.

## Encoding

Each feature `f` with `counts[f]` bins owns bits `offsets[f] .. offsets[f] + counts[f] - 1`
(`offsets = [0, cumsum(counts)]`). A reference row sets exactly one bit per feature. A query sets the bit of each
valid in-vocabulary value; missing and OOV features set none. Binary codes are padded with zero bits to whole
bytes (both sides, so padding never contributes).

* **binary (`IndexBinaryFlat`)**: per feature the Hamming contribution is 0 (match), 2 (in-vocabulary
  mismatch), 1 (missing; true distance 0) or 1 (OOV; true distance 1). Hence
  `H = 2 D + n_missing - n_oov` and `D = (H - n_missing + n_oov) / 2`, with a parity check on every result.
* **flat-ip (`IndexFlatIP`)**: `IP` = number of matching valid features, so `D = V - IP` with `V` valid features.

Both maps are strictly monotone per query, so k-th distances and inclusive cutoffs carry over exactly.

## Retrieval and class aggregation

`FaissKnnIndex(reference, counts, labels, classes=None, encoding='binary', strategy='knn-range', threads=1,
range_block=64, max_results=2**18).retrieve_many(queries, configs, stats=None)` returns the same
`int64 [configuration, query, class]` array as the Rust `retrieve_many`.

* `knn-range` (default): one `search(min(max k, N))` per block gives every configuration's k-th distance; the
  query's cutoff is `T = max over configurations of min(radius, k-th distance)`; `range_search` returns all rows
  with distance `<= T`.
* `range`: one `range_search` at the largest requested radius (no k-NN search). At radius 57 this returns every
  row.

Returned distances and labels are binned into a `(query, class, distance <= T)` histogram (`np.bincount`);
prefix sums give, for every configuration, `first` = the first distance whose cumulative total reaches `k` and
votes at `min(radius, first)`, exactly the Rust `hist_grid` rule. When the k-th distance exceeds `T`, the
configuration's cutoff is its radius, which is `<= T` by construction.

Each `range_search` call takes at most `range_block` queries and at most `max_results // N` queries, so a call
can return at most `2^18` rows. This bound was chosen after measurement (30K positions, full radius, 2,000
queries, single thread): FAISS result buffers and allocator retention, not Python temporaries, drive RSS.

| `max_results` | binary q/s | binary peak RSS MiB | flat-ip q/s | flat-ip peak RSS MiB |
| ---: | ---: | ---: | ---: | ---: |
| 2^20 | 1,011 | 384 | 721 | 810 |
| 2^18 (default) | 1,197 | 147 | 367 | 246 |
| 2^16 | 1,364 | 121 | 306 | 203 |

(One run each on a loaded host; indicative only. 2^20 makes `flat-ip:range` exceed the benchmark's 512 MiB
watchdog.)

FAISS and BLAS are single-threaded (`faiss.omp_set_num_threads(1)` and the thread environment variables), like
the Rust arms. FAISS is imported lazily; `pipeline.faiss_knn.available()` reports whether it is installed.

## Verification

`tests/test_faiss_knn.py` (skips its FAISS cases without `faiss-cpu`) checks all four arms
(`binary`/`flat-ip` × `knn-range`/`range`) against **two** independent oracles that must also agree with each
other: the staged `knn_oracle` and a sort-based per-row oracle written separately in the test. Fixtures:

* randomized adversarial cases at 1-257 rows and 1-23 features (one bin per feature to 4 bins), half the rows
  exact duplicates (massive distance ties), 20% missing and 10% OOV query values, a query with no valid feature,
  an exact reference duplicate, alternate missing features, an all-OOV query and an extreme OOV value (32767);
  `k` in `{1, 2, 3, 5, N-1, N, N+1, N+7}`, radius in `{-5, -1, 0, 1, 2, F/2, F-1, F, F+3}`;
* hand-built tie blocks (the k-th distance inside a 20-row tie block; radius capping below the k-th distance;
  the k-th distance landing in a second tie block), OOV-never-matches and missing-ignored cases, empty results,
  empty references and empty query blocks, 20 classes with unused classes, 1-300 bins and non-byte-aligned codes;
* single configurations and single queries equal the grid answer;
* contract errors: `k <= 0` or `> uint32`, no configuration, query values `< -1`, wrong width, float queries,
  incomplete or out-of-range references, negative or out-of-vocabulary labels, unknown encodings.

Mutation checks (run once, not committed): an exclusive radius, counting missing values as mismatches, and
plain FAISS top-k identities each make the suite fail (21, 16 and 19 failing checks); unmodified, it passes.

On the certified workload every FAISS trial's votes equal the staged oracle on every cell (the stage record,
including the oracle SHA-256 hashes, is identical to the archived `results/rust_eval_stage_20261126_a1`), and the
summary byte-compares each FAISS vote file with every Rust vote file of the same size and configuration.

Tests run for this change (2026-11-27, Python 3.12.0 venv with the pinned flow-retrieval requirements and
faiss-cpu 1.12.0): `python3 -m unittest tests.test_faiss_knn` passed 9/9. The full suite
`python3 -m unittest discover -s tests` passed once (341 tests, 9 skipped); two other runs each had two errors in
`test_retrieval_scaling` / related tests where the unchanged 4.50 GiB admission guard refused to run while
another workload held memory (not code failures). `drift_detection/test_drift_psi.py` passed 20/20. The Rust
crate was not modified and its tests were not rerun.

## Benchmark

`experiments/faiss_knn_bench.py` mirrors `experiments/rust_matched_trials.py`: same stage, sizes, configuration
groups (tight `(1,5)`, broad `(1000,57)`, the six-configuration grid), rotated arm order, one fresh process per
trial, 512 MiB sampled RSS watchdog, the unchanged 4.50 GiB admission guard, and oracle comparison of every vote
cell before a record is kept. The worker reproduces the native worker's measurement (untimed warmup window,
ten timed 200-query windows, 256 timed single queries checked against their windows) and prints the same keys
(`build_ns`, `persistent_bytes`, `window_*`, `single_*`, `os_peak_bytes`, ...). Timed calls are end to end:
validation, query encoding, FAISS calls, class aggregation and vote extraction. Extra keys split the time into
`query_encode_ns`, `knn_search_ns`, `range_search_ns`, `aggregation_ns`, `extraction_ns`, with `range_calls` and
`range_results`. `build_ns` includes one-hot encoding, `add` and labels. `persistent_bytes` counts the codes as
FAISS stores them plus `uint8` labels; it is not RSS, and the process RSS includes the Python interpreter, NumPy
and FAISS.

`--rust-binary` runs the four native arms in the **same rotation** (unchanged `native_bench worker knn`
invocations), so both backends see the same host conditions. `--admission-wait S` polls the unchanged guard for
up to `S` seconds before each trial instead of failing at once (default 0, the existing behavior).

```sh
python3 -m pip install -r experiments/requirements-flow-retrieval.txt -r experiments/requirements-faiss.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
WORKLOAD=results/flow_retrieval_workload_extended_20261125      # certified development workload
RUN_ROOT="results/faiss_eval_reproduction_$(date -u +%Y%m%d_%H%M%S)"   # must be new
cargo build --release --manifest-path rust/flow_index/Cargo.toml --bin native_bench
python3 -m experiments.rust_native_stage "$WORKLOAD" "$RUN_ROOT/stage" --sizes 4000 16000 30000 --knn-queries 2000
python3 -m experiments.faiss_knn_bench run "$RUN_ROOT/stage" "$RUN_ROOT/trials" --repeats 5 \
    --rust-binary rust/flow_index/target/release/native_bench
python3 -m experiments.faiss_knn_bench summary "$RUN_ROOT/trials"
python3 -m unittest tests.test_faiss_knn
```

## Preliminary local results (2026-11-27)

Run `results/faiss_eval_local_20261127_a1/` (committed: `trials.json`, `summary.md`, `environment.json`; vote
files and worker logs stay local): Apple M2 MacBook Air, macOS 15.8.3, Python 3.12.0, NumPy 1.26.4,
faiss-cpu 1.12.0 (1 OpenMP thread), Rust 1.100.0 release `native_bench` (SHA-256 `87784e3b…`, algorithms
unchanged). 5 repeats × 3 sizes × 3 configuration groups × 8 arms, FAISS and Rust in one rotation.

**Correctness: 360 trials, all exact.** All 180 FAISS and 180 Rust trials equal the staged oracle on every vote
cell. The 180 FAISS vote files were byte-compared with the 180 same-session Rust vote files and with the 108
archived `results/rust_eval_matched_20261126_a1` vote files of the same size and configuration: 3,600 comparisons,
all identical.

**Throughput**, queries/s, median of 5 (min-max in `summary.md`); one-thread, 200-query windows, end to end:

| N | Configuration | Rust A partition | Rust B histogram | Rust C bitmap | Rust D color | FAISS binary knn-range | FAISS binary range | FAISS flat-ip knn-range | FAISS flat-ip range |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | tight (1,5) | 66,610 | 74,269 | 182,076 | **183,896** | 23,972 | 43,984 | 17,773 | 47,076 |
| 4,000 | broad (1000,57) | 26,325 | **67,600** | 39,535 | 39,609 | 3,306 | 9,665 | 2,477 | 8,664 |
| 4,000 | grid | 22,978 | **67,386** | 39,571 | 39,547 | 3,302 | 9,303 | 2,466 | 8,816 |
| 16,000 | tight (1,5) | 17,164 | 18,689 | 50,164 | **50,279** | 6,411 | 11,953 | 1,111 | 1,139 |
| 16,000 | broad (1000,57) | 8,615 | **16,962** | 10,085 | 10,118 | 1,880 | 2,421 | 777 | 811 |
| 16,000 | grid | 8,280 | **17,002** | 10,216 | 10,104 | 1,879 | 2,392 | 754 | 824 |
| 30,000 | tight (1,5) | 8,646 | 9,943 | 26,521 | **26,809** | 3,479 | 6,445 | 587 | 512 |
| 30,000 | broad (1000,57) | 5,494 | **9,071** | 5,407 | 5,407 | 1,361 | 1,304 | 466 | 439 |
| 30,000 | grid | 5,372 | **9,072** | 5,411 | 5,419 | 1,412 | 1,280 | 471 | 435 |

The same-session Rust medians are within about 1% of the archived 2026-11-26 campaign (for example 30K B grid
9,072 vs 9,108 q/s), so the interleaved run reproduces the existing baseline; the archived figures were not
modified.

**Single-query p50 latency** at 30,000 (ms): Rust 0.04-0.19 (C/D tight 0.038, B grid 0.112); FAISS binary
0.26-0.88, flat-ip 2.0-4.0. Every FAISS call pays a fixed Python and encoding cost, plus a second FAISS call for
knn-range (at least about 0.13 ms even at 4K).

**Build and size** at 30,000 (median build time / logical bytes): FAISS binary 42 ms / 1,230,000 B (the 316
one-hot bits pack into 40 bytes per row, plus a 1-byte label), FAISS flat-ip 56 ms / 37,950,000 B (316 float32 per
row plus label); Rust B 3.1 ms / 990,228 B, Rust C 5.2 ms / 1,176,100 B. FAISS build includes one-hot encoding in
NumPy.

**Where FAISS time goes** (30K, ms per 2,000 queries, median): `binary knn-range` grid spends 1,000 ms in
`search(k = 1000)` and 354 ms in 387 `range_search` calls returning 2.36 M rows; `binary range` grid spends 554 ms
in range search returning all 60 M rows and 998 ms aggregating them in NumPy. `flat-ip` spends 3.3-3.9 s in
`range_search`: FAISS's float range search is slow with the small query groups that the per-query radius and the
2^18-row bound impose. Median OS peak RSS per 30K trial was 83-144 MiB (binary) and 163-227 MiB (flat-ip; maximum over all
30K FAISS trials 273 MiB), including the Python interpreter, NumPy and FAISS; Rust workers peaked at 3.4-14.0 MiB
across all sizes.

### Reading the comparison

1. **FAISS reproduces the contract exactly but is 4-7× slower than the best Rust arm in every cell**
   (best FAISS arm vs best Rust arm: 3.9-4.2× for tight queries, 6.4-7.2× for broad queries and the grid).
   Against Rust B on the grid, FAISS binary knn-range is 20× slower at 4K and 6.4× at 30K; the gap narrows with N
   because the per-call fixed cost is amortized.
2. **Binary Hamming is the right FAISS encoding.** It is 3-11× faster than float inner product at 16K-30K and
   stores 31× fewer bytes (1.23 MB vs 37.95 MB at 30K; Rust B holds 0.99 MB). Flat-ip is competitive only at 4K
   with the `range` strategy, where one BLAS call covers a whole group.
3. **Neither FAISS strategy dominates.** Exact tie inclusion forces two exhaustive passes (`search` for the k-th
   distance, then `range_search`) or one range pass that returns many rows. A single range pass wins for tight
   radii and small N; knn-range wins at 30K for broad queries, where full-radius results are 60 M rows. The Rust
   histogram arm does in one packed scan what FAISS needs two passes plus NumPy binning for.
4. **What is and is not measured.** This is FAISS through its Python API plus NumPy post-processing, compared
   with native Rust; the ratio covers the whole stack (encoding, two FAISS calls, Python, aggregation), not the
   FAISS kernels alone (`range_search` alone at 30K binary knn-range is about 0.18 ms per query). Single thread,
   one laptop, preliminary.

**Host conditions.** Another workload on the same Mac (other Python jobs) and battery power were present during
the run; free memory was just under the 4.50 GiB guard at times, so the run used `--admission-wait 3600` (the
guard itself was unchanged and every trial was admitted). Minimums in `summary.md` show occasional slow trials for
both backends; medians are stable and the Rust medians match the archive. Treat the numbers as preliminary.

**Not done:** AWS or distributed FAISS runs (FAISS `IndexBinaryShards` / per-worker histograms would follow the
HST1 merge), multi-threaded FAISS, a C++ FAISS harness without Python overhead, and RSS profiling with the
external 5 ms sampler.
