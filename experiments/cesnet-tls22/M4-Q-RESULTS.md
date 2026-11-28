# CESNET-TLS22 M4-Q: workload-dependent exact kNN retrieval (B, C, D, Ck, Dk)

**Status:** completed 2026-11-28 on the existing Colima Linux VM. Nothing here is committed.
- Every trial is exact: **1,685 timed trials plus 20 heap-profile trials**.
  - Votes were checked for every evaluation query against an independent oracle.
  - On repetition 0, per-distance counts were checked up to each query's cutoff.
- The raw per-trial records are in `~/data/cesnet-tls22/m4q/runs/` (outside Git).
- The compact evidence is in [`evidence/m4q_20261128/`](evidence/m4q_20261128/).
- The design and the M1–M3 results are in [PLAN.md](PLAN.md) and [M1-M3-RESULTS.md](M1-M3-RESULTS.md).

## 1. Executive summary

- **For tight radii, bitmap retrieval is clearly faster than packed brute force, and the advantage holds from 100K to 1M rows.**
  - On FS-A (22 features), the ordinary bitmap C beats packed B at **every** tested radius: 3.8–6.4× at tight radii, falling to 1.1–1.4× at the unbounded radius r = 22.
  - On FS-B (111 features), C is 2.3–4.0× faster at tight radii. It loses at broad radii (0.52–0.55× at r = 111).
  - The FS-B crossover is at **r ≈ 65** (C/B = 0.92–1.06 at r = 65 and 0.71–0.78 at r = 80, at both sizes and every k). That is about 59% of the 111 features.
- **k-aware early termination (Ck) removes the crossover.**
  - Ck evaluates only the distance levels up to each query's cutoff: on average 1.0–3.8 levels on FS-A and 1.0–21.4 on FS-B, instead of min(r, F) + 1.
  - It beats B at **every** tested point: 4.0–16.4× on FS-A and 1.6–4.0× on FS-B.
  - It is on average 1.7–1.9× faster than C. It ties C at very tight radii, where C is up to 7% faster at r = 0 (extra pass, no levels to skip).
- **Color classes (D, Dk) contribute nothing measurable to query speed.**
  - Over all grid points, the geometric mean of D/C is 0.975–1.025 and of Dk/Ck 1.008–1.021, inside run-to-run spread.
  - This is expected from the code. D adds a shared color bitmap once **per matching token**, so it performs exactly as many bitmap additions as C. Colors change only which memory is read, and only 3 (FS-A) or 28 (FS-B) of the token lists are merged.
  - D builds 1.8–1.9× slower than C (partition refinement).
- **Which workload favors which arm** (this implementation, these data):
  - **Ck** for any exact kNN query with a radius above about 1–2 mismatches, and for unbounded kNN.
  - **C** (or Ck, equally) at radius 0–1.
  - **B** only against the non-k-aware bitmap at broad radii on wide feature sets: FS-B, r ≳ 65.
  - **Never D or Dk** for speed.
- **Not novel.** Bitmap kNN is not a new algorithm. These are systems measurements of this particular exact implementation on these data.

![FS-B 1M speedups](evidence/m4q_20261128/charts/speedup_B_1000000.png)
![FS-A 1M speedups](evidence/m4q_20261128/charts/speedup_A_1000000.png)

How to read the charts:
- Each panel shows the median queries/s of an arm divided by packed B's (log2 scale; B = 1 is the gray line), at the radii tested for that k.
- The radii are **categorical ticks, not a linear axis**.
- Series are told apart by color, marker and dash. C and D, and Ck and Dk, lie nearly on top of each other.
- The 100K charts and an SVG version of each are in `evidence/m4q_20261128/charts/`.
- The tables below carry the same numbers.

## 2. Verified implementation mappings

Arm letters follow `flow_distributed`'s backend names (`rust/flow_index/src/distributed/service.rs`). Each arm runs through `native_bench worker knn METHOD`.

| Arm | Method | Code path | Query work per query |
| --- | --- | --- | --- |
| **B** packed brute force | `histogram` | `KnnIndex::retrieve_many(.., Method::Histogram)`. A nibble-packed reference, a 32-query × 2,048-row XOR/popcount mismatch tile, and a class-by-distance histogram, then tie-inclusive votes | Every row's distance (fixed), plus histogram binning |
| **C** ordinary bitmap | `bitmap-histogram` | `BitmapKnnIndex::new(.., color=false)` then `retrieve_many`. One row bitmap per nonempty (feature, bin) token, carry-save bit-sliced counters, and one equality mask per distance level 0..min(r, valid) | F bitmap additions over N/64 words, plus min(r, valid) + 1 levels |
| **D** bitmap + color (Mantis-inspired) | `color-bitmap-histogram` | `BitmapKnnIndex::new(.., color=true)`. Token → color via exact `refine_partition_word`, one bitmap per color class, and a shared bitmap **added once per matching token** (no weighted addition) | Same as C |
| **Ck** | `bitmap-histogram-kstop` | C, then `histogram_kstop`. Pass 1 keeps all counter planes. Pass 2 goes distance by distance and stops at the first level where every (k, r) is settled | F additions, plus (cutoff + 1) levels |
| **Dk** | `color-bitmap-histogram-kstop` | D, then `histogram_kstop` | Same as Ck |

**Not confused with:** `InvertedIndex(colors=True)`. The old 5.60 MB "color" result was uint32 row-ID lists, a different, score-only implementation. It is **not** benchmarked here.

**Arm A** (packed partition, TOP1) exists but was not requested and was not run.

**Bw** (weighted row deduplication) was **not ported**. It is a separate hypothesis.

### What was integrated (uncommitted)

From `experiment/local-research-followups`:
- **Ported, unchanged:** `rust/flow_index/src/bitmap_knn.rs`, byte-identical to `91f35cd`. It adds `histogram_kstop`, `retrieve_many_kstop` and `check_configs`, and leaves the baseline `histogram` and `retrieve_many` untouched.
- **Ported, adapted:** in `rust/flow_index/src/bin/native_bench.rs`, the `91f35cd` `KnnArm` dispatch **without the weighted arm**, the `heap()` helper, the heap-phase fields and the `kstop_levels` counter.
- **New in `native_bench`:**
  - `FLOW_BENCH_CLASSES` (default **2**, so the existing certified stages behave as before).
  - `FLOW_BENCH_CELLS_OUT`: an opt-in, untimed dump of each arm's class-by-distance cells for the oracle check.
- **New tests:** `rust/flow_index/tests/kstop.rs`. These are the k-stop tests from `tests/kstop_weighted.rs` @ `60dc3ad` without Bw, plus:
  - CESNET-width cases: 22–120 features, including 31/32, 63/64/65, 111 and 120, which covers up to 7 counter planes;
  - near-twin queries;
  - k/r points such as (5, d/8) and (100, d/2);
  - a test that every bitmap arm's cells equal the packed histogram's up to each cutoff.

**Not ported:**
- `flow_distributed`/`service.rs` backends.
- `weighted_knn.rs`.
- `stage_real_reference.py` and `rust_heap_profile.py`.
- The factorial sweep harness (`rust_distributed_bench.py --sweep`). It is hard-wired to the CIC workload: 57 features, r ≤ 57, benign/adware labels and replicated staging. Its design (one configuration per fresh process; r and k sweeps) and its crossover rule (from `factorial_report.py`: "between the last point where X wins and the next where it loses, by median") are reimplemented in `experiments/cesnet_tls22_knn_bench.py`.

**Verification:**
- `cargo test --release`: all suites pass, including the 5 new `kstop` tests.
- `python -m unittest tests.test_cesnet_tls22`: 9 tests pass, including the new oracle test.
- `drift_detection/test_drift_psi.py`: 20/20.
- The full Python `unittest discover` suite was not run, following the user's focused-tests rule.

## 3. Experimental configurations

**Host and environment:**
- Existing Colima VM: aarch64, 6 vCPU, 8 GiB, Linux 6.8, cgroup v2, THP `madvise`, swap 0, on an Apple M2 (16 GB).
- One container per benchmark sweep, capped at 3 GiB. **Every trial is a fresh worker process.**
- 4.5 GiB free-memory guard before every trial (VM-wide); 2 GiB sampled RSS watchdog.
- One thread. rustc 1.100.0 `--release`, no RUSTFLAGS.
- Binaries: `native_bench` `fe8a0d9b…` (timing) and the `profile-alloc` build `b79802ea…` (heap only). Source hashes are in `evidence/m4q_20261128/provenance.json`; the base is HEAD `3dc623c` plus the uncommitted changes listed above.

**Per trial:**
- Load, then build, then one untimed 200-query warmup.
- Then **1,500 evaluation queries** in 200-query windows: these give throughput (queries/s) and amortized latency.
- Then **256 individual one-query calls**: these give per-query p50/p95/p99 latency.
- Every single-query answer must equal its window answer.

**Repetitions and order:**
- **3 repetitions** per (arm, k, r). Arm order is shuffled per repetition with a fixed seed.
- Reported values are the median, with min–max.
- Configurations run one after another, so absolute queries/s can drift with host load between configurations. **Speedups are computed within a configuration**, where the arms are interleaved.

| Run | FS | Size | Configurations | Trials |
| --- | --- | ---: | --- | ---: |
| pilot | A, B | 100K | Calibrated grids: k ∈ {1, 5, 10, 50, 100} × 5 radius levels (23 and 25 after removing duplicate radii) | 720 |
| refine | A, B | 100K | A: k ∈ {1, 10, 100} × r ∈ {6, 10, 16}. B: k ∈ {1, 10, 100} × r ∈ {45, 55, 65, 80, 95} | 360 |
| main | A, B | 1M | Calibrated 1M grids, k ∈ {1, 10, 100} (12 and 15 configurations) | 405 |
| refine | A, B | 1M | A: k = 10 × r ∈ {6, 10, 16}. B: k = 10 × r ∈ {45, 55, 65, 80, 95}; k ∈ {1, 100} × r ∈ {65, 80} | 180 |
| smoke | A, B | 100K | 2 configurations each, 1 repetition | 20 |
| heap | A, B | 1M | k = 10, r ∈ {tight, F}, `profile-alloc` binary, 1 repetition | 20 |

At 1M only k ∈ {1, 10, 100} were run, to bound the wall time (the 1M sweeps took 58 minutes). At 100K, k = 5 and k = 50 behaved like their neighbors.

## 4. Dataset and query preparation

**Data source:**
- The existing M2 stage. Nothing was downloaded again, and the reference is the nested hash-ranked W-2021-40 sample.
- The 100K and 1M references are prefixes of it: **independent rows, no replication, duplicates kept**.
- Every arm reads the same `{N}_reference.npy` (int8 bins, complete, at most 10 bins).

**Features:**
- FS-A has 22 features and FS-B 111, binned with the existing decile edges.
- `APP`/`CATEGORY` are not used. The arms run with **one class** (all labels 0), so a "vote" is the tie-inclusive neighbor count.
- Labels never enter the distance.

**Queries:**
- The 2,000 staged W-2021-41 query rows come from a different week from the reference, so they are disjoint from it.
- They are split into **500 calibration queries** (used only to derive radii) and **1,500 evaluation queries** (used for timing and correctness). The two sets don't overlap.

**Distance:**
- The number of query-valid features whose bin differs. Every query is complete, so valid = F.
- The valid radius range is 0..F: FS-A 0..22, FS-B 0..111. The earlier 0..57 range was not reused.

**Radius grid:**
- For each k, the radii are the q10 / q25 / q50 / q90 quantiles of the calibration queries' exact k-th-neighbor distance d_k. These are labeled very tight / tight / medium / broad. **Very broad** is r = F, which is unbounded (pure tie-inclusive kNN).
- Duplicate radii were merged; the labels are kept in `points.csv`.

| d_k quantiles (q10 / q50 / q90), calibration queries | k = 1 | k = 10 | k = 100 |
| --- | --- | --- | --- |
| FS-A, 100K | 0 / 1 / 2 | 0 / 2 / 3 | 1 / 3 / 4 |
| FS-A, 1M | 0 / 0 / 1 | 0 / 1 / 2 | 0 / 2 / 3 |
| FS-B, 100K | 0 / 6 / 22 | 2 / 13 / 30 | 5 / 19 / 37 |
| FS-B, 1M | 0 / 3 / 18 | 1 / 7 / 24 | 2 / 13 / 30 |

FS-A's neighbors are extremely close because binned rows repeat (only 33.7% are distinct at 1M). At 1M, an r = 0 query returns **164 rows on average**, all exact duplicates, even at k = 1. The tie-inclusive semantics keep them all.

## 5. Correctness

**Oracle:**
- `distance_histogram` in `experiments/cesnet_tls22_knn_bench.py`: direct NumPy comparisons of every query against every reference row, sharing no code with any arm.
- Vote rule: count all rows with d ≤ min(r, first d with #rows(≤ d) ≥ k).
- It equals the repository's existing `rust_native_stage.knn_oracle` on a 40-query subset at both sizes and on random duplicate-heavy fixtures (tests).

**Per trial:**
- **Every repetition:** the arm's vote for each of the 1,500 queries equals the oracle.
- **Repetition 0:** the arm's own class-by-distance cells equal the oracle histogram for distances 0..cutoff of each query. This verifies the multiset of neighbor distances, tie inclusion at the cutoff, radius inclusion (radii are observed distances, so boundary rows exist) and multiplicity (duplicate rows counted separately).
- **Results: 1,685 / 1,685 timed trials exact; 20 / 20 heap trials exact; 595 / 595 cell checks exact** (575 timed repetition-0 trials plus 20 heap trials).

**What is not verified:**
- **Neighbor identities.** None of these arms produces neighbor identities; their output contract is per-class counts.
- Identity-level exactness would need an identity-returning arm. **None exists, so none was substituted.**

**k-stop correctness on CESNET widths:**
- The stopping rule is: stop at the first level d where the running total ≥ k, or d ≥ min(r, valid).
- It is exact because every level up to the stop is counted in full, so the cutoff level's ties are included. The counters are exact for up to 2^planes − 1 matches: 7 planes give 127 ≥ 111.
- Covered by `tests/kstop.rs` (22–120 features) and by the cell checks above.

## 6. FS-A results (22 features)

Speedups are median queries/s over B; B is in queries/s. The "Ck levels" column is the mean distance levels evaluated per query.

| N | k | r (level) | B q/s | C | D | Ck | Dk | Ck levels |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100K | 1 | 0 (very tight/tight) | 4,835 | 6.13 | 6.23 | 5.89 | 5.91 | 1.00 |
| 100K | 1 | 2 (broad) | 4,721 | 4.40 | 4.35 | 5.30 | 5.28 | 1.64 |
| 100K | 1 | 22 (very broad) | 3,780 | 1.32 | 1.37 | 6.59 | 6.62 | 1.67 |
| 100K | 10 | 0 (very tight) | 4,823 | 6.03 | 6.22 | 5.89 | 5.83 | 1.00 |
| 100K | 10 | 3 (broad) | 4,566 | 3.83 | 3.77 | 4.66 | 4.63 | 2.50 |
| 100K | 10 | 22 (very broad) | 3,759 | 1.35 | 1.35 | 5.66 | 5.69 | 2.55 |
| 100K | 100 | 1 (very tight) | 4,805 | 5.08 | 5.14 | 4.91 | 4.95 | 1.95 |
| 100K | 100 | 22 (very broad) | 3,529 | 1.10 | 1.32 | 4.47 | 4.99 | 3.78 |
| 1M | 1 | 0 (very tight–medium) | 463 | 6.39 | 6.38 | 5.91 | 6.12 | 1.00 |
| 1M | 1 | 22 (very broad) | 373 | 1.27 | 1.33 | 6.97 | 7.16 | 1.29 |
| 1M | 10 | 0 (very tight/tight) | 477 | 6.20 | 5.86 | 5.85 | 5.87 | 1.00 |
| 1M | 10 | 2 (broad) | 468 | 4.38 | 4.22 | 5.20 | 5.23 | 1.74 |
| 1M | 10 | 16 | 375 | 1.75 | 1.76 | 6.46 | 6.47 | 1.78 |
| 1M | 10 | 22 (very broad) | 374 | 1.33 | 1.33 | 6.47 | 6.52 | 1.78 |
| 1M | 100 | 0 (very tight) | 476 | 5.08 | 6.24 | 5.35 | 5.59 | 1.00 |
| 1M | 100 | 3 (broad) | 460 | 3.84 | 3.86 | 4.66 | 4.68 | 2.51 |
| 1M | 100 | 22 (very broad) | 373 | 1.22 | 1.31 | 5.71 | 5.68 | 2.56 |

**Per-query latency at 1M, k = 10** (p50 / p95, ms):

| Arm | r = 0 | r = 22 |
| --- | --- | --- |
| B | 2.13 / 2.25 | 2.75 / 2.89 |
| C | 0.34 / 0.43 | 1.95 / 1.99 |
| Ck | 0.36 / 0.43 | 0.43 / 0.52 |

- **C vs B:** no crossover on FS-A. C stays above 1.1× even at r = F, because there are only 23 levels and 5 counter planes.
- **B's radius effect:** B dips sharply at r = 10, to 147 q/s at 1M and about 1,500 at 100K, which makes C 5.6–6.3× and Ck 10–16× there. That is **B's own slowdown**, not a bitmap gain.
  - When r is below the valid-feature count, B's inner loop takes a per-row `if d < width` branch (`knn.rs:1097-1101`).
  - It is unpredictable when about half the rows fall within r, which happens near the median distance.
  - When r ≥ F, the loop is branch-free.
  - That explanation comes from the code; it was not measured with hardware counters.
- The full grids, including k = 5 and k = 50, are in `evidence/m4q_20261128/reports_*/points.csv`.

## 7. FS-B results (111 features)

| N | k | r (level) | B q/s | C | D | Ck | Dk | Ck levels |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100K | 1 | 0 (very tight) | 1,768 | 3.99 | 4.07 | 4.04 | 4.09 | 1.00 |
| 100K | 1 | 6 (medium) | 1,762 | 2.92 | 2.95 | 3.20 | 3.22 | 5.16 |
| 100K | 1 | 22 (broad) | 1,678 | 1.79 | 1.79 | 2.72 | 2.73 | 9.72 |
| 100K | 1 | 65 | 1,339 | 1.04 | 1.03 | 3.23 | 3.24 | 10.49 |
| 100K | 1 | 80 | 1,490 | 0.77 | 0.77 | 2.90 | 2.93 | 10.49 |
| 100K | 1 | 111 (very broad) | 1,647 | 0.54 | 0.55 | 2.67 | 2.71 | 10.49 |
| 100K | 10 | 2 (very tight) | 1,734 | 3.58 | 3.65 | 3.57 | 3.69 | 2.89 |
| 100K | 10 | 13 (medium) | 1,736 | 2.21 | 2.25 | 2.55 | 2.56 | 10.21 |
| 100K | 10 | 30 (broad) | 1,463 | 1.69 | 1.70 | 2.57 | 2.57 | 14.90 |
| 100K | 10 | 65 | 1,350 | 1.03 | 1.02 | 2.66 | 2.67 | 15.57 |
| 100K | 10 | 80 | 1,522 | 0.78 | 0.78 | 2.36 | 2.41 | 15.57 |
| 100K | 10 | 111 (very broad) | 1,638 | 0.55 | 0.54 | 2.23 | 2.23 | 15.57 |
| 100K | 100 | 5 (very tight) | 1,712 | 3.02 | 3.14 | 3.10 | 3.18 | 5.81 |
| 100K | 100 | 37 (broad) | 1,205 | 1.71 | 1.73 | 2.55 | 2.48 | 20.83 |
| 100K | 100 | 111 (very broad) | 1,634 | 0.54 | 0.53 | 1.87 | 1.87 | 21.44 |
| 1M | 1 | 0 (very tight) | 176 | 3.64 | 3.80 | 3.64 | 3.80 | 1.00 |
| 1M | 1 | 18 (broad) | 290 | 1.64 | 1.12 | 2.42 | 2.56 | 6.96 |
| 1M | 1 | 65 | 235 | 0.92 | 0.90 | 2.62 | 2.79 | 7.58 |
| 1M | 1 | 111 (very broad) | 278 | 0.53 | 0.52 | 2.48 | 2.39 | 7.58 |
| 1M | 10 | 1 (very tight) | 305 | 3.26 | 3.43 | 3.31 | 3.32 | 1.91 |
| 1M | 10 | 7 (medium) | 303 | 2.34 | 2.45 | 2.44 | 2.70 | 5.84 |
| 1M | 10 | 24 (broad) | 284 | 1.57 | 1.51 | 2.25 | 2.21 | 10.54 |
| 1M | 10 | 45 | 204 | 1.37 | 1.34 | 2.97 | 2.86 | 11.20 |
| 1M | 10 | 55 | 234 | 1.14 | 1.06 | 2.63 | 2.68 | 11.20 |
| 1M | 10 | 65 | 199 | 1.06 | 0.97 | 2.78 | 2.99 | 11.20 |
| 1M | 10 | 80 | 255 | 0.71 | 0.74 | 2.34 | 2.30 | 11.20 |
| 1M | 10 | 111 (very broad) | 277 | 0.52 | 0.53 | 2.09 | 2.28 | 11.20 |
| 1M | 100 | 2 (very tight) | 288 | 2.93 | 2.89 | 2.94 | 2.81 | 2.89 |
| 1M | 100 | 13 (medium) | 236 | 2.35 | 2.23 | 2.73 | 2.64 | 10.23 |
| 1M | 100 | 30 (broad) | 252 | 1.51 | 1.47 | 2.35 | 2.06 | 14.94 |
| 1M | 100 | 65 | 235 | 0.97 | 0.96 | 2.41 | 2.42 | 15.62 |
| 1M | 100 | 111 (very broad) | 200 | 0.53 | 0.52 | 1.59 | 2.02 | 15.62 |

All five arms ran at every point. The full grids are in `points.csv`.

**Per-query latency at 1M, k = 10** (p50 / p95, ms):

| Arm | r = 1 | r = 111 |
| --- | --- | --- |
| B | 3.37 / 3.78 | 3.85 / 4.04 |
| C | 0.98 / 1.22 | 6.71 / 8.47 |
| Ck | 0.98 / 1.12 | 1.56 / 2.97 |

- **Timing variability:** spread is higher at 1M than at 100K. Most points are within 30% min–max, but a few broad-radius points reach 40–95%, for example B at k = 100, r = 80. Treat single-point ratios within about ±10% as ties.
- **Very tight FS-B at 1M:** the absolute B throughput at k = 1 (176 q/s) is lower than at k = 10 (305 q/s). Those configurations ran at different times. The within-configuration speedups are the robust comparison.

## 8. Radius / k crossover analysis

| Comparison | FS-A, 100K | FS-A, 1M | FS-B, 100K | FS-B, 1M |
| --- | --- | --- | --- | --- |
| C vs B | C wins at every r (≥ 1.10×) | C wins at every r (≥ 1.22×) | C loses between r = 65 and 80, for k = 1, 10, 100 | Loses between 65 and 80 (k = 10); between 18 and 65 (k = 1, 100), with C/B = 0.92–0.97 at r = 65 |
| D vs B | Same as C | Same as C | Same as C | Same as C, ±1 grid point |
| Ck vs B | Never loses (4.0–16.1×) | Never loses (4.7–16.4×) | Never loses (1.84–4.04×) | Never loses (1.59–3.64×) |
| Ck vs C | C ≤ 7% faster at r = 0; Ck faster from r = 1–2 on | Same | Equal up to r ≈ 2–5; Ck faster beyond | Same |

**Mechanism.** Both C and B ignore k:
- C always evaluates min(r, F) + 1 equality-mask levels. Its cost grows with r.
- B computes every row's distance at fixed cost, apart from its own branch effect.

So the C/B crossover is a **radius** threshold, essentially independent of k. On FS-B it sits at **r ≈ 65 of 111** at both sizes. On FS-A it would fall beyond F = 22, so it doesn't exist.

**k changes the picture only through early termination.** Ck's work is (cutoff + 1) levels, and the cutoff is ≈ d_k: it grows with k and shrinks with N. Ck's advantage over B is largest for small k and FS-A, and smallest for k = 100 at FS-B's unbounded radius (1.59× at 1M).

## 9. Bitmap vs color (C vs D, Ck vs Dk)

| Ratio (geometric mean over all points) | FS-A, 100K | FS-A, 1M | FS-B, 100K | FS-B, 1M |
| --- | ---: | ---: | ---: | ---: |
| D / C | 1.025 (0.94–1.21) | 1.017 (0.94–1.23) | 1.010 (0.98–1.11) | 0.975 (0.68–1.10) |
| Dk / Ck | 1.008 (0.84–1.12) | 1.021 (1.00–1.10) | 1.012 (0.97–1.14) | 1.015 (0.84–1.27) |

The extremes are single noisy points. For example, D/C = 0.68 at FS-B 1M, k = 1, r = 18, where the spread is 60%. The crossover detector's frequent D-vs-C "flips" are noise around 1.0.

**Why colors cannot speed up this query path:** D maps several tokens to one bitmap, but the query still adds that bitmap once for each matching token, preserving multiplicity. So D performs the same number of additions as C. A weighted addition (add a shared bitmap once with weight w) is **not implemented**. Even if it were, only 3 of 103 (FS-A) and 28 of 487 (FS-B) tokens share a list, so at most about 1 of 22 or 1 of 111 additions per query could be saved.

**Build and size at 1M** (kNN layouts with 1 class; bytes include labels or the class mask):

| Set | Arm | Build | Persistent bytes |
| --- | --- | ---: | ---: |
| FS-A | B | 44 ms | 17.00 MB |
| FS-A | C | 72 ms | 13.00 MB |
| FS-A | D | 139 ms | 12.63 MB |
| FS-B | B | 198 ms | 57.00 MB |
| FS-B | C | 398 ms | 61.00 MB |
| FS-B | D | 713 ms | 57.50 MB |

- D's only advantage is size: 2.9% (FS-A) and 5.7% (FS-B) smaller than C.
- It pays for that with a 1.8–1.9× longer build.

## 10. Ordinary vs early-termination bitmap (C vs Ck, D vs Dk)

| Ck / C (geometric mean over all points) | Mean | Range | Points where Ck is faster |
| --- | ---: | --- | ---: |
| FS-A, 100K | 1.66 | 0.95–5.0 | 81% |
| FS-A, 1M | 1.72 | 0.93–5.5 | 80% |
| FS-B, 100K | 1.84 | 1.00–4.9 | 97% |
| FS-B, 1M | 1.86 | 0.98–4.7 | 92% |

- Ck loses only at r = 0 and r = 1, by at most about 7%. There is no level to skip, and Ck pays for pass 1 keeping all planes plus a second pass.
- Its gain grows with r − d_k, the levels it skips.
- Dk vs D behaves the same way.
- **Ck is the most consistent arm.** It beats B at all 39 configurations measured at 1M and all 72 at 100K. Its geometric-mean speedup over B is 2.6× (FS-B) and 5.6–6.1× (FS-A).

**Secondary memory measurements.** These come from the counting allocator, 1M, k = 10, run in separate `profile-alloc` processes:
- **Build temporaries:** 0 bytes for every arm. The build peak equals the final index heap, which equals `persistent_bytes`.
- **Query heap peak:** at most 0.2 MiB for B, C and D. Ck and Dk use 0.6–1.0 MiB, because they keep all counter planes per query.
- **Process VmHWM:** 44–48 MiB (FS-A) and **213.6 MiB for every arm** (FS-B). That is set by loading the input: 28.6 / 113.6 MiB of decoded input plus the loader copy. The index is not the main term, consistent with M1–M3.

## 11. Limitations

- **Single host.** The measurements come from one aarch64 VM on a shared laptop: no CPU pinning, and other sessions may run on the host. The repetition spread is reported; single-point ratios within ±10% are ties. x86 hosts, AVX2 popcount and other caches may move the crossover radius.
- **One class.** All runs use one class, i.e. neighbor counting. The bitmap extraction cost scales with the number of classes (one popcount per class per level); B's does not. With the 21 categories or 191 services as vote classes, C and D would slow relative to B. This is untested.
- **No neighbor identities.** Identities are not verified, because no arm returns them (§5).
- **Workload.** The queries come from W-2021-41 and the reference from W-2021-40. No temporal-drift claim is made. FS-A's tiny neighbor distances come from binning-induced duplicates in XS (33.7% distinct), whose sampling method is undocumented.
- **B's per-row branch.** B's radius-dependent slowdown (a per-row branch when r < F) inflates bitmap speedups at mid radii (FS-A r = 10; FS-B r ≈ 35–65). A branch-free B was not built, because the baseline was to be preserved. The crossover estimate at r ≈ 65 is therefore conservative for B: it is measured against B's slower path.
- **Grid density.** 1M ran only k ∈ {1, 10, 100}. The crossover is bracketed by grid points (e.g. 65–80), not located exactly.
- **D's query path** adds shared bitmaps per token. Weighted color addition is not implemented, so "color doesn't help" refers to this implementation.
- **Raw trials** are kept outside Git, under `~/data/cesnet-tls22/m4q/runs/`.

## 12. Recommendations for the next experiment

1. **Don't pursue color classes for query speed.** On two independent datasets they give no measurable speed or meaningful size benefit.
2. **Use Ck as the bitmap arm in any further exact-kNN work.** It dominates C and beats packed B everywhere tested.
3. **Smallest next experiment that could change a conclusion: a class-count sensitivity run at 1M.** Run B, C and Ck with 21 `CATEGORY` and 191 `APP` vote classes, at three radii per FS (tight, crossover, F). This is about 30 minutes with existing code: set `FLOW_BENCH_CLASSES` and write `labels_N.npy` from the separate label file. It tests whether the bitmap advantage survives realistic classification votes, where extraction cost scales with classes.
4. **Optional baseline fairness check:** a branch-free variant of B's bounded-radius histogram loop as a separate arm, leaving B unchanged. It would show how much of the mid-radius speedup is B's branch cost.
5. **Keep Bw (weighted row deduplication) as its own hypothesis.** FS-A's 66% duplicate rows suggest it could matter for throughput too, but it was outside this experiment.

## Reproduce

All commands run from the repository root. Outputs go under `~/data/cesnet-tls22/m4q`, and output directories must be new.

```sh
D=~/data/cesnet-tls22; R=experiments/cesnet-tls22/run_in_vm.sh
docker run --rm -e CARGO_TARGET_DIR=$D/rust-target -v "$PWD":/repo:ro -v $D/rust-target:$D/rust-target \
  -w /repo/rust/flow_index rust:1.100.0-bookworm sh -c 'cargo test --release --locked --offline &&
  cargo build --release --locked --offline --bin native_bench'
$R experiments.cesnet_tls22_knn_bench stage $D/runs/m2_stage $D/m4q/stage_100k --sizes 100000
$R experiments.cesnet_tls22_knn_bench grid $D/m4q/stage_100k --fs B --size 100000          # and --fs A
$R experiments.cesnet_tls22_knn_bench bench $D/rust-target/release/native_bench $D/m4q/stage_100k \
  $D/m4q/runs/NEW_RUN --fs B --size 100000 --reps 3 [--configs 10:65 10:80]
$R experiments.cesnet_tls22_knn_bench report $D/m4q/runs/RUN ... --out $D/m4q/reports/NEW
$R experiments.cesnet_tls22_knn_bench plot   $D/m4q/runs/RUN ... --out $D/m4q/reports/NEW_PLOTS
```
