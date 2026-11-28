# Local research follow-ups: factorial sweeps, k-aware bitmap extraction, weighted row deduplication, a real reference and heap phases

**Status (2026-11-28, branch `experiment/local-research-followups`):** implemented and verified for exactness on
synthetic fixtures (Rust and Python, independent scalar oracles) and on the certified 4K stage (a 72-trial smoke
run on one shared laptop, below). **Not yet benchmarked** at 16K/30K, on the 60K real reference, or on AWS. Arms
A–D, their defaults, the harness defaults and every archived result are unchanged; the new arms are opt-in. The
EC2 handoff is [AWS follow-ups handoff](../plans/aws-followups-handoff.md).

The work answers four weaknesses of the current evidence: the tight and broad endpoints change k and the radius
together, so no crossover is located; C/D lose at broad radius because extraction evaluates every distance level;
the reference repeats rows heavily and no arm uses that; and every population above 30K is a whole copy of 30K.
Measured peak RSS also reflects input decoding rather than the index ([aws-rust.md](aws-rust.md)).

## Contract (unchanged)

Distance is the number of a query's valid features whose bin differs (missing query values are ignored, an
out-of-vocabulary bin always mismatches, references must be complete). A configuration `(k, r)` keeps rows with
distance `<= r`, takes the k-th smallest eligible distance (or the largest when fewer than k are eligible) and counts
**every** row at or below it per class, boundary ties included. Every new arm must reproduce these votes exactly; the
harnesses compare the full `[configuration, query, class]` vote array before a record is written.

## 1. Factorial k / radius sweeps

**Hypotheses.** (a) The C/B compute crossover is a radius `r*` at fixed k: C's extraction cost grows with the
number of distance levels while B's scan is nearly radius-independent. (b) The communication crossover is a `k*` at
fixed radius: TOP1 (A) replies grow with k plus boundary ties, HST1 (B, C, D, Bw) replies do not depend on k (their
size depends on the radius, the occupied cells and the counter width of `rows / W`).

**Design.** One configuration per run, because one run with several configurations is a single scan:

* radius sweep at k = 1: `r = 0, 1, 2, 3, 5, 8, 13, 21, 34, 57` (57 = no radius bound);
* k sweep at r = 57: `k = 1, 2, 4, …, 512, 1000`; `(1, 57)` belongs to both and runs once.

`rust_distributed_bench bench --sweep r k` schedules every point for every arm and W in the existing rotated order,
with the existing oracle (`votes(base_cells × copies, [(k, r)])`). Sweep points are also accepted by `--grids`
under their names (`k1r0` … `k1000r57`), which is how `scripts/aws_rust_bench.sh` can run them as fresh-worker TCP
epochs without changes. `python -m experiments.factorial_report RUN_DIR … --out NEW_DIR` writes `points.csv`
(median, min and max q/s over repetitions, batch p50/p95, request/response bytes per query, coordinator reduce time,
summed and slowest-shard worker compute, k-stop levels) and `report.md` with the located crossovers.

**What each arm's cost depends on** (from the code): B and Bw scan every (distinct) row once and ignore k; C/D
accumulate once and then evaluate `min(r, valid) + 1` distance levels (k-stop arms stop earlier); A pushes every row
into a bounded top-k buffer, so its work and TOP1 bytes depend on k and ties.

**Limitations.** On replicated populations, `c` whole copies make `(k, r)` equal `(ceil(k / c), r)` on the 30K base,
so selectivity differs across N at a fixed k; sweeps at 30K (certified) and on the real reference avoid this.
Response bytes are deterministic functions of the data (identical on any host); timings are not.

## 2. Opt-in k-aware bitmap extraction (Ck, Dk)

**Baseline (unchanged).** For each 1,024-row block, C/D add the query's posting bitmaps into carry-save bit-sliced
counters, then for every distance level `d = 0 … min(r, valid)` build an equality mask from the counter planes, AND
it with each class mask and popcount (`rust/flow_index/src/bitmap_knn.rs`, `histogram`). At broad radius that is 58
levels per block; the 1000th neighbour of the certified queries lies at a median distance of 13.

**Change** (`BitmapKnnIndex::histogram_kstop`, `retrieve_many_kstop`). Pass 1 keeps every block's counter planes for
the query (`planes × words` u64: 6 × 469 words ≈ 22 KB at 30K, ≈ 720 KB at 960K). Pass 2 runs distance-major: level
`d` is counted over all blocks and added to a running total, and the loop stops after the first level at which every
configuration is settled, i.e. the running total has reached its k (so its tie-inclusive cutoff is at or below `d`)
or `d >= min(r, valid)`. Postings are still added with full multiplicity, so the counter planes are the baseline's.

**Exactness.** Cells up to every configuration's cutoff are computed exactly; cells above the stopping level are
left zero, so the result is a *vote-sufficient* histogram, not a full one. The vote extraction (`Histogram::votes`)
reads only the prefix up to each configuration's cutoff and finds the cutoff on that exact prefix (a configuration
whose total never reaches k before its radius gets the radius, as in the baseline). Over disjoint shards each shard
stops on its own running total, which never exceeds the global total, so every shard stops at or after every
global cutoff and the coordinator's sum of truncated histograms is exact up to the global cutoffs. Do not reuse
k-stop cells for other configurations.

**Wiring.** `flow_distributed --backend Ck|Dk` (direct and TCP; HST1 frames, so the coordinator is unchanged;
direct mode records `kstop_levels`), `native_bench worker knn bitmap-histogram-kstop|color-bitmap-histogram-kstop`.

**Tests.** `rust/flow_index/tests/kstop_weighted.rs` compares against a scalar oracle (direct comparisons, full sort,
per-class counts) on 160 random fixtures with heavy duplication, 1–4 classes, missing, out-of-vocabulary and
all-missing queries, radii −1 … F+4 and k up to N+5, each configuration alone and as a grid; summed shard
histograms; and the level counts. Injected faults (stopping one level early on k, or on the radius) fail the tests.
`tests/test_local_followups.py` runs Ck/Dk over real TCP (1 and 3 workers) and in direct mode against `knn_oracle`.

## 3. Weighted row deduplication (Bw)

**Insight.** Tie-inclusive votes depend only on the per-query `(class, distance)` cell counts, and every copy of a
vector is at the same distance from a query. The certified 30K reference holds 15,480 distinct vectors, 16,240
distinct `(vector, label)` pairs and 760 vectors with both labels. Scanning each distinct row once and adding its
multiplicity yields identical cells, ties included. No genomic colored-index design targets this row-axis redundancy.

**Change** (`rust/flow_index/src/weighted_knn.rs`, `WeightedKnnIndex`). Two layouts, both with a separate
multiplicity per class:

* `Layout::Pairs` (default, arm `Bw`, `weighted-histogram`): one packed row per distinct `(vector, label)` pair with
  its label and u32 count; accumulation is B's (`cells[label][d] += count`).
* `Layout::Vectors` (`weighted-histogram-vectors`, native only): one row per distinct vector with a count per class;
  fewer rows but `classes` additions per row. Kept for comparison: it was slower than B in the smoke run.

Each TCP worker deduplicates only its own shard and sends ordinary HST1 cells; sums stay exact.

**Caveat.** The gain is proportional to real duplication. Replicated populations (2–32 whole copies) are 59×
redundant by construction at 960K, so **Bw must not be reported on replicated populations**; use the certified 30K
reference and the real reference (section 4). Weighted A (partition) and weighted bit-sliced counting for C/D are not
implemented.

## 4. Independent real reference (60K)

`experiments/stage_real_reference.py` draws a larger **real** reference instead of copies:

* **Population.** Benign2015/16 ("bold") and adware flows of replay-group captures whose package identity has the
  frozen role `reference` or `calibration` in `splits/feature_overlap_feasibility.json`: 143 captures (131 benign,
  12 adware APKs in 8 families), 99,242 benign and 44,204 adware flows available. The certified queries come from
  `evaluation`-role packages and `unknown` holds Selfmite, so reference and queries are package-disjoint by
  construction; the script asserts it, and that no final-test capture is selected.
* **Reads** go only through `pipeline.app_partitioning.app_batches` (which refuses reserved captures); the reserve
  override is refused. The dataset, split, app-group and PSI-edge hashes are checked first.
* **Bins** are the frozen PSI edges of the certified workload; rows with a non-finite value are excluded (the count
  is recorded; there are none after cleaning).
* **Sampling** is a seeded fixed-priority reservoir per class over the ordered stream (independent of batch
  boundaries), 54,000 benign then 6,000 adware rows in source order; labels are the true classes.
* **Queries** are the first 2,000 certified queries, so votes are comparable with the 30K campaigns.
* **Outputs** (new directory, never overwritten, not committed): `reference.npy`, `labels.npy`, `counts.npy`,
  `queries.npy`, `sources.npz` (capture index and per-capture ordinal of every row), `captures.json` and
  `manifest.json` (hashes, inputs, seed, code commit and dirty flag, library versions, duplicate statistics).

`audit` re-hashes everything and re-checks the reserve, roles, labels, completeness and queries; `audit --rebuild`
re-streams the dataset and compares every array byte for byte. `rust_distributed_bench prepare-real` stages W = 1,
2, 4 shards with `copies = 1`, computes the oracle by a full rescan (`cells`) and cross-checks it against the
separately coded `rust_native_stage.knn_oracle`; `audit-real` verifies every staged position, row and label.

**Limitations.** Same lab, devices and capture period as the queries; the 30K reference also comes from
reference-role packages, so the two references can share rows (not measured; source IDs of the 30K rows were not
archived). Under the frozen binning at most about 268K distinct vectors exist in non-reserved data. The reference
fraction of benign Benign2015/16 rows used is 54% of what is available, so the draw is not exhaustive.

## 5. Heap by phase (memory)

`native_bench` built with `--features profile-alloc` installs a counting global allocator (requested bytes, not
RSS). Its kNN worker now records:

| Field | Meaning |
| --- | --- |
| `input_heap_bytes` | decoded reference, counts, labels and queries after loading |
| `load_heap_peak_bytes` | peak while loading (includes the npy read-plus-decode transient) |
| `build_temporary_peak_bytes` | construction-only temporaries (`build_heap_peak − index_heap`) |
| `index_heap_bytes` | heap still held after construction: the persistent index |
| `steady_heap_bytes` | live heap before queries; `FLOW_BENCH_DROP_INPUT=1` frees the decoded reference first |
| `query_heap_peak_bytes` | peak above the steady heap while answering (per-call scratch plus returned votes) |
| `retained_scratch_bytes` | query buffers an index keeps between calls (packed arms) |
| `persistent_bytes` | **logical** payload computed from array lengths; not a measurement |

Without the feature the heap fields read `-1` (unavailable), not 0. `experiments/rust_heap_profile.py` runs every
arm in fresh processes, verifies the votes, refuses binaries without the feature and writes `trials.json` and
`heap.md`. `flow_distributed` has no counting allocator; its VmHWM remains dominated by input decoding (two copies
of the int16 reference while parsing), so distributed memory comparisons between arms are still not meaningful.

## Smoke run on the certified 4K stage (correctness, not a benchmark)

72 fresh-process `native_bench` trials (8 arms × tight / broad / grid × 3 runs), all equal to the staged oracle.
Apple M2 MacBook Air shared with other jobs, `profile-alloc` build, 200-query windows; medians of 3. Treat timings
as indicative only: 4K is far below the evaluated sizes, and differences under about 15% are within noise here.

| Arm | Tight p50 ms | Broad p50 ms | Grid p50 ms | k-stop levels / query (grid) | Scanned rows | Index heap KiB | Logical KiB | Build temporaries KiB | Query peak KiB (grid) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A partition | 2.99 | 7.63 | 8.73 | – | 4,000 | 129.1 | 129.1 | 0 | 601.4 |
| B histogram | 2.74 | 2.95 | 2.97 | – | 4,000 | 129.1 | 129.1 | 0 | 102.1 |
| Bw weighted (pairs) | 2.00 | 2.37 | 2.37 | – | 3,027 | 118.5 | 118.5 | 588.0 | 248.6 |
| weighted (vectors) | 2.03 | 3.23 | 3.22 | – | 2,949 | 115.4 | 115.4 | 565.0 | 248.6 |
| C bitmap | 1.09 | 5.13 | 5.24 | (58) | 4,000 | 155.8 | 155.7 | 0 | 203.6 |
| D color bitmap | 1.20 | 5.08 | 5.07 | (58) | 4,000 | 144.4 | 144.4 | 0 | 203.6 |
| Ck bitmap, k-stop | 0.88 | 2.92 | 3.04 | 27.4 | 4,000 | 155.8 | 155.7 | 0 | 203.6 |
| Dk color, k-stop | 0.89 | 2.98 | 3.02 | 27.4 | 4,000 | 144.4 | 144.4 | 0 | 203.6 |

Input heap is 699.9 KiB and its loading peak 922.6 KiB for every arm. What the smoke run suggests, to be confirmed
at 30K and on EC2: k-stop halves the evaluated levels and removes most of C/D's broad-radius loss against B; the
pairs layout scans 24% fewer rows at 4K and is faster than B (at 30K it would scan 16,240 instead of 30,000 rows);
measured index heap equals the logical bytes for these arms; deduplication costs extra build time (hashing).

## Commands

```sh
export PATH=$HOME/.cargo/bin:$PATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cargo build --locked --release --manifest-path rust/flow_index/Cargo.toml --bins
cargo test --locked --release --manifest-path rust/flow_index/Cargo.toml
python3 -m unittest tests.test_local_followups tests.test_rust_distributed tests.test_rust_distributed_bench

# Factorial sweep, certified 30K, direct (W=0) and loopback TCP (bytes are exact on any host; loopback timings are not
# distributed timings). P30 is a package from `scripts/benchmark_rust_distributed.sh prepare --workload … --population 30000`.
scripts/benchmark_rust_distributed.sh bench --input P30 --out results/sweep30k_W0_NEW --sweep r k \
    --arms A B C D Ck Dk Bw --workers 0 --reps 3
scripts/benchmark_rust_distributed.sh bench --input P30 --out results/sweep30k_W4_NEW --sweep k \
    --arms A B --workers 4 --reps 1
python3 -m experiments.factorial_report results/sweep30k_W0_NEW results/sweep30k_W4_NEW --out results/sweep30k_report_NEW

# Independent 60K real reference (reads data-cleaning/output/flows_sorted.parquet through app_batches)
python3 -m experiments.stage_real_reference stage --workload results/flow_retrieval_workload_extended_20261125 \
    --out results/real_reference_60k_NEW
python3 -m experiments.stage_real_reference audit --input results/real_reference_60k_NEW \
    --workload results/flow_retrieval_workload_extended_20261125 --rebuild
scripts/benchmark_rust_distributed.sh prepare-real --reference results/real_reference_60k_NEW --out results/p60k_real_NEW
scripts/benchmark_rust_distributed.sh audit-real --input results/p60k_real_NEW --reference results/real_reference_60k_NEW

# Heap by phase (counting allocator)
cargo build --locked --release --features profile-alloc --manifest-path rust/flow_index/Cargo.toml --bin native_bench
python3 -m experiments.rust_heap_profile rust/flow_index/target/release/native_bench STAGE results/heap_NEW \
    --sizes 4000 16000 30000 --groups tight broad grid
```

Every output directory must be new; the harnesses refuse to overwrite. All Python entry points keep the project's
admission guard (4.5 GiB available) and refuse `CSE542_ALLOW_FINAL_TEST`.

**Resource estimates (local).** 30K direct sweep: 20 single-configuration points × 7 arms × 3 runs ≈ 420 processes,
each under 30 MB and under a second. Real 60K staging: one streaming pass over the 1.6M-row parquet in 2,048-row row
groups, about 0.4 GB peak and 1–3 minutes; `prepare-real` adds a full NumPy rescan (60K × 2,000 queries, about 10–20
s) and about 25 MB of staged shards. Heap profile at 30K: 8 arms × 3 groups, each under 30 MB.
