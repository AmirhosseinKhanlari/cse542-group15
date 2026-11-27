# Native packed kNN and bitmap retrieval (Rust)

**Status:** implemented on `experiment/rust-knn-bitmap` in `rust/flow_index/`, verified byte for byte against the Python reference, and benchmarked natively on 2026-11-26 on the **synthetic** certified workload only (see [Benchmark](#benchmark)). Three methods were added to the [Rust port](rust-port.md):

| Method | Rust | Python reference |
| --- | --- | --- |
| A. Packed histogram kNN | `KnnIndex::retrieve_many(.., Method::Histogram, ..)`, `KnnIndex::histogram`, `Histogram`, `merge_histograms` | `retrieve_many(method='histogram')`, `ClassDistanceHistogram`, `build_histogram`, `build_shard_histograms` in `pipeline/class_distance_knn.py` |
| B. Packed partition kNN | `KnnIndex::retrieve_many(.., Method::Partition, ..)`, `TopK` | `retrieve_many(method='partition')`, `TopK` |
| Shard codec | `knn_wire::Frame` | `pipeline/knn_wire.py` |
| C. Ordinary bitmap index | `BitmapIndex` (`AnyIndex` arm `bitmap-opt`) | `BitmapIndex` layout and `OptimizedBitmapIndex` scoring in `pipeline/{bitmap_indexing,optimized_bitmap_indexing}.py` |

The Python reference is commit `09d1243` (tip of `experiment/bitmap-knn`; its `bitmap_indexing.py` is byte-identical to `experiment/bitmap-index` @ `8f6a8ac`). Those branches were only read; nothing was merged. Not implemented, as requested: the combined bitmap histogram kNN (`pipeline/bitmap_histogram_knn.py`), adaptive histogram extraction, color-deduplicated bitmaps, further Mantis optimization, compression and AWS integration. The Python `heap` arm is not ported either (it was only a Python-loop comparator).

## Semantics preserved

**kNN** (both arms, as `docs/developer/class-distance-knn.md`): for a query with `V` non-missing features, the distance to a reference row is the number of those features whose bins differ. A valid but unseen query bin never matches; `-1` is missing; nibble padding is not a feature. For each `(k, radius)`, keep rows within the radius, find the k-th eligible distance (or the largest when fewer than `k` are eligible) and count **every** row at or below it per class, including all boundary ties. Zero eligible rows or zero valid features give zero votes. Radii are clamped to `[-1, D]`; `k` must be a positive `uint32`. References must be complete with at most 15 bins per feature (the packed layout), and labels are one dense class ID per reference position. Output is `[configuration, query, class]` `int64`.

**Bitmap**: the score is the maximum, over references sharing at least one valid feature, of `matches / (valid query features − reference-missing features among them)`. Unseen values stay in the denominator. Padding rows never score. An empty reference, an all-missing query or no positive denominator gives NaN. `Work` traversal and entry counters equal the inverted index's, as in Python. This is the same answer as every other retrieval arm.

## Implementation

### Shared packed distance kernel

Both kNN arms reuse the existing bounded brute-force construction (`BoundedBruteForce`: 16 nibble-coded features per `u64`, `words × rows`, built row by row) and its query kernel. That kernel was factored out of `BoundedBruteForce::packed_block` as `brute::packed_mismatch_tile`, unchanged: XOR, nibble collapse and `count_ones` per word, accumulated into a reusable `query_block × ref_chunk` `u8`/`u16` tile (32 × 2,048 by default). Bounded brute force now calls the same function, and its parity fixtures still pass. Distances are `tile − (D − V)` in integer arithmetic. The tile is consumed and overwritten for the next reference chunk; no query-by-reference matrix is ever formed.

### A. Histogram

Per query in the active block, `C × (R+1)` `u32` cells for the largest requested radius `R`. Each tile row increments `cells[label][distance]`; when `R ≥ V`, the radius test is skipped as in Python. Extraction takes per-class prefix sums once per query; then for every configuration, the first distance whose total reaches `k`, capped at the radius, selects the column of votes. One scan serves the whole `(k, radius)` grid. `KnnIndex::histogram` materializes the `Q × C × (L+1)` counts explicitly (Python `build_histogram`). `Histogram::add`/`merge_histograms` merge disjoint shards exactly (checked addition), and `Histogram::votes`/`knn_counts` evaluate any configuration it covers.

### B. Partition (top-K)

Each query keeps a `TopK` sufficient summary: at most `K` (the largest requested `k`) records `(distance << 32) | class`, plus the per-class count of omitted rows at the current boundary. A full summary filters incoming rows against its boundary: farther rows are skipped, equal rows go straight to overflow, nearer rows are buffered. When the buffer holds `K + max(K, 64)` candidates, `select_nth_unstable(K − 1)` keeps the `K` nearest. It counts the discarded ties at the new boundary and resets the overflow when the boundary falls. This is Python's per-tile `argpartition` logic, amortized over at least `max(K, 64)` candidates per linear-time selection. Retained memory is `O(K + C)` per active query, at most `2K + 64` records. Which tied records survive is unspecified; retained votes plus overflow are invariant. Extraction for one configuration is `O(K + C)`. For a grid, one sort of the retained records and a sweep over the sorted cutoffs (Python `_write_grid`) serves every configuration. `TopK::merge` adds a shard's omitted boundary votes only if its boundary equals the merged boundary, so a summary can be reduced in any order or tree.

### Shards and the codec

`retrieve_many(.., shards)` validates that the slices cover the reference exactly once with one common stride, in any arrival order, as Python `_partition` does. Then, per query block and shard in arrival order, it scans, encodes the local summary with `Frame`, decodes it and merges, as the serial Python simulator does. Contiguous shards borrow the packed words and labels. Strided (interleaved) shards gather each tile's columns into a reusable `words × ref_chunk` buffer, so the kernel still streams contiguous words. Histogram frames are byte-identical to Python. Top-K frames have identical lengths and decode to the same votes, but their record bytes depend on which ties a selection retained, which neither implementation specifies. Writes and reads are bulk, fixed-width loops chosen once per run of values. `RetrievalStats` reports distance, aggregation, extraction, encode, decode and merge times, wire bytes, messages and the largest message.

### C. Bitmap index

Construction makes two streaming passes over the reference: token and missing-feature occurrence flags, then every row's bits scattered straight into the final `n_bitmaps × words` posting and `M × words` missing bitmaps. The persistent arrays (keys, order, dtypes, shapes, zero padding bits) are Python `BitmapIndex.arrays()`. A query collects the row offsets of its valid, known tokens (and of its valid features' missing bitmaps) and sums them into bit-sliced counters (`bitsliced::BlockCounter`), one block of 16 words (1,024 rows) at a time:

- **Carry-save addition:** a pending input per counter level is combined with the next input by one full adder. `n` bitmaps cost about `n` full adders (5 word operations per word) instead of `n` ripple-carry chains through all `P = ceil(log2(D+1))` planes (`2P` operations; 12 at `D = 57`). The branch sequence depends only on how many bitmaps a query adds, so every block of a query takes the same branches.
- **Register blocking:** counters, pending inputs and the block's candidate masks are fixed `[u64; 16]` arrays in registers/L1. There is no planes buffer and no heap scratch beyond two `usize` offset lists of at most `D` entries.
- **Complete references:** the score is the bit-plane maximum (from the most significant plane down, keep the candidates having the bit if any does), masked to the real rows and divided by `V` once. No row is decoded (Python's optimized path).
- **References with missing cells:** a second counter sums the missing bitmaps, each block's 64-row lanes are decoded, and the maximum of `matches / (V − missing)` over positive denominators is compared exactly as a rational and divided once. Division is monotone, so this equals the maximum of Python's per-row `float64` quotients (Python's original exact path).

`BlockCounter`, `block_max`, `decode_lane` and `valid_rows` are the reusable pieces for a later bitmap histogram: the same planes, intersected with equality masks and class masks and popcounted, would give class-distance cells. That combination is deliberately not implemented.

`build_chunk` and `query_word_chunk` are validated and recorded for interface parity. As in the existing port, streaming construction and register-blocked queries have no chunk-sized buffers, so neither setting changes results or allocations.

## Correctness verification

- **Python parity (`experiments/rust_knn_parity.py`, `flow-index parity`):** the exporter imports the reference `pipeline` from a read-only `git archive` of `09d1243`. It first checks that Python's histogram, heap and partition arms agree, then saves inputs, labels and expected outputs. The Rust runner must reproduce each file's dtype, shape and bytes:
  - 71 edge-case groups, 527 variants:
    - every case of the Python suites `test_class_distance_knn.py`, `test_bitmap_indexing.py` and `test_optimized_bitmap_indexing.py`;
    - boundary evictions and resets in three row orders and at five prefix lengths;
    - the global-boundary counterexample with uneven and empty shards in both arrival orders;
    - contiguous and interleaved 1/2/4/8-shard layouts, forward and reversed;
    - ties on several full shards;
    - empty references and query batches;
    - 257 features (wide accumulator) with 300 classes;
    - Python's 300-row wire-size fixture;
    - four randomized cases with duplicates, missing and unseen query bins, grids including `k = 1000` and radius −1/0, and blocks of 3 × 7;
    - bitmaps at 0–257 rows with and without missing cells, chunk settings 1–4,096, all-missing references and wide bins;
    - every rejection.
  - On the synthetic workload at 1,000, 4,000 and 30,000 references (90 variants):
    - kNN votes and wire counters for the 6-configuration grid and each single configuration, direct and over 4 contiguous shards (128 queries);
    - explicit histogram cells;
    - bitmap arrays, scores and `Work` for all 16,000 queries.
  - Result: **0 differences** in 617 variants (1,948 files). The existing 810 index/refinement variants also still pass after the kernel refactor. Exported again under NumPy 2.5.4 / Python 3.14.4 (the edge cases plus the 1,000- and 4,000-row workload: 587 variants, 1,881 files), the Rust outputs are also identical, so NumPy 2's integer-promotion changes do not alter the reference answers.
- **Independent Rust tests:**
  - `tests/knn.rs` compares both arms with a scalar oracle that compares bins directly, sorts eligible distances and counts classes. It runs 250 randomized references with every shard layout and arrival order, and runs the partition arm with selection after every 1, 2 or the default number of excess candidates, so mid-scan boundary drops are exercised. It also covers histogram cells (direct and merged), the Python suite's hand cases, wire sizes, the grouped-boundary codec and invalid frames. Injecting either known-wrong rule failed it: dropping the overflow reset when the boundary falls, or always adding a merged shard's overflow (the local-vote-sum mistake).
  - `tests/bitmap.rs` compares with `BruteForce` at every word boundary (0–320 rows), with missing, unseen and all-missing inputs, and checks zero padding bits, `Work` against the inverted index, and layout bytes that don't depend on chunk settings.
  - `tests/port.rs` now requires `bitmap-opt` to give bit-identical scores to the other seven arms on 400 random references.
  - `bitsliced` unit tests compare carry-save counts and the bit-plane maximum with scalar sums for 0–70 inputs.
  - All pass in release and debug (overflow-checked) builds.
- **Python tests:** `tests/test_rust_knn_parity.py` checks the staging oracle against a scalar oracle. It also runs an export from a `git archive` of the reference commit in a subprocess, then Rust parity on it when a native `flow-index` binary is present; it skips when the commit is not in the clone. In the pinned WSL environment (Python 3.12.16, NumPy 1.26.4) on 2026-11-26, the full suite ran 325 tests: 2 failures and 11 skips. Both failures are Windows-checkout CRLF artifacts (`aws_psi_dev_bench.sh` line endings, and a YAML file WSL's Git sees as modified), unrelated to this change. The drift detector passed 20/20.
- **Benchmark oracles:** every timed trial's full output is compared with a staged oracle before its timings are kept: the workload's certified retrieval scores, and kNN votes from the runner's independent unpacked oracle (`experiments/rust_native_stage.py`). Individual-query answers must equal their batch answers.

```sh
git archive 09d1243 pipeline experiments | tar -x -C /tmp/ref
python3 -m experiments.rust_knn_parity export results/rust_knn_parity_NEW --reference-tree /tmp/ref \
    --workload results/flow_retrieval_workload_extended_20261125 --sizes 1000 4000 30000
cargo run --release --manifest-path rust/flow_index/Cargo.toml --bin flow-index -- parity results/rust_knn_parity_NEW
scripts/rust_knn_parity.sh results/flow_retrieval_workload_extended_20261125 1000 4000 30000   # the same in one step
cargo test --release --manifest-path rust/flow_index/Cargo.toml && cargo test --manifest-path rust/flow_index/Cargo.toml
```

## Benchmark

### Protocol

`experiments/rust_native_stage.py` verifies the workload hash against `workload.json` and `verified.json`. It stages the harness's reference prefixes (`benchmark_flow_retrieval.load`), all 16,000 query appearances, the bin counts and the kNN labels (0 for the first `n − n//10` positions, 1 after, as `experiments/class_distance_knn.py`). It saves two oracles:

- the exact `BruteForce` scores, accepted only if their SHA-256 equals the certificate;
- kNN votes for the 6-configuration grid on the first 2,000 queries, from the kNN runner's independent unpacked oracle.

`native_bench run` then starts one fresh worker process per trial and keeps a trial's measurements only if its full output equals the oracle byte for byte.

- **Arms.**
  - Retrieval: `bounded` (the existing bounded brute force), `bitmap-opt`, and the bounded CSR, color-word and color-direct arms for context.
  - kNN: `histogram` and `partition`, at `k ∈ {1, 128, 1000}` × radius `∈ {5, 57}`, each alone and all six in one scan (`grid`).
  - Sharding: direct and 4 contiguous simulated shards (3 repeats); 1, 2 and 8 shards once each, for communication sizes.
- **Order and repeats:** 3 repeats, with the arm order rotated each repeat; sizes 4,000, 16,000 and 30,000 reference positions. Medians of the 3 trials are reported, except the 1/2/8-shard rows (one trial; byte counts are deterministic).
- **Timing:** one untimed warmup window, then 200-row windows over every query (16,000 for retrieval, 2,000 for kNN). Throughput is queries / total window time. *Amortized* latency is the median window time / 200. *Actual* latency is the median (p50) and p95 of 256 evenly spaced individual one-query calls, the same positions as the existing harness. Construction is timed separately; loading and output writing are excluded. kNN times include extraction of every requested configuration and, when sharded, the serial encode → decode → merge of every shard reply.
- **Memory:**
  - Persistent bytes are the logical `arrays()` payload (kNN labels are reported separately: one `u8` per row).
  - Heap figures come from a counting global allocator: the peak during build above the pre-build heap, the peak during queries above the post-build heap, and the scratch an index retains between calls. These are exact allocation byte counts, not RSS.
  - Process memory is the working set at phase ends, sampled every 5 ms per phase (with a 512 MiB watchdog), and the OS lifetime peak (`PeakWorkingSetSize`). A process pinned to one CPU can starve its own sampler during short phases, so sampled phase peaks can read low or zero; the lifetime peak is exact.
- **Communication:** `wire_bytes` sums the serialized length of every shard reply for every query block (32 queries per frame), including the 24-byte headers. These are simulated replies, not network traffic.

### Host and limitations

- **Host:** Intel Core Ultra 7 155H (16 cores / 22 logical CPUs, hybrid P/E/LP-E), 32 GiB, Windows 11 Home 10.0.26300, Rust 1.98.1 (LLVM 22.1.8), `x86_64-pc-windows-msvc`. Release profile `opt-level = 3`, `codegen-units = 1`.
- **Two builds:**
  - *baseline* (B): no `RUSTFLAGS`; x86-64 baseline target, SSE2, no `popcnt` instruction.
  - *native* (N): `RUSTFLAGS="-C target-cpu=native"`; the worker recorded `sse4.2,popcnt,avx2`.
- **Pinning:** every worker was pinned with `SetProcessAffinityMask` to logical CPU 10 (`--affinity 0x400`; all 846 trials confirmed it). CPUs 10 and 12 were the fastest and most stable in a pre-run probe; CPUs 0–4 were about 1.7× slower and noisy, and CPU 20 (an LP E-core) was slow but steady. No other benchmark or build ran during the campaigns.
- **Synthetic workload only.** The data is `results/brute_memory_workload_synthetic_20261125`, the shape-matched stand-in: 57 features, 316 tokens, no missing reference cells, workload SHA-256 `983b5b83…2d17`. It is **not** CIC-AndMal2017 traffic, and the real archived workload is not on this host. Posting densities, duplicate structure and query neighborhoods differ from the real data, so bitmap/CSR speeds and kNN aggregation costs may differ there. Rerun on the Mac with `scripts/rust_native_bench.sh results/flow_retrieval_workload_extended_20261125` before quoting real-data numbers.
- **The laptop ran on battery** (Windows reported status "discharging", 54%, Balanced power plan). Absolute throughput is therefore likely below a plugged-in run. Comparisons within a build and campaign are matched; cross-host comparisons (for example with the M2 results in the [Rust port guide](rust-port.md#native-results)) are not.
- Three unpaired repeats per cell. Same-work cells still vary by roughly ±10–15%: for example, histogram distance time at 30k ranges 195–257 ms across configurations whose scanning is identical. Differences under about 15% between cells are not reliable.

Raw outputs (Git-ignored, retained locally): `results/rust_native_stage_synthetic_20261126/` (`stage.json` SHA-256 `1bd198ec…fcf729fbc`), `results/rust_knn_bitmap_baseline_20261126/` and `results/rust_knn_bitmap_native_20261126/`. Each holds `plan.txt`, one `trials/<tag>.txt` per verified trial (423 each) and `summary.tsv` of medians; the summary SHA-256s are `2fb05da0…686dc3ce1` (baseline) and `8cfa7982…dc3fa028b1` (native). After the campaigns, two clippy style fixes were made in `native_bench.rs` (a `vec![0; n]` initialization and a type alias); they do not change what is measured.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
python3 -m experiments.rust_native_stage results/brute_memory_workload_synthetic_20261125 results/rust_native_stage_NEW
cargo build --release --manifest-path rust/flow_index/Cargo.toml --bin native_bench
rust/flow_index/target/release/native_bench run results/rust_native_stage_NEW results/rust_knn_bitmap_baseline_NEW --repeats 3 --affinity 0x400
RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path rust/flow_index/Cargo.toml --bin native_bench --target-dir rust/flow_index/target/native
rust/flow_index/target/native/release/native_bench run results/rust_native_stage_NEW results/rust_knn_bitmap_native_NEW --repeats 3 --affinity 0x400
# Options: --suites retrieval,knn,wire  --sizes 4000,16000,30000  --budget-mib 512.  OUT must be new.
```

Choose `--affinity` for the host: one fast, otherwise idle logical CPU. Use a hex mask on Windows and Linux; macOS has no affinity API, so the option is ignored there. Linux reports VmRSS/VmHWM; macOS reports only the lifetime peak.

### Key results (synthetic workload; B = baseline build, N = native build)

**Retrieval scores (separate from kNN; all 16,000 queries).**

- **Bitmap is the fastest arm at every size.**
  - At 30,000 references it answers 70,273 / 89,988 q/s against 8,094 / 13,012 for bounded brute force: 8.7× / 6.9×.
  - At 4,000 it is 6.6× in both builds; at 16,000, 9.3× / 6.3×.
  - Actual one-query latency at 30,000 is 14.8 / 11.8 µs against 121.9 / 74.2 µs.
  - The CSR and color arms reach 2.7k–3.2k q/s at 30,000 in either build.
- **Bitmap costs about a quarter more storage and a slightly slower build.** It keeps 1,187,588 persistent bytes at 30,000 against bounded's 960,228 (+23.7%), and builds in 6.2 ms against 4.7 ms (baseline).
- **Bitmap needs the least query scratch.** Its query heap peak is 8 KB against 72 KB for the bounded brute buffers, and 16–68 KB for the CSR/color arms, whose per-row accumulators grow with the reference. Its build heap peak equals its final index, as for bounded brute force.
- **The native build mostly helps the packed kernel.** Bounded brute force gains 61% at 30,000, because the packed kernel's `count_ones` becomes AVX2 popcounting. The bitmap gains 28%, since it needs no popcount for the maximum. The CSR and color arms change by under 5%.

**kNN (2,000 queries; distance computation is identical for both arms).**

- **The shared packed scan dominates.** It takes 195–257 ms (B) or 119–153 ms (N) per 2,000 queries at 30,000 references.
- **Histogram aggregation** costs 19–21 ms at radius 5 and 40–46 ms at radius 57, independent of `k`.
- **Partition aggregation** costs 35–40 ms for small `k`, 70 ms at `k=128, r=57` and 178 ms at `k=1000, r=57`; extraction adds up to 11 ms for the grid.
- **Direct results at 30,000 (B):**
  - Histogram is faster at `k=1000, r=57` (1.51×) and on the 6-configuration grid (1.76×).
  - It is 1.10–1.18× faster at the other configurations, except `k=1, r=57`.
  - At `k=1, r=57` the two are tied: 7,465 vs 7,515 q/s (B), 9,978 vs 10,413 (N), within noise.
  - The native build widens the large-`k` gap: 1.71× at `k=1000, r=57`, 1.89× on the grid.
- **Reuse:** one grid scan replaced six single-configuration scans 6.4× faster for histogram and 4.2× for partition at 30,000 (direct, baseline).
- **4 simulated shards:**
  - Histogram stays within −14% to +7% of its direct throughput (partly noise); its codec and merge cost 1–4 ms per 2,000 queries.
  - Partition loses about 30% at `k=1000, r=57` and on the grid: codec plus merge cost 83 ms, and decoded summaries raise its query heap peak to 1.4 MB.
- **Memory:** histogram's query heap peak is at most 171 KB. Partition's grows with `k`, up to 616 KB direct (grid, `K = 1000`). Process lifetime peaks are about 11.8–12.1 MiB for every kNN trial at 30,000; the loaded inputs dominate them.
- **Communication (bytes for all 2,000 queries, 30,000 references):** which reply is smaller depends on `k` and the radius.
  - **Partition is smaller at `k=1`:** 8,744 vs 16,903 B (1 shard) and 51,832 vs 83,945 B (8 shards) at radius 5, and 36× smaller at radius 57 (11,824 vs 429,409 B).
  - **Histogram is smaller at large `k`:** at `k=128, r=5` 16,903 vs 34,712 B, and at `k=1000, r=57` 429,409 vs 1,671,938 B (1 shard) or 1,907,387 vs 14,349,858 B (8 shards).
  - **`k=128, r=57` is close to the crossover:** partition is 2.2× smaller at 1 shard but within 5% at 8 shards.
  - **Crossovers:** at radius 5 between `k=1` and 128; at radius 57 between 128 and 1000, as in the Python follow-up on the real workload. No intermediate `k` was measured.
  - Histogram bytes depend only on the radius. A partition reply for the grid equals its `k=1000, r=57` reply, because both summarize `K = 1000, R = 57`.
  - Merging 8 shard replies costs 0.4 ms for histograms and about 80 ms for partition at `k=1000, r=57`.

### Native optimizations: existing and new

The existing optimizations were reused unchanged: nibble-packed features, the contiguous `words × rows` reference scan, `count_ones`, reusable `query_block × ref_chunk` buffers and streaming construction. The new code adds:

- **The shared kernel was extracted, not rewritten.** `packed_mismatch_tile` is the old inner loop. Both kNN arms consume its tile in place, with no distance matrix and a fused missing-count correction.
- **Histogram:** `u32` cells per active query (464 B at `C = 2, R = 57`), with the radius test skipped when `R ≥ V`, and prefix sums once per query for the whole grid.
- **Partition:** a buffered candidate list with amortized `select_nth_unstable` instead of selection per tile, one `u64` key per record (distance and class packed together, so selection compares integers), boundary filtering before buffering, and one sort for grid extraction.
- **Shards:** contiguous shards borrow words and labels; strided shards gather each tile into a reusable buffer. Labels are stored in the narrowest type (`u8` here).
- **Codec:** bulk fixed-width writes and reads. On the 4,000-row grid with 4 shards (partition), encode dropped from 278 to 7.8 ms and decode from 308 to 42 ms, with identical wire bytes. The first version wrote and bounds-checked every value separately.
- **Bitmap:** carry-save bit-sliced counters in register blocks, the bit-plane maximum without decoding, and single-pass streaming construction.

Kernel ablations: three runs each at 30,000 rows on CPU 10, in separate processes before the campaigns (not part of the campaign medians):

| Change (arm) | Variant | q/s at 30,000 |
| --- | --- | ---: |
| Nibble count (bounded brute), baseline build | `count_ones` (kept) | 7,591–7,986 |
| | Python's multiply-sum formula | 5,295–5,484 |
| Nibble count, native build | `count_ones` (kept) | 12,226–12,488 |
| | multiply-sum | 9,204–9,299 |
| Bitmap counter addition, 8-word blocks, baseline | carry-save (kept) | 34,099–44,031 |
| | ripple-carry through every plane | 25,330–28,534 |
| Bitmap block width, carry-save, baseline | 4 words | 25,769–29,424 |
| | 8 words | 34,099–44,031 |
| | **16 words (kept)** | 38,219–49,404 |
| | 32 words | 42,852–44,645 |

At 4,000 rows, 16-word blocks gave 266k–278k q/s against 213k–224k for 32. The multiply-sum formula loses even without hardware popcount because SSE2 has no 64-bit vector multiply, while LLVM's software popcount stays vectorized. Two first attempts at these ablations were discarded, not reported: a ripple variant that accidentally did an environment-variable lookup per addition, and a run in which a shell helper skipped every benchmark.

Not done: SIMD intrinsics (all vectorization is LLVM auto-vectorization of plain loops), multithreading, ablation of the histogram and partition aggregation loops, and allocation-free decoding for the partition codec.

### Remaining bottlenecks and recommendations for a native bitmap histogram

1. **The packed distance scan is most of every kNN query.** It is 83–91% of direct histogram time at 30,000 (for example 195 of 235 ms for the grid, baseline). The retrieval results show the bitmap counter producing the per-row match maximum 6.9–8.7× faster than packed brute force produces per-row distances. A bitmap histogram should therefore replace this scan, not the aggregation.
2. **Reuse `BlockCounter` as is.** For one 1,024-row block it already yields exact match-count planes. A histogram then needs, per distance `d ≤ R`, the equality mask `count == V − d` (`P` AND/AND-NOT operations per word) intersected with each class mask and popcounted. At `R = 57, P = 6, C = 2` that is about 350 mask operations plus 116 popcounts per word, versus about 285 for accumulating 57 bitmaps. Extraction roughly doubles per-word work, but it is still per word (64 rows), not per row as in the packed scan.
3. **Bound the extraction work.** Derive equality masks incrementally from shared prefixes of the planes, stop at `min(R, V)`, and skip distances whose mask is empty across the block. These are the places where the ongoing adaptive-extraction experiment should plug in; none of this is implemented here.
4. **Class masks:** use one `words`-long bitmap per class, built once per index. For contiguous shards, slice them; for strided shards, mask them the way the Python prototype's `restrict` does. Keep labels out of the counters, which must stay label-free.
5. **Partition costs grow with `k`.** Aggregation and merge rise from about 35 ms to 178 ms (direct) and to 83 ms of codec plus merge with 4 shards at `k=1000`. A histogram's cost is independent of `k`, so the bitmap histogram should be compared with partition at large `k` and with tight radii.
6. **Missing reference cells** take the exact decoding path (two counters plus per-row rational comparison). It was verified for correctness but not benchmarked, because the workload is complete. A bitmap histogram for incomplete references needs the joint `(matches, common)` distance, as the Python guide notes.
7. **Batching barely matters on this hardware.** Actual one-query latency is within about ±25% of the amortized per-query time across arms and sizes (14.8 vs 14.1 µs for the bitmap and 121.9 vs 120.4 µs for bounded brute force at 30,000), so per-query work, not per-call overhead, dominates. A batched bitmap kernel would need to share block loads across queries to pay off.

### Full tables

`B / N` is baseline / native build; `q/s` is total queries over total timed window time; single-trial wire rows are one repeat.

#### Retrieval scores: all 16,000 queries

| References | Arm | Persistent B | Build ms B / N | q/s B / N | Amortized µs/query B / N | 1-query p50 µs B / N | 1-query p95 µs B |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | bounded | 128,228 | 0.69 / 0.58 | 45,536 / 69,097 | 22.9 / 14.3 | 16.5 / 12.8 | 16.7 |
| 4,000 | bitmap-opt | 161,220 | 0.97 / 0.68 | 299,070 / 454,793 | 3.3 / 2.2 | 3.7 / 2.8 | 4.0 |
| 4,000 | bounded-inverted | 913,504 | 1.45 / 1.66 | 20,646 / 19,392 | 46.8 / 46.7 | 47.1 / 47.1 | 54.1 |
| 4,000 | bounded-color-word | 722,448 | 2.46 / 2.30 | 22,089 / 22,991 | 41.7 / 41.6 | 41.9 / 42.4 | 46.6 |
| 4,000 | bounded-color-direct | 722,448 | 3.46 / 2.71 | 22,058 / 22,728 | 41.8 / 41.7 | 42.4 / 42.2 | 48.5 |
| 16,000 | bounded | 512,228 | 2.61 / 2.17 | 14,493 / 23,544 | 64.5 / 39.8 | 64.6 / 39.6 | 66.2 |
| 16,000 | bitmap-opt | 633,956 | 3.44 / 2.91 | 134,199 / 149,499 | 7.4 / 6.6 | 8.0 / 7.3 | 8.3 |
| 16,000 | bounded-inverted | 3,649,504 | 6.28 / 4.72 | 5,191 / 5,184 | 187.9 / 189.9 | 198.3 / 197.6 | 230.4 |
| 16,000 | bounded-color-word | 2,882,448 | 7.96 / 7.10 | 5,861 / 5,916 | 168.3 / 168.3 | 168.8 / 168.0 | 193.4 |
| 16,000 | bounded-color-direct | 2,882,448 | 7.12 / 6.89 | 5,928 / 5,898 | 167.7 / 168.7 | 175.6 / 177.2 | 198.8 |
| 30,000 | bounded | 960,228 | 4.67 / 4.26 | 8,094 / 13,012 | 120.4 / 73.9 | 121.9 / 74.2 | 131.7 |
| 30,000 | bitmap-opt | 1,187,588 | 6.17 / 6.27 | 70,273 / 89,988 | 14.1 / 11.0 | 14.8 / 11.8 | 15.9 |
| 30,000 | bounded-inverted | 6,841,504 | 8.85 / 6.25 | 2,671 / 2,794 | 373.5 / 355.9 | 394.2 / 352.2 | 456.8 |
| 30,000 | bounded-color-word | 5,402,448 | 12.87 / 13.18 | 3,144 / 3,159 | 317.3 / 315.1 | 360.6 / 340.6 | 400.1 |
| 30,000 | bounded-color-direct | 5,402,448 | 15.27 / 14.28 | 3,113 / 3,163 | 316.8 / 315.2 | 340.8 / 334.1 | 388.2 |

#### Retrieval memory (baseline build)

| References | Arm | Build heap peak B | Query heap peak B | Retained scratch B | RSS after build MiB | OS lifetime peak MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4,000 | bounded | 128,242 | 73,720 | 66,560 | 7.9 | 9.6 |
| 4,000 | bitmap-opt | 161,230 | 8,088 | 373 | 7.9 | 9.6 |
| 4,000 | bounded-inverted | 916,944 | 15,836 | 4,476 | 8.8 | 9.6 |
| 4,000 | bounded-color-word | 726,512 | 15,836 | 19,308 | 8.6 | 9.6 |
| 4,000 | bounded-color-direct | 726,512 | 15,836 | 15,744 | 8.6 | 9.6 |
| 16,000 | bounded | 512,243 | 73,720 | 66,560 | 9.3 | 10.5 |
| 16,000 | bitmap-opt | 633,967 | 8,088 | 373 | 9.4 | 10.5 |
| 16,000 | bounded-inverted | 3,652,944 | 39,836 | 4,476 | 12.3 | 12.7 |
| 16,000 | bounded-color-word | 2,886,512 | 39,836 | 19,308 | 11.6 | 12.0 |
| 16,000 | bounded-color-direct | 2,886,512 | 39,836 | 15,744 | 11.6 | 12.0 |
| 30,000 | bounded | 960,243 | 73,720 | 66,560 | 11.2 | 12.0 |
| 30,000 | bitmap-opt | 1,187,599 | 8,064 | 373 | 11.5 | 12.0 |
| 30,000 | bounded-inverted | 6,844,944 | 67,836 | 4,476 | 16.8 | 17.3 |
| 30,000 | bounded-color-word | 5,406,512 | 67,836 | 19,308 | 15.5 | 15.9 |
| 30,000 | bounded-color-direct | 5,406,512 | 67,836 | 15,744 | 15.5 | 15.9 |

#### kNN, direct, 2,000 queries

| References | Configuration | Arm | q/s B / N | Amortized µs/query B / N | 1-query p50 µs B / N | Distance / aggregation / extraction ms B | Codec + merge ms B | Query heap peak B | Retained scratch B |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | grid (all 6) | histogram | 43,021 / 63,950 | 22.1 / 14.6 | 23.2 / 15.0 | 38.2 / 7.7 / 0.4 | 0.0 | 104,560 | 83,056 |
| 4,000 | grid (all 6) | partition | 18,188 / 21,335 | 54.4 / 46.2 | 55.1 / 47.1 | 36.8 / 48.4 / 16.2 | 0.0 | 615,784 | 591,648 |
| 4,000 | k=1, r=5 | histogram | 46,816 / 72,932 | 20.0 / 13.9 | 20.9 / 12.8 | 38.8 / 3.7 / 0.1 | 0.0 | 73,936 | 68,496 |
| 4,000 | k=1, r=5 | partition | 44,534 / 66,618 | 21.3 / 14.8 | 22.0 / 13.9 | 38.4 / 6.2 / 0.0 | 0.0 | 101,984 | 93,984 |
| 4,000 | k=128, r=5 | histogram | 46,413 / 73,340 | 20.2 / 13.5 | 20.9 / 12.8 | 39.2 / 3.7 / 0.1 | 0.0 | 73,936 | 68,496 |
| 4,000 | k=128, r=5 | partition | 44,742 / 68,162 | 21.3 / 13.7 | 22.0 / 13.9 | 38.3 / 6.2 / 0.1 | 0.0 | 109,152 | 102,176 |
| 4,000 | k=1000, r=5 | histogram | 46,421 / 74,686 | 20.9 / 12.6 | 20.9 / 12.7 | 39.2 / 3.7 / 0.1 | 0.0 | 73,936 | 68,496 |
| 4,000 | k=1000, r=5 | partition | 44,089 / 68,262 | 21.2 / 13.6 | 22.0 / 14.0 | 38.8 / 6.3 / 0.1 | 0.0 | 109,152 | 102,176 |
| 4,000 | k=1, r=57 | histogram | 43,152 / 63,921 | 22.4 / 14.8 | 23.0 / 14.9 | 38.2 / 7.7 / 0.3 | 0.0 | 88,496 | 83,056 |
| 4,000 | k=1, r=57 | partition | 41,374 / 63,149 | 23.5 / 14.9 | 23.4 / 15.2 | 39.1 / 8.9 / 0.0 | 0.0 | 108,128 | 100,128 |
| 4,000 | k=128, r=57 | histogram | 42,758 / 65,292 | 22.7 / 14.3 | 23.0 / 14.9 | 38.6 / 7.7 / 0.3 | 0.0 | 88,496 | 83,056 |
| 4,000 | k=128, r=57 | partition | 28,114 / 35,689 | 34.9 / 26.8 | 35.3 / 27.3 | 37.6 / 31.7 / 0.5 | 0.0 | 140,896 | 132,896 |
| 4,000 | k=1000, r=57 | histogram | 42,720 / 64,817 | 22.4 / 14.4 | 23.0 / 15.0 | 38.5 / 7.9 / 0.3 | 0.0 | 88,496 | 83,056 |
| 4,000 | k=1000, r=57 | partition | 20,082 / 23,973 | 49.4 / 41.4 | 49.6 / 41.8 | 37.1 / 48.6 / 5.0 | 0.0 | 599,624 | 591,648 |
| 16,000 | grid (all 6) | histogram | 11,922 / 17,805 | 87.9 / 55.8 | 67.0 / 48.6 | 138.9 / 28.3 / 0.4 | 0.0 | 104,536 | 83,056 |
| 16,000 | grid (all 6) | partition | 6,772 / 8,674 | 160.2 / 119.3 | 116.5 / 97.9 | 132.4 / 142.1 / 13.3 | 0.0 | 615,784 | 591,648 |
| 16,000 | k=1, r=5 | histogram | 12,419 / 20,897 | 80.3 / 47.4 | 79.1 / 48.9 | 146.7 / 13.9 / 0.1 | 0.0 | 73,912 | 68,496 |
| 16,000 | k=1, r=5 | partition | 12,629 / 18,699 | 83.8 / 53.4 | 61.7 / 53.4 | 136.2 / 21.8 / 0.0 | 0.0 | 108,104 | 100,128 |
| 16,000 | k=128, r=5 | histogram | 12,521 / 20,508 | 79.5 / 48.1 | 82.0 / 49.0 | 145.6 / 13.8 / 0.1 | 0.0 | 73,912 | 68,496 |
| 16,000 | k=128, r=5 | partition | 11,764 / 19,035 | 84.5 / 52.2 | 86.4 / 53.4 | 146.0 / 23.6 / 0.1 | 0.0 | 138,824 | 130,848 |
| 16,000 | k=1000, r=5 | histogram | 12,542 / 20,715 | 79.6 / 47.7 | 82.0 / 49.1 | 145.4 / 13.8 / 0.1 | 0.0 | 73,912 | 68,496 |
| 16,000 | k=1000, r=5 | partition | 11,699 / 18,817 | 85.4 / 52.4 | 79.7 / 53.3 | 146.9 / 23.7 / 0.1 | 0.0 | 192,984 | 186,144 |
| 16,000 | k=1, r=57 | histogram | 11,428 / 17,781 | 88.0 / 55.8 | 77.9 / 57.2 | 144.5 / 30.2 / 0.3 | 0.0 | 88,472 | 83,056 |
| 16,000 | k=1, r=57 | partition | 11,524 / 18,268 | 86.4 / 54.4 | 80.4 / 55.9 | 146.1 / 27.0 / 0.0 | 0.0 | 108,104 | 100,128 |
| 16,000 | k=128, r=57 | histogram | 11,257 / 17,813 | 88.8 / 55.9 | 90.3 / 57.3 | 146.7 / 30.3 / 0.3 | 0.0 | 88,472 | 83,056 |
| 16,000 | k=128, r=57 | partition | 9,457 / 13,514 | 107.1 / 73.6 | 91.1 / 74.9 | 145.5 / 64.1 / 0.5 | 0.0 | 140,872 | 132,896 |
| 16,000 | k=1000, r=57 | histogram | 12,969 / 17,740 | 78.0 / 55.6 | 63.5 / 57.1 | 127.5 / 26.2 / 0.3 | 0.0 | 88,472 | 83,056 |
| 16,000 | k=1000, r=57 | partition | 7,226 / 8,146 | 142.2 / 125.7 | 110.7 / 88.0 | 127.9 / 137.3 / 4.3 | 0.0 | 599,624 | 591,648 |
| 30,000 | grid (all 6) | histogram | 8,501 / 11,667 | 114.0 / 82.3 | 117.8 / 74.3 | 194.8 / 40.0 / 0.3 | 0.0 | 104,536 | 83,056 |
| 30,000 | grid (all 6) | partition | 4,818 / 6,186 | 184.3 / 146.9 | 187.2 / 140.5 | 218.0 / 180.1 / 11.1 | 0.0 | 615,784 | 591,648 |
| 30,000 | k=1, r=5 | histogram | 9,182 / 11,872 | 105.7 / 88.2 | 106.8 / 67.0 | 198.8 / 18.8 / 0.1 | 0.0 | 73,912 | 68,496 |
| 30,000 | k=1, r=5 | partition | 7,810 / 10,738 | 118.1 / 97.2 | 112.7 / 73.2 | 220.7 / 35.3 / 0.0 | 0.0 | 108,104 | 100,128 |
| 30,000 | k=128, r=5 | histogram | 8,191 / 11,254 | 112.2 / 89.0 | 106.6 / 76.8 | 222.8 / 21.1 / 0.1 | 0.0 | 73,912 | 68,496 |
| 30,000 | k=128, r=5 | partition | 7,324 / 10,205 | 137.5 / 98.2 | 113.1 / 86.3 | 234.7 / 37.9 / 0.1 | 0.0 | 140,872 | 132,896 |
| 30,000 | k=1000, r=5 | histogram | 8,135 / 11,541 | 116.1 / 88.9 | 106.5 / 71.2 | 224.2 / 21.3 / 0.1 | 0.0 | 73,912 | 68,496 |
| 30,000 | k=1000, r=5 | partition | 7,215 / 10,215 | 145.2 / 99.2 | 112.2 / 80.5 | 238.3 / 38.5 / 0.2 | 0.0 | 297,432 | 290,592 |
| 30,000 | k=1, r=57 | histogram | 7,464 / 9,977 | 121.7 / 104.4 | 118.5 / 74.2 | 221.0 / 46.4 / 0.2 | 0.0 | 88,472 | 83,056 |
| 30,000 | k=1, r=57 | partition | 7,514 / 10,412 | 124.6 / 99.6 | 114.2 / 72.3 | 226.3 / 39.5 / 0.0 | 0.0 | 108,104 | 100,128 |
| 30,000 | k=128, r=57 | histogram | 7,842 / 9,525 | 116.1 / 104.9 | 120.0 / 95.9 | 211.2 / 44.0 / 0.2 | 0.0 | 88,472 | 83,056 |
| 30,000 | k=128, r=57 | partition | 7,155 / 9,014 | 130.4 / 118.6 | 130.9 / 87.3 | 208.0 / 70.0 / 0.4 | 0.0 | 140,872 | 132,896 |
| 30,000 | k=1000, r=57 | histogram | 7,481 / 11,011 | 122.4 / 91.7 | 117.6 / 74.1 | 220.8 / 46.0 / 0.2 | 0.0 | 88,472 | 83,056 |
| 30,000 | k=1000, r=57 | partition | 4,963 / 6,438 | 182.4 / 138.1 | 183.9 / 140.2 | 215.6 / 177.8 / 3.9 | 0.0 | 599,624 | 591,648 |

#### kNN, 4 contiguous simulated shards, 2,000 queries

| References | Configuration | Arm | q/s B / N | Amortized µs/query B / N | 1-query p50 µs B / N | Distance / aggregation / extraction ms B | Codec + merge ms B | Query heap peak B | Retained scratch B |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | grid (all 6) | histogram | 37,747 / 55,125 | 25.3 / 17.1 | 29.3 / 20.9 | 38.6 / 7.8 / 0.4 | 5.6 | 137,872 | 49,520 |
| 4,000 | grid (all 6) | partition | 10,526 / 11,191 | 94.9 / 89.4 | 89.8 / 76.6 | 37.4 / 13.5 / 20.6 | 112.6 | 1,126,512 | 295,968 |
| 4,000 | k=1, r=5 | histogram | 44,019 / 69,503 | 21.7 / 14.4 | 24.0 / 15.8 | 40.4 / 3.8 / 0.1 | 0.6 | 47,368 | 34,960 |
| 4,000 | k=1, r=5 | partition | 40,824 / 60,026 | 23.4 / 16.1 | 26.5 / 18.3 | 39.4 / 6.3 / 0.1 | 2.4 | 57,540 | 42,912 |
| 4,000 | k=128, r=5 | histogram | 45,925 / 70,307 | 20.7 / 13.4 | 23.9 / 16.0 | 38.8 / 3.7 / 0.1 | 0.6 | 47,368 | 34,960 |
| 4,000 | k=128, r=5 | partition | 41,165 / 59,400 | 22.9 / 15.3 | 26.4 / 18.1 | 38.9 / 6.2 / 0.2 | 2.6 | 61,867 | 42,912 |
| 4,000 | k=1000, r=5 | histogram | 45,327 / 71,499 | 21.0 / 13.0 | 24.5 / 15.7 | 39.2 / 3.7 / 0.1 | 0.6 | 47,368 | 34,960 |
| 4,000 | k=1000, r=5 | partition | 40,825 / 59,527 | 23.2 / 15.3 | 26.4 / 18.2 | 39.3 / 6.3 / 0.2 | 2.6 | 61,931 | 42,912 |
| 4,000 | k=1, r=57 | histogram | 38,151 / 54,193 | 25.2 / 17.6 | 28.9 / 20.7 | 38.6 / 7.8 / 0.3 | 5.2 | 121,832 | 49,520 |
| 4,000 | k=1, r=57 | partition | 37,210 / 52,776 | 25.8 / 17.7 | 29.2 / 21.1 | 38.8 / 10.7 / 0.1 | 2.8 | 82,136 | 66,592 |
| 4,000 | k=128, r=57 | histogram | 38,181 / 54,467 | 25.4 / 17.3 | 29.0 / 20.7 | 38.6 / 7.8 / 0.3 | 5.2 | 121,832 | 49,520 |
| 4,000 | k=128, r=57 | partition | 17,404 / 20,410 | 56.9 / 48.6 | 61.6 / 53.2 | 37.4 / 54.3 / 0.7 | 16.7 | 216,200 | 99,360 |
| 4,000 | k=1000, r=57 | histogram | 38,053 / 54,312 | 25.0 / 17.7 | 29.1 / 20.6 | 38.7 / 7.8 / 0.3 | 5.3 | 121,808 | 49,520 |
| 4,000 | k=1000, r=57 | partition | 11,251 / 13,174 | 88.6 / 75.4 | 83.3 / 69.9 | 37.2 / 13.5 / 9.4 | 112.6 | 1,110,448 | 295,968 |
| 16,000 | grid (all 6) | histogram | 10,964 / 16,837 | 91.3 / 59.0 | 88.9 / 60.5 | 146.5 / 29.9 / 0.4 | 5.0 | 171,408 | 83,056 |
| 16,000 | grid (all 6) | partition | 4,806 / 5,225 | 188.1 / 202.4 | 174.7 / 148.7 | 121.4 / 157.1 / 16.7 | 93.1 | 1,422,192 | 591,648 |
| 16,000 | k=1, r=5 | histogram | 12,422 / 20,528 | 80.0 / 48.3 | 84.8 / 51.5 | 146.0 / 13.8 / 0.1 | 0.7 | 80,880 | 68,496 |
| 16,000 | k=1, r=5 | partition | 11,489 / 18,343 | 86.6 / 54.1 | 86.9 / 57.7 | 147.0 / 23.5 / 0.1 | 2.5 | 111,040 | 96,032 |
| 16,000 | k=128, r=5 | histogram | 12,376 / 20,622 | 80.6 / 48.3 | 84.5 / 51.7 | 146.4 / 13.9 / 0.1 | 0.7 | 80,880 | 68,496 |
| 16,000 | k=128, r=5 | partition | 11,477 / 17,970 | 86.8 / 55.1 | 86.9 / 58.4 | 146.4 / 23.6 / 0.2 | 3.3 | 131,725 | 104,224 |
| 16,000 | k=1000, r=5 | histogram | 12,372 / 20,329 | 80.5 / 48.7 | 84.8 / 51.8 | 146.5 / 13.8 / 0.1 | 0.7 | 80,880 | 68,496 |
| 16,000 | k=1000, r=5 | partition | 11,524 / 17,629 | 86.5 / 56.0 | 83.3 / 57.8 | 146.1 / 23.5 / 0.2 | 3.1 | 134,413 | 104,224 |
| 16,000 | k=1, r=57 | histogram | 11,032 / 17,034 | 90.5 / 58.4 | 83.4 / 63.2 | 145.5 / 29.7 / 0.3 | 4.7 | 155,344 | 83,056 |
| 16,000 | k=1, r=57 | partition | 10,886 / 16,673 | 91.5 / 59.6 | 90.6 / 63.5 | 146.1 / 33.4 / 0.1 | 2.8 | 115,648 | 100,128 |
| 16,000 | k=128, r=57 | histogram | 11,391 / 16,982 | 91.3 / 58.7 | 70.3 / 62.6 | 141.3 / 28.8 / 0.3 | 4.6 | 155,344 | 83,056 |
| 16,000 | k=128, r=57 | partition | 8,016 / 8,545 | 124.0 / 115.9 | 106.6 / 111.4 | 124.0 / 106.3 / 0.6 | 14.1 | 249,712 | 132,896 |
| 16,000 | k=1000, r=57 | histogram | 11,068 / 17,227 | 90.0 / 57.8 | 85.6 / 62.5 | 145.5 / 29.5 / 0.3 | 4.8 | 155,344 | 83,056 |
| 16,000 | k=1000, r=57 | partition | 4,757 / 5,256 | 199.3 / 205.4 | 169.2 / 144.3 | 125.5 / 161.0 / 9.0 | 96.2 | 1,406,128 | 591,648 |
| 30,000 | grid (all 6) | histogram | 7,626 / 9,821 | 119.0 / 106.0 | 124.8 / 82.5 | 214.2 / 43.4 / 0.3 | 3.8 | 171,408 | 83,056 |
| 30,000 | grid (all 6) | partition | 3,382 / 3,837 | 289.8 / 245.9 | 285.7 / 240.7 | 202.7 / 265.6 / 15.0 | 83.4 | 1,422,192 | 591,648 |
| 30,000 | k=1, r=5 | histogram | 7,964 / 11,241 | 120.2 / 89.8 | 109.6 / 81.0 | 228.1 / 21.7 / 0.1 | 0.7 | 80,880 | 68,496 |
| 30,000 | k=1, r=5 | partition | 7,736 / 10,006 | 119.6 / 100.0 | 116.0 / 90.2 | 220.4 / 35.0 / 0.1 | 2.1 | 115,215 | 100,128 |
| 30,000 | k=128, r=5 | histogram | 7,064 / 11,642 | 149.6 / 89.4 | 110.8 / 69.2 | 257.4 / 24.4 / 0.1 | 0.8 | 80,880 | 68,496 |
| 30,000 | k=128, r=5 | partition | 7,487 / 9,983 | 125.0 / 101.8 | 116.4 / 84.0 | 226.3 / 36.7 / 0.2 | 3.1 | 154,463 | 121,632 |
| 30,000 | k=1000, r=5 | histogram | 8,362 / 11,325 | 109.8 / 89.3 | 108.6 / 75.7 | 217.4 / 20.6 / 0.1 | 0.6 | 80,880 | 68,496 |
| 30,000 | k=1000, r=5 | partition | 7,480 / 10,017 | 127.2 / 100.2 | 115.8 / 83.4 | 226.8 / 36.5 / 0.3 | 3.1 | 171,267 | 129,824 |
| 30,000 | k=1, r=57 | histogram | 7,201 / 9,547 | 123.3 / 106.4 | 121.3 / 85.0 | 226.6 / 46.4 / 0.2 | 3.9 | 155,344 | 83,056 |
| 30,000 | k=1, r=57 | partition | 7,624 / 9,651 | 119.3 / 106.9 | 121.4 / 85.5 | 214.4 / 44.6 / 0.1 | 2.2 | 115,624 | 100,128 |
| 30,000 | k=128, r=57 | histogram | 7,230 / 10,703 | 127.1 / 95.6 | 121.7 / 78.1 | 225.6 / 46.3 / 0.2 | 3.9 | 155,344 | 83,056 |
| 30,000 | k=128, r=57 | partition | 5,604 / 6,892 | 166.6 / 132.1 | 169.7 / 125.5 | 208.2 / 131.8 / 0.5 | 12.3 | 249,712 | 132,896 |
| 30,000 | k=1000, r=57 | histogram | 7,966 / 11,682 | 117.7 / 79.9 | 121.9 / 77.9 | 204.7 / 42.0 / 0.2 | 3.6 | 155,344 | 83,056 |
| 30,000 | k=1000, r=57 | partition | 3,431 / 3,879 | 286.8 / 242.8 | 283.5 / 239.6 | 203.2 / 265.0 / 8.3 | 84.0 | 1,406,128 | 591,648 |

#### Multiple-configuration reuse (baseline build)

| References | Shards | Arm | One grid scan ms | Six single-configuration scans ms | Reuse speedup |
| ---: | ---: | --- | ---: | ---: | ---: |
| 4,000 | direct | histogram | 46.5 | 268.8 | 5.78× |
| 4,000 | direct | partition | 110.0 | 354.0 | 3.22× |
| 4,000 | 4 | histogram | 53.0 | 290.5 | 5.48× |
| 4,000 | 4 | partition | 190.0 | 493.0 | 2.59× |
| 16,000 | direct | histogram | 167.8 | 987.1 | 5.88× |
| 16,000 | direct | partition | 295.3 | 1161.1 | 3.93× |
| 16,000 | 4 | histogram | 182.4 | 1021.8 | 5.60× |
| 16,000 | 4 | partition | 416.1 | 1375.5 | 3.31× |
| 30,000 | direct | histogram | 235.3 | 1498.1 | 6.37× |
| 30,000 | direct | partition | 415.1 | 1754.9 | 4.23× |
| 30,000 | 4 | histogram | 262.2 | 1578.8 | 6.02× |
| 30,000 | 4 | partition | 591.2 | 1994.9 | 3.37× |

#### Serialized communication: all 2,000 queries (bytes include every 24-byte frame header)

| References | Configuration | Arm | 1 shard | 2 shards | 4 shards | 8 shards | Merge ms at 8 shards | Largest message at 8 shards B |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | grid (all 6) | histogram | 361,885 | 559,352 | 924,172 | 1,556,987 | 0.6 | 4,750 |
| 4,000 | grid (all 6) | partition | 1,799,553 | 3,641,578 | 8,030,258 | 8,045,440 | 81.3 | 16,088 |
| 4,000 | k=1, r=5 | histogram | 10,885 | 18,950 | 33,364 | 59,564 | 0.1 | 172 |
| 4,000 | k=1, r=5 | partition | 6,682 | 11,906 | 21,280 | 38,418 | 0.3 | 100 |
| 4,000 | k=128, r=5 | histogram | 10,885 | 18,950 | 33,364 | 59,564 | 0.1 | 172 |
| 4,000 | k=128, r=5 | partition | 12,773 | 16,877 | 24,237 | 38,957 | 0.5 | 127 |
| 4,000 | k=1000, r=5 | histogram | 10,885 | 18,950 | 33,364 | 59,564 | 0.1 | 172 |
| 4,000 | k=1000, r=5 | partition | 15,197 | 20,877 | 32,237 | 54,957 | 0.5 | 159 |
| 4,000 | k=1, r=57 | histogram | 361,885 | 559,352 | 924,172 | 1,556,987 | 0.5 | 4,750 |
| 4,000 | k=1, r=57 | partition | 11,212 | 21,672 | 41,828 | 80,916 | 0.4 | 192 |
| 4,000 | k=128, r=57 | histogram | 361,885 | 559,352 | 924,172 | 1,556,987 | 0.5 | 4,750 |
| 4,000 | k=128, r=57 | partition | 225,849 | 461,873 | 948,991 | 1,936,585 | 15.6 | 4,062 |
| 4,000 | k=1000, r=57 | histogram | 361,885 | 559,352 | 924,172 | 1,556,987 | 0.5 | 4,750 |
| 4,000 | k=1000, r=57 | partition | 1,799,553 | 3,641,578 | 8,030,258 | 8,045,440 | 79.3 | 16,088 |
| 16,000 | grid (all 6) | histogram | 412,801 | 630,317 | 1,048,048 | 1,822,814 | 0.6 | 6,052 |
| 16,000 | grid (all 6) | partition | 1,699,938 | 3,486,686 | 7,159,145 | 14,578,384 | 90.0 | 30,316 |
| 16,000 | k=1, r=5 | histogram | 14,704 | 24,987 | 42,951 | 74,324 | 0.1 | 214 |
| 16,000 | k=1, r=5 | partition | 7,890 | 14,604 | 26,422 | 46,890 | 0.4 | 132 |
| 16,000 | k=128, r=5 | histogram | 14,704 | 24,987 | 42,951 | 74,324 | 0.1 | 214 |
| 16,000 | k=128, r=5 | partition | 27,318 | 38,060 | 49,997 | 65,899 | 1.0 | 317 |
| 16,000 | k=1000, r=5 | histogram | 14,704 | 24,987 | 42,951 | 74,324 | 0.1 | 214 |
| 16,000 | k=1000, r=5 | partition | 42,139 | 47,819 | 59,179 | 81,899 | 0.8 | 349 |
| 16,000 | k=1, r=57 | histogram | 412,801 | 630,317 | 1,048,048 | 1,822,814 | 0.5 | 6,052 |
| 16,000 | k=1, r=57 | partition | 11,352 | 22,352 | 44,108 | 85,696 | 0.5 | 200 |
| 16,000 | k=128, r=57 | histogram | 412,801 | 630,317 | 1,048,048 | 1,822,814 | 0.4 | 6,052 |
| 16,000 | k=128, r=57 | partition | 208,477 | 437,899 | 899,628 | 1,852,183 | 13.3 | 4,040 |
| 16,000 | k=1000, r=57 | histogram | 412,801 | 630,317 | 1,048,048 | 1,822,814 | 0.4 | 6,052 |
| 16,000 | k=1000, r=57 | partition | 1,699,938 | 3,486,686 | 7,159,145 | 14,578,384 | 90.0 | 30,316 |
| 30,000 | grid (all 6) | histogram | 429,409 | 653,756 | 1,086,793 | 1,907,387 | 0.4 | 6,538 |
| 30,000 | grid (all 6) | partition | 1,671,938 | 3,398,624 | 7,009,812 | 14,349,858 | 81.5 | 30,102 |
| 30,000 | k=1, r=5 | histogram | 16,903 | 28,720 | 49,065 | 83,945 | 0.1 | 235 |
| 30,000 | k=1, r=5 | partition | 8,744 | 15,870 | 28,924 | 51,832 | 0.4 | 134 |
| 30,000 | k=128, r=5 | histogram | 16,903 | 28,720 | 49,065 | 83,945 | 0.1 | 235 |
| 30,000 | k=128, r=5 | partition | 34,712 | 51,717 | 72,156 | 95,064 | 1.2 | 497 |
| 30,000 | k=1000, r=5 | histogram | 16,903 | 28,720 | 49,065 | 83,945 | 0.1 | 235 |
| 30,000 | k=1000, r=5 | partition | 71,943 | 78,675 | 90,035 | 112,755 | 0.9 | 557 |
| 30,000 | k=1, r=57 | histogram | 429,409 | 653,756 | 1,086,793 | 1,907,387 | 0.4 | 6,538 |
| 30,000 | k=1, r=57 | partition | 11,824 | 22,744 | 44,724 | 87,304 | 0.4 | 204 |
| 30,000 | k=128, r=57 | histogram | 429,409 | 653,756 | 1,086,793 | 1,907,387 | 0.3 | 6,538 |
| 30,000 | k=128, r=57 | partition | 196,863 | 415,549 | 876,730 | 1,813,892 | 11.6 | 3,950 |
| 30,000 | k=1000, r=57 | histogram | 429,409 | 653,756 | 1,086,793 | 1,907,387 | 0.4 | 6,538 |
| 30,000 | k=1000, r=57 | partition | 1,671,938 | 3,398,624 | 7,009,812 | 14,349,858 | 78.9 | 30,102 |
`KnnIndex::partition_summaries` exposes the finalized partition summaries for a
physical reference matrix in query order. `Frame::pack_top` can serialize them
without first extracting shard-local votes. The histogram arms expose local
class-by-distance cells via `histogram`.
