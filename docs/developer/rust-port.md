# Rust port of the exact retrieval indexes

**Status:** implemented in `rust/flow_index/`, byte-for-byte verified against Python on edge cases and the archived workload at 1,000/4,000/16,000/30,000 references, and benchmarked at 4,000/16,000/30,000 on 2026-11-26. See [native results](#native-results) and [verification](#verification). The earlier [benchmark campaign](bounded-color-construction.md#index-benchmark-plans-and-campaign) numbers are Python-only.

The port covers the seven arms of `experiments/brute_memory_benchmark.py` and the partition-refinement functions behind the bounded color index:

| Python | Rust (`flow_index::`) |
| --- | --- |
| `BruteForce` | `BruteForce` |
| `BoundedBruteForce(query_block, ref_chunk, build_chunk)` | `BoundedBruteForce::new(.., query_block, ref_chunk, build_chunk)` |
| `InvertedIndex(colors=False/True)` | `InvertedIndex::new(.., colors)` |
| `BoundedInvertedIndex(colors, build_chunk, strategy)` | `BoundedInvertedIndex::new(.., colors, build_chunk, Strategy::Word/Direct)` |
| `refine_partition_direct`, `refine_partition_word(word_bits)` | same names |
| `canonical_summary`, `summarize_partition`, `merge_summaries` | same names |
| `flow_retrieval.Work` | `Work` |
| `brute_memory_benchmark.make(method, ...)` | `AnyIndex::build(method, ..., Params)`, `METHODS` |

The crate has no dependencies, uses one thread, no SIMD intrinsics and no `target-cpu` flags. The release profile is `opt-level = 3`, `codegen-units = 1`.

## Exactness contract

Each Rust implementation must reproduce its own Python counterpart, not merely another exact arm:

- `arrays()`: the same keys in the same order, NumPy dtypes, shapes and values, including the 0-d `row_count`, `token_to_color`, and `missing`/`missing_offsets` only when the reference has missing cells.
- `score()`: bit-identical `float64` scores, including NaN positions and the missing-value denominators.
- `Work` counters for the inverted layouts.
- Partition summaries: the same canonical class IDs (first nonempty token order, `uint32` max for empty tokens) and `uint32` occurrence counts, for every `word_bits` from 1 to 64 and for merged shards.
- Rejections: every input Python rejects with `ValueError` returns `Err` (bins outside `-1..count`, width mismatch, bad bin counts, non-integer or non-2-D arrays, zero block or chunk sizes).

References and queries may use any NumPy integer dtype (`AnyMatrix` / the `Bin` trait); query values above a feature's domain are unseen values, as in Python.

## How the port follows the Python algorithms

The algorithms, layouts and arithmetic are the Python ones. Some NumPy idioms are written as plain loops; none of these choices changes a result:

- **Original vs bounded allocation patterns are kept.** `BruteForce` packs the whole reference (and the whole query batch) through a full padded code matrix, a row-major word matrix and a transpose, and allocates its match matrix per (query block, reference chunk), like `flow_retrieval._pack` and `BruteForce.score`. `InvertedIndex` builds one growable list per token, hashes whole posting lists for colors and then concatenates. The bounded constructors write each reference row straight into the final arrays after count/prefix-sum passes, and `BoundedBruteForce` reuses its query buffers. This keeps the original-versus-bounded memory comparison meaningful in Rust.
- **`build_chunk` is validated and recorded but has no effect in Rust.** Python chunks only to bound NumPy's per-chunk boolean temporaries; the Rust constructors stream rows and have no per-chunk temporaries. Expect the `index-chunks` plan's chunk sizes to make no difference to a Rust build.
- **`scratch_bytes()` reports calculated Rust buffer sizes, not Python's estimate.** For `BoundedInvertedIndex` it sums selected construction temporaries (persistent arrays excluded); it omits at least the validated counts vector and is not a measured allocation peak or a proven upper bound. It depends on the vocabulary, the number of features and the number of colors, not on the reference rows. For `BoundedBruteForce` it is the reusable query buffers after the first query: a `query_block x ref_chunk` accumulator (`u8` up to 255 features, else `u16`, as in Python) plus the packed query block, or the two `u16` buffers when unpacked. It is smaller than Python's value because the XOR/shift steps need no buffers. Neither value is a measured RSS.
- **Word-parallel refinement** sorts the vocabulary by `(previous class, mask, token)`, which is exactly the order of Python's stable `np.lexsort((pair_mask, pair_class))`. Within a class the first mask group keeps the class; Python picks the zero-mask group when there is one, and that group always sorts first, so the two rules are the same. `class_size` is maintained but never read, as in Python.
- **Direct refinement** is a line-by-line port: count, split, reassign and reset passes per row over preallocated arrays.
- **Color queries** group the query's colors by sorting at most one ID per feature instead of `np.bincount` over all colors. The traversal order (ascending color), weights and `Work` counters are unchanged.
- The public refinement functions reject bins at or above a feature's domain. Python does not check there; the constructors validate first in both languages.

## Build and test

```sh
cd rust/flow_index
cargo build --release        # target/release/flow-index and target/release/rust_bench
cargo test                   # debug checks, including overflow checks
cargo test --release         # 11 self-contained tests
```

`tests/port.rs` needs no Python. It covers the hand-checked cases from the Python suites, the rejections, and a randomized check over 400 references with duplicated columns, missing cells, empty and unseen tokens and random block sizes. In that check, direct refinement, word refinement at 1/7/63/64 bits, a two-shard merge and the original color grouping all agree. All seven arms give bit-identical scores, also when queries are scored in small windows, and each bounded arm reproduces its original's arrays and `Work`. `tests/cli.rs` checks that `--word-bits 4294967297`, `4294967295` and `65` are rejected without creating an output directory, and that `1` and `64` remain accepted.

## Verification

Python is the reference, so the parity check compares Rust against fixtures written by Python:

```sh
python3 -m experiments.rust_parity export OUT [--workload ROOT --sizes 1000 30000] [--cases PREFIX ...]
cargo run --release --manifest-path rust/flow_index/Cargo.toml -- parity OUT      # exit status 1 on any difference
scripts/rust_parity.sh [WORKLOAD_ROOT [SIZES...]]                                  # both steps, into a new results/ folder
```

`export` builds every variant with the harness's own `make` (so method names and defaults match the benchmark) and saves the inputs, a `variants.txt` listing and every Python output as `.npy` under `OUT/<case>/expected/<variant>/`. `parity` rebuilds each variant in Rust and requires every expected file to match in dtype, shape and bytes, with no missing or extra outputs. Error variants must be rejected. `OUT/manifest.json` records the NumPy and Python versions, the commit and the workload hash. The fixtures are plain files, so the export and the Rust run can happen on different hosts. Here the export ran in WSL and `cargo` on Windows.

The edge-case fixtures (45 cases, 810 variants) cover every case of `tests/test_flow_retrieval_bounded.py`, `tests/test_bounded_inverted.py` and `tests/test_partition_refinement.py`:

- packed widths of 1, 15, 16, 17, 57, 64 and 300 features (the `u16` accumulator);
- unpacked missing and wide-bin references;
- empty references, empty tokens and unseen query values;
- duplicated columns, and word boundaries at 1, 63, 64, 65 and 129 rows;
- `word_bits` 1, 7, 63 and 64, and four-shard merges with an empty shard and mixed strategies;
- `uint8`, `int16`, `int32` and `int64` inputs;
- bounded blocks and chunks of 1, odd sizes and sizes larger than the reference;
- every rejection.

Results on 2026-11-26 (Windows 11, Rust 1.98.1, fixtures exported in WSL):

| Fixtures | Python / NumPy | Result |
| --- | --- | --- |
| Edge cases (45 cases, 810 variants) | 3.12.16, NumPy 1.26.4 (pinned retrieval environment) | PASS: 3,710 files, 15.4 MB, 0 differences |
| Synthetic workload at 1,000 and 30,000 references, all 16,000 queries: all seven arms, direct and word refinement, two merges (22 variants) | 3.12.16, NumPy 1.26.4 | PASS: 94 files, 34.7 MB, 0 differences |
| Edge cases plus the synthetic workload at 1,000 references (821 variants) | 3.14.4, NumPy 2.5.4 | PASS: 3,757 files, 17.4 MB, 0 differences |

The workload fixtures came from `results/brute_memory_workload_synthetic_20261125`, the shape-matched synthetic stand-in, through the harness's `load`. Their Python scores carry the score hashes in that workload's `verified.json` at both sizes, so the Rust scores do as well. Under NumPy 2.x the integer promotion rules differ (NEP 50), but the Python outputs did not change, so one Rust implementation matches both NumPy versions.

The parity runner was checked against itself as well: a flipped score byte, a changed canonical class ID, a deleted output file and an error variant with valid inputs were each reported as failures.

On the Mac, the 45 edge cases plus the real 1,000-reference workload passed: 821 variants and 3,757 files, with zero differences. A follow-up workload-only export and parity run at 4,000, 16,000 and 30,000 references passed: 3 cases, 33 variants, 141 output files / 56,768,108 bytes compared, 0 differences. The Python fixture scores for the 1,000-row case also match its certificate, and an independent rerun compared `1 - scores` with `flow_novelty` on all 16,000 queries at 1,000 references and passed exactly. An earlier fixture export timed out after finishing 1,000; that partial directory remains locally under `results/rust_review_parity_20261126/` but is superseded by the completed runs.

Both debug and release Cargo tests passed (11 tests each: 9 port tests and 2 CLI regression tests). Focused Python retrieval and benchmark checks passed (29 tests including the worker smoke test and workload-hash rejection test), as did the standalone drift checks (20/20). An initial full Python run before the fixes hit the executable-bit failure and two admission-guard errors when only 4.36–4.37 GiB was available. After freeing memory and fixing the mode, the final `unittest discover -s tests` rerun passed all 323 tests with 7 skips. No guard or regression assertion was weakened.

Two review findings were fixed in this change:

- `scripts/rust_parity.sh` is now tracked as `100755` (it was `100644`), so the documented direct invocation works and `test_scripts_are_executable_in_git` passes.
- The partition CLI previously parsed `--word-bits` as `usize` and cast it with `as`; `--word-bits 4294967297` wrapped to 1 and was accepted. It now parses directly as `u32` and validates 1–64 in `rust/flow_index/src/bin/flow_index.rs`. `tests/cli.rs` rejects `4294967297`, `4294967295` and `65` without creating an output directory and confirms that `1` and `64` remain accepted. Retrieval algorithms were not changed.

To confirm the CLI validation with a fresh output directory:

```sh
rust/flow_index/target/release/flow-index partition --strategy word \
  --reference results/rust_parity_NEW/repeated_colors/reference.npy \
  --counts results/rust_parity_NEW/repeated_colors/counts.npy \
  --out-dir results/rust_invalid_word_bits_NEW --word-bits 4294967297
# error: --word-bits expects an integer in 1..=64
```

To reproduce the checks with the pinned interpreter and a fresh output directory:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
PY=/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3
cargo test --manifest-path rust/flow_index/Cargo.toml
cargo test --release --manifest-path rust/flow_index/Cargo.toml
"$PY" -m experiments.rust_parity export results/rust_parity_NEW --workload results/flow_retrieval_workload_extended_20261125 --sizes 1000 4000 16000 30000
cargo run --release --manifest-path rust/flow_index/Cargo.toml --bin flow-index -- parity results/rust_parity_NEW
"$PY" -m unittest tests.test_rust_benchmark tests.test_flow_retrieval tests.test_flow_retrieval_bounded tests.test_partition_refinement tests.test_bounded_inverted tests.test_brute_memory_benchmark
"$PY" -m unittest discover -s tests
"$PY" drift_detection/test_drift_psi.py
```

The 1,000-row oracle check can be repeated without writing to the shared workload, after exporting the fixtures:

```sh
"$PY" - <<'PY'
from pathlib import Path
import json, numpy as np
from experiments.benchmark_flow_retrieval import guard, load, score_hash, sha
from experiments.feature_overlap_feasibility import flow_novelty
root = Path("results/flow_retrieval_workload_extended_20261125")
guard()
certificate = json.loads((root / "verified.json").read_text())
assert sha(root / "workload.npz") == certificate["workload_sha256"]
ref, queries, _ = load(root, 1000)
scores = np.load("results/rust_parity_NEW/workload_1000/expected/brute/scores.npy")
assert score_hash(scores) == certificate["sizes"]["1000"]["score_sha256"]
np.testing.assert_array_equal(1 - scores, flow_novelty(queries, ref))
PY
```

## Command-line interface for evaluation

```sh
flow-index score --method M --reference R.npy --counts C.npy --queries Q.npy --out SCORES.npy \
                 [--arrays-dir DIR] [--work WORK.npy] [--query-block N] [--ref-chunk N] [--build-chunk N]
flow-index partition --strategy word|direct --reference R.npy --counts C.npy --out-dir DIR [--word-bits N]
```

`M` is one of the harness arms: `brute`, `bounded`, `inverted`, `color`, `bounded-inverted`, `bounded-color-word`, `bounded-color-direct`, or `bitmap-opt` (the ordinary bitmap index; `--query-word-chunk N` is accepted and validated, default 256; see [native packed kNN and bitmap retrieval](rust-knn-bitmap.md)). Unset block sizes take the harness defaults (`query_block=32`, `ref_chunk=2048`, `build_chunk=4096`). Output paths must not exist. `--word-bits` must be an integer in 1–64; it is parsed as `u32` and checked before use, so a value such as `4294967297` is rejected rather than wrapping. The CLI reports no timings. Process RSS includes the loaded `.npy` inputs and, for `score`, the whole query batch and its scores. Time and measure inside your own harness, or call the library directly (`AnyIndex::build`, then `score` on `MatrixRef` windows such as the harness's 200-row windows and single rows).

To produce inputs that match a benchmark trial, save the arrays returned by `experiments.benchmark_flow_retrieval.load(root, rows)`:

```python
from pathlib import Path
import numpy as np
from experiments.benchmark_flow_retrieval import load
ref, queries, counts = load(Path('results/flow_retrieval_workload_extended_20261125'), 30000)
for name, array in (('reference', ref), ('queries', queries), ('counts', counts)):
    np.save(f'/tmp/w30000_{name}.npy', array)
```

The resulting scores can be checked against the workload certificate with `experiments.benchmark_flow_retrieval.score_hash` (SHA-256 of the `<f8` bytes).

## Native benchmark protocol

`experiments.rust_benchmark` stages copies of the certified reference, queries and counts into a new output directory, then runs one release-mode `rust_bench` process per trial. It checks the staged workload hash, runs the existing 4.50 GiB admission guard before staging and each trial, fixes numeric-library thread limits to one, and samples the child process every 5 ms with a 512 MiB RSS watchdog. Each worker builds once, warms up on 200 queries, times all 16,000 queries in 200-row windows, then measures the same 256 individual rows as the Python benchmark. Each full score digest must match `verified.json`, and the individual scores must match the corresponding batch scores.

The supervisor synchronizes at build/query boundaries, captures whole-child RSS snapshots and sampled phase peaks, and records the macOS `getrusage` process-lifetime peak. Sampled peaks can miss short transients; OS peak includes loading inputs, all phases and score-file serialization. The supervisor's memory is not part of child RSS, unlike the Python benchmark where the interpreter is in the measured process. Persistent bytes sum the logical `arrays()` payloads, not allocator capacities, hidden arrays or object overhead. For bounded inverted/color, `build_scratch_bytes` is the constructor's sum of selected temporary array sizes, not a measured allocation peak; the constructor also allocates a validated counts vector not included in that sum, so the documentation's stronger claim that it counts every temporary is not established. For bounded brute, `query_scratch_bytes` is the reported reusable query-buffer size; it is not all query allocations. Other scratch fields are unavailable. Neither scratch estimates nor RSS are comparable to Python `tracemalloc` allocation peaks.

On macOS the worker obtains `ru_maxrss` directly; other platforms currently report `-1` rather than a process peak. The worker uses the default block/chunk sizes (`32`, `2048`, `4096`), and the Python window size and reference prefixes. As described above, Rust validates but does not actually chunk construction by `build_chunk`. It uses `Instant` and includes score-output copying in batch timing; the Python benchmark includes NumPy output assignment. Input loading, score hashing and output-file writing are outside the timed sections.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
cargo build --release --manifest-path rust/flow_index/Cargo.toml --bin rust_bench
PY=/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3
"$PY" -m experiments.rust_benchmark results/flow_retrieval_workload_extended_20261125 results/rust_light_NEW --sizes 4000 --repeats 1
"$PY" -m experiments.rust_benchmark results/flow_retrieval_workload_extended_20261125 results/rust_main_NEW --sizes 4000 16000 30000 --repeats 3
```

## Native results

The 4,000-row feasibility run completed all seven arms; then all 63 main trials completed (three repetitions per method and size), all with exact certificate digests and no watchdog stops. All 63 score digests and logical resident-array sizes also agree with every corresponding Python `index-main` trial. The data are the real archived workload: SHA-256 `2f85c844d26aded451ca139aa51d6386b63e4114f04bb9e19012cf19d7b7b0fc`; `verified.json` SHA-256 `b028b41cac74757b758209392d71f3ff3886b532678e6aab224b8afe10f7c426`. The reference prefixes and all 16,000 query appearances, 200-row windows and 256 individual queries match the earlier `index-main` campaign. Output is retained locally under `results/rust_review_light_20261126/` and `results/rust_review_main_20261126/` (Git-ignored). An interrupted fixture export also remains under `results/rust_review_parity_20261126/`; do not mistake its incomplete 4,000-row case for a completed parity check.

Summary SHA-256 hashes: Rust main `6ea8f691a73937e2cbb3f4e2cd2981e98a66566195c01cf230dbd0278608abd5`; Rust light `cb18224c078bdf1c9c215b048694aee65e4c2e414622deff2c362015cab911a0`; Python `results/index_opt_main_20261126/summary.json` `2d97c8193b977666cf4d454f3145dd9487de2c4ba0f82ff9b3a313fb5577160d`. The subsequent script-mode and CLI validation fixes were test/CLI-only; neither the retrieval algorithms nor `rust_bench` changed, so no benchmark was rerun and these results remain the recorded campaign.

Host: Apple M2 MacBook Air, eight logical cores, 16 GiB RAM, macOS 15.8.3 (24H241); pinned Python 3.12.0, NumPy 1.26.4, psutil 7.2.2. Rust `rustc 1.100.0 (0ef1bc386 2026-11-09)`, Cargo 1.100.0, LLVM 23.1.5, `aarch64-apple-darwin`. Cargo release profile: `opt-level=3`, `codegen-units=1`, default target CPU, no explicit `RUSTFLAGS` or SIMD intrinsics. The isolated Rust toolchain was installed in the approved temporary directory. CPU affinity was not set. Python and Rust measurements are separate campaigns on the same host, not paired simultaneous runs; differences include runtime, allocator, generated code and implementation details.

The single-repetition 4,000-row feasibility run gave build ms / q/s respectively: brute 1.29 / 65,626; bounded 0.42 / 68,866; inverted 1.21 / 16,149; color 2.16 / 20,940; bounded inverted 0.89 / 16,149; word 1.79 / 20,956; direct 2.29 / 20,896. It was a smoke test, not included in the main medians. Its worker preceded a reporting-only correction that labels bounded inverted scratch as construction scratch rather than query scratch.

Medians of the three trial-level measurements, Rust first and Python second in each pair. `P→R build` is Python build time divided by Rust build time; `R→P q/s` is Rust throughput divided by Python throughput. Both are cross-language implementation comparisons, **not algorithmic speedups**. The Python arm is the archived `index-main` arm from the same host and workload; the two campaigns were run separately, not simultaneously.

| Rows | Method | Build ms R / P | q/s R / P | P→R build | R→P q/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,000 | brute | 0.69 / 1.35 | 68,100 / 17,522 | 1.95× | 3.89× |
| 4,000 | bounded | 0.43 / 1.39 | 68,838 / 10,276 | 3.27× | 6.70× |
| 4,000 | inverted | 1.21 / 3.24 | 16,116 / 2,569 | 2.68× | 6.27× |
| 4,000 | color | 2.12 / 3.64 | 20,945 / 3,265 | 1.72× | 6.42× |
| 4,000 | bounded-inverted | 0.87 / 5.40 | 16,157 / 2,568 | 6.21× | 6.29× |
| 4,000 | bounded-color-word | 1.80 / 64.14 | 20,978 / 3,261 | 35.67× | 6.43× |
| 4,000 | bounded-color-direct | 2.25 / 551.94 | 20,907 / 3,278 | 245.04× | 6.38× |
| 16,000 | brute | 2.75 / 5.52 | 17,135 / 4,332 | 2.01× | 3.96× |
| 16,000 | bounded | 1.66 / 4.46 | 17,263 / 3,906 | 2.70× | 4.42× |
| 16,000 | inverted | 3.95 / 10.46 | 4,149 / 851 | 2.65× | 4.88× |
| 16,000 | color | 7.83 / 11.79 | 5,418 / 1,110 | 1.51× | 4.88× |
| 16,000 | bounded-inverted | 3.48 / 21.03 | 3,998 / 850 | 6.05× | 4.71× |
| 16,000 | bounded-color-word | 6.94 / 250.46 | 5,418 / 1,117 | 36.07× | 4.85× |
| 16,000 | bounded-color-direct | 8.87 / 2,201.00 | 5,430 / 1,118 | 248.25× | 4.86× |
| 30,000 | brute | 4.95 / 10.01 | 9,148 / 2,358 | 2.02× | 3.88× |
| 30,000 | bounded | 3.09 / 8.03 | 9,223 / 2,278 | 2.60× | 4.05× |
| 30,000 | inverted | 7.03 / 18.93 | 2,171 / 480 | 2.69× | 4.53× |
| 30,000 | color | 14.09 / 21.74 | 2,836 / 628 | 1.54× | 4.51× |
| 30,000 | bounded-inverted | 6.48 / 40.00 | 2,163 / 484 | 6.17× | 4.47× |
| 30,000 | bounded-color-word | 13.07 / 469.96 | 2,851 / 640 | 35.96× | 4.45× |
| 30,000 | bounded-color-direct | 16.47 / 4,105.95 | 2,862 / 639 | 249.27× | 4.48× |

Latency p50 in milliseconds, Rust / Python. The 256 individual queries and 200-row windows are fixed and match the Python campaign.

| Rows | Method | 1-row p50 R / P | 200-row p50 R / P |
| ---: | --- | ---: | ---: |
| 4,000 | brute | 0.015 / 0.139 | 2.93 / 11.40 |
| 4,000 | bounded | 0.015 / 0.125 | 2.89 / 19.12 |
| 4,000 | inverted | 0.064 / 0.395 | 12.40 / 77.77 |
| 4,000 | color | 0.051 / 0.307 | 9.55 / 61.01 |
| 4,000 | bounded-inverted | 0.063 / 0.395 | 12.38 / 77.78 |
| 4,000 | bounded-color-word | 0.049 / 0.307 | 9.53 / 61.14 |
| 4,000 | bounded-color-direct | 0.048 / 0.307 | 9.57 / 61.00 |
| 16,000 | brute | 0.059 / 0.512 | 11.66 / 46.05 |
| 16,000 | bounded | 0.059 / 0.449 | 11.58 / 51.15 |
| 16,000 | inverted | 0.245 / 1.193 | 48.26 / 234.93 |
| 16,000 | color | 0.184 / 0.891 | 36.82 / 179.27 |
| 16,000 | bounded-inverted | 0.245 / 1.193 | 48.37 / 235.22 |
| 16,000 | bounded-color-word | 0.184 / 0.892 | 36.89 / 178.81 |
| 16,000 | bounded-color-direct | 0.185 / 0.896 | 36.86 / 178.89 |
| 30,000 | brute | 0.110 / 0.946 | 21.86 / 84.72 |
| 30,000 | bounded | 0.109 / 0.820 | 21.65 / 87.59 |
| 30,000 | inverted | 0.465 / 2.098 | 92.01 / 415.92 |
| 30,000 | color | 0.350 / 1.605 | 69.98 / 317.30 |
| 30,000 | bounded-inverted | 0.465 / 2.097 | 91.90 / 412.89 |
| 30,000 | bounded-color-word | 0.349 / 1.558 | 69.89 / 311.94 |
| 30,000 | bounded-color-direct | 0.348 / 1.560 | 69.63 / 312.43 |

Memory is MiB, medians across trials, Rust / Python. Resident bytes are logical `arrays()` payloads, identical within each layout pair because the bounded constructors preserve the original index representation. The 5 ms sampler can miss a whole construction phase: a build of 0.43–3.09 ms in Rust is often shorter than one sampling interval. Coverage counts sampled trials out of three; `—` means no sample. **A reported construction sample is not a phase peak** and can even be below the measured after-build RSS. Query peak is sampled at 5 ms. OS peak is lifetime `ru_maxrss`/`getrusage` and includes input loading, build, query and output serialization. Rust RSS excludes the Python interpreter and NumPy runtime; Python RSS includes them. These are process measurements, not allocation peaks.

| Rows | Method | Resident B R / P | Sampled build MiB R / P | Sampled query MiB R / P | OS peak MiB R / P |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,000 | brute | 128,228 / 128,228 | 5.92 (1/3) / 39.70 (3/3) | 8.48 / 53.59 | 8.52 / 54.98 |
| 4,000 | bounded | 128,228 / 128,228 | — / 39.70 (3/3) | 6.53 / 48.03 | 6.61 / 49.47 |
| 4,000 | inverted | 913,504 / 913,504 | — / 39.70 (3/3) | 8.72 / 43.36 | 8.81 / 44.70 |
| 4,000 | color | 751,280 / 751,280 | — / 40.00 (3/3) | 8.52 / 43.94 | 8.59 / 45.36 |
| 4,000 | bounded-inverted | 913,504 / 913,504 | — / 39.70 (3/3) | 7.20 / 42.00 | 7.23 / 43.42 |
| 4,000 | bounded-color-word | 751,280 / 751,280 | — / 41.00 (3/3) | 7.09 / 42.11 | 7.45 / 43.75 |
| 4,000 | bounded-color-direct | 751,280 / 751,280 | — / 40.25 (3/3) | 6.95 / 41.11 | 7.19 / 42.92 |
| 16,000 | brute | 512,228 / 512,228 | 15.17 (1/3) / 41.02 (3/3) | 16.31 / 80.00 | 16.59 / 81.41 |
| 16,000 | bounded | 512,228 / 512,228 | — / 41.02 (3/3) | 7.83 / 49.83 | 8.11 / 51.20 |
| 16,000 | inverted | 3,649,504 / 3,649,504 | 11.23 (3/3) / 43.58 (3/3) | 16.06 / 51.67 | 16.11 / 52.95 |
| 16,000 | color | 2,991,048 / 2,991,048 | 11.22 (3/3) / 43.58 (3/3) | 15.36 / 51.03 | 15.58 / 52.39 |
| 16,000 | bounded-inverted | 3,649,504 / 3,649,504 | 10.30 (3/3) / 45.53 (3/3) | 11.00 / 47.42 | 11.28 / 48.77 |
| 16,000 | bounded-color-word | 2,991,048 / 2,991,048 | 6.88 (3/3) / 45.03 (3/3) | 10.39 / 46.75 | 10.67 / 48.08 |
| 16,000 | bounded-color-direct | 2,991,048 / 2,991,048 | 6.86 (3/3) / 44.97 (3/3) | 10.33 / 46.39 | 10.64 / 47.72 |
| 30,000 | brute | 960,228 / 960,228 | 15.61 (3/3) / 72.38 (3/3) | 29.70 / 101.95 | 29.75 / 103.30 |
| 30,000 | bounded | 960,228 / 960,228 | 11.98 (3/3) / 50.58 (3/3) | 13.14 / 52.59 | 13.28 / 54.03 |
| 30,000 | inverted | 6,841,504 / 6,841,504 | 12.02 (3/3) / 51.30 (3/3) | 27.97 / 61.44 | 28.00 / 62.72 |
| 30,000 | color | 5,603,972 / 5,603,972 | 20.91 (3/3) / 53.25 (3/3) | 27.14 / 62.62 | 27.17 / 63.75 |
| 30,000 | bounded-inverted | 6,841,504 / 6,841,504 | 11.64 (3/3) / 50.16 (3/3) | 18.80 / 52.33 | 19.11 / 53.70 |
| 30,000 | bounded-color-word | 5,603,972 / 5,603,972 | 11.66 (3/3) / 49.73 (3/3) | 17.80 / 51.56 | 17.95 / 52.89 |
| 30,000 | bounded-color-direct | 5,603,972 / 5,603,972 | 16.48 (3/3) / 48.86 (3/3) | 17.62 / 51.12 | 17.95 / 52.48 |

The reported selected construction scratch sizes are 4,476 B for bounded inverted, 20,348 B for word color and 16,784 B for direct color at each size; bounded brute's reusable query buffers total 66,560 B. These are calculated buffer totals, not measured allocation peaks, and do not cover all allocations. No Rust allocator tracing was performed; Python `tracemalloc` peaks are allocation estimates for NumPy buffers and are not comparable with Rust RSS.

Native-to-native comparisons at 30,000 rows. The build ratio is bounded/original for a layout family (or direct/word). A ratio below 1 is faster; a memory ratio below 1 means the bounded/later method used less sampled query RSS. Python values are shown only to isolate how much of the construction penalty was language/runtime overhead.

| Comparison | Build ratio Rust / Python | q/s ratio Rust / Python | Sampled query RSS ratio Rust / Python |
| --- | ---: | ---: | ---: |
| bounded / brute | 0.625 / 0.802 | 1.008 / 0.966 | 0.442 / 0.516 |
| bounded-inverted / inverted | 0.922 / 2.113 | 0.996 / 1.010 | 0.672 / 0.852 |
| bounded-color-word / color | 0.927 / 21.616 | 1.005 / 1.020 | 0.656 / 0.823 |
| bounded-color-direct / color | 1.169 / 188.856 | 1.009 / 1.017 | 0.649 / 0.816 |
| bounded-color-direct / bounded-color-word | 1.260 / 8.737 | 1.004 / 0.998 | 0.990 / 0.992 |

**Interpretation and research questions.**

- **Direct vs word refinement in Rust:** direct does not outperform word. At 30,000 rows direct takes 16.47 ms versus 13.07 ms (1.26× slower); it is also slower at 4,000 (2.25 vs 1.80 ms) and 16,000 (8.87 vs 6.94 ms). Throughput is effectively identical (2,862 vs 2,851 q/s at 30,000), as expected from the inherited query path.
- **Bounded partition refinement memory advantage:** it remains visible in process RSS. Bounded color keeps the same 5,603,972-byte logical index as original color but its sampled query peak is 17.80 MiB (word) or 17.62 MiB (direct) versus 27.14 MiB, and OS lifetime peak is 17.95 versus 27.17 MiB. Python showed the same directional advantage (51.56/51.12 vs 62.62 MiB sampled query; 52.89/52.48 vs 63.75 MiB OS peak). Rust's bounded-inverted advantage is also present (18.80 vs 27.97 MiB sampled query). This is a process-memory result; no Rust allocation peak was measured.
- **Native construction penalty:** native execution largely removes it. At 30,000 rows Rust word refinement is 0.927× color's build time (about 7% faster) and direct is 1.169× (about 17% slower). The Python build ratios were 21.6× and 188.9×. The large Python-to-Rust build ratios (36× word, 249× direct) measure language/runtime implementation differences, not an algorithmic improvement; the algorithm and data layout are unchanged.
- **Seven native implementations:** bounded brute is fastest to build (3.09 ms at 30,000) and fastest to query (9,223 q/s), with the smallest 960,228-byte index. Original brute is close in throughput (9,148 q/s) but builds in 4.95 ms and reaches about double the process RSS. Color variants deliver about 2,836–2,862 q/s with a 5.60 MB index; inverted variants about 2,163–2,171 q/s with a 6.84 MB index. Within each layout family, throughput is essentially unchanged because bounded arms inherit the original query path. Bounded-inverted builds slightly faster than inverted in Rust (6.48 vs 7.03 ms) but much faster than in Python (6.17× Python-to-Rust ratio).
- **Limits:** only three unpaired trials per method and size, short builds below the 5 ms sampling interval, no CPU pinning on heterogeneous cores, and background host activity. The Python and Rust campaigns were not simultaneous and include different runtimes and allocators. Cross-language ratios must not be presented as algorithmic speedups, and RSS must not be compared with `tracemalloc` allocations. These results do not support a new algorithm or bitmap indexing; no such change was made.

## Scope

- No Python bindings: the port is a Rust library and a file-based CLI.
- No multithreading, distributed execution or AWS integration. `merge_summaries` is ported and tested locally only.
- The MST/delta compression from [the construction guide's open work](bounded-color-construction.md#scope-and-open-work) is not implemented in either language.
- Packed histogram and partition kNN and the ordinary bitmap index are ported on `experiment/rust-knn-bitmap`; see [native packed kNN and bitmap retrieval](rust-knn-bitmap.md). The `bitmap-opt` arm is in `METHODS` and the `flow-index score` CLI (`--query-word-chunk`).
