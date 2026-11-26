# Rust port of the exact retrieval indexes

**Status:** implemented in `rust/flow_index/` and verified byte for byte against the Python implementations on 2026-11-26 (see [Verification](#verification)). **No performance measurements have been made with the port.** Nothing in this page is a speed or memory claim, and the [benchmark campaign](bounded-color-construction.md#index-benchmark-plans-and-campaign) numbers are Python-only.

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
- **`scratch_bytes()` reports Rust allocations, not Python's estimate.** For `BoundedInvertedIndex` it is the total size of every construction temporary the Rust constructor allocates (persistent arrays excluded), an upper bound on its scratch peak. It depends on the vocabulary, the number of features and the number of colors, not on the reference rows. For `BoundedBruteForce` it is the reusable query buffers after the first query: a `query_block x ref_chunk` accumulator (`u8` up to 255 features, else `u16`, as in Python) plus the packed query block, or the two `u16` buffers when unpacked. It is smaller than Python's value because the XOR/shift steps need no buffers. Neither value is a measured RSS.
- **Word-parallel refinement** sorts the vocabulary by `(previous class, mask, token)`, which is exactly the order of Python's stable `np.lexsort((pair_mask, pair_class))`. Within a class the first mask group keeps the class; Python picks the zero-mask group when there is one, and that group always sorts first, so the two rules are the same. `class_size` is maintained but never read, as in Python.
- **Direct refinement** is a line-by-line port: count, split, reassign and reset passes per row over preallocated arrays.
- **Color queries** group the query's colors by sorting at most one ID per feature instead of `np.bincount` over all colors. The traversal order (ascending color), weights and `Work` counters are unchanged.
- The public refinement functions reject bins at or above a feature's domain. Python does not check there; the constructors validate first in both languages.

## Build and test

```sh
cd rust/flow_index
cargo build --release        # target/release/flow-index
cargo test --release         # 9 self-contained tests; also run `cargo test` to enable overflow checks
```

`tests/port.rs` needs no Python. It covers the hand-checked cases from the Python suites, the rejections, and a randomized check over 400 references with duplicated columns, missing cells, empty and unseen tokens and random block sizes. In that check, direct refinement, word refinement at 1/7/63/64 bits, a two-shard merge and the original color grouping all agree. All seven arms give bit-identical scores, also when queries are scored in small windows, and each bounded arm reproduces its original's arrays and `Work`.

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

**Not yet verified on the real workload.** Only the shape-matched synthetic stand-in (`results/brute_memory_workload_synthetic_20261125`) exists on this machine. On the Mac with the verified workload, run `scripts/rust_parity.sh results/flow_retrieval_workload_extended_20261125 1000 30000`.

## Command-line interface for evaluation

```sh
flow-index score --method M --reference R.npy --counts C.npy --queries Q.npy --out SCORES.npy \
                 [--arrays-dir DIR] [--work WORK.npy] [--query-block N] [--ref-chunk N] [--build-chunk N]
flow-index partition --strategy word|direct --reference R.npy --counts C.npy --out-dir DIR [--word-bits N]
```

`M` is one of the harness arms: `brute`, `bounded`, `inverted`, `color`, `bounded-inverted`, `bounded-color-word`, `bounded-color-direct`. Unset block sizes take the harness defaults (`query_block=32`, `ref_chunk=2048`, `build_chunk=4096`). Output paths must not exist. The CLI reports no timings. Process RSS includes the loaded `.npy` inputs and, for `score`, the whole query batch and its scores. Time and measure inside your own harness, or call the library directly (`AnyIndex::build`, then `score` on `MatrixRef` windows such as the harness's 200-row windows and single rows).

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

## Scope

- No Python bindings: the port is a Rust library and a file-based CLI.
- No multithreading, distributed execution or AWS integration. `merge_summaries` is ported and tested locally only.
- The MST/delta compression and bitmap indexes from [the construction guide's open work](bounded-color-construction.md#scope-and-open-work) are not implemented in either language.
