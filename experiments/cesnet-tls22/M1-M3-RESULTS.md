# CESNET-TLS22 M1–M3: acquisition, bounded preprocessing and the redundancy gate

**Status:** completed 2026-11-27 on the existing Colima Linux VM. Nothing here is committed. Raw and staged data live outside the repository. Small evidence files are in [`evidence/m1_m3_20261127/`](evidence/m1_m3_20261127/). Dataset provenance is in [DATASET.md](DATASET.md); the design is in [PLAN.md](PLAN.md).

**No index was benchmarked.** Persistent sizes below are exact `arrays()` byte counts of the existing layouts, computed from measured token and color counts. At 30K they were cross-checked against actually built Python and Rust indexes. Construction, temporary-allocation, in-memory-index and query memory were **not measured** in this milestone (§8).

## Verdict

| Question | FS-B: stats + flags + 30-packet sequences (111 features, primary) | FS-A: stats + flags (22 features) |
| --- | --- | --- |
| Color classes `C` at 1M (nonempty tokens `V`) | **459** (487) | **100** (103) |
| Threshold `C < 64⌈F/16⌉` | 448: **not satisfied** | 128: satisfied |
| Color bitmap vs existing packed | **+2.5% larger** (57.38 vs 56.00 B/row) | 21.9% smaller (12.50 vs 16.00 B/row) |
| Color bitmap vs ordinary bitmap (the color effect itself) | −5.7% | **−2.9%** |
| Of which padding-induced | 24 of 28 merges; without them colors save 0.8% | none (no packet sequences) |
| Source of the gap to packed | — | The bitmap encoding against the packed layout's 16-cell word padding and 4-bit booleans. **Not** colors; the ordinary bitmap is already 19.5% smaller |

**Decision (PLAN.md §9 gate): color classes do not provide a meaningful persistent-storage advantage on CESNET-TLS22.**
- On the CESNET-specific representation (FS-B), the color bitmap is larger than packed, and nearly all its merges are padding artifacts.
- On FS-A, colors remove 3 of 103 bitmaps.
- No further color optimization is justified.

The redundancy that does exist is **row-level duplication created by binning**. At 1M rows, 66.3% (FS-A) and 16.6% (FS-B) of binned rows repeat an earlier row, while raw rows are 99.97% distinct. Token-level colors do not exploit this.

## Pipeline and measured preprocessing memory

Every stage ran as **one fresh process in one fresh container** (Python 3.12.16, numpy 1.26.4, pyarrow 23.0.1, PyTables 3.11.1), with a hard 3 GiB memory cap, swap off, one numeric thread and the repository's 4.50 GiB admission guard. Each stage ran twice:
- **RSS run:** OS view.
- **Heap run:** `tracemalloc`; its own bookkeeping would perturb RSS.

The heap run reproduced every output byte for byte (Parquet, edges, staged matrices, statistics).

| Stage (input → output) | Wall s | Baseline RSS MiB | Process VmHWM MiB | Stage increment MiB | cgroup `memory.peak` MiB (page cache at exit) | tracemalloc peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 verify (1.29 GB file: SHA-256, MD5, multipart ETag) | 13.0 | 39.3 | 61.6 | 22.3 | 1,301.8 (1,271.7) | — |
| M1 inspect (full bounded scan of 10M rows) | 26.6 | 39.5 | 464.3 | 424.8 | 1,711.6 (1,284.5) | 180.8 |
| M2 sample (hash ranks; 1.4M + 2K raw rows → Parquet) | 30.8 | 64.2 | 428.7 | 364.5 | 1,812.7 (1,437.4) | 197.6 |
| M2 edges, first version (`read_table` with filter) | 2.7 | 151.8 | **928.0** | **776.2** | 1,074.2 | 93.5 |
| M2 edges, bounded batches (used) | 2.4 | 151.8 | 380.6 | 228.7 | 518.4 (221.2) | 92.9 |
| M2 stage (bin → int8 matrices; 144.5 MB staged) | 9.6 | 151.9 | 536.9 | 385.0 | 836.8 (434.2) | 245.1 |
| M3 stats (partitions, duplicates, layouts; 1M rows) | 10.9 | 39.5 | 387.9 | 348.4 | 513.2 (104.6) | 341.7 |

How to read the columns:
- **VmHWM** is the kernel's peak resident set for the process. The increment subtracts the RSS at stage entry, which covers the interpreter and imports (pandas, scipy and pyarrow raise it to 152 MiB).
- **cgroup peak** is container-wide and includes the page cache of files read. For the HDF5 stages that cache is about 1.3–1.4 GiB, the input file itself. It is not process memory.
- **tracemalloc** counts Python and NumPy allocations only. It excludes Arrow's memory pool and PyTables/blosc buffers, which is why it sits far below VmHWM.

**Preprocessing can dominate peak memory.**
- The first `edges` implementation read the whole 1.4M-row Parquet into Arrow before filtering to the 100K edge-fit rows: 928 MiB VmHWM. Bounded batches cut that to 381 MiB with byte-identical edges.
- Every preprocessing peak (381–537 MiB) exceeds the packed and bitmap layouts at 1M (at most 61 MB). Only the uint32 posting layouts (76–444 MB) are of comparable size.
- The larger remaining peaks have identifiable causes:
  - inspect: holding and sorting all 10M IDs for the uniqueness check;
  - sample: 5.18M row hashes;
  - stage: the staged output matrices themselves;
  - stats: the exact `np.unique` over 1M × 111 binned rows.

## Sampling and feature sets

- **Reference population:** W-2021-40 (5,178,586 rows).
- **Row order:** rows are ordered by SplitMix64 of (seed 20261127, day table, row position).
  - Ranks 0–999,999 form the nested reference sizes 30K / 100K / 500K / 1M.
  - Ranks 1.0M–1.1M are the edge-fit rows.
  - Ranks 1.1M–1.4M are three disjoint 100K draws.
- **Queries:** 2,000 rows from W-2021-41, staged for later milestones.
- **Every row is real.** None is replicated or removed.
- **Labels:** `APP` and `CATEGORY` (and the key) are in separate files and are never features. Tests assert this.
- **Binning:** the existing `drift_psi.fit_reference` (deciles, merged duplicate edges, constant features dropped), fit **only on the edge-fit rows**, then the existing `bin_indices`.
  - This deliberately replaces the PLAN's earlier "direct codes for categoricals" idea: one uniform binning keeps the original 57-feature workload's semantics.
  - Five features are constant on the edge-fit rows and were dropped: `FLAG_URG`, `FLAG_URG_REV`, `FLAG_ACK`, `FLAG_PSH`, `PPI_IPT_1`.
- **Padding encoding:** the dataset's zero padding is kept as a value. No missing cells result, so the packed layout stays valid (its nibble layout needs complete references with at most 15 bins).

| Set | F | Vocabulary T | Nonempty V (1M) | Max bins | Per-feature entropy |
| --- | ---: | ---: | ---: | ---: | ---: |
| FS-A: 8 stats + `TCP_FLAGS`/`_REV` + 12 non-constant `FLAG_*` | 22 | 111 | 103 | 10 | 32.3 bits/row |
| FS-B: FS-A + 89 non-constant `PPI_{IPT,DIR,SIZE}_{i}` | 111 | 514 | 487 | 10 | 157.1 bits/row |

## Color classes, layouts and the threshold

Layout bytes are the exact `arrays()` totals of the existing layouts:
- `BoundedBruteForce` (packed);
- Rust `BitmapIndex` (`bitmap-opt`, one u64 bitmap per nonempty token);
- `InvertedIndex` with and without colors.

"Color bitmap" is the same bitmap layout with one bitmap per color class: the Mantis-inspired representation, computed, not built.

| Set | N | V | C | Packed B/row | Bitmap | Color bitmap | Inverted postings | Color postings | Threshold met |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| A | 30K | 103 | 97 | 16.00 | 12.91 | 12.16 | 88.02 | 71.80 | yes |
| A | 100K | 103 | 99 | 16.00 | 12.89 | 12.39 | 88.01 | 75.77 | yes |
| A | 500K | 103 | 99 | 16.00 | 12.88 | 12.38 | 88.00 | 75.76 | yes |
| A | 1M | 103 | 100 | 16.00 | 12.88 | 12.50 | 88.00 | 76.00 | yes |
| B | 30K | 487 | 456 | 56.01 | 61.02 | 57.14 | 444.08 | 366.24 | **no** |
| B | 100K | 487 | 458 | 56.00 | 60.93 | 57.30 | 444.03 | 370.41 | **no** |
| B | 500K | 487 | 458 | 56.00 | 60.89 | 57.26 | 444.01 | 370.41 | **no** |
| B | 1M | 487 | 459 | 56.00 | 60.88 | 57.38 | 444.00 | 370.65 | **no** |

Totals at 1M rows:

| Set | Packed | Bitmap | Color bitmap | Inverted postings | Color postings |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 16,000,088 | 12,875,716 | 12,500,716 | 88,000,544 | 76,000,944 |
| B | 56,000,444 | 60,878,396 | 57,378,396 | 444,002,512 | 370,651,176 |

**Scaling:**
- `C` **rises** slightly with N (FS-B 456 → 459). More rows split posting lists that were equal by chance.
- Per-row sizes are flat. All layouts grow linearly, so no layout becomes sublinear at larger N.

**Variance:** the three disjoint draws give C = 97–99 (A, 30K), 99–100 (A, 100K), 456–458 (B, 30K) and 458–459 (B, 100K). The conclusions do not depend on the draw.

**Cross-checks**, all passing (`stats.json` → `crosscheck`, `rust_check.json`):
- At 30K, for both sets, the chunked partition (exact per-chunk bit-vector equality combined with the existing `merge_summaries`) equals `refine_partition_word`, `InvertedIndex(colors=True)` and the Rust `flow-index partition` (97 and 456 classes).
- The computed packed, inverted and color-postings bytes equal the actual Python `arrays()` bytes.
- The computed bitmap bytes equal the arrays persisted by the unmodified Rust `bitmap-opt` (387,172 and 1,830,620 B).
- Rust `bounded` and `bitmap-opt` scores are bit-identical for all 2,000 queries.

### Why FS-A meets the threshold (mechanism, from the counts)

The packed layout stores 16 four-bit cells per u64 word. FS-A's 22 features occupy 2 words = 128 bits per row:
- 88 bits hold values and **40 bits are word padding**.
- The 12 boolean flags cost 4 bits each.

The ordinary bitmap spends one bit per nonempty token:
- 103 bits in all: 24 for the flags and 79 for the multi-bin features.
- It wins on the flags (24 vs 48 bits) and the padding (0 vs 40 bits).
- It loses on multi-bin features (79 vs 40 bits).

Colors remove 3 more bits: identical lists among rare flag values, e.g. `{FLAG_ACK_REV=0, FLAG_PSH_REV=0, FLAG_SYN=0, FLAG_SYN_REV=0}`.

Against a padding-free 4-bit layout (88 bits per row), the color bitmap (100 bits) would be 13.6% **larger**. The FS-A result is a property of the existing packed layout's rounding, not evidence for color classes. FS-B's 111 features fill 7 words almost exactly (112 cells), and there the bitmap layouts lose.

### Padding attribution (FS-B, 1M)

A class is counted as padding-induced if its token list equals "flows padded at packet position i" or "flows with a real packet at position i", for some i.

| Category | Tokens | Classes | Excess duplicate lists |
| --- | ---: | ---: | ---: |
| Padding-induced | 49 | 25 | **24** |
| Other | 438 | 434 | 4 |

- **Padding-induced (24 merges):**
  - `PPI_SIZE_i#bin0 ≡ PPI_DIR_i#bin1` for i = 9–30 (22 merges).
  - `PPI_LEN#bin0 ≡ PPI_DIR_8#bin1 ≡ PPI_SIZE_8#bin0` (2 merges).
  - Singletons `PPI_DIR_7#bin1` and `PPI_LEN#bin8`.
- **Other (4 merges):** a single class of rare flag-absent and first-packet-direction tokens, involving `PPI_DIR_1`.
- Padding gets its own decile bin only from position 8 on, where at least 10% of flows are padded. Below that it shares the smallest real bin.
- Without the padding merges, colors would save **4 of 487 bitmaps (0.8%)**.
- **Encoding padding as missing instead** (analysis only; it changes the score denominator and forces packed onto int16 cells): V = 440, C = 436, and 81 features would need missing-row bitmaps. That totals 436 + 81 = 517 bits per row, against 448 for packed.

There is no meaningful packet-sequence redundancy at the token level beyond padding.

## Duplicate rows (counted, never removed)

| Set | N | Distinct binned rows | Distinct fraction | Rows in duplicate groups | Max multiplicity | Distinct raw rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 30K | 21,502 | 71.7% | 11,410 | 166 | 30,000 (100%) |
| A | 100K | 59,022 | 59.0% | 52,170 | 488 | 99,998 |
| A | 500K | 206,187 | 41.2% | 349,791 | 2,506 | 499,929 |
| A | 1M | 337,001 | **33.7%** | 768,468 | 4,992 | 999,715 (99.97%) |
| B | 30K | 28,382 | 94.6% | 2,273 | 85 | 30,000 |
| B | 100K | 91,587 | 91.6% | 11,306 | 266 | 99,998 |
| B | 500K | 430,597 | 86.1% | 88,280 | 1,278 | 499,929 |
| B | 1M | 833,734 | **83.4%** | 207,194 | 2,531 | 999,715 |

- **Raw rows:** two independent 64-bit fingerprints of the projected raw values.
- **Duplication is created by binning**, and it grows with N.
- **In FS-B it is concentrated in short flows.** At 1M, the distinct fraction is 30.8% for `PPI_LEN` 3–4 (30,697 rows), 63.1% for 5–9, 86.6% for 10–19, 98.3% for 20–29 and 99.0% for 30.
- **Multiplicity mapping (analytic only, not built):** distinct rows stored packed once, plus a row-to-distinct-row ID map. That would be 7.77 B/row (A) and 49.19 B/row (B) at 1M, against 16.00 and 56.00 for packed. This is the existing follow-up "Bw" weighted-dedup idea. It is not part of the primary baseline, needs separate approval, and changes the access pattern: row IDs become an indirection.

## Not measured in this milestone

| Quantity | Status |
| --- | --- |
| Input loading | Measured as the inspect and sample scans (above) |
| Preprocessing | Measured per stage (above) |
| Index construction | **Not measured.** No index campaign ran; the 30K cross-check builds were unmeasured |
| Temporary allocations during construction | **Not measured** |
| Persistent index | **Exact layout byte counts** (computed, cross-checked at 30K); in-memory heap or RSS of a built index not measured |
| Query memory | **Not measured** |

## Reproduce

Run on a Linux host with Docker (here, the existing Colima VM) from the repository root. Data go to `CESNET_TLS22_ROOT` (default `~/data/cesnet-tls22`); output directories must be new.

```sh
D=${CESNET_TLS22_ROOT:-$HOME/data/cesnet-tls22}; R=experiments/cesnet-tls22/run_in_vm.sh
mkdir -p "$D/raw" "$D/env"
curl -sS -L --fail -C - -o "$D/raw/CESNET-TLS22-XS.h5" -D "$D/raw/download_headers.txt" \
  'https://liberouter.org/datazoo/download?bucket=cesnet-tls22&file=CESNET-TLS22-XS.h5'
docker run --rm -v "$D/env":/env python:3.12-slim-bookworm sh -c 'python -m venv /env/linux-py312 &&
  /env/linux-py312/bin/pip install numpy==1.26.4 pyarrow==23.0.1 psutil==7.2.2 tables==3.11.1 PyYAML==6.0.4 pandas==2.3.3 scipy==1.15.2'
$R experiments.cesnet_tls22_prepare verify  "$D/raw/CESNET-TLS22-XS.h5" "$D/raw/download_headers.txt" "$D/runs/m1_verify"
$R experiments.cesnet_tls22_prepare inspect "$D/raw/CESNET-TLS22-XS.h5" "$D/runs/m1_inspect"
$R experiments.cesnet_tls22_prepare sample  "$D/raw/CESNET-TLS22-XS.h5" "$D/runs/m2_sample"
$R experiments.cesnet_tls22_prepare edges   "$D/runs/m2_sample" "$D/runs/m2_edges"
$R experiments.cesnet_tls22_prepare stage   "$D/runs/m2_sample" "$D/runs/m2_edges" "$D/runs/m2_stage"
$R experiments.cesnet_tls22_stats run "$D/runs/m2_stage" "$D/runs/m3_stats" --crosscheck 30000
# Heap runs: add --trace before the subcommand and use new output directories.
# Rust cross-check (unmodified binary, build output outside the repository):
docker run --rm -e CARGO_TARGET_DIR="$D/rust-target" -v "$PWD":/repo:ro -v "$D/rust-target":"$D/rust-target" \
  -w /repo/rust/flow_index rust:1.100.0-bookworm cargo build --release --locked --offline --bin flow-index
$R experiments.cesnet_tls22_rust_check "$D/rust-target/release/flow-index" "$D/runs/m2_stage" "$D/runs/m3_stats" "$D/runs/m3_rust_check"
$R unittest tests.test_cesnet_tls22
```

Expected hashes: the XS file is `b8292b40…0fdd` (DATASET.md). The staged-file SHA-256s are in `evidence/m1_m3_20261127/stage.json`; a rerun with the same seed must reproduce them.
