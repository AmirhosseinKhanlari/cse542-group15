# CESNET-TLS22 M4-M1: memory-efficient exact kNN with a Mantis-inspired, class-grouped RRR bitmap index

**Status:** <!--STATUS-->DRAFT: the second run (run 2) is still running. Sections marked **PENDING** depend on its unfinished trials.<!--/STATUS-->

**Primary objective:** reduce the memory needed for exact historical kNN retrieval over categorical network-flow data on resource-constrained machines. Query latency is secondary; exactness is mandatory.

**Scope:** 1M real CESNET-TLS22 rows (FS-A: 22 features; FS-B: 111 features). Local Colima VM only. No AWS, no 10M runs, no LSH or MST.

**Related documents:** [plan](M4-M1-RUST-PLAN.md), [Mantis audit](M4-M-MANTIS-RESULTS.md), [M4-Q](M4-Q-RESULTS.md), [PLAN.md §0.8](PLAN.md). Evidence is in [`evidence/m4m1_20261128/`](evidence/m4m1_20261128/).

## 1. What was implemented: Mantis components, Mantis-inspired components and RRR-only

The system is a **Mantis-inspired, class-grouped RRR bitmap index** with streaming construction and k-stop retrieval. It is native Rust (`rust/flow_index/src/{rrr,mantis,stream}.rs`), with no new dependencies. It is **not** the complete Mantis architecture.

| Component | Published Mantis | This implementation | Classification |
| --- | --- | --- | --- |
| Key → class map | Counting quotient filter (CQF) over k-mer hashes | Dense `u32` array, token → class (≤ 514 keys) | **CQF not implemented** (adapted to a dense array) |
| Equivalence-class table (store each distinct posting/colour vector once) | Hash-detected (MurmurHash128, unverified) | Exact (`refine_partition_word` per row chunk + `merge_summaries`) | Mantis component, ported with exact detection |
| Abundance-ordered class IDs | Yes (`build_main`) | Yes (arm `mantis`) | Mantis component, ported. **Measured contribution: 0 bytes** (§3) |
| Class storage | `sdsl::rrr_vector<63>` buckets, class *i* at offset *i* × length | One RRR-63 stream (`rrr.rs`, sdsl block layout), fixed-length segments | Mantis component, ported (RRR re-implemented natively) |
| Class decode | `get_int(offset, 64)` on demand | `RrrView::get_word` (random) and `Cursor` (sequential block decode) | Mantis component, ported |
| Construction | Uncompressed `bv_buffer` of whole classes, then serialize | Streaming: two passes over row chunks; (chunk × class) segments encoded immediately | Adapted (bounded memory) |
| MST delta compression | Mantis-MST (de Bruijn-neighbour edges) | Not implemented: failed the feasibility gate (1.7–2× *larger* than plain) | **MST not implemented** |
| Decoded-class LRU cache | MST query path | Not implemented. Instead, batch-level block decode with a bounded buffer | Not ported |
| RRR codec alone | — | `rrr_tokens` arm: RRR over token bitmaps, no classes | **RRR-only baseline, not Mantis** |
| Colour classes over plain bitmaps | — | `plain_classes`, and M4-Q's D/Dk | **Mantis-inspired** (dedup only) |
| k-stop | — | Same algorithm as `BitmapKnnIndex::histogram_kstop` (from `local-research-followups` `91f35cd`) | Not Mantis |
| Heap vs mmap loading | Whole RRR files read into RAM | Model A (heap) and Model B (mmap; only touched pages resident) | Extension for constrained memory |

## 2. Arms and method

| Arm | Layout | Grouping | Loader |
| --- | --- | --- | --- |
| `ck` (existing Bitmap + k-stop) | Plain `BitmapKnnIndex` | Tokens | Existing whole-matrix `.npy` loader |
| `b` (existing packed histogram) | Packed `KnnIndex` | — | Existing whole-matrix loader |
| `plain_tokens` | Plain segments | Tokens | Streaming |
| `plain_classes` | Plain segments | Exact classes, abundance IDs | Streaming |
| `rrr_tokens` | RRR-63 | Tokens | Streaming |
| `rrr_classes` | RRR-63 | Exact classes, first-token order (the M4-Q D grouping) | Streaming |
| `mantis` | RRR-63 | Exact classes, abundance IDs | Streaming |

**Host and environment:**
- Existing Colima VM (aarch64, 6 vCPU, 8 GiB, Linux 6.8, cgroup v2, no swap) on an Apple M2.
- One fresh container per trial. Capped trials use `docker --memory X --memory-swap X`; OOM is read from `State.OOMKilled`.
- 4.5 GiB VM free-memory guard before every trial.
- Binaries: run 1 `5b6ba2d1…`; run 2 `37785f52…`. Builds were byte-identical across them (§3).

**Data and queries:**
- The M4-Q 1M staged references.
- **The first 200 of the 1,500 M4-Q evaluation queries** (W-2021-41, disjoint from the reference). 20 warmup queries, 32 single-query latency calls, one 200-query window.
- One vote class (neighbour counts).
- Configurations: k = 10 at the tight radius (FS-A r = 0, FS-B r = 1) and the unbounded radius (r = F).

**Evidence locations:**
- Raw trial logs: `~/data/cesnet-tls22/m4m1/run{1,2}/trials.jsonl` (outside Git).
- Merged tables: `evidence/m4m1_20261128/`.

## 3. Index size (1M rows; exact payload bytes, verified)

| Arm | FS-A payload | vs plain tokens | FS-B payload | vs plain tokens |
| --- | ---: | ---: | ---: | ---: |
| `plain_tokens` | 13,289,472 | 1.00× | 62,834,688 | 1.00× |
| `plain_classes` | 12,902,400 | 1.03× (−2.9%) | 59,222,016 | 1.06× (−5.7%) |
| `rrr_tokens` (RRR-only) | 7,321,952 | 1.82× (−44.9%) | 36,964,096 | 1.70× (−41.2%) |
| `rrr_classes` | 7,272,792 | 1.83× (−45.3%) | 34,274,408 | 1.83× (−45.5%) |
| `mantis` (classes + abundance IDs + RRR) | 7,272,792 | 1.83× (−45.3%) | 34,274,408 | 1.83× (−45.5%) |

**Where the saving comes from:**
- **RRR does almost all of it:** −44.9% (FS-A) and −41.2% (FS-B).
- **Class grouping on top of RRR** saves 0.7% on FS-A (3 of 103 bitmaps merged) and 7.3% on FS-B (28 of 487).
- **Abundance-ordered IDs save 0 bytes.** `rrr_classes` and `mantis` have exactly the same payload on both feature sets.

**Payload breakdown** (`mantis`, RRR sections):

| | Class bits | Offsets | Samples |
| --- | ---: | ---: | ---: |
| FS-A | 1,228,800 | 5,634,392 | 409,600 |
| FS-B | 5,640,192 | 26,754,152 | 1,880,064 |

The class bits are 6 per 63-bit block, as in sdsl. The samples are one 64-bit pointer per 32 blocks.

**Comparison with M4-Q's kNN layouts** (they include class masks and labels): Ck 13.0 / 61.0 MB; packed B 17.0 / 57.0 MB. The class-grouped RRR index is 2.3× (FS-A) and 1.7× (FS-B) smaller than packed.

**Reconstruction:** every index of every arm decodes to the exact original bitmaps and class masks (`mismatched_words = 0`, full 1M rows, 10 indexes). Run 2 rebuilt all 8 run-1 indexes **byte-identically** (SHA-256 recorded in `evidence/m4m1_20261128/index_sha256.txt`).

## 4. Construction memory (streaming builder)

| 1M rows | Run 1 VmHWM | Run 2 VmHWM (fixed builder) | Run 2 heap peak | Run 2 build time |
| --- | ---: | ---: | ---: | ---: |
| FS-A `plain_tokens` | 5.7 MiB | 4.4 MiB | 3.1 MiB | 114 ms |
| FS-A `rrr_tokens` | 9.2 MiB | 5.5 MiB | 4.1 MiB | 131 ms |
| FS-A `mantis` | 9.8 MiB | 5.4 MiB | 4.1 MiB | 173 ms |
| FS-B `plain_tokens` | 19.5 MiB | 12.8 MiB | 11.5 MiB | 693 ms |
| FS-B `rrr_tokens` | 37.6 MiB | 17.7 MiB | 15.9 MiB | 641 ms |
| FS-B `mantis` | 35.6 MiB | 17.8 MiB | 15.6 MiB | 864 ms |

The run-2 fix (verified byte-identical output) removed two sources of memory:
- the duplicate raw input buffer: `int8` files are now read straight into the chunk buffer;
- the in-memory RRR class and sample streams and their copy at assembly: both are now streamed to disk per chunk.

**For comparison:** the M4-Q whole-matrix loader peaks at 36 MiB (FS-A) and 167 MiB (FS-B) before any index exists.

**Capped builds** (cgroup memory.max, swap off): <!--CAPBUILD-->PENDING final merge.<!--/CAPBUILD-->

## 5. Query-time memory (uncapped, median of 2 repetitions; peak RSS = VmHWM)

| Arm (heap mode) | FS-A VmHWM | FS-A anon at load | FS-B VmHWM | FS-B anon at load |
| --- | ---: | ---: | ---: | ---: |
| `ck` (existing loader) | 36.1 MiB | 21.2 MiB (decoded input) | 167.0 MiB | 106.0 MiB |
| `b` (existing loader) | 39.4 MiB | 21.2 MiB | 162.4 MiB | 106.0 MiB |
| `plain_tokens` | 15.4 MiB | 13.0 MiB | 63.9 MiB | 60.4 MiB |
| `plain_classes` | 15.0 MiB | 12.7 MiB | 60.4 MiB | 57.0 MiB |
| `rrr_tokens` | 9.9 MiB | 7.3 MiB | 39.9 MiB | 35.7 MiB |
| `mantis` | 9.9 MiB | 7.3 MiB | 37.3 MiB | 33.2 MiB |
| `rrr_classes` | <!--Q_A_RC-->PENDING<!--/Q_A_RC--> | | <!--Q_B_RC-->PENDING<!--/Q_B_RC--> | |

The two savings are separate:
- **Streaming** (`ck` → `plain_tokens`, same plain bitmaps): −57% on FS-A (36.1 → 15.4 MiB) and −62% on FS-B (167 → 63.9 MiB). This removes the decoded input matrix and the loader's copy.
- **Compression** (`plain_tokens` → `rrr_tokens` / `mantis`): −36% on FS-A (15.4 → 9.9 MiB) and −38% / −42% on FS-B (63.9 → 39.9 / 37.3 MiB).
- **Together:** −73% (FS-A) and −78% (FS-B) against the existing Ck path.

**Mmap mode (Model B):**
- Anonymous memory is 0.2–0.3 MiB after load and 1.1–2.7 MiB during queries. The index is held as **file-backed, reclaimable** pages (8.8–8.9 MiB FS-A, 34.6–37.1 MiB FS-B for RRR/`mantis`).
- Peak RSS equals heap mode, but most of it can be reclaimed under memory pressure.

**Query working memory** (heap above load): 0.6–2.4 MiB at batch 1. Batch 8 adds about 5 MiB (FS-A) or 10 MiB (FS-B) of counter planes.

## 6. Decompression and query cost (secondary)

| | FS-A | FS-B |
| --- | --- | --- |
| RRR sequential decode | 38–40 MB/s | 34–36 MB/s |
| RRR random 64-bit `get_word` | 0.55–0.57 µs | 0.77–0.91 µs |
| Plain words (heap) | ≈ 30–40 GB/s | ≈ 30–40 GB/s |
| Plain words (mmap, first touch) | ≈ 2.5–3 GB/s | ≈ 2.5–3 GB/s |

| q/s, uncapped (tight / broad) | FS-A | FS-B |
| --- | --- | --- |
| `ck` | 2,845 / 2,458 | 613 / 353 |
| `plain_tokens` heap | 1,684 / 1,664 | 296 / 330 |
| `plain_tokens` mmap | 1,640 / 1,693 | 345 / 436 |
| `rrr_tokens` heap | 13.3 / 13.8 | 2.1 / 3.5 |
| `mantis` heap | 13.6 / 13.7 | 3.4 / 4.4 |
| `rrr_tokens` / `mantis`, batch 8 (tight) | 33.7 / 33.4 | 5.8 / 6.8 |

**Why compressed queries are slow:**
- Exact k-stop must accumulate every row, so each query decodes every selected bitmap in full: F × 1M bits per query (about 2.75 MB for FS-A, about 14 MB for FS-B).
- At about 35–40 MB/s that is 70 ms (FS-A) and 250–500 ms (FS-B) per query, about **120–200× slower than plain streamed bitmaps**.
- Batching shares block-level decompression across queries (2.4–3.2× more throughput at batch 8) for a bounded memory cost. Single-query latency doesn't change.
- The decoder is a correctness-first implementation (combinatorial unranking with binary search per set bit). Faster decoders, such as table-driven or SIMD ones, are untested.

FS-B timings vary across repetitions (for example, `rrr_tokens` tight is 2.1 q/s uncapped against 3.5 q/s at the 128 MiB cap) because the host was shared. Treat ratios within about 2× as noisy.

## 7. Memory caps (cgroup v2, swap off; tight configuration)

These are run-1 results; run 2 adds `rrr_classes`.

| Arm and mode | FS-A 32 MiB | FS-B 128 MiB | FS-B 64 MiB | FS-B 32 MiB |
| --- | --- | --- | --- | --- |
| `ck`, `b` (existing loader) | **OOM** | **OOM** | **OOM** | **OOM** |
| `plain_tokens` / `plain_classes` heap | ok (1,786 / 1,964 q/s) | ok | ok | **OOM** |
| `plain_tokens` / `plain_classes` mmap | ok | ok (588 / 690 q/s) | ok | ok, but **18.4 / 22.3 q/s** (page reclaim and refault) |
| `rrr_tokens` / `mantis` heap | ok (13.8 / 14.1 q/s) | ok | ok | **OOM** (needs 37–40 MiB) |
| `rrr_tokens` / `mantis` mmap | ok | ok | ok | ok, 3.3 / 4.1 q/s (≈ uncapped) |
| `rrr_tokens` / `mantis` heap, batch 8 | ok | ok | ok | **OOM** |

**Caveat for slower storage:** at 32 MiB, plain mmap (a 62 MB file) survives by evicting and re-reading index pages. Here those reads come from the host's page cache through virtiofs, which is far faster than an SD card or an HDD. On slow storage the plain-mmap collapse would be much worse, while the compressed mmap index (34–37 MB) needs far fewer refaults. This environment can't quantify that difference.

**cgroup `memory.peak`** in capped runs includes reclaimable page cache from reading the input and index files, so it often equals the cap. Peak RSS (VmHWM) and anonymous RSS are the meaningful process figures.

## 8. Fair constrained-memory comparison (one shared budget per feature set)

<!--FAIR-->PENDING: run 2's fair phase (FS-A 12 MiB, FS-B 48 MiB; five streamed arms; heap and mmap; 2 repetitions).<!--/FAIR-->

## 9. Correctness

- **Reconstruction:** 10 of 10 indexes decode exactly at 1M rows (bitmaps and class masks).
- **Rust tests:** 51 pass. These include RRR round-trips at every popcount, rank bijection, repeated stream drains, and streamed index ≡ `BitmapKnnIndex::histogram_kstop` cells and votes for tokens, classes (abundance and canonical), heap and mmap, single- and multi-chunk references (140K rows), widths up to 111 features, and batch sizes 2–64.
- **Run 1 oracle check:** **142 / 142** query trials have exact votes against the M4-Q NumPy oracle (first 200 queries), and **44 / 44** have exact per-distance cells up to each query's cutoff.
- **Final merged verification** (run 1 + run 2): <!--VERIFY-->PENDING.<!--/VERIFY-->

## 10. Limitations

- Results come from one VM on a shared laptop, with 200 queries per trial. FS-B compressed timings are noisy.
- One vote class. Multi-class votes (21 categories or 191 services) are untested (M4-Q2).
- Compressed query speed is dominated by the decoder. The decoder hasn't been optimized.
- Model B's page-cache behaviour reflects virtiofs and host caching, not slow storage.
- **Not implemented:** CQF, Mantis-MST and the decoded-class cache. The `mantis` arm is a Mantis-inspired class-grouped RRR index, not the complete Mantis architecture.
- No 10M runs; no AWS.

## 11. Recommendation

<!--RECOMMEND-->PENDING final results.<!--/RECOMMEND-->

## Reproduce

```sh
D=~/data/cesnet-tls22
docker run --rm -e CARGO_TARGET_DIR=$D/rust-target -v "$PWD":/repo:ro -v $D/rust-target:$D/rust-target \
  -w /repo/rust/flow_index rust:1.100.0-bookworm cargo build --release --locked --offline --bin mantis_bench
python3 -m experiments.cesnet_tls22_mantis_bench run $D/m4m1/NEW_RUN                      # all phases (about 2 h)
python3 -m experiments.cesnet_tls22_mantis_bench run $D/m4m1/NEW_RUN --resume --phases fair  # shared-budget phase
experiments/cesnet-tls22/run_in_vm.sh experiments.cesnet_tls22_mantis_report $D/m4q/stage_1m $D/m4m1/NEW_REPORT \
  $D/m4m1/NEW_RUN
```

Inputs come from M4-Q's staging: `$D/m4q/stage_1m/{A,B}/1000000_{reference,counts,knn_queries,oracle_eval}.npy`.
