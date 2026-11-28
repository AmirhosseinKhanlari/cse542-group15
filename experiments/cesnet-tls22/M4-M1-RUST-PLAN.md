# M4-M1: native Rust Mantis-inspired class-grouped RRR bitmap index: component plan

> **Implemented** as planned, except that the plan's arm "Mantis" is called the *Mantis-inspired class-grouped RRR* arm (`mantis`) in the results. CQF and MST were not implemented. Results are in [M4-M1-RESULTS.md](M4-M1-RESULTS.md)

**Status:** plan written 2026-11-28, before implementation (`rrr.rs` was drafted before this plan and is reviewed here).

**Ground rules:**
- **Native Rust only.** The published C++ Mantis is a reference for the algorithm and for validation, never an FFI or runtime dependency.
- **Primary goal:** memory efficiency on resource-constrained machines. Query latency is secondary.
- **M4-Q results are not modified.**

## 1. What the published Mantis does

Sources:
- `splatlab/mantis` `master`: `include/coloreddbg.h`, `src/coloreddbg.cc`, `src/query.cc`, `src/mst.cc`, `src/mstQuery.cc`, `include/mantisconfig.hpp`, `CMakeLists.txt`.
- Almodaresi et al., *J Comput Biol* 2020, PMC7185321 (the Mantis-MST paper).
- **The Cell Systems 2018 Mantis paper could not be read** (PMC returned a CAPTCHA, Europe PMC a 403, bioRxiv a 429). Mantis claims here therefore come from the code and the MST paper.

| # | Mechanism | Published implementation | Generic or genome-specific | Port decision |
| --- | --- | --- | --- | --- |
| M1 | Key → color-class map | Counting quotient filter keyed by k-mer hashes; the count field holds the 1-based class ID | **Generic mechanism, genome-scaled.** The CQF exists to store billions of hashed k-mers compactly | **Adapt:** a dense `u32` array `token → class`. There are only 103 (FS-A) or 487 (FS-B) keys, so the dense array *is* the exact, minimal map (2 KiB), and a CQF would add a probabilistic-structure dependency for nothing. Same semantics (exact key → class ID) |
| M2 | Equivalence classes | Each distinct color vector is stored once. Detection is a MurmurHash128 of the vector in a sparse hash map; **hash-only, not verified**. IDs are reassigned by abundance (multimap, descending) from a sample | Generic | **Port with exactness:** exact class detection (existing `refine_partition_word` per row chunk plus `merge_summaries`), so there's no collision risk. IDs are reassigned by abundance (tokens per class, descending; ties by first token) |
| M3 | Color-class table | Classes are concatenated in an uncompressed `bv_buffer` (20M classes × `num_samples` bits), then serialized as `sdsl::rrr_vector<63>` buckets. Class *i* sits at bit offset *i* × `num_samples` | Generic | **Port:** one RRR-63 stream (`rrr.rs`) holding fixed-length class segments, located by `offset = segment_id × segment_bits` |
| M4 | Query decode | The whole RRR class table is read into RAM. For each matched class, `get_int(offset, 64)` decodes 64-bit chunks on demand. No caching in the non-MST path | Generic | **Port:** Model A (RRR table resident in heap) with on-demand block decode. **Model B (added for our goal):** the same file memory-mapped, so only touched pages are resident. 64-bit random access is `RrrView::get_word` |
| M5 | Construction | Holds a large uncompressed `bv_buffer` (and all class hashes) in RAM before RRR serialization | Generic, but memory-hungry | **Adapt for bounded memory:** stream input rows in chunks and RRR-encode each (row chunk, class) segment immediately. The full uncompressed table is never materialized (§3) |
| M6 | Mantis-MST | MST over classes (Hamming weights) rooted at an all-zero node; delta positions (`int_vector`, `ceil(log2 num_samples)` bits), a parent table and a boundary bit vector; reconstruct by walking to the root, with an LRU cache. Candidate edges are **de Bruijn neighbors** | Edge rule genome-specific; the rest generic | **Not ported: failed the feasibility gate (§2).** |

**Orientation difference.**
- In Mantis, a color class is short (`num_samples` bits, 10^3–10^4) and there are 10^6–10^9 of them.
- Here a class is the posting bitmap of a (feature, bin) token: long (N = 10^6 rows), and there are only 100–459 of them.
- This is why the dense key map (M1) and the chunked, streaming table layout (M5) are adaptations rather than substitutions. The compression itself (M2 + M3) is unchanged.

## 2. Feasibility gate for Mantis-MST (measured, `evidence/m4m1_20261128/mst_gate.*`)

Method:
- A complete graph replaces the de Bruijn edges. That is affordable at our class counts, and the paper notes it yields the lower-weight tree.
- The exact MST is rooted at the all-zero class, over the exact 1M-row classes.
- Hamming distances come from a streamed Gram matrix.
- Delta storage uses Mantis's widths: `ceil(log2 N)` = 20 bits, or 16 bits if deltas are local to a 64,512-row chunk. Parent and boundary tables are included.

| 1M rows | Classes | MST weight (delta positions) | MST bits/row | Plain class bitmaps | RRR-63 estimate (M4-M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| FS-A | 100 | 9,783,005 (9.8/row) | 166–205 | 100 | ≈ 59 |
| FS-B | 459 | 43,419,577 (43.4/row) | 738–912 | 459 | ≈ 278 |

- Mantis-MST would be **1.7–2× larger than the uncompressed bitmaps** and about 3× larger than the RRR table.
- The reason: its premise is that adjacent classes are near-identical, as with neighboring k-mers. Network-flow token postings from different features are far apart (64 of 100 and 228 of 459 classes attach directly to the empty root).
- **Mantis-MST is therefore excluded on measured grounds. No other technique is substituted for it.**

## 3. Rust components

All new code lives in the existing crate, with no new dependencies. `mmap`/`munmap`/`madvise` are declared `extern "C"` against the platform libc that `std` already links; that is not the C++ Mantis and adds no crate.

| Component | File | Data structures and algorithms | Interface |
| --- | --- | --- | --- |
| RRR-63 codec | `src/rrr.rs` (drafted) | 63-bit blocks; 6-bit class (popcount); offset = colex rank over `C(63, c)`, with dense blocks ranked by complement (≤ 31 set bits walked); offset-pointer sample every 32 blocks; `u64` bit streams | `Encoder::push_bits`, `RrrView { classes, offsets, samples, blocks }`, `RrrView::get_word(bit_pos)` (Mantis `get_int(pos, 64)`), `Cursor::next_word()` (sequential) |
| Streaming input | `src/stream.rs` | Parses the `.npy` header; reads row chunks (default 64,512 rows) into one reused buffer with plain `read()`, never the whole matrix; streams labels the same way | `NpyRows::open(path)`, `next_chunk(&mut buf) -> rows` |
| Class-table builder | `src/mantis.rs` | Pass 1: per-chunk exact partition (`refine_partition_word`) + `merge_summaries` → token → class; abundance ordering. Pass 2: per chunk, scatter rows into per-class chunk bitmaps (classes × chunk/64 words), then emit **segments** in chunk-major order (segment = (chunk, class), `Rc` = 64,512 bits = 1,024 blocks = 1,008 words, so segments align to blocks, words and 16-word lanes). Payload: `Plain` (raw words) or `Rrr` (encoded into temporary class and offset streams on disk); assembled into one file | `build(spec) -> IndexFile`, where `spec = {reference, labels, counts, classes, layout: Plain or Rrr, grouping: Tokens or Classes, chunk_rows, verify_decode}` |
| Index file | `src/mantis.rs` | Little-endian, every array 8-byte aligned: header (magic, version, layout, grouping, N, F, K, G, Rc, chunks, T), counts, offsets, token→group, class masks (plain, K × words), then a plain payload, or `classes`, `offsets`, `samples` | `IndexFile::open(path, Mode::Heap or Mode::Mmap)` → `IndexView` (borrowed slices; identical code for both modes) |
| k-stop kernel | `src/mantis.rs` | Same algorithm as `BitmapKnnIndex::histogram_kstop`: pass 1 accumulates bit-sliced counter planes per 16-word lane over the selected groups (multiplicity preserved), and pass 2 is distance-major, stopping when every (k, r) is settled. Groups are read per segment: plain `load`, or an RRR `Cursor` per (chunk, distinct group), each decoded once and added as many times as tokens map to it | `IndexView::histogram_kstop(queries, configs, levels) -> Histogram`; votes via `Histogram::votes` |
| Benchmark binary | `src/bin/mantis_bench.rs` | Counting global allocator (always on); Linux `/proc/self/clear_refs` phase-peak reset; reads `VmHWM`, `VmRSS`, `RssAnon`, `RssFile` and cgroup `memory.peak`/`memory.events` | `build …`, `query --mode heap or mmap …`, `decode --mode …` (sequential and random-access throughput), `baseline ck or b …` (existing arms, existing loader) |
| Orchestration | `experiments/cesnet_tls22_mantis_bench.py` (host, stdlib only) | One Docker container per build or query trial in the VM, with `--memory {none, 128m, 64m, 32m}` and `--memory-swap` equal to the cap (swap off). Records exit and OOM (`docker inspect State.OOMKilled`) | `build`, `query`, `decode`, `report` |
| Verification | `experiments/cesnet_tls22_mantis_verify.py` (VM, NumPy) | Votes and per-distance cells against the existing M4-Q oracle files (1,500 queries, 1M rows) | `verify RUN` |

## 4. Arms (1M rows, FS-A and FS-B, one class, the same 1,500 evaluation queries and oracle as M4-Q)

| Arm | Storage | Groups | Loader | Modes |
| --- | --- | --- | --- | --- |
| **Ck** (baseline, existing) | `BitmapKnnIndex`, plain | Tokens | Existing full-matrix loader | Heap |
| **B** (reference, existing) | Packed `KnnIndex` | — | Existing full-matrix loader | Heap |
| **Plain-stream** | Plain segments | Tokens | Streaming | Heap, mmap |
| **RRR** (succinct baseline, *not Mantis*) | RRR-63 | Tokens (no dedup) | Streaming | Heap, mmap |
| **Mantis** (ported class table) | RRR-63 | Exact equivalence classes, abundance-ordered | Streaming | Heap, mmap |

**Mantis − RRR** isolates Mantis's contribution on top of the succinct codec. **Plain-stream − Ck** isolates the streaming loader.

## 5. Measurements

Primary:
- Raw logical bitmap bytes; serialized file bytes; per-array bytes (header, maps, class masks, classes, offsets, samples).
- Compression ratio (uncompressed ÷ compressed) and memory saving.
- Resident memory after load (`RssAnon` and `RssFile`; heap bytes).
- Peak construction memory (heap peak and VmHWM in the build process).
- Peak load and peak query memory (phase-reset VmHWM; heap peak above post-load).
- Temporary decode memory (cursor and plane buffers).
- Compression time; decompression throughput (sequential, and Mantis-style random 64-bit access).

Constrained runs:
- 32, 64 and 128 MiB cgroup caps with swap disabled, for both build and query processes.
- Recorded per run: fits or OOM-killed, `memory.peak`, `memory.events`, and whether the index had to be resident.

Secondary:
- Query p50/p95 latency and throughput at two M4-Q configurations per FS: k = 10 at a tight radius (A: r = 0, B: r = 1) and at r = F.
- Load time.

## 6. Verification tests

1. **RRR codec** (unit, `rrr.rs`): every popcount 0..63 round-trips; ranks form a bijection; sequential and random-access decoding equal the source words, including unaligned `get_word`.
2. **Class table**: the streaming builder's token → group map equals `BitmapKnnIndex` (both groupings). Every segment's decoded words equal the plain segment words: unit tests across lengths and multi-chunk N, plus a `--verify-decode` build at full 1M for both FS.
3. **Kernel equality**: `IndexView::histogram_kstop` cells and votes equal `BitmapKnnIndex::histogram_kstop`, for random duplicate-heavy cases, multi-chunk references (N > 64,512), widths up to 120 features, and Heap vs Mmap.
4. **End to end at 1M**: votes for every one of the 1,500 queries, and cells up to each cutoff, equal the M4-Q NumPy oracle for every arm, mode and cap that completes.
5. **Reference cross-check (optional, validation only)**: build `sdsl::rrr_vector<63>` in a throwaway container and compare its reported size with ours on the same bitmaps (expected close, not identical, because rank orders differ). It is not linked or shipped.
6. **Existing suites**: `cargo test --release`, `tests.test_cesnet_tls22`, `drift_detection/test_drift_psi.py`.

## 7. Risks

- **Decode cost.** Every query decodes every selected group across all rows, because k-stop needs all rows. That is F × N bits per query, so latency will grow. This is acceptable as a secondary metric but will be reported.
- **Model B page cache.** Mapped pages and input reads count toward the cgroup but are reclaimable. Under a cap smaller than the file, queries refault pages from virtiofs, and latency may degrade sharply.
- **Expected result.** M3 showed few merges (3 of 103, 28 of 487), so Mantis ≈ RRR is likely. The value of the experiment is the actual RRR-class-table memory reduction and whether it fits the 32 and 64 MiB budgets.
