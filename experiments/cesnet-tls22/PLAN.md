# CESNET-TLS22 memory-efficient indexing evaluation: architecture and plan

**Status (updated 2026-11-28, after M4-M1):** Current priorities and the evidence summary are in the [research roadmap](../../docs/plans/research-roadmap.md); §1–§16 below are the original design and are kept as written (historical), with §0 superseding them. M1–M3 are complete. §0 records the actual findings and the decision-gate outcome; [M1-M3-RESULTS.md](M1-M3-RESULTS.md) has every measurement and [DATASET.md](DATASET.md) the provenance.
- Where a later section still carries an estimate or prediction, §0 and the inline **[M3 actual]** notes supersede it.
- M4-Q (query performance of B, C, D, Ck, Dk) is complete; see §0.6 and [M4-Q-RESULTS.md](M4-Q-RESULTS.md).
- M4-M (Mantis compression) stopped at its audit (§0.7). **M4-M1** then implemented a native Rust **Mantis-inspired, class-grouped RRR bitmap index** with streaming construction and heap/mmap loading (§0.8, [M4-M1-RESULTS.md](M4-M1-RESULTS.md)). CQF and Mantis-MST are not implemented.
- The §11 score-arm memory milestones M4–M8 were not run as specified; M4-Q and M4-M1 delivered their kNN-arm counterparts (§0.6, §0.8).
- No existing index implementation, arm or default was changed.
- Committed on `experiment/cesnet-tls22-worktree` (`eccd163` … `6a320ca`, pushed to `upstream`); not merged to `main` (see the [upstream integration plan](../../docs/plans/upstream-integration-plan.md)).

The original plan was written at `3dc623c`.

**Branch note (updated 2026-11-28):** the implementation is on `experiment/cesnet-tls22-worktree`. `experiment/cesnet-tls22-evaluation` diverged (`97dd194`, an unaudited `rust/exact_diagnostic` side commit on `3dc623c`) and is not part of the stack.

## Evidence tags

| Tag | Meaning |
| --- | --- |
| **[V]** | Verified in this session from repository files, saved result files or a cheap read-only computation on an existing local artifact. The source is cited. |
| **[V-web]** | Verified on 2026-11-27 from official web sources (Zenodo record and API, cesnet-datazoo source at commit `85afe56` / v0.2.0, the arXiv paper). Not verified by downloading the data. |
| **[E]** | Existing implementation behavior, read from code. |
| **[P]** | A proposed change or design decision. |
| **[A]** | An assumption or prediction that must be verified before anyone relies on it. |

---

## 0. Outcome of M1–M3 (actual findings, 2026-11-27)

### 0.1 Corrected interpretation of earlier results (use in every future report)

- **The "Mantis Bitmap + Color, 5.60 MB" result at 30K** was `InvertedIndex(colors=True)`, which stores uint32 **row-ID lists**. It is not a bitmap index.
  - The actual Rust bitmap + color index (`BitmapKnnIndex(color=true)`) is about **1.09 MB**, against about **0.99 MB** for packed. Both figures are kNN layouts including labels.
  - The "packed brute force" row was `BoundedBruteForce`.
- **The previously reported peak-RSS reductions did not establish a color-class memory advantage.** They came from bounded construction (removed temporaries) and from allocator retention.
- **EC2 peak RSS** (211 MiB at 960K, identical for every arm) was set by the **loaded input data**. The indexes themselves were 32–38 MB.
- **On the original data, color classes merged only 23 of 311 token lists.**
- **The 240K (and 960K) experiments used whole copies** of the 30K reference: 8× and 32×.
- **Do not repeat the earlier unsupported conclusion** that Mantis color indexing already provides a meaningful memory advantage.

### 0.2 Reuse from `experiment/local-research-followups`

The branch tip is `60dc3ad` on `upstream`; the local ref is identical. It holds three commits on top of `2c10339`:
- `91f35cd`: k-stop extraction, `WeightedKnnIndex` (Bw), per-shard compute, and native_bench kNN heap-phase fields.
- `6b3a55e`: factorial sweeps, real-reference staging, `rust_heap_profile.py`, and a pairs layout.
- `60dc3ad`: documentation.

**Nothing from it was merged or cherry-picked:**
- M1–M3 builds no index, so no heap or benchmark harness was needed.
- In `native_bench.rs`, the heap-phase fields of `91f35cd` share hunks with the Ck/Dk/Bw arms, which this task excludes.
- `rust_heap_profile.py` covers only the kNN suite and the CIC native stage.

**Candidates for M4**, as a hand-ported patch to the **retrieval** (score) worker only, pending approval:
- The field definitions `input_heap_bytes`, `load_heap_peak_bytes`, `build_temporary_peak_bytes`, `steady_heap_bytes` and `query_heap_peak_bytes`.
- The `heap()` helper, which reports `-1` instead of a misleading `0` when `profile-alloc` is off.

**Kept separate** as future or optional arms: Ck/Dk, factorial k/r sweeps, Bw weighted deduplication, and 60K CIC staging.

**What M1–M3 reused instead** (existing code already on this branch):
- The admission guard (`benchmark_flow_retrieval.guard`).
- `drift_psi.fit_reference` and `bin_indices`.
- `partition_refinement.merge_summaries` and `refine_partition_word`.
- `InvertedIndex` and `BoundedBruteForce`, for cross-checks.
- The unmodified Rust `flow-index` binary.

### 0.3 What was done [V]

- **Acquisition.** Downloaded the official datazoo `CESNET-TLS22-XS.h5`: 1,290,987,618 B, SHA-256 `b8292b40…0fdd`. The S3 multipart ETag `84ee24bd…-154` was recomputed locally and matches.
- **XS sampling.** The method is **undocumented**. All rates describe XS, not the full dataset (DATASET.md).
- **Host.** Everything ran on the **existing Colima Linux VM**: aarch64, 6 vCPU, 8 GiB, kernel 6.8, cgroup v2, THP `madvise`, swap 0.
  - One fresh container per stage, capped at 3 GiB, with the 4.50 GiB guard.
  - No EC2 or AWS resources were used.
- **Preprocessing.** Bounded preprocessing with every stage measured twice: process RSS (VmHWM, `ru_maxrss`, a sampler, cgroup `memory.peak`) and heap (`tracemalloc`). Stage peaks are 381–537 MiB VmHWM.
- **A preprocessing finding.** The first `edges` implementation peaked at 928 MiB. Arrow decoded the whole Parquet file before filtering. It was fixed to bounded batches, with identical output.
- **Feature sets.**
  - FS-A: 22 features (stats + flags).
  - FS-B: 111 features (FS-A + packet sequences).
  - Five constant features were dropped by the existing `fit_reference`.
  - Uniform decile binning; padding kept as a value; no missing cells.

### 0.4 Gate results at 1M rows (independent W-2021-40 sample, no replication)

| | FS-B (111 features) | FS-A (22 features) |
| --- | ---: | ---: |
| Nonempty tokens V / color classes C | 487 / **459** | 103 / **100** |
| Threshold `64⌈F/16⌉` | 448: **not met** | 128: met |
| Packed / bitmap / color bitmap (B/row) | 56.00 / 60.88 / **57.38** | 16.00 / 12.88 / **12.50** |
| Color bitmap vs packed | **+2.5%** | −21.9% |
| Color bitmap vs ordinary bitmap (the color effect) | −5.7% | −2.9% |
| Padding-induced merges | 24 of 28 (without them, colors save 0.8%) | — |
| Uint32 postings / color postings (B/row) | 444.0 / 370.7 | 88.0 / 76.0 |
| Distinct binned rows | 83.4% | 33.7% |
| Distinct raw rows | 99.97% | 99.97% |

- **Prediction outcome:**
  - The §12 prediction for FS-B (V ≈ 840, C ≈ 810 > 512) was **wrong in magnitude**: the actual figures are V = 487, C = 459, and F = 111 gives a threshold of 448. Decile merging leaves far fewer tokens per packet position than assumed.
  - It was **right in direction**: the threshold is missed.
- **FS-A meets the threshold** only because:
  - 22 features fill 32 four-bit cells (40 bits of word padding per row);
  - booleans cost 4 packed bits but 2 bitmap bits.
  - The ordinary bitmap is already 19.5% smaller than packed. Colors add 2.9%.
  - Against a padding-free 4-bit layout (88 bits per row), the color bitmap (100 bits) would be 13.6% **larger**.
- **Cross-checks [V].** At 30K, for both sets:
  - Color classes agree across four implementations: chunked summaries, `refine_partition_word`, `InvertedIndex(colors=True)` and Rust `flow-index partition`.
  - Computed layout bytes equal the actual `arrays()` bytes of Python packed, inverted and color postings, and of Rust `bitmap-opt`.
  - Rust `bounded` and `bitmap-opt` scores are bit-identical for 2,000 queries.
  - Three disjoint 100K draws vary by at most ±2 colors.

### 0.5 Decision gate (§9 / task)

- **The color representation cannot plausibly beat packed on persistent storage** in the CESNET-specific representation (FS-B). Most of its redundancy is a padding artifact.
- **Where a bitmap representation does beat the existing packed layout (FS-A), the advantage is not caused by colors.**
- **No further color optimization or new color arm (the planned arm M) is justified.** M5's color-bitmap score arm is **cancelled**.
- The redundancy that exists is **row-level duplication after binning**, which token-level colors do not exploit.

Smallest next experiment, if the team wants to settle the FS-A observation with real construction: **M4-lite** (§16). It uses existing arms only, `bounded` against `bitmap-opt`, and no new algorithm.

### 0.6 M4-Q: workload-dependent exact kNN query performance (2026-11-28)

Full report: [M4-Q-RESULTS.md](M4-Q-RESULTS.md).

**Arm letters.** M4-Q uses the distributed-backend letters (B = packed histogram, C = bitmap, D = color bitmap). They differ from this plan's memory-arm letters in §7 (P = packed, B = bitmap, M = color bitmap).

**Setup:**
- Arms (verified mapping): B packed histogram, C bitmap, D color bitmap, and Ck/Dk with k-stop.
- The k-stop code was ported from `experiment/local-research-followups` `91f35cd` without Bw.
- FS-A and FS-B, at 100K and 1M independent rows; one class (neighbor counts).
- Radius grids calibrated per k from 500 calibration queries; 1,500 disjoint evaluation queries.
- **1,685 timed and 20 heap trials, all exact** against an independent oracle (votes every trial; per-distance cells to the cutoff on repetition 0). Neighbor identities are not produced by any arm and were not verified.

**Findings:**
- **Bitmap (C) beats packed (B) for tight radii, and keeps that advantage at 100K and 1M.**
  - FS-A: 3.8–6.4× at tight radii.
  - FS-B: 2.3–4.0× at tight radii.
  - On FS-B it loses at broad radii. The crossover is at r ≈ 65 of 111 (bracketed by 65–80 at k = 10, and 18–65 or 30–65 at k = 1 and 100 at 1M), almost independent of k, because neither C nor B is k-aware.
  - On FS-A there is no crossover (C ≥ 1.1× at r = F = 22).
- **Ck never loses to B:** 4.0–16.4× (FS-A) and 1.6–4.0× (FS-B). It is 1.7–1.9× faster than C on average and ties it at r ≤ 1.
- **Colors give no query-speed benefit:** geometric-mean D/C 0.975–1.025 and Dk/Ck 1.008–1.021. By code, D performs the same bitmap additions as C. D builds 1.8–1.9× slower.
- **Memory (secondary):** zero construction temporaries in every arm. Process peak RSS is the same for every arm (213.6 MiB, FS-B 1M), set by loading the input.
- **Caveat:** B has a per-row branch when r < F, which slows it near the median distance and inflates mid-radius bitmap speedups (`knn.rs:1097-1101`; inferred from code, not measured with counters).

### 0.7 M4-M: Mantis compression audit (2026-11-28): blocked

Every local, `origin` and `upstream` ref and every worktree was searched. None contains Mantis's compressed color-class representation (RRR/succinct bit vectors with rank/select, the CQF map) or any compressed-bitmap codec. What exists:
- **Arm D:** Mantis-inspired color-class deduplication, with uncompressed bitmaps; benchmarked in M3 and M4-Q.
- **An MST prototype:** on the unmerged branch `feature/mst-color-index`, over uint32 row-ID color lists. It was rejected on CIC: 7.7× slower, with no lower process memory.

Neither was relabeled as Mantis, and no compression benchmark was run.

**Analytic bound** (not a Mantis result): the zero-order entropy of the actual 1M bitmaps plus RRR-63 class bits.
- FS-A: ≈ 59 bits/row, against 100 (D) and 128 (packed).
- FS-B: ≈ 278 bits/row, against 459 (D) and 448 (packed).

So succinct bit-vector compression of the existing bitmaps could plausibly save about 1.6–2×. Colors contribute almost nothing to that bound.

**VM facilities:** cgroup v2 with the memory controller, a hard Docker `--memory` cap, no swap. Enforced budgets are available for a future run. Peak RSS today is set by loading the input (3–4× the index), so the loader must stream before any index compression can lower peak RSS.

**Decision needed:** see §16, item 7.

### 0.8 M4-M1: Mantis-inspired class-grouped RRR bitmap index, memory results (2026-11-28)

Full report: [M4-M1-RESULTS.md](M4-M1-RESULTS.md); plan: [M4-M1-RUST-PLAN.md](M4-M1-RUST-PLAN.md).

**What was built:** native Rust; tests and oracle checks are listed under "Exactness" below.
- RRR-63 succinct bit vectors in sdsl's block layout.
- Exact colour-class grouping with Mantis-style abundance IDs.
- A streaming two-pass builder.
- One index file usable from the heap (Model A) or by `mmap` (Model B).
- The k-stop kernel.

**Not built:** the CQF key map (a dense array replaces it), Mantis-MST (failed the gate) and the LRU cache. Don't call it complete Mantis.

**Deployment framing:** offline historical analysis and batch kNN. Memory and exactness are primary; batch throughput is a secondary space-time trade-off.

**Verified at 1M rows** (final, runs 1 and 2):
- **Payload size.**
  - RRR alone: −44.9% (FS-A, 7.32 MB) and −41.2% (FS-B, 36.96 MB) against plain token bitmaps (13.29 / 62.83 MB).
  - Adding class grouping: −45.3% / −45.5% (7.27 / 34.27 MB).
  - Abundance-ordered IDs add **0 bytes**: `rrr_classes` equals `mantis` exactly.
- **Peak RSS while querying** (heap mode): Ck with the existing loader 36 / 167 MiB → plain streamed 15.4 / 63.9 → RRR 9.9 / 39.9 → class-grouped RRR 9.9 / 37.3 MiB. Streaming accounts for most of the saving against Ck; compression saves a further 36–42%.
- **Construction peak RSS** (streaming builder, after the memory fix): FS-A 4.4–5.6 MiB and FS-B 12.6–17.8 MiB, against 36 / 167 MiB for the whole-matrix loader.
- **Capacity under a fixed heap budget** (model fitted to the 1M measurements; linear extrapolation): class-grouped RRR holds **1.75× (FS-A) and 1.80× (FS-B)** more historical rows than plain streamed bitmaps. Examples: 64 MiB → 8.1M against 4.6M rows (FS-A), and 1.8M against 1.0M rows (FS-B).
- **Batch cost (secondary):** RRR decodes at about 64 MB/s, and every query decodes all its selected bitmaps. Compressed throughput is 24.7 / 4.3 q/s at batch 1 and 58.1 / 12.2 q/s at batch 8 (FS-A / FS-B), against roughly 1,700 / 300–600 q/s plain. A 100K-query batch over a 1M-row history takes 0.5–1 h (FS-A) and 2.3–6.5 h (FS-B).
- **Memory caps:**
  - FS-A: every streamed arm runs at 32 MiB, while Ck and packed B are OOM-killed.
  - FS-B: Ck and B are OOM-killed even at 128 MiB.
  - FS-B at 32 MiB: compressed and plain *heap* are OOM-killed. Compressed mmap runs at an unchanged 3–4 q/s; plain mmap runs at 18–22 q/s instead of about 600, through page reclaim and refault on a fast host cache.
- **Fair shared-budget comparison:** budgets of 12 MiB (FS-A) and 48 MiB (FS-B), set between the measured compressed and plain needs.
  - Plain heap: OOM-killed (4/4 per feature set).
  - Plain mmap: survives only by continuous reclaim and refault: 13K–136K major faults and up to 3.9M file refaults per 252 queries. It runs at 206–285 q/s (FS-A) and 18–65 q/s (FS-B), because refaults are served from a fast host cache. Slow storage is untested.
  - Compressed arms (heap and mmap): resident, with **0 refaults**, at 22–25 q/s (FS-A) and 3.6–4.4 q/s (FS-B).
  - Every vote is exact.
- **Exactness:** 10 of 10 indexes reconstruct exactly. Run 1 has 142 / 142 trials with exact votes and 44 / 44 with exact cells; the merged final check (runs 1 and 2) gives **208 / 208 trials with exact votes and 54 / 54 with exact per-distance counts**. Run 2 rebuilt the 8 run-1 indexes byte-identically, and its binary is provenance-checked against `d39abf8`. Ordered neighbour identities are not produced or verified.

**Next milestone (recommended):** a faster RRR block decoder (table-driven or SIMD), to shrink offline batch windows. Then Model B (mmap) on genuinely slow storage, then M4-Q2 multi-class votes. Adopt the streaming loader everywhere. Don't implement CQF or MST for this workload.

## 1. Executive summary

- **The question.** Can a Mantis-inspired index (token → color-class mapping over deduplicated row bitmaps) be built over a large, *independent* network-flow dataset with lower **construction peak memory** and **persistent size** than simpler exact alternatives, while giving exactly the same answers? Query speed is secondary.
- **What the existing evidence shows** [V]:
  1. The 30K table is real, but it is mislabeled.
     - The row called "Mantis Bitmap + Color, 5.60 MB" is the **posting-list** color index: `InvertedIndex(colors=True)`, which stores uint32 row IDs. It is not a bitmap index.
     - The "packed brute force" row is `BoundedBruteForce`.
     - The Mantis-inspired **bitmap** color index already exists in Rust (`BitmapKnnIndex(color=true)`). At 30K it uses about **1.09 MB**, against **0.99 MB** for packed (kNN layouts including labels).
  2. None of the reported peak-RSS reductions came from color classes.
     - Each one came from removing **construction temporaries** (bounded constructors) or retained allocator pages.
     - In the native EC2 runs, peak RSS was set by the **loaded input matrix**, not by any index.
  3. On the original data, the color step merges only **23 of 311** nonempty token posting lists (7.4%).
  4. The larger redundancy is **duplicate rows**. A new count on the certified 30K reference finds only **15,480 distinct binned vectors (51.6%)**. The current design does not exploit this.
  5. The 240K experiment used 8 whole copies of the 30K reference. Its scaling behavior is synthetic.
- **The structural test.**
  - A packed row costs `4 × 16⌈F/16⌉` bits. A color bitmap index costs one bit per row for each of its `C` distinct nonempty posting classes.
  - So an uncompressed color bitmap index is smaller than the packed baseline only if **`C < 64⌈F/16⌉`**, which is fewer than about 4 distinct posting classes per feature.
  - Conventional uint32 postings cost `32·F` bits per row and are never competitive with packed.
  - This criterion can be checked from cheap dataset statistics before any index is built (Milestone M3).
- **CESNET-TLS22 is a suitable independent test** [V-web]:
  - 141M TLS flows over two weeks of real ISP traffic, 191 service labels, CC BY 4.0.
  - An official 10M-row, 1.29 GB HDF5 variant ("XS") can be downloaded.
  - Its packet sequences are **zero-padded** (84.4% of flows have fewer than 30 packets). This creates exact posting-list equalities, the redundancy Mantis-style colors can exploit. So CESNET is a fair test that could favor Mantis, not just a repeat of the original failure mode.
  - The plan separates redundancy caused by padding from redundancy present in the traffic itself.
- **The plan:**
  - Bounded-memory preprocessing into a staged int8 bin matrix, with labels in a separate file.
  - An analytic redundancy gate (M3).
  - Streaming (bounded-scratch) construction for every arm, so that construction memory reflects the index and not the input.
  - Exact heap accounting with a counting allocator, plus Linux per-phase RSS high-water marks.
  - A constrained-memory capacity test.
  - Sizes 30K / 100K / 500K / 1M, sampled without replication. Every arm gets the identical staged input.
- **Recommendation** (§16): worth one bounded, decisive test. Investigate input materialization first. Streaming construction is required, but dynamic append is not. The fairest baseline is bounded packed brute force, with the ordinary bitmap index as the ablation that isolates the color effect. The first milestone is acquisition, preprocessing and the redundancy gate on a small official slice.

## 2. Original research objective

**Hypothesis H (to validate or refute):** For large, independent network-flow datasets, a Mantis-inspired bitmap + color index can be constructed with lower peak memory, and stored in less space, than the fairest exact baseline. It must preserve the existing exact query semantics.

Priorities, in the order given: (1) construction peak RSS, (2) persistent index size, (3) temporary allocations, (4) the largest dataset that can be built under a memory cap, (5) unchanged semantics.

### Memory quantities (never conflated)

| Symbol | Quantity | Where it is measured |
| --- | --- | --- |
| `M_load` | Memory to read or decode the raw dataset | Separate preprocessing process |
| `M_prep` | Memory to project, sample, fit bin edges and bin | Separate preprocessing process, one per stage |
| `M_build` | Memory during index construction, as an absolute peak and as an increment above the process baseline | Fresh worker process; heap counter plus phase-reset RSS |
| `M_index` | Memory held by the finished index: logical bytes, live heap, serialized file bytes, RSS of a process that only loads the index | After build, and in a separate load-only process |
| `M_query` | Extra memory while answering queries, above `M_index` | Fresh process that loads the persisted index, then queries |
| `M_e2e` | End-to-end pipeline peak, the maximum over all stages | Derived from the stage peaks; also measured in an all-in-one control process |

### Semantics to preserve

[E] The primary semantics are the existing exact **score** contract in `pipeline/flow_retrieval.py`:
- For each query, return the maximum fraction of matching bins over jointly valid features, across all reference rows.
- Return `NaN` if no reference row shares a valid feature.
- Missing values are `-1`. Duplicate reference rows remain distinct positions.

Labels are not part of this contract.

The tie-inclusive kNN class-vote contract (`rust/flow_index/src/knn.rs`, `bitmap_knn.rs`) is **secondary and deferred** (§13 R6). Its bitmap form stores one class mask per class. With 191 CESNET classes that would add `191/8` bytes per row, more than the whole FS-A index, and it would put labels into the index.

## 3. Assessment of the existing implementation

### 3.1 Inventory

| Component | Location | What it is [E] |
| --- | --- | --- |
| Exact score reference (Python) | `pipeline/flow_retrieval.py` | `BruteForce`, `BoundedBruteForce`, `InvertedIndex(colors=False/True)` |
| Bounded posting construction (Python) | `pipeline/bounded_indexing.py`, `pipeline/partition_refinement.py` | Chunked CSR; exact color partition by direct or word-parallel refinement; `merge_summaries` for disjoint shards |
| Native port (Rust) | `rust/flow_index/src/{brute,inverted,partition,bitmap,bitsliced}.rs` | All seven Python arms plus `bitmap-opt`, an ordinary bitmap score index. Byte-for-byte parity tests exist |
| Mantis-inspired bitmap + color | `rust/flow_index/src/bitmap_knn.rs` | `BitmapKnnIndex::new(.., color=true)`: `refine_partition_word` gives token → color, then one uncompressed row bitmap per color, plus class masks. **kNN votes only**; there is no color score arm |
| Benchmarks | `experiments/brute_memory_benchmark.py` (Python, 7 arms, plans `main` … `index-chunks`), `rust/flow_index/src/bin/native_bench.rs`, `experiments/rust_{native_stage,matched_trials,rss_profile}.py` | Fresh process per trial, admission guard, certificate checks |
| Memory tools | `brute_memory_benchmark.py` (tracemalloc, 5 ms RSS sampler, Linux `clear_refs` phase reset); `native_bench` (Cargo feature `profile-alloc` counting allocator: `build_heap_peak_bytes`, `index_heap_bytes`, `query_heap_peak_bytes`; lifetime HWM); `scripts/proc_hwm.py` (external VmHWM poller, Linux) | See §8 for what each one can and cannot isolate |
| Preprocessing | `data-cleaning/clean_data.py` (CIC-AndMal2017 → Parquet); `drift_detection/drift_psi.py` `fit_reference` (decile edges, merged duplicate edges, constant features dropped) and `bin_indices` (int16, `-1` for NaN/inf); `pipeline/parquet_replay.py` (bounded Arrow batch I/O) | Specific to CIC; the binning functions are reusable |
| Redundancy probe | `experiments/color_class_feasibility.py` | Counts posting-list redundancy and estimates layout bytes; tied to the CIC workload |

### 3.2 What happens during construction (per arm) [E]

```
                            in-memory reference matrix (R x F, int16/int8)  <- loaded whole by every arm today
                                              |
   +------------------+--------------------+--+-----------------+--------------------+---------------------+
   | brute            | bounded            | inverted / color   | bounded-inv / -color| bitmap-opt          | color bitmap (kNN)  |
   | _pack(all rows): | pack build_chunk   | per token:          | count pass, fill    | pass 1: token       | refine_partition_word|
   | full padded u64  | rows straight into | flatnonzero(col==b) | pass into final CSR;| presence;           | over 64-row blocks; |
   | code matrix,     | final words x R    | -> list of all      | color: refinement   | pass 2: scatter     | then scatter into   |
   | shifts, reduce,  | array              | postings; color:    | then fill           | bits into final     | C x ceil(R/64) words|
   | transpose        |                    | bytes keys + unique | (O(V) scratch)      | V x ceil(R/64) words| + class masks       |
   |                  |                    | copies + concat     |                     |                     |                     |
   +------------------+--------------------+---------------------+---------------------+---------------------+---------------------+
```

**Answers to the questions in the task:**

1. **What happens during construction.** See the diagram. Every constructor takes a fully resident `MatrixRef` (Rust) or NumPy array (Python).
2. **Where the largest allocations are.**
   - The input matrix itself.
   - In the Rust loader, `npy::read` holds the file bytes and then a copy (`data.to_vec()`), and `to_matrix` decodes into another `Vec`. That is about **2× the input** at the loader peak. The 2026-11-27 independent review found that "Peak RSS (VmHWM) = 2x int16 input decode" [V: `rust/flow_index/src/npy.rs:131,150`; memory note].
   - Python `BruteForce._pack`: several full `R × 64` uint64 temporaries.
   - Python `InvertedIndex(colors=True)`: the full list of conventional postings, plus bytes keys, plus unique copies, plus the flattened concatenation. tracemalloc build peak was **17.73 MiB for a 5.35 MiB final index** (3.3×) [V: bounded-color-construction.md].
3. **Duplicated intermediates.** Yes, as in item 2: the loader copies the input (bytes → copy → decoded), Python color holds postings about 3 times, and original brute holds the packed codes several times. The bounded constructors and the Rust bitmap scatter do not duplicate.
4. **Is the whole dataset loaded before indexing?** Yes, in every harness and every arm.
5. **Can construction be incremental?** Yes, as bounded streaming over a staged file (§7.2):
   - Packed and bitmap need one pass when `R` is known from the file header.
   - CSR postings need two passes (count, then fill).
   - Color needs two passes: per-chunk partition summaries merged with the existing exact `merge_summaries`, then the fill.
   - No new algorithm is needed. **Appending** to an already built index is a different property and is not needed for the hypothesis.
6. **Which structures dominate.** The input matrix (`F` or `2F` bytes per row, ×2 at load), then the final arrays, which scale with `R` (formulas in §3.3). Fixed costs are the runtime (Python plus NumPy about 40 MiB; Rust about 1–3 MiB) and the vocabulary (`O(V)`).
7. **What caused each RSS reduction.** See §4.2. None of them came from color classes.
8. **What can be reused.** All arms, `partition_refinement` / `merge_summaries` (Python and Rust), the `profile-alloc` counting allocator, the Linux `clear_refs` phase reset, `proc_hwm.py`, the admission guard, the fresh-process trial runner pattern, decile binning (`fit_reference`, `bin_indices`), and the bounded Parquet batch I/O.

### 3.3 Bytes per indexed row (complete reference, `F` features, `V` nonempty tokens, `C` distinct nonempty color classes)

| Layout | Bytes per row | Check at 30K, F=57, V=311, C=288 [V] |
| --- | --- | --- |
| Staged input int8 / int16 | `F` / `2F` | 57 / 114 |
| Packed (bounded brute) | `8⌈F/16⌉` | 32 → 960,228 B measured ✓ |
| Ordinary bitmap | `V/8` | 38.9 → 1,166,872 B of postings (bitmap kNN total 1,176,100 including 2 class masks) ✓ |
| Color bitmap (Mantis-inspired) | `C/8` | 36.0 → 1,080,576 B of postings (total 1,089,804) ✓ |
| Conventional uint32 postings | `4F` | 228 → 6,841,504 B ✓ |
| Color uint32 postings | `4F × (1 − d)`, where `d` is the share of posting entries in duplicate lists | 187 → 5,603,972 B ✓ |

Missing reference cells add one bitmap per feature that has missing cells (`/8` per row) and force packed arms onto the unpacked `int16` path (`2F` bytes per row) [E: `BruteForce.packed` requires a complete reference with at most 15 bins].

**The persistent-size criterion against packed is `C < 64⌈F/16⌉`.** On the original data, `C = 288 > 256`, so it fails. That matches the measured 1.09 MB against 0.99 MB.

### 3.4 Naming correction

The repository consistently says **"Mantis-inspired"**. It implements exact color classes over (feature, bin) tokens. It does not implement the full Mantis system: no counting quotient filter, RRR-compressed color vectors or MST compression.

In real Mantis, the savings come from billions of k-mers mapping onto comparatively few distinct color vectors. Here the "k-mers" are only about 300 tokens and the color vectors are `R` bits long. That is the opposite regime, and it explains the small `d` observed so far.

The plan keeps the repository's term and states this limit in every result.

## 4. Analysis of previous experimental evidence

### 4.1 The 30K table [V]

Source: `docs/developer/bounded-brute-force.md` (plan `main`, 3 trials, medians), checked against `cse542-group15/results/brute_review_main_full_20261125/summary.md`. Workload SHA-256 is `2f85c844…`, which matches. The numbers are reproduced exactly:

| Reported name | Actual arm | Resident bytes | q/s | RSS before query / sampled query peak |
| --- | --- | ---: | ---: | --- |
| Packed brute force | `bounded-b32-c2048-k4096` (BoundedBruteForce) | 960,228 | 1,328 | 56.8 / 59.4 MiB |
| Mantis Bitmap + Color | `color` = `InvertedIndex(colors=True)`, **uint32 posting lists** | 5,603,972 | 363 | 61.5 / 63.2 MiB |
| Inverted index | `inverted` | 6,841,504 | 273 | 56.6 / 58.5 MiB |

**What the table establishes:**
- On one Apple M2 laptop, in Python, single-threaded, with 57 CICFlowMeter features and decile bins, uint32 posting layouts are 5.8–7.1× larger than packed.
- The color grouping saves 18.1% against conventional postings.

**What it does not establish:**
- Anything about bitmaps. That row is not a bitmap index.
- Construction memory. The RSS columns are whole-process samples during the query phase, about 40 MiB of which is the Python runtime, and they were sampled every 5 ms on macOS with no phase reset.
- Generalization to other data.

### 4.2 The reported peak-RSS reductions [V]

| Claim | What was measured | Actual source of the reduction |
| --- | --- | --- |
| Bounded brute 106.4 → 59.4 MiB (−44%) at 30K | Whole-process sampled RSS during the query phase (Python, macOS) | Build allocations that original `BruteForce._pack` left behind in the allocator. `malloc_zone_pressure_relief` returns 42.3 MiB of the original's RSS. tracemalloc build peak was 43.3 → 6.9 MiB. This is **not index memory** and **not color** |
| Bounded color −69.3% build allocation, −17.7% query peak at 30K | tracemalloc build peak; sampled query RSS | Removing the 3× posting copies in the Python constructor. Persistent index unchanged (5.60 MB). Build was **21.6× slower** |
| Rust bounded color 17.8 vs 27.1 MiB | Sampled query RSS, macOS | Same cause as the line above |
| 240K: bounded 90 MiB vs brute 489 MiB | Sampled query RSS on replicated data | Same build-temporary effect, growing with `R` |
| EC2 peak RSS 211 MiB at 960K, identical for all arms | Lifetime VmHWM | **The loaded input arrays.** The indexes are 32–38 MB (`docs/developer/aws-rust.md`) |

**Conclusion:**
- The repository has strong evidence that *bounded construction* matters.
- It has **no** evidence that color classes reduce construction or persistent memory against packed.
- No measurement so far isolates `M_build` as an increment above a baseline, or `M_index` in a load-only process.

### 4.3 The 240K experiment [V]

`scale` tiled the 30K reference 1×/2×/4×/8× (bounded-brute-force.md, "Scaling with replicated real references"). The 2026-11-27 review also notes that above 30K, all EC2 populations are whole copies.

- Replication keeps `V` and the set of distinct rows fixed and multiplies every duplicate count. Color partitions are unchanged, apart from identical copies. Under `c` copies, a `(k, r)` kNN query equals `(⌈k/c⌉, r)` on the base set.
- So the 240K and 960K results show how the **code** scales linearly with `R`. They say nothing about redundancy, color counts or distinct-row fractions at larger independent `N`.

### 4.4 Duplicate feature vectors (new read-only count, this session) [V]

This was computed with `np.unique(axis=0)` on the certified `workload.npz` (5 MiB) prefix construction in `benchmark_flow_retrieval.load`:

| N | Distinct binned vectors | Fraction | Rows in duplicate groups | Max multiplicity |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 846 | 0.846 | 240 | 14 |
| 4,000 | 2,949 | 0.737 | 1,463 | 56 |
| 16,000 | 9,396 | 0.587 | 8,407 | 198 |
| 30,000 | 15,480 | 0.516 | 17,777 | 358 |

The 16,000 queries contain 7,470 distinct vectors.

- Row-level redundancy after binning is large and grows with `N`.
- Token-level color redundancy is small: 23 of 311 lists.
- The current Mantis-inspired design deduplicates along the wrong axis for this data.
- These counts are of *binned* vectors. Raw duplicate rates were not measured.

### 4.5 What the evidence establishes, in total

| Statement | Status |
| --- | --- |
| Exact parity across all arms on the CIC workload | Established (certificates, 180 + 204 + 108 trials) |
| Bounded construction removes temporaries that scale with `R` | Established (Python and Rust; process RSS and tracemalloc) |
| Uint32 posting layouts are much larger than packed | Established; also follows structurally from `4F` against `8⌈F/16⌉` |
| Color bitmap persistent size is smaller than packed | **Refuted on the CIC data** (1.09 vs 0.99 MB); untested elsewhere |
| Color classes reduce `M_build` against packed | **Not measured** |
| Any memory advantage on independent traffic | **Untested** (the purpose of this plan) |
| Scaling beyond 30K on independent rows | **Untested** (all larger references were replicated) |

## 5. CESNET-TLS22 dataset assessment

| Item | Finding | Status |
| --- | --- | --- |
| Official source | Zenodo concept DOI `10.5281/zenodo.7730770`. Versions v1 `7730771` (2022-02-01), v2 `7965515` (2023-05-24, cited by datazoo), v3 `10610895` (2024-02-02, latest). All contain the same `cesnet-tls22.zip`; only `servicemap.csv` differs. Also distributed through the `cesnet-datazoo` package (BSD-3; needs Python ≥3.10, PyTables, torch) from `liberouter.org/datazoo/download?bucket=cesnet-tls22&file=CESNET-TLS22-{XS,S,M,L}.h5`, which redirects to CESNET S3 and supports HTTP Range for resume | [V-web] |
| Access | Open; no registration stated | [V-web] |
| Size, Zenodo | `cesnet-tls22.zip` 9,482,192,513 B (md5 `5b15a754…`), about 42 GB of uncompressed CSV. 141.7M flows: W-2021-40 (4–10 Oct 2021) 73.2M; W-2021-41 (11–17 Oct) 68.5M | [V-web] |
| Size, datazoo HDF5 | XS 10M rows / 1.29 GB; S 25M / 3.23 GB; M 50M / 6.48 GB; L 100M / 12.99 GB; ORIG 141,392,195 rows / 18.39 GB. ORIG does not match Zenodo's 141.7M, for an unknown reason | [V-web]; the mismatch is [A] |
| Formats | Zenodo: compressed CSV, one flow per row, plus per-file service-count JSON, `stats-week.json`, `stats-dataset.json`, `servicemap.csv`. Datazoo: PyTables HDF5 with one table per day at `/flows/DYYYYMMDD` (14 days) | [V-web]; the CSV file layout and PPI encoding inside the zip are [A] |
| Schema | `ID`; flow statistics `BYTES, BYTES_REV, PACKETS, PACKETS_REV, DURATION, PPI_LEN, PPI_DURATION, PPI_ROUNDTRIPS`; `TCP_FLAGS, TCP_FLAGS_REV`; `FLAG_{CWR,ECE,URG,ACK,PSH,RST,SYN,FIN}` and their `_REV` variants; `PPI` = first 30 packets × {IPT in ms, DIR ±1, payload SIZE}. Packets with zero payload are excluded from PPI. **No** packet histograms, SNI, JA3, TLS version, IPs, ports or timestamps (stripped, paper §2.1.5) | [V-web]; exact HDF5 column names and dtypes, and whether `FLAG_*` are counts or booleans, are [A] |
| Labels | `APP` (service) and `CATEGORY`. Labels come from SNI domain matching. 191 services after dropping services with fewer than 100 samples; 21 categories. No background class. Per-service sampling during collection (1:15 for frequent services); imbalance still high | [V-web]; per-class counts are [A] |
| Missing values | Flows under 30 packets are **zero-padded** (84.4% of flows; median 13 packets). Datazoo maps padding to NaN only inside its scalers. No NaN columns are documented | [V-web]; the actual NaN count is [A] |
| Duplicates | Not documented. Active timeout of 300 s; only flows with a TLS handshake are kept | [A], measured in M3 |
| License | Data CC BY 4.0, no stated research restrictions. Cite Luxemburk & Čejka, *Computer Networks* 220:109467 (2023), doi:10.1016/j.comnet.2022.109467 | [V-web] |
| Split conventions | Train on week 1 (W-2021-40), test on week 2 (W-2021-41), in both the paper and datazoo defaults | [V-web] |
| Datazoo memory guidance | `get_*_df` loads entire sets into pandas; the docstring says to use batched loaders above S | [V-web] |

**Consequences for this plan:**
- **There are no timestamps.** Contiguous-time-window sampling is not possible. Day tables are the finest time unit.
- **Padding.** For each packet position, the padded tokens of `SIZE` and `DIR` mark exactly the flows with `PPI_LEN` ≤ that position, because zero-payload packets are excluded, so real sizes are never 0. They therefore have **identical posting lists**. `IPT` padding is not identical, because a real IPT can be 0 ms. Padding is a schema artifact. It would favor colors and could be removed just as well by storing `PPI_LEN` once. It must be reported separately (§6.4) [A, verify in M3].
- **Relation to the adware classifier.** CESNET-TLS22 is a TLS service-classification dataset from an ISP backbone. It is independent of CIC-AndMal2017 and says nothing about the adware classifier.
- **Natural rates.** "Natural" duplicate and class rates are rates of the *published* dataset. That dataset is already filtered (TLS handshake only, at least 3 packets, bidirectional) and per-service subsampled at collection. The XS variant is a further subsample whose method is undocumented [A].

## 6. Proposed preprocessing architecture

### 6.1 Principles [P]

- Use the smallest official artifact that covers the 1M-row target: **datazoo `CESNET-TLS22-XS.h5`** (1.29 GB, 10M rows).
- Read it with PyTables/`h5py` directly in bounded row ranges. Do **not** install the datazoo/torch stack and do not use `get_*_df`, which loads everything.
- If M1 shows XS is class-stratified rather than uniform, fall back to streaming CSV members of the Zenodo zip through `zipfile` without extracting to disk. That is a decision point in M1.
- Each stage is a **separate process** with a new output directory, a manifest (input hashes, row counts, wall time, peak RSS) and no in-place updates.
- Labels and the record ID never enter the feature file. Features never enter the label file.

```mermaid
flowchart LR
  A["CESNET-TLS22-XS.h5<br/>(1.29 GB, outside repo)"] -->|"S1 inspect: schema, row counts,<br/>ID uniqueness, NaN, dtypes"| M[(schema.json)]
  A -->|"S2 project + assign keys<br/>bounded row ranges"| P["features.parquet (selected raw cols)<br/>labels.parquet (ID, APP, CATEGORY)<br/>row-group sized, zstd"]
  P -->|"S3 deterministic sample manifests<br/>keyed hash of stable ID"| S["edge_fit / reference_N / queries ID lists"]
  P -->|"S4 fit decile edges on edge_fit only<br/>drift_psi.fit_reference semantics"| E[(edges.json)]
  P & S & E -->|"S5 bin + stage (bounded)"| T["ref_N.i8.npy (row-major R x F int8)<br/>queries.i8.npy, counts.npy<br/>labels_N.npy (separate)<br/>stats_N.json"]
  T --> X{{"index trials (§7, §8)"}}
```

### 6.2 Stages

| Stage | Input → output | Memory bound [P] | Notes |
| --- | --- | --- | --- |
| S0 download | URL → `XS.h5` plus SHA-256 | Constant (streamed write) | Resumable; record HTTP headers and hash. Outside the repo (`$CESNET_TLS22_ROOT`, default `~/data/cesnet-tls22/`) |
| S1 inspect | `XS.h5` → `schema.json` | One row range | Table names, dtypes, PPI shape, per-day row counts, NaN counts, `ID` uniqueness per table and globally, label vocabularies |
| S2 project | `XS.h5` → `features.parquet`, `labels.parquet` | `chunk_rows × width` (64K rows × 116 numeric columns × 8 B ≈ 60 MB) | Keep only the declared feature columns, cast to the narrowest exact dtype, flatten PPI to `PPI_{IPT,DIR,SIZE}_{1..30}`. Stable key = (`day`, `ID`), plus a 64-bit keyed hash |
| S3 sample | `labels.parquet` keys → ID lists | `O(N)` keys only | Rank rows by `SipHash(key, seed)`. Reference sizes are **nested prefixes** of one ranking within W-2021-40. Queries come from W-2021-41. The edge-fit sample is a disjoint hash range of W-2021-40. Never replicate rows |
| S4 fit edges | `features.parquet` ∩ edge-fit IDs → `edges.json` | Edge-fit columns (100K × 116 × 8 B ≈ 93 MB) | Reuse `drift_psi.fit_reference` semantics: deciles, merged duplicate edges, constant features dropped and listed. Categorical features map codes directly (§6.3). No labels used |
| S5 bin and stage | Parquet + IDs + edges → int8 `.npy`, `counts.npy`, separate `labels_N.npy`, `stats_N.json` | One Arrow batch plus the output memmap | `bin_indices` semantics (searchsorted, `side='left'`; `-1` for NaN/inf), written in chunks into a preallocated `np.lib.format.open_memmap`. Row-major, C order, `int8` (every bin is under 15) |

The **staged int8 file is the single input to every index arm** (§9). It is staged once per (feature set, N) and hash-pinned.

### 6.3 Feature sets and representation [P]

| Set | Columns | F | Purpose |
| --- | --- | ---: | --- |
| **FS-A** (primary, fixed width) | 8 flow statistics + `TCP_FLAGS`, `TCP_FLAGS_REV` + 16 `FLAG_*` | **22** [M3 actual: `FLAG_URG`, `FLAG_URG_REV`, `FLAG_ACK`, `FLAG_PSH` are constant on the edge-fit rows and were dropped] | Comparable to the original fixed-width CICFlowMeter statistics; no padding |
| **FS-B** (primary, sequence) | FS-A + `PPI_{IPT,DIR,SIZE}_{1..30}` | **111** [M3 actual: `PPI_IPT_1` is always 0 and was dropped] | The CESNET-specific signal. It contains padding-induced posting equalities, which is the case most favorable to colors |

Representation rules, **as implemented in M2** [V]:
- **Every feature** goes through the existing `drift_psi.fit_reference` (deciles, merged duplicate edges, constant features dropped), fitted on the edge-fit rows only, then the existing `bin_indices`. The resulting maximum is 10 bins.
- The earlier proposal of direct codes for categorical features was dropped. One uniform binning keeps the original 57-feature workload's semantics and adds no transformation.
- `FLAG_*` are verified booleans that equal the bits of `TCP_FLAGS`. They are kept as published; this is a dependency by construction.
- **No other normalization.**

**Padding: primary encoding.** Keep the dataset's own zero padding as a value. It falls into its own bin, because an edge at 0 exists wherever the zero mass exceeds a decile. This keeps the reference complete, so the packed path stays valid, and it invents no missingness.

**Padding: sensitivity encoding (M3 statistics only).** Padding as `-1` (missing). This changes the score denominator and therefore the semantics. It is reported, never pooled with the primary results.

**Labels.** `APP` and `CATEGORY` go into separate `labels_*.npy` files. They are used only to describe the subsets (class mix) and for the deferred kNN arm. They are never index features.

### 6.4 Redundancy statistics (stage S6, input to the M3 gate) [P]

For each (feature set, N, sample), computed by streaming over the staged file:
- `V`: number of nonempty tokens.
- `C`: number of color classes, via chunked `summarize_partition` + `merge_summaries`, both reused exactly.
- Excess duplicate lists and `d`.
- **`C` without padding tokens.**
- Distinct binned row vectors and their multiplicity histogram.
- Distinct *raw projected* row vectors.
- Per-feature empirical entropy `Σ_f H(bin_f)`: a lower bound on any per-feature-independent lossless code, for context.
- The predicted bytes per row for every layout, using the §3.3 formulas.

### 6.5 Can preprocessing dominate peak RSS?

**Yes.** Unbounded preprocessing would dominate peak RSS, because the raw table is much wider than the staged int8 output:
- A naive pandas load of 1M rows × about 120 float64 columns is about 1 GB. A load of the 10M-row XS table is about 10 GB, plus PyTables buffers. Datazoo's `get_*_df` does exactly this.
- That is more than 10× the largest index in this plan.

Hence the design rules:
- Bounded stages S2–S5.
- `M_prep` is reported per stage and **never** inside `M_build`.
- An acceptance check that the peak of S2 and S5 does not grow with `N` beyond the output memmap pages [P].

**[M3 actual]** Measured stage peaks, process VmHWM: inspect 464, sample 429, edges 381, stage 537, stats 388 MiB.
- The first `edges` version reached **928 MiB**, because `pq.read_table(filters=...)` decodes the whole file in Arrow's pool. It is fixed.
- Every preprocessing peak exceeds the packed and bitmap layouts at 1M (at most 61 MB).
- The cgroup peaks (1.3–1.8 GiB) are mostly the page cache of the 1.29 GB input.
- The staged matrices are built in memory, at most 144.5 MB, rather than memmapped. Their size is part of the stage peak.
- Details: M1-M3-RESULTS.md.

## 7. Index construction architecture

### 7.1 Arms (score semantics, native Rust, single thread)

| ID | Arm | Status | Role |
| --- | --- | --- | --- |
| **P** | Packed bounded brute force (`bounded`) | [E] | **Primary baseline**: exact, smallest known persistent layout, bounded scratch |
| **B** | Ordinary bitmap (`bitmap-opt`) | [E] | **Ablation**: the same bitmap machinery without colors. Isolates the color effect |
| **M** | Color bitmap (Mantis-inspired) for **scores** | **[P] new, small** | Hypothesis arm. `BitmapIndex` already maps tokens through `token_to_bitmap`. Supply that mapping from `refine_partition_word` instead of from presence. Queries add a shared bitmap once per matching token, preserving multiplicity exactly as `bitmap_knn.rs` does |
| **I** | Conventional uint32 postings (`bounded-inverted`) | [E] | Continuity with the reported 30K table; the conventional index |
| **K** | Color uint32 postings (`bounded-color-word`) | [E] | Continuity: the arm previously labeled "Mantis Bitmap + Color" |
| P0 | Original `brute` / `color` (unbounded) | [E] | Controls at 30K and 100K only, to reproduce the historical numbers on CESNET |

The kNN arms (`BitmapKnnIndex`, packed histogram and partition) are deferred (§13 R6).

### 7.2 Streaming construction [P]

All arms build from the same `StagedReader`. It reads the `.npy` header and then fixed `chunk_rows` blocks (default 4,096 rows) into **one reused buffer**, through `read()` with no mmap, so the input never counts toward RSS beyond a single buffer.

```
pass 1 (all arms)                     pass 2 (arms needing it)
┌──────────────┐  chunk  ┌──────────────────────────────┐
│ StagedReader │───────▶ │ P: pack chunk into words×R   │  (single pass; R from header)
│ 1 buffer,    │         │ B: token presence (pass 1),  │──▶ scatter bits (pass 2)
│ chunk_rows×F │         │ M: summarize_partition(chunk)│──▶ allocate C×⌈R/64⌉, scatter (pass 2)
│ int8         │         │    → merge_summaries(acc,·)  │
└──────────────┘         │ I/K: count postings / refine │──▶ fill final CSR (pass 2)
                          └──────────────────────────────┘
Expected peak heap(build) ≈ final index + chunk buffer + O(V) state   (to be measured, not assumed)
```

- `merge_summaries` is exact and associative (tests exist), so chunked color refinement must equal whole-matrix `refine_partition_word`. Parity tests enforce this.
- The existing in-memory constructors are left unchanged. Streaming constructors are **new entry points**, and must produce **byte-identical `arrays()`** to the existing constructors on the same data.
- **Materialized-input control mode.** Load the whole staged matrix (the current behavior), then build. This measures how much input materialization adds, and reproduces the earlier "RSS = loader" effect on CESNET.

### 7.3 Persistence [P]

Each built index writes its `arrays()` as an uncompressed archive of `.npy` arrays (the existing Rust `npy::write`). The record includes logical bytes, file bytes, and optionally zstd-compressed bytes as a secondary measure. A **load-only** worker reads that file back to measure `M_index` and `M_query` without leftover build state. This removes the allocator-retention confound behind the earlier 44% "reduction".

## 8. Memory benchmarking methodology

### 8.1 Phase isolation

```
process boundary ─────────────────────────────────────────────────────────────────────────────
 [prep S0..S5]   (one process per stage)  → M_load, M_prep: /usr/bin/time -v | ru_maxrss, cgroup memory.peak
─────────────────────────────────────────────────────────────────────────────────────────────
 [build worker]  startup ─▶ baseline ─▶ build (stream) ─▶ persist ─▶ exit
                            │ mark heap, reset VmHWM     │ heap live = index; VmHWM_build; RSS after
─────────────────────────────────────────────────────────────────────────────────────────────
 [query worker]  startup ─▶ baseline ─▶ load index ─▶ mark ─▶ warmup ─▶ timed queries ─▶ verify ─▶ exit
                                         M_index           │ reset VmHWM; heap peak above mark = M_query
─────────────────────────────────────────────────────────────────────────────────────────────
 [e2e control]   one process: load whole staged matrix → build → query  (reproduces the historical setup)
```

| Quantity | Primary instrument (exact) | Secondary instrument (OS view) |
| --- | --- | --- |
| A. `M_load` | — | Stage process peak (`ru_maxrss`; Linux VmHWM; cgroup `memory.peak`) |
| B. `M_prep` | tracemalloc for Python stages (NumPy buffers) | Same as A, per stage |
| C. `M_build` | `profile-alloc` counting allocator: **peak live heap above the phase-start mark**, **total bytes allocated**, **allocation count**. Two counters (`TOTAL`, `COUNT`) are added to the existing `CURRENT` and `PEAK` | Linux: write `5` to `/proc/self/clear_refs` at build start, read `VmHWM` at build end, subtract baseline `VmRSS`. macOS: `ru_maxrss` lifetime only, plus a 5 ms external sampler (approximate) |
| D. `M_index` | Logical `arrays()` bytes; heap live after build (includes `Vec` capacity slack); file bytes | RSS of the load-only worker after loading, minus its own startup baseline |
| E. `M_query` | Heap peak above the post-load mark | Phase-reset VmHWM above post-load RSS (Linux) |
| `M_e2e` | Maximum over the stage peaks | Lifetime VmHWM of the e2e control; cgroup `memory.peak` |

**Derived metrics:**
- Bytes per indexed record: `M_index / R`.
- **Marginal bytes per row**: the slope of a least-squares fit over the 4 sizes.
- Allocation amplification: `total allocated during build / final index bytes`.
- Transient overhead: `peak heap during build − final heap`.

### 8.2 Hosts and environment

| Host | Use | Notes |
| --- | --- | --- |
| H1: Apple M2, 8 cores (4P+4E), 16 GiB, macOS 15.8.3 [V] | Development, correctness, **allocator-exact** heap metrics (they do not depend on the OS), approximate RSS | No per-phase RSS reset. 16 KiB pages. Often shared with other heavy sessions, so the 4.50 GiB admission guard is mandatory |
| H2: one **single** Linux host (x86-64 or arm64, cgroup v2, kernel ≥ 5.19 for `memory.peak`) | **Authoritative RSS** phase peaks and the capacity frontier (§10.3) | Choice of host is an open decision (§13 Q1): a local Linux VM (fixed memory allotment) or one EC2 instance, which needs separate approval. Not multi-machine |

Record for every trial:
- CPU model, cores, RAM, OS and kernel version, page size.
- Transparent-hugepage mode (`/sys/kernel/mm/transparent_hugepage/enabled`; set to `madvise` or `never` and record it).
- `rustc` version and `RUSTFLAGS`. Pin `-C target-cpu=native` **or** a stated baseline. EC2 binaries earlier lacked popcnt; disclose this either way.
- Allocator (system malloc, the same for all arms), binary SHA-256, thread count (1; all numeric thread variables set to 1).
- Input hashes, free memory at admission, and the swap state (disabled on H2 for the capacity tests).

### 8.3 Protocol

- A fresh process for every (arm, N, mode, repeat). Arm order is randomized per repeat with a recorded seed.
- **Repeats.** Heap metrics are deterministic for a given binary and input: 2 repeats, which must agree exactly (any difference is a bug). RSS and timing: 5 repeats; report the median and the min–max range.
- **Correctness is a gate, not a metric.** Each query worker's score array must equal the oracle bit for bit (SHA-256). The oracle is the Python unpacked `BruteForce` over the staged int8, computed once per (FS, N), with no timed arm involved. A mismatch invalidates the trial.
- Every trial runs the existing admission guard. A sampled watchdog stops a trial over budget, and the trial is recorded as over budget, never dropped.
- Output directories must be new. Results are never pooled across hosts, binaries or campaigns.

## 9. Baseline comparison methodology

- **Equal input.** Every arm reads the same hash-pinned `ref_N.i8.npy`, the same `counts.npy` and the same `queries.i8.npy`, through the same `StagedReader` with the same `chunk_rows`. Arms that need two passes pay the second read. Its time is reported separately as I/O and not hidden.
- **Equal content.** Each persisted index holds only what the score contract needs. No labels go into any arm. Fixed metadata (counts, offsets) is counted for every arm.
- **Equal answers.** Bit-identical scores against the oracle for all queries.
- **The primary comparison is M against P** (the hypothesis), with **M against B** to attribute any effect to colors specifically. **K against I** reproduces the historical comparison on new data. **P0** controls are included only to reproduce the historical numbers.
- **Report packed honestly.** 4-bit nibble packing is not the minimum possible encoding (a variable bit-width per feature would be smaller). It is the fairest *existing* baseline, not a lower bound.
- **Inverted postings.** Run at all sizes for continuity. They are structurally `≥ 4F` bytes per row, so they cannot decide the hypothesis against packed.

### Pre-registered decision rule [P]

"M has a meaningful memory advantage" means all of the following:
- At N = 500K and N = 1M, independent samples, for both FS-A and FS-B reported separately:
  - M's **build peak heap increment** is at least 20% below P's.
  - **Or** M's **persistent bytes** are at least 20% below P's.
- In either case, all trials are exact, and the effect is in the same direction at every size from 100K up.
- Any advantage that disappears when padding tokens are excluded from `C` is labeled **padding-induced**.

If M beats only I/K, report it as "smaller than conventional postings", not as support for H.

## 10. Experimental configurations

### 10.1 Sizes and samples

| Config | Reference N (nested prefixes of one keyed-hash ranking, W-2021-40) | Queries | Repeats |
| --- | --- | --- | --- |
| Main | 30K, 100K, 500K, 1M | 2,000 from W-2021-41, the same for every N | 2 heap / 5 RSS-time |
| Sampling variance | 3 disjoint draws at 30K and 100K | Same | Heap and statistics only |
| Single-day sensitivity | 100K and 1M drawn from one day table | Same | Statistics + M, P, B only |
| Feature sets | FS-A and FS-B for every row above | — | — |

- Duplicates are **retained**. Every row keeps its position, which matches the existing semantics.
- Duplicate rates are reported at three levels: raw projected vectors, binned vectors, and binned vectors within each label.
- A multiplicity mapping (store distinct rows plus row → distinct-row IDs) is **analyzed only analytically** in M3 (`U·8⌈F/16⌉ + R·⌈log2 U⌉/8` bytes). It is a separate extension (§15) because it adds an algorithm.

### 10.2 Modes

1. **Streaming build** (primary).
2. **Materialized-input build** (control).
3. **Load-only + query** (`M_index`, `M_query`).
4. **e2e control.**

The first three run for all arms and sizes; the e2e control runs at 100K and 1M.

### 10.3 Constrained-memory capacity frontier (H2 only)

For memory caps of 32, 64, 128 and 256 MiB (cgroup v2 `memory.max`, swap off), find the largest staged N that each arm builds and persists (streaming mode), by bisection over pre-staged sizes up to 4M if XS allows. Report the OOM or the success. This addresses priority 4 directly. cgroup accounting includes page cache from reading the staged input, so record `memory.stat` file/anon separately.

### 10.4 Scaling analysis

- Fit `M(N) = a + bN` per arm and metric.
- Report `b` (marginal bytes per row) and the residual curvature.
- Track `C(N)` and `U(N)/N`. Colors split as `N` grows, so the advantage of M over B can only shrink with `N`, unless new padding or deterministic dependencies appear. Distinct-row fractions fall with `N` (sublinear).

## 11. Implementation milestones

### 11.1 Repository organization [P]

```
experiments/cesnet-tls22/          # docs + configs + committed small summaries (this directory)
  PLAN.md                          # this file
  README.md                        # how to run; links to the docs/developer guide
  DATASET.md                       # verified facts, license, citation, checksums, open questions
  REPRODUCE.md                     # exact commands, environment capture, expected hashes
  configs/
    features_fs_a.yaml, features_fs_b.yaml   # column lists, categorical rules, padding encoding
    samples.yaml                   # seeds, sizes, period/day selection
    campaign_main.yaml, campaign_capacity.yaml
  results/<run_id>/summary.{md,json}, environment.json   # small, committed; raw trials stay in ignored results/
experiments/cesnet_tls22_prepare.py  # S0–S5 (flat module, matching the repo's `python3 -m experiments.X` style;
experiments/cesnet_tls22_stats.py    #   a hyphenated directory cannot be imported as a package)
experiments/cesnet_tls22_bench.py    # trial runner wrapping native_bench (fresh process, guard, oracle)
rust/flow_index/src/stream.rs        # StagedReader + streaming constructors (new entry points only)
tests/test_cesnet_tls22_*.py; rust/flow_index/tests/stream.rs
docs/developer/cesnet-tls22-memory.md  # implemented-behavior guide, linked from docs/index.md
$CESNET_TLS22_ROOT (outside the repo) # XS.h5, Parquet, staged .npy; never committed
results/cesnet_tls22_<plan>_<date>_<tag>/  # Git-ignored raw trials (unique paths, never overwritten)
```

- Add `.gitignore` patterns for `*.h5`, `*.npy` and `*.npz` under the data root, and `*.csv.gz`, at M0.
- Per AGENTS.md, add `docs/developer/cesnet-tls22-memory.md` to `docs/index.md` when the first implementation lands. That is not done now, because this task is limited to PLAN.md.
- Do not modify `drift_detection/`, the existing arms or the existing results.

### 11.2 Milestones

| ID | Milestone | Deliverables | Depends on |
| --- | --- | --- | --- |
| **M0** | Approve the plan and resolve decisions | Answers to §13 Q1–Q6; directory scaffold; ignore patterns; `DATASET.md` | — |
| **M1** | Acquire and inspect | XS download plus SHA-256; `schema.json` (columns, dtypes, PPI layout, per-day counts, ID uniqueness, NaN counts); check of the facts tagged [A] in §5; decision on the XS sampling method | M0 |
| **M2** | Bounded preprocessing | S2–S5 modules, tests on synthetic HDF5 fixtures, staged FS-A and FS-B for all sizes; `M_prep` per stage | M1 |
| **M3** | **Redundancy and analytic storage gate** | §6.4 statistics for every config; predicted bytes per arm; padding attribution; written go/no-go | M2 |
| **M4** | Measurement harness | `profile-alloc` `TOTAL`/`COUNT` counters; Linux phase-reset VmHWM in `native_bench`; load-only and query worker; persistence; environment capture | M0 (in parallel with M1–M3) |
| **M5** | Streaming constructors + arm M | `StagedReader`; streaming P, B, M, I, K; color-bitmap score arm | M4 |
| **M6** | Main campaign | §10.1–10.2 on H1 (heap) and H2 (RSS) | M3 go, M5 |
| **M7** | Capacity frontier | §10.3 on H2 | M6 |
| **M8** | Analysis and write-up | `docs/developer/cesnet-tls22-memory.md`, committed summaries, verdict on H under the §9 rule | M6, M7 |

**Status after 2026-11-27:**
- **M0:** partly done. Q1–Q3 are answered in §13; the scaffold exists. Ignore rules were not needed, because data live outside the repository.
- **M1, M2, M3:** done (M1-M3-RESULTS.md).
- **M3 gate:** negative for colors (§0.5).
- **M4:** reduced to the optional M4-lite (§16).
- **M5's arm M:** cancelled.
- **M6–M8:** only if the team wants the FS-A bitmap-versus-packed observation settled with real construction, or approves a row-level multiplicity arm (§15).

**Implemented files:**
- `experiments/cesnet_tls22_{memory,prepare,stats,rust_check}.py`
- `experiments/cesnet-tls22/run_in_vm.sh`
- `tests/test_cesnet_tls22.py`
- This directory's `DATASET.md`, `M1-M3-RESULTS.md` and `evidence/`

The evidence lives in `evidence/` rather than `results/`, because `.gitignore` ignores every `results/` directory.

## 12. Expected storage and computational requirements

Bytes per row come from §3.3 with `V ≈ 6F` (decile bins) [A, replaced by M3 measurements].

| Item | FS-A (F≈26, V≈150) | FS-B (F≈116, V≈600–850) |
| --- | --- | --- |
| Staged int8 per row | 26 B | 116 B |
| P packed per row | 16 B (2 words) | 64 B (8 words) |
| B bitmap per row | ≈19 B | ≈75–106 B |
| I postings per row | 104 B | 464 B |
| At 1M rows: P / B / I | 16 / ≈19 / 104 MB | 64 / ≈75–106 / 464 MB |
| Criterion `C < 64⌈F/16⌉` | `C < 128` | `C < 512` |

**[M3 actual]** For FS-A, F = 22, V = 103, C = 100: packed 16.00, bitmap 12.88 B/row. For FS-B, F = 111, V = 487, C = 459: packed 56.00, bitmap 60.88 B/row. Uint32 postings are 88.0 and 444.0 B/row; staged int8 is 22 and 111 B/row. The prediction below is kept for the record. It overestimated V and C but correctly predicted that FS-B misses the threshold.

**Prediction [A], superseded:**
- FS-B has about 23 tokens per packet position (about 10 IPT bins + 3 DIR + about 10 SIZE), × 30 positions + about 150 FS-A tokens ≈ 840 tokens.
- Padding equalities remove about 30 of them (one SIZE/DIR pair per position), leaving `C ≈ 810 > 512`.
- So M would remain **larger** than P unless M3 finds substantial additional exact equalities.
- This is a falsifiable prediction for M3. If it holds, the result on persistent size is negative without building anything, and the campaign then mainly quantifies `M_build`, the effect of streaming, and the comparison against postings.

| Resource | Estimate |
| --- | --- |
| Disk | XS 1.29 GB; projected Parquet ≈ 1–3 GB (zstd, 10M rows; [A]); staged inputs for all sizes ≈ 0.2 GB; per-trial persisted indexes, deleted after hashing, ≤ 0.5 GB. **Total < 6 GB.** 234 GiB free on H1 [V] |
| Memory, preprocessing | Bounded to ≈ 0.3–0.6 GB by chunking [P, verified in M2] |
| Memory, largest trial | Materialized-mode I on FS-B at 1M: input 116 MB + postings 464 MB + loader copy ≈ 0.7 GB. Streaming arms ≤ ≈ 0.15 GB |
| Compute | Download minutes; S2 over 10M rows ≈ 10–30 min [A]; Rust builds < 1 s per trial at 1M (historical 0.29 s for D at 960K [V]); oracle (Python bounded brute) ≈ 1–2 min per (FS, N=1M); main campaign ≈ 4 sizes × 2 FS × 5–6 arms × 4 modes × ≤5 repeats ≈ 900 short trials, about 1–2 h of wall time |

- Any run on real data that exceeds about 30K rows needs the user's approval first.
- Free memory is checked before each run.

## 13. Risks and unresolved questions

**Risks:**

| ID | Risk | Mitigation |
| --- | --- | --- |
| R1 | XS sampling is undocumented. If it is class-stratified, its duplicate and color statistics differ from the full dataset | Inspect in M1. If needed, stream one day from the Zenodo CSV and compare statistics |
| R2 | Padding inflates color redundancy | Report `C` with and without padding tokens; label the effect as padding-induced (§9) |
| R3 | Missing values force packed arms onto the int16 path, which unfairly penalizes P | Primary encoding keeps the reference complete. Report NaN counts. If real NaNs exist, report the fallback explicitly and do not hide it |
| R4 | macOS RSS cannot isolate phases | Exact heap counters on H1; authoritative RSS only from H2 |
| R5 | Allocator behavior (retention, page size, THP) differs across hosts | Never compare RSS across hosts; heap counters are the cross-host measure |
| R6 | The kNN vote semantics (class masks scale with 191 classes) would change the conclusion | Defer. If needed later, store labels as a row-aligned side array instead of class masks, and evaluate separately |
| R7 | Decile edges depend on the edge-fit sample | Fixed disjoint edge-fit sample; edges hashed. A sensitivity check with a second seed at 100K (statistics only) |
| R8 | Streaming constructors could silently diverge from existing semantics | Byte-identical `arrays()` parity with the existing constructors, plus the score oracle on every trial |
| R9 | Host contention on the shared Mac | Admission guard; 5 repeats; record free memory; heap metrics are immune |
| R10 | Over-claiming | §9 rule fixed before data; "Mantis-inspired" wording; CESNET is not adware |

**Open questions (§13 Q1–Q6, answered at M0):**
- **Q1.** Which Linux host for H2: a local VM or one approved single EC2 instance?
  - *Answered:* the existing Colima VM, which is sufficient for M1–M3. No EC2.
- **Q2.** Accept datazoo XS as the source, or require the Zenodo CSV?
  - *Answered:* XS, with its undocumented sampling recorded as a limitation.
- **Q3.** Confirm FS-A and FS-B, and padding-as-value as the primary encoding.
  - *Answered:* used as specified, with uniform `fit_reference` binning.
- **Q4.** Confirm the §9 thresholds (20%; 500K and 1M).
- **Q5.** Should the posting arms I and K run up to 1M, or stop at 500K?
- **Q6.** Should the 1M size and the 4M capacity points be approved now or after M3?

**Facts to verify in M1/M3**, now resolved except the first:
- The 141.7M against 141,392,195 row discrepancy: **open**.
  - XS IDs range from 0 to 141,392,193, so XS is drawn from the 141,392,195-row ORIG.
- Exact column names, and whether `FLAG_*` are counts or booleans.
  - **Booleans**, equal to the bits of `TCP_FLAGS`.
- Whether `ID` is unique.
  - **Globally unique** in XS, but not equal to the row position.
- Per-class counts.
  - 191 APPs, with 62–348,237 rows each in XS; 21 categories (`inspect.json`).
- The actual NaN count.
  - **0**.
- Duplicate rates.
  - Binned: 33.7% (FS-A) and 83.4% (FS-B) distinct at 1M.
  - Raw: 99.97% distinct.

## 14. Acceptance criteria per milestone

| Milestone | Accepted when |
| --- | --- |
| M0 | Q1–Q6 answered in writing; scaffold and ignore rules committed; no raw data tracked (`git status` clean of data) |
| M1 | File SHA-256 recorded and reproducible; row counts per day match the datazoo metadata, with any mismatch documented; every [A] fact in §5 resolved or explicitly left open; license and citation in `DATASET.md` |
| M2 | Rerunning S2–S5 produces byte-identical outputs; the feature files contain no label or ID column (asserted by a test); staged files hold no replicated keys; S2/S5 peak RSS grows by less than 10% from 100K to 1M outputs, apart from the memmapped output; unit tests pass on synthetic fixtures with NaN, padding, more than 15 categories and constant columns |
| M3 | Statistics for every config, including 3-draw variance; predicted bytes reconcile with §3.3 formulas; padding attribution reported; a written go/no-go that states the prediction outcome |
| M4 | On synthetic fixtures, the heap counters report a known allocation within ±1 allocation header; the Linux phase reset is demonstrated (VmHWM falls after reset); load-only `M_index` is within page granularity of the logical bytes plus runtime baseline; existing Rust and Python tests are unchanged and pass (the focused suites named in `docs/developer/rust-port.md`, plus `drift_detection/test_drift_psi.py`) |
| M5 | Streaming `arrays()` are byte-identical to the in-memory constructors for P, B, I and K, at chunk sizes 1, 63, 64, 65 and 4,096 and on empty references; M equals B's scores bit for bit and its color mapping equals `refine_partition_word`; measured build heap peak ≤ final index + chunk buffer + documented `O(V)` scratch |
| M6 | 100% of trials exact; every metric in §8.1 present per trial; heap repeats agree exactly; RSS range ≤ 10% of the median, or the trial is flagged and rerun; environment recorded |
| M7 | For every (cap, arm), the largest successful N and the first failing N are recorded, with cgroup `memory.peak` and `memory.events` |
| M8 | The verdict follows the §9 rule mechanically; every claim is tagged with its measurement; limitations section included; linked from `docs/index.md` |

## 15. Future extensions (not part of the MVP)

- **Row-level multiplicity mapping:** distinct binned rows plus row → distinct-row IDs. This is the redundancy observed on CIC (51.6% distinct at 30K).
  - **[M3 actual]** On CESNET the distinct fractions at 1M are 33.7% (FS-A) and 83.4% (FS-B).
  - The analytic sizes are 7.77 and 49.19 B/row, against packed 16.00 and 56.00.
  - FS-A meets the ≤ 0.7 condition; FS-B does not.
  - This is the follow-up branch's Bw idea. It is a different hypothesis from token colors, so it needs team approval as a separate arm, and it is not part of the primary baseline.
- **Compressed color vectors** (RRR, Roaring or EWAH), which are closer to real Mantis.
- Variable-width bit packing, as a stronger baseline.
- **Deferred by the task:**
  - LSH and approximate nearest neighbor.
  - FAISS optimization.
  - MST or delta compression between color classes.
  - GPU acceleration.
  - Distributed indexing (`merge_summaries` already allows it) and AWS multi-machine runs.
  - Temporal drift evaluation (W-2021-40 against W-2021-41).
  - Application-disjoint retrieval.
  - kNN class-vote semantics on CESNET.
  - Dynamic append to built indexes.

## 16. Recommendation (updated after M1–M3)

1. **Does Mantis deserve further implementation work?** **No**, not for color classes on this evidence.
   - On CESNET's packet-sequence representation (FS-B), the Mantis-inspired color bitmap is 2.5% larger than packed and misses the threshold (459 against 448).
   - 24 of its 28 merges are padding artifacts. Without them, colors save 0.8% against the ordinary bitmap.
   - On FS-A, colors remove 3 of 103 bitmaps.
   - Together with the original data (288 > 256), this is the second independent dataset where token-level color classes give no meaningful persistent-storage advantage over packed.
   - Do not build the color-bitmap score arm or further color optimizations.
2. **Where the redundancy actually is:** row-level duplicates after binning.
   - At 1M, 66.3% of FS-A rows and 16.6% of FS-B rows repeat an earlier binned row; raw rows are 99.97% distinct.
   - A multiplicity map (the follow-up branch's Bw idea) would be 7.77 and 49.19 B/row, against packed 16.00 and 56.00 (analytic).
   - That is a **different hypothesis** from Mantis colors. Pursue it only if the team approves it as a separate arm.
3. **First memory bottleneck:** unchanged.
   - Input materialization dominates index construction.
   - M2 adds that unbounded preprocessing reads dominate too: 928 MiB for a 100K-row edge fit, before the fix.
4. **Incremental indexing:** streaming, bounded-scratch construction remains necessary for any `M_build` measurement to reflect the index rather than the input. It is not needed to settle the color question; M3 did that without building indexes.
5. **Fairest baseline:** unchanged. Bounded packed (P), with the ordinary bitmap (B) as the ablation that isolated the color effect here.
6. **After M4-Q (2026-11-28), the recommended next milestone is M4-Q2: a class-count sensitivity run.** It needs approval and is about 30 minutes.
   - **Arms:** B, C and Ck. Drop D and Dk, since M4-Q showed no color effect.
   - **Data:** 1M rows, FS-A and FS-B.
   - **Classes:** 21 `CATEGORY` and 191 `APP` vote classes, via `FLOW_BENCH_CLASSES` and labels from the separate label files.
   - **Radii:** tight, the crossover (r ≈ 65 for FS-B) and r = F.
   - **Why:** bitmap extraction cost scales with the number of classes and B's does not, so this is the condition most likely to remove the bitmap advantage under realistic kNN classification votes.
   - **Optional:** a branch-free bounded-radius variant of B as a separate arm, leaving B unchanged.
   - **Superseded:** the earlier M4-lite (`bounded` vs `bitmap-opt` heap profiling, score semantics) is superseded for the kNN arms by M4-Q's heap measurements. It remains available for the score arms.
7. **After M4-M's audit (2026-11-28), the next milestone needs a decision.** "Mantis compression" is not defined or implemented in the repository. The recommended option is **M4-M1: succinct (RRR-63) compression of the existing C/D bitmaps, explicitly labeled as such and not as Mantis.** It would:
   - be a dependency-free Rust implementation with exact reconstruction tests;
   - compare Model A (resident compressed bitmaps, streaming block decode per query) with Model B (memory-mapped compressed blocks);
   - run at 1M under cgroup budgets of, for example, 32, 64 and 128 MiB;
   - be paired with a streaming input loader so that peak RSS reflects the index.

   The alternatives are importing the published Mantis code (CQF and SDSL, C++, an external dependency) or evaluating the MST prototype on CESNET as MST. M4-Q2 (vote-class count) stays separate and deferred.
8. **After M4-M1 (2026-11-28):** see §0.8. The memory objective is met: −41 to −45% index bytes, −73 to −78% query-time peak RSS against the existing loader, and about 1.8× capacity per RAM budget, all exact. It costs batch time (hours per 100K FS-B queries). Next: decoder speed, then slow-storage Model B, then M4-Q2. Handoff: [docs/plans/m4-m-final-handoff.md](../../docs/plans/m4-m-final-handoff.md).
