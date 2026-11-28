# CESNET-TLS22 M4-M: Mantis compression — audit result: blocked (missing dependency)

> **Follow-up (2026-11-28):** after this audit, M4-M1 implemented a native Rust **Mantis-inspired, class-grouped RRR bitmap index**. It has exact colour classes with Mantis-style abundance IDs and an RRR-63 class table with `get_int`-style access. **CQF and Mantis-MST are not implemented.** Results are in [M4-M1-RESULTS.md](M4-M1-RESULTS.md). The audit below is unchanged as a record of the repository state on 2026-11-28 before M4-M1.

**Status (2026-11-28): stopped at the mandatory audit (task §3).**
- The repository contains **no Mantis compression implementation and no specification of one**. Every local, `origin` and `upstream` branch was searched, plus every worktree's uncommitted files.
- As instructed, nothing was relabeled as Mantis: not the color-class deduplication (arm D) and not the MST prototype.
- **No compression benchmark was run, and no compression ratio, resident memory or constrained-memory result for Mantis exists.**
- This report records:
  - the audit;
  - the exact semantics of what *does* exist;
  - one clearly labeled analytic bound;
  - the VM's memory facilities;
  - the decision needed to proceed.

Evidence is in [`evidence/m4m_20261128/`](evidence/m4m_20261128/). M4-Q is unchanged and committed separately ([M4-Q-RESULTS.md](M4-Q-RESULTS.md)).

## 1. Mantis implementation overview (audit)

**Search scope** (`mantis_audit_search.txt`):
- Every ref after `git fetch` of `origin` and `upstream`: 21 local branches and 23 remote-tracking branches, including `upstream/main` `1ceaf1b`, `upstream/wenjun` and `upstream/drift-detection`.
- The uncommitted and untracked files of all 10 worktrees.
- Code files were searched for: Mantis, RRR, SDSL, (counting) quotient filter / CQF, Squeakr, Roaring, EWAH, Elias, succinct, minimum spanning tree / MST.
- Paths were searched for mantis/mst/compress/rrr/cqf/succinct/delta.

| Technique | Where it exists | What it is | Is it Mantis compression? |
| --- | --- | --- | --- |
| Bitmap (C) | `rust/flow_index/src/bitmap_knn.rs`, `bitmap.rs` | One **uncompressed** u64 row bitmap per nonempty (feature, bin) token | No |
| Color-class dedup (D) | `BitmapKnnIndex::new(.., color=true)`; `InvertedIndex(colors=True)` | Exact partition refinement; identical posting lists stored once (uncompressed bitmaps or uint32 row-ID lists). The repository calls this "**Mantis-inspired**" | No. It is only Mantis's equivalence-class idea, already measured: 3 of 103 (FS-A) and 28 of 487 (FS-B) lists merged at 1M |
| MST delta postings | Branch `feature/mst-color-index` `d8e4a2b` (not merged): `pipeline/mst_color_retrieval.py`, `docs/developer/mst-color-retrieval.md` | Python prototype over the **uint32 row-ID color lists**, not bitmaps. A minimum spanning tree by symmetric-difference size; the root list plus XOR-toggle row-ID deltas, reconstructed per class visit along the parent chain | No. Its own doc says no "complete original Mantis framework" is measured. Result at 30K (CIC): arrays 56.9% smaller than color postings, but 7.7× slower, 22.3× slower to build, and no lower process memory; "do not adopt" |
| k-stop (Ck/Dk) | `BitmapKnnIndex::histogram_kstop` | Query-time early termination | No (not a representation) |
| **Mantis compressed color classes** (succinct RRR bit vectors with rank/select; CQF k-mer → color map) | **Nowhere**: no code, no crate, no vendored SDSL/CQF, no specification | — | **Missing** |

The Rust crate is dependency-free, and builds run `--offline`. There is no compressed bit-vector library to integrate.

### Answers to the audit questions

1. **What Mantis compresses.** In the published system (external literature; not present in this repository):
   - Mantis maps each k-mer to a color-class ID with a counting quotient filter.
   - It stores each distinct color class (a bit vector over samples) once, in RRR-compressed succinct bit vectors (SDSL).
   - Mantis-MST later replaced the color-class table with MST-based delta encoding.
   - In this repository, only the equivalence-class idea (D) exists.
2. **Data representation.** In the repository, D stores plain u64 bitmaps (or uint32 lists), so no compressed representation exists.
3. **Lossless?** Published Mantis (RRR, MST) is lossless. D is lossless and exact (M4-Q). The MST prototype is exact on its tested queries.
4. **Random bitmap access.**
   - Plain bitmaps (C/D): yes, at word level.
   - RRR (published): rank/select and block-level access, which this repository lacks.
   - The MST prototype: access requires walking the parent chain.
5. **What must be decompressed.**
   - D: nothing; its bitmaps are stored uncompressed.
   - MST prototype: individual classes, rebuilt along the tree path; it holds no whole-index copy.
   - RRR: would decode per 63-bit block, and only the blocks it needs.
6. **Compatibility with bitmap + k-stop.**
   - C, Ck and D accumulate whole u64 words of every selected bitmap across all rows, so any compressed bitmap must be decoded **in full, word by word, for every query**. Every row participates in every query.
   - A streaming block decoder (Model A) would avoid materializing the index, but would add decode work proportional to F × N per query.
   - Not testable here without an implementation.
7. **Metadata and reconstruction overhead.**
   - D: token → color map, 4 × T bytes (2 KiB for FS-B).
   - MST prototype: parent and offset arrays, plus one reconstruction mask per visited class.
   - RRR (published design): about 6 class bits per 63-bit block plus rank and offset samples. This is not measured here.

## 2. Exact compression semantics

There are none to report, because no Mantis compression is implemented. The existing exact semantics (C, D, Ck, Dk) are unchanged and verified in M4-Q:
- tie- and radius-inclusive class-by-distance counts;
- 1,685 + 20 trials, all exact.

## 3–12. Benchmark items

None was measured. These items depend on a Mantis implementation that doesn't exist:
- compression ratio and memory saving;
- serialized and compressed index size;
- resident memory, and construction, load and query peak RSS;
- decompression memory and throughput;
- Model A vs Model B;
- constrained-memory runs.

The facts that are established already:

**Uncompressed reference points** (M4-Q heap profile, 1M rows, k = 10, one class; `profile-alloc` counting allocator, separate processes):

| | Packed (B) | Bitmap (C) | Color bitmap (D) |
| --- | ---: | ---: | ---: |
| FS-A persistent / index heap | 16.2 MiB | 12.4 MiB | 12.0 MiB |
| FS-B persistent / index heap | 54.4 MiB | 58.2 MiB | 54.8 MiB |

- Construction temporaries: 0 in every arm.
- Query heap: at most 0.2 MiB for B, C and D; 0.6–1.0 MiB for Ck and Dk.
- Process VmHWM: 44–48 MiB (FS-A) and 213.6 MiB (FS-B), identical across arms and set by loading the input (input heap 28.6 / 113.6 MiB).
- So, for a resource-constrained deployment, **the input-loading path, not the index, currently dominates peak RSS**. No index compression can lower peak RSS below it until loading streams.

**Analytic bound** (`bitmap_entropy_bound.jsonl`; computed, not measured):
- This is the zero-order entropy of the actual 1M bitmaps. It is roughly the size an RRR-style per-bitmap compressor approaches, before its rank and sample metadata.
- It is **not a Mantis result**. It indicates whether such a compressor could plausibly give "substantial" savings.

| bits/row at 1M | Plain C bitmaps | Plain D bitmaps | H0 of D bitmaps | + RRR-63 class bits (6/63 per bit) | Packed (B) | Feature-wise entropy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FS-A | 103 | 100 | 49.3 | ≈ 58.8 | 128 | 32.3 |
| FS-B | 487 | 459 | 233.9 | ≈ 277.6 | 448 | 157.1 |

How to read the bound:
- A succinct bit-vector encoding of the existing bitmaps could plausibly reach about 1.6–1.7× smaller than plain D bitmaps, and 2.2× (FS-A) or 1.6× (FS-B) smaller than packed, **if** its per-block metadata and rank samples stay small.
- Color dedup contributes almost nothing to that bound: H0 is 49.3 bits/row for C and D alike on FS-A, and 253.0 against 233.9 on FS-B.
- Any such saving would come from **succinct bitmap compression**, which is a separate technique from Mantis's color classes, and from neither k-stop nor MST.

## 12. Resource-constrained deployment facilities (VM, verified)

`vm_memory_facilities.txt`:
- Colima VM: Linux 6.8.0-117, 6 vCPU, 8.31 GB RAM (7.68 GB available at audit time).
- **cgroup v2 with the memory controller.** Docker `--memory X --memory-swap X` is a hard cap with swap disabled; M1–M4-Q ran all stages under a 3 GiB cap.
- **No swap device**, so a memory cap causes an OOM kill, not swapping.
- THP set to `madvise`.

So enforced memory budgets *are* available for a future compression benchmark. None was run, because no compressed index exists. `ulimit` was not used and should not be relied on as an RSS cap.

## 13. Limitations

- The external Mantis source (CQF, SDSL RRR) was not imported. The task restricts integration to an implementation or specification already in the repository, and the crate builds offline with no dependencies.
- The entropy bound ignores RRR rank and offset samples, block-decode cost and the fact that k-stop needs every word of every selected bitmap per query.
- The MST prototype was not ported or run on CESNET. It is a separate technique (posting-list MST over row-ID lists), and was rejected for latency on CIC.

## 14. Recommendation

M4-M cannot proceed as specified. The project needs to decide what "Mantis compression" means for this index. Options:

1. **Recommended: M4-M1, succinct (RRR) bitmap compression, explicitly labeled as such.** Implement a dependency-free Rust RRR-63 bit vector (block classes plus combinatorial offsets plus rank samples) for the existing C/D bitmaps, with:
   - exact reconstruction tests;
   - Model A (resident compressed bitmaps, streaming block decode per query);
   - Model B (memory-mapped compressed blocks);
   - cgroup budgets of, for example, 32, 64 and 128 MiB at 1M.

   The bound above says it could be worth about 1.6–2× in index memory. It would be **succinct-bit-vector compression as used inside Mantis, not Mantis**. It needs approval as a new representation arm.
2. **Import the published Mantis code** (CQF and SDSL, C++). This is heavyweight and built for k-mer data. It needs approval for an external dependency and FFI.
3. **Evaluate the existing MST prototype on CESNET**, as MST, not Mantis, on bitmaps or row-ID lists. Its CIC results already show a large latency cost.

**Do not expect any index compression to help peak RSS** until the input loader streams (PLAN §7.2). Today peak RSS is set by the loaded input, at about 3–4× the index size at 1M (FS-A: 44–48 against 12–16 MiB; FS-B: 213.6 against 54–58 MiB).

M4-Q2 (21 or 191 vote classes) stays a separate, deferred milestone. The vote-class count doesn't change the token bitmaps, only the class masks (one bitmap per class).
