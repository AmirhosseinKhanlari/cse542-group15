# CESNET-TLS22 M4-M1: memory-efficient exact kNN with a Mantis-inspired, class-grouped RRR bitmap index

**Status:** complete (2026-11-28).
- **Run 1:** 228 trials. **Run 2:** 136 targeted trials (the new `rrr_classes` arm, corrected capped builds and the fair shared-budget comparison).
- **Oracle verification:** 208 / 208 query trials with exact votes, and 54 / 54 with exact per-distance counts.
- **Reconstruction:** all 10 indexes rebuild and decode exactly.
- **Supersession:** the only invalid records (8 run-1 capped builds that hit a harness ENOENT) are superseded by run 2.
- **Git:** raw logs stay outside Git; the compact evidence is in [`evidence/m4m1_20261128/`](evidence/m4m1_20261128/).

## Research question and deployment

**Question:** can Mantis-inspired compressed bitmap indexing make exact historical kNN retrieval substantially more memory-efficient for **offline** network-traffic analysis?

**Deployment:** offline historical analysis and batch kNN retrieval; not real-time per-flow classification.
- **Primary metrics:** index storage, peak construction memory, resident memory, query working memory, the largest historical dataset under a fixed RAM budget, and exactness.
- **Secondary metrics** (a space-time trade-off, not an optimization target): batch throughput, total batch time and decompression overhead.

**Short answer:** yes for memory; time pays for it.
- **Storage:** RRR cuts index bytes by 41–45%, and class grouping adds up to 7%.
- **Streaming:** construction runs in 4–18 MiB regardless of input size, and streaming plus compression cut query-time peak RSS by 73–78% against the existing loader.
- **Capacity:** about 1.75–1.8× more historical rows fit in a fixed heap budget.
- **Time:** compressed queries decode every selected bitmap, so batch throughput falls by one to two orders of magnitude. Offline windows stretch from minutes to hours (§8).

## 1. What was implemented: actual Mantis components, Mantis-inspired components and RRR-only

The system is a native Rust (`rust/flow_index/src/{rrr,mantis,stream}.rs`) **Mantis-inspired, class-grouped RRR bitmap index**, with streaming construction, heap or mmap loading and k-stop retrieval. It is **not the complete Mantis architecture**.

| Component | Published Mantis | Here | Classification |
| --- | --- | --- | --- |
| Key → class map | Counting quotient filter over k-mer hashes | Dense `u32` token → class array (≤ 514 keys) | **CQF not implemented** |
| Equivalence-class table | Classes found by hash (MurmurHash128, unverified) | Found exactly (`refine_partition_word` per chunk + `merge_summaries`) | Mantis component, ported (exact) |
| Abundance-ordered class IDs | Yes | Yes (arm `mantis`) | Mantis component; **measured contribution 0 bytes** |
| RRR-63 class storage, class *i* at offset *i* × length | `sdsl::rrr_vector<63>` | `rrr.rs` (sdsl block layout, re-implemented natively) | Mantis component, ported |
| On-demand 64-bit decode | `get_int(offset, 64)` | `RrrView::get_word`, plus a sequential `Cursor` | Mantis component, ported |
| Construction | Uncompressed `bv_buffer` of whole classes | Two streaming passes; (chunk × class) segments encoded and streamed to disk | Adapted (bounded memory) |
| Mantis-MST | MST over classes (de Bruijn-neighbour edges) | Not implemented: failed the gate (1.7–2× *larger* than plain bitmaps; `evidence/.../mst_gate.jsonl`) | **MST not implemented** |
| Decoded-class cache | MST query path | Not implemented; batch-level block decode instead | Not ported |
| `rrr_tokens` | — | RRR over token bitmaps, no classes | **RRR-only baseline, not Mantis** |
| `plain_classes`, M4-Q D/Dk | — | Colour classes over plain bitmaps | **Mantis-inspired** dedup only |
| k-stop | — | `histogram_kstop` (from `local-research-followups` `91f35cd`) | Not Mantis |
| Heap vs mmap index | Whole RRR files read into RAM | Model A (heap) and Model B (mmap; touched pages only, reclaimable) | Extension |

## 2. Arms and method

| Arm | Layout | Grouping | Loader |
| --- | --- | --- | --- |
| `ck` (existing Bitmap + k-stop) | Plain `BitmapKnnIndex` | Tokens | Existing whole-matrix loader |
| `b` (existing packed) | Packed `KnnIndex` | — | Existing whole-matrix loader |
| `plain_tokens` | Plain | Tokens | Streaming |
| `plain_classes` | Plain | Exact classes, abundance IDs | Streaming |
| `rrr_tokens` | RRR-63 | Tokens | Streaming |
| `rrr_classes` | RRR-63 | Exact classes, first-token order | Streaming |
| `mantis` | RRR-63 | Exact classes, abundance IDs | Streaming |

**Host and environment:**
- Existing Colima VM: aarch64, 6 vCPU, 8 GiB, Linux 6.8, cgroup v2, swap off; Apple M2 host.
- One fresh container per trial, so every process starts cold.
- Caps are `docker --memory X --memory-swap X`; OOM kills are read from `docker inspect State.OOMKilled`.
- 4.5 GiB VM free-memory guard before every trial.

**Binaries:**
- Run 1: `mantis_bench` `5b6ba2d1…`.
- Run 2: `37785f52…`. This equals `d39abf8` rebuilt with two later doc-comment edits reverted; see `evidence/.../provenance/`.
- Every index built by run 2 is byte-identical to run 1's (`index_sha256.txt`).

**Workload:**
- The M4-Q 1M staged references (independent W-2021-40 rows, duplicates kept).
- The **first 200 of the 1,500 M4-Q evaluation queries** (W-2021-41, disjoint). 20 warmup queries, 32 single-query latency calls and one 200-query window per trial.
- One vote class (neighbour counts).
- k = 10 at the tight radius (FS-A r = 0, FS-B r = 1) and at the unbounded radius (r = F).
- Batch 1, plus batch 8 where noted.

**Timing caveat:** compressed FS-A throughput in run 2 is about 1.8× run 1's for identical code (24 against 13.6 q/s), because the host was shared with other sessions during run 1. Compare throughputs only within a run. The fair comparison (§7) ran every arm in one period.

## 3. Index storage (primary; exact payload bytes)

| Arm | FS-A payload | vs plain | FS-B payload | vs plain |
| --- | ---: | ---: | ---: | ---: |
| `plain_tokens` | 13,289,472 | 1.00× | 62,834,688 | 1.00× |
| `plain_classes` | 12,902,400 | 1.03× (−2.9%) | 59,222,016 | 1.06× (−5.7%) |
| `rrr_tokens` (RRR-only) | 7,321,952 | **1.82× (−44.9%)** | 36,964,096 | **1.70× (−41.2%)** |
| `rrr_classes` | 7,272,792 | 1.83× (−45.3%) | 34,274,408 | 1.83× (−45.5%) |
| `mantis` | 7,272,792 | 1.83× (−45.3%) | 34,274,408 | 1.83× (−45.5%) |

**Where the saving comes from:**
- **RRR compression:** −44.9% (FS-A) and −41.2% (FS-B).
- **Class grouping on top of RRR:** −0.7% on FS-A (3 of 103 bitmaps merged) and −7.3% on FS-B (28 of 487).
- **Abundance-ordered IDs: 0 bytes.** `rrr_classes` and `mantis` are equal byte for byte in size.

**Payload breakdown** (`mantis`):

| | Class bits | Offsets | Samples |
| --- | ---: | ---: | ---: |
| FS-A | 1,228,800 | 5,634,392 | 409,600 |
| FS-B | 5,640,192 | 26,754,152 | 1,880,064 |

**Against M4-Q's kNN layouts:** packed `b` is 17.0 MB (FS-A) and 57.0 MB (FS-B), so class-grouped RRR is 2.3× and 1.7× smaller.

## 4. Construction memory (primary)

Streaming builder; run 2 is the fixed builder, and its outputs are byte-identical to run 1's.

| 1M rows | VmHWM | Heap peak | Build time |
| --- | ---: | ---: | ---: |
| FS-A `plain_tokens` | 4.4 MiB | 3.1 MiB | 114 ms |
| FS-A `rrr_tokens` / `rrr_classes` / `mantis` | 5.5 / 5.6 / 5.4 MiB | 4.1 MiB | 131 / 173 / 173 ms |
| FS-B `plain_tokens` | 12.8 MiB | 11.5 MiB | 693 ms |
| FS-B `rrr_tokens` / `rrr_classes` / `mantis` | 17.7 / 17.3 / 17.8 MiB | 15.6–15.9 MiB | 641 / 853 / 864 ms |
| Existing whole-matrix loader, before any index (M4-Q) | 36 / 167 MiB | — | — |

- **What the run-2 fix changed:** the FS-B RRR build went from 37.6 to 17.7 MiB by reading int8 straight into the chunk buffer and streaming the RRR class and sample arrays to disk.
- **Scaling:** construction memory is dominated by fixed chunk buffers, not by the reference size. Only the one-bit-per-row class mask grows with N.

**Capped builds** (each row says which builder produced it):

| Configuration | Result |
| --- | --- |
| All FS-A arms at 128 / 64 / 32 MiB | Succeed (run 2 for 64 / 32 MiB and for `rrr_classes`) |
| FS-B plain arms at 128 / 64 / 32 MiB | Succeed (run 1) |
| FS-B `rrr_tokens`, `mantis` at 128 / 64 MiB | Succeed with the old builder (run 1; peak RSS 35–38 MiB) |
| FS-B `rrr_tokens`, `mantis`, `rrr_classes` at 32 MiB | **Succeed with the fixed builder** (run 2; peak RSS 17.3–17.8 MiB) |
| FS-B `rrr_classes` at 128 / 64 MiB | Succeed (run 2) |

Under a cap, cgroup `memory.peak` reaches the cap because it counts reclaimable page cache from reading the input and writing the index. VmHWM is the process's own peak.

## 5. Resident and query working memory (primary)

Uncapped, heap mode; median of 2 repetitions.

| Arm | FS-A VmHWM | FS-B VmHWM |
| --- | ---: | ---: |
| `ck` (existing loader) | 36.1 MiB | 167.0 MiB |
| `b` (existing loader) | 39.4 MiB | 162.4 MiB |
| `plain_tokens` | 15.4 MiB | 63.9 MiB |
| `plain_classes` | 15.0 MiB | 60.4 MiB |
| `rrr_tokens` | 9.9 MiB | 39.9 MiB |
| `rrr_classes` | 9.8 MiB | 36.7–37.3 MiB |
| `mantis` | 9.9 MiB | 37.3 MiB |

**The two savings are separate:**
- **Streaming** (`ck` → `plain_tokens`, same plain bitmaps): −57% on FS-A and −62% on FS-B. This removes the decoded input matrix and the loader's copy.
- **RRR compression** (`plain_tokens` → `rrr_tokens`): −36% and −38%.
- **Class grouping** (`rrr_tokens` → `rrr_classes` / `mantis`): −1% and −7%.
- **All together**, against the existing Ck path: **−73% (FS-A) and −78% (FS-B)**.

**Resident composition:**
- **Heap mode (Model A):** the index is anonymous memory (RssAnon at load 7.3 / 33.2 MiB for class-grouped RRR) plus about 1.8 MiB of file-backed binary and libraries.
- **Mmap mode (Model B):** anonymous memory is 0.2–0.3 MiB at load and 1.0–2.7 MiB while querying. The index is **file-backed, reclaimable** RssFile: 8.8 / 34.6 MiB for class-grouped RRR, and 14.6 / 61.8 MiB for plain.

**Query working memory** (heap above the loaded index):
- Batch 1: 0.8 MiB (FS-A) and 1.7–2.4 MiB (FS-B). This is the counter planes plus one decoded chunk per touched group.
- Batch 8: 5.9 and 11.2–11.6 MiB.

## 6. Largest historical dataset under a fixed RAM budget (primary; model fitted to measurements)

The model treats each row's cost as index payload + counter planes (planes × 8 / 64 bytes) + one class-mask bit. The fixed overhead is the measured 1M VmHWM minus that per-row cost (2.0–3.8 MiB). It reproduces every measured outcome:
- FS-A at 12 MiB: plain OOM, compressed fits.
- FS-B at 32 MiB: compressed heap OOM.
- FS-B at 64 MiB: plain fits.

| Max rows, heap mode, batch 1 | 32 MiB | 64 MiB | 128 MiB | 256 MiB |
| --- | ---: | ---: | ---: | ---: |
| FS-A `plain_tokens` (14.04 B/row) | 2.24M | 4.63M | 9.41M | 18.97M |
| FS-A `rrr_classes` (8.02 B/row) | 3.90M | 8.08M | 16.45M | 33.18M |
| FS-B `plain_tokens` (63.83 B/row) | 0.48M | 1.00M | 2.05M | 4.16M |
| FS-B `rrr_classes` (35.27 B/row) | 0.84M | 1.79M | 3.70M | 7.50M |
| Existing `ck` loader, FS-B | — | — | **< 1M** (OOM at 128 MiB) | — |

So class-grouped RRR holds **1.75× (FS-A) and 1.80× (FS-B) more historical rows** in the same heap budget than plain streamed bitmaps.

This is a linear extrapolation from 1M measurements. It is valid while the per-row payload stays stable; M3 measured the class count at 456–459 from 30K to 1M rows. Mmap mode can exceed these limits by paging (§7). 10M rows were not run.

## 7. Fair shared-budget comparison (primary; run 2, all arms in one period)

Tight configuration, 2 repetitions. **Budget chosen between the measured compressed and plain needs:** FS-A 12 MiB, FS-B 48 MiB.

| Arm and mode | Result | q/s | VmHWM | RssAnon / RssFile at query end | Major faults | File refaults | `memory.events` max |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| **FS-A, 12 MiB** | | | | | | | |
| `plain_tokens` heap | **OOM** (2/2) | — | — | — | — | — | — |
| `plain_classes` heap | **OOM** (2/2) | — | — | — | — | — | — |
| `plain_tokens` mmap | ok | 206–226 | 12.5 MiB | 0.8 / 10.8–11.0 MiB | 15,360–15,621 | 177,912–182,809 | 3,405–3,513 |
| `plain_classes` mmap | ok | 236–285 | 12.5 MiB | 0.8 / 10.4–10.9 MiB | 12,934–12,948 | 123,756–128,553 | 2,355–2,491 |
| `rrr_tokens` heap / mmap | ok | 24.2–24.3 / 22.0–23.2 | 9.9 MiB | 8.1 / 1.8; 1.0 / 8.9 MiB | 4 / 54 | **0** | 18 / 0 |
| `rrr_classes` heap / mmap | ok | 24.2–24.8 / 21.9–23.7 | 9.8 MiB | 8.1 / 1.8; 1.0 / 8.8 MiB | 4 / 57 | **0** | 17 / 0 |
| `mantis` heap / mmap | ok | 23.4–23.8 / 23.6–24.3 | 9.8 MiB | 8.1 / 1.8; 1.0 / 8.8 MiB | 4 / 54 | **0** | 17 / 0 |
| **FS-B, 48 MiB** | | | | | | | |
| `plain_tokens` heap | **OOM** (2/2) | — | — | — | — | — | — |
| `plain_classes` heap | **OOM** (2/2) | — | — | — | — | — | — |
| `plain_tokens` mmap | ok | 18.3–19.6 | 48.0 MiB | 2.0 / 44.2–44.3 MiB | 135,846–135,854 | 3,855,360–3,857,126 | 69,287–69,459 |
| `plain_classes` mmap | ok | 65.0–65.3 | 47.9 MiB | 2.0 / 41.7–42.2 MiB | 49,200–49,479 | 654,373–655,473 | 12,615–12,642 |
| `rrr_tokens` heap / mmap | ok | 3.6 / 3.6–3.8 | 40.0 MiB | 36.7 / 1.8; 1.4 / 37.1 MiB | 4 / 180 | **0** | 109 / 0 |
| `rrr_classes` heap / mmap | ok | 4.3–4.4 / 4.3–4.4 | 37.3 MiB | 35.6 / 1.8; 2.7 / 34.6 MiB | 4 / 187 | **0** | 87 / 0 |
| `mantis` heap / mmap | ok | 4.3 / 4.3–4.4 | 37.3 MiB | 35.5 / 1.8; 2.7 / 34.6 MiB | 4 / 191 | **0** | 87 / 0 |

**Reading:**
- **At a budget below the plain index's resident size, plain heap fails.**
- **Plain mmap survives only by continuous page reclaim and refault:** 13K–136K major faults and up to 3.9M file refaults per 252 queries. Every query re-reads index pages.
- **The compressed index stays resident** with no refaults.
- **Plain mmap is still faster here,** because each "refault" is served from the host's page cache over virtiofs (memory speed). On real slow storage (SD card, HDD, network disk), 3.9M page refaults per batch would dominate. This setup can't quantify that, so **don't read the plain-mmap throughput as representative of a constrained device.**

**Metric notes:**
- cgroup `memory.peak` equals the budget in heap mode (page cache from reading the index file fills the remainder) and equals RSS in mmap mode.
- The cgroup `memory.stat` anon/file values are read at process exit, after the index is released, so they aren't peak composition; the RssAnon/RssFile columns are.
- `memory.events` "max" counts reclaim events at the limit.

**32 MiB results** (run 1, one repetition each; not overstated):
- **FS-A:** every streamed arm runs at 32 MiB, and the existing `ck` / `b` loaders are OOM-killed.
- **FS-B:** plain heap and compressed heap are both OOM-killed (they need 64 and 37–40 MiB).
- **FS-B, compressed mmap:** runs at an unchanged 3.3–4.1 q/s (run 2's `rrr_classes`: 4.0 q/s), with RssFile 28.2–29.2 MiB (VmHWM 32.2–32.6 MiB).
- **FS-B, plain mmap:** runs at 18–22 q/s, against about 600 uncapped, through refaults.
- **What this shows:** a 1M FS-B history can be *queried* at 32 MiB only by paging the index from storage, compressed or not. It is not resident at 32 MiB in either form.

## 8. Batch throughput and processing time (secondary: the space-time trade-off)

Run 2 (fair phase and `rrr_classes` runs), tight configuration, against a 1M-row history:

| Arm | FS-A q/s | FS-A: 100K queries | FS-B q/s | FS-B: 100K queries |
| --- | ---: | ---: | ---: | ---: |
| `rrr_classes` heap, batch 1 | 24.7 | 68 min | 4.3 | 6.5 h |
| `rrr_classes` heap, batch 8 | 58.1 | 29 min | 12.2 | 2.3 h |
| `plain_tokens` heap (uncapped, run 1) | 1,684 | 1 min | 296–613 | 3–6 min |
| `ck` (uncapped, run 1) | 2,845 | 35 s | 613 | 3 min |

**Decompression overhead:**
- RRR decodes at 64–66 MB/s sequentially (run 2; 34–40 MB/s in run 1 under host load). A random 64-bit `get_word` takes 0.30–0.41 µs.
- Plain words read at 30–40 GB/s from heap, and 2.5–3 GB/s on first mmap touch.
- Exact k-stop must accumulate every row, so each query decodes every selected bitmap in full: about 2.75 MB (FS-A) or about 14 MB (FS-B).
- That makes compressed queries about **70× (FS-A) and 70–140× (FS-B) slower than plain streamed bitmaps**. This compares run 2's compressed throughput with run 1's plain throughput; run 1's host load would make plain look slower, so the gap is if anything understated.
- Batching shares block-level decompression across queries: 2.3–2.8× more throughput at batch 8 (FS-A 24.7 → 58.1, FS-B 4.4 → 12.2 q/s), for 5–10 MiB more working memory.

**For offline use:** a 100K-query batch over a 1M-row history takes about 0.5–1 h (FS-A) or 2.3–6.5 h (FS-B) compressed, against minutes uncompressed. That is a reasonable overnight window for FS-A, and slow for FS-B. Faster decoders (table-driven or SIMD) are untested.

## 9. Correctness (mandatory; what exactly is verified)

| Check | Scope | Result |
| --- | --- | --- |
| Bitmap and class-mask reconstruction | Every segment of all 10 indexes (5 arms × 2 FS) at 1M rows, compared with bitmaps rebuilt from the input | 0 mismatched words |
| Byte-identical rebuilds | The 8 run-1 indexes rebuilt by run 2's builder | Identical SHA-256 |
| **Votes** (tie- and radius-inclusive neighbour counts) | Every completed query trial (all arms, heap and mmap, all caps, batch 1 and 8): 200 queries | **208 / 208 exact** against the M4-Q NumPy oracle |
| **Per-distance counts** (class-by-distance cells, 0 … cutoff) | Every uncapped repetition-0 trial | **54 / 54 exact** |
| Equality of the streamed index with `BitmapKnnIndex::histogram_kstop` | Randomized and duplicate-heavy Rust tests (tokens, both class orders, heap and mmap, multi-chunk, 1–2 classes, batches 2–64) | Pass |
| Merged `native_bench` default behaviour | Regenerated certified CIC 4K stage, 8 kNN methods, 6-configuration grid | All equal the certified oracle |

**Not verified:** ordered neighbour identities. No arm returns neighbour IDs; the contract is per-class counts. The verification establishes exact counts at every distance up to each cutoff, not an ID-level or ordered equivalence.

## 10. Limitations

- **Host:** one VM on a shared laptop. Throughput differs about 1.8× between runs, and only 200 queries per trial were used.
- **Paging cost:** the plain-mmap results reflect virtiofs and host page cache. Slow-storage behaviour is untested.
- **Classes:** one vote class. Multi-class votes (M4-Q2) are untested.
- **Decoder:** correctness-first; decode dominates compressed query time.
- **Capacity:** a model-based linear extrapolation; no 10M or larger runs.
- **Scope:** the CQF key map, Mantis-MST and the decoded-class cache are not implemented. This is a Mantis-inspired class-grouped RRR index, not complete Mantis.
- **Mantis-specific savings:** the IDs and class grouping contribute little here (0 bytes and 0.7–7.3%). The saving comes from RRR.

## 11. Recommendation

- **Adopt the streaming loader in every arm.** It is the largest single memory saving (−57 to −62% against the existing loader; about 79% of the total −73/−78% query-RSS reduction, with RRR adding −36/−38% over streamed plain bitmaps). *Correction (2026-11-28):* it is not free in query speed. On FS-A the streamed plain arm ran 1,684 q/s against Ck's 2,845 (1.6–1.7× slower, `evidence/m4m1_20261128/report/tables.md`); the comparison also changes the index code (`BitmapKnnIndex` → `mantis.rs` plain), so loader and layout are confounded, and FS-B is inconclusive under high variance. Construction memory was measured at 1M rows only; independence from input size is argued from the code, not measured.
- **For memory-bound offline analysis, use the class-grouped RRR index**: `rrr_classes`, or equivalently `mantis`, since abundance ordering adds nothing. It fits about 1.8× more history in a fixed RAM budget, exactly. Expect batch windows of hours for FS-B-sized feature sets, and prefer batched queries.
- **Next, in order:**
  1. Decoder speed: table-driven RRR block decode, which bounds the batch window.
  2. Model B on genuinely slow storage, to measure the refault cost hidden here.
  3. M4-Q2 multi-class votes.

  Don't implement CQF or MST for this workload: MST failed its gate, and CQF has nothing to compress with ≤ 514 keys.

## Reproduce

```sh
D=~/data/cesnet-tls22
docker run --rm -e CARGO_TARGET_DIR=$D/rust-target -v "$PWD":/repo:ro -v $D/rust-target:$D/rust-target \
  -w /repo/rust/flow_index rust:1.100.0-bookworm cargo build --release --locked --offline --bin mantis_bench
python3 -m experiments.cesnet_tls22_mantis_bench run $D/m4m1/NEW_RUN                       # build, verify, decode, capbuild, query
python3 -m experiments.cesnet_tls22_mantis_bench run $D/m4m1/NEW_RUN --resume --phases fair \
  --kinds plain_tokens plain_classes rrr_tokens rrr_classes mantis --fair-budget A=12m B=48m
experiments/cesnet-tls22/run_in_vm.sh experiments.cesnet_tls22_mantis_report $D/m4q/stage_1m $D/m4m1/NEW_REPORT \
  $D/m4m1/NEW_RUN
```

The inputs are M4-Q's staging: `$D/m4q/stage_1m/{A,B}/1000000_{reference,counts,knn_queries,oracle_eval}.npy`.
