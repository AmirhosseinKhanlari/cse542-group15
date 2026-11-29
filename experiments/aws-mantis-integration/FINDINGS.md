# AWS retrieval benchmark: choose Ck first for online queries; keep Mt for bounded memory and batches

**Decision.** Use **Ck** as the provisional selectable backend for an immutable historical reference queried online. It had the highest median throughput and lowest median batch latency in all four single-query cells, and was cheaper to construct. Keep **Mt (Plain/Tokens, heap)**: at batch 200 it was both faster and lower in worker peak memory in three of four cells, including both 110-feature cells. Keep **C** for callers that need the full histogram. These are service choices for a particular request contract, not a ranking of classifiers.

## What actually ran

Run `mantis-full-20261129T045124Z`, commit `d9971775a2adefcfdd2f93031ede57fcd530044e`, executable SHA-256 `7f8b0b96ea282dbfd40bc83506d22496bdcc01f7a7745296be03f7e23859ef30`. Native Linux/x86-64, `m7i-flex.large` in `us-east-2a`, 2 GiB service cap, swap disabled. The worker (CPU 1) and coordinator (CPU 0) were **SMT siblings on one physical Xeon Platinum 8488C core**, per the guest's `lscpu.txt`. One outstanding loopback request; one worker owns the entire reference. Each epoch starts fresh processes and builds the index before serving. Per feature set, k and batch size: one warm-up per arm, then three measured rotations in which each arm occupies each position once. No interleaved traffic from another arm; no page-cache flush.

Fold 0, 447,000 historical positions (duplicate values retained), 1,024 evaluation-prefix queries per feature set, 22 features for FS-A and 110 for FS-B. Features are categorical bins. The reference has one neutral class; labels do not enter distance. Query-valid feature mismatches count as distance. The radius is the full feature width and the kth distance includes **all** boundary ties. The oracle is independent of the Rust bitmap implementations. The two feature sets and two k values are different requests: do not pool them or choose the cheapest feature set from this table.

**Verification:** `collect` accepted `output/terminal.json` (`completed`) and all 589 entries in `SHA256SUMS` (manifest SHA-256 `b3041c0274c610bc9e902c830bc3b3ed4f4d855acc6724950430f842e55d4458`). It matched the launch pins, raw metrics and usage records, matrix, rotations and output agreement. **All 96 epochs passed** (72 measured + 24 warm-ups; 12/12 per cell). As a separate check, we reverified the two stage packages, enumerated the distances over the staged references again with `freeze.py::distance_cells`, and reproduced both archived oracles. For every epoch the reconstructed cells and votes matched the recorded output file hashes, including the zero suffix on the single-worker early-stop results. To reproduce the latter: cumulative-sum the oracle along distance; take the first cumulative count ≥ k for each query; save those counts as little-endian int64 `[1,Q,1]`; save the oracle as `[Q,1,F+1]`, zeroing levels above that cutoff for Ck/Mt. Compare SHA-256 of each `.npy` (including its header) with `verified.json`. No all-missing queries occurred here.

**Lifecycle and cost:** EC2 launch `04:52:58 UTC`, benchmark `04:53:46–05:01:04` on 2026-11-29, **438.105 s** benchmark wall (includes checkpoint work), **441.556 s** service runtime, final guest log in S3 at `05:01:09`. The evidence supports **normal guest shutdown**: service exit 0, final upload in the shutdown trap with `KEEP_ALIVE=0`, no later EC2 CPU samples beyond the 05:00 five-minute bucket, and the local watchdog saw no live instance *before* scheduled expiry at 08:55. The uploaded log ends at its own copy, so it does not contain the subsequent poweroff line. On review, EC2 returned no instance matching `i-0b7329c0182f07a51` (terminated record aged out), no volume matching its recorded root `vol-0cf8a60b395fa8de1`, and no volumes tagged with the run ID. The auto-delete schedule was absent. We did not terminate or launch anything during review.

Launch to final log was 491 s; exact billing stop time was not retained. At the configured ~$0.1041/h for instance, root disk and public IPv4, that interval costs **~$0.014**, or **~$0.164** with the budget model's $0.15 ancillary allowance. Timebox estimate was $0.570 (242 min), authorization $5. These are estimates, **not actual billed costs**; no run-attributed invoice or S3 retention charge was available in the evidence.

## Which arm wins each request?

Throughput is `1024 / coordinator query-loop seconds`, including preparation, loopback exchange, reduction and vote placement. It excludes build, connection setup, shutdown and output verification. Comparisons below are ratios of the three-run medians. “Wins” counts Mt > Ck in matched **repetitions**, whose execution positions differ. Pareto means higher throughput and lower **worker lifetime peak RSS** within the same cell. Using worker-ready RSS gives the same frontier. Including build time would add a third objective and change the decision.

| FS | k | Batch | Q/s C / Ck / Mt | Mt vs Ck Q/s | Mt vs Ck p50 latency | Mt / C Q/s | Mt wins vs Ck | Throughput–memory frontier |
|---|---:|---:|---|---:|---:|---:|---:|---|
| A | 1 | 1 | 1,377 / **5,113** / 4,576 | −10.5% | +12.3% | 3.32× | 0/3 | Ck, Mt |
| A | 1 | 200 | 1,529 / **9,226** / 8,633 | −6.4% | +7.6% | 5.65× | 1/3 | Ck, Mt |
| A | 10 | 1 | 1,371 / **4,522** / 4,356 | −3.7% | +4.7% | 3.18× | 0/3 | Ck, Mt |
| A | 10 | 200 | 1,522 / 6,736 / **7,470** | +10.9% | −10.8% | 4.91× | 2/3 | Mt |
| B | 1 | 1 | 229 / **866** / 850 | −1.8% | +1.3% | 3.72× | 0/3 | Ck, Mt |
| B | 1 | 200 | 239 / 953 / **1,094** | +14.8% | −13.6% | 4.57× | 3/3 | Mt |
| B | 10 | 1 | 228 / **789** / 752 | −4.7% | +4.8% | 3.30× | 1/3 | Ck, Mt |
| B | 10 | 200 | 239 / 880 / **965** | +9.7% | −8.8% | 4.04× | 2/3 | Mt |

C is dominated by Mt for the **tested retrieval request** in all eight cells. It is the only one of these arms that returns an exact full histogram everywhere; it cannot be replaced by treating Ck/Mt's zeros beyond cutoff as counts.

### Raw position variation and measured medians

Q/s triples are all three observations, ordered by **execution slot 1 / 2 / 3**, not by magnitude. Other columns are medians across the three measured epochs. Latencies are within-epoch batch p50/p95/p99 in milliseconds. At batch 200 each epoch has five batches of 200 and one of 24: the “p99” interpolates just six observations; it is not the p99 of 1,024 individual queries. CPU percentages are worker/coordinator lifetime averages (GNU time, rounded); zero does not mean no work. Traffic is application request/response bytes **per 1,024 queries**, not network-layer bytes.

| FS/k/batch | Arm | Q/s by slot | Batch p50 / p95 / p99 ms | Worker peak / ready MiB | Build / open ms | CPU % W / Coo | Request / response B |
|---|---|---|---|---|---|---|---|
| A/1/1 | C | 1366 / 1377 / 1378 | .723 / .766 / .801 | 22.0 / 21.9 | 21.3 / — | 88 / 10 | 219136 / 277477 |
| | Ck | 5113 / 5062 / 5146 | .189 / .242 / .266 | 21.9 / 21.9 | 21.3 / — | 68 / 36 | 219136 / 191327 |
| | Mt | 4800 / 4015 / 4576 | .212 / .264 / .294 | 16.3 / 9.1 | 37.0 / 2.6 | 70 / 34 | 219136 / 191622 |
| A/1/200 | C | 1542 / 1390 / 1529 | 130.533 / 131.431 / 131.565 | 22.1 / 22.0 | 21.6 / — | 93 / 5 | 23680 / 94276 |
| | Ck | 8326 / 9404 / 9226 | 21.181 / 22.958 / 23.217 | 22.0 / 21.9 | 21.3 / — | 80 / 25 | 23680 / 8292 |
| | Mt | 8633 / 8834 / 7764 | 22.789 / 24.117 / 24.363 | 16.3 / 9.1 | 35.6 / 2.3 | 83 / 23 | 23680 / 8292 |
| A/10/1 | C | 1371 / 1389 / 1319 | .726 / .767 / .789 | 22.0 / 22.0 | 21.3 / — | 88 / 10 | 219136 / 278501 |
| | Ck | 4410 / 4522 / 4818 | .215 / .277 / .298 | 22.0 / 21.9 | 21.3 / — | 70 / 32 | 219136 / 195736 |
| | Mt | 4029 / 4356 / 4456 | .225 / .288 / .315 | 16.3 / 9.2 | 36.1 / 2.4 | 71 / 32 | 219136 / 195782 |
| A/10/200 | C | 1515 / 1522 / 1522 | 131.234 / 132.241 / 132.454 | 22.0 / 22.0 | 21.4 / — | 93 / 5 | 23680 / 94282 |
| | Ck | 7420 / 6736 / 5841 | 29.545 / 30.082 / 30.121 | 22.0 / 21.9 | 21.5 / — | 83 / 20 | 23680 / 11518 |
| | Mt | 7838 / 7470 / 6724 | 26.353 / 28.182 / 28.371 | 16.3 / 9.2 | 38.6 / 2.4 | 84 / 21 | 23680 / 11518 |
| B/1/1 | C | 229 / 233 / 220 | 4.348 / 4.706 / 4.854 | 96.5 / 33.1 | 117.3 / — | 97 / 2 | 309248 / 615771 |
| | Ck | 857 / 877 / 866 | 1.064 / 1.923 / 2.224 | 96.5 / 33.1 | 115.8 / — | 92 / 7 | 309248 / 193961 |
| | Mt | 850 / 794 / 862 | 1.078 / 1.970 / 2.313 | 45.1 / 29.9 | 162.7 / 12.3 | 93 / 7 | 309248 / 193958 |
| B/1/200 | C | 239 / 218 / 243 | 833.645 / 842.962 / 843.302 | 96.4 / 33.1 | 116.4 / — | 98 / 0 | 113792 / 429522 |
| | Ck | 1003 / 942 / 953 | 203.704 / 226.202 / 229.753 | 96.4 / 33.1 | 116.8 / — | 96 / 3 | 113792 / 8305 |
| | Mt | 965 / 1233 / 1094 | 175.990 / 200.573 / 204.169 | 45.0 / 29.9 | 160.0 / 12.3 | 96 / 4 | 113792 / 8304 |
| B/10/1 | C | 228 / 234 / 226 | 4.355 / 4.703 / 4.844 | 96.4 / 33.0 | 116.0 / — | 97 / 2 | 309248 / 616795 |
| | Ck | 715 / 789 / 789 | 1.184 / 2.135 / 2.404 | 96.5 / 33.1 | 116.4 / — | 93 / 7 | 309248 / 208749 |
| | Mt | 786 / 737 / 752 | 1.241 / 2.237 / 2.464 | 45.1 / 29.9 | 161.3 / 12.3 | 93 / 7 | 309248 / 208786 |
| B/10/200 | C | 238 / 241 / 239 | 832.499 / 847.707 / 848.080 | 96.4 / 33.1 | 116.9 / — | 99 / 0 | 113792 / 429528 |
| | Ck | 842 / 880 / 895 | 223.184 / 233.626 / 234.050 | 96.5 / 33.1 | 114.9 / — | 96 / 3 | 113792 / 21896 |
| | Mt | 1037 / 965 / 774 | 203.581 / 221.034 / 223.646 | 45.0 / 29.9 | 161.4 / 12.0 | 96 / 3 | 113792 / 21896 |

The B/1/200 result is the strongest evidence for retaining Mt: it won each repetition, though each backend's three-observation range overlaps the other's. At B/10/200 Mt's paired Q/s ratios were **1.146, 1.158, 0.880**; the median win is not a guarantee. A/10/200 declined from first to last slot for *both* early-stop arms, but B/1/200 peaked in Mt's middle slot. There is no consistent “last is fastest” rule. Rotation balances position; it does not replicate a backend within a fixed position or remove interactions with time/predecessor.

## Why this pattern is plausible

**Early stopping is the largest demonstrated gain.** In `rust/flow_index/src/bitmap_knn.rs`, C accumulates a bit-sliced match count for each reference word block, then extracts every valid distance. Ck retains the planes for one query and scans them distance-first, stopping only after counting the full level that satisfies k. Let `W=ceil(N/64)`, `V` be valid query features, `P=ceil(log2(F+1))`, and `L` the number of distance levels examined. Both must process postings over all `W` words, with up to `V` posting additions per word. The extraction work per query scales roughly as `W × L × (P + classes)`; C evaluates `V+1` levels. Early stop saves distance extraction, **not** the initial pass over the reference. No row-candidate list becomes magically small.

Direct measurements from the pinned NumPy oracles (all 1,024 queries valid on all features):

| FS/k | Mean levels visited vs full | Cutoff distance p50 / p95 / max | Queries reaching k at distance zero | Tie-inclusive population p50 / max |
|---|---:|---:|---:|---:|
| A/1 | 1.50 / 23 | 0 / 2 / 3 | 61.1% | 7 / 2,261 |
| A/10 | 2.13 / 23 | 1 / 3 / 4 | 30.5% | 41 / 2,261 |
| B/1 | 9.91 / 111 | 6 / 27 / 39 | 14.6% | 1 / 979 |
| B/10 | 13.58 / 111 | 11 / 33 / 43 | 7.3% | 14 / 979 |

Here a level count is the index of the first cumulative oracle bin ≥ k, plus one. More dimensions mean more posting reads (110 vs 22), more counter planes (7 vs 5), and on these queries more distance scans before settlement. Ck/Mt need only 6.5–12.2% of full levels **on average**, but still build all match planes; Ck's observed Q/s gain over C is 3.30–6.03×, not the inverse level fraction. The output savings are real too: at B/1/200 the same 113,792 request bytes generate ~430 KB of responses for C vs ~8.3 KB for either early-stop arm. The protocol includes text telemetry, so a few bytes can differ even when HST1 cells agree.

**These are two plain bitmap layouts, not a test of compressed color classes.** `BitmapKnnIndex` stores contiguous `u64` postings per present token, a token→posting map and class masks. `distributed/service.rs::build_mantis` explicitly selects `Layout::Plain` and `Grouping::Tokens`; Mt streams a two-pass builder, emits a file organized by (row chunk, posting), then opens on heap. There is neither RRR decode nor merging of equal postings in this arm. `CHUNK_ROWS=64,512` pads seven chunks to 451,584 positions. Counting nonempty `(feature,bin)` masks directly on the staged reference, A has 102 postings but 98 distinct bit strings; B has 487 but 458 distinct. Perfect whole-posting deduplication alone would eliminate only **3.9% / 6.0% of postings**, before metadata. Median posting density is ~10% in both; 10th–90th percentiles are ~7–54% (A), ~6–76% (B). There is some potential for entropy coding, but those counts do not predict RRR decode speed.

**Peak savings are a build-path result, not evidence of a smaller Mt index.**

| FS | C/Ck logical owned bytes | Mt serialized file bytes | Typical peak saved vs Ck | Ready-idle saved vs Ck |
|---|---:|---:|---:|---:|
| A | 5,756,260 | 5,814,920 | ~5.7 MiB (26%) | ~12.8 MiB (58%) |
| B | 27,272,372 | 27,549,712 | ~51.4 MiB (53%) | ~3.2 MiB (10%) |

`load_shard` verifies and decodes an ordinary whole matrix for C/Ck; `npy.rs` copies bytes during parse/conversion. Mt hashes the reference as a stream, writes labels to a scratch file, scatters one chunk at a time, writes the index and reads it back. That removes the need for full-reference materialization on its build path. File size includes padding/header; the conventional byte count excludes allocator capacity. Mt is about **1% larger on these reported size measures**, not half the size. Allocation lifetime and allocator retention are plausible explanations for the asymmetric idle savings; RSS alone cannot identify live allocations. A's ready savings can exceed its peak savings because the peaks occur at different times. CPU spent building and file I/O are the price: Mt's measured construction excluding open is ~1.67–1.80× Ck's on A and ~1.37–1.41× on B, plus ~2.3–2.6 / 12.0–12.3 ms to open. Conventional open is **not applicable**. Full launch-to-port medians including checks, decode and readiness polling were ~0.10–0.11 s on A, ~0.38–0.39 s on B; don't infer a startup SLA from just the build timer.

**Batching changes both the protocol and kernel.** Both arms amortize the coordinator's per-batch slicing, framing, scoped worker-link thread, HST1 decode and reduction over more queries. A/1/batch-1 worker compute is only ~62% of coordinator loop wall for Ck/Mt, vs ~98% at batch 200; B/1 is ~92% vs ~99.7%. These are time ratios, not a measurement of network latency. Mt also exploits up to **eight queries per inner tile** inside 32-query service blocks. `mantis.rs::histogram_kstop_batched` iterates chunks before queries, allowing nearby posting segments to be reused across queries; Ck builds one query's planes at a time in posting-major storage. With one query, there is no cross-query reuse. Mt still prepares multiplicities, union/slot bookkeeping and per-query vectors, and retains up to eight plane buffers. For Plain/Tokens, multiplicity is one for each selected feature token and the union is not needed to decompress anything. These are identifiable sources of extra work. Their cycle cost, actual cache misses, prefetch effects, and why A/1/200 crosses over differently from B/1/200 **were not profiled**. The sign reversal with batch/width rules out a blanket “Mantis is slower” conclusion. It does not isolate a fundamental data-structure effect from tile size, build strategy or kernel implementation.

## Independent code and methodology review

| Priority | Finding and consequence |
|---|---|
| High: transfer to the target system | A single familiarity-fold prefix, static reference, neutral-label counts and one closed-loop client. There is no redesigned TRAIN/STREAM manifest, label-release sequence, classifier, PSI or retraining running here. This prevents a pipeline-level winner, quality, capacity or production tail claim; it does not invalidate these cells. |
| High: memory budgeting | GNU time gives lifetime per-process peaks (including construction); `epoch.py` samples worker RSS once at port-ready **before** queries. Neither is time-resolved serving memory. Coordinator peak medians are ~12.8–12.9 MiB; do not sum process maxima. `bench.py` reads one service-wide cgroup peak (143,826,944 B, 137.2 MiB, including Python/children and charged cache), not a per-arm cgroup peak. The unit's exit-log summary says 1.7M, inconsistent even with worker RSS; do not use that footer for capacity planning. These limitations invalidate claims of a 51 MiB larger continuously resident classifier from B's build peak. |
| Medium: replication and tails | Three rotations on one flex instance, same prefix, hot/shared OS cache, sequential cells, SMT siblings. Repetitions are not independent hosts; cache, frequency, scheduling and order can move medians. Tiny instantaneous runs plus six batch samples at size 200 make percentile estimates descriptive only. No open-loop queue, multi-worker link, cross-AZ traffic or test of a fixed latency SLO. |
| Medium: apples-to-apples scope | Same binary, CPU placement, package, oracle, cap, query order, HST1 contract and coordinator for all arms. Ck vs Mt matches required distance levels, **not** inner tiling/layout/loader. C deliberately produces extra exact cells. A speedup vs C cannot be credited to color reuse; a speedup vs Ck cannot be credited uniquely to chunk locality. |
| Medium: timing boundaries | Worker build begins *after* different reference verification/decoding paths. Mt “open” is opening a just-written local file, not a cold deployment. GNU CPU% spans setup, ready/wait, query and teardown; short-lived coordinator CPU is quantized. Query-loop Q/s excludes publication and startup; wire counts exclude TCP/IP, ACKs, handshake, disk and S3. None of these metrics alone is an end-to-end pipeline cost. |
| Lower: independent audit and reproducibility | Frozen inputs, deterministic order, pinned binary and per-epoch metrics/logs are strong controls. `epoch.py` checks actual arrays before hashing, then discards temporary arrays. `compare.py` checks recorded output hashes/metrics rather than decoding the deleted arrays. Reconstructing the expected hashes closes that gap for this run. Hashes check integrity against the ledger/manifest, not an independent signature. The AMI, CPU topology and mode matter to reproduction; rerunning the workload is not required to review it. |

## Pipeline handoff and remaining experiments, in order

1. **Integrate the contract before tuning another kernel.** Start with Ck for an online d1 request; keep `Mt` selectable for offline/wide batches or if a measured memory cap rules out Ck. Pass immutable binned history and queries, a neutral historical label, schema/bin counts and content hashes; pin the reference version across a batch. Request `(1,F)` for uncensored nearest distance or `(k,F)` for top-k. Read d1 from the first occupied cell; preserve ties and empty results. Never treat a truncated suffix as a reusable full histogram. Keep APP, ground truth, holdout status and delayed labels out of retrieval features. Emit backend/binary/package IDs, query trace digest, phase and admission failures via the adapter. Leave retrieval off in baseline pipeline arms.
2. **Measure retrieval off / Ck / Mt in manifest-bound replay**, holding ingestion and frozen RF fixed first (M1); then use the shared coordinator/label store (M2), PSI (M3) and update/gate (M4) with identical label-release timing. Pre-register oracle query IDs and require trace agreement on each swap. Measure request frequency, real batch distribution, queueing, pipeline throughput, tail latency, accuracy/change decisions and peak memory during rebuild *and* concurrent inference/retraining. Do not infer classification benefit from retrieval speed.
3. **Find the actual memory frontier.** Mt is justified even with a singleton penalty if Ck exceeds the joint service cap or Mt's measured latency still meets the SLO. The saved ~3 MiB ready-idle on B or ~13 MiB on A *might* accommodate extra model state; the ~51 MiB B lifetime difference might instead permit a build alongside a resident model. Neither certifies an extra tree or a larger history. Sweep real row counts under cgroup limits, account separately for anon/file/cache, page faults, build/open, query scratch and classifier/update overlap, and test index reuse. Compare equally streamed loaders and heap/mmap before attributing headroom to storage.
4. **Keep two missing controls:** (a) packed brute force on the same binned rows and queries, same tie-inclusive outputs, SIMD/build flags, transport and budget; distinguish a packed scan's compute from extra histogram/codec work; (b) Plain/Tokens vs RRR/Tokens vs RRR with exact color classes under the same cold/warm heap/mmap and memory caps. Measure bytes **and** decode CPU, build peak and verified sustained Q/s. Plain-vs-RRR isolates encoding; RRR/Tokens-vs-grouped isolates reuse. Neither ranking follows from this AWS run.
5. Profile only if replay identifies a bottleneck. Then repeat on independent placements with larger query samples; separate kernel from wire time and measure cycles, instructions, cache misses and bandwidth. Compare tile sizes and profile Plain/Tokens bookkeeping before changing it. For now, prioritize the end-to-end pipeline over optimizing isolated retrieval.

**Evidence and reproduction:** `s3://cse542-g15/results/rust_aws/mantis-single/mantis-full-20261129T045124Z/output/`. `terminal.json`, `SHA256SUMS`, `run.json`, `host/`, and `epochs/{A,B}/k*-b*/{C,Ck,Mt}/{warmup,measured}-*/` are the primary records. `comparison.json` and `comparison.md` are generated locally by [collection](IMPLEMENTATION-PLAN.md#review-the-completed-full-run); consult them for unrounded values. The [package pins and independent verification](VERIFICATION.md) and [worker contract](ARCHITECTURE.md) describe the inputs and outputs. No new experiment is required or authorized by these recommendations.
