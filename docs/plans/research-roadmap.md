# Research roadmap and evidence status (master, 2026-11-28)

**Status: authoritative entry point.**
- **Supersedes** the priority ordering in [scalable-adaptive-replay.md](scalable-adaptive-replay.md), which remains the detailed roadmap for track B, and in [next-steps.md](next-steps.md), which is historical.
- **Numbers live in the linked results files.** This page states decisions, status and priorities.
- **Related plans:**
  - Git integration: [upstream-integration-plan.md](upstream-integration-plan.md).
  - Workstreams and implementation prompts: [workstreams.md](workstreams.md).

**Goal:** one coherent, reproducible systems contribution, plus clearly separated complementary and exploratory work. We are **not** adding algorithms.

## 1. Research organization

| Track | Role | Scope |
| --- | --- | --- |
| **A. Memory-efficient exact historical categorical kNN retrieval** | **Primary systems contribution** | Exact bitmap retrieval over binned flow features with k-aware early termination (M4-Q); streaming bounded-memory build and load, and an RRR-63, class-grouped compressed index usable from heap or mmap (M4-M1); exact per-application maxima over a full training history (Android). Offline batch only |
| **B. Adaptive retraining** | Complementary, separate track | Distributed PSI; adaptive milestones (bounded replay); selective updating with the validation gate. Detailed in [scalable-adaptive-replay.md](scalable-adaptive-replay.md); its RQ1–RQ3 are track-B questions |
| **C. Application-level historical similarity (Android)** | Exploratory application of A | An optional, offline auxiliary score added to the **unchanged** RF through the existing pilot combiner. The original 10K pilot and recording-session analysis are complete. The [package-held-out external check](../../experiments/android-historical-similarity/EXTERNAL-CHECK-PROTOCOL.md) is deferred. |
| **D. AWS distributed execution and benchmark infrastructure** | Supporting infrastructure, teammate-owned | EC2 PSI and retrieval harnesses, result collection, build and measurement hygiene |

**Why this organization:**
- **A has the strongest reproducible evidence:**
  - every arm is verified exact against an oracle;
  - memory is measured per phase;
  - its remaining questions are measurable systems questions.
- **B is valuable but answers different questions.** Its main open items are correctness gates (alarm path, cooldown, recalibration) and a selective-updating comparison that is expected to stay frozen. It shares no code path with retrieval: the adaptive loop imports no retrieval code.
- **C is A's application study:** it shows that exact per-app retrieval over a whole training history is cheap (~2% of RF memory). Its predictive value is not established.
- **D supports A and B, and is owned by a teammate.**

**Alternatives considered:**
1. *B as the main line* (the earlier recommendation). Rejected as the primary framing: B's next steps would deliver a correctness gate, and a comparison likely to come out "stays frozen". Track A now has the exact retrieval and fixed-budget comparison evidence; its remaining gaps are larger-history scaling and realistic slow-storage behavior, not another representation comparison.
2. *Merging A and B under "retrieval for adaptive classification".* Rejected: the adaptive loop uses no retrieval, and the novelty signals tried for retraining were negative.
3. *Expanding C into a classifier.* Rejected: the effects are small and session-confounded.

**If we don't organize this way:** reports would mix exact systems results with exploratory ML, and the primary claim would rest on the weakest evidence.

## 2. Decisions (2026-11-28)

| Decision | Why it is necessary | Evidence | Alternatives considered | If not done |
| --- | --- | --- | --- | --- |
| A is the primary contribution; do not claim a Mantis port | It is the only track with complete, oracle-verified memory evidence | M4-Q 1,685 + 20 exact trials; M4-M1 208/208 votes, 54/54 cells, 10/10 decode round trips | "Mantis-inspired" as a headline; implementing CQF or MST | Overclaiming; reviewers find CQF and MST missing |
| State A's memory claims with their attribution | ~79% of the −73/−78% query-RSS reduction comes from **streaming**, not compression; RRR adds −36/−38% over streamed plain bitmaps | [M4-M1-RESULTS.md](../../experiments/cesnet-tls22/M4-M1-RESULTS.md) | Quoting −73/−78% as a compression result | An overstated compression benefit |
| Report color-class deduplication as a **negative result** | M1–M3 gate failed (459 vs 448; 24 of 28 merges are padding); no query speedup (D/C 0.975–1.025); ≤7% on top of RRR; abundance ordering 0 bytes | M1–M3, M4-Q, M4-M1 results | Listing it as a benefit | A false claim |
| E-A1: complete the **fixed-budget representation head-to-head**; retain RRR as a memory option, not the default fastest arm | All three arms used bounded streaming and the same staged 1M references, queries and oracle. RRR is the smallest persisted index, but is substantially slower. It enables exact heap queries at budgets where packed/plain heap OOM, while mmap bitmap is faster where paging is allowed | [E-A1 results](../../experiments/cesnet-tls22/E-A1-RESULTS.md): 96/96 completed query trials exact, 10/10 cell checks exact; 24 OOM outcomes preserved; FS-A/FS-B, batch 8, 3 repetitions | Treating smaller RRR files as a universal performance win; adding a new packed mmap loader | The decision must remain scoped to the measured 1M-row ARM64 workload and the tested budgets; max-row capacity, 10M scaling and slow-storage behavior remain open |
| RRR optimization only after profiling, with the on-disk format frozen | "Decode dominates" is inferred, not measured. Optimization is not needed for the memory claim | Radius-independent compressed throughput; no profile exists | Rewriting the decoder now | Unmeasured engineering effort |
| B stays separate, as track B | No shared code; different questions | Adaptive modules import no retrieval code | Similarity-guided retraining | Conflated claims. Similarity-guided retraining is **not** justified: feature-overlap and capture-novelty signals were negative |
| C: retain the original pilot and RF; defer the external evaluation | The pilot alone cannot establish a reproducible gain on new packages | Pilot: global ΔPR-AUC +0.0115 [0.0046, 0.0182]; lift Δlog-loss −0.0038 [−0.0076, −0.0006], capped only | Full OOF over the same apps; pooling the detector-calibration group; new classifiers or TAGE | No external replication |
| C session control: label-free 120-min window | No session identifiers exist. Same-date windows collapse onto the date ≈ label confound | [Protocol §1](../../experiments/android-historical-similarity/EXTERNAL-CHECK-PROTOCOL.md) | Family or stream exclusion (needs query labels); same-date exclusion | The pilot's gains stay uninterpretable |
| C reference rule cap = min(d_a, C) | The reference must contain exactly the RF's training apps; the pilot rule left 33–46 small benign apps with zero rows | Pilot fold arrays | Keep the pilot rule (passes the ID check only) | Requirement 4 is violated in substance |
| Canonical integration on `upstream/main` through a fast-forward sync and stacked merge-commit PRs | `upstream/main` lacks all evidence, including this roadmap | [Integration plan](upstream-integration-plan.md) | Squash or rebase merges; targeting origin | Orphaned SHAs, unreviewable 424-file PRs, or a policy change |

## 3. Evidence status

### 3.1 Demonstrated systems results (track A; offline, exact unless stated)

| Result | Headline | Limits | Source |
| --- | --- | --- | --- |
| Exact bitmap kNN with k-stop (M4-Q) | CESNET 100K/1M; 1,685 + 20 trials exact; Ck beats packed B at every point tested | Counts only (one vote class); neighbour IDs not returned; k-stop gains only in the uncompressed path | [M4-Q-RESULTS.md](../../experiments/cesnet-tls22/M4-Q-RESULTS.md) |
| Streaming build and load (M4-M1) | Build VmHWM 4–18 MiB at 1M rows vs 36 / 167 MiB for the whole-matrix loader | Measured at 1M only; streamed plain is 1.6–1.7× slower than Ck on FS-A | [M4-M1-RESULTS.md](../../experiments/cesnet-tls22/M4-M1-RESULTS.md) |
| RRR-63 class-grouped index (M4-M1) | Index payload −41–45% vs streamed plain bitmaps (−39% to −55% vs 4-bit packed rows); query VmHWM 9.8 / 37.3 MiB vs 15.4 / 63.9 (plain streamed) vs 36.1 / 167.0 (Ck loader); resident under 12 / 48 MiB budgets where plain heap OOMs | 60–140× slower; plain mmap survives the same budgets by refaulting and is faster on page cache; slow storage untested; 1.8× capacity is a linear extrapolation vs plain bitmaps (10M not run) | same |
| **Fair fixed-memory comparison (E-A1)** | 1M FS-A/FS-B, 1,500 queries, batch 8; streamed packed / plain bitmap / class-grouped RRR; 96/96 completed query trials and 10/10 distance-cell checks exact. RRR files: 7.40 / 34.41 MB vs packed 17.00 / 57.00 MB. Uncapped heap q/s: FS-A 33 / 369 / 1,466 (RRR / packed / bitmap); FS-B 11.9 / 276 / 407.8. RRR heap completed exact queries at FS-A 16 MiB and FS-B 48 MiB where packed heap OOMed | 24/120 query attempts were OOM-killed at the tested limits; RRR is much slower and does not win end-to-end. mmap bitmap is the fastest feasible arm at FS-A 12/16/24 MiB and FS-B 48/80 MiB; packed heap wins at FS-B 64 MiB. One ARM64 Colima VM; process VmHWM can exceed cgroup caps on mmap trials; local virtiofs is not slow storage; only 1M rows | [E-A1 results](../../experiments/cesnet-tls22/E-A1-RESULTS.md) |
| Color-class grouping | Implemented and exact | **Negative:** ≤7% size effect, mostly padding; no uncompressed speedup | M1–M3, M4-Q, M4-M1 |
| Android exact per-app retrieval | 485,936 flows: 20.19 MB plain index, 24.5 MiB RSS, 1,974 q/s; compressed maxima identical; RRR 47–62% smaller, 60–80× slower | Local Mac only; RRR saves little RSS at this size | [Android RESULTS.md](../../experiments/android-historical-similarity/RESULTS.md) |
| EC2 retrieval (track D) | Single host 18/18; distributed Rust 874/874 exact; 3.6–4.3× on 4 hosts at 960K | Above 30K the data are replicated copies; no-popcnt build; VmHWM measures input decode | [aws-retrieval.md](../developer/aws-retrieval.md), [aws-rust.md](../developer/aws-rust.md) |

### 3.2 Existing adaptive-retraining results (track B)

| Result | Status | Source |
| --- | --- | --- |
| Distributed PSI on EC2 | 52/52 exact; 4 workers 3.4–3.9× faster than 1; cold-read 5.6× faster than sequential; warm not beaten (0.96× at x8). PSI component only | [aws-spark.md](../developer/aws-spark.md) |
| Bounded (disk-backed) replay | 130-batch scheduled-gate stream byte-identical to in-memory; adaptive peak RSS **3,551 vs 3,242 MiB** (no saving) | [bounded-replay.md](../developer/bounded-replay.md) |
| Evidence precheck | 6 → 2 fits, −56.8% wall time, identical decisions and probabilities (one run) | [validation-gate.md](../developer/validation-gate.md) |
| Validation gate | Opt-in; placeholder criteria; 2 validation adware packages before Selfmite, 4 after | same |
| Retraining experiments (E2) | Stage 0 +1.3 points Selfmite recall; Part A and Part C: no meaningful improvement (**negative results, kept**) | [experiment results](../experiment-results/) |
| Capture novelty; HMM; capture-AUC audit | No-go; no temporal-order advantage; 0.980 AUC is not generalization (**negative, kept**) | [index](../index.md#results) |

### 3.3 Exploratory Android ML results (track C)

- **Global similarity:** ΔPR-AUC **+0.0115 [0.0046, 0.0182]** vs recalibration only.
- **Lift:** Δlog-loss **−0.0038 [−0.0076, −0.0006]** with capping, not significant uncapped. Lift's ΔPR-AUC is not significant.
- **Permutation:** p = 0.010.
- **Threshold-lowering comparison:** degenerate.
- **Recalibration alone:** −0.22 log-loss.
- **Data limits:** 32 adware apps in 9 families.
- **Session overlap (new finding):** **28 of 32 held-out adware apps share a recording day with a same-family reference app** (median 1.44 h).

All exploratory. Source: [RESULTS.md](../../experiments/android-historical-similarity/RESULTS.md), [protocol §1](../../experiments/android-historical-similarity/EXTERNAL-CHECK-PROTOCOL.md).

### 3.4 Unverified hypotheses

| Hypothesis | Track | Test |
| --- | --- | --- |
| RRR supports a larger maximum history than packed at fixed RAM beyond the tested 1M-row references | A | N-scaling/capacity sweep (not part of E-A1; needs approval) |
| Compressed query time is dominated by RRR block decode; batch amortization or a format-preserving decoder closes much of the gap | A | E-A2 |
| Streaming build memory is independent of N; the capacity gain holds at 10M | A | E-A1 extension (needs approval) |
| Similarity gives a modest, reproducible improvement on new apps of known families | C | External check (proposed future work) |
| The similarity signal reflects behaviour rather than recording session | C | Partially, via the W = 120 masked arm; **not separable** with this dataset |
| The disk runner preserves alarm, cooldown and recalibration semantics | B | E-B1 |
| Selective updating meets a predeclared non-inferiority budget | B | E-B2 (likely "stays frozen") |
| EC2 results hold with a popcnt build and on larger real references | D | Teammate scope |

### 3.5 Future engineering work

Prioritized experiments, in order:

| # | Experiment | Track | Needs approval | Why now |
| --- | --- | --- | --- | --- |
| 0 | Git consolidation on `upstream/main` (sync, PR 0, PR 1, PR 2, docs PR) | — | **Yes, each step** | Reproducibility: the canonical main holds none of the evidence |
| 1 | **C:** [session-overlap report](../../experiments/android-historical-similarity/evidence/freeze_20261128/session_overlap.md) complete. Freeze and external check deferred | C | New approval to revisit | Original pilot parameters and results retained |
| Done | **E-A1:** completed the fair 1M FS-A/FS-B comparison of streamed 4-bit packed rows, plain bitmaps, and class-grouped RRR (batch 8; heap plus existing mmap modes where supported). Results and claim limits: [E-A1 results](../../experiments/cesnet-tls22/E-A1-RESULTS.md). RRR is the smallest file but not the fastest; 96/96 completed query trials and 10/10 cell checks are exact, with 24 OOMs preserved. | A | Complete | The core fixed-budget comparison is now measured; max-row capacity beyond 1M remains open |
| 2 | **E-A2:** measurement-only profiling. `appmax --batch {8,64,256,1000}` (H-B3a) and a predicted-decode-share model (H-B1a). Decoder work only if the decode share is ≥ 80% | A | Yes | Replaces an inferred bottleneck with a measured one |
| 3 | **E-B1:** item 3 core. Alarm path, cooldown, recalibration and chunked label reads in the disk runner, with per-batch equivalence vs the in-memory runner. The memory claim excludes the RF fit | B | Per roadmap | Mandatory MVP correctness gate |
| 4 | **E-B2:** one selective-updating comparison with preregistered margins | B | **Yes (margins)** | Cost accounting; RQ3 |
| 5 | Teammate scope: S3 audit, build-flag ablation, memory attribution, real 60K reference (after a team decision on mixed roles) | D | Teammate / team | Hygiene for existing EC2 claims |

**Not planned:**
- CQF, MST (CESNET gate failed; CIC prototype "do not adopt"), LSH (investigated separately), Spark redesign;
- distributed RRR;
- new index representations;
- a full OOF over the same 579 apps;
- new classifiers, combiners or TAGE;
- similarity-guided retraining;
- v3 replay as an ML test set;
- merging `rust/exact_diagnostic` (`97dd194`) into the roadmap.

## 4. Claims to avoid

| Track | Do not claim |
| --- | --- |
| A | a Mantis port or complete Mantis; color classes as a benefit; compression as the main source of the RSS reduction; that streaming costs nothing in query speed; that k-stop speeds up compressed queries; verified identical neighbours; max capacity beyond 1M measured; RRR is the fastest end-to-end representation; process RSS is below a cgroup cap in mmap trials; faster under memory pressure; 41–45% smaller than compact rows |
| B | out-of-core adaptive replay; lower end-to-end memory; distributed drift detection beyond PSI; distributed inference; that the gate accepts beneficial updates; quality-preserving selective updating without margins |
| C | improved detection in general or on unseen families; confirmation; robustness to the cap or session; real-time use |
| D | independent-data scaling above 30K; ISA-neutral ratios; VmHWM as index memory |
