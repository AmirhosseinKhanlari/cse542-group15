# Project history and research evolution

This timeline reconstructs the project from the current committed record. It distinguishes the original adaptive-classification motivation from the evidence that later motivated a retrieval-centred systems contribution.

## 1. Adaptive classification as the initial frame

The original project studied network traffic classification with a binary Random Forest, PSI drift monitoring, replay, and selective updates. The early architecture asked whether memory-bounded replay and distributed monitoring could preserve existing model and detector semantics while controlling update cost. See the [historical project roadmap](../project-roadmap.md) and the [track-B adaptive roadmap](../plans/scalable-adaptive-replay.md).

The baseline and retraining investigations exposed limits to a simple “more labels fixes drift” story:

- Stage 0 measured modest Selfmite recall improvement under full retraining, but labels included captures from the same recording source.
- E2 Part A found that weighting or adding Selfmite captures did not produce the preregistered five-point recall change at matched FPR; effects were small relative to seed noise.
- E2 Part C found no benign2017 FPR gain at matched known-family recall. Fixed-threshold FPR decreases traded away recall and could worsen other benign sets.
- Novelty features and the capture-AUC audit did not establish generalization to unseen families. A high capture-level AUC was confounded by source/date structure.

The appropriate outcome was to retain negative results and make the validation gate conservative, not to claim that adaptive retraining reliably improves detection.

## 2. Systems work: exact retrieval and resource accounting

The retrieval work began with exact categorical neighbour scoring and several representations. M4-Q compared the packed-histogram baseline to ordinary bitmaps, a color-class bitmap, and k-aware early termination on two feature sets and real CESNET-TLS22 rows. The benchmark established workload dependence: ordinary bitmaps are strong for tight radii, but broad-radius extraction can lose on the 111-feature workload; k-stop changes that behavior. Color grouping did not deliver a measurable query-speed gain in this implementation.

M1–M3 tested whether token/color classes had enough redundancy to justify a Mantis-inspired design. The gate was negative for the primary 111-feature storage case: color classes missed the packed-size threshold, and most apparent merges were padding artifacts. This ruled out presenting color grouping alone as the core result.

M4-M audited the Mantis components and implementation gaps. M4-M1 then implemented a native Rust, streaming, class-grouped RRR bitmap index, including heap and mmap loading and exact per-app maxima support. This is **Mantis-inspired**, not a complete Mantis port: the CQF and MST are absent. Exactness was checked against independent oracles; the result demonstrated a memory benefit but a large query-time penalty. The measured attribution matters: streaming accounts for about 79% of the combined query-RSS reduction versus the prior loader; RRR adds a further reduction over streamed plain bitmaps.

## 3. Distributed execution developed separately

Track D extended exact Rust retrieval to physical shards and a TCP coordinator/worker design, and separately benchmarked Spark PSI and Spark retrieval on EC2. Result staging, hashes, environment records and worker memory polling improved reproducibility. The latest AWS Rust campaign uses an `x86-64-v3` binary and reports 1,018 exact runs.

This AWS work uses the existing A–D packed/bitmap/color arms. It did **not** integrate the new M4-M1 RRR backend into TCP workers. Local compressed retrieval and AWS distributed retrieval are related research components, not one end-to-end distributed compressed service.

## 4. Android as a bounded exploratory application

The Android study reused exact per-app maxima to ask whether similarity to other applications adds information to the unchanged RF. Its 10K-query nested pilot compared recalibration-only, global similarity and application-level lift using an existing small logistic combiner, with permutation and threshold controls. It found small, preliminary effects: global similarity had a ranking signal; lift’s PR-AUC interval included zero; the lift log-loss effect depended on capping. The permutation control showed dependence on reference labels, not generalization to new families.

A metadata-only follow-up identified residual recording-session confounding: 28/32 held-out adware captures shared a calendar date with a same-family reference, with median nearest written-start difference 1.44 h. There are no device/session IDs. A proposed detector-calibration evaluation was subsequently **deferred**. The original pilot parameters and results were retained; no evaluation freeze was completed and no detector-calibration flow was loaded for that deferred check.

## 5. Current consolidated review snapshot

The review branch is based on the latest fetched `origin/main` development head, which contains AWS updates later than the M4/Android research stack, and merges the complete upstream M4 → Android → roadmap/HSIM lineage. The merge has two documented text resolutions: the documentation index keeps the latest AWS headline and adds the M4/Android roadmap entries; the adaptive roadmap keeps the updated track-B status and the latest AWS build/Spark results. No code conflict required a semantic change.

Relevant history anchors:

| Milestone | Commit | Role |
| --- | --- | --- |
| M4-Q / M1–M3 CESNET campaigns | `eccd163` | Exact retrieval benchmark and redundancy gate |
| M4-M1 native RRR implementation | `d39abf8` | Streaming, class-grouped RRR, heap/mmap code |
| M4-M1 results and full development state | `6a320ca` | Complete M4 result and evidence stack |
| Android 10K pilot | `200163d` | Phase 0 and exploratory app-level study |
| Research roadmap / integration plan | `b564303` | Four-track organization and planned stack |
| Session-overlap and external-check deferral | `fe8334e` | Metadata report; no Stage 2 |
| Latest origin AWS headline | `630149a` | x86-64-v3 AWS run, 1,018 exact trials |

The excluded `97dd194` evaluation side branch is an unaudited standalone exact-diagnostic program, not required to reproduce or understand the listed contributions. The [upstream integration plan](../plans/upstream-integration-plan.md) contains the deeper prior ancestry analysis; this review branch does not execute its main-branch integration steps.
