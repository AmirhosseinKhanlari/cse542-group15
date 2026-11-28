# CSE542 research review: start here

**Purpose.** This is a research snapshot for independent review by the project group and Fable. It is not a production release, not a merge proposal, and not a claim that the separate subsystems have been integrated into one deployed pipeline. The review branch intentionally combines the latest `origin/main` development state with the M4-M1 / Android / roadmap stack for inspection. `upstream` remains the canonical development remote; this handoff branch is published to `origin` only.

## Executive research story

The project began with adaptive traffic classification and drift monitoring. The clearest completed systems contribution is now **exact historical categorical kNN retrieval under memory constraints** (Track A), validated on CESNET-TLS22 with independent oracles. Its central trade-off is not simply “compression is better”: bitmaps and k-aware early termination are workload-dependent; streaming explains most of the memory reduction; RRR saves additional index space but makes query processing much slower. Track B remains a complementary adaptive-retraining line with correct local/cloud components and meaningful negative findings, not an end-to-end memory-saving adaptive system. Track C is a small, exploratory Android use of exact per-app similarity; it is preliminary and recording-session confounding is unresolved. Track D supplies teammate-owned AWS/Spark/TCP infrastructure and scaling evidence, but the AWS workers do **not** yet use the M4-M1 RRR index.

## Read in this order

1. [Project history](PROJECT-HISTORY.md) — how the research questions and evidence changed.
2. [System architecture and status](SYSTEM-ARCHITECTURE.md) — implemented components versus disconnected or proposed integrations.
3. [Research contributions](RESEARCH-CONTRIBUTIONS.md) — the four workstreams and their conclusions.
4. [Evidence index](EVIDENCE-INDEX.md) — quantitative claims with source sections, commit IDs, raw-artifact location, reproducibility and caveats.
5. [Limitations](LIMITATIONS.md) — cross-cutting validity and systems constraints.
6. [Future research](FUTURE-RESEARCH.md) — ordered experiments and deferred ideas.
7. [Fable review prompt](FABLE-REVIEW-PROMPT.md) — the independent reviewer’s task and claim boundaries.

## Authoritative source reports

- Track A: [CESNET-TLS22 plan and dataset provenance](../../experiments/cesnet-tls22/PLAN.md), [M1–M3](../../experiments/cesnet-tls22/M1-M3-RESULTS.md), [M4-Q](../../experiments/cesnet-tls22/M4-Q-RESULTS.md), [M4-M audit](../../experiments/cesnet-tls22/M4-M-MANTIS-RESULTS.md), and [M4-M1](../../experiments/cesnet-tls22/M4-M1-RESULTS.md).
- Track B: [adaptive replay roadmap](../plans/scalable-adaptive-replay.md), [bounded replay](../developer/bounded-replay.md), [validation gate](../developer/validation-gate.md), and [E2 results](../experiment-results/).
- Track C: [Android README](../../experiments/android-historical-similarity/README.md), [implementation](../../experiments/android-historical-similarity/IMPLEMENTATION.md), [10K pilot results](../../experiments/android-historical-similarity/RESULTS.md), and [session-overlap report](../../experiments/android-historical-similarity/evidence/freeze_20261128/session_overlap.md). The external check is [deferred](../../experiments/android-historical-similarity/EXTERNAL-CHECK-PROTOCOL.md).
- Track D: [AWS Rust retrieval](../developer/aws-rust.md), [AWS Spark](../developer/aws-spark.md), [distributed Rust interfaces](../developer/rust-distributed.md), and [AWS contract](../developer/aws.md).

## Review branch scope

The snapshot includes the latest fetched `origin/main` (`630149a`, including the x86-64-v3 AWS headline update), the complete `experiment/cesnet-tls22-worktree` → `experiment/offline-historical-similarity` → `experiment/hsim-external-check` ancestry, and these documentation briefs. M4-M1 changes in commit `6a320ca` and Android pilot changes in `200163d` remain in their original history. The `experiment/cesnet-tls22-evaluation` side branch at `97dd194` adds an unaudited standalone `rust/exact_diagnostic` program and is deliberately excluded: it is not part of the current roadmap or required dependencies. No main branch is modified.

The review snapshot does not contain raw CESNET source data, raw Android fold arrays, or AWS credentials. Compact CESNET evidence is committed; Android compact evidence is committed but raw fold arrays are local-only; AWS per-trial logs live in S3, while summaries and harnesses are in the repository. See the [evidence index](EVIDENCE-INDEX.md) before citing a number.

## Bottom line for reviewers

Do not present the four tracks as one deployed system. The defensible primary claim is an exact, measured local retrieval/memory study with a substantial compression-vs-time trade-off. AWS distributed execution is a separately implemented/evaluated baseline family. Adaptive retraining and Android predictive value are complementary exploratory lines with important negative and confounded findings. Proposed links between these components are future experiments, not accomplished integration.
