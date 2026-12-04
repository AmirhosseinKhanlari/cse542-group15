# Campaign and methodology

This page summarizes the design; the authoritative definitions are linked and not repeated.

## Research questions (families)

| Family | Question | Authoritative definition |
|---|---|---|
| E1 ingestion | What does offline materialization buy over raw reads; first-use vs repeated-use cost? | [final-experiment-matrix: families table](../plans/final-experiment-matrix.md#families-questions-and-admission-rules) |
| E2 memory | Cost of memory- vs disk-backed labels (E2a); lowest workable memory cap per arm (E2b) | same |
| E3 aggregation | Sequential vs mergeable vs Spark PSI at equal semantics (only the P2 Spark cluster subset ran) | same |
| E4 retrieval integration | Systems cost of exact retrieval inside the pipeline | same |
| E4b fixed memory | Can retrieval memory savings be reinvested in model capacity under one budget? | same |
| E5 retraining | Does retraining help under the label budget; does drift timing beat schedule and random timing; does gating prevent harm? | same |
| E6 scalability | How costs and quality scale with stream size and retraining base | same |
| E7 diagnostics | Observer (instrumentation) overhead | same |
| R1–R4, R7 retrieval scalability | Speed, memory and capacity frontier of exact retrieval backends at 447K–5M reference rows | `experiments/cesnet-tls22/shared/experiment-inventory.json`; [aws-retrieval](../developer/aws-retrieval.md) |
| PSI + kNN | Does kNN familiarity (d1) carry information about degradation beyond PSI? (pre-registered, offline) | `configs/bench/preregistration.yaml` (`psi_knn_question`, `analysis_psi_knn`) |

Deployments group families for execution ("P0 systems", "P1", "retraining", "retrieval", "P2 Spark"); P1 contained E2a,
E4b and the S1 familiarity cells (E4-S1) ([matrix README §1](../../configs/final-experiments/final/README.md#1-deployments)).

## System and arms

Pipeline architecture: [architecture/overview](../architecture/overview.md), [research/SYSTEM-ARCHITECTURE](../research/SYSTEM-ARCHITECTURE.md).
Arms and the comparisons that isolate each component: [pipeline-ablation-architecture, arm table and "which comparison
answers what"](../plans/pipeline-ablation-architecture.md). In short:

| Arm | What it adds | Isolating comparison |
|---|---|---|
| B0 | frozen Random Forest (20 trees × 2,048 leaves, 64 MiB model budget) | — |
| B0L | B0 + delayed-label store (memory or disk) | E2a |
| B1 / B1m / B1d | PSI + uncertainty drift monitor: sequential / mergeable (process pool) / Spark | B1 vs B0 (monitor cost); E3 |
| R0 / Rk | no retrieval / passive exact kNN familiarity (FAISS) recorded per flow, never in the alarm rule | Rk vs R0 (E4) |
| B2 | retrain at each STREAM day boundary (6 refits) | operational default |
| B2r | random times matched to B3 count and minimum gap (timing seeds 0–2 on S0) | timing contrast has little freedom on S0 |
| B3 | retrain on combined alarms; 0.5-day cooldown; suspend after failed post-update HOLD check | vs B2 and B2r |
| B4u / B4 | B3 training on labels minus the gate's validation share; B4 also gates deployment | B4 vs B4u: the gate's decision effect |
| B-orc | one retrain when onset-batch labels first arrive (S1) | single-refit control with no later labels |

## Data and workloads

- **Dataset:** CESNET-TLS22 XS (one week, Oct 2021), pinned file SHA-256 `b8292b40…fdd`, CC BY 4.0
  ([DATASET](../../experiments/cesnet-tls22/DATASET.md)). Task: CATEGORY (21 classes), feature set B (109 features).
- **Workloads** are built deterministically from that file and verified bitwise identical across workers
  ([workload-generator](../developer/workload-generator.md), [data/partitioning](../data/partitioning.md)):
  - S0: TRAIN 160K, CAL, HOLD, STREAM 1M flows over 7 days in 500-flow batches (synthetic within-day order);
  - S1: app-holdout **injected** unseen-app arrival, 5 folds, onset 2021-10-13 (artificial drift);
  - scale variants: STREAM 250K / 4M, TRAIN 400K, 5,000-flow batches (Spark), REF 160K / 20K for retrieval.
- **Labels:** 5% of flows labelled (25 per 500-flow batch), delay 0.25 day; validation share 0.3 for the gate.
  Evaluation uses only evaluation-only rows (never labelled).
- **Retrieval scalability (R):** w40full-r1 recipes at 447K / 1M / 2M / 5M reference rows, feature sets A (22) and B
  (110), 1,000 queries (R1/R2; 200 for RRR) or 800 matched queries for all arms (R4). Earlier M4-Q used
  111 FS-B features; the final pipeline uses 109.

## Controls, pre-registration and statistics

- **Frozen pre-registration** (`configs/bench/preregistration.yaml`): settings, seeds (S0 model seeds 42–44), gate
  criteria, drift admission (HOLD-null point rate ≤ 1.5 α = 7.5%; failing S1 folds are refused, never re-run under
  another rule), quality rule (paired, day-stratified block bootstrap; all seeds must agree; non-inferiority −0.01).
- **Matched controls:** compared cells share workload id, model seed, and run on one pinned worker in interleaved
  order; identical prediction traces verified where required (E1 strategies, E7 levels, Rk repeats).
- **Resource enforcement:** each job runs in a systemd cgroup slice with `CPUQuota=200%`, `MemoryMax` = budget and no
  swap; memory and CPU are taken from the slice (scheduler `job-outcome.json`), not from in-process fields.
- **Statistics** ([final-results-handoff §5](../plans/final-results-handoff.md#5-metric-definitions-and-statistical-methods)):
  group summaries = mean, median, SD, t-CI95 over repeats/seeds (n = 3–5; small-n intervals can extend below physical
  bounds and are reported as computed); paired differences = day-stratified batch-block bootstrap (1,000), by
  `row_uid` with labels rebuilt from the pinned workload; leave-one-day-out sensitivity; p99 suppressed below 1,000
  batches.

## Execution

AWS us-east-2, m7i-flex.large workers (2 vCPU, 8 GiB; Free plan), t3.small coordinators; static coordinator/worker
scheduler over S3 with hash-pinned plans and verified checkpoints ([aws-scheduler](../developer/aws-scheduler.md));
operational record: [final-evaluation-handoff](../plans/final-evaluation-handoff.md). Launch commit `78cd301` (tag
`final-evaluation-launch-r2`); two relaunches on fix commits `18fd13d` (retrieval) and `b9976e7` (Spark).
