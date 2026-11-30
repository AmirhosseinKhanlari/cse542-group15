# Consolidated final AWS experiment matrix (for review before launch)

**Status 2026-11-30: proposed; nothing launched except the scheduler smoke.** Branch `integration/final-candidate`.
Sources: the pipeline workstream's final matrices (`configs/bench/final/`, `inventory.json`: 19 matrices, 361 cells,
`refactor/pipeline-ablation@61232e7`, feature freeze), the retrieval workstream's 44-job inventory
(`experiments/cesnet-tls22/shared/experiment-inventory.json`, `17d07e2`) and the scheduler (`infra/aws-pipeline-runner`
plus integration fixes). Generated files: `submissions/` (9), `aws/` (6), `summary.json` (`tools/make_final_submissions.py`);
retrieval: `../submissions/p0-retrieval.yaml` (34) and `p1-retrieval.yaml` (10), pinned to `mantis_bench`
`eca94058…`. Every submission below builds a plan from this commit.

## 1. Tiers

Estimates: per-cell runtimes are the pipeline workstream's laptop rates (`inventory.json rates_used`) and the retrieval
workstream's EC2-scaled estimate; sizing only. Elapsed = busiest pinned worker + ~20 min boot/finalize. Costs from
`scheduler.aws estimate` (maximum = full timebox) and expected = elapsed × cluster hourly price.

| Tier | Experiments (cells) | Deployment (instances) | Est. node-h | Elapsed | Expected | Max |
| --- | --- | --- | --- | --- | --- | --- |
| **P0** essential | E1 ingestion raw vs prepared (20); E2b memory budgets B0/B1 at 192–1,024 MiB (12); E4 exact FAISS familiarity vs R0 (10); E6 stream scalability 250K/1M/4M B0/B1 (18); E7 observer overhead L0/L1 (20) | `final-systems-p0` (t3.small + 3 × m7i.large) | 4.1 | ~1.9 h | $0.61 | $2.26 |
| **P0** | E3 sequential vs mergeable PSI (B0, B1, B1m memory/bins × 1/2/4 workers), batches 500 / 5,000 (80) | `final-aggregation-p0` (t3.small + 2 × c7i.2xlarge; one batch size per worker) | 3.7 | ~2.1 h | $1.57 | $4.64 |
| **P0** | R1/R2 five native backends × 447K–5M × FS-A/B × 3 reps (24); R3 per-phase caps 128–2,048 MiB at 2M/5M (10) | `p0-retrieval` (t3.small + 1 × m7i.large) | 1.5 | ~1.6 h | $0.26 | $0.96 |
| **P0 total** | **194 jobs** | 3 deployments in parallel | **9.3** | **~2.1 h** | **~$2.4** | **$7.9** |
| **P1** additional | E2a label store memory vs disk (10); E4b fixed 1,024 MiB × forest capacity, FAISS only (12) | added to the systems deployment (`final-systems` = P0 + P1) | +3.0 | systems → ~4.2 h | +$0.8 | $4.39 (whole) |
| **P1** | E3 B1d Spark **local mode** 1/2/4 cores (18) | added to the aggregation deployment (`final-aggregation`) | +3.5 | aggregation → ~5.0 h | +$2.1 | $10.14 (whole) |
| **P1** | R4 batch size windows 1/8/32/200 (8); R7-reduced diagnostics (1) | `p1-retrieval.yaml` into a retrieval deployment | +0.2 | +15 min | +$0.05 | — |
| **After freeze** (P0 effectiveness) | E5 retraining/trigger/gate S0 + S1 folds 0–4 (53 incl. 8 B0 controls); retraining cells of E2b (12), E4b (6), E6 (15), E7 (2) | `final-retraining` (t3.small + 3 × m7i.large) | 7.9 | ~4.0 h | $1.30 | $4.19 |
| **P2** optional | E3 B1d on a static Spark standalone cluster, 1+1 and 1+3 nodes (12 gangs) | `final-spark-cluster` (t3.small + 4 × m7i.large) | 7.0 | ~2.1 h | $0.87 | $2.98 |
| **P2** | R7-perf hardware counters (1) | standalone retrieval launcher (probes `perf`) | — | — | — | — |
| **Blocked** | E4 native backends in the pipeline (25); E4b native backends (36); B1k / B5 (familiarity alarms and familiarity-triggered retraining) | — | (13.4) | — | — | — |

**All runnable tiers:** ≈ 31 node-hours (the pipeline workstream's 43 include the 13.4 blocked native-backend hours),
≈ $7.5 expected, ≈ $26 worst case if every timebox is exhausted. Run concurrently, P0 + P1 finish in ≈ 5 h; the
post-freeze deployment adds ≈ 4 h whenever it starts.

## 2. Reconciliation with the earlier launch package and the retrieval inventory

| Earlier entry | Disposition |
| --- | --- |
| E01 baselines (100K), E02 PSI aggregation (400K), p1-psi-replica | **Superseded** by E1/E6/E7 and E3 at final scale (same arms, final workloads, more repeats). Keep as engineering fallback only (published workloads; no raw-file dependency) |
| E03 engineering retraining (100K, proposed settings) | Optional pre-freeze **engineering rehearsal** of the retraining path on EC2 (10 min); never effectiveness evidence |
| E05 scheduler instrumentation L0/L1/L2 | **Kept (P1, optional):** it measures the scheduler sampler's overhead, which E7 (the pipeline's own instrumentation levels) does not |
| E06 M6 FAISS / Spark local | **Superseded** by E4 and E3 spark-local |
| Retrieval R1/R2, R3 (34) | P0, unchanged inventory; strict verify; whole-worker CPU; m7i.large |
| Retrieval R4, R7 (10) | P1 / P2 (R7-perf has no `perf` probe under the scheduler) |
| Retrieval R5 (mechanism isolation) | Contained in R1/R2 (paired arms); no separate jobs |
| Retrieval R6 / E4 native backends | **Blocked**: the native adapter spawns `mantis_bench` per batch (index reloaded, Ck rebuilt); the pipeline workstream's contract explicitly rejects per-batch processes. Answers are verified identical (`tests/test_retrieval_interchange.py`); costs are not comparable |

No experiment is counted twice: the final submissions are generated only from `configs/bench/final/`, the retrieval
ones only from the retrieval inventory.

## 3. Matched controls (how the plan enforces them)

- **One worker per comparison:** every family's cells are pinned to one worker (`workers: [wN]`); E3 is split only by
  batch size, and comparisons are within a batch size. Retrieval runs every arm of a cell in one process sequence on
  one instance.
- **Same environment for every final cell:** `configs/runner/requirements-guest-m6.txt` (guest pins + faiss-cpu
  1.12.0 + pyspark 4.0.1) and OpenJDK 17; the environment key is part of every job id.
- **Same workload content and initial model per comparison:** the first cell of a workload on a worker builds the
  workload from the pinned raw file and trains the content-addressed model; later cells reuse them (one checkout per
  commit per worker). Forests are reproducible on the same platform; `run.json` records `reproducibility.model.sha256`
  so the offline analysis can check that compared cells share the artifact.
- **Limits are part of the identity:** memory-budget cells get a job memory limit equal to their
  `execution.memory_budget_mib` and CPU quota equal to `execution.cpus` (scheduler `cell_limits`, tested); the run
  verifies `memory.max`.
- **Order:** ordinary cells are interleaved with a fixed seed (542), so arms and repeats are not run in blocks.
  Memory-budget cells are separate `*-budget` submissions (plan order) queued after the ordinary ones of their
  deployment; the coordinator assigns by queue sequence, then plan order, one job per worker, so every budget cell
  starts only after the ordinary cells of its pinned worker, which built and cached its workload and model (E1 → E2b
  on w1, E4 → E4b on w2, E6/E7 retraining → E2b/E4b retraining on w3). Verify `reproducibility.model.sha256` in the
  P0 results before relying on this for P1.
- **Dependencies:** B2r runs in a later wave than its B3 (E5 trigger S0, E5 retraining S1); a refused or failed B3
  makes B2r record its own refusal.

## 4. Required preparation (before any final launch)

| Item | Status | Proposed action |
| --- | --- | --- |
| Raw CESNET-TLS22 XS HDF5 (1,290,987,618 B, SHA-256 `b8292b40…0fdd`), named by every final cell | **Not in S3** (only on this Mac); every final submission pins `s3://cse542-g15/datasets/cesnet-tls22/v1/raw/CESNET-TLS22-XS.h5` | **Decision:** copy the public file (CC BY 4.0, CESNET datazoo) into the private bucket with a SHA-256 checksum, create-only. From this Mac (1.29 GB upload) or by an EC2 fetch from the datazoo URL followed by the same checksummed copy |
| 11 final workloads (TRAIN 160K/400K, STREAM 250K/1M/4M, REF 20K/160K, S1 folds 0–4) | Not built or published | Built on first use by the first cell of each workload on each worker (bitwise reproducible across platforms); optionally publish recipes afterwards for later runs |
| Initial models | Not trained | Trained on first use per worker on the final instance type (content-addressed), reused by the rest |
| Monitor calibrations, prepared PSI inputs | — | Recomputed and reused by key (seconds) |
| `mantis_bench` | **Done:** `eca94058…`, uploaded, pinned | — |
| Pre-registration | Draft | §6 |

## 5. E4b review: can retrieval memory savings buy forest capacity under one enforced budget?

**Not measurably, with the implemented system, and the remaining E4b cells answer a narrower question.**
- **Implemented backends:** only FAISS (and the oracle) run in the pipeline. The native backends are blocked (§2), so
  E4b runs 12 FAISS cells (4 capacities × 3 repeats) and none of the backend comparison it was designed for.
- **Effect size at the pipeline's scale:** REF = 160K TRAIN rows. FAISS is ~10 MB there (1.3 MB per 20K rows,
  measured); the native indexes would be ~6–9 MiB (scaled from 447K). One capacity step (+20 trees or ×2 leaves) costs
  ~19 MB of forest; the 160K retraining peak is 618 MiB. Index differences are an order of magnitude below a capacity
  step, so the hypothesis is uninformative at this scale even if the native backends were integrated. Index memory
  matters only at multi-million-row histories (5M FS-B: RRR 176 vs Ck-stream 291 vs materialized Ck 1,051 MiB), which
  no pipeline workload has.
- **Model budget:** 40 trees × 4,096 leaves is ≈ 76 MB (4 × the measured 19.0 MB), above the 64 MiB `max_model_bytes`;
  the pipeline raises `ModelBudgetError`, so those 3 cells record a deterministic failure, not a capacity result.
- **Whole-job budget:** only the 20 × 2,048 model is pre-staged (by E4 on the same worker). The other capacities are
  trained inside the 1,024 MiB job, so E4b measures whole-job (train + online + evaluate) feasibility, not the
  online-phase budget the pipeline's memory family defines. Label it so.
- **What E4b does provide (P1):** forest capacity vs accuracy and throughput, and whole-job feasibility, at a fixed
  1,024 MiB with FAISS familiarity recording. Report the retrieval memory side separately from R1–R3 (447K–5M, enforced
  per-phase caps), and present any combination only as explicit budget arithmetic labelled as a projection
  (`docs/plans/fixed-memory-capacity-assessment.md`).
- **Not done (would be new work):** a persistent native session (Rust serving mode + adapter + verification + rebuild)
  and a pipeline workload with a multi-million-row historical reference.

## 6. Pre-registration: proposed settings and admission requirements (team decision)

`configs/bench/preregistration.yaml` is **draft**; the pipeline refuses every final retraining cell until it is frozen
(80 cells refused in `final-retraining` today). Proposed values (`docs/plans/m5-settings-review.md`; chosen from
TRAIN/CAL/HOLD and engineering runs only, never from STREAM evaluation rows):

| Setting | Proposed | Note |
| --- | --- | --- |
| Primary task | CATEGORY (21 classes) | APP optional (model ~129 MB > budget) |
| Scale | TRAIN 160K, STREAM 1M cap (final workloads) | 400K only in E6/E4b retraining scale cells |
| Label budget / delay | 5% of STREAM flows; delay 0.25 synthetic day | Validation share 30% (1.5% of flows) |
| Cooldown | 0.5 synthetic day, restarted after every attempt | Equalizes B4/B4u fitting opportunities |
| Gate | macro-F1 gain ≥ 0.01 with cluster-bootstrap 90% lower bound > 0; per-class recall loss ≤ 0.05 (classes ≥ 30 flows); **evidence minimum 1,000 validation flows, 10 clusters**; clusters = label-origin batch | Null probe: 5–15% false acceptance at 200–500 flows, ≤ 0.5% at 1,000–2,000 |
| Model budget | 64 MiB per model version | Rules out E4b 40 × 4,096 |
| Memory caps | 768 MiB for retraining arms at 160K (peak 618 + 25%); 1.5 GiB at 400K | Confirm with the E2b sweep |
| Repetitions | 5 for headline systems comparisons; 3 model seeds for effectiveness intervals | Quality is deterministic per seed |
| Drift (B1+) | α 0.05, q_feat 0.99, confidence 0.8, 200 calibration windows | M3 defaults in the final base |

**Admission requirements (unchanged; never weakened here):**
- **Initial calibration admission:** alarm-triggered final runs require HOLD-null alarm rate ≤ 1.5 × α. S0 passes
  (4.5%); **S1 fold 0 fails (15%)**, so S1 alarm-triggered arms are refused at run time and reported as not
  admissible. Scheduled, random and oracle arms run regardless.
- **Post-update recalibration:** suspend alarm-triggered updates once a post-update HOLD-null rate exceeds 1.5 × α.
  **Open decision:** point estimate (as piloted; ~45% chance of a spurious suspension over 10 updates) or the
  Clopper–Pearson lower bound (conservative alternative).
- **`retrieval_calibration`: not run.** B1k and B5 stay refused; E4/E4b record familiarity only and never use it for
  alarms or retraining.

Decisions for the freeze: suspension rule, final TRAIN scale (160K recommended), the 1,000-flow evidence minimum,
repetitions/seeds; then set `status: frozen` and a date, commit, rebuild `final-retraining`.

## 7. Scheduler compatibility (resolved / open)

| Requirement (pipeline handoff) | State |
| --- | --- |
| Local executor, `pipeline.bench` contract, refusals as results | Works; verified on EC2 by the smoke |
| faiss-cpu, pyspark, OpenJDK 17 | `requirements-guest-m6.txt` + `system_packages` (environment build verified on EC2 for the base pins; the M6 pins are built on first job, allowance 1,800 s) |
| Budget cells: job limit = `memory_budget_mib`, cpus = `execution.cpus` | **Implemented** (`scheduler/plan.py cell_limits`, tested on `e2-memory-budget`) |
| Gang `{primary_host}` substitution (handoff "change 2") | Already provided by the scheduler (member and primary commands) |
| Spark standalone gangs | Generated as `command` groups with `nodes` 2/4 and `member_command` (plan builds); **not run on EC2** |
| Security group for gangs (handoff "change 3") | **Decision:** the approved run-scoped group has no inbound rules; Spark needs traffic between gang members. Proposed: a run-scoped group whose only inbound rule is all traffic from itself (no external ingress), used only by `final-spark-cluster` |
| Instance types | m7i.large (2 vCPU) for 2-CPU families and retrieval; c7i.2xlarge (8 vCPU) for 5-CPU E3 cells (4 cores × 2 threads: SMT caveat for 4 workers + coordinator) |

## 8. Launch (after approval; same pattern as the smoke)

Per deployment: create a run-scoped security group (no inbound; for the Spark cluster, self-referencing only), copy
`aws/<deployment>.yaml` with `launch_enabled: true` and that group, then `dry-run`, `expiry-setup`, `launch`,
`status`, `collect --full`, `cleanup --expiry-teardown`, delete the group (commands: `../README.md` runbook).
Recommended order: (1) raw XS copied to S3; (2) P0 three deployments in parallel; (3) inspect P0 (EC2 timings recalibrate
the P1 and post-freeze timeboxes); (4) P1 as new deployments or the combined `final-systems` / `final-aggregation`;
(5) freeze → `final-retraining`; (6) P2 only if time allows.
