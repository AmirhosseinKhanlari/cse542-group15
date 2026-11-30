# Final evaluation handoff (AWS execution and monitoring)

**For the monitoring session. Read this first.** The approved matrix is
[`configs/final-experiments/final/README.md`](../../configs/final-experiments/final/README.md). Its rationale is
[final-experiment-review](final-experiment-review.md). The frozen register is
[`configs/bench/preregistration.yaml`](../../configs/bench/preregistration.yaml).

## 1. Identity

| Item | Value |
|---|---|
| Branch | `experiment/final-evaluation`, from `integration/final-candidate@fdb0c6a`. That commit contains `61232e7` (pipeline), `17d07e2` (retrieval) and `4c838b9` (native adapters) |
| Evaluation commit and tag | Launch record §6 (tag `final-evaluation-launch`) |
| Remote | `origin` = `git@github.com:AmirhosseinKhanlari/cse542-group15.git`. Not merged into `main` |
| AWS | Profile `cse542`, region `us-east-2`, AZ `us-east-2a`, account `207345577045`, bucket `cse542-g15` |
| Runner Python (Mac) | `PY=~/data/pipeline-runner/venv-mac/bin/python` |
| Results prefix | `s3://cse542-g15/results/pipeline_runner/<run id>/` |
| Local launch records | `results/aws-runner/<run id>/` (git-ignored; keep them) |
| Raw XS input | `s3://cse542-g15/datasets/cesnet-tls22/v1/raw/CESNET-TLS22-XS.h5`: 1,290,987,618 B, SHA-256 `b8292b4033a2f2a11945a8206e0cd9ccf8842e1ac07a6b95c334ca2eae570fdd`. Uploaded create-only from `~/data/cesnet-tls22/raw/` with an S3-verified full-object SHA-256. Provenance: CESNET datazoo XS variant, CC BY 4.0 (`experiments/cesnet-tls22/DATASET.md`) |
| Retrieval inputs | `w40full-r1` recipes 447K / 1M / 2M / 5M (`…/familiarity/fold0/w40full-r1/<rows>/recipe.json`) |
| Retrieval binary | `mantis_bench` `eca94058878a05eab5d005e440cc72014b77663a86b203b91124dc2c180f897e` at `s3://cse542-g15/results/pipeline_runner/_artifacts/mantis_bench/<sha>/mantis_bench` |
| Pipeline workloads and models | Not pre-published. The first cell of each workload on each worker builds it from the pinned XS file (bitwise reproducible) and trains the content-addressed model; later cells reuse them |

## 2. Budget, deadline and limits

**AWS account plan: FREE** (checked 2026-11-30; $153.87 credits, expires 2027-05-21). Only free-tier-eligible
instance types launch: m7i-flex.large, c7i-flex.large and t3/t4g micro/small. The first retrieval launch
(`final-retrieval-202611300242`) was rejected for m7i.large (`InvalidParameterCombination: not eligible for Free
Tier`). Its partial run was cleaned up completely: coordinator terminated, schedules, Lambda, roles and SG deleted.

Owner decision: stay on the Free plan.
- Every 2-vCPU deployment uses **m7i-flex.large**. Flex does not guarantee sustained full CPU, so check host steal and
  `cpu.stat` throttling in the job envelopes.
- **`final-aggregation` (E3) is deferred:** its 5-CPU cells need c7i.2xlarge. Do not launch it on this plan; a 2-CPU
  E3 redesign needs owner approval.


- **Deadline:** complete results by **Monday 2026-11-30, 20:00 EST** (2026-12-01 01:00 UTC).
- **Budget:** owner authorization **$35 total**, a maximum and not a target.
  - Planned worst case at full timeboxes of the launchable deployments: **$10.65**. Expected: **≈$2.8**. Adding the
  deferred aggregation deployment would add $6.9 worst case.
  - About **$10 is reserved** for infrastructure failures, recovery and selective reruns.
  - Each deployment's `max_cost_usd` equals its worst-case estimate; preflight refuses a larger estimate.
  - Do not raise ceilings, timeboxes or resource limits without owner approval.
- **EC2 On-Demand Standard vCPU quota: 32** (`L-1216C47A`; 0 in use at 2026-11-30 03:40 UTC). t3 coordinators count
  toward it.

| Deployment | Config | vCPU | Timebox | Expected | `max_cost_usd` |
|---|---|---|---|---|---|
| retrieval | `configs/final-experiments/aws/p0-retrieval.yaml` | 4 | 305 min | ≈$0.30 | $1.0 |
| systems | `configs/final-experiments/final/aws/final-systems-p0.yaml` | 8 | 289 min | $0.61 | $2.3 |
| aggregation (**deferred**: Free plan) | `configs/final-experiments/final/aws/final-aggregation.yaml` | 18 | 501 min | $2.43 | $6.9 |
| retraining | `configs/final-experiments/final/aws/final-retraining.yaml` | 8 | 521 min | $1.11 | $3.7 |
| P1 | `configs/final-experiments/final/aws/final-p1.yaml` | 6 | 445 min | $0.65 | $2.4 |
| P2 Spark cluster | `configs/final-experiments/final/aws/final-spark-cluster.yaml` | 10 | 155 min | $0.17 | $1.8 |

Job limits come from the submissions. Every job has a runtime limit of 3 × its estimate + 15 min. Budget cells' memory
limit equals `execution.memory_budget_mib` and is verified via `memory.max`. CPU quota is `execution.cpus`.

## 3. Dependency and launch order

1. **Now:** retrieval, systems, retraining and P1 together (4 + 8 + 8 + 6 = 26 of 32 vCPU).
2. **When the retrieval run has terminated:** launch `final-spark-cluster` with `--gang` (10 vCPU).
3. `final-aggregation`: deferred (Free plan).

"Terminated" means `status` shows no live instance for that run. If a quota increase is approved and granted, 2–4 may
start earlier.

The scheduler handles all other dependencies: waves (B2r after its B3), budget cells after ordinary cells, and the
probe last.

## 4. Commands (repository root, clean tree, `export AWS_PROFILE=cse542 AWS_REGION=us-east-2`)

```sh
PY=~/data/pipeline-runner/venv-mac/bin/python
T=configs/final-experiments/tools/launch_final.sh
# launch (creates the run-scoped SG, approved copy, dry-run, expiry-setup, detached launch)
ID=final-retraining-$(date -u +%Y%m%d%H%M); $T configs/final-experiments/final/aws/final-retraining.yaml $ID
ID=final-p1-$(date -u +%Y%m%d%H%M);         $T configs/final-experiments/final/aws/final-p1.yaml $ID
ID=final-spark-$(date -u +%Y%m%d%H%M);      $T configs/final-experiments/final/aws/final-spark-cluster.yaml $ID --gang
# monitor (A for an existing run)
A="$PY -m scheduler.aws --config results/aws-runner/$ID/approved.yaml --run-id $ID --python $PY"
$A status                                   # instances, job counts by state, worker liveness
aws s3 ls s3://cse542-g15/results/pipeline_runner/$ID/verdicts/ | wc -l          # verified jobs so far
aws s3 cp s3://cse542-g15/results/pipeline_runner/$ID/logs/ - --recursive | tail  # coordinator/worker logs
aws s3 ls s3://cse542-g15/results/pipeline_runner/$ID/attempts/ --recursive | grep -E 'stderr|log' | tail
# cancel (running jobs finish, nothing new starts, the cluster terminates itself)
$A cancel
# collect after termination (verifies every manifest), then clean up
$A collect --full
$A cleanup --expiry-teardown
aws ec2 delete-security-group --group-id $(cat results/aws-runner/$ID/security-group.txt)
# resume an interrupted run: a NEW run id importing the verified jobs of the old one
RESUME_FROM=s3://cse542-g15/results/pipeline_runner/$OLD $T <same config> <new id> [--gang]
```

After `collect`, check that every run has `output/terminal.json` with status `completed`, and that `cleanup` reports no
live instance, volume, schedule, Lambda or role for the run.

## 5. Expected outcomes, retries and approvals

**Expected, scientifically meaningful outcomes. Never retry them:**

| Outcome | Where | Meaning |
|---|---|---|
| `oom` on the probe `oom-probe-ec2` | systems, last job on w1 | **Required** positive control. Until it is classified `oom`, treat E2b/E4b memory-cap failures as not fully verified |
| `oom` on E2b caps | B3/B4 below ≈640 MiB (160K refit peak 618 MiB); possibly B0/B1 at 192 MiB | Lowest-workable-cap result |
| `oom` or heavy reclaim | `e4b-fixed-memory-retraining` 400K at 1,024 MiB (pilot anon peak 975 MiB) | Near-limit case |
| `refused` (ModelBudgetError) | E4b 40 trees × 4,096 leaves (≈76 MB > 64 MiB) | Model budget enforced |
| `refused` (admission) | S1 alarm-triggered arms on folds failing initial HOLD-null admission (fold 0: 15%), and their B2r | Reported negative result; never re-run under another rule |
| Arm killed inside a verified R3 job | R3 caps (`nested_oom_kills`, job `exited`) | Feasibility frontier |
| Skipped | Native backends in E4/E4b, B1k, B5 | Blocked by design |

**Automatic retries:** the scheduler retries only `lost`, `infrastructure` and `corrupt`, up to 2 attempts. It never
retries `oom`, `refused` or `failed` (for example an exactness failure, retrieval exit 3).

**Allowed without asking:**
- launching the queued deployments in §3 when their condition is met;
- resuming an interrupted deployment (same config, new run id, `RESUME_FROM`) within the $35 total;
- `cancel` / `cleanup` of a stuck run.

**Ask the owner first:**
- raising any ceiling, timebox or limit;
- total spend that would exceed $35;
- re-running a `failed` cell that is not an infrastructure failure;
- any change to a frozen setting, matrix or seed;
- launching anything not listed here (B1k/B5, the §6.4 workstream, extra repetitions);
- deleting S3 results;
- merging to `main`.

**First-hour checks:**
- The first E1 and E6-4M cells' `offline.workload_build` seconds and peak stay under the 3 GiB job limit.
- `reproducibility.model.sha256` is identical within each family on a worker.
- The guest environment builds (`environment_s` in the report).
- R3 kills are classified `exited` with `nested_oom_kills` (not job `oom`).
- The probe is classified `oom`.
- `memory_budget_enforced` passes on budget cells.
- `cpu.max` and `memory.max` appear in job envelopes, with `MemorySwapMax=0` (no swap) for budget cells.

## 6. Launch record

(Filled in at launch; see the commit that adds it.)

## 7. Known limitations (report them; they are not failures)

- **Effectiveness scope:** effectiveness claims come only from E5. It covers one week of CESNET-TLS22 XS with a
  synthetic within-day order and a simulated label policy. S1 drift is artificial (app holdout). CATEGORY gives no
  unseen-class claims. This is traffic classification, not malware detection. PSI shows covariate shift, not concept
  drift.
- **Suspension:** point estimate. Every check reuses the same 200 HOLD-null windows of one HOLD day, and PSI
  thresholds never change, so checks are neither independent nor an estimate over future null days. The gate matrices
  use `continue`: this isolates the gate decision under a symmetric policy and does not establish operational safety.
- **Timing comparison:** B2 is a fixed day-boundary schedule (6 refits, not count-matched). B2r draws positions over
  the whole stream, while a suspended B3 updates early. No significant timing advantage is presumed.
- **Measurement boundaries:**
  - Latency is closed-loop service latency, not queueing latency.
  - p99 is valid only with ≥ 1,000 batches.
  - E1 raw reads are likely page-cache warm.
  - Network counters are host-wide.
  - Per-node Spark peaks are not simultaneous.
- **Retrieval:**
  - Retrieval memory efficiency (R1–R3, 447K–5M) and RF capacity vs accuracy (E4b, at 160K) are **separate
    measurements**. Any combination is a labelled projection, not a measured reallocation.
  - No FAISS-vs-native comparison exists.
  - Native backends were not run in the pipeline (per-batch subprocess).
- **Spark:** multi-host scaling evidence beyond the P2-minimal run comes from the earlier Android workload
  (`docs/developer/aws-spark.md`).

## 8. Offline analysis tasks (after collection; all inputs are recorded)

1. Paired between-arm differences (accuracy, macro-F1):
   - paired by `row_uid` on evaluation-only rows;
   - per seed, a day-stratified batch-block bootstrap (1,000 resamples);
   - a claim requires all three seeds to agree; non-inferiority margin −0.01;
   - leave-one-day-out sensitivity.
2. Fix the E3 speedup join in `experiments/derive_metrics.py`. It groups on `(matrix, axes)` and never matches B1 with
   B1m. Join on workload id and repeat, with baselines B1 and `e3-aggregation-inline`; efficiency = speedup ÷ workers;
   CPU = cgroup CPU per 1,000 flows.
3. Suppress p99 when a run has fewer than 1,000 batches (the 5,000-flow workloads have 200).
4. Retrieval: use `qps` and single-call p50/p95. RRR vs other arms on matched queries: R4 (800 queries, all arms).
5. Amortization: include each worker's first-use cell, else report NA (not 0). E1 break-even = build s ÷ (raw −
   materialized read s).
6. Per-class metrics (`confusion_evaluation_only.npy`). Split gate reasons into "insufficient evidence" vs "judged and
   rejected". Count harmful deployments (tenure Δaccuracy < −0.01 vs incumbent).
7. Spark cluster: node-hours and total vCPUs; per-node peaks reported separately.
8. **PSI + kNN (pre-registered `analysis_psi_knn`):**
   - Inputs: `e4-retrieval` repeat 0 (S0) and `e4-retrieval-s1` (folds 0–4).
   - Predict per-batch evaluation-only error from PSI-only, kNN-only (d1 statistics) and PSI + kNN predictors, each
     with and without the max-probability share.
   - Leave-one-day-out CV; R² and paired AUROC with bootstrap CIs. Flow level: AUROC of d1 vs 1 − max_probability.
   - Report as one of: insufficient calibration, no demonstrated predictive benefit, or a negative retraining result
     (the last is not available here).

## 9. Optional workstream: §6.4 retrieval calibration

Assessed after launch; see §10.

## 10. Assessment of the §6.4 calibration and B1k/B5

(Written after launch.)
