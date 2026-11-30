# Final evaluation handoff (AWS execution and monitoring)

**For the monitoring session. Read this first.** The approved matrix is
[`configs/final-experiments/final/README.md`](../../configs/final-experiments/final/README.md). Its rationale is
[final-experiment-review](final-experiment-review.md). The frozen register is
[`configs/bench/preregistration.yaml`](../../configs/bench/preregistration.yaml).

## 1. Identity

| Item | Value |
|---|---|
| Branch | `experiment/final-evaluation`, from `integration/final-candidate@fdb0c6a`. That commit contains `61232e7` (pipeline), `17d07e2` (retrieval) and `4c838b9` (native adapters) |
| Evaluation commit and tag | **`78cd301`**, tag **`final-evaluation-launch-r2`** (pushed). The earlier tag `final-evaluation-launch` (`af6fc0e`) is superseded and never ran. **Launch queued deployments from the tag** (`git checkout final-evaluation-launch-r2`, clean tree) so every run pins the same commit |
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

## 6. Launch record (2026-11-30)

Every run below pins commit `78cd301` (code tarball `code/78cd3012….tar.gz` in the bucket). Each has a run-scoped
security group with no inbound rules, run-scoped expiry roles and Lambda, and one self-deleting expiry schedule per
instance.

| Run id | Config | Instances | Jobs | Launched | Deadline (guest stops) | Cloud expiry | `max_cost_usd` | SG |
|---|---|---|---|---|---|---|---|---|
| `final-retrieval-202611300247` | `configs/final-experiments/aws/p0-retrieval.yaml` | t3.small + 1 × m7i-flex.large | 43 | 02:48 UTC | 07:48 UTC | 07:53 UTC | $1.0 | `sg-0d09ab7bfe5a0cecb` |
| `final-systems-p0-202611300248` | `configs/final-experiments/final/aws/final-systems-p0.yaml` | t3.small + 3 × m7i-flex.large | 81 (80 + OOM probe) | 02:49 UTC | 07:33 UTC | 07:38 UTC | $2.3 | `sg-07d31f2979207362a` |
| `final-retraining-202611300250` | `configs/final-experiments/final/aws/final-retraining.yaml` | t3.small + 3 × m7i-flex.large | 94 (2 waves) | 02:51 UTC | 11:27 UTC | 11:32 UTC | $3.7 | `sg-04a10c741d1ee63c5` |
| `final-p1-202611300251` | `configs/final-experiments/final/aws/final-p1.yaml` | t3.small + 2 × m7i-flex.large | 30 | 02:52 UTC | 10:12 UTC | 10:17 UTC | $2.4 | `sg-07d131199172693b2` |

- **Status at 02:55 UTC:** every instance is running and the workers are alive and busy (environment build). The P1
  workers were still registering.
- **Results:** `s3://cse542-g15/results/pipeline_runner/<run id>/`. Approved copies and launch records are in
  `results/aws-runner/<run id>/` on the Mac.
- **Failed first attempt:** `final-retrieval-202611300242` (Free-plan rejection). Cleaned up and verified: instance
  terminated, schedules gone, Lambda and roles deleted, SG `sg-09e67d59874575ac9` deleted.
- **Queued:** `final-spark-cluster`, to launch when `final-retrieval-202611300247` has terminated (expected about
  05:00 UTC; quota):
  `git checkout final-evaluation-launch-r2 && $T configs/final-experiments/final/aws/final-spark-cluster.yaml final-spark-$(date -u +%Y%m%d%H%M) --gang`
- **Deferred:** `final-aggregation` (Free plan).
- **Expected finish (laptop-rate sizing; flex instances may run slower):**

  | Run | Expected finish |
  |---|---|
  | Retrieval | ≈ 05:00 UTC |
  | Systems | ≈ 04:45 UTC |
  | P1 | ≈ 05:50 UTC |
  | Retraining | ≈ 06:20 UTC |
  | Spark (if launched) | ≈ 05:30 UTC |

  Each run's deadline column bounds it. Everything should be complete well before the 2026-12-01 01:00 UTC deadline,
  leaving time for one resume per deployment.

## 6a. Monitoring log (2026-11-30, from 02:58 UTC)

### Retrieval: infrastructure failure, fixed and relaunched

- **`final-retrieval-202611300247` failed in staging.** Every job ended `infrastructure` after 2 attempts (43 of 43,
  drained at 03:06 UTC; instances terminated; no verified job).
  - `scheduler/inputs.py` checked the pinned `mantis_bench` with `readelf -h`, but the worker bootstrap
    (`scripts/ec2/runner-user-data.sh.in`) installs no binutils, so staging raised `FileNotFoundError: 'readelf'`.
  - The EC2 smokes never staged a native binary. Only this deployment has an `elf_machine` input.
  - Failure records (hash-verified): `results/aws-runner/final-retrieval-202611300247/nonverified/`.
- **Fix `18fd13d`:** the ELF header's `e_machine` is parsed in Python. It accepts the pinned binary `eca94058…` and
  rejects a Mach-O arm64 build (`tests/test_scheduler_inputs.py`). No experiment code, matrix or setting changed.
- **Relaunch `final-retrieval-202611300321`:** same config, launched at 03:21 UTC from `18fd13d`. This is the one run
  that does not pin `78cd301`; the difference is only the staging check.
  - Guest deadline 08:22 UTC, cloud expiry 08:26 UTC, `max_cost_usd` $1.0 (estimate $0.69), SG
    `sg-0ace28509181040e0`.
  - `RESUME_FROM` was not used because the old run had nothing verified to import.
  - First jobs verified within 5 minutes.
  - Old run cleaned up at 03:28 UTC: collected, `cleanup --expiry-teardown` (instances terminated, no volume or
    schedule, Lambda and roles gone), SG `sg-0d09ab7bfe5a0cecb` deleted.

### Budget cells: the cap is enforced; the in-process check misfires (reporting only, no rerun)

- **Finding.** Under the systemd backend, `memory_budget_enforced` (`pipeline/bench/runner.py:303`) reads
  `/sys/fs/cgroup/memory.max` (`experiments/cesnet_tls22_memory._cgroup`). That path is the host root cgroup, not the
  job's, so the check is always false.
  - Every **completed** external-budget cell gets verdict `failed`: 40 cells (systems 13, P1 12, retraining 15).
  - The smokes never exercised the check. No budget cell has dependents, so nothing is blocked.
- **Enforcement is real** (`job-outcome.json`, read from the job slice), for every budget attempt so far:
  - `memory.limit` equals the budget, `swap_limit` is `0`, and `enforced.memory` shows `MemoryMax=<budget>M,
    MemorySwapMax=0`.
  - B0/B1 at 192/256/384 MiB are OOM-killed at the cap (`memory.peak` = cap).
  - Cells at 512/768/1,024 MiB complete with no OOM kill (slice peak 456–460 MiB).
- **OOM probe `oom-probe-ec2` = `oom`** (128 MiB slice, 2 OOM kills): the positive control passes.
- **Recovery is offline, with no rerun:** `python -m experiments.reverify_budget <run id> results/aws-runner/<run
  id>/nonverified`.
  - It downloads and hash-verifies every non-verified final attempt; `collect --full` fetches verified attempts only.
  - It writes `reverification.json` with `envelope_verified` per budget cell, using the rule in the module docstring.
    Only the one misfiring check is replaced; every other check must pass, and `run.json` is not edited.
  - Analysis must include `envelope_verified` cells explicitly: `pipeline/bench/aggregate.py` drops unverified
    cells.
  - Systems so far: 6 `failed` → `envelope_verified` (B0/B1 at 512/768/1,024 MiB), plus 7 `oom` (B0/B1 at
    192/256/384 MiB and the probe).
  - P1 `Rk` at 1,024 MiB: same pattern (complete, 906 MiB slice peak).
- **Affected fields, all cells under the systemd backend.** The in-process `cgroup` blocks of `run.json` and of the
  phase records are host-wide or null, not job-scoped:
  - `memory.online.cgroup_*` (for example 701 MB anon / 6.3 GB file at exit), `host.cgroup_memory_max`, `*cgroup_peak_bytes`, and
    the phase `cgroup.cpu_seconds`.
  - Use `job-outcome.json` instead: `memory.peak` (exact), `cpu.usage_usec`, `cpu.nr_throttled`.
  - §8 item 2 ("cgroup CPU per 1,000 flows") must take CPU from the envelope.
  - Process measurements (VmHWM, `ru_maxrss`, sampled RSS), quality, latency and predictions are unaffected.

### First-hour checks (03:10–03:26 UTC, 103 attempts)

| Check | Result |
|---|---|
| Workload builds | All built from the pinned XS file. **`cesnet-scale-s0-4m`: 125 s, peak 1,298 MiB** (< 3 GiB). The others took 38–66 s with peaks ≤ 646 MiB. Each workload spec has one manifest across all workers (bitwise reproducible) |
| `model.sha256` within a family on a worker | Identical. **Across workers** the same `model_key` gives different pickle bytes, but the predictions are identical (`prediction_digest` `670a9de9…` on three workers over 1M rows). Use `prediction_digest`, not `model.sha256`, for cross-worker identity. This also applies to §9 step 5 |
| CPU | `CPUQuota=200%` on every job. Max host steal 0.06 s; throttling in 1 of 103 jobs |
| Memory | `memory.max` and `MemorySwapMax=0` appear in every budget envelope (above) |
| Expected refusals | S1 fold 2: `B3-8297ffcd468d` and `B4u-540317d7d691` (HOLD-null 0.09 > 1.5 × α). Reported; never re-run. 5 B2r jobs are `blocked` behind them |
| E2b frontier | B0/B1 `oom` at 192/256/384 MiB; lowest workable cap 512 MiB |

### Tests at `18fd13d`

`python3 -m unittest discover -s tests`: 541 run, 46 skipped, **5 not passing, none from this change.**
- `test_aws_contract` (2) and `test_retraining.test_m4_arms_through_the_runner` also fail at the untouched launch
  tag `78cd301`.
- `test_retrieval_scaling` (2 errors) refused local admission (3.27 GiB free, 4.5 GiB needed).
- `drift_detection/test_drift_psi.py`: 20/20.

### Queue and vCPU

- **Systems `final-systems-p0-202611300248` finished at 04:28 UTC** (`completed_with_failures`): 68 verified,
  6 `failed` that are all `envelope_verified` budget cells, and 7 `oom` (B0/B1 at 192/256/384 MiB plus the probe).
  - No genuine failure.
  - `collect --full` ok, plus the hash-verified `experiments.final_collect`.
  - Cleanup verified (instances terminated, no volume, schedule, Lambda or role); SG `sg-07d31f2979207362a` deleted.
- **Spark `final-spark-202611300428`** was launched at 04:29 UTC from tag `final-evaluation-launch-r2` (`78cd301`) with
  `--gang`, using the vCPU freed by systems (18 + 10 = 28 of 32).
  - Instances: t3.small + 4 × m7i-flex.large. Guest deadline 07:00 UTC, cloud expiry 07:04 UTC.
  - `max_cost_usd` $1.8 (estimate at full timebox $1.18). SG `sg-0757929377980bca7`.
- **Spend so far:** about $1.5 at 04:15 UTC. This is estimated from instance-hours at the launch-record prices, not
  billing data.

### Retraining finished (04:37 UTC): every OOM is a frontier result, not a bug

`final-retraining-202611300250`, `completed_with_failures`, 94 jobs: 71 verified, 1 `envelope_verified`
(E2b B4 at 1,024 MiB, slice peak 988 MiB), 14 `oom`, 3 `refused`, 5 `blocked`.
- **Refusals:** all S1 fold 2 (`B3`, `B4u`, `B4`; HOLD-null 0.09 > 0.075). The 5 B2r jobs are blocked behind them.
  This is the pre-registered admission rule, never re-run.
- **OOM: E4b retraining 400K at 1,024 MiB × 3.** Predicted in §5.
- **OOM: E2b B4 192–768 MiB.**
- **OOM: E2b B3 at every cap, 192–1,024 MiB.** This is above the pilot's ≈640 MiB expectation, so it was
  investigated. The events trace of the 1,024 MiB cell shows:
  - Steady RssAnon is flat at ≈505–530 MiB from model v2 to v13. Deployed versions are not retained, so there is no
    leak.
  - The refit transient (VmHWM) grows with the accumulated released labels: 839 MiB at v1 to 1,001 MiB at v13.
  - It was killed at batch ≈1963 of 2003, during the 14th refit.
  - B4 survives at 1,024 MiB because its gate deployed only one version (peak 960 MiB).
- **Conclusion:** genuine memory demand of synchronous refits on a growing base. **No implementation bug; not re-run**
  (owner instruction). The lowest workable cap for B3 on this stream is above 1,024 MiB.
- Collected (hash-verified) and cleaned up: no instance, volume, schedule, Lambda or role left; SG
  `sg-04a10c741d1ee63c5` deleted.

### Spark: software failure, fixed (owner-approved) and re-run

- **`final-spark-202611300428` failed** (04:39 UTC, `failed` × 2, no retry: not infrastructure).
  - The gangs formed (1+1, 1+3), but every remote executor raised `FileNotFoundError` on
    `results/bench/artifacts/psi_prepared/<key>/000000.parquet`. The prepared PSI store lives on the primary's local
    disk, and EC2 nodes share no filesystem.
  - Its artifacts are preserved, hash-verified, under
    `s3://cse542-g15/results/pipeline_runner/final-spark-202611300428/` and in the local collection.
  - Cleaned up: instances terminated, SG `sg-0757929377980bca7` deleted.
- **Fix `b9976e7`** (tag `final-evaluation-spark-fix`; owner approval 2026-11-30). With `spark.topology: standalone`,
  B1d stages the store to `<run store>/distributed-inputs/...`, and executors read it through psi_dev's existing S3
  path. Costs are recorded in `run.json` (`store_input`). Details:
  [aws-spark](../developer/aws-spark.md#pipeline-b1d-on-a-multi-host-gang-shard-input-2026-11-30).
- **Verified before relaunch:**
  - regression test `tests/test_spark_multihost_input.py`;
  - real-S3 read-back with identical counts;
  - the exact cell `B1d-a1fd0fa9e76c` end to end on a local standalone master and worker through S3: complete,
    verified, 1,632 tasks all read from S3, staging 205 files / 134 MB in 20.8 s, estimated request cost ≈ $0.002.
- **Relaunch `final-spark-202611300500`:** 05:01 UTC from `b9976e7`, with the same config and only the 2 failed cells
  (`RESUME_FROM` the failed run).
  - Guest deadline 07:32 UTC, `max_cost_usd` $1.8, SG `sg-0c315ccb87ab5f843`.
  - Before launch, every instance of the finished runs was confirmed terminated. Only retrieval and P1 were live
    (10 vCPU).

## 6b. Disconnect and resume (state saved 2026-11-30 05:10 UTC)

**Nothing on AWS depends on the Mac.** Each run's coordinator (t3.small) schedules the jobs, and the workers upload
verified results to S3. The Mac only monitored. Three independent stops, verified at 05:09 UTC for every live
instance:
1. The coordinator terminates its cluster when the queue drains.
2. At the guest deadline, the instance shuts itself down (`InstanceInitiatedShutdownBehavior=terminate`, checked on
   all 10 instances).
3. At cloud expiry, an EventBridge schedule per instance (self-deleting) invokes the run-scoped Lambda, which
   terminates instances tagged with that run.

| Run (active at 05:10) | State at 05:10 UTC | Expected finish | Guest deadline | Cloud expiry (schedules) | Ceiling | SG |
|---|---|---|---|---|---|---|
| `final-retrieval-202611300321` | 38 verified, 1 running, 4 pending | ≈05:25–05:45 | 08:22 | 08:27 (2) | $1.0 | `sg-0ace28509181040e0` |
| `final-spark-202611300500` | 2 cells (1 running) | ≈05:25–05:40 | 07:32 | 07:37 (5) | $1.8 | `sg-0c315ccb87ab5f843` |
| `final-p1-202611300251` | 18 verified + 7 envelope-recoverable, 1 running, 4 pending | ≈06:30 | 10:12 | 10:18 (3) | $2.4 | `sg-07d131199172693b2` |

**Done and cleaned up:**
- `final-systems-p0-202611300248` and `final-retraining-202611300250`: collected, verified, torn down.
- Superseded runs, kept as outcome records: `final-retrieval-202611300247` and `final-spark-202611300428`.

**Pending after reconnect.** Nothing needs re-running. **Do not run `launch_final.sh` again:** every approved
deployment has been launched, and relaunching would duplicate experiments.

```sh
cd ~/projects/cse542/cse542-final-integration && git checkout experiment/final-evaluation && git pull --ff-only
T=configs/final-experiments/tools/resume_final.sh      # never launches; idempotent
$T status      # job counts, live instances, schedules (read-only)
$T collect     # for each TERMINAL active run: collect --full, final_collect (hash-verified), cleanup, delete SG
$T analyze     # after all three are collected: CAL d1 (any new Rk workload), tables, PSI+kNN, matrix audit
$T publish vN REASON   # only for a NEW version: v1 and v2 are published (create-only, never overwritten)
```

- **Then:**
  - fill the status in [final-results-handoff](final-results-handoff.md) §1 (run ids, counts, the audit summary);
  - commit `docs/` and the compact summary tables, and push;
  - do the dependency cleanup that was requested after the experiments.
- **If a run is past its cloud expiry and still shows instances:** run `$T collect` anyway. Cleanup re-checks
  termination and reports anything left. Never delete S3 results.
- **If a run ended with `infrastructure` jobs:** resume per §4 (`RESUME_FROM`, a new run id, only with the vCPU
  available). That is allowed within $35, but report it first.
- **Local state:**
  - `results/aws-runner/<run id>/` (approved configs, launch records, SG ids);
  - `results/final-evaluation/{collected,workloads,cal-d1,tables}/` (git-ignored, rebuildable);
  - snapshot `results/aws-runner/STATE-20261130T0510Z.json`.

## 6c. Completion (2026-11-30)

- **All deployments terminal by 05:42 UTC.** Every run was collected (hash-verified) and torn down; no AWS resource
  remained at 05:45 UTC.
- **Final:** retrieval relaunch 43/43 verified; P1 18 verified + 9 envelope-verified + 3 refused (E4b 40 × 4,096,
  `ModelBudgetError`); Spark rerun 2/2 verified (byte-identical PSI across gangs, shard reads on all member hosts).
- **Audit:** 0 missing / invalid / unexpected; 15/15 identity checks. Cost ≈ $2.42, 29.4 node-hours.
- **Published:** `s3://cse542-g15/results/final-evaluation/v2/` (current) and `v1/` (superseded: gate-decision column
  and −1 sentinel; see the [results handoff §1](final-results-handoff.md#1-status)).
- **Findings and report guide:** [`docs/results/`](../results/README.md).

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

## 9. Optional workstream: §6.4 retrieval calibration and B1k / B5 (assessed after launch; not started)

**Verdict: the calibration check is a small, isolated task. B1k/B5 are moderate and conditional.** Run them on a
separate branch only with owner approval. The approved runs above do not depend on either.

| Step | What | Size | Compute / cost | Condition |
|---|---|---|---|---|
| 1. Pre-register the rule | §6.4 as written: kNN batch statistic = share of flows with d1 above a CAL-fitted flow threshold; window threshold fitted on the same 200 CAL null windows (batch 500, seed 0) at α/2, combined with PSI at α/2; admit if the HOLD-null realized false-alarm rate is ≤ 1.5 × nominal, with the Clopper–Pearson bound reported. **One decision is needed before any run:** how d1 discreteness is handled at the threshold (the earlier failure was 6.0% vs 1.2%). Without that fix pre-registered, the run is exploratory | Register entry | — | Before step 2 |
| 2. Calibration check | A script (≈150 lines + tests) on branch `experiment/knn-calibration` from `final-evaluation-launch-r2`. It reuses `retrieval_backends.make('faiss', …)` over REF, `monitor.null_windows`, and `drift_psi.bin_indices` / `calibrate` / `cp_upper`. Workloads: `cesnet-final-s0-ref160k` and S1 folds 0–4 | 2–3 h | Minutes locally (≈110K queries per workload); **no AWS needed** | Owner approval |
| 3. If it fails | Record `retrieval_calibration: failed` with evidence: outcome (a) "insufficient calibration". B1k/B5 are not run; the offline analysis in §8 still applies | — | — | — |
| 4. If it passes: implement B1k / B5 | Combine the kNN batch alarm into `FamiliarityRecorder` / the alarm rule (no recalibration after updates: d1 does not depend on the model); move registry arms from `planned` to `implemented`; tests | 0.5–1 day | — | Pass + owner approval |
| 5. If it passes: run | A new deployment on the new commit. B1k vs B1 (S0, S1 folds); B5 vs B4 (S0 seeds 42–44 with the gate setting `continue`, as in `e5-retraining-s0`; S1 admitted folds). Same workloads, initial models (check `reproducibility.model.sha256`), label plans and settings. B1 and B4 are re-run on the same commit and instances for cost comparisons; quality is compared with E5 only if the model sha matches | — | ≈16–20 cells, ≈2–3 nh on 3 × m7i-flex.large: ≈$0.6 expected, ≈$2.5 worst | Within the $35 authorization |

Report three outcome categories separately (register `outcome_categories`). Do not let any of these steps delay the
approved runs, and never relax `holdout_null_max_factor` to admit S1.
