# Final experiments: launch package

One place to review, approve and launch the final evaluation. Branch `integration/final-candidate`: scheduler
(`infra/aws-pipeline-runner@e03ef97`) + pipeline M5/M6 code (`refactor/pipeline-ablation@004e64d`) + retrieval final
milestone (`experiment/aws-mantis-bitmap-integration@17d07e2`) + native retrieval adapters
(`integration/retrieval-backends@4c838b9`). Nothing here has been launched on EC2. Scheduler design and guarantees:
[docs/developer/aws-scheduler.md](../../docs/developer/aws-scheduler.md).

| File | What |
| --- | --- |
| [`inventory.yaml`](inventory.yaml) | Every experiment: comparison, configs, inputs (S3 + SHA-256), topology, limits, repetitions, dependencies, time, cost, outputs, readiness and blocking reasons |
| [`submissions/`](submissions/) | Scheduler submissions: `p0-pipeline.yaml` (E01, E02, E03 engineering, E05), `p0-pipeline-final.yaml` (E03 final; refused until the pre-registration is frozen), `p1-psi-replica.yaml`, `p1-m6.yaml` (E06 FAISS familiarity recording, Spark local-mode B1d); `p0-retrieval.yaml` is generated after the binary build |
| [`matrices/`](matrices/) | AWS variants of the pipeline matrices (published workloads by path, `local` executor); regenerate with `tools/make_pipeline_matrices.py` |
| [`aws/`](aws/) | Deployments: `p0-pipeline.yaml` (t3.small + 3 × c7i.2xlarge), `p0-retrieval.yaml` (t3.small + 1 × m7i.large), `p1-psi-c7i4x.yaml`, `p1-m6.yaml` (t3.small + 1 × c7i.2xlarge); smoke: [`configs/runner/aws-smoke.yaml`](../runner/aws-smoke.yaml). All `launch_enabled: false` |
| [`tools/retrieval_submission.py`](tools/retrieval_submission.py) | Converts the retrieval workstream's `experiment-inventory.json` (44 jobs) into a scheduler submission once `mantis_bench` is built; escapes harness placeholders (`{arm_dir}`), gives each job the whole 2-vCPU worker, verifies with [`tools/verify_retrieval_cell.py`](tools/verify_retrieval_cell.py) |
| [`tools/verify_retrieval_cell.py`](tools/verify_retrieval_cell.py) | Strict verify step of a retrieval job: every arm's record present; exact (uncapped) or exact-or-killed-by-its-own-cap (R3) |
| [`preregistration.md`](preregistration.md) | What must be decided before `purpose: final` runs, and how to freeze it |

## Summary

| Priority | Experiments | Jobs | Readiness |
| --- | --- | --- | --- |
| Smoke | S0 scheduler smoke | 10 | **ran on EC2** 2026-11-30 (`runner-smoke-202611300102`): 9/10 expectations met, OOM probe under-sized (fixed); evidence `experiments/pipeline-runner/evidence/aws_smoke_20261129/` |
| P0 | E01 baselines, E02 PSI aggregation (B0/B1/B1m 1-2-4), E03 engineering, E05 overhead | 117 | ready after the smoke |
| P0 | E03 final retraining/gate | 12 | needs the frozen pre-registration (the pipeline refuses all 12 until then) |
| P0 | R1/R2 retrieval scalability (447K–5M, 24), R3 memory caps 128–2048 MiB (10) | 34 | needs the `mantis_bench` AMD64 build (≈5 min, Docker); data published (`w40full-r1`) |
| P1 | E06 M6: FAISS familiarity recording Rk vs R0 (27), backend swap check (2), Spark local-mode B1d vs B0/B1 (30) | 59 | ready after the smoke; pending the pipeline workstream's M6 evidence |
| P1 | P1-PSI replica (c7i.4xlarge), R4 batch windows (8), more repeats | 86 + | ready after smoke / needs build |
| P1 | retraining vs TRAIN size, online-phase memory caps | — | blocked: data not built; container executor not provided |
| P2 | R7 diagnostics (2), perf counters | 2 + | needs build / blocked (implementation) |
| — | E02d multi-instance Spark B1d; end-to-end native retrieval in the pipeline; B1k/B5 (familiarity alarms/retraining) | — | blocked: no gang wrapper for `pipeline.bench`; no persistent native session (per-batch reload/rebuild); `retrieval_calibration` not passed |

**Topology.** Static: one coordinator (t3.small) + fixed workers. P0 pipeline on 3 × c7i.2xlarge (8 vCPU / 16 GiB;
E02 needs 5 CPUs per job): each comparison pinned to one worker (E02 → w1, E01 → w2, E03 + E05 → w3) so compared
cells share hardware. Retrieval on 1 × m7i.large (non-flex; owner decision). B1m's 1/2/4 "workers" are
processes inside one job; no experiment here is distributed across instances.

**Time and cost** (on-demand us-east-2, price snapshot 2026-11-01; estimates, not bills):

| Deployment | Expected wall | Expected cost | Maximum (timebox) | Ceiling in config |
| --- | --- | --- | --- | --- |
| Smoke | ~15 min | ~$0.05 | 80 min, $0.33 | $1 |
| P0 pipeline | ~60 min | ~$1.2 | 185 min, $3.98 | $5 |
| P0 retrieval (m7i.large) | ~100 min | ~$0.26 | 305 min, $0.96 | $2 |
| P1 PSI replica | ~60 min | ~$0.8 | 155 min, $2.19 | $3 |
| P1 M6 (FAISS, Spark local) | ~120 min (no M6 timings yet) | ~$0.8 | 245 min, $1.86 | $2 |
| **Total P0 + smoke** | | **~$1.5** | **$5.27** | |
| **Total P0 + P1 + smoke** | | **~$3.1** | **$9.32** | |

Expected walls use measured local cell times (B1m 400K median 27 s, B4 100K 86 s, ...) plus ~8 min boot
(packages, environment); EC2 speed is confirmed only by the smoke.

## Inputs (all published, SHA-256 pinned in the submissions)

| Input | S3 recipe | Recipe SHA-256 |
| --- | --- | --- |
| S0 10K (smoke) | `datasets/cesnet-tls22/v1/pipeline/3f522bc2…/recipe.json` | `9d7edfd1…` |
| S0 100K | `…/pipeline/165ae9a9…/recipe.json` | `d649c1e6…` |
| S1 100K | `…/pipeline/ca30e791…/recipe.json` | `c7d2b0a5…` |
| S0 400K, batches of 500 | `…/pipeline/5fefe5a7…/recipe.json` (published 2026-11-29) | `4511d1ba…` |
| S0 400K, batches of 5,000 | `…/pipeline/023aa715…/recipe.json` (published 2026-11-29) | `0218f03d…` |
| Retrieval w40full-r1 447K / 1M / 2M / 5M | `…/familiarity/fold0/w40full-r1/<rows>/recipe.json` | `a647a00a…` / `c7fac4ca…` / `082f38bd…` / `7331a3b2…` |

All under `s3://cse542-g15/`. The two 400K workloads were content-verified (`manifest.verify(content=True)`) before
publication with the retrieval workstream's `repository.py`, and restored through the scheduler's staging with
identical `content_id`s.

## Results layout

`s3://cse542-g15/results/pipeline_runner/<run id>/`: `deployment/` (settings, launch record), `queue/`, `plans/`,
`attempts/<job>/<k>/files/...` (raw cell directories, logs, resource samples) + `SHA256SUMS`, `reports/`,
`verdicts/`, `output/plans/<plan sha>/` (`report.md`, `jobs.csv`, `summary.json`, `aggregate/` from
`pipeline.bench aggregate`, `SHA256SUMS`, `terminal.json`), `output/terminal.json`, `logs/`. Local launch ledger:
`results/aws-runner/<run id>/` (ignored by Git; keep it).

## Runbook

Run from the repository root of the commit you approve, with the runner environment (Python 3.12 + the pins in
`configs/runner/requirements-guest.txt`; on this Mac: `PY=~/data/pipeline-runner/venv-mac/bin/python`) and
`export AWS_PROFILE=cse542 AWS_REGION=us-east-2`. `A="$PY -m scheduler.aws"`.

**1. Review the proposed settings.** `inventory.yaml`, [`preregistration.md`](preregistration.md),
`docs/plans/m4-experimental-settings.md`, the matrices in `matrices/`, the deployment configs in `aws/`.

**2. Validate inputs and configurations** (no AWS changes):

```sh
git status --short                                   # must be empty
for s in configs/runner/smoke-plan.yaml configs/final-experiments/submissions/p0-pipeline.yaml \
         configs/final-experiments/submissions/p0-pipeline-final.yaml configs/final-experiments/submissions/p1-psi-replica.yaml; do
  $PY -m scheduler plan $s --out results/plan-$(basename $s .yaml).json --python $PY; done
$PY -m unittest tests.test_scheduler tests.test_scheduler_aws tests.test_scheduler_pipeline
```

**3. Dry run** (read-only checks + `RunInstances --dry-run`; creates nothing):

```sh
$A --config configs/runner/aws-smoke.yaml --run-id runner-smoke-$(date -u +%Y%m%d%H%M) --python $PY dry-run
$A --config configs/final-experiments/aws/p0-pipeline.yaml --run-id p0-pipeline-dry --python $PY dry-run
```

**4. Approve and launch the smoke test.** Copy the config, set `launch_enabled: true` in the copy only, pick a new
run id, create the run-scoped expiry function and roles (new IAM roles + Lambda; nothing existing is modified),
launch detached, and disconnect:

```sh
ID=runner-smoke-$(date -u +%Y%m%d%H%M)
sed 's/launch_enabled: false/launch_enabled: true/' configs/runner/aws-smoke.yaml > results/approved-smoke.yaml
$A --config results/approved-smoke.yaml --run-id $ID --python $PY expiry-setup --authorized-run-id $ID
$A --config results/approved-smoke.yaml --run-id $ID --python $PY launch --authorized-run-id $ID
```

**5. Verify the smoke results** (after ~15–20 min):

```sh
$A --config results/approved-smoke.yaml --run-id $ID status
$A --config results/approved-smoke.yaml --run-id $ID collect --full     # verifies every manifest + cleanup check
$A --config results/approved-smoke.yaml --run-id $ID cleanup --expiry-teardown   # after both instances terminated
```

Accept the smoke if: `output/terminal.json` status `completed`; the plan report shows 7 verified, 2 refused (B1k),
1 `oom` probe, every expectation met; 2 coordinator incarnations; both instances `terminated`, no volumes, schedules
gone (the cleanup check); job envelopes report `backend: systemd` and cgroup peaks.

**5b. Build the retrieval binary and generate its submission** (needed for R1–R4/R7). Build from the exact commit
you approve (the Rust source `rust/flow_index` is identical to `17d07e2`). The build runs an emulated linux/amd64
Docker build in Colima (≈5 min of VM CPU): do it when no other benchmark runs in the VM. Uploading the binary is an
S3 write (approval):

```sh
O=results/mantis-build-$(date +%s)
# On this Mac the x86-64-v3 self-check needs the standalone emulator (docs/developer/retrieval-scalability.md):
MANTIS_LOCAL_BINFMT=$PWD/../cse542-aws-mantis-bitmap-integration/results/mantis-dev/qemu-x86_64 \
  MANTIS_CONFIG=configs/mantis-aws-scalability.yaml bash scripts/ec2/build/build-and-verify.sh "$PWD" $O --local
SHA=$($PY -c 'import json,sys;print(json.load(open(sys.argv[1]))["executable_sha256"])' $O/build.json)
aws s3 cp $O/mantis_bench s3://cse542-g15/results/pipeline_runner/_artifacts/mantis_bench/$SHA/mantis_bench --checksum-algorithm SHA256
aws s3 cp $O/build.json s3://cse542-g15/results/pipeline_runner/_artifacts/mantis_bench/$SHA/build.json
$PY configs/final-experiments/tools/retrieval_submission.py --binary-sha $SHA \
  --binary-uri s3://cse542-g15/results/pipeline_runner/_artifacts/mantis_bench/$SHA/mantis_bench \
  --out configs/final-experiments/submissions/p0-retrieval.yaml --blocks R1/R2,R3      # 34 jobs; add R4,R7 for P1/P2
$PY -m scheduler plan configs/final-experiments/submissions/p0-retrieval.yaml --out results/plan-p0-retrieval.json --python $PY
git add configs/final-experiments/submissions/p0-retrieval.yaml && git commit -m "Pin mantis_bench $SHA"
```

**6. Launch the essential (P0) experiments** (same pattern; they can run concurrently):

```sh
for D in p0-pipeline p0-retrieval; do
  ID=$D-$(date -u +%Y%m%d%H%M)
  sed 's/launch_enabled: false/launch_enabled: true/' configs/final-experiments/aws/$D.yaml > results/approved-$D.yaml
  $A --config results/approved-$D.yaml --run-id $ID --python $PY expiry-setup --authorized-run-id $ID
  $A --config results/approved-$D.yaml --run-id $ID --python $PY launch --authorized-run-id $ID
done
```

After the pre-registration is frozen and committed: queue the final retraining plan into a **new** P0 pipeline
deployment (submissions cannot extend a running deployment's deadline): add
`configs/final-experiments/submissions/p0-pipeline-final.yaml` to the copy's `submissions` and launch as above.

**7. Additional (P1) experiments:** `p1-psi-c7i4x` and `p1-m6` exactly like step 6. Into a running deployment (within its fixed
deadline): `$A --config results/approved-p0-pipeline.yaml --run-id $ID submit SUBMISSION.yaml` (needs
`idle_shutdown_seconds` > 0 in that deployment, otherwise it terminates when its queue drains).

**8. Status:** `$A --config CFG --run-id $ID status` (instances, job counts by state, worker liveness).

**9. Resume interrupted jobs:** launch a new run of the same submission with `--resume-from
s3://cse542-g15/results/pipeline_runner/<old run id>`: verified jobs with identical ids on the same instance types
are imported (re-verified, not re-executed); failed or missing ones run again.

**10. Cancel and clean up:** `$A --config CFG --run-id $ID cancel` (running jobs finish, nothing new starts, the
cluster terminates itself). Force: `$A --config CFG --run-id $ID cleanup --expiry-teardown` (terminates only this
run's instances, confirms volumes are gone, deletes this run's schedules, Lambda and roles).

**11. Retrieve results:** `$A --config CFG --run-id $ID collect --full` → `results/aws-runner/<id>/collected-*/`
(per-plan `report.md`, `jobs.csv`, `aggregate/`, every verified attempt). Raw: `aws s3 sync
s3://cse542-g15/results/pipeline_runner/$ID/ results/aws-runner/$ID/raw/`.

## Verification

Evidence: `experiments/pipeline-runner/evidence/local_20261129/`.

| Check | Result |
| --- | --- |
| Scheduler unit + deployment tests (`tests/test_scheduler*.py`) | 22 pass; on the integration candidate 67 pass together with `test_bench_runner`, `test_psi_aggregation`, `test_retraining`, `test_mantis_orchestration`; `drift_detection/test_drift_psi.py` 20/20 |
| Pipeline-backed local smoke (real `pipeline.bench`, S0 10K staged from its S3 recipe) | on the scheduler branch and on the candidate (`d2a48ef`, plan `64d80174…`): 10/10 expectations met; coordinator crash injected and resumed; `collect --full` verified (`experiments/pipeline-runner/evidence/integration_20261129/`) |
| Plans built from the candidate (deterministic) | smoke `64d80174…` (10 jobs), P0 pipeline `d0b6f979…` (117), P0 final `20cd1d50…` (12, all refused while the pre-registration is draft), P1 replica `08ac6b11…` (78); environment `03c3e3aafa4e9a2a`. Hashes change with any commit |
| AWS dry run of the P0 pipeline deployment | coordinator + 3 × c7i.2xlarge `RunInstances --dry-run` OK; estimate $3.98 max |
| Linux systemd/cgroup v2 (Ubuntu 24.04 VM, systemd 255 = EC2 AMI) | 9/9: exact 200 MiB peak, busy/idle CPU, CPUQuota throttling, child OOM, timeout, io.stat, nested-scope memory and OOM in the job slice, escaped daemon killed; toy deployment with the systemd worker |
| Real S3 protocol (toy jobs, Mac processes) | conditional writes, checksummed uploads, listing, verification; found and fixed a listing bug |
| AWS read-only preflight + `RunInstances --dry-run` (smoke config) | both instances OK (AMI x86_64, subnet AZ, offerings, SG, instance profile) |
| Final integration (2026-11-29, this candidate) | 115 focused tests pass (88 scheduler/pipeline/retrieval regressions, 1 skip: Spark local mode needs PySpark + Java; 27 retrieval adapter, interchange and launch-tool tests); `drift_detection/test_drift_psi.py` 20/20 |
| Native ↔ FAISS ↔ oracle interchange (`tests/test_retrieval_interchange.py`, `mantis_bench` built natively from this commit) | five native backends, `exact_scan` and three FAISS variants give identical d1 and tie-inclusive votes and oracle-exact cells (missing, out-of-vocabulary, heavy ties); only difference: no-valid-feature queries (distance 0 vs refused / d1 = -1) |
| Nested per-phase cap (systemd 255 VM) | a phase killed by its own lower cap inside the job slice → job `exited`, `nested_oom_kills` 1 (slice `memory.events` oom_kill 1 but `.local` oom 0: the previous rule would have marked every R3 job `oom`); slice limit fired → `oom` |
| Plans from this candidate | smoke 10 (2 expected refusals), P0 pipeline 117, P0 final 12 (all refused: draft pre-registration), P1 replica 78, P1 M6 59, retrieval 44 (placeholder binary); hashes change with every commit |
| AWS dry runs (read-only) | P0 pipeline (4 instances, max $3.98) and P1 M6 (2 instances, max $1.86): `RunInstances --dry-run` OK |
| EC2 smoke (3 launches; [evidence](../../experiments/pipeline-runner/evidence/aws_smoke_20261129/README.md)) | two guest bugs found and fixed (`HOME`, `scheduler env` stdout); run 3 end to end: 8 verified + 2 refused, dependency, coordinator crash + resume, systemd `memory.max`/`cpu.max` and cgroup peaks, self-termination, verified collect, complete cleanup |
| AMD64 `mantis_bench` | built from clean `1c7cad4`, byte-identical to the verified `eca94058…`; uploaded with SHA-256 checksum; submissions `p0-retrieval.yaml` (34) and `p1-retrieval.yaml` (10) pinned |
| Not established | an OOM kill classified `oom` on EC2 (VM only), expiry delivery, multi-node gangs, EC2 timings of the final matrices |

## Known scheduler risks (independent pre-launch review, 2026-11-29; no blocker found)

Fixed in configuration: `finalize_reserve_seconds` 900 (was 300 = `worker_stale_seconds`, so a worker lost on the
last admissible job was detected only at the deadline, ~60 s before the guest poweroff); P1 M6
`attempt_allowance_seconds` 1800 (its first job builds the pyspark/faiss environment and installs the JRE); smoke
timebox 75 min (jobs must now start by deadline − reserve − runtime − allowance). Open, watch in the smoke:

- **Coordinator crash-loop on unexpected exceptions** (only test faults are caught; supervise restarts 5× then the
  coordinator powers off without `output/terminal.json`; workers exit after 20 min of silence). Results already
  verified stay on S3 and are importable with `--resume-from`; `collect` needs the terminal record. Do not pass
  `--resume-from` URIs the instance profile cannot read.
- **Slow non-execution phases** (environment build, staging, upload) count against `attempt_allowance_seconds` +
  `worker_stale_seconds` (1,200 s; 2,100 s for M6); beyond that a healthy attempt is declared `lost` and its retry
  may queue behind it. Check `environment_s` / `staging_s` in the smoke report.
- **Cloud expiry delivery is not observable** (no Lambda log permissions, no dead-letter queue); in a normal run the
  guest timer terminates first, so the smoke cannot prove the backstop.
- A crashed worker's still-running transient unit is not stopped on worker restart; a coordinator-side
  `pipeline.bench verify` failure is classified `corrupt` (retried once); coordinator environment/verify/aggregate
  steps have no timeout.
- `t3.small` coordinators use unlimited CPU credits (surplus not in the estimate); P1 M6 has $0.14 headroom.
- Partial launch: if a worker's `RunInstances` fails, later workers are not launched and the run continues
  short-handed; run `cleanup --expiry-teardown` for that run id after any failed `expiry-setup` or `launch`.
- The instance profile can write anywhere in the bucket; create-only is enforced by the scheduler code, not IAM.

## Decisions for the owner

1. Approve the smoke budget ($1 ceiling, ~$0.05 expected) and the run-scoped expiry setup: per run, two new IAM
   roles (`<run>-expiry-exec`: terminate only instances tagged with this run; `<run>-expiry-scheduler`: invoke only
   this run's function version) and one Lambda; deleted by `cleanup --expiry-teardown`.
2. Instances reuse the existing security group `sg-043ed1ba115c6fa1b` (`cse542-spark`, unchanged; it also allows
   SSH from anywhere, but no key pair is attached) and instance profile `cse542-ec2` (S3 on the bucket only).
   **No inbound rule is needed** for any submission here (all traffic is outbound; no `nodes > 1` job). Recommended
   but needs your approval (it creates a resource): a new group with no inbound rules (a self-referencing rule only
   for future gang jobs) and `security_group` pointed at it; the open SSH rule is still reachable via EC2 Instance
   Connect for principals allowed to push keys.
3. Approve the P0 budgets ($5 pipeline, $2 retrieval ceilings) after the smoke.
4. Freeze the pre-registration ([`preregistration.md`](preregistration.md)) before E03 final; the S1 calibration
   currently fails the proposed admission rule.
5. Choose the retrieval path. Recommended: the scheduler (`aws/p0-retrieval.yaml`): same harness and exactness
   rules, plus cgroup-exact job peaks, per-phase caps inside the job slice (now classified correctly), strict
   verification, resume and one results layout. Fallback: the retrieval workstream's own launcher
   (`configs/mantis-aws-scalability.yaml`, builds the binary natively on the instance; same harness).
6. **Decided 2026-11-29:** retrieval runs through the scheduler on m7i.large. Instance choices: c7i.2xlarge for PSI
   (SMT caveat; P1 replica on c7i.4xlarge); retrieval formerly m7i-flex.large (flex instances do not guarantee sustained full CPU; m7i.large is the non-flex alternative at $0.1008/h; the
   earlier EC2 retrieval numbers came from a flex instance and a build without `-Ctarget-cpu`, so they are not a
   matched baseline either way).
7. Whether to run P1 M6 (E06) before the pipeline workstream commits its M6 engineering evidence.
