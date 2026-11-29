# Final experiments: launch package

One place to review, approve and launch the final evaluation. Branch `integration/final-candidate` (scheduler +
pipeline M5 + retrieval scalability); nothing here has been launched on EC2. Scheduler design and guarantees:
[docs/developer/aws-scheduler.md](../../docs/developer/aws-scheduler.md).

| File | What |
| --- | --- |
| [`inventory.yaml`](inventory.yaml) | Every experiment: comparison, configs, inputs (S3 + SHA-256), topology, limits, repetitions, dependencies, time, cost, outputs, readiness and blocking reasons |
| [`submissions/`](submissions/) | Scheduler submissions: `p0-pipeline.yaml` (E01, E02, E03 engineering, E05), `p0-pipeline-final.yaml` (E03 final; refused until the pre-registration is frozen), `p1-psi-replica.yaml`; `p0-retrieval.yaml` is generated after the binary build |
| [`matrices/`](matrices/) | AWS variants of the pipeline matrices (published workloads by path, `local` executor); regenerate with `tools/make_pipeline_matrices.py` |
| [`aws/`](aws/) | Deployments: `p0-pipeline.yaml` (t3.small + 3 × c7i.2xlarge), `p0-retrieval.yaml` (t3.small + 1 × m7i-flex.large), `p1-psi-c7i4x.yaml`; smoke: [`configs/runner/aws-smoke.yaml`](../runner/aws-smoke.yaml). All `launch_enabled: false` |
| [`tools/retrieval_submission.py`](tools/retrieval_submission.py) | Converts the retrieval workstream's `experiment-inventory.json` into a scheduler submission once `mantis_bench` is built |
| [`preregistration.md`](preregistration.md) | What must be decided before `purpose: final` runs, and how to freeze it |

## Summary

| Priority | Experiments | Jobs | Readiness |
| --- | --- | --- | --- |
| Smoke | S0 scheduler smoke | 10 | **ready for approval** (verified locally; never run on EC2) |
| P0 | E01 baselines, E02 PSI aggregation (B0/B1/B1m 1-2-4), E03 engineering, E05 overhead | 117 | ready after the smoke |
| P0 | E03 final retraining/gate | 12 | needs the frozen pre-registration (the pipeline refuses until then) |
| P0 | R1/R2 retrieval scalability (447K–5M), R3 memory caps | 32 | needs the `mantis_bench` AMD64 build (≈5 min, Docker); data published (`w40full-r1`) |
| P0 | E02d Spark B1d | — | blocked: pipeline refuses B1d; Spark contract not committed |
| P1 | P1-PSI replica (c7i.4xlarge), R4 batch windows, more repeats | 86 + | ready after smoke / needs build |
| P1 | retraining vs TRAIN size, online-phase memory caps | — | blocked: data not built; container executor not provided |
| P2 | R7 diagnostics, perf counters, retrieval-integrated arms (B1k/B5) | 2 + | needs build / blocked (implementation, `retrieval_calibration` admission) |

**Topology.** Static: one coordinator (t3.small) + fixed workers. P0 pipeline on 3 × c7i.2xlarge (8 vCPU / 16 GiB;
E02 needs 5 CPUs per job): each comparison pinned to one worker (E02 → w1, E01 → w2, E03 + E05 → w3) so compared
cells share hardware. Retrieval on 1 × m7i-flex.large, the type of the verified 447K run. B1m's 1/2/4 "workers" are
processes inside one job; no experiment here is distributed across instances.

**Time and cost** (on-demand us-east-2, price snapshot 2026-11-01; estimates, not bills):

| Deployment | Expected wall | Expected cost | Maximum (timebox) | Ceiling in config |
| --- | --- | --- | --- | --- |
| Smoke | ~15 min | ~$0.05 | 65 min, $0.29 | $1 |
| P0 pipeline | ~60 min | ~$1.2 | 185 min, $3.98 | $5 |
| P0 retrieval | ~100 min | ~$0.25 | 305 min, $0.94 | $2 |
| P1 PSI replica | ~60 min | ~$0.8 | 155 min, $2.19 | $3 |
| **Total P0 + smoke** | | **~$1.5** | **$5.21** | |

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

**5b. Build the retrieval binary and generate its submission** (needed for R1–R4/R7):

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
  --out configs/final-experiments/submissions/p0-retrieval.yaml --blocks R1/R2,R3      # add R4,R7 for P1/P2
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

**7. Additional (P1) experiments:** `p1-psi-c7i4x` exactly like step 6. Into a running deployment (within its fixed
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
| Not established | EC2 bootstrap and guest scripts, instance-profile credentials, systemd on EC2, expiry delivery, self-termination, EC2 timings |

## Decisions for the owner

1. Approve the smoke budget ($1 ceiling, ~$0.05 expected) and the run-scoped expiry setup: per run, two new IAM
   roles (`<run>-expiry-exec`: terminate only instances tagged with this run; `<run>-expiry-scheduler`: invoke only
   this run's function version) and one Lambda; deleted by `cleanup --expiry-teardown`.
2. Instances reuse the existing security group `sg-043ed1ba115c6fa1b` (`cse542-spark`, unchanged; it also allows
   SSH from anywhere, but no key pair is attached) and instance profile `cse542-ec2` (S3 on the bucket only).
3. Approve the P0 budgets ($5 pipeline, $2 retrieval ceilings) after the smoke.
4. Freeze the pre-registration ([`preregistration.md`](preregistration.md)) before E03 final; the S1 calibration
   currently fails the proposed admission rule.
5. Choose the retrieval path: the scheduler (`aws/p0-retrieval.yaml`, uniform evidence) or the retrieval
   workstream's own verified launcher (`configs/mantis-aws-scalability.yaml`).
6. Instance choices: c7i.2xlarge for PSI (SMT caveat; P1 replica on c7i.4xlarge) and m7i-flex.large for retrieval
   (flex instances do not guarantee sustained full CPU; m7i.large is the non-flex alternative at $0.1008/h).
