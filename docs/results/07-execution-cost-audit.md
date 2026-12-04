# AWS execution, cost, failures, audit and limitations

## Resource usage and cost

Table: [`tables/aws_costs.csv`](tables/aws_costs.csv) (per-instance rows: `aws_costs_instances.csv` in the published
package). Estimate = instance lifetime × the launch record's hourly price (on-demand compute + gp3 root volume + public
IPv4, us-east-2). Lifetimes come from CloudTrail `RunInstances`; 25 of 26 instances shut down from inside (no
`TerminateInstances` event), so their end is the deployment's `finished_at` + 2 min. Billing is under Free-plan credits.
**This is an estimate, not an invoice.**

| Deployment | Purpose | UTC (launch → finished) | Instances | Node-hours | Est. cost | Ceiling |
|---|---|---|---|---|---|---|
| final-systems-p0-202611300248 | E1, E2b B0/B1, E4, E6, E7 | 02:49 → 04:27 | 4 | 6.64 | $0.58 | $2.3 |
| final-retraining-202611300250 | E5, E2b B3/B4, E6/E4b retraining, E7 | 02:51 → 04:34 | 4 | 6.97 | $0.61 | $3.7 |
| final-p1-202611300251 | E2a, E4b, E4 S1 familiarity | 02:52 → 05:35 | 3 | 8.23 | $0.67 | $2.4 |
| final-retrieval-202611300321 | R1–R4, R7 (relaunch) | 03:21 → 05:40 | 2 | 4.70 | $0.32 | $1.0 |
| final-spark-202611300500 | P2 Spark (rerun) | 05:01 → 05:16 | 5 | 1.40 | $0.13 | $1.8 |
| final-retrieval-202611300247 | failed: staging bug | 02:48 → 03:06 | 2 | 0.66 | $0.05 | $1.0 |
| final-spark-202611300428 | failed: multi-host input | 04:29 → 04:36 | 5 | 0.75 | $0.07 | $1.8 |
| final-retrieval-202611300242 | rejected: m7i.large not Free-plan eligible | 02:43 | 1 | 0.03 | < $0.01 | — |
| **Total** | | **02:43 → 05:42 (≈ 3 h wall)** | **26** | **29.4** | **≈ $2.42** | $35 authorized |

S3 request cost for the Spark staging is ≈ $0.005 in total ([`tables/aws_costs_s3.csv`](tables/aws_costs_s3.csv)).
After collection: **0 instances, 0 volumes, 0 schedules, 0 run Lambdas/roles, 0 run security groups** remained
(checked 2026-11-30 05:45 UTC).

## Failures and recoveries

| Issue | Class | Effect | Recovery | Evidence |
|---|---|---|---|---|
| `readelf` missing on workers; binary staging failed | infrastructure / software | all 43 retrieval jobs `infrastructure` | ELF header check in Python (`18fd13d`); retrieval relaunched, 43/43 verified | [execution handoff §6a](../plans/final-evaluation-handoff.md#6a-monitoring-log-2026-11-30-from-0258-utc) |
| In-process `memory_budget_enforced` read the host cgroup | reporting bug | 16 completed budget cells marked `failed` | Cap enforcement verified from the job envelope (slice `memory.max`, no swap, no OOM); `envelope_verified`; no rerun | same; `experiments/reverify_budget.py` |
| Spark executors could not read the primary's local store | implementation gap | both P2 cells `failed` | S3 staging (`b9976e7`), regression test, local end-to-end check; 2 cells rerun, verified | [06](06-distributed-spark.md#implementation-failure-and-fix) |
| B3 OOM at every cap ≤ 1,024 MiB | experimental result | no completed B3 budget cell | Investigated (refit transient, no leak); not re-run | [02](02-systems.md#e2b-memory-frontier) |
| S1 fold 2 failed drift admission | pre-registered refusal | B3/B4u/B4 refused, 5 B2r blocked | none (never re-run under another rule) | [04](04-retraining.md#drift-admission-pre-registered-enforced) |

Post-hoc analysis fixes (no experiment re-run): the published table package was rebuilt as **v2** because v1's
`gate_rejected_insufficient` was always 0 (the coordinator logs those decisions as `insufficient evidence: …`) and
v1 kept the retrieval harness's −1 "not measured" sentinel as a number in R4 `single_p50_ms`. v1 remains in S3,
unchanged, and is superseded.

## Final audit

[`tables/audit_status_counts.csv`](tables/audit_status_counts.csv) and
[`tables/audit_identity_checks.csv`](tables/audit_identity_checks.csv) (full per-cell list: `manifests/matrix_audit.csv`
in the package). **349 unique pipeline inventory cells + one extra probe job + 44 retrieval jobs = 394 rows**.
`B0-ccde1fa5abea` has both a regular 192 MiB job and the explicitly labelled 128 MiB OOM probe. Of the 394
rows, 250 were in the executed comparison (including refusals and blocked jobs); 144 were deferred or not run.

| Status | Cells / jobs |
|---|---|
| ok (verified or envelope-verified) | 218 |
| observed negative (OOM 21, refused 6, blocked 5) | 32 |
| deferred (E3 aggregation, Free plan) | 108 |
| not run by design (native pipeline backends 25, Spark gangs outside P2-minimal 10, R7-perf 1) | 36 |
| missing / invalid / unexpected | **0** |

`expected_negative` is the published audit category for **any** OOM, refusal or blocked dependency, not a
prediction for that cell (`experiments/final_audit.py`). In particular B3 OOM at 768–1,024 MiB exceeded the
pilot expectation. Zero `unexpected` is an inventory/accounting result.

Identity checks (15/15 pass): one workload id per spec across all workers; identical prediction traces across E1
ingestion strategies and E7 instrumentation levels; byte-identical `familiarity_d1` across Rk repeats. Every collected
file was verified against its attempt's SHA256SUMS and the verdict's manifest hash. Model pickles differ across
workers for the same training key while predictions are identical, so model identity is checked by
`prediction_digest`, not `model.sha256`.

## Test-suite status

`python3 -m unittest discover -s tests` (macOS ARM64 development machine, root uv environment with all groups):
before the final fixes, 630 tests ran and **7 failed** (3 failures, 4 errors; 31 skipped). These 7 were already failing
before the uv migration and the reproduction tooling. The drift suite (`python3 drift_detection/test_drift_psi.py`)
passes 20/20. Four of the seven were stale or order-dependent **tests**, fixed by test-only changes. Three are
documented here as observations on that machine.

| Test | Cause | Resolution | Affects experimental validity? |
|---|---|---|---|
| `test_psi_dev.SparkEqualsSequential` and `test_spark_psi.SparkVariantsEqualSequential` (2 errors) | **Order-dependent.** Spark copies its session conf into JVM system properties, and the py4j JVM outlives `spark.stop()`. After the B1d local-mode test in `test_psi_aggregation` (which enables a Spark event log in its temp dir), every later `SparkSession` in the same test process inherits `spark.eventLog.dir` pointing at the deleted directory and fails to start. Each passes when run alone. | **Fixed (test only):** the B1d test clears `spark.eventLog.enabled` / `spark.eventLog.dir` from the JVM on cleanup. Verified: the sequence fails without the fix (2 errors) and passes with it (21 tests). | **No.** Every AWS job is its own process with a fresh JVM, and its event-log directory belongs to that run. The engine code is unchanged. |
| `test_retraining.test_m4_arms_through_the_runner` (failure) | **Stale expectation.** The test asserted that a `purpose: final` run is refused because "the pre-registration is not frozen". It read the real register, which has been frozen since the final evaluation (`status: frozen`, 2026-11-30). | **Fixed (test only):** the refusal is now checked against a temporary draft register, and the real frozen register must admit final runs. | **No.** The guard works as intended; the final runs were correctly admitted. |
| `test_aws_contract.test_experiment_wrappers_write_to_output` (failure) | **Classification.** The legacy `aws_run.sh` contract requires job wrappers in `scripts/` to honor `$OUTPUT`. `spark_gang_primary.sh` / `spark_gang_member.sh` are B1d gang helpers started by the scheduler (results collected from scheduler attempts), not `aws_run.sh` jobs. | **Fixed (test only):** both are listed in the test's `NOT_JOBS`, like `test`, `cache`, `report`. | **No.** |
| `test_aws_contract.test_scripts_are_executable_in_git` (failure) | `scripts/ec2/runner-guest.sh` was tracked as 100644. | Corrected to 100755 in the separate review commit `d68dd93`; script bytes unchanged. | **No.** Campaign bootstrap invoked it through `bash`. |
| `test_retrieval_scaling.ScalingTest` (2 errors) | **Resource admission.** `experiments/retrieval_scaling.verify` calls the benchmark's host guard, which refuses to start unless 4.5 GiB of memory is available (4 GiB host reserve + one 512 MiB retrieval process). The development machine had 4.19 GiB available when the suite ran. | **Documented, not changed.** The guard is deliberate: it protects the machine, and the reserve must not be overridden. The tests pass on a host with ≥ 4.5 GiB free. | **No.** The guard applies to local benchmark runs; the AWS retrieval jobs ran under their own cgroup caps and all completed arms are exact. |

| Snapshot / host | Tests counted | Passed | Skipped | Failures or errors |
|---|---:|---:|---:|---:|
| Post-campaign macOS ARM64 report | 633 | 599 implied | 31 | 3 (mode and two resource refusals) |
| Mythos pre-fix Linux audit | 633 | 596 | 36 | 1 (mode) |
| Review, macOS 15.8.3 arm64, Python 3.12.0, after mode fix | 633 | 596 | 37 | 0 |

The historical Mac prose said “602 pass”; 602 is the non-skipped count including the three unsuccessful
tests. A full original log is not attached. Skips depend on host and installed tools; Linux skip identities were
not verified. On the review host the separate PSI suite passed 20/20 and the AWS contract tests passed 8/8.

## Remaining limitations and missing evidence

- **Not evaluated:** E3 single-host aggregation comparisons (deferred) and therefore any Spark speedup vs sequential;
  B1k / B5 (retrieval calibration not run); native retrieval backends inside the pipeline; FAISS vs native.
- **External validity:** one week of one dataset (CESNET-TLS22 XS), synthetic within-day order, injected S1 drift, a
  single model family, CATEGORY task; S1 has one seed per fold.
- **Measurement boundaries:** closed-loop latency (no queueing); raw reads likely page-cache warm; host-wide network
  counters; per-node Spark peaks not simultaneous; m7i-flex does not guarantee sustained CPU (steal ≤ 0.06 s and
  throttling in 1 of 103 sampled early jobs, so not a material effect here).
- **Statistics:** small-n t-intervals (n = 3–5) can extend beyond physical bounds (e.g. a negative memory bound) and are
  reported as computed; E7 retraining levels and E2b caps are n = 1.
- **Register text vs run:** the register expected S1 fold 0 to fail admission (15%, earlier pilot); in the frozen run
  fold 0 passed (3.5%) and fold 2 failed (9.0%). Fold 4 passed on the point rate (7.0%) although its Clopper–Pearson
  upper bound (10.7%) exceeds the limit; the CP rule was not part of the frozen admission.
- **Retrieval memory vs forest capacity** (E4b) are separate measurements; combining them is a projection.
- **Timing and safety:** high combined alarm rates saturated the S0 cooldown; three S1 B3 folds suspended.
  Neither timing nor suspension's quality effect was isolated. The oracle lacked later post-onset labels.
  Tenure accuracy does not certify macro-F1 or per-class safety ([04](04-retraining.md)).
- **Sampling:** the E5 intervals resample batches within the seven observed days; S1 has one seed per fold.
  The S0 familiarity interval has only seven day clusters. Repeating identical workloads on three hosts does
  not supply three independent traffic samples.
- **Cost** is an estimate from lifetimes and list prices, not billing data.
