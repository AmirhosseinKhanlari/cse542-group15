# Reproducibility: three independent AWS campaigns

**Verdict.** The full executed matrix was run three times on fresh AWS instances (250 jobs per campaign). Every
prediction digest, job outcome and paired claim category reproduced. One nested retrieval-arm status differed.
Performance numbers moved from run to run on different instances
(different hosts) of the same instance type and CPU. Ratios measured within one deployment moved much less than
absolute throughput. Two numbers are **not robust** and must be reported as ranges: the E7 L1 instrumentation
overhead and absolute B0 throughput.

The acceptance criteria were written and committed before any reproduction result existed
([reproducibility protocol](../plans/reproducibility-protocol.md)); the analysis later extended the tier-C
frontier exception to one tier-A comparison. Execution log:
[reproducibility progress](../plans/reproducibility-progress.md).

## Campaigns

| | Run 1 (reference) | Run 2 | Run 3 |
|---|---|---|---|
| Implementation | `78cd301` (+ `18fd13d` retrieval, `b9976e7` Spark fixes) | `dc335cc` (tag `repro-launch-v2`) | the same `dc335cc` |
| Environment | archived top-level pins (`configs/archive/environments/requirements-guest-m6.txt`) | `uv.lock` (identical top-level pins, transitive versions locked) | the same `uv.lock` |
| Time (UTC, 2026-11-30) | 02:48–05:42 | 08:12–10:59 | 11:35–14:31 |
| Deployments (incl. recoveries) | 5 (+2 failed, superseded) | 5 | 5 (+1 failed Spark launch, +1 retrieval resume) |
| Instances / node-hours / est. cost | 26 / 29.4 / $2.42 | 18 / 27.8 / $2.30 | 25 / 30.7 / $2.53 |
| Results | `s3://cse542-g15/results/final-evaluation/v2/` | `s3://cse542-g15/results/reproducibility/run-002/` | `s3://cse542-g15/results/reproducibility/run-003/` |

Every campaign rebuilt its own workloads, models, indexes and environments. The only shared inputs are frozen ones,
verified by hash: the XS file, the retrieval recipes and the `mantis_bench` binary. Instance type m7i-flex.large; the
job records name the same CPU in every campaign (Intel Xeon Platinum 8488C, 551/551 pipeline jobs). With an EC2 preflight
($0.03, not independently verified), the historically reported total was ≈ $7.28. The three campaign
estimates themselves sum to **$7.25** (instance lifetimes, not an invoice;
[`tables/repro_costs.csv`](tables/repro_costs.csv)).

## Result by tier

Comparison of all three campaigns, every comparable cell: `python -m experiments.repro_compare` (0 cells missing).

| Tier | What is compared | Result |
|---|---|---|
| A. Deterministic identity | input hashes, workload ids and row identities, PSI histograms and alarm traces, familiarity d1, retrieval exactness, and nested arm status | **1,255 / 1,256 equal** under strict identity. Nested arm status: 214 / 215 identical. Published `pass` includes one post-hoc exception (below) |
| B. Model behaviour | `prediction_digest`, accuracy, macro-F1, deployed versions, retrains, gate decisions | **175 / 175 cells byte-identical in all three runs** (stricter than the ±0.002 tolerance) |
| C. Outcome classes | verified / envelope-verified / OOM / refused / blocked per **job** | **250 / 250 jobs identical** (including the 22 memory-capped pipeline cells eligible for the frontier exception: none flipped) |
| D. Performance | 3,395 cell × metric comparisons | memory reproduces (median deviation 0.1%); timing varies by host (below); 298 flags > 25%, all explained |
| E. Conclusions | the 96 paired claims (category and sign) | **96 / 96 unchanged** |

Tables: [`repro_model.csv`](tables/repro_model.csv) (tier B, per cell),
[`repro_outcome_differences.csv`](tables/repro_outcome_differences.csv) (empty: no tier-C difference),
[`repro_identity_failures.csv`](tables/repro_identity_failures.csv) (the one frontier row),
[`repro_claims.csv`](tables/repro_claims.csv) (tier E), [`repro_summary.json`](tables/repro_summary.json).

**Run 1's environment was not identical, and results still matched.** Run 1 used the archived pins, with transitive
versions not recorded. Runs 2 and 3 used `uv.lock`. Predictions are nevertheless byte-identical, so the uv migration
did not change any model output.

### The frontier observation, and how it relates to 250 / 250

Outcomes are compared at two levels:
- **Jobs (tier C):** 250 / 250 identical is exact. An R3 job runs every retrieval arm under one memory cap. An arm
  killed at the cap is a recorded result inside a **verified** job: job `R3-2000000-B-cap128` is `verified` in all
  three campaigns.
- **Arms nested in retrieval jobs (tier A, check 5):** 215 arm statuses are compared, 50 of them in R3 capped jobs.
  Fourteen of those were killed at their cap in all three campaigns. **One differs:**

R3 (memory caps), FS-B, 2M reference rows, 128 MiB cap, arm `packed`: OOM-killed at the cap in Runs 1 and 2,
completed in Run 3. Uncapped, this arm peaks at 111.5–114.8 MiB in all runs. The cgroup cap must also hold the harness
and the kernel's file cache, so the arm sits on its feasibility boundary. The protocol (tier C) expects such cells to
flip at **job level**: "OOM-killed at the cap … may flip; reported as a frontier observation, not a failure".
Tier A required exact nested statuses. After Run 3, `experiments.repro_compare.nested_frontier` extended the
job exception to nested arms. This is a plausible boundary interpretation, not a preregistered tier-A pass. The row
stays in the table with `equal=False`. **Report:** at 2M rows FS-B, 128 MiB is the boundary for `packed`; the 256 MiB
and 5M-row frontier statements in [03](03-retrieval-and-mantis.md#r3-memory-caps-feasibility-frontier) are unaffected.

## Performance variability

![Median per-cell coefficient of variation across the three campaigns, per family and metric](figures/repro_variability.png)

Median absolute relative deviation from Run 1, over all cells
([`repro_performance_key.csv`](tables/repro_performance_key.csv),
[`repro_variability_by_family.csv`](tables/repro_variability_by_family.csv)):

| Metric group | Run 2 vs Run 1 | Run 3 vs Run 1 | Rows > 25% (Run 2 / Run 3) |
|---|---|---|---|
| Throughput (flows/s, qps) | 5.0% | 9.5% | 10 / 40 of 375 |
| Latency (batch p95, query p50) | 4.8% | 9.7% | 5 / 47 of 330 |
| CPU time, build time | 4.7% | 9.9% | 15 / 41 of 381 |
| **Peak memory** | **0.1%** | **0.1%** | **0 / 1 of 381** |

**Why timing varies.** Each deployment family always runs on the same instances of its deployment, so a family's
timing in a campaign reflects the hosts it landed on:
- In Run 3, the P1 families ran 27–31% slower than in Run 1 (`e2-label-store`, `e4b-train-size-b0`), while the systems
  and S0-retraining families ran 13–17% faster (`e1-ingestion`, `e5-trigger-s0`, `e5-retraining-s0`).
- Run 3's retrieval ran 5–13% slower across the board.
- No cause on the job side shows up: the CPU model is the same, CPU steal is ≈ 0% (median 0.00–0.02%), and the
  memory, outputs and work done are identical.

This is instance-to-instance variability on identical hardware. It is not a regression: Runs 2 and 3 share one
commit and one environment, yet differ from each other by more (median 13–15% for throughput, latency and CPU time)
than either differs from Run 1. The 298 flags are in timing metrics
(297) and one memory metric.

**The memory flag** (B0, S1 fold 3, `e5-retraining-s1`: 482 → 555 → 627 MiB) is page cache, not process memory. The
process's own peak RSS is identical in all three runs (467.4 / 467.0 / 467.4 MB). The difference is file cache
charged to the job's cgroup (39 / 115 / 190 MB at job end), which depends on what earlier jobs on the same worker left
cached.

## Headlines, recomputed per campaign

[`tables/repro_headlines.csv`](tables/repro_headlines.csv) recomputes every headline number of the executive summary
from each campaign's own tables (`python -m experiments.repro_headlines`).

![Each campaign's headline value relative to Run 1, for the headlines that are not identical across campaigns](figures/repro_headlines.png)

Selected rows:

| Headline | Run 1 | Run 2 | Run 3 | CV |
|---|---|---|---|---|
| E4b macro-F1, 20 × 4,096 (fixed 1,024 MiB) | 0.8075 | 0.8075 | 0.8075 | 0 |
| E5 S1 B2 vs B0 Δ macro-F1, min / max over folds | 0.026 / 0.048 | the same | the same | 0 |
| PSI+kNN S0 Δ AUROC | 0.0233 | 0.0233 | 0.0233 | 0 |
| E2b lowest completing cap B0 / B1 / B4 (MiB); B3 | 512 / 512 / 1,024; > 1,024 | the same | the same | 0 |
| R12 5M ck / ck-stream peak memory, FS-A / FS-B | 3.17 / 3.50 | 3.17 / 3.50 | 3.16 / 3.50 | < 0.001 |
| R12 5M rrr peak MiB, FS-B | 218.1 | 218.1 | 218.1 | 0 |
| R12 5M FS-A ck / packed qps | 5.71 | 6.10 | 5.58 | 0.047 |
| R12 5M fastest arm / rrr qps, FS-A / FS-B | 76.5 / 46.4 | 77.9 / 46.1 | 72.0 / 47.2 | 0.041 / 0.013 |
| E4 R0 / Rk throughput (FAISS familiarity cost) | 30.1× | 31.6× | 31.1× | 0.025 |
| P2 Spark 1+3 / 1+1 throughput | 2.16× | 2.15× | 2.09× | 0.018 |
| E1 materialized / raw stream throughput | 3.54× | 3.61× | 4.02× | 0.070 |
| E6 B0 throughput at 250K / 1M / 4M (K flows/s) | 72.0 / 78.8 / 80.3 | 63.5 / 67.0 / 72.8 | 73.7 / 72.4 / 74.7 | 0.05–0.08 |
| **E7 B0 L1 instrumentation overhead** | **6.7%** | **2.3%** | **7.8%** | **0.52** |

**Reading.** Model predictions are exact across campaigns. Memory results and within-deployment ratios (bitmap vs scan, FAISS cost,
Spark scaling) are stable to a few percent. Absolute throughput varies by up to 15% between campaigns, and the E7
overhead varies by a factor of three. The E7 overhead is the difference of two similar throughputs measured in separate
jobs, so host variation dominates it.

## Failures and recoveries during the reproductions

Neither reproduction needed a software fix. Infrastructure failures were recovered by the one resume per deployment
allowed by the protocol, on the same commit:

| Campaign | Deployment | What happened | Recovery |
|---|---|---|---|
| Run 3 | `run003-spark-202611301322` | All 5 instances shut down during bootstrap: the Ubuntu package mirrors returned 503 / connection failures (console logs, 13:23–13:28 UTC); no job started | relaunched as `run003-spark-202611301411b` (2/2 verified); the failed run is marked superseded |
| Run 3 | `run003-retrieval-202611301137` | 42/43 verified; the last queued job `R3-2000000-B-cap512` was `not_run_deadline`. Its 2 h runtime limit plus the reserve did not fit the remaining deployment time on a slightly slower host. The job itself takes 32 s; Runs 1 and 2 reached it just in time | resumed as `run003-retrieval-202611301412r` (42 imported + 1 verified) |

An operational bug in the campaign driver was found and fixed: cleanup ran from the wrong checkout and did not
delete the EventBridge expiry schedules. No compute was running. Cleanup was rerun for all 12 Run 2/3 deployments
(0 instances, volumes, schedules and Lambdas remain). Details are in the progress log.

## Limitations

- **Three campaigns is a small sample.** Coefficients of variation are descriptive; no confidence interval on
  run-to-run variability is claimed.
- **One instance type, one CPU model, one region (us-east-2), one day.** The reproductions show what happens on fresh
  hosts of the same type, not portability across hardware.
- **Runs 2 and 3 share an implementation and environment.** They test determinism and host variability, not
  robustness to library versions. Run 1 adds one environment difference (transitive versions) and still matches
  byte for byte.
- **Not re-run:** E3 (deferred in every campaign) and the not-run-by-design cells. Their absence is identical in all
  three campaigns.

## How to use this in the report

- Cite the exact denominators above. Qualify retrieval memory-frontier reproducibility with the one nested flip.
- Report **ratios measured within one deployment** for performance comparisons; give absolute throughput as a range
  over campaigns (e.g. B0 at 4M: 72.8–80.3K flows/s).
- Report the E7 instrumentation overhead as **2–8% (B0), host-dependent**, not as a single number.
- Do not compare absolute timings across deployments or campaigns (the
  [comparisons to avoid](09-report-writing-guide.md#comparisons-to-avoid) apply across campaigns too).

## Artifacts and regeneration

Comparison package (create-only, SHA-256 verified): `s3://cse542-g15/results/reproducibility/comparison/`. It
contains the tier tables, each reproduction's own analysis tables, collection records, audits, the guest `pip freeze`
per environment, `pyproject.toml` / `uv.lock`, the protocol and this document. Run 1's package `final-evaluation/v2/`
is referenced, not copied, and is unchanged.

```sh
# per campaign (RUN = run-002 | run-003): hash-verified collection, tables, PSI+kNN, audit, costs
SPENT=<cumulative USD> configs/reproducibility/campaign.sh RUN collect
SPENT=<cumulative USD> configs/reproducibility/campaign.sh RUN analyze
# three-way comparison and the committed tables / figure of this page
PY=.venv/bin/python
$PY -m experiments.repro_compare --out results/reproducibility/compare-all \
    --run run1=results/final-evaluation/collected:results/final-evaluation/tables \
    --run run2=results/reproducibility/run-002/collected:results/reproducibility/run-002/tables \
    --run run3=results/reproducibility/run-003/collected:results/reproducibility/run-003/tables
$PY -m experiments.repro_report --compare results/reproducibility/compare-all --out docs/results/tables \
    --figures docs/results/figures --costs run1=results/final-evaluation/tables/summary/aws_costs.csv \
    --costs run2=results/reproducibility/run-002/tables/summary/aws_costs.csv \
    --costs run3=results/reproducibility/run-003/tables/summary/aws_costs.csv
$PY -m experiments.repro_headlines --out docs/results/tables/repro_headlines.csv \
    --figure docs/results/figures/repro_headlines.png \
    --run run1=results/final-evaluation/tables --run run2=results/reproducibility/run-002/tables \
    --run run3=results/reproducibility/run-003/tables
```
