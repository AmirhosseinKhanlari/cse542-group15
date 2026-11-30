# Final AWS evaluation matrix (frozen, 2026-11-30)

**Status:** approved by the owner on 2026-11-30 after the independent review
([`docs/plans/final-experiment-review.md`](../../../docs/plans/final-experiment-review.md)). The pre-registration is
**frozen** (`configs/bench/preregistration.yaml`). The branch is `experiment/final-evaluation`.

Launch state, run ids and monitoring commands are in
[`docs/plans/final-evaluation-handoff.md`](../../../docs/plans/final-evaluation-handoff.md).

**Sources:**
- Pipeline: `configs/bench/final/` and `configs/bench/final/inventory.json` (22 matrices, 344 cells).
- Retrieval: `experiments/cesnet-tls22/shared/experiment-inventory.json` (44 jobs, of which 43 are scheduled; R7-perf
  is dropped).
- Generated files: `submissions/` and `aws/` (`tools/make_final_submissions.py`), plus `../submissions/p0-retrieval.yaml`
  (`tools/retrieval_submission.py`, `mantis_bench` `eca94058…`).

Estimates are the inventory's laptop sizing rates; worst case is the scheduler's estimate at the full timebox.

> **Free-plan constraint (2026-11-30).** The AWS account is on the Free plan (`aws freetier get-account-plan-state`:
> `FREE`, $153.87 credits). It launches only free-tier-eligible types, so the first retrieval launch was rejected for
> m7i.large and cleaned up.
>
> Owner decision: stay on the Free plan.
> - **Every 2-vCPU deployment uses m7i-flex.large.** Flex does not guarantee sustained full CPU. Job envelopes record
>   host steal and `cpu.stat` throttling, and compared cells stay on one worker in interleaved order.
> - **`final-aggregation` (E3, 5-CPU cells on c7i.2xlarge, including the inline baseline and Spark local) is
>   DEFERRED.** No eligible type has more than 2 vCPU. A 2-CPU redesign of E3 would need owner approval.
> - P2 Spark gangs use m7i-flex.large too.
>
> **Launchable worst case: $10.65** (expected ≈ $2.8) within the $35 authorization. Retrieval, systems, retraining and
> P1 run concurrently (26 of 32 vCPU); P2 starts when retrieval has terminated.

## 1. Deployments

**Budget:** owner authorization $35 in total (a maximum, not a target). That covers about $10 reserved for
failures, recovery and selective reruns, plus the configured worst cases below (sum $18.1). Results are due Monday
2026-11-30, 20:00 EST.

| Order | Deployment (config) | Contents | Instances (vCPU) | Est. busiest worker | Expected | Worst case = `max_cost_usd` |
|---|---|---|---|---|---|---|
| 1 | `p0-retrieval` (`../aws/p0-retrieval.yaml`) | R1/R2 (24), R3 (10), R4 (8, promoted), R7-reduced (1) | t3.small + m7i-flex.large (4) | ≈2.0 h | ≈$0.30 | $0.96 / $1.0 |
| 2 | `final-systems-p0` | E1 (20); E2b B0/B1 (12) + EC2 OOM probe; E4 R0 + FAISS (10); E6 B0/B1 (18); E7 (20) | t3.small + 3 × m7i-flex.large (8) | 1.6 h | $0.61 | $2.26 / $2.3 |
| 3 (**deferred: Free plan**) | `final-aggregation` | E3 baselines (20), mergeable (60), **inline bins (10)**; then Spark local trimmed (12) on the same instances | t3.small + 2 × c7i.2xlarge (18) | 3.0 h | $2.43 | $6.89 / $6.9 |
| 4 | `final-retraining` | E5 (63 incl. 12 extra B2r timing seeds and 8 B0 controls); E2b B3/B4 (12); E6 B3 (9); E6 retraining-scale 400K (3); E4b retraining 400K (3); E7 L1/L2 (2) | t3.small + 3 × m7i-flex.large (8) | 3.1 h | $1.11 | $3.67 / $3.7 |
| 5 | `final-p1` | E2a (10); E4b TRAIN 400K B0 × 3 seeds (3); **E4 passive FAISS familiarity on S1 folds 0–4 (5)**; E4b FAISS × 4 capacities × 3 seeds (12) | t3.small + 2 × m7i-flex.large (6) | 2.6 h | $0.65 | $2.37 / $2.4 |
| 6 | `final-spark-cluster` (P2-minimal) | E3 B1d standalone, 5,000-flow batches, rep 0: gangs 1+1 and 1+3 | t3.small + 4 × m7i-flex.large (10) | 0.4 h | $0.17 | $1.73 / $1.8 |

**Totals:** ≈23.5 worker node-hours, ≈$5.3 expected, $17.9 worst case at full timeboxes, with ≈$10 recovery reserve
inside the $35 authorization.

**On-demand Standard vCPU quota is 32** (`L-1216C47A`, checked 2026-11-30, nothing running), so the launches are
staggered:
- Deployments 1–3 run together (30 vCPU).
- 4 starts when `final-systems-p0` has terminated.
- 5 starts when the retrieval deployment has terminated.
- 6 starts when the aggregation deployment has terminated.

## 2. What changed from the reviewed candidate (`fdb0c6a`)

| Change | Why | Files |
|---|---|---|
| R1/R2: 1,000 queries (5 full windows), RRR 200 (one full window). R4: all arms, including RRR, answer the same 800 queries (full windows for 1/8/32/200). R7-reduced uses the R1/R2 query plan; R7-perf dropped | `mantis_bench` steps windows over the first `--limit` queries with a partial last call, so RRR's old `w200` was one 64-query call | `configs/mantis-aws-scalability.yaml`, retrieval inventory, `../submissions/p0-retrieval.yaml` (`p1-retrieval.yaml` removed) |
| `e3-aggregation-inline` (B1m, `executor: inline`, `source: bins`) | Best sequential baseline: B1 → inline bins isolates pre-binning; inline → process bins {1,2,4} isolates parallelism | `configs/bench/final/e3-aggregation-inline.yaml` |
| OOM probe `oom-probe-ec2` (first B0 budget cell at 128 MiB, `expect: oom`) | No EC2 job-level `oom` had been observed. E2b/E4b OOM outcomes are not treated as fully verified until it passes | `submissions/final-p0-budget.yaml` |
| Spark local trimmed (batch 500: 4 cores only) and queued behind P0 in `final-aggregation` | Confirms the ≈0.5 s/batch overhead on the same instances as B1/B1m | `submissions/final-p1-aggregation.yaml` |
| Gate matrices (`e5-retraining-s0`, `e5-gate-s1`): `on_recalibration_failure: continue` | A rejected B4 never recalibrates, so suspension exposure was asymmetric. This isolates the gate under a symmetric policy; it does **not** establish operational safety. B3 keeps `suspend` | E5 matrices |
| `e5-trigger-s0-b2r-seeds` (B2r timing seeds 1, 2; B3 repeated for matching) | Three random timings per model seed (seed 0 is in `e5-trigger-s0`) | new matrix |
| `e6-retraining-scale` and `e4b-fixed-memory-retraining` restricted to TRAIN 400K | Removes the 5 duplicated configurations (the 160K points exist in E6 / E2b) | matrices |
| E4b: FAISS only, `model.seed: [42,43,44]` instead of `run.repeat`. New `e4b-train-size-b0` (B0 at TRAIN 400K × 3 seeds) | Quality differences can now be compared against seed noise; adds the training-data-size knob | matrices |
| Pre-registration frozen, including the pre-registered PSI + kNN offline analysis | §3 | `configs/bench/preregistration.yaml` |
| Explicit `max_cost_usd` per deployment (= the scheduler's worst-case estimate); P1 systems moved to its own deployment; combined P0+P1 systems deployment removed | Each deployment's ceiling equals its own worst case | `tools/make_final_submissions.py`, `aws/` |
| `e4-retrieval-s1` (Rk FAISS, S1 folds 0–4, 5 cells, in `final-p1` on its idle worker) | Aligned d1 / PSI / predictions on injected drift for the PSI + kNN offline analysis | new matrix |

## 3. Frozen settings (summary; the register is authoritative)

| Group | Settings |
|---|---|
| Task and scale | CATEGORY; TRAIN 160K (400K only in the scale cells); STREAM 1M cap; 500-flow batches |
| Labels | 5% of flows (25/500), eligible share 0.5, delay 0.25 day, validation share 0.3 |
| Retraining | Cooldown 0.5 day after every attempt |
| Gate | Δmacro-F1 ≥ 0.01 with 90% cluster-bootstrap lower bound > 0; recall loss ≤ 0.05 (≥ 30 flows); ≥ 1,000 validation flows and 10 clusters; clusters = origin batch |
| Drift | α 0.05, q_feat 0.99, confidence 0.8, 200 CAL windows |
| Admission | Initial HOLD-null point rate ≤ 7.5%. S1 fold 0 (15%) stays refused |
| Suspension | Point estimate, `suspend` (trigger family). It is limited: every check reuses the same 200 windows of one HOLD day, so checks are not independent |
| B2r | B3's realized attempts; timing seeds 0, 1, 2 on S0, seed 0 on S1 |
| B2 | Fixed schedule (end of each STREAM day; 6 refits; not count-matched) |
| Seeds | S0 effectiveness: 42–44 |
| Budgets | 64 MiB per model |
| Quality rule | Paired, day-stratified block bootstrap; a claim requires all 3 seeds to agree; −0.01 non-inferiority margin |

**No significant B3-vs-B2r timing advantage is presumed.**

**PSI + kNN** (original hypothesis):
- `retrieval_calibration` stays `not_run`, so B1k and B5 are not run. The §6.4 check is computable offline from CAL and
  HOLD-null d1; running B1k/B5 would additionally need the kNN alarm signal and trigger implemented in the coordinator.
- The pre-registered, threshold-free offline analysis (`analysis_psi_knn`) uses the passive Rk artifacts: S0 from
  `e4-retrieval`, S1 folds from `e4-retrieval-s1`. It compares PSI-only, kNN-only and PSI+kNN predictors of
  degradation, each with and without max-probability.
- Outcomes are reported as one of: (a) insufficient calibration, (b) no demonstrated predictive benefit, or (c) a
  negative retraining result.

## 4. Matched controls

- **Hardware:** each family's comparisons run on one pinned worker (E3 is split by batch size). Every final cell uses
  one guest environment (`configs/archive/environments/requirements-guest-m6.txt` + OpenJDK 17).
- **Workload and model:** content-addressed. The first cell on a worker builds both; check
  `reproducibility.model.sha256` within each comparison.
- **Order:** interleaved with seed 542. Budget cells and the probe run in plan order, after their worker's ordinary
  cells.
- **Matching:** B2r runs in a later wave than its B3.
- **Not scheduled:** native backends in E4/E4b (blocked: per-batch subprocess); Spark local at batch 500 with 1 and
  2 cores; Spark gangs outside the P2-minimal subset.
- **Inventory label:** the gang cells still show `blocked_scheduler_change` in the inventory. The scheduler builds
  gang groups; they have not yet run on EC2.

## 5. Launch

Use `tools/launch_final.sh CONFIG RUN_ID [--gang]` from a clean tree with `AWS_PROFILE=cse542 AWS_REGION=us-east-2`.
It creates the run-scoped SG, writes the approved copy under `results/aws-runner/<run>/`, then runs dry-run,
expiry-setup and a detached launch.

Status, collect, cleanup and SG deletion are covered in the handoff.
