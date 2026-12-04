# Final results handoff (for figures and the report)

**Read this to work with the final AWS evaluation data without the execution history.** The findings themselves, with
small tables, draft figures and a report-writing guide, are in [`docs/results/`](../results/README.md) (start there);
this document is the data and reproduction reference. Execution, monitoring and
recovery are in [final-evaluation-handoff](final-evaluation-handoff.md). This document covers the verified data, the
statistical tables, their S3 locations and how to reproduce them.

**Status: see §1.** Tables built before every deployment finished are labelled `INCOMPLETE` in `STATUS.json` and in
each Markdown title.

## 1. Status

<!-- STATUS-START -->
**COMPLETE (2026-11-30 05:42 UTC).** All deployments are terminal, collected (every file hash-verified) and torn down
(no instance, volume, schedule, Lambda, role or run security group left). Published package: **`v2`**.

| Run id | Content | Outcome |
|---|---|---|
| `final-systems-p0-202611300248` | E1, E2b B0/B1 + OOM probe, E4 R0/Rk, E6 B0/B1, E7 | 68 verified, 6 envelope-verified, 7 OOM |
| `final-retraining-202611300250` | E5, E2b B3/B4, E6 B3 + retraining-scale, E4b retraining, E7 retraining | 71 verified, 1 envelope-verified, 14 OOM, 3 refused, 5 blocked |
| `final-p1-202611300251` | E2a, E4b, E4 S1 familiarity | 18 verified, 9 envelope-verified, 3 refused |
| `final-retrieval-202611300321` | R1/R2, R3, R4, R7-reduced | 43 verified |
| `final-spark-202611300500` | P2 Spark gangs 1+1, 1+3 | 2 verified |
| `final-retrieval-202611300247` | superseded (staging bug) | 43 infrastructure |
| `final-spark-202611300428` | superseded (multi-host input bug) | 2 failed |

Audit: 218 ok, 32 observed negative (`expected_negative` in the published schema), 108 deferred, 36 not run by design, **0 missing / invalid / unexpected inventory rows**; 15/15
identity checks. Cost ≈ $2.42 (29.4 node-hours). **v1 → v2:** v1 (published first, unchanged in S3) had
`gate_rejected_insufficient` always 0 (the coordinator logs those decisions as `insufficient evidence: …`) and the
retrieval harness's −1 "not measured" sentinel as a number in R4 `single_p50_ms`. v2 fixes both; all other numbers are
identical. Use v2.
<!-- STATUS-END -->

## 2. Quick start

```sh
git clone git@github.com:AmirhosseinKhanlari/cse542-group15.git && cd cse542-group15
git checkout experiment/final-evaluation
# analysis environment: root pyproject.toml + uv.lock (pins = the AWS guest's; README.md#installation)
uv sync --frozen --group aws --group faiss --group analysis
export AWS_PROFILE=cse542 AWS_REGION=us-east-2       # read access to s3://cse542-g15 (private)
aws s3 cp s3://cse542-g15/results/final-evaluation/v2/ results/final-evaluation/v2/ --recursive
(cd results/final-evaluation/v2 && shasum -a 256 -c manifests/SHA256SUMS)     # every line must say OK
```

One table: `aws s3 cp s3://cse542-g15/results/final-evaluation/v2/tables/summary/pipeline_summary.csv .`

**Permissions:** `s3:ListBucket` on `cse542-g15` and `s3:GetObject` on `results/final-evaluation/*` (tables) and
`results/pipeline_runner/*` (raw attempts). The bucket is private. Do not change its ACL or policy, and never commit
credentials. Ask the owner for access to profile `cse542` (region `us-east-2`, account `207345577045`).

## 3. Published layout (`s3://cse542-g15/results/final-evaluation/v2/`)

Every object was written create-only. S3 verified its SHA-256 on upload, and it was re-checked after upload.
`manifests/SHA256SUMS` lists every file.

| Path | Content | Key columns / notes |
|---|---|---|
| `tables/per-run/pipeline_runs.csv` | One row per pipeline job (final attempt), **every outcome** | identity: `run_id, job_id, cell_id, matrix, arm, family, axes_json, workload_spec, workload_id, model_seed, repeat, retrieval_backend, ingestion, executor, memory_budget_mib, nodes, instance_type, cpu_model, ami, worker_id, git_commit`; `outcome`; metrics in §5. Metrics are `NA` unless `outcome` ∈ {`verified`, `envelope_verified`} |
| `tables/per-run/retrieval_runs.csv` | One row per retrieval job × arm (R1/R2 = `R12`, R3, R4, R7) | `experiment, arm, reference_rows, feature_set (A/B), cap_mib, queries, repeat, exact, arm_status, arm_ok`, metrics in §5 |
| `tables/per-run/e5_deployments.csv` | One row per deployed model version (E5 / E7 retraining arms) | tenure `[from_batch, to_batch_excl)`, `tenure_accuracy`, `frozen_tenure_accuracy` (matched B0, same workload and seed), `d_accuracy_vs_frozen`, `harmful_vs_frozen` (< −0.01) |
| `tables/per-run/amortization.csv` | Offline workload build per (deployment, worker, workload) | `first_use_cell_present`; if false, `build_s` is NA (not 0) |
| `tables/summary/pipeline_summary.csv` | Long format: group × metric | group = `deployment, matrix, arm, workload_spec, memory_budget_mib, retrieval_backend, ingestion, executor, nodes, train_rows, n_estimators, max_leaf_nodes, instance_type, axes_no_seed`; stats `n, mean, median, sd, ci95_lo, ci95_hi, min, max, ci_method`; `n_jobs`, `n_metric_eligible`, `outcomes` (JSON counts) |
| `tables/summary/retrieval_summary.csv` | Same, retrieval | group = `experiment, arm, reference_rows, feature_set, cap_mib, queries, instance_type` |
| `tables/summary/paired_differences.csv` | Paired arm − baseline per matched set (one model seed / repeat) | `d_accuracy`, `d_macro_f1` with `_ci95_lo/_hi` and `_lodo_min/_max`; `paired_by`, `same_worker`, `same_prediction_digest`, `eval_rows`, `days` |
| `tables/summary/paired_claims.csv` | Seed-agreement claim per contrast | `claim` ∈ superior / non-inferior at −0.01 / inferior / no claim / no CI |
| `tables/summary/spark_scaling.csv` | Spark B1d gangs (P2-minimal) | `nodes, total_vcpus, node_hours, throughput_vs_smallest_gang, speedup_vs_B1/B1m` (NA: E3 baselines deferred) |
| `tables/summary/e1_break_even.csv` | E1 break-even replays | build s ÷ (raw − materialized read s) |
| `tables/summary/psi_knn_{batch,contrast,flow,cal_d1}.csv` | Pre-registered PSI + kNN analysis (§6) | see §6 |
| `tables/summary/outcome_counts.csv` | Jobs per deployment × matrix × arm × outcome | |
| `tables/summary/*.md` | Compact views of the above | key metrics only |
| `outcomes/{oom,refused,recovered,failed,infrastructure,blocked_or_pending,deferred,not_run}.csv` | Non-verified and not-run records | `reason`, `s3_attempt_prefix`; `recovered` = envelope-verified budget cells; `deferred` = E3 aggregation (Free plan); `not_run` = native backends, Spark gangs outside P2-minimal, B1k/B5 |
| `manifests/inventory.csv` | Every job: outcome, attempt, files, bytes, `attempt_manifest_sha256`, `s3_attempt_prefix` | the link to the raw artifacts |
| `manifests/matrix_audit.csv`, `matrix_audit_checks.csv`, `matrix_audit.md` | Final audit: every frozen-inventory cell → status (ok / expected_negative / deferred / not_run / MISSING / INVALID / UNEXPECTED); cross-cell identity checks | `experiments/final_audit.py` |
| `tables/summary/aws_costs.csv`, `aws_costs_instances.csv`, `aws_costs_s3.csv` | Node-hours and estimated cost per deployment / instance; Spark S3 staging requests | `experiments/final_costs.py` (estimate, not billing) |
| `manifests/collection-<run id>.json` | Per-deployment collection record (verification, envelope reasons) | |
| `manifests/provenance.json` | Commits, tag, deployments and raw prefixes, raw input sha | |
| `metadata/columns.csv` | Column → unit → definition | |
| `metadata/hardware.json` | Instances per deployment (types, AMI, region, deadlines, cost ceiling) | |
| `metadata/preregistration.yaml` | Frozen register (copy) | |
| `metadata/limitations.md` | Known limitations (copy of the execution handoff §7) | |
| `metadata/cal-d1/<workload id>.json` | Reconstructed CAL d1 quantiles with the validation record | |
| `metadata/STATUS.json` | Which deployments were terminal at build time | |

**Raw attempts stay in their deployment prefixes:** `s3://cse542-g15/results/pipeline_runner/<run id>/attempts/<job
id>/<attempt>/files/...`. The deployments are listed in §1.

```sh
# one job's raw files (path from manifests/inventory.csv, column s3_attempt_prefix)
aws s3 cp <s3_attempt_prefix>files/ raw/<job id>/ --recursive
# or rebuild the whole local collection (hash-verified, incremental; ≈1 GB per pipeline deployment)
.venv/bin/python -m experiments.final_collect <run id> ... --out results/final-evaluation/collected
```

Files in a pipeline attempt (`files/results/<cell id>/`): `run.json` (the full record), `events.jsonl` (per batch),
`evaluation_batches.npz` (per-batch evaluation-only counts), `predictions.npy`, `row_uid.npy`, `max_probability.npy`,
`confusion_evaluation_only.npy`, plus for Rk `familiarity_d1.npy` and `psi.npy`. Scheduler envelope:
`files/logs/job-outcome.json`. Retrieval attempts: `files/results/out/summary.json` and one `record.json` per arm.

## 4. Research questions → tables

The questions, varied factors, controls and admission rules for each family are in the families table of
[final-experiment-matrix](final-experiment-matrix.md#families-questions-and-admission-rules). They are not repeated
here. The approved matrix and deployment contents are in
[`configs/final-experiments/final/README.md`](../../configs/final-experiments/final/README.md).

| Family | Tables | Suggested figure: x / y / grouping | Matched baseline |
|---|---|---|---|
| **E1** ingestion | `pipeline_summary` (`matrix=e1-ingestion`), `e1_break_even`, `amortization` | x `ingestion`; y `throughput_flows_per_s`, `ingestion_read_s`; error bars = t-CI95 over 5 repeats. Break-even as a table | `materialized_stream` vs raw strategies, same workload |
| **E2a** label store | `pipeline_summary` (`e2-label-store`) | x label backend; y `job_peak_memory_mib`, `throughput_flows_per_s` | memory backend |
| **E2b** memory caps | `pipeline_runs` (`e2-memory-budget-*`), `outcomes/oom.csv`, `outcomes/recovered.csv` | x `memory_budget_mib`; y `job_peak_memory_mib` (completed) with OOM markers; group arm (B0/B1/B3/B4) | lowest cap that completes per arm |
| **E3** aggregation | `spark_scaling` only (P2-minimal B1d gangs) | x `nodes`; y `throughput_flows_per_s`, `throughput_vs_smallest_gang` | **B1/B1m baselines deferred**: no speedup vs sequential |
| **E4** retrieval in pipeline | `pipeline_summary` (`e4-retrieval`, `e4-retrieval-baseline`), `paired_differences` (Rk vs R0) | x arm (R0, Rk-faiss); y `throughput_flows_per_s`, `latency_ms_p95`, `job_cpu_s_per_1k_flows` | R0, same workload and repeat |
| **E4b** fixed memory | `pipeline_runs` / `pipeline_summary` (`e4b-*`), `outcomes/oom.csv`, `outcomes/refused.csv` | x capacity (`n_estimators × max_leaf_nodes`); y `macro_f1_eval`, `job_peak_memory_mib`; group TRAIN rows | matched capacity across seeds 42–44; B0 at TRAIN 400K (`e4b-train-size-b0`) |
| **E5** retraining / gate | `paired_differences`, `paired_claims`, `e5_deployments`, `pipeline_summary` (`retrain_*`, `gate_rejected_*`) | x arm; y `d_accuracy` / `d_macro_f1` vs B0 with CI per seed; S1 per fold. Timeline: `e5_deployments` tenure vs batch | B0 (frozen) for effectiveness; B3 vs B2r (timing); B4 vs B3 / B4u (gate) |
| **E6** scalability | `pipeline_summary` (`e6-*`) | x STREAM rows (250K / 1M / 4M) or TRAIN rows; y throughput, `job_peak_memory_mib`, `job_cpu_s_per_1k_flows`; group arm | B0 at each size |
| **E7** diagnostics | `pipeline_summary` (`e7-*`), `paired_differences` | x instrumentation level; y throughput, latency | L0 (B0/B1), L1 (B4) |
| **R1/R2** retrieval scalability | `retrieval_summary` (`experiment=R12`) | x `reference_rows` (447K–5M, log); y `qps`, `single_p50_ms`, `peak_mib`; group `arm`, facet `feature_set` | exact arms on the same query plan |
| **R3** memory caps | `retrieval_runs` (`R3`): `arm_status`, `nested_oom_kills` | x `cap_mib`; y completed / killed per arm | — (feasibility frontier) |
| **R4** matched queries | `retrieval_summary` (`R4`) | x arm; y `qps`, `single_p50_ms` (800 queries, all arms incl. RRR) | all arms on identical queries |
| **PSI + kNN** (pre-registered) | `psi_knn_batch`, `psi_knn_contrast`, `psi_knn_flow`, `psi_knn_cal_d1` | bars of out-of-fold R² / AUROC per predictor set with CI; primary contrast psi+knn − psi | PSI-only |

## 5. Metric definitions and statistical methods

Units and definitions for every column: `metadata/columns.csv` (generated from `PIPELINE_METRICS` / `RETRIEVAL_METRICS`
in [`experiments/final_tables.py`](../../experiments/final_tables.py)). Measurement contract:
[final-evaluation-handoff §7](final-evaluation-handoff.md#7-known-limitations-report-them-they-are-not-failures) and
[measurement docs in `docs/developer/experiment-framework.md`](../developer/experiment-framework.md).

- **Outcomes:** `verified`; `envelope_verified` (budget cells whose in-process check misfired; the cap is verified
  from the job slice, see [execution handoff §6a](final-evaluation-handoff.md#6a-monitoring-log-2026-11-30-from-0258-utc));
  `oom`; `refused` (admission or model budget); `failed`; `infrastructure`; `blocked`. Only the first two carry metrics.
  **NA is never zero.**
- **CPU and memory:**
  - Use `job_cpu_s` (job-slice `cpu.usage_usec`), `job_cpu_s_per_1k_flows` and `job_peak_memory_mib` (job-slice
    `memory.peak`, which includes page cache charged to the job). `process_peak_rss_mib` is the online process VmHWM.
  - Do not use the `cgroup` fields inside `run.json`: they are host-scoped under the systemd backend.
- **Latency:** closed-loop batch service latency of steady batches. `latency_ms_p99` is NA when `steady_batches` <
  1,000 (`latency_p99_suppressed`).
- **Quality:** evaluation-only STREAM rows (never labelled). `accuracy_eval` and `macro_f1_eval` come from
  `run.json` `quality.evaluation_only`.
  - Per-cell `accuracy_eval_ci95_*` is a batch-block bootstrap (1,000; `experiments/derive_metrics.py`).
- **Group summaries:** mean, median, SD and a t-interval over runs (repeats or seeds) per group. If n = 1, no interval
  is reported.
- **Paired differences (§8.1 of the execution handoff):**
  - Pairs share the same deployment, matrix (E4: R0 is paired with Rk), workload id, model seed and repeat.
  - Arm-specific axes (for example the B2r timing seed) become `arm_variant` / `baseline_variant`.
  - Accuracy is paired per batch. When the workload's evaluation labels are rebuilt locally (bitwise reproducible from
    the pinned XS file; `--workloads`), accuracy and macro-F1 are paired by `row_uid` (`paired_by=row_uid`).
  - CI: day-stratified batch-block bootstrap (1,000 resamples, seed 0). LODO = min / max of the point difference
    leaving out one STREAM day.
- **Claims:** all three seeds must agree. "superior" = every per-seed CI lower bound > 0. "non-inferior" = every lower
  bound > −0.01. Otherwise no claim.
- **E5 harm:** tenure accuracy of each deployed version minus the matched frozen B0 on the same batches. The incumbent
  counterfactual exists only for version 0, so the comparison is vs frozen. Harmful means < −0.01.
- **E3 / Spark:** the speedup join is on workload id and instance type, with baselines B1 and B1m (efficiency = speedup
  ÷ nodes). Both baselines are in the deferred `final-aggregation` deployment, so `speedup_vs_*` is NA.
  `throughput_vs_smallest_gang` compares gangs. Per-node Spark peaks are not simultaneous.
- **Model identity across workers:** use `prediction_digest`, not `model_sha256`. Pickles differ across workers for the
  same `model_key`, while predictions are identical.

## 6. PSI + kNN (pre-registered `analysis_psi_knn`)

Specification: `configs/bench/preregistration.yaml` (`psi_knn_question`, `analysis_psi_knn`, `outcome_categories`).
Implementation: [`experiments/final_psi_knn.py`](../../experiments/final_psi_knn.py) (module docstring = exact method).

- **Inputs:** `e4-retrieval` Rk repeat 0 (S0, REF 160K) and `e4-retrieval-s1` folds 0–4 (S1, REF 20K).
- **CAL d1 reconstruction.** The kNN-only predictor needs "share of flows with d1 above the CAL 0.99 quantile of d1",
  and the cells did not record CAL d1.
  - [`experiments/final_cal_d1.py`](../../experiments/final_cal_d1.py) rebuilds the cell's exact FAISS backend with
    the cell's own code (`pipeline.kernel.frozen._retrieval`) from the rebuilt workload and queries all CAL flows.
  - **Gate:** recomputed STREAM d1 must be byte-identical to the recorded `familiarity_d1.npy` on 41 batches spread
    over all 7 days. It is, for S0 (q0.99 = 34).
  - No threshold is fitted on STREAM, and the predictor is unchanged.
- **Interpretation choices** (the register is ambiguous on these; both readings are computed):
  - Each predictor set is fitted without and with `uncertain` (the max-probability share), plus `maxprob` alone.
  - S1 target: post-onset batches. S0 target: worst-decile error batches.
- **Report as outcome category (a), insufficient calibration:** `retrieval_calibration` was not run, so B1k/B5 did not
  run. Whether (b), no demonstrated predictive benefit, also applies is read from `psi_knn_contrast.csv` (primary
  contrast psi+knn − psi, with CI). Category (c) is not available.

## 7. Known limitations, negative results, invalid comparisons

Full list: `metadata/limitations.md` (= [execution handoff §7](final-evaluation-handoff.md#7-known-limitations-report-them-they-are-not-failures)).
Do **not**:
- compare retrieval R1–R3 memory with E4b forest capacity as a measured reallocation (separate measurements);
- claim FAISS vs native backends (no comparison exists), or multi-host Spark scaling beyond P2-minimal;
- report a speedup vs B1/B1m for E3 (deferred), or p99 for runs with < 1,000 batches;
- read S1 fold refusals (`outcomes/refused.csv`) as failures: they are the pre-registered admission rule;
- read `oom` in E2b/E4b/R3 as errors: they are the frontier results (the 128 MiB EC2 probe is the positive control);
- compare quality across deployments or workers without checking `prediction_digest` / `workload_id`;
- treat E5 B3 vs B2r as a presumed timing advantage (none is presumed);
- treat effectiveness as anything other than one week of CESNET-TLS22 XS with a synthetic within-day order and an
  injected (S1) drift.

The local multicore E3 measurements are reported separately from this AWS evaluation.

## 8. Reproduce the tables

```sh
PY=.venv/bin/python; export AWS_PROFILE=cse542 AWS_REGION=us-east-2
RUNS="<run ids from §1>"
$PY -m experiments.final_collect $RUNS --out results/final-evaluation/collected          # hash-verified
for s in configs/workloads/cesnet-final-s0.yaml configs/workloads/cesnet-final-s0-ref160k.yaml \
         configs/workloads/cesnet-final-s1f{0,1,2,3,4}.yaml configs/workloads/cesnet-scale-s0-train400k.yaml; do
  $PY -m pipeline.workload build $s --source h5:<XS file> --out results/final-evaluation/workloads/$($PY -m pipeline.workload id $s --source h5:<XS file>)
done                                                     # labels for row_uid pairing (≈1 min each; optional)
$PY -m experiments.final_cal_d1 --cell <Rk cell dirs: S0 repeat 0 and S1 folds 0-4> --source <XS file>
$PY -m experiments.final_tables --out results/final-evaluation/tables
$PY -m experiments.final_psi_knn --out results/final-evaluation/tables
$PY -m experiments.final_publish --prefix s3://cse542-g15/results/final-evaluation/v<N>/   # never overwrites v1 / v2
```

The XS file is `s3://cse542-g15/datasets/cesnet-tls22/v1/raw/CESNET-TLS22-XS.h5` (SHA-256 `b8292b40…fdd`). Use a new
version prefix for any rebuilt table set; `v1` and `v2` are immutable.

## 9. Documentation map (existing; not rewritten here)

| Topic | Documents |
|---|---|
| Architecture | [architecture/overview](../architecture/overview.md), [research/SYSTEM-ARCHITECTURE](../research/SYSTEM-ARCHITECTURE.md), [developer/interfaces](../developer/interfaces.md), [developer/coordinator](../developer/coordinator.md) |
| Experimental design | [final-experiment-matrix](final-experiment-matrix.md), [final-experiment-review](final-experiment-review.md), [`configs/final-experiments/final/README.md`](../../configs/final-experiments/final/README.md), `configs/bench/preregistration.yaml`, [developer/experiment-framework](../developer/experiment-framework.md) |
| Workloads and data | [developer/workload-generator](../developer/workload-generator.md), [data/partitioning](../data/partitioning.md), [data/app-groups](../data/app-groups.md), `experiments/cesnet-tls22/DATASET.md` |
| PSI / drift | [developer/drift-detection](../developer/drift-detection.md), [developer/drift-monitor](../developer/drift-monitor.md), [developer/alarm-policy](../developer/alarm-policy.md) |
| Retraining and validation gate | [developer/retraining](../developer/retraining.md), [developer/validation-gate](../developer/validation-gate.md) |
| Retrieval | [developer/retrieval-backends](../developer/retrieval-backends.md), [developer/faiss-knn](../developer/faiss-knn.md), [developer/aws-retrieval](../developer/aws-retrieval.md), [developer/flow-retrieval-benchmark](../developer/flow-retrieval-benchmark.md) |
| Spark | [developer/aws-spark](../developer/aws-spark.md) |
| AWS execution | [developer/aws-scheduler](../developer/aws-scheduler.md), [final-evaluation-handoff](final-evaluation-handoff.md) |
| Limitations (project-wide) | [research/LIMITATIONS](../research/LIMITATIONS.md) |

## 10. Branch consolidation on `main` (2026-11-30)

`main` = the verified evaluation branch `experiment/final-evaluation` plus the completed teammate experiment branches
below, merged without changing any evaluation code path (kernel, bench, workload, scheduler, `drift_detection`, Spark,
final tools and configs are byte-identical to the evaluated tree; conflicts were documentation table rows, resolved by
keeping both sides).

| Branch | Status on main | Note |
|---|---|---|
| `experiment/final-evaluation` | merged (fast-forward base) | evaluation, results, handoffs |
| `experiment/cesnet-tls22-evaluation` | merged | Rust `exact_diagnostic` bench (9 tests pass) |
| `experiment/bitmap-knn` (includes `experiment/bitmap-index`, `experiment/knn`) | merged | Python exact bitmap indexes, class-distance kNN, bitmap histograms; tests pass |
| `feature/mst-color-index` | merged | MST colour postings: 56.9% smaller, 7.7× slower (negative); tests pass |
| `feature-set-comparison` | merged | implemented, **not run on real data**; tests pass |
| `upstream/drift-detection` | already contained | identical `drift_psi.py` merged earlier (`7dda87e`) |
| `data-cleaning-v2` | **not merged** | its cleaner is staged separately on main (`aa08d07`); merging would overwrite that split and conflicts in tests. Branch preserved on origin |

No branch was deleted or rewritten.

## 11. Independent reproductions (2026-11-30)

Two further complete AWS campaigns of the same matrix (runs 2 and 3, one implementation and `uv.lock` environment,
tag `repro-launch-v2`) and the three-way comparison are documented in
[`docs/results/10-reproducibility.md`](../results/10-reproducibility.md); protocol and acceptance criteria (fixed
before the runs) in [reproducibility-protocol](reproducibility-protocol.md); execution log in
[reproducibility-progress](reproducibility-progress.md). Raw results:
`s3://cse542-g15/results/reproducibility/run-002/` and `run-003/`; comparison package:
`s3://cse542-g15/results/reproducibility/comparison/`. The v2 package above is unchanged and remains the reference.
