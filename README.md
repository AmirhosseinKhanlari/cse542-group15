# Resource-Aware Adaptive Traffic Classification

**CSE 542 · Group 15 · Stony Brook University**

**Exact Retrieval, Drift Monitoring, and Retraining under Memory Budgets**

This project implements and evaluates a resource-aware adaptive network-traffic classification framework using CESNET-TLS22. A Random Forest classifies replayed traffic batches; Population Stability Index (PSI) and prediction uncertainty monitor distribution changes; delayed labels enable scheduled, alarm-triggered, or validation-gated retraining. Exact nearest-neighbor familiarity is evaluated as a passive monitoring signal using FAISS. Separate Rust retrieval and distributed Spark PSI benchmarks investigate memory efficiency and scalability under controlled conditions.

The main experimental campaign was executed on AWS on November 30, 2026, followed by two independent reproduction campaigns. This README documents the actual implementation, frozen versions, execution entry points, and procedures for reproducing and verifying the reported results.

**Start here:** [Corrected submission package and checksums](report/README.md#corrected-submission-package-2026-12-10) · [Campaign results](docs/results/README.md) · [Documentation index](docs/index.md)

## Contents

1. [Repository and frozen version](#1-repository-and-frozen-version)
2. [Architecture and execution path](#2-architecture-and-execution-path)
3. [Environment and dependencies](#3-environment-and-dependencies)
4. [Reproduction procedure](#4-reproduction-procedure)
5. [Verification and ownership](#5-verification-and-ownership)
6. [Main findings and limitations](#6-main-findings-and-limitations)

## 1. Repository and frozen version

Source repository: [AmirhosseinKhanlari/cse542-group15](https://github.com/AmirhosseinKhanlari/cse542-group15).
Use the **corrected submission tag** below to reproduce the December 9 report.
The experimental snapshots are pinned separately:

| Snapshot | Commit (short SHA) | Tag / purpose |
|---|---|---|
| Original evaluation launch, 2026-11-30 | `78cd301` | `final-evaluation-launch-r2` |
| Retrieval execution fix | `18fd13d` | Retrieval binary validation |
| Spark execution fix | `b9976e7` | Multi-host Spark input staging |
| Research closure | `f7b6f0e` | Research-closure snapshot |
| Reproduction campaigns | `dc335cc` | `repro-launch-v2` |
| Frozen code, evidence, and preceding manuscript | `e7295cf` | `final-submission-20261204` |

The two execution fixes did not change the corresponding experimental matrices. The revised report and README
use the same implementation and evidence as `e7295cf`; checking out that tag gives the **preceding** manuscript.

The tag `final-submission-corrected-20261209` identifies the frozen corrected manuscript and
experimental evidence. The default branch may include subsequent documentation-only corrections.
The submitted 2026-12-10 report adds only a closing note pointing to the
contribution breakdown in [Section 5.4](#54-ownership); see [`report/README.md`](report/README.md).
To check out the tagged 2026-12-09 snapshot, run the commands below. In an existing clone, start at `git fetch`.

```sh
git clone https://github.com/AmirhosseinKhanlari/cse542-group15.git
cd cse542-group15
git fetch origin tag final-submission-corrected-20261209
git switch --detach refs/tags/final-submission-corrected-20261209
git rev-parse HEAD           # prints the frozen source commit
git status --short           # expected: empty in a clean checkout
```

The experimental register is [`configs/bench/preregistration.yaml`](configs/bench/preregistration.yaml), with individual matrices under [`configs/bench/final/`](configs/bench/final/) and the frozen cell inventory in [`configs/bench/final/inventory.json`](configs/bench/final/inventory.json). See the [final experiment matrix](docs/plans/final-experiment-matrix.md#families-questions-and-admission-rules) for hypotheses, configurations, and admission rules.

The authoritative collected results package is `s3://cse542-g15/results/final-evaluation/v2/` (private; `v1` is superseded). Repository-committed tables and figures provide an evidence path without AWS credentials. Raw attempts, complete manifests, and large artifacts are retained separately in S3.

### Repository layout

| Path | Implementation responsibility |
|---|---|
| [`pipeline/workload/`](pipeline/workload/) | Deterministic workload generation, feature/label separation, replay schedules, integrity validation |
| [`pipeline/kernel/`](pipeline/kernel/) | Batch coordinator, Random Forest inference, drift monitoring, delayed labels, retraining, validation, aggregation and retrieval adapters |
| [`pipeline/bench/`](pipeline/bench/) | Configuration-driven benchmark CLI, experiment arms and artifact verification |
| [`drift_detection/`](drift_detection/) | Frozen PSI detector implementation |
| [`rust/flow_index/`](rust/flow_index/) | Native exact categorical retrieval, including the `mantis_bench` executable |
| [`spark/`](spark/) | Spark feature-bin histogram tasks and distributed PSI benchmarks |
| [`scheduler/`](scheduler/) | Local and AWS experiment orchestration, environment staging, resource enforcement, artifact verification |
| [`configs/`](configs/) | Workload specifications, experiment matrices, AWS deployment configurations |
| [`experiments/`](experiments/) | Standalone benchmark drivers, analysis, audit and reproducibility scripts |
| [`tests/`](tests/) | Unit, integration and differential correctness tests |
| [`docs/`](docs/) | Technical guides, plans, evidence and curated results |
| [`scripts/`](scripts/) | Bootstrap and campaign utilities |
| [`report/`](report/) | Final manuscript, figure provenance and manuscript build instructions |

## 2. Architecture and execution path

### 2.1 System overview

```text
Frozen YAML specification + SHA-256-pinned CESNET-TLS22 HDF5
  |
  v  pipeline/workload: build and verify
TRAIN / CAL / HOLD / STREAM + EDGE / REF + delayed-label plan
  |
  v  pipeline/bench: resolve experiment arm and prepare artifacts
Initial RF model + calibrated PSI/uncertainty monitor + optional REF index
  |
  v  pipeline/kernel/coordinator.py: Coordinator._step()
For each STREAM batch:
  1. Predict using incumbent model -> write predictions
  2. Observe PSI + uncertainty -> alarm (when monitoring enabled)
     Optional FAISS familiarity -> passive study output only
  3. Release eligible delayed labels -> training/validation store
  4. Evaluate configured retraining policy and available labels
  5. If eligible, synchronously fit candidate -> size/validation checks
  6. Deploy accepted model for next batch; otherwise keep incumbent
  |
  v
run.json + events.jsonl + predictions + evaluation batches

Separate experimental paths:
  Rust mantis_bench <- scalability.py <- reference/query recipes
  Spark count_shard() -> reduce_window() -> PSI and alarm evaluation

Shared execution infrastructure:
  scheduler/ -> pinned inputs and environments -> resource-limited jobs
             -> SHA-256-verified artifacts -> analysis and audit
```

The online replay is synchronous: retraining blocks the serving loop. The Rust retrieval engine is **not** integrated into the evaluated classification pipeline; FAISS is used for online familiarity. Familiarity is **not** part of the alarm rule and never triggers retraining. Distributed Spark experiments isolate histogram aggregation; classification, uncertainty and alarm decisions remain centralized. These distinctions correspond to Figure 1 and Sections 4–6 of the final report.

### 2.2 Workload generation and offline preparation

The `pipeline.workload` CLI delegates construction to `generate.build()` in [`pipeline/workload/generate.py`](pipeline/workload/generate.py). `_scan_labels()` and `_select()` scan labels, enforce application holdouts and deterministically select rows. `_write_day()` projects selected features and restores replay order with disk-backed buckets. Features and label sidecars are written separately as Parquet files with aligned row groups.

| Role | Default size / purpose |
|---|---|
| TRAIN | 160K flows; initial Random Forest training |
| CAL | 100K; monitoring calibration |
| HOLD | 20K; disjoint selection and HOLD-null subsets |
| STREAM | 1M; seven-day online replay, normally in 500-flow batches |
| EDGE / REF | TRAIN-derived subsets for discretization and historical retrieval; 20K each by default, with experiment-specific REF sizes |

`generate.check()` validates role separation, temporal ordering, feature/label alignment, holdout constraints, schema and label-plan budgets before publication. [`pipeline/workload/manifest.py`](pipeline/workload/manifest.py) records `workload_id`, `content_id` and file digests. [`pipeline/workload/reader.py`](pipeline/workload/reader.py) separates `StreamReader` (features), `LabelOracle` / `ReplayPlan` (scheduled label release), and `EvaluationLabels` (post-hoc ground truth).

S0 preserves the original application composition; S1 introduces previously unseen applications through five deterministic application-holdout folds. Within-day replay order is synthetic but deterministic. The standard label budget is 25 flows per full batch (5%), released after 0.25 synthetic days. Evaluation-only observations are excluded from model updates.

### 2.3 Online classification, monitoring and adaptation

The benchmark CLI resolves the selected experiment arm and invokes the shared `Coordinator`. The following code locations describe the main runtime path.

| Code entry point | Actual behavior |
|---|---|
| [`pipeline/kernel/training.py`](pipeline/kernel/training.py) | Trains or reuses the initial forest; verifies artifact identity and compatibility. |
| [`pipeline/kernel/model.py`](pipeline/kernel/model.py), `MulticlassForest` | Predicts in a fixed global label space, assigning zero probability to classes absent from training. |
| [`pipeline/kernel/coordinator.py`](pipeline/kernel/coordinator.py), `Coordinator._step()` | Reads a batch, performs inference, records predictions and monitoring signals, releases delayed labels and evaluates update opportunities. |
| `LabelStore` in the kernel | Provides memory-backed or disk-backed supervision storage with separate training and validation views. |
| [`pipeline/kernel/adapt.py`](pipeline/kernel/adapt.py), `RefitUpdater` | Skips ineligible fits; checks delay and validation isolation; fits the candidate from scratch on TRAIN plus accumulated released training labels. |
| `RetrainableForest.deploy()` / `ModelVersions` | Installs an accepted, versioned model for the next batch; rejected candidates leave the incumbent unchanged. |
| `monitor.model_changed()` | Recalibrates uncertainty using CAL after deployment; preserves PSI reference distributions and thresholds. Applicable policies can suspend updates after failed admission. |

The default forest uses 20 trees, at most 2,048 leaves per tree, one training thread, seed 42 and a 64 MiB serialized model budget. PSI uses per-feature decile bins and CAL-derived thresholds. The combined alarm fires when the number of PSI threshold exceedances reaches its calibrated cutoff **or** the low-confidence prediction fraction exceeds its threshold. The 200 admission windows are sampled from the separate HOLD-null subset; they can reuse rows from the same HOLD day. Admission uses the observed combined rate, with a 7.5% limit. B3 uses a 0.5-synthetic-day cooldown.

The B4 validation gate reserves 30% of released labels for validation and requires at least 1,000 validation flows from 10 distinct batches before fitting. Deployment requires a macro-F1 gain of at least 0.01, acceptable supported-class recall losses, a positive paired-bootstrap lower bound and compliance with the model-size budget. Rejected candidates still incur fitting costs.

| Arm | Enabled behavior / comparison |
|---|---|
| B0 | Frozen classifier; classification baseline |
| B1 | PSI and uncertainty monitoring without retraining |
| B2 | Daily scheduled retraining |
| B3 | Alarm-triggered retraining subject to cooldown and admission |
| B2r | Matched-random retraining; controls for attempt counts and spacing |
| B4u | Ungated retraining with the matched validation holdout |
| B4 | Validation-gated retraining |
| B-orc | Onset-informed single refit (S1 control) |
| R0 / Rk | No familiarity / exact FAISS familiarity; isolates retrieval overhead |

See [architecture overview](docs/architecture/overview.md), [pipeline arms and ablations](docs/plans/pipeline-ablation-architecture.md) and the frozen matrices for experiment-specific overrides.

### 2.4 Exact retrieval: FAISS and native Rust

The pipeline's optional Rk arm computes exact nearest-neighbor familiarity against historical REF flows using FAISS binary search. Batch distance summaries are recorded for offline monitoring-utility analysis; neither predictions nor the retraining rule depend on familiarity.

The separate [`rust/flow_index/`](rust/flow_index/) crate implements exact categorical mismatch-distance retrieval, including all neighbors tied at the k-th distance boundary within the configured search radius. The [`scalability.py`](experiments/cesnet-tls22/shared/scalability.py) harness invokes `mantis_bench` on shared, hash-pinned reference/query arrays.

| Backend | Implementation |
|---|---|
| `packed` | `packed_stream::build()` creates four-bit packed references; `retrieve_many()` with `Method::Histogram` computes full distance histograms using bit operations. |
| `ck` | `BitmapKnnIndex::new()` builds feature-bin posting bitmaps after materializing the decoded reference matrix; `histogram_kstop()` extracts qualifying distance levels. |
| `ck-stream` | `stream_neutral()` discovers tokens in pass 1 and fills their postings in pass 2, using input reads capped at 8 MiB and SHA-256 consistency checks. Uses the same query kernel as `ck`, avoiding the decoded reference matrix. |
| `plain` / `rrr` | The shared `mantis.rs` builder selects `Layout::Plain` or `Layout::Rrr` with `Grouping::Tokens`; serialized indexes are loaded for `histogram_kstop_batched()`. RRR trades storage for decoding overhead. |

`scalability.py:check()` compares outputs with independent exact oracles. Packed must match every histogram cell; k-stop must match through the largest requested k's cutoff and return zeros beyond it. Verification is outside timed query regions. Mantis-inspired color-class deduplication is a separate experiment, not a full reimplementation of Mantis.

See [retrieval backends](docs/developer/retrieval-backends.md), [retrieval scalability](docs/developer/retrieval-scalability.md) and [FAISS kNN](docs/developer/faiss-knn.md).

### 2.5 Distributed PSI and resource-controlled execution

[`pipeline/kernel/aggregation.py`](pipeline/kernel/aggregation.py) implements `MergeableEngine` and `SparkEngine`. The latter dispatches versioned tasks defined in [`spark/psi_dev.py`](spark/psi_dev.py). Workers call `count_shard()` to produce integer feature-bin histograms without accessing models or labels. The driver calls `reduce_window()` to validate and combine counts before PSI normalization and alarm evaluation. Multi-host jobs stage hash-verified Parquet shards in S3 with `stage_store_to_s3()`; remote reads are included in aggregation latency.

The independent [`scheduler/`](scheduler/) coordinates benchmark jobs using S3 records, exclusive workers and multi-node gangs. Workers prepare pinned environments and verified inputs, then invoke `limits.run_limited()`. AWS jobs execute under systemd-managed cgroup v2 memory and CPU limits, with swap disabled. The scheduler retains completion, OOM and other outcomes, records resource metrics, and verifies attempt artifacts and SHA-256 manifests before accepting completion or reusing checkpoints.

See [AWS scheduler](docs/developer/aws-scheduler.md) and [Spark deployment](docs/developer/aws-spark.md).

## 3. Environment and dependencies

### 3.1 Reference evaluation environment

| Component | Frozen evaluation environment |
|---|---|
| OS / architecture | Ubuntu 24.04 LTS, x86-64 |
| AWS region | `us-east-2` |
| Coordinator | `t3.small`, 2 GiB nominal memory |
| Worker | `m7i-flex.large`, 2 vCPUs, 8 GiB nominal memory; Intel Xeon Platinum 8488C |
| Resource isolation | systemd / cgroup v2, 200% CPU quota, experiment-specific memory caps, swap disabled |
| Python / dependency manager | CPython 3.12; uv 0.13.9 in reproduction campaigns |
| Core numerical/data packages | NumPy 1.26.4, pandas 2.3.3, PyArrow 23.0.1, scikit-learn 1.7.2, SciPy 1.15.2, PyTables 3.11.1 |
| FAISS | `faiss-cpu==1.12.0` |
| Spark | PySpark 4.0.1, OpenJDK 17 |
| Native retrieval | Rust 1.100.0 build configuration, x86-64-v3 target, release optimization level 3; SHA-256-pinned evaluation binary |

The memory sweep uses 192–1,024 MiB pipeline budgets and 128 MiB–2 GiB standalone retrieval budgets. Effectiveness experiments use separate 3–4 GiB envelopes. Local runs on different machines are useful for functional checks, but their timings and resource feasibility need not match AWS results.

#### Local development and benchmarking

- Development and exploratory memory diagnostics ran on an Apple M2 MacBook Air (Mac14,2) with 8 CPU cores, 16 GiB of unified memory and macOS 15.8.3 (ARM64).
- Local memory diagnostics used whole-process RSS sampled every 5 ms, because the Linux exact-phase peak interface is unavailable on macOS; the final AWS campaigns used Linux kernel-reported memory measurements under cgroup v2.

See [local memory diagnostics](docs/developer/bounded-brute-force.md) for the detailed environment, trial protocol and measurement limitations.

### 3.2 Install the required dependency groups

Install Git and [uv](https://docs.astral.sh/uv/) (the original README specifies uv >= 0.13). Use Java 17 for Spark, a Rust/C toolchain for native retrieval, and AWS CLI v2 only for cloud reproduction or private artifacts. macOS LightGBM users also require an OpenMP runtime (e.g., `brew install libomp`).

`pyproject.toml` and `uv.lock` are the authoritative dependency definitions. Do not update the lockfile when reproducing a frozen experiment.

```sh
uv python install 3.12
uv sync --frozen                              # core pipeline
```

Select additional groups only as needed:

| Group | Main dependencies and use |
|---|---|
| core (default) | numpy, pandas, pyarrow, scikit-learn, scipy, tables, joblib, threadpoolctl, psutil, PyYAML |
| `faiss` | faiss-cpu; exact pipeline familiarity (Rk) |
| `spark` | pyspark, py4j; distributed histogram aggregation |
| `analysis` | matplotlib 3.9.4; result figures |
| `aws` | boto3, botocore; S3 inputs/artifacts and AWS scheduler |
| `lightgbm` | LightGBM 4.x; optional model-comparison experiment |
| `retrieval-harness` | Minimal native retrieval campaign Python environment |
| `dev` | All dependency groups for the full test suite |

```sh
uv sync --frozen --group faiss --group spark   # example: enable both optional backends
uv sync --frozen --group analysis             # example: figure generation
```

Groups can be combined. Include every optional group needed by the selected experiment in the sync command. Run commands from the repository root unless otherwise indicated. The archived environments under [`configs/archive/environments/`](configs/archive/environments/) are provenance records, not the recommended installation source.

## 4. Reproduction procedure

Choose the scope appropriate to your access and resources. For the revised report use the source
checkout in Section 1; for historical launch and reproduction jobs use their respective snapshots.
Keep regenerated outputs separate from committed evidence.

| Path | What it verifies / reproduces | Access required |
|---|---|---|
| A. Inspect committed evidence | Report numbers, figures, experiment identities; regenerate figures from curated tables | Repository; no AWS credentials |
| B. Run the local pipeline | Dataset integrity, deterministic workload, selected classification experiment and output validation | Public CESNET-TLS22 XS, local Python environment |
| C. Run optional component benchmarks | Exact retrieval or Spark behavior | Optional toolchains; retrieval recipes may require team S3 access |
| D. Rebuild results from collected artifacts | Published tables and plots from the authoritative collected package | Authorized team S3 access |
| E. Rerun the cloud campaign | Independently rebuild workloads, models, indexes and experiment outcomes under AWS memory caps | Authorized AWS account, inputs and deployment permissions |

### 4.1 Path A — verify published results without AWS credentials

Use [`report/README.md`](report/README.md) for the provenance of every manuscript figure and
table and for build prerequisites. From the repository root:

```sh
cd report
just verify
just figures
just build
just pages
# Optional: just export   # creates report-overleaf-corrected-20261210.zip
cd ..
```

The report workflow regenerates the quantitative graphics under `report/figures/`, builds
`report/main.pdf`, and checks the 15-page limit. It recomputes selected statistics, including
55 paired macro-F1 intervals, without rebuilding predictions or remeasuring AWS runs.

| Report item | Evidence / reproduction source | Expected result to check |
|---|---|---|
| Figure 1 — Architecture | Report source and [architecture overview](docs/architecture/overview.md) | Offline preparation, online replay/adaptation, and separate experimental components |
| Figure 2 — Retrieval throughput vs. memory | Run-1 R12 at 5M references | Query throughput and maximum per-phase process VmHWM; 256 MiB line is a reference, not cap evidence |
| Figure 3 — Macro-F1 change | E5 retraining, paired day-stratified bootstrap intervals | B2 gains 0.026–0.048 across five S1 folds; B3 fold 2 refused admission |
| Figure 4 — Memory feasibility | E2 cap sweep, S0 with 1M stream flows | B0/B1 complete at 512 MiB; B4 at 1,024 MiB; B3 fails through 1,024 MiB |
| Figure 5 — Familiarity AUROC gain | Offline addition of kNN to PSI and uncertainty, leave-one-day-out scores | S0 +0.023, 95% CI [0.008, 0.042]; S1 +0.007, fold CI [-0.0002, 0.015] |

For the separate [analysis figures](docs/results/figures/) and curated tables:

```sh
uv run --frozen --group analysis python -m experiments.final_figures \
    --tables docs/results/tables --out results/local-figures
```

Use [`artifact_index.csv`](docs/results/tables/artifact_index.csv) and
[`inventory.json`](configs/bench/final/inventory.json) for cell IDs, configurations, and evidence
locations. The archived index's pipeline `repeat` column is malformed; use the frozen cell axes
or per-run tables for repeat selection. Neither the index nor the archived measurements was changed.

### 4.2 Path B — reproduce a local classification experiment

**Step 1: Prepare the dataset.** Download CESNET-TLS22 XS (CC BY 4.0) from the [public source](https://liberouter.org/datazoo/download?bucket=cesnet-tls22&file=CESNET-TLS22-XS.h5). Save the HDF5 file at the following Git-ignored path. The expected file size is 1,290,987,618 bytes. Full provenance: [`DATASET.md`](experiments/cesnet-tls22/DATASET.md).

```sh
mkdir -p results/inputs/raw
# Save the publicly downloaded file as:
# results/inputs/raw/CESNET-TLS22-XS.h5

shasum -a 256 results/inputs/raw/CESNET-TLS22-XS.h5
```

Expected SHA-256:

```text
b8292b4033a2f2a11945a8206e0cd9ccf8842e1ac07a6b95c334ca2eae570fdd
```

Do not continue if the digest differs. Authorized team members can alternatively retrieve the same pinned file:

```sh
aws s3 cp s3://cse542-g15/datasets/cesnet-tls22/v1/raw/CESNET-TLS22-XS.h5 \
    results/inputs/raw/ --profile cse542
```

**Step 2: Install the core dependencies and construct the S0 workload.**

```sh
uv sync --frozen
uv run python -m pipeline.workload build configs/workloads/cesnet-final-s0.yaml \
    --source h5:results/inputs/raw/CESNET-TLS22-XS.h5 \
    --out results/workloads/s0
uv run python -m pipeline.workload verify results/workloads/s0 --content
```

Expected output: a validated workload under `results/workloads/s0`, with feature shards, label sidecars, batch/label plans, and integrity manifests. Independent builds from the same frozen specification, source and generator should preserve workload identity and content. The bench runner also builds workloads on demand; this explicit build is a separate workload correctness check.

Other specifications under `configs/workloads/` include `cesnet-final-s1f0` through `cesnet-final-s1f4`, `cesnet-scale-s0-250k`, `cesnet-scale-s0-4m`, `cesnet-scale-s0-train400k`, and `cesnet-final-s0-b5000`. See the [workload generator guide](docs/developer/workload-generator.md).

**Step 3: Inspect the frozen matrix, execute one real cell, and verify its output.** The E1 ingestion matrix provides a documented B0 baseline cell, rather than a synthetic example.

```sh
uv run python -m pipeline.bench matrix configs/bench/final/e1-ingestion.yaml --dry-run

uv run python -m pipeline.bench matrix configs/bench/final/e1-ingestion.yaml \
    --only B0-a66364a2d5c3 --results results/local

uv run python -m pipeline.bench verify results/local/B0-a66364a2d5c3
```

Expected output directory: `results/local/B0-a66364a2d5c3/`. Inspect `run.json`, `events.jsonl`, predictions and evaluation batches. The B0 classifier should not deploy a new model during replay. Successful benchmark verification checks the run artifacts according to the measurement contract. Compare against the corresponding committed cell evidence, not against a different workload or arm. Local timings are not expected to match EC2 timings exactly.

**Step 4: Select further experiment cells.** The following table maps the report's major comparisons to their frozen experiment families. Use `configs/bench/final/inventory.json` and `docs/results/tables/artifact_index.csv` to obtain the exact matrix path and cell ID, then reuse the matrix dry-run / `--only` / verify sequence above. Select matched configurations, not arbitrary parameter substitutions.

| Family | Comparison |
|---|---|
| R1–R4 | Exact retrieval speed, memory and feasibility at 447K–5M reference rows |
| E1 | Raw HDF5 vs. materialized ingestion |
| E2 | Label storage and minimum feasible memory caps |
| E3 | PSI aggregation; only multi-host Spark comparisons completed in the final evaluation |
| E4 / E4b | FAISS familiarity overhead and forest capacity under a fixed budget |
| E5 | Scheduled, alarm-triggered, matched-random, onset-informed and validation-gated retraining |
| E6 / E7 | Stream/training size scalability and instrumentation overhead |
| PSI + kNN | Offline incremental monitoring utility |

For whole local scheduler submissions, the documented command pattern is `uv run python -m scheduler local <submission.yaml> --root results/sched --workers 1`, replacing `<submission.yaml>` with a compatible submission plan. Use Linux with the appropriate resource controls for comparisons involving enforced memory caps; an ordinary direct CLI run is not evidence of cgroup feasibility.

### 4.3 Path C — reproduce optional component benchmarks

**FAISS familiarity.** Install `uv sync --frozen --group faiss` and use the matrix `configs/bench/final/e4-retrieval.yaml` with the dry-run / cell selection / verification procedure in Section 4.2. Compare matched R0 and Rk cells. Their predictions should agree; the Rk arm additionally records exact familiarity summaries and incurs retrieval overhead.

**Native exact retrieval.** Build the release executable:

```sh
cargo build --release --manifest-path rust/flow_index/Cargo.toml --bin mantis_bench
```

The final evaluation used nested references of 447K, 1M, 2M and 5M rows from the complete week-40 CSV release, and fixed week-41 queries. FS-A uses 22 features and FS-B uses 110. Obtain and verify the matching recipe and arrays according to the [shared dataset guide](docs/developer/cesnet-shared.md) and [retrieval scalability guide](docs/developer/retrieval-scalability.md). The team's published recipes are under `s3://cse542-g15/datasets/cesnet-tls22/v1/familiarity/fold0/w40full-r1/` (private). The XS HDF5 input alone is not the complete reference source for these experiments.

The documented harness command pattern is:

```sh
uv run python experiments/cesnet-tls22/shared/scalability.py cell \
    --bench <binary> --recipe-dir <recipe> \
    --rows 447000 --fs A --work results/r12-stage --out results/r12 \
    --limit 1000 --rrr-limit 200
```

Replace `<binary>` and `<recipe>` with local paths before running. Use the
[frozen retrieval submission](configs/final-experiments/submissions/p0-retrieval.yaml) for the complete
parameters and capped cases. Inspect each arm's `record.json` under `results/r12/` for oracle agreement
and phase-specific metrics. A local build need not have the same SHA-256 as the original AWS binary.

**Spark PSI.** Install Java 17 and `uv sync --frozen --group spark`. The repository includes `configs/bench/final/e3-aggregation-spark-local.yaml` for local Spark experiments and `configs/final-experiments/final/aws/final-spark-cluster.yaml` for the multi-host gang deployment. The local comparison is not a completed final-campaign result. Use the [Spark guide](docs/developer/aws-spark.md) for setup and the AWS procedure below for the reported multi-host comparison. Check that histogram counts, PSI values, alarms and predictions agree across matched configurations; speedup is measured within Spark (one versus three workers), not against an optimized sequential baseline.

### 4.4 Path D — regenerate result tables and figures from collected artifacts

This path requires authorized access to the team's private S3 archive. Configure the existing AWS CLI profile `cse542` for `us-east-2`; no credentials are stored in this repository. Retrieve the authoritative v2 package and validate its manifest before analysis.

```sh
uv sync --frozen --group aws --group faiss --group analysis

aws s3 cp s3://cse542-g15/results/final-evaluation/v2/ \
    results/final-evaluation/v2/ --recursive --profile cse542

(cd results/final-evaluation/v2 && shasum -a 256 -c manifests/SHA256SUMS)

uv run python -m experiments.final_key_results \
    --tables results/final-evaluation/v2 --out results/local-tables

uv run python -m experiments.final_figures \
    --tables results/local-tables --out results/local-figures-from-v2
```

Expected results: successful manifest verification, derived tables and analysis plots under `results/`.
These commands rebuild analysis outputs from collected artifacts. The archived `e1_break_even.csv`
does not support the corrected headline range; use the compact numerical checker, which pairs the
streaming runs and their own campaign build times.

For a rebuild from raw attempts, see [final-results handoff, Section 8](docs/plans/final-results-handoff.md#8-reproduce-the-tables).
The handoff's historical `experiment/final-evaluation` checkout can be replaced by the applicable pinned
snapshot in Section 1. Collection and local analysis do not require the optional publication step.

### 4.5 Path E — independently rerun the AWS experiments

This path requires team-authorized AWS permissions, the private input archive and appropriate EC2/S3 resources. It incurs cloud costs. Use the frozen deployment specifications and the [final-evaluation handoff](docs/plans/final-evaluation-handoff.md), rather than constructing a new matrix from the headline results.

1. Start from the relevant launch or reproduction snapshot in Section 1 and use the documented execution fixes. Select its deployment under `configs/final-experiments/`.
2. Configure the AWS CLI profile `cse542`, region `us-east-2`, and authorized access to `cse542-g15`. Verify inputs, environment groups, deployment budget and runtime limits.
3. From a clean tree, use the documented launcher command pattern (replace both placeholders; add `--gang` for the multi-host Spark deployment):

   ```sh
   configs/final-experiments/tools/launch_final.sh <deployment.yaml> <run id> [--gang]
   ```

4. Follow the handoff's run-specific invocation instructions for `configs/final-experiments/tools/resume_final.sh` (`status`, `collect`, `analyze`, `publish`). Collect verified attempts and rebuild the result tables, PSI+kNN analysis and audit using the final-results handoff.
5. Compare the independent execution artifacts using the [preregistered reproducibility protocol](docs/plans/reproducibility-protocol.md) and `experiments/repro_compare.py`, as described in Section 5. Do not silently drop OOM, admission-refused or deferred cells.

The launcher performs a dry run and configures run-scoped security and expiry resources. Deployment limits include `max_cost_usd`, job runtime limits, instance deadlines and EventBridge expiry schedules. Each guest environment is derived from pinned dependencies and records `pip freeze`. Confirm termination and cleanup according to the handoff after execution.

The original evaluation and two subsequent campaigns used fresh EC2 instances, rebuilt workloads, models and indexes, and verified frozen inputs. Reproduction is assessed by identity, behavior, outcomes and stability of claims, not identical wall-clock performance. See the [reproducibility results](docs/results/10-reproducibility.md).

## 5. Verification and ownership

### 5.1 Software correctness tests

Install the full dependency set and required toolchains, including Java 17 for Spark. The retrieval
scaling tests need at least 4.5 GiB of available host memory for the test admission guard.

```sh
uv sync --frozen --group dev
export PYSPARK_PYTHON="$PWD/.venv/bin/python"
uv run python -m unittest discover -s tests
uv run python drift_detection/test_drift_psi.py
```

The [historical log at `032556e`](docs/results/verification/suite-032556e-sanitized.log) records **621 passed, 32 skipped, no failures or errors**.
The December 9 locked `dev` rerun on macOS arm64 recorded **619 passed, 32 skipped, two errors, no assertion failures**.
The retrieval scaling tests at `tests/test_retrieval_scaling.py:39,47` were refused with 3.95 and 3.96 GiB available, respectively, below the unchanged 4.50 GiB admission threshold.

### 5.2 Artifact integrity and correctness checks

| Verification layer | Mechanism / evidence | Acceptance criterion |
|---|---|---|
| Input and workload | Dataset SHA-256; `pipeline.workload verify --content`; `generate.check()` | Pinned input digest, valid roles and label plans, matching content digests |
| Classification and adaptation | Unit/integration tests; `pipeline.bench verify <run-dir>`; versioned model artifacts | Valid outputs, released-label isolation and correct prediction-time model versions |
| Native retrieval | `scalability.py:check()` and differential tests | Exact tie-inclusive oracle agreement for every completed configuration |
| Distributed aggregation | Partition validation and differential tests | Exact integer counts and matching PSI/alarm semantics |
| Scheduler and result package | SHA-256 manifests, verified attempt records and run verification | Complete, valid artifacts; explicit failed/refused/deferred outcomes retained |
| Final experiment audit | [`experiments/final_audit.py`](experiments/final_audit.py); frozen inventory and artifact index | Valid cell coverage, outcomes and cross-cell identities |

The final audit reports 218 audited cells OK, with zero missing or invalid. This is an audit of the defined cell inventory, not a statement that all experiment jobs completed successfully. Refer to [execution cost and audit](docs/results/07-execution-cost-audit.md#remaining-limitations-and-missing-evidence) and the [final-results handoff](docs/plans/final-results-handoff.md) for the exact audit scope and execution procedure. The committed artifact index connects cells, configurations and execution evidence; verifying full private artifacts additionally requires S3 access.

### 5.3 Independent reproducibility

[`experiments/repro_compare.py`](experiments/repro_compare.py) matches cells across campaigns and evaluates five tiers: deterministic identity, model behavior, job outcomes, performance variability and paired-claim consistency. Strict results are retained separately from adjusted acceptance decisions.

| Reported result across three independent AWS campaigns | Outcome |
|---|---|
| Campaign size | 250 jobs per campaign; 69 EC2 instances across the three campaigns |
| Strict identity comparisons | 1,255 / 1,256 passed |
| Model-behavior comparisons | 175 / 175 passed |
| Evaluated conclusions | 96 / 96 unchanged |
| Median resource/performance deviations | Memory 0.1%; timing 5–15% depending on the metric |
| Resource-boundary exception | One packed retrieval configuration changed from failure to completion at a 128 MiB limit; the strict difference and post-hoc acceptance exception are retained |

Use the [preregistered protocol](docs/plans/reproducibility-protocol.md) for matching and acceptance rules and [reproducibility results](docs/results/10-reproducibility.md) for the complete comparison. The reproducibility evidence establishes repeatability under the evaluated conditions, not generalization to other datasets or production traffic.

### 5.4 Ownership

Attributions draw on source diffs, campaign records, and author/co-author history, including
integration and recorded AI assistance. They describe contributions without assigning exclusive ownership.

#### Kalvin Liang Wu

- **Android replay and retraining.** Built the initial classifier and orchestrator, disk-backed
  Parquet merge sort, app partitioning, and replay. Added the later shared app groups,
  package-disjoint splits, and reserved-test guard. Evaluated retraining and implemented replay
  snapshots and cache fingerprint invalidation.
  - **Documented:** [Android partitioning](docs/data/partitioning.md),
    [shared app groups](docs/data/app-groups.md), [retraining](docs/experiment-results/update-comparison.md),
    and [snapshots and caching](docs/developer/caching.md) (`49a6b8c`, `75a2a91`, `1aba9aa`, `fc55744`, `2ff9ea7`).

- **CESNET workloads and ingestion.** Led the CESNET-TLS22 transition and designed the shared
  offline/online architecture. Implemented bounded, content-addressed workloads with deterministic
  sampling and schedules, separate feature and label shards, and a coordinator with partitioned
  delayed-label storage, refits, and validation gating. Implemented four equivalent ingestion modes
  and evaluated materialization throughput and break-even.
  - **Documented:** [CESNET architecture](docs/plans/pipeline-ablation-architecture.md),
    [workload and ingestion](docs/developer/workload-generator.md),
    [coordinator](docs/developer/coordinator.md), and [ingestion results](docs/results/02-systems.md#e1-ingestion)
    (`eccd163`, `ec4eb3e`, `f72cc59`, `96d937e`, `4ca8d28`).
  - **Shared:** Integrated Wenjun's detector and Spark work.

- **Exact retrieval and memory.** Built the project's Python/NumPy categorical retrieval, bitmap
  indexes, and Mantis-inspired posting-list grouping before Ralf's Rust port. Implemented exact FAISS.
  Ran the local memory study of Ralf's `BoundedBruteForce`, distinguishing build allocations,
  retained memory, and query scratch.
  - **Documented:** [Python retrieval](docs/developer/flow-retrieval-benchmark.md),
    [memory analysis](docs/developer/bounded-brute-force.md), and [FAISS](docs/developer/faiss-knn.md)
    (`49eb034`, `6d5cec2`, `3ec4dff`, `d0fc0fc`, `2c10339`).
  - **Shared:** Extended Ralf's native port with streaming bitmaps, color classes, and RRR
    (`d39abf8`, `eff8ea9`, `ac3416b`).
  - **Contributor account:** Proposed migrating retrieval to Rust.

- **Verification and measurement.** Designed layered verification and implemented checks for
  workload determinism and leakage, gate isolation, retrieval exactness, and equivalence across
  tested execution modes and instrumentation levels. Defined the final timing, process/cgroup
  memory, and instrumentation contract.
  - **Documented:** [Test design](docs/plans/pipeline-ablation-architecture.md#10-correctness-and-regression-testing-strategy)
    and [measurement contract](docs/developer/experiment-framework.md)
    (`ec4eb3e`, `f72cc59`, `96d937e`, `4ca8d28`, `4be006a`, `a04a609`).

- **Controlled studies.** Pursued kNN familiarity after evaluating retraining. Preregistered and
  ran studies of retrieval, familiarity, selective familiarity, label timing and recency, and
  memory, documenting negative and inconclusive results.
  - **Documented:** [Preregistration](configs/bench/preregistration.yaml),
    [familiarity](docs/results/05-psi-knn.md), [alarm replay](docs/research/adaptive-psi-trace-screen.md),
    and follow-ups (`9bc3fc2`, `a533a72`, `2c10f49`, `2ee6a6c`).
  - **Contributor account:** Introduced kNN familiarity after evaluating Ralf's proposed retraining approach.

- **AWS scheduling and reproducibility.** Built the later scheduler with pinned job identities,
  create-only S3 records, gang scheduling, resume, and expiry. Froze inventories, audited coverage
  and outcomes, coordinated three campaigns, and preregistered and analyzed reproducibility
  across tiers A–E.
  - **Documented:** [Scheduler](docs/developer/aws-scheduler.md),
    [campaign protocol](docs/plans/reproducibility-protocol.md), and [comparison](docs/results/10-reproducibility.md)
    (`a3e69a0`, `ec9b3da`, `af6fc0e`, `d5c5ef0`, `5929f9e`, `dc335cc`, `86a756c`).

- **Manuscript and build.** Introduced the first repository-tracked manuscript, including its
  research narrative, methods, results, and limitations. Integrated numerical evidence, developed
  the figure, LaTeX build, and verification workflow, and applied review-backed corrections.
  - **Documented:** [Report guide](docs/results/09-report-writing-guide.md) and [build](report/README.md)
    (`e1cfdf7`, `f9f113f`, `93f5e2e`, `376f6e4`, `e7295cf`, `ebd5a52`, `33529e1`).

#### Wenjun Fan

- **Android drift and monitoring.** Designed and implemented the standalone Android family-holdout
  drift experiment, including its own app-disjoint splits, replay windows, and split manifests.
  Developed and tested the PSI, uncertainty, and flag-rate monitor.
  - **Documented:** [Standalone Android drift methodology](drift_detection/README_drift.md) (`2227276`).

- **Original AWS infrastructure.** Built the original EC2 staging, launch, cost, and benchmark
  tooling, with hash-verified frozen inputs, Git code bundles, one job per instance, AWS contract
  tests, and isolated dependencies with lockfile support.
  - **Documented:** [Early AWS protocol](docs/developer/aws.md),
    [AWS contract tests](tests/test_aws_contract.py), and environment pinning
    (`6b760e8`, `25a6d92`, `2bf4cc4`, `8511b89`).

- **Distributed Spark PSI and exact retrieval.** Implemented distributed Spark PSI and a separate
  Spark exact-retrieval baseline. Designed and documented multi-host scaling and exactness
  comparisons against shared oracles, including cases where distribution did not improve performance.
  - **Documented:** [Spark PSI](docs/developer/aws-spark.md) (`651e64c`, `99894cc`),
    [Spark exact-retrieval implementation](experiments/spark_knn.py), and
    [Spark exact-retrieval results](docs/developer/aws-rust.md#spark-baseline-ec2-results-2026-11-27-cluster-spark-1127-1644)
    (`9aa4742`, `f6839fa`, `17146c4`, `630149a`).
  - **Shared:** The detector and Spark components were adapted for the final evaluation.

- **Bounded brute force on EC2.** Ran the EC2 evaluation of Ralf's bounded brute-force backend,
  including the enforced memory-cap sweep.
  - **Documented:** [Bounded brute force on EC2](docs/developer/aws-retrieval.md) (`d4718d2`, `be6f8e6`).

#### Ralf Pacia

- **Classifier retraining proposal.**
  - **Contributor account:** Proposed the original classifier-retraining approach.

- **Android flow cleaning and replay metadata.** Developed Android flow cleaning and replay
  metadata, and investigated extractor and capture-date confounds.
  - **Documented:** `e5ab5ab`, `7c394a0`, `f86f66c`.
  - **Shared:** Co-credit on the v2 cleaner integration (`aa08d07`).

- **Bounded brute force.** Implemented `BoundedBruteForce` and its initial benchmark harness and tests.
  - **Documented:** `da4c2ce`.
  - **Related work:** Kalvin's [local memory study](docs/developer/bounded-brute-force.md) and
    Wenjun's [EC2 evaluation](docs/developer/aws-retrieval.md) used Ralf's implementation.

- **Native Rust retrieval.** Wrote the original native Rust port and implemented packed and bitmap
  kNN, with parity checks, benchmarks, tests, and documentation.
  - **Documented:** `2badd24`, `31f5e52`.

#### Wosheng Deng

- **Manuscript and README restructuring.** Substantially restructured the existing manuscript around
  three contributions, expanded the related work, and added a formal problem formulation and
  dedicated source-code walkthrough. Introduced the current README structure and expanded its setup,
  execution, reproduction, and verification guidance.
  - **Documented:** `c4e65eb` changes the manuscript and README.

#### Amirhossein Khanlari

- **Final-stage review.**
  - **Contributor account:** Independent final-stage manuscript review and numerical verification,
    including figure reproducibility, headline statistics, cross-checking quantitative claims
    against experimental evidence, and identifying reporting discrepancies. The review was reported
    without modifying tracked files; corrections were implemented separately.

## 6. Main findings and limitations

| Finding | Result |
|---|---|
| Streaming exact retrieval | At 5M references, `ck-stream` reduces peak process memory (maximum across phases) by 3.2–3.5× versus `ck`, with unchanged persistent size, comparable query throughput and exact oracle agreement. |
| Scheduled vs. selective retraining | Daily retraining improves macro-F1 by 2.6–4.8 percentage points on all five injected-drift folds; alarm-triggered gains are inconsistent. |
| Memory feasibility | B0/B1 complete at 512 MiB on the 1M-flow workload; B3 fails at every tested cap through 1 GiB. |
| Familiarity | Incremental AUROC is +0.023 on S0 and +0.007 on S1 (the latter not statistically established); exact FAISS familiarity slows serving by approximately 30×. |
| Ingestion and distributed aggregation | Materialized replay is 3.5–4.0× faster than raw HDF5 across campaigns; Spark achieves 2.16× speedup from one to three workers with matching monitoring outputs. |

The evaluation uses one dataset, seven replay days, synthetic within-day ordering, injected unseen-app drift and one model seed per S1 fold. Retraining is synchronous and uses accumulating labels. Familiarity is passive, native retrieval is standalone, and matched optimized single-machine Spark baselines were deferred. Closed-loop throughput is not production arrival latency. Results near memory limits can vary across executions. See the final report's Sections 8–10 and the [executive summary](docs/results/00-executive-summary.md) for full interpretation.

### Additional documentation

| Resource | Purpose |
|---|---|
| [Final results](docs/results/README.md) | Per-family results, curated evidence, figures and artifact index |
| [Final-results handoff](docs/plans/final-results-handoff.md) | Result schemas, full rebuild and S3 provenance |
| [Final-evaluation handoff](docs/plans/final-evaluation-handoff.md) | AWS launch, collection, failures and recoveries |
| [Reproducibility protocol](docs/plans/reproducibility-protocol.md) | Independent campaigns and acceptance criteria |
| [Report README](report/README.md) | Manuscript and figure build procedure |
| [Documentation index](docs/index.md) | Developer and experimental guides |
| [Scripts index](scripts/index.md) | Campaign and bootstrap utilities |
