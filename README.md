# CSE 542 Group 15: scalable, memory-efficient adaptive traffic classification

An adaptive network-traffic classification pipeline evaluated on CESNET-TLS22: a Random Forest serves a replayed flow
stream in batches, a PSI and uncertainty monitor raises alarms, delayed labels drive retraining (optionally behind a validation
gate), and exact kNN retrieval over historical flows is studied both as a drift signal ("familiarity") and as a
memory-efficient index (packed, bitmap, k-stop, streaming and Mantis-inspired RRR backends; FAISS in the pipeline).
The final campaign ran a frozen, pre-registered matrix on AWS on 2026-11-30.

**Findings and report material: start at [`docs/results/`](docs/results/README.md)** (executive summary, per-family
results, report-writing guide, curated CSVs, figures, artifact index).

The submission manuscript, figure provenance, and reproducible build instructions are in
[`report/README.md`](report/README.md). From `report/`, use `just verify`, `just figures`,
`just build`, and `just pages`; `just export` creates the Overleaf source archive.

## Research questions

| Family | Question |
|---|---|
| R1–R4 retrieval | Speed, memory and capacity frontier of exact retrieval backends at 447K–5M reference rows |
| E1 ingestion | What does offline materialization buy over raw reads? |
| E2 memory | Label store cost; lowest workable memory cap per pipeline arm |
| E3 aggregation | Sequential vs mergeable vs Spark PSI (only the multi-host Spark subset ran) |
| E4 / E4b | Cost of exact retrieval inside the pipeline; model capacity under a fixed memory budget |
| E5 retraining | Does retraining help; does drift timing beat a schedule and matched-random timing; does a validation gate prevent harm? |
| E6 / E7 | Scalability with stream size and training base; instrumentation overhead |
| PSI + kNN | Does kNN familiarity predict degradation beyond PSI? (pre-registered, offline) |

Definitions: [final experiment matrix](docs/plans/final-experiment-matrix.md#families-questions-and-admission-rules),
frozen register [`configs/bench/preregistration.yaml`](configs/bench/preregistration.yaml).

## Main results (details and caveats in [docs/results](docs/results/00-executive-summary.md))

- **Positive:** at 5M rows the streaming k-stop bitmap matches ck throughput with a 3.2–3.5× smaller construction
  peak and equal persistent index size; scheduled retraining recovers 2.6–4.8 macro-F1 points under injected unseen-app drift; a
  deeper forest (20 × 4,096 leaves) gains 5 points within a 1,024 MiB budget; materialized streaming is 3.5× faster
  than raw HDF5; multi-host Spark aggregation is correct and scales ×2.16 from 1+1 to 1+3 workers.
- **Negative / null:** kNN familiarity adds little beyond PSI + model uncertainty (S0 +0.023 AUROC, S1 n.s.).
  Frequent alarms saturated the S0 cooldown; post-update HOLD checks suspended B3 on three of four admitted S1 folds.
  The gate deployed 1–2 of 13 fitted candidates per run. No matched version crossed the tenure-accuracy harm
  threshold, but fold-4 B3 lost 0.0123 whole-stream macro-F1 vs frozen. Synchronous refits exceeded 1 GiB on the 1M stream;
  Mantis colour classes missed the packed-size gate on prior FS-B at 1M rows (FS-A differed); FAISS familiarity costs 30× pipeline throughput.
- **Integrity:** 218 audited cells ok, 0 missing or invalid; ≈ $2.42 of AWS for 29.4 node-hours.

## Architecture and data flow

```text
CESNET-TLS22 XS (HDF5, pinned SHA-256)
  └─ workload generator (deterministic; TRAIN / CAL / HOLD / STREAM roles, label plan)  pipeline/workload
       └─ offline: train RF, calibrate PSI monitor, prepare stores / indexes             pipeline/kernel, pipeline/bench
            └─ online replay (500-flow batches): infer → PSI + uncertainty monitor
                 → [familiarity kNN (Rk)] → delayed labels → retrain trigger (B2/B2r/B3/B4)
                 → [validation gate] → model swap                                       pipeline/kernel/coordinator.py
                      └─ run.json, events.jsonl, predictions, evaluation batches         (measurement contract)
Scheduler (static coordinator + workers over S3, cgroup-limited jobs, verified checkpoints)  scheduler/
Native retrieval backends (Rust: packed, bitmap, ck, ck-stream, RRR; mantis_bench)          rust/flow_index
```

More: [architecture overview](docs/architecture/overview.md), [arms and ablations](docs/plans/pipeline-ablation-architecture.md),
[scheduler](docs/developer/aws-scheduler.md), [retrieval backends](docs/developer/retrieval-backends.md).

## Repository structure

| Path | Contents |
|---|---|
| `pipeline/` | workload generator, kernel (coordinator, monitor, retraining, gate, aggregation, retrieval adapters), bench runner |
| `scheduler/` | experiment scheduler (local and AWS), environments, inputs, verification |
| `drift_detection/` | the PSI drift detector (teammate algorithm; frozen) |
| `rust/` | native retrieval indexes and benchmarks (`flow_index`, `exact_diagnostic`) |
| `spark/` | Spark PSI MapReduce (`psi_dev.py`) and benchmarks |
| `experiments/` | experiment drivers, final analysis tools (`final_*.py`), evidence of earlier campaigns |
| `configs/` | workload specs, final matrices (`bench/final/`), AWS deployments (`final-experiments/`), archived environments |
| `docs/` | documentation ([index](docs/index.md)); results in `docs/results/`, handoffs in `docs/plans/` |
| `tests/` | unit and integration tests (`unittest`) |
| `scripts/` | campaign and bootstrap scripts ([index](scripts/index.md)) |

## Prerequisites

| Requirement | Needed for |
|---|---|
| [uv](https://docs.astral.sh/uv/) ≥ 0.13 and Python 3.12 (uv can install it: `uv python install 3.12`) | everything |
| Java 17 (e.g. OpenJDK 17) | Spark (group `spark`): B1d and the Spark benchmarks |
| Rust toolchain (stable, `cargo`) and a C toolchain | native retrieval backends (`rust/`) |
| OpenMP runtime on macOS (`brew install libomp`) | LightGBM (group `lightgbm`) only |
| AWS CLI v2 and the private profile `cse542` (region `us-east-2`) | AWS runs and S3 artifacts |

## Installation

`pyproject.toml` + `uv.lock` are the only installation source. The default install is the core pipeline; heavy
backends are opt-in dependency groups. Versions are the exact pins of the final AWS evaluation guests.

```sh
uv sync --frozen                                    # core pipeline only (no FAISS, PySpark, boto3, matplotlib)
uv sync --frozen --group faiss --group spark        # add backends (groups combine)
uv sync --frozen --group dev                        # everything, for the full test suite
```

| Group | Packages | For |
|---|---|---|
| (core) | numpy, pandas, pyarrow, scikit-learn, scipy, tables, joblib, threadpoolctl, psutil, PyYAML | workloads, RF, PSI, retraining, gate, local scheduler |
| `aws` | boto3, botocore | S3 store, AWS launcher, dataset repository tools, result collection/publication |
| `faiss` | faiss-cpu 1.12.0 | FAISS kNN backend (arm Rk), FAISS benchmarks, CAL-d1 reconstruction |
| `spark` | pyspark 4.0.1, py4j | Spark aggregation (B1d), Spark PSI benchmarks |
| `analysis` | matplotlib 3.9.4 | figures (`experiments/final_figures.py`) |
| `lightgbm` | lightgbm 4.x | model-comparison experiment |
| `retrieval-harness` | numpy, PyYAML, boto3 | minimal EC2 environment of the retrieval harness (exported with `--only-group`) |
| `dev` | all of the above | tests |

A backend used without its group fails with the command to install it (e.g. `uv sync --frozen --group faiss`).
Archived pinned files of earlier campaigns are kept for provenance only in
[`configs/archive/environments/`](configs/archive/environments/README.md).

Run commands with `uv run …` or `.venv/bin/python …` from the repository root.

```sh
uv sync --frozen --group dev
uv run python -m unittest discover -s tests          # Spark tests: export PYSPARK_PYTHON=$PWD/.venv/bin/python
uv run python drift_detection/test_drift_psi.py
```

## Dataset

The final evaluation uses CESNET-TLS22 **XS** (`CESNET-TLS22-XS.h5`, 1,290,987,618 B, SHA-256
`b8292b4033a2f2a11945a8206e0cd9ccf8842e1ac07a6b95c334ca2eae570fdd`, CC BY 4.0; provenance in
[DATASET.md](experiments/cesnet-tls22/DATASET.md)). Place it at `results/inputs/raw/CESNET-TLS22-XS.h5` (Git-ignored):

```sh
mkdir -p results/inputs/raw
aws s3 cp s3://cse542-g15/datasets/cesnet-tls22/v1/raw/CESNET-TLS22-XS.h5 results/inputs/raw/ --profile cse542   # team copy
# or the public source: https://liberouter.org/datazoo/download?bucket=cesnet-tls22&file=CESNET-TLS22-XS.h5
shasum -a 256 results/inputs/raw/CESNET-TLS22-XS.h5        # must equal the SHA-256 above
```

Retrieval-scalability references (447K–5M rows) are published recipes under
`s3://cse542-g15/datasets/cesnet-tls22/v1/familiarity/fold0/w40full-r1/` ([shared repository](docs/developer/cesnet-shared.md)).

## Workloads

Workloads are built deterministically (bitwise identical across machines) from a spec and the pinned source:

```sh
uv run python -m pipeline.workload build configs/workloads/cesnet-final-s0.yaml \
    --source h5:results/inputs/raw/CESNET-TLS22-XS.h5 --out results/workloads/s0
uv run python -m pipeline.workload verify results/workloads/s0 --content
```

Specs: S0 (`cesnet-final-s0`), S1 injected unseen-app folds (`cesnet-final-s1f0`…`s1f4`), scale variants
(`cesnet-scale-s0-250k`, `-4m`, `-train400k`), Spark batches (`cesnet-final-s0-b5000`). Guide:
[workload generator](docs/developer/workload-generator.md). The bench runner builds workloads on demand.

## Running the pipeline and experiments locally

Every final configuration is a cell of a matrix in `configs/bench/final/`; the bench runner builds the workload, trains
the model and replays the stream:

```sh
uv run python -m pipeline.bench matrix configs/bench/final/e1-ingestion.yaml --dry-run          # list cells
uv run python -m pipeline.bench matrix configs/bench/final/e1-ingestion.yaml --only B0-a66364a2d5c3 --results results/local
uv run python -m pipeline.bench verify results/local/B0-a66364a2d5c3
```

Cell ids per experiment: [`docs/results/tables/artifact_index.csv`](docs/results/tables/artifact_index.csv) and
[`configs/bench/final/inventory.json`](configs/bench/final/inventory.json). The local scheduler runs whole submissions
with the same isolation as AWS: `uv run python -m scheduler local <submission.yaml> --root results/sched --workers 1`.

**Backends**

| Backend | Install | Run |
|---|---|---|
| FAISS familiarity (Rk) | `--group faiss` | `configs/bench/final/e4-retrieval.yaml`; benchmark: [faiss-knn](docs/developer/faiss-knn.md) |
| Spark B1d (local mode) | `--group spark` + Java 17 | `configs/bench/final/e3-aggregation-spark-local.yaml` ([aws-spark](docs/developer/aws-spark.md)) |
| Spark B1d (multi-host) | as above | scheduler gang job: `configs/final-experiments/final/aws/final-spark-cluster.yaml` |
| Native retrieval (packed, plain, ck, ck-stream, rrr) | Rust | `cargo build --release --manifest-path rust/flow_index/Cargo.toml --bin mantis_bench`, then `uv run python experiments/cesnet-tls22/shared/scalability.py cell --bench <binary> --recipe-dir <recipe> --rows 447000 --fs A --out results/r12 --limit 1000` ([retrieval scalability](docs/developer/retrieval-scalability.md)) |
| Python bitmap / class-distance / MST prototypes | core | [bitmap indexing](docs/developer/bitmap-indexing.md), [class-distance kNN](docs/developer/class-distance-knn.md), [MST colours](docs/developer/mst-color-retrieval.md) |

## AWS

- **Setup:** profile `cse542`, region `us-east-2`, bucket `cse542-g15` (private); m7i-flex.large workers, t3.small
  coordinators (Free plan).
- **Deploy:** `configs/final-experiments/tools/launch_final.sh <deployment.yaml> <run id> [--gang]` from a clean tree
  (creates a run-scoped security group, dry-run, expiry roles and schedules, detached launch).
- **Environments:** each plan pins its guest environment from `uv.lock` (`environment: {uv: {groups: [...]}}`); guests
  build a plain venv from those exact pins, and every job records the full `pip freeze`.
- **Monitor / collect / clean up:** `configs/final-experiments/tools/resume_final.sh status|collect|analyze|publish`.
- **Budget safeguards:** per-deployment `max_cost_usd` (refused above), job runtime limits, a guest deadline (the
  instance shuts itself down = terminate), and per-instance EventBridge expiry schedules invoking a run-scoped
  terminator Lambda, so nothing depends on the launching machine.

Operational record: [final-evaluation handoff](docs/plans/final-evaluation-handoff.md).

## Reproducing the published results

The authoritative package is **`s3://cse542-g15/results/final-evaluation/v2/`** (`v1` superseded); raw attempts are
under `s3://cse542-g15/results/pipeline_runner/<run id>/`.

```sh
uv sync --frozen --group aws --group faiss --group analysis
aws s3 cp s3://cse542-g15/results/final-evaluation/v2/ results/final-evaluation/v2/ --recursive --profile cse542
(cd results/final-evaluation/v2 && shasum -a 256 -c manifests/SHA256SUMS)
uv run python -m experiments.final_key_results --tables results/final-evaluation/v2 --out docs/results/tables
uv run python -m experiments.final_figures --tables docs/results/tables --out docs/results/figures
```

Full rebuild from raw attempts (collect → tables → PSI+kNN → audit): [final-results handoff §8](docs/plans/final-results-handoff.md#8-reproduce-the-tables).
Independent AWS reproduction campaigns (predictions and job outcomes identical; one nested retrieval arm differed):
[reproducibility results](docs/results/10-reproducibility.md) and [preregistered protocol](docs/plans/reproducibility-protocol.md).

## Documentation map

| Document | For |
|---|---|
| [docs/results/](docs/results/README.md) | findings, report-writing guide, tables, figures, artifact index |
| [Final results handoff](docs/plans/final-results-handoff.md) | data package, schemas, S3 locations, reproduction |
| [Final evaluation handoff](docs/plans/final-evaluation-handoff.md) | AWS execution, failures and recoveries |
| [Documentation index](docs/index.md) | all guides |

## Known limitations

One week of one dataset (CESNET-TLS22 XS) with a synthetic within-day order and injected (S1) drift; a single model
family; synchronous retraining; S1 has one seed per fold; E3 single-host aggregation was deferred (no speedup vs a
sequential baseline); kNN never entered the alarm rule (calibration not run); latency is closed-loop. Full list:
[docs/results/07](docs/results/07-execution-cost-audit.md#remaining-limitations-and-missing-evidence).
