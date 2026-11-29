# Experiment framework (`pipeline.bench`)

**Status:**
- **Implemented (M1, 2026-11-28):** the registry, the runner, measurement, run records and aggregation, with the B0 frozen-inference arm.
- **Registered but planned:** every other arm. The runner refuses planned arms and never substitutes another.
- **Design:** [pipeline ablation architecture](../plans/pipeline-ablation-architecture.md), sections 5–8.

The goal is that a new experiment is a configuration change. There is one pipeline implementation; families, arms and axes are configuration; every run records the same machine-readable schema.

## Commands

```sh
python -m pipeline.bench list                                         # families, arms, status, conditions
python -m pipeline.bench run configs/bench/b0-category-100k.yaml      # one configuration
python -m pipeline.bench matrix configs/bench/matrices/b0-100k.yaml --dry-run   # plan: run / skip / refuse
python -m pipeline.bench matrix configs/bench/matrices/b0-100k.yaml             # run; resumes, skips verified
python -m pipeline.bench matrix MATRIX --retry-failed                 # rerun failed/refused cells (old kept as .attempt-k)
python -m pipeline.bench matrix MATRIX --only CELL_ID ...             # subset
python -m pipeline.bench matrix MATRIX --executor container           # override the executor
python -m pipeline.bench matrix MATRIX --export-jobs DIR              # job descriptions for an external orchestrator
python -m pipeline.bench aggregate results/bench/<matrix> ... --out results/bench/_aggregate-<name>
python -m pipeline.bench verify results/bench/<matrix>/<cell>         # record schema + snapshot file hashes
```

## Concepts

**Family:** a scientific question, with its arms, allowed axes and required controls (`configs/bench/families.yaml`).

| Family | Status | Arms |
| --- | --- | --- |
| `frozen_baseline` | implemented | B0 |
| `dataset_size_scaling` | implemented | B0 |
| `memory_budget` | implemented | B0 |
| `drift_scenario` | implemented | B0 |
| `ingestion` | implemented | B0 |
| `component_ablation` | planned | B0, B1, B1k |
| `retraining_trigger` | planned | B2, B2r, B3, B-orc |
| `validation_gate` | planned | B3, B4u, B4 |
| `retrieval_integration` | planned, conditional on `retrieval_calibration` | B1, B1k, B4, B5 |
| `retrieval_backend` | planned | R0–R4 |
| `worker_scaling` | planned | B0, B1 |
| `label_policy` | planned, requires retraining | B2, B3, B4 |

An axis a family does not allow is an error. For example, label budgets are meaningless for B0.

**Arm:** the authoritative set of enabled components (inference, labels, drift, retrieval, retraining, validation). A configuration cannot override components; it selects another arm. The architecture's dependency rules are errors:
- a drift trigger without an active monitor;
- kNN familiarity without retrieval;
- retrieval-based training selection (a rejected direction);
- a gate without retraining;
- retraining without labels.

Conditional arms (B1k, B5) run only after `configs/bench/preregistration.yaml` marks `retrieval_calibration: passed`.

**Run configuration** (`configs/bench/b0-category-100k.yaml`) has these sections:

| Section | Holds |
| --- | --- |
| `family`, `arm` | The question and its component set |
| `workload` | `spec` + `source`, or the `path` of an existing workload |
| `model` | task, feature set, train rows, seed, trees, `params`, `max_model_bytes` |
| `run` | `warmup_batches`, `max_batches`, `repeat`, `ingestion.strategy` |
| `execution` | `executor`, `python`, `memory_budget_mib`, `budget_phases`, `cpus`, container image |
| `artifacts.root` | Where shared workloads and models live |

**Matrix:** a base configuration, a list of arms, `set` overrides and `axes` (dotted keys → values). Expansion is the deterministic Cartesian product.
- The cell id is `<arm>-<sha256 of the resolved configuration>[:12]`.
- Machine-local paths (interpreter, mounts, artifact root) are excluded, so the same experiment has the same id on any machine.

## Execution

Each cell runs four **phases**, each as its own process, so memory high-water marks belong to one phase:

| Phase | What it does | Kind |
| --- | --- | --- |
| `workload` | Build or verify the workload | Offline; shared |
| `train` | Train or reuse the model artifact (`<artifacts>/models/<model_key>`) and check the model budget | Offline; shared |
| `online` | P5 load, P6 warm-up and P7 steady-state replay; never opens labels | Online |
| `evaluate` | Post-hoc label join | Post-hoc |

**Executors:**
- **`local`:** a subprocess. Its peak RSS is the `wait4` `ru_maxrss` of the phase process.
- **`container`:** a fresh Linux container per phase, with a hard memory cap and no swap when `memory_budget_mib` is set. The cap applies to `budget_phases`, `[online]` by default. The repository is mounted at `/repo` and every other host path at `/mnt/m<i>`, and paths are translated both ways (Colima cannot bind some host paths onto themselves). Linux VmHWM and cgroup values are recorded. This is the executor for memory claims.
- **`aws`:** not executable here. `--export-jobs` writes per-cell job descriptions (configuration, phase commands, inputs, outputs) for the AWS orchestration owned by the other workstream. Nothing is provisioned from this repository.

**Resume:**
- A cell directory is final only after `pipeline.snapshots.finish` renames it atomically.
- A complete, verified cell with the same configuration hash, whose files match its `snapshot.json`, is skipped.
- Failed or refused cells are kept and skipped; `--retry-failed` moves them aside.
- Interrupted `.…partial-*` directories are reported and never resumed.

**Identical inputs:**
- Competing arms and repeats share content-addressed workload and model artifacts.
- A reused artifact's offline measurements stay attached (`reused: true`).
- The model budget is checked on reuse too.

## Environments

- **Host (local executor):** the repository requirements plus `psutil` and `tables` (PyTables) for HDF5 sources. A virtual environment is recommended; the system Python on the development Mac has no numpy.
- **Container executor:** a Linux virtual environment with the same pins, created once inside the image and stored outside the repository. M1 used:

  ```sh
  docker run --rm -v ~/data/pipeline-ablation/env:/env python:3.12-slim-bookworm sh -c \
    "python -m venv /env/linux-py312 && /env/linux-py312/bin/pip install numpy==1.26.4 pandas==2.3.3 \
     pyarrow==23.0.1 scipy==1.15.2 pyyaml==6.0.2 joblib psutil==7.2.2 threadpoolctl tables==3.11.1 scikit-learn==1.7.2"
  ```

  Set `execution.python` to `~/data/pipeline-ablation/env/linux-py312/bin/python`. The runner mounts the interpreter's environment directory read-only.

## Run record (`run.json`, schema version 1)

| Section | Content |
| --- | --- |
| `cell` | Matrix, cell id, family, arm, axes, components |
| `status` | State (`complete` / `failed` / `refused` / `incomplete`), `verified`, error, refusal reasons, per-phase exit and OOM |
| `reproducibility` | git commit and dirty flag, configuration hash and resolved configuration, seeds (model, repeat, workload keys, labels, scenario), workload (`workload_id`, `content_id`, spec, source, `schema_id`, manifest SHA-256), model key and SHA-256, pre-registration file SHA-256, host, software, executor |
| `boundaries` | What each phase (P0 … P9) includes |
| `correctness` | Checks only: generator checks passed, hashes verified before replay, model/schema/workload verified, predictions cover the stream, evaluation aligned; prediction trace digest |
| `offline` | Workload build (wall time, peak, VmHWM, cgroup, subphases, artifact bytes by kind, reused); model training (read, fit, wall, rows, reused); index build |
| `ingestion` | Strategy, rows, preload seconds, read seconds, read share, read throughput, bytes read (or why not), preloaded bytes |
| `online` | Flows, batches, throughput, latency p50 / p95 / p99 / max (p99 only with ≥ 1,000 batches), critical path per component, CPU utilization, load, verify, warm-up and steady-state phases, end-to-end seconds |
| `memory` | Classifier (pickle, tree arrays, nodes, RSS increase at load); training phase peak; online (steady state, sampled peak, process peak and its source, VmHWM, cgroup peak and anon/file at exit); retrieval; `total_pipeline_peak_bytes` (online process, excluding page cache) |
| `quality` | Accuracy, macro precision / recall / F1 on evaluation-only rows (primary), known-class only, all rows, per day, novel-class counts, the HOLD-sel in-week reference |
| `adaptation` | Labels consumed, alarms, opportunities, accepted / rejected updates, retraining and validation seconds |
| `retrieval`, `cost` | As applicable |

**Missing values are never numbers.** A metric is `{"na": "not_applicable", "reason": …}` when the arm lacks the component (B0 has no retrieval). It is `{"na": "unavailable", "reason": …}` when it was not measurable (p99 from 79 batches, VmHWM on macOS, local infrastructure cost). Label consumption is a real 0 for B0. NaN is rejected by validation.

## Aggregation

`aggregate` reads raw records and never modifies them. It writes:
- `runs.csv`: one row per run, missing markers kept as `NA:<kind>`;
- `report.md`:
  - quality and systems summaries by configuration (repeats pooled) and across seeds;
  - the per-component critical path;
  - throughput / memory / accuracy trade-offs;
  - scaling tables for numeric axes;
  - an ingestion and offline-preprocessing table;
  - a **correctness** table: one prediction digest per (workload, model);
- `failures.md`: failed, refused, invalid and interrupted runs;
- `aggregate.json`, with the SHA-256 of every source record.

Correctness is separate from performance. Timings may differ across machines and repeats; prediction traces for one workload and model must not.

## M1 results on real data (100K-row workloads, 26 verified runs)

Evidence: `experiments/pipeline-ablation/evidence/m1_20261128/` (the aggregate report and the per-run CSV). Raw run directories are local (`results/` is ignored by Git). The figures below come from a single host (Colima Linux aarch64 VM on an Apple M2, or macOS for `local`), with one thread and closed-loop replay; they are not EC2 figures.

| Result | Value |
| --- | --- |
| Correctness | 26/26 complete and verified; every (workload, model) group has one prediction digest, including 15 runs across 4 ingestion strategies, 3 repeats and 3 memory budgets |
| B0 quality, natural drift (CATEGORY, 20 trees, 2,048 leaves, Linux) | Evaluation-only accuracy 0.780, macro-F1 0.724, versus the in-week HOLD-sel reference of 0.802 / 0.733; per-day accuracy 0.759–0.816, highest on the weekend |
| B0 quality, injected unseen apps (S1 fold 0, macOS) | Accuracy 0.676, macro-F1 0.633; per day 0.80–0.82 before onset and 0.59–0.64 from onset. Novel *categories*: 3 rows, because category-stratified app folds keep almost every category in TRAIN. Under the CATEGORY task, S1 tests unseen apps of known classes, not novel-class arrival |
| Classifier capacity | 2,048 leaves: 18.1 MiB pickle, macro-F1 0.724, fit 2.2 s. 512 leaves: 4.5 MiB, macro-F1 0.628, fit 1.8 s (Linux, 40K TRAIN rows) |
| Memory (Linux) | Training phase peak 282 MiB. Online process peak 228 MiB (steady 227 MiB); 186 MiB when capped at 192 MiB, still complete. RSS increase at model load 39 MiB. Interpreter baseline about 166 MiB |
| Online throughput | `materialized_stream` about 84K flows/s; latency p50 5.4 ms and p95 5.8 ms per 500-flow batch; p99 unavailable (79 batches) |
| Ingestion | `materialized_memory` about 170K flows/s (preload 0.2 s). `raw_memory` about 175K flows/s (preload 4.1–6.8 s). `raw_stream` about 8K flows/s, with reads 93% of steady wall time. Feature materialization (pass B: record reads, projection, shard writes) is 34.5 s of the 61 s offline build; raw strategies still need the rest (selection, schedule, keys). The process peak is the same for all four (228–243 MiB); the cgroup peak of the raw strategies (about 1.5 GiB) is page cache of the HDF5 file |
| Cross-platform | Workloads are bitwise identical on macOS and Linux. Forests trained from the same workload, seed and library versions are **not**: all 20 trees diverge after the first 488 nodes, and 8.3% of predictions differ. Train once and share the model artifact; produce quality results in one pinned environment |

## Tests

| File | Covers |
| --- | --- |
| `tests/test_bench_runner.py` | Registry rules and dependency errors; axis validation; an end-to-end matrix on a small deterministic HDF5 fixture (verified records, explicit markers, shared artifacts, identical traces across repeats, budget refusal recorded, resume skip, retry keeps attempts, planned-arm refusal); aggregation; path translation; `PhaseMeter` child-process memory |
| `tests/test_kernel_model.py` | The model adapter against `BaselineClassifier` and sklearn (bitwise) |
| `tests/test_workload_*.py` | Generator differential tests against M2, readers and ingestion equivalence |

No test asserts a timing.

## Adding an experiment

1. Write a matrix YAML: base configuration, `family`, `arms`, `axes`, `results`.
2. Dry-run it. Refusals name the missing component, condition or axis rule.
3. Run it, then aggregate.

Implementing a planned arm means implementing its component in `pipeline/kernel/`, adding it to `IMPLEMENTED_COMPONENTS` and marking the arm implemented. Its configurations and metrics slots already exist.
