# Integration handoff: retrieval backends and the AWS scheduler (final pipeline, 2026-11-29)

> **Final evaluation (2026-11-30): this page is the design record.**
> - The executable, frozen matrix is [`configs/final-experiments/final/README.md`](../../configs/final-experiments/final/README.md).
> - The review that changed it is [final-experiment-review](../plans/final-experiment-review.md).
> - Launch state is in [final-evaluation-handoff](../plans/final-evaluation-handoff.md).
>
> Changes since this page was written:
> - The pre-registration is frozen.
> - New `e3-aggregation-inline` (sequential offline-bins baseline).
> - E4b is FAISS only, with model seeds 42–44.
> - New `e4b-train-size-b0` (TRAIN 400K, B0) and `e4-retrieval-s1` (passive FAISS familiarity on S1).
> - Gate matrices use `on_recalibration_failure: continue`.
> - New `e5-trigger-s0-b2r-seeds` (B2r timing seeds 1–2).
> - The 160K duplicates were removed from `e6-retraining-scale` and `e4b-fixed-memory-retraining`.
>
> The inventory now holds 22 matrices and 349 cells.

> Handoff items now resolved:
> - Every listed blocker except the native adapters (per-batch subprocess, still blocked) and `retrieval_calibration`.
> - Gang `{primary_host}` substitution and job limits from `execution.*` are implemented in the scheduler.


**For:**
- the retrieval agent (`../cse542-aws-mantis-bitmap-integration`, branch `experiment/aws-mantis-bitmap-integration`);
- the AWS scheduler agent (`../cse542-aws-pipeline-runner`, branch `infra/aws-pipeline-runner`, based on this branch's `6c67e4e`).

Both worktrees were **read, never modified**. This page states what the pipeline expects and provides. The machine-readable inventory of every final cell is `configs/bench/final/inventory.json`.

## 1. Experiment execution contract (scheduler)

The scheduler already implements the right contract (`scheduler/plan.py`, `worker.py`, `coordinator.py`). It does not need to know any algorithm:

| Step | Command (repository root, pinned commit) |
| --- | --- |
| Export the cells of a matrix | `python -m pipeline.bench matrix configs/bench/final/<matrix>.yaml --export-jobs DIR` (job files carry `cell_id`, `config_sha256`, runnable flag and refusal reasons) |
| Run one cell | `python -m pipeline.bench matrix configs/bench/final/<matrix>.yaml --only <cell_id> --results <results>` |
| Verify one cell | `python -m pipeline.bench verify <results>/<cell_id>` (exit 0 = complete, verified, file hashes match) |
| Aggregate | `python -m pipeline.bench aggregate <roots...> --out <dir>` |

**Executor.**
- Every final configuration uses `execution.executor: local`. The phases run as child processes inside the job's cgroup, so the scheduler's limits apply to all of them.
- The pipeline never starts containers on AWS.

**Ordering (waves).** Put matched-arm dependencies in later waves:
- `e5-trigger-s0` and `e5-retraining-s1`: B2r reads the realized update count of the B3 cell with the same axes in the same results root, so B3 goes in wave 1 and B2r in wave 2.
- If B3 is refused (no calibration admission) or failed, B2r records its own refusal, as designed.

**Refusals are results.**
- Cells refused by the pipeline end in `refused` (scheduler outcome `refused`). Examples: a draft pre-registration, an unintegrated retrieval backend, a failed calibration admission.
- Keep them (`refused: record`) so the evidence shows why they did not run.

## 2. Resource-limit semantics

| Pipeline setting | Meaning | Scheduler mapping |
| --- | --- | --- |
| `execution.cpus` | CPUs allotted to the cell (every process of it) | `limits.cpus` (`CPUQuota`); pin with `allowed_cpus` for headline comparisons |
| `execution.memory_budget_mib` + `execution.budget_enforcer: external` | Memory-budget experiments (E2b, E4b): the cell's intended hard cap, part of its identity | `limits.memory_mib` **must equal** it. The run records the cgroup's `memory.max` in every phase and fails its `memory_budget_enforced` check if the online phase did not run under that cap |
| — (no budget) | Ordinary cells | `limits.memory_mib` from the inventory (`limits.memory_mib`: 3 GiB, or 4 GiB for retraining) as a safety envelope |
| Runtime | Inventory `limits.runtime_seconds` = 3 × estimate + 15 min | `limits.runtime_seconds` |

**The job limit covers all phases of a cell**, while a memory-budget experiment is about the online phase. So budget cells must run with **pre-staged** workload, model, monitor calibration and prepared PSI inputs. The workload, train, calibrate and prepare phases are then reuse-only and small:
- they hash files, or reuse a recorded model;
- evaluation is below the online peak.

Stage them with a non-budget cell of the same workload first (any E1–E3 cell), or as inputs.

**OOM.** An OOM kill of a phase is recorded by the pipeline (`status.phases.<phase>.oom_killed`, state `failed`), and by the scheduler as `oom`. Do not retry OOM (the scheduler default).

## 3. Inputs (hash-pinned; scheduler `inputs`)

| Input | Kind | Destination | Note |
| --- | --- | --- | --- |
| CESNET-TLS22 XS HDF5 | `object`, SHA-256 `b8292b4033a2f2a11945a8206e0cd9ccf8842e1ac07a6b95c334ca2eae570fdd` (1,290,987,618 bytes) | `results/inputs/raw/CESNET-TLS22-XS.h5` | Every final cell names it as `workload.source`: its hash enters the planned workload id, and raw ingestion strategies (E1) read it online. Private bucket only (CC BY 4.0 data; no public copy) |
| Final workloads | `recipe` (`s3://cse542-g15/datasets/cesnet-tls22/v1/pipeline/<workload_id>/recipe.json`, published by the retrieval agent's `repository.py publish pipeline`) | `results/bench/artifacts/workloads/<workload_id>` | Workload ids and specs are in `inventory.json` `workloads`. **Not yet built:** build each final workload once on the target platform (any cell of it builds it), verify, publish the recipe, then stage it for all other cells. `pipeline.workload` builds are bitwise reproducible across platforms (M1) |
| Initial models | `files` (`SHA256SUMS` of `results/bench/artifacts/models/<model_key>/`) | `results/bench/artifacts/models/<model_key>` | Forests are **not** reproducible across platforms. Train once on the final instance type (the first cell of each workload and seed trains and records it), publish, and stage for the rest. The model key is content-addressed (workload content, settings, training code) |
| Monitor calibrations, prepared PSI inputs | `files` | `results/bench/artifacts/monitors/<key>`, `.../psi_prepared/<key>` | Optional: recomputed and reused by key if absent (seconds) |

## 4. Guest environment additions (scheduler `environment`)

The scheduler builds guest environments from `uv.lock` (core + `aws`; originally the archived `configs/archive/environments/requirements-guest.txt`). Final cells additionally need:

| Need | For | Pin |
| --- | --- | --- |
| `faiss-cpu` | E4, E4b (retrieval backend `faiss`) | `faiss-cpu==1.12.0` (compatible with numpy 1.26.4; uv group `faiss`) |
| `pyspark` + a JVM | E3 B1d (Spark local and standalone) | `pyspark==4.0.1` (uv group `spark`) and OpenJDK 17 (`apt-get install openjdk-17-jre-headless`; `docker/pipeline-jre.Dockerfile`; the same as `scripts/aws_spark_node.sh`) |

**Minimal scheduler change 1:** add the two pins to the guest requirements, and install `openjdk-17-jre-headless` in guest bootstrap for hosts that run B1d.

## 5. Spark standalone topology (E3 `e3-aggregation-spark-cluster`)

Static cluster: one coordinator node (the gang primary) plus 1 or 3 worker nodes (the gang members).
- Inventory `topology.nodes` = 1 + `psi_aggregation.spark.workers`.
- Primary command (wraps the normal cell command): `scripts/spark_gang_primary.sh <workers> -- python -m pipeline.bench matrix <file> --only <cell> --results <results>`. It starts a master with the bundled `spark-class`, waits for the workers, exports `SPARK_MASTER_URL` and runs the cell.
- Member command: `scripts/spark_gang_member.sh {primary_host} <cores> <memory>`.

**Minimal scheduler change 2:** gang `member_command` substitution currently offers `{python}` and `{results}`; it needs `{primary_host}` (the primary's private address).

**Minimal scheduler change 3:** a security-group rule allowing the Spark ports (7077, 8080, plus the executor and block-manager ports, or all TCP) between gang nodes in the VPC.

Accounting:
- The run records Spark's driver and executor metrics (REST), the event log, the resolved configuration and stage totals.
- Executor-node memory and CPU are in the member reports (scheduler `nodes/<worker>/`).
- **Never add per-node peaks into a single "host peak"**: report them per node, as the scheduler already does.

The scripts were tested locally as a one-coordinator, one-worker standalone cluster on localhost (see the Spark evidence). They were not tested on EC2.

## 6. Retrieval backends (retrieval agent)

**Interface** (`pipeline/kernel/retrieval.py`, contract version `0.1-draft`): implement `RetrievalBackend` with `describe()`, `open()`, `query(RetrievalRequest) -> RetrievalResult` and `close()`. Then register the backend in `pipeline/kernel/retrieval_backends.make()`. Arm `Rk` selects it with `retrieval.backend: <name>`. The rest of the pipeline is unchanged; the tests swap backends by configuration alone.

| Requirement | Detail |
| --- | --- |
| Reference rows | The **pipeline workload's** REF rows: TRAIN hash ranks `< reference.rows` (all 160K TRAIN rows in `cesnet-final-s0-ref160k`), binned with the workload's `schema.json` edges (`drift_psi.bin_indices`), int8, complete. They are passed to the backend constructor. The familiarity fold-0 shards (447K / 1M / 2M) have a different schema and roles: they are **not** these references |
| Queries | Each batch's flows binned the same way (int8 `[n, F]`, `-1` = missing, skipped); one call per batch |
| Outputs | `d1` int32 `[n]` (required), `votes` int64 `[configs, n, classes]` tie-inclusive (required for `configs: [[1, null], [10, null]]`), `cells` optional; one neutral class |
| Semantics | Distance = number of query-valid features whose bin differs; an unseen bin is a mismatch; **a query with no valid feature is at distance 0 from every row** (the oracle `distance_histogram`); cutoff = `min(r, first level whose cumulative count reaches k)` |
| Exactness gate | `open()` must pass `retrieval_backends.verify` / `verify_against_oracle` on the configured `exactness_queries` (CAL rows), or raise; the run then fails closed |
| Transport | In-process (Python extension) or a persistent subprocess / TCP server. **Not** one process per batch: a CLI invocation per batch would measure process start-up, not retrieval. Report per-call transport time in `RetrievalResult.meta` (`seconds`, `convert`, `kernel`, `extract`) |
| Memory | `describe()['persistent_bytes']`. A separate server process must report its own peak RSS; the pipeline records it in `memory.retrieval` and never sums it into the online peak |
| Names | `ck`, `ck_stream`, `packed`, `mantis_plain`, `mantis_rrr` are reserved (`retrieval_backends.EXTERNAL`) and refused until registered |

**Comparison configurations, ready now:**
- `configs/bench/final/e4-retrieval.yaml`: all six backends, the same workload and reference. `faiss` runs today; the others are refused by name.
- `e4b-fixed-memory.yaml`: fixed 1,024 MiB budget × classifier capacity, with matched-model controls.

**Isolated benchmarks are not end-to-end performance.** The retrieval agent's `mantis_bench` results measure index kernels over its familiarity references. E4 measures them inside the pipeline: per-batch queries, Python integration, the monitor span, total memory and throughput. Report both, and never compare one's kernel time with the other's pipeline time.

## 7. Output artifacts of a cell (verified by `pipeline.bench verify`)

`<results>/<cell_id>/` contains:
- `run.json` (record, schema version 1; metric contract in `configs/bench/metrics.yaml`);
- `snapshot.json` (file hashes, code, inputs);
- `events.jsonl`, `predictions.npy`, `max_probability.npy`, `row_uid.npy`, `evaluation_batches.npz`, `confusion_evaluation_only.npy`;
- per component: `psi.npy`, `drift_events.jsonl`, `familiarity_d1.npy`, `spark-events/`, `retraining/` (L2);
- `phase-*.json`, `cell-*.json`, `logs/`.

Upload the whole directory unchanged; the coordinator re-verifies it.

## 8. Readiness at handoff

See `inventory.json` `summary`. In short:
- **Ready after approval:** E1, E2a, E3 (except the Spark cluster), E4 with `faiss`, E6 and E7 systems cells.
- **Blocked by the pre-registration:** every E5 cell, plus the retraining cells of E2b, E4b, E6 and E7.
- **Blocked by the retrieval agent:** the other E4 / E4b backends.
- **Blocked by scheduler changes 2–3:** the Spark cluster cells.
