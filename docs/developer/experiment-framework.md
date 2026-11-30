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
python -m pipeline.bench matrix MATRIX --only CELL_ID ...             # subset (B2r still finds its B3 sibling)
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
| `memory_budget` | implemented | B0, B0L, B1, B2, B3, B4 |
| `drift_scenario` | implemented | B0 |
| `ingestion` | implemented | B0 |
| `component_ablation` | implemented (B0, B1; B1k refused) | B0, B1, B1k |
| `retraining_trigger` | implemented (M4) | B0, B1, B2, B3, B2r, B-orc |
| `validation_gate` | implemented (M4) | B0, B1, B3, B4u, B4 |
| `retrieval_integration` | planned, conditional on `retrieval_calibration` | B1, B1k, B4, B5 |
| `retrieval_backend` | planned | R0–R4 |
| `worker_scaling` | planned | B0, B1 |
| `label_policy` | implemented (M4), requires retraining | B2, B3, B4 |
| `psi_aggregation` | implemented (M5; B1d prepared, refused locally; [plan](../plans/psi-aggregation-integration.md)) | B0, B1, B1m, B1d |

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
| `purpose` | `engineering` (default) or `final`. A final run of a retraining arm is refused until the pre-registration is frozen; alarm-triggered final runs also need an admitted drift calibration |
| `retraining`, `validation` | M4 settings ([retraining guide](retraining.md)); part of the cell identity only for arms that enable them |
| `psi_aggregation` | M5: `mode` (sequential, mergeable, distributed; B1m / B1d set it through the arm), `executor` (inline, process), `workers`, `source` (memory, store, bins), `partitions`; part of the identity only when the effective mode is not sequential. Store and bins sources add an offline `prepare` phase (P4) |

**Matrix:** a base configuration, a list of arms, `set` overrides and `axes` (dotted keys → values). Expansion is the deterministic Cartesian product.
- The cell id is `<arm>-<sha256 of the resolved configuration>[:12]`.
- Machine-local paths (interpreter, mounts, artifact root) are excluded, so the same experiment has the same id on any machine.

## Execution

Each cell runs four **phases**, each as its own process, so memory high-water marks belong to one phase:

| Phase | What it does | Kind |
| --- | --- | --- |
| `workload` | Build or verify the workload | Offline; shared |
| `train` | Train, reuse or adopt the model artifact (`<artifacts>/models/<model_key>`) and check the model budget | Offline; shared |
| `calibrate` | Drift arms only (B1): PSI reference and thresholds, plus the HOLD-null check (`<artifacts>/monitors/<monitor_key>`) | Offline; shared |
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

## M2 measurements

Evidence: `experiments/pipeline-ablation/evidence/m2_20261129/` (equivalence reports, aggregate, overhead, memory-cap
sweep, long-replay growth diagnostic). Linux container (Colima, aarch64), one thread, closed loop. The model is the
M1 Linux-trained artifact adopted unchanged (`model.artifact`, SHA-256 `1573ab4d…`); the workload is the M1 S0 100K
workload (unchanged generator). These are not EC2 numbers.

| Result | Value |
| --- | --- |
| B0 on the coordinator vs M1 | 3/3 runs: prediction, max-probability and row-ID files byte-identical to the M1 run, per-batch event traces (batch, day, rows, phase, per-batch digest) identical (`equivalence_b0_vs_m1_100k.json`) |
| Coordinator vs `run_strategy` | `tests/test_coordinator_differential.py`, every strategy and policy (see [coordinator](coordinator.md#correctness)) |
| Overhead vs M1 (same session, 5 alternating fresh-process repeats each) | Throughput M2 / M1 = 0.993 (148.3K ± 1.2K vs 149.5K ± 10.2K flows/s); latency p50 3.17 vs 3.20 ms, p95 3.44 vs 3.53 ms; process peak 218.3 vs 219.1 MiB; predictions identical in all 10 runs (`overhead_m1_vs_m2_100k.json`). No measurable overhead |
| B0L label store, 100K (1,850 labels released, 564 validation) | Memory backend 834 KB in RAM; disk backend (`chunk_rows: 256`) 113 KB in RAM, 748 KB on disk in 6 segments; identical available / training / validation digests; predictions identical to B0. Throughput 146–148K flows/s (memory) and 132–137K (disk) vs B0 151–152K |
| B0L label store, 10K (160 labels) | Memory 72 KB; disk (`chunk_rows: 32`) 14 KB RAM + 66 KB on disk, 4 segments; digests equal |
| Memory growth | Per-batch, not per-flow (100-flow batches: 1.6 KB/batch, 500-flow batches: 3.5 KB/batch over the 75 steady batches). A 30-pass replay (2,520 batches, one process) shows warm-up: +216 KiB over the first 5 passes, then +88 KiB over 2,100 batches, and 0 over the last 12 passes; the Python heap levels at ~270 KB (`memory_growth_30_passes*.json`). Linear retained state is the coordinator's compact per-batch arrays, 42 B/batch (~0.4 MB for the full 4.8M-flow XS stream at 500 flows/batch); predictions and events are on disk |
| Earlier growth estimate | The M2 checkpoint's "10 KB per 1,000 flows" was measured over 75 batches with event dicts retained (~1.7 KB/batch, now removed) plus warm-up (~3.5 KB/batch, which stops). Its linear extrapolation (~50 MB at 4.8M flows) and my earlier 15 MB projection were both wrong |
| Memory caps (online phase, hard cgroup limit, no swap) | 64 / 96 / 128 MiB: OOM-killed. 160 / 192 / 256 / 1024 MiB: complete, identical predictions, ~148–150K flows/s. RssAnon peak 138 MiB at every cap; file-backed RSS (mapped libraries, memory-mapped outputs, page cache) 90 MiB uncapped, 47 MiB at 192, 26 MiB at 160; `memory.max` reclaim events 0 / 390 / 701 / 960 at 1024 / 256 / 192 / 160 MiB, no OOM event (`memory_cap_sweep.json`) |
| 228 MiB peak vs a 192 MiB cap | VmHWM counts file-backed pages that the kernel reclaims under the cap; the anonymous working set is 138 MiB, so the pipeline needs between 128 and 160 MiB. The cgroup peak (334 MiB uncapped) adds page cache of files read |

## M3 measurements

B0 versus B1 on the same workloads and model artifacts: see [the B1 guide](drift-monitor.md#m3-measurements-linux-container-one-thread-same-workload-and-model-artifact-for-b0-and-b1). Evidence: `experiments/pipeline-ablation/evidence/m3_20261129/`.

## M4 measurements

**Engineering runs only:** placeholder settings, 100K-row workloads. They establish correctness and cost, not effectiveness. Quality differences between arms are not interpreted.

**Setup.**
- Linux container, one thread, commit `4ca8d28`, run on a clean tree.
- 46 cells: 44 complete and verified; 2 intentional OOM cells.
- One adopted initial artifact per workload, shared by every arm.
- Evidence: `experiments/pipeline-ablation/evidence/m4_20261129/` (`m4_engineering_summary.json`, `aggregate_*`, `retraining_memory_growth.json`, `psi_aggregation_probe.json`, `runs.log`).
- Absolute throughput varies between sessions on this host (this session: B0 88.7K flows/s; M3's session: 152K). **Compare arms within one session only.**

| Check | Result |
| --- | --- |
| B0 and B1 unchanged | All 8 B0 / B1 cells equal the M3 cells byte for byte: predictions, max probabilities, row IDs, `psi.npy`, drift events, and the full event trace with signals |
| Determinism | Repeats of B0, B1, B2, B2r and B3 have identical decisions, PSI and predictions. B3 gives one trace in 9 runs across 3 matrices and 5 memory caps (`aggregate_report.md`: one digest per workload, model and adaptation identity) |
| Shared inputs | One workload and one initial model per matrix (all arms) |
| B2r matching | Count = B3's attempted updates (4) in all 4 B2r cells |
| Leakage and validation isolation | Checked inside every update: no label originating after *t* − delay; no validation row in B4u / B4 training. A breach would fail the cell; none did |
| B-orc | S1: one update at batch 35 (onset batch 25 + delay 10), recorded as not deployable. Refused on natural drift (test) |

**Costs (S0 100K, B3; medians of 3 repeats).**

| | Value |
| --- | --- |
| Updates | 4 (attempted = fitted = deployed) |
| Per update: materialization of base + released labels (40K + ≤ 1,700 rows; 17.4 MiB) | 0.07 s |
| Per update: candidate fit (20 trees, ≤ 2,048 leaves, one thread) | 2.2 s |
| Per update: publication (save + SHA-256, 18.1 MB model) | 0.06 s; swap < 1 ms |
| Recalibration after each deployment | 0.57 s the first time (null PSI of 200 CAL windows computed once), then 0.06 s |
| Gate validation (B4) | 9 ms per decision (both models on ≤ 564 validation flows + 1,000-replicate bootstrap) |
| Synchronous stall | The update span is 92% of steady-state wall. Batch latency: p50 13 ms, p95 313 ms, max 3.4 s. No flow is classified during an update |
| Throughput | 2.8K flows/s including stalls; **35.8K excluding update stalls**, against B1's 36.4K in the same session. Outside updates, retraining arms cost what B1 costs |
| Label store | 1,850 released labels (564 validation), 829 KB, memory backend |

**B4 refits repeatedly.** A rejected candidate does not restart the cooldown (the existing semantics), so B4 refitted at almost every later alarm:

| Workload | Attempts | Fits | Deployed | Fit time | B4u for comparison |
| --- | --- | --- | --- | --- | --- |
| S0 | 25 | 18 | 1 | 42 s | 4 fits, 10 s |
| S1 | 49 | 28 | 1 | 66 s | — |

`retraining.cooldown_after: attempt` removes this confound (a proposed setting).

At 10K the gate never had evidence (51 validation labels against a minimum of 200), so B4 equals B0 bitwise there. **The gate is evidence-starved below full scale.**

**Memory.**

| | Value |
| --- | --- |
| Process peak (VmHWM) | B3 381 MiB, against 229 MiB for B1 |
| Anonymous peak during updates | ~280–290 MiB, against 138 MiB for B1 |
| One refit's transient (tracemalloc peak) | 71–75 MiB (training matrix 17.4 MiB, its copy inside `fit_batches`, the candidate 18.1 MB, the pickle for the budget check), plus sklearn's untracked tree buffers |
| Growth over 12 refit-and-deploy cycles | **No leak.** Live forests stay at 2 (the script's reference to the initial model plus the active model). Tracked allocations grow only with the label store (~78 KB per cycle). RssAnon oscillates 193–282 MiB and plateaus at 282 MiB: allocator retention, not retained objects |
| Lowest successful cap (online phase, hard limit, no swap) | **288 MiB** for B3 and B4. OOM-killed at 256 MiB, and at every cap from 160 to 256 MiB in the smoke run. B1 runs at full speed from 160 MiB |
| Throughput under caps (B3) | 1.5K flows/s at 288 MiB, 2.2K at 448 MiB (reclaim during updates); decisions and predictions identical at every cap |

**Calibration admission** (proposed rule: HOLD-null rate ≤ 1.5 × α = 7.5%; recorded, not enforced, in engineering runs):

| | HOLD-null rate | Verdict |
| --- | --- | --- |
| S0 initial | 4.5% | passes |
| S1 initial | 15% | fails (the M3 negative result) |
| S0, after recalibration (B3) | 5–7% | passes |
| S0, after recalibration (B4) | 13% | fails |
| S0, after recalibration (B4u) | up to 13% | fails |
| S1, after recalibration | 5.5–23.5% | fails at most versions |

Admission after an update is therefore a real decision for the team ([settings](../plans/m4-experimental-settings.md)).

**Scale caveat.** With 80 batches, a cooldown of 20 and 4 updates, B2r's random positions have only 12 slack batches. B2r (14, 36, 56, 78) nearly coincides with B3 (14, 36, 57, 77): at 100K the timing control cannot separate timing from count. It becomes informative only at full scale (about 9,640 batches).

## M5 measurements

Mergeable and parallel PSI (B1m), the B1d store, the B0–B4 regression and the retraining pilot. Details are in [PSI aggregation §6–§8](../plans/psi-aggregation-integration.md#6-m5-implementation-2026-11-29) and the [M5 settings review](../plans/m5-settings-review.md). Evidence: `experiments/pipeline-ablation/evidence/m5_20261129/`.

**Correctness.**
- 18 B0–B4 regression cells equal M4 (predictions, PSI, decisions, configuration hashes).
- In both benchmark runs, all 72 B1 / B1m cells have byte-identical PSI, drift events and signals; predictions equal B0.
- The B1d store passes `psi_dev.validate`, and `psi_dev`'s reduce equals B1 bitwise on the same platform.
- Provenance: every run on one clean commit.

**Performance.**
- At 500-flow batches, mergeable aggregation that re-bins in workers is not faster than sequential B1, and costs 2–3× the CPU and 150–190 MiB per worker.
- Offline binning gives 1.1–2.4× (500) and 2.1–4.3× (5,000, 4 workers). Run-to-run variance on this laptop is large; both runs are reported.

**Retraining scale.**
- Fit time is 2.2 / 8.6 / 22 s at 40K / 160K / 400K TRAIN rows.
- The process peak is 372 / 618 / 1,070 MiB.

**Gate.** At 200–500 validation flows, a seed-only candidate is accepted 5–15% of the time, so the evidence minimum is raised to 1,000.

## Final measurement contract and instrumentation levels

- **Contract:** `configs/bench/metrics.yaml` (schema `cse542.pipeline.metrics/1`) lists every measurement: its `run.json` path or cell file, unit, scope, minimum instrumentation level and the arms it applies to. Unavailable values are explicit markers, never 0. Durations come from `time.perf_counter`; audit times are UTC.
- **Levels** (`run.instrumentation`; absent means L1, so existing identities are unchanged; semantics never change, and tests check that L0 and L1 traces are identical):
  - L0: phase timing and resource accounting, 200 ms RSS sampling, no per-batch `/proc` reads;
  - L1: the standard per-batch spans, memory and signals;
  - L2: L1 plus per-attempt retraining evidence (consumed label IDs, gate validation predictions).
- **New in the final milestone:**
  - batch events carry monotonic `start_s` / `end_s` (service latency; queueing latency is 0 in closed-loop replay);
  - update entries carry `attempt`, CPU seconds, class support, incumbent and candidate identities, and stall offsets;
  - the record has `flows` (scheduled / processed / unfinished, also for a failed online phase, from the events written before it ended);
  - evaluation writes `evaluation_batches.npz` and `confusion_evaluation_only.npy`;
  - container-wide CPU (`online.steady.cgroup_cpu_seconds`).
- **Offline derivation:** `python -m experiments.derive_metrics --roots ... --out DIR` computes throughput, latency percentiles, memory curves, evaluation-only accuracy with a batch-block bootstrap interval, macro-F1, retraining costs, amortized offline cost and throughput ratios from the artifacts alone (tested).
- **Memory budgets on AWS:** `execution.budget_enforcer: external` with the local executor. The scheduler's cgroup enforces the cap, and the run checks `memory.max` equals `execution.memory_budget_mib` (`memory_budget_enforced`).

## Tests

| File | Covers |
| --- | --- |
| `tests/test_bench_runner.py` | Registry rules and dependency errors; axis validation; an end-to-end matrix on a small deterministic HDF5 fixture (verified records, explicit markers, shared artifacts, identical traces across repeats, budget refusal recorded, resume skip, retry keeps attempts, planned-arm refusal); aggregation; path translation; `PhaseMeter` child-process memory |
| `tests/test_kernel_model.py` | The model adapter against `BaselineClassifier` and sklearn (bitwise) |
| `tests/test_coordinator_differential.py` | The coordinator against `run_strategy` (all strategies, scheduled and alarm policies, detector monitor) |
| `tests/test_coordinator_cesnet.py` | B0 / B0L on the coordinator: reference-loop equality, no label access, backends, unretained events |
| `tests/test_label_store.py` | Delay, leakage, partitions, consumption, disk spill boundaries, bounded pending buffer |
| `tests/test_retrieval_boundary.py` | No backend substitution, the exactness gate against the oracle, retrieval lifecycle |
| `tests/test_psi_monitor.py` | B1 against the standalone `drift_psi` detector (reference, thresholds, per-batch PSI and alarms), label isolation, the disabled monitor never imported, B0 and B1 through the runner |
| `tests/test_workload_*.py` | Generator differential tests against M2, readers and ingestion equivalence |
| `tests/test_multiclass_gate.py` | Multi-class gate: macro-F1 and recall equal sklearn; the cluster bootstrap equals brute-force resampling; every decision route; determinism |
| `tests/test_metrics_contract.py` | Every L1 metric of `configs/bench/metrics.yaml` present or marked; L0 / L1 identical traces; offsets, flow counts, per-batch records and confusion counts reconcile; partial flow counts of a failed online phase; the offline derivation; every final matrix validates (local executor, purpose final, retraining refused under the draft register) and matches the inventory |
| `tests/test_retrieval_backends.py` | Retrieval backends against the oracle (missing / OOV / no-valid queries, ties, per class), the fail-closed exactness gate, refusal of unintegrated backends, a backend swap through configuration alone with unchanged predictions / PSI / alarms, composition with mergeable aggregation, registry |
| `tests/test_retraining.py` | M4 on the CESNET fixture: a refit with no released labels reproduces the artifact bitwise; day-boundary, alarm, random-matched and oracle policies; deployed models predict the following batches; label delay and validation isolation; rejected candidates leave predictions bitwise equal to B0; accepted candidates bump the version and restart the cooldown; `cooldown_after`; recalibration equals `drift_psi.calibrate` with the new model, with PSI thresholds fixed; budget rejection; determinism; B3 → B2r matching and final-purpose refusal through the runner |

No test asserts a timing.

## Adding an experiment

1. Write a matrix YAML: base configuration, `family`, `arms`, `axes`, `results`.
2. Dry-run it. Refusals name the missing component, condition or axis rule.
3. Run it, then aggregate.

Implementing a planned arm means implementing its component in `pipeline/kernel/`, adding it to `IMPLEMENTED_COMPONENTS` and marking the arm implemented. Its configurations and metrics slots already exist.
