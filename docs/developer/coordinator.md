# Shared coordinator and label store (M2)

**Status: implemented (M2, 2026-11-28).**
- Code: `pipeline/kernel/coordinator.py`, `labels.py`, `contracts.py`, `adapters.py` (CESNET), `reference.py` (Android reference adapters), `retrieval.py` (boundary only), `training.py`.
- Design: [architecture](../plans/pipeline-ablation-architecture.md), section 4.
- Experiments run through the [experiment framework](experiment-framework.md).

## What the coordinator does

One ordered replay loop serves every arm. Per batch *t*, in this order (the order of the existing `run_strategy`):

1. **Read** the batch from the source: any ingestion strategy, or the Android replay plan.
2. **Predict** with the current model version. Write the outputs to the sink.
3. **Monitor** (optional): observe the batch and the output; return signals.
4. **Record** the batch event:
   - model version and model state at prediction time;
   - update opportunities so far;
   - signals;
   - spans: `read`, `infer`, `sink`, `monitor`, `labels`, `update`;
   - batch latency;
   - optionally the per-batch resident memory (VmRSS, RssAnon, RssFile on Linux).
5. **Labels** (optional): capture the features of the batch's planned label rows, then release the labels planned at *t − delay* into the label store.
6. **Policy + updater** (optional): if more batches follow and the policy opens an opportunity, update from the store's labels.
   - An opportunity with no new labels is skipped for every updater.
   - An effective update (training rows > 0 and predictions changed) bumps the model version, restarts the policy cooldown and tells the monitor.

The coordinator holds no algorithm. Inference, monitoring, triggering, label selection, fitting and validation are components (`pipeline/kernel/contracts.py`). A **disabled component is `None`**:
- it is never imported, constructed, allocated or called;
- no other algorithm is substituted;
- the run record lists which slots were enabled (`coordinator.components`).

Invalid combinations are refused at construction (a policy without an updater, an updater without labels) and again at configuration time (`pipeline.bench.registry`).

| Slot | Contract | M2 implementations | Later |
| --- | --- | --- | --- |
| source | iterable of `Batch(t, segment, rows, row_uid, X)` with `len` | `WorkloadSource` (all four ingestion strategies), `ReplayPlanSource` | parallel map stage (M7) |
| model | `predict(batch) -> Output`, `state()`, `version_info()`, `digest(output)` | `FrozenForest`, `StrategyModel`; **M4:** `RetrainableForest` | — |
| sink | `write(batch, output)`, `close()` | `PredictionFiles` (bounded `.npy`), `MemorySink` | — |
| labels | `LabelFlow(source, LabelStore)` | `WorkloadLabelSource`, `ReplayPlanLabelSource` | — |
| monitor | `start(model)`, `observe(batch, output, coordinator)`, `model_changed(model)` | `DetectorMonitorAdapter` (existing Android detector); **M3:** `PsiMonitor` (B1, [guide](drift-monitor.md)); **M4:** `AdaptivePsiMonitor` (uncertainty recalibration) | mergeable / parallel PSI (M5, [plan](../plans/psi-aggregation-integration.md)) |
| policy | `name`, `opportunity(t, signals)`, `done(t, performed)` | existing `ScheduledPolicy`, `AlarmPolicy` (unchanged); **M4:** `BatchSetPolicy` (day boundary, random-matched, oracle onset), `CooldownAfterAttempt` wrapper | — |
| updater | `update(UpdateContext) -> info` | `StrategyUpdater` (existing strategies); **M4:** `RefitUpdater` (full refit, optional multi-class gate; [guide](retraining.md)) | — |
| retrieval | `RetrievalBackend` (open / query / close / describe) | none: boundary only ([integration](retrieval-integration.md)) | M6, after calibration |
| history | `HistoricalReference` (base training data, REF rows; lazy) | arrays (Android), workload TRAIN | — |

**Bounded coordinator state.** With `retain_events=False` (the CESNET online path) the coordinator keeps no event dicts in RAM: events go to `events.jsonl` as they happen. Only compact per-batch arrays remain (latency, rows and per-batch resident memory: 8 bytes each per series). State therefore grows per batch (about 42 B), not per flow. The Android reference path keeps events in memory, because the post-hoc row reconstruction needs them.

**Model provenance.**
- Version 0 is the deployed artifact (its SHA-256 and model key, or the Android forest's trees and threshold).
- Each effective update appends `{version, from_batch, reason, …}`.
- Every batch event carries the version that predicted it.

## Label store

| Population | Where it lives | Who reads it |
| --- | --- | --- |
| Ground truth for evaluation | The workload label sidecar via `EvaluationLabels` | The post-hoc evaluator only; the coordinator never receives it |
| Planned, not yet released | The label source (`LabelOracle`, the replay plan) | Nobody before release |
| Online-available | `LabelStore.available()` | Updaters and monitors, from release on |
| Retraining-eligible | `LabelStore.training()`: available and not validation | Candidate fitting |
| Validation | `LabelStore.validation()`: available and validation | Gates |
| Historical reference | `HistoricalReference.base()` / `.reference()` | Updaters and monitors; loaded only on first call |

**Leakage rules** (`tests/test_label_store.py`):
- **Delay:** a release whose origin is later than *t − delay* is refused (`LeakageError`), and releases must arrive in strictly increasing *t*.
- **Plan membership:** planned rows that are not in their batch are refused, and so is a release whose rows do not equal what was planned.
- **Captured features:** features come from the batch in which the rows were predicted (the pending buffer holds at most *delay* + 1 batches). A release without captured features is refused.
- **Partitions:** validation membership is a deterministic hash of the row's identity, salted with the workload's label seed and set by `labels.validation_fraction`. Training and validation are therefore disjoint and identical in every arm.
- **Evaluation rows:** evaluation-only STREAM rows can never be released; the workload plan excludes them and `LabelOracle` checks it.

**Consumption:** `unconsumed()` and `mark_consumed()` keep the existing runner's semantics: an update sees the labels released since the last update that consumed labels.

**Backends** (the default `chunk_rows` is 8,192 and configurable; the M2 matrices use 256 and 32 so that spilling really happens):
- **`memory`:** released rows and their features stay in RAM.
- **`disk`:** at most `labels.chunk_rows` rows stay in RAM; segments are appended as `.npy` files.

In both, views materialize the requested rows at update time, as the existing runner does with `data.X[all_rows]`.

## Arms on the coordinator

| Arm | Enabled slots | Purpose |
| --- | --- | --- |
| B0 | source, model, sink | Frozen inference (unchanged from M1; now on the coordinator) |
| B0L | B0 + labels | Label collection into the store with no consumer. Measures the label-store cost; predictions must equal B0's |

| B1 | B0 + monitor (passive PSI; M3) | Monitoring cost and drift record; predictions must equal B0's |
| B2, B2r, B3, B4u, B4, B-orc | B0L + policy + updater + history (+ monitor, except B-orc) (M4) | Retraining arms ([guide](retraining.md)) |

All other arms are registered and refused until their components exist.

## Correctness

| Check | Evidence |
| --- | --- |
| Coordinator = `run_strategy` on the existing fixtures | `tests/test_coordinator_differential.py`. All five strategies under the scheduled policy; keep, full retrain, threshold retune and the gate under the alarm policy with the existing `DetectorMonitor`, with and without recalibration. Equal per-batch rows (order, phase, opportunities, trees, threshold, confusion matrices, per-app counts with released-label flags, detector signals), equal update logs (skipped opportunities, labels released / new, consumption, gate decisions, trees after) and bitwise-equal probabilities. The fixture exercises alarms, skipped opportunities, accepted and rejected gate decisions, and a trained-but-unchanged threshold update (no version bump) |
| B0 on the coordinator = M1 | Fixture: predictions equal a direct per-batch loop (`tests/test_coordinator_cesnet.py`). Real data: byte-identical outputs and event traces versus the M1 run (`experiments/m2_equivalence_check.py`) |
| B0 never opens labels | The online phase runs with the workload's `labels/` directory deleted |
| B0L predictions = B0 predictions | Fixture (memory and disk backends) and real data |
| Label leakage | `tests/test_label_store.py` |

## M2 measurements

See the section of the same name in [the experiment framework](experiment-framework.md#m2-measurements).

## How M3 plugged in (no coordinator change)

Done in M3 as described below, without changing the coordinator: see [the B1 guide](drift-monitor.md).

The B1 monitor is a component with `start` / `observe` / `model_changed`:
- `start` calibrates on CAL with `drift_psi.calibrate`.
- `observe` bins the batch with the schema edges and computes PSI counts, the uncertainty share and the predicted-class PSI (architecture section 4.3).
- `model_changed` recalibrates.

**Passive monitoring (B1)** is a monitor without a policy. **Active monitoring** adds `AlarmPolicy` with an updater (M4). The registry needs `drift` in `IMPLEMENTED_COMPONENTS` and B1 marked implemented. The run record fields (`adaptation.drift_alarms`, signals in events) already exist.
