# Interfaces and AI handoff

Start with `pipeline/interfaces.py` and inspect the code before making changes. These contracts are provisional: coordinate with component owners before changing them.

| Contract | Current behavior |
| --- | --- |
| `Batch` | `batch_id`, feature DataFrame, label Series, optional metadata DataFrame; row positions align |
| `Classifier.predict(features)` | Returns one prediction per flow |
| `DriftDetector.check(batch_id, features, predictions)` | Returns `DriftResult` containing `detected` and measurements |
| `DecisionEngine.decide(drift)` | Returns a `Decision` with action, reason, and estimated cost |
| `orchestrator.run(...)` | Connects the components and records per-batch accuracy and decisions |

`pipeline.parquet_replay.ParquetPartitions` supplies separate training and replay iterators of `Batch` objects with metadata (each iterator starts IDs at 0). `pipeline.partitioning` also supplies a CSV training `Batch` (ID -1) and replay batches with metadata; `pipeline.replay` yields already-ordered batches with no metadata. The orchestrator validates batch lengths, does not pass labels or metadata to the classifier or detector, and uses labels for evaluation only. The drift adapter also rejects known label, identity and metadata columns inside its feature input. It does not train a classifier, calibrate a detector, or execute decisions. The decision interface may need extension when real cost-aware logic arrives.

For an AI contributor: read [the index](../index.md), the relevant guide, and current source and tests first. Preserve component boundaries and existing changes; integrate a teammate's implementation through the current contracts or a coordinated adapter. Update the applicable guides and add tests when behavior or contracts change. Distinguish implemented behavior from plans, and document leakage or data-availability assumptions. Do not expose evaluation labels to model components without an agreed experiment design.

For Parquet training, consumers receive batches rather than one complete training DataFrame; batch-wise training support depends on the classifier implementation. Pass `parts.replay_batches()` to the existing orchestrator. See [data and partitioning](../data/partitioning.md) for schema, preprocessing and memory limits.

The standalone [Random Forest baseline](classifier.md) implements `predict` and supports training from batches, saving and loading. The baseline experiment evaluates replay directly; it does not invoke the mock detector or decision engine.

`pipeline.app_partitioning.AppDisjointPartitions` provides the same training and replay batch iterators over whole-app splits, plus app IDs and family/class counts in `summary`. It filters the sorted input lazily. See [partitioning](../data/partitioning.md#app-disjoint-partitioning) for guarantees and limitations. `pipeline.app_groups.AppGroups` builds on it to provide the four shared app groups (training, validation, detector calibration, replay) from the committed `splits/app_groups.json`, with `batches(data, group)` returning the same `Batch` objects; see [app groups](../data/app-groups.md).

**Reserved final test.** `pipeline.reserve` guards the final-test captures of `splits/app_groups_v3.json`: `app_batches`, `AppDisjointPartitions`, `AppGroups.batches`, the global-timestamp `ParquetPartitions` and the legacy CSV loader `load_timestamp_partitions` raise `ReservedDataError` before reading them (and refuse to read at all if the manifest is missing), unless the caller passes `allow_reserved=True` or sets `CSE542_ALLOW_FINAL_TEST=1` (to reproduce results from before 2026-11-20). Use `AppGroups.final_test_batches(data, final_evaluation=True)` only for the final, frozen evaluation.

**Package identity.** Several captures can record one Android package. Code that groups captures (folds, app pieces) should use `AppGroups.identity`, which returns the package for v3 groups. The mixed-batch pools (`pipeline.mixed_windows.build_pools`) cache one model's probabilities; a strategy that updates the model must score flows again rather than reuse them.

The [drift adapter](drift-detection.md) implements `DriftDetector.check` using a separately fitted reference and calibrated thresholds. It obtains probabilities through `BaselineClassifier.predict_adware_probability` and keeps replay labels outside the detector.

## Code quality and remaining integration decisions

The orchestrator rejects batches whose feature, label, or metadata lengths differ. The calibrated adapter rejects known identity, label, and metadata columns in a reference or feature frame before invoking the probability callback; it still requires an independently calibrated reference and thresholds. It can omit accumulated measurement history with `retain_history=False` for long streams. These checks preserve valid prediction and alarm behavior; they do not prove that an arbitrary feature is free of leakage.

The app partitioner retains only app assignments and summaries after scanning metadata. The Parquet replay reuses its buffered Arrow table when slicing batches. Further work includes detector artifact provenance, bounded result streaming for very long runs, and avoiding two forest traversals for prediction and probability. These decisions are tracked in [plans](../plans/next-steps.md).
