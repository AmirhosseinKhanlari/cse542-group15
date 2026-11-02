# Interfaces and AI handoff

Start with `pipeline/interfaces.py` and inspect the code before making changes. These contracts are provisional: coordinate with component owners before changing them.

| Contract | Current behavior |
| --- | --- |
| `Batch` | `batch_id`, feature DataFrame, label Series, optional metadata DataFrame; row positions align |
| `Classifier.predict(features)` | Returns one prediction per flow |
| `DriftDetector.check(batch_id, features, predictions)` | Returns `DriftResult` containing `detected` and measurements |
| `DecisionEngine.decide(drift)` | Returns a `Decision` with action, reason, and estimated cost |
| `orchestrator.run(...)` | Connects the components and records per-batch accuracy and decisions |

`pipeline.parquet_replay.ParquetPartitions` supplies separate training and replay iterators of `Batch` objects with metadata (each iterator starts IDs at 0). `pipeline.partitioning` also supplies a CSV training `Batch` (ID -1) and replay batches with metadata; `pipeline.replay` yields already-ordered batches with no metadata. The orchestrator does not pass labels or metadata to the classifier or detector, and uses labels for evaluation only. It does not train a classifier, calibrate a detector, or execute decisions. The decision interface may need extension when real cost-aware logic arrives.

For an AI contributor: read [the index](../index.md), the relevant guide, and current source and tests first. Preserve component boundaries and existing changes; integrate a teammate's implementation through the current contracts or a coordinated adapter. Update the applicable guides and add tests when behavior or contracts change. Distinguish implemented behavior from plans, and document leakage or data-availability assumptions. Do not expose evaluation labels to model components without an agreed experiment design.

For Parquet training, consumers receive batches rather than one complete training DataFrame; batch-wise training support depends on the classifier implementation. Pass `parts.replay_batches()` to the existing orchestrator. See [data and partitioning](../data/partitioning.md) for schema, preprocessing and memory limits.

The standalone [Random Forest baseline](classifier.md) implements `predict` and supports training from batches, saving and loading. The baseline experiment evaluates replay directly; it does not invoke the mock detector or decision engine.

`pipeline.app_partitioning.AppDisjointPartitions` provides the same training and replay batch iterators over whole-app splits, plus app IDs and family/class counts in `summary`. It filters the sorted input lazily. See [partitioning](../data/partitioning.md#app-disjoint-partitioning) for guarantees and limitations.
