# Local parallel replay prototype

**Status: partial, not a complete adaptive pipeline.** The approved [implementation specification and checklist](../plans/local-parallel-replay.md) was recovered from the prior approved conversation because the named file was not present in this checkout. No AWS infrastructure or existing experimental result was changed. The prototype provides a development-shard repartitioner, explicit process worker task/result types, ordered reduction and a training-free comparison runner. **The full-development equivalence and performance matrix have not run**, and scheduled/alarm-triggered model updates and recalibration are not implemented in this parallel runner.

## Implemented and verified

- `experiments.parallel_replay_store` verifies the source staged manifest and each original shard hash, rejects reserved or non-replay capture IDs, and writes 130 per-batch feature files with eight 125-row Parquet row groups. Workers receive only `id` and `x`; labels, rank, capture and phase are written to separate coordinator-only sidecars. No raw or reserved dataset is scanned by this conversion.
- On `results/bounded_store_20261125`, one local conversion to `results/parallel_store_20261125` took **0.334 s**, peak process RSS **182.5 MiB**, and wrote **15,086,544 bytes** of Parquet. A separate Arrow-column comparison checked all feature bytes, ordered row IDs, labels, capture IDs, phases and ranks for all **130,000 rows** against their source shards. The prior bounded-store generation and original in-memory plan creation are not included. This is not a performance comparison.
- `pipeline.parallel_replay` has explicit immutable task and result types. A worker loads a hash-checked model/reference, enforces one thread, reads only its row group, returns ordered IDs and float64 probabilities, integer PSI counts, and integer flag/uncertainty counts. The reducer validates versions, row ranges, hashes, and histogram dimensions, then restores partition order and applies the existing PSI smoothing and alarm functions once. Tasks verify the complete worker-file hash as well; the repeated file reads are intentional integrity overhead and must be included in future timings.
- `tests.test_parallel_replay` exercises a small synthetic RF and Parquet with a direct path and spawn pools of one and two workers. It checks probabilities, PSI, and alarms, reversed result order, duplicate/missing partitions, stale versions and invalid counts. `tests.test_bounded_replay` separately verifies a synthetic accepted gate update for the **existing sequential** disk prototype; that test does not establish a parallel adaptive update.

## Admission blocker and unmeasured work

The inspected host is an 8-core, 16-GiB Apple M2. The approved plan reserves 4 GiB for the OS and other workloads. On attempted real-model direct execution, available memory was **4.33 GiB**, below the **5.70 GiB** admission requirement (4 GiB reserve plus an estimated 1.7 GiB for one model-loading process). The process refused before loading the forest or creating output. Swap was already heavily used. This is a conservative preflight estimate, not a measured worker USS. Do not reduce the reserve or treat this refused run as a performance result. No real-model equivalence, throughput, speedup, efficiency, parallel-memory, training-time or communication benchmark is available from this attempt.

The current `experiments.local_parallel_replay` is a training-free candidate runner only. It pins the original forest, plan, reference and threshold hashes, checks the development sidecars, and requires each batch's probabilities, row IDs, PSI and alarms to match the existing saved bounded-replay events. It sets numeric-library thread limits before imports and checks a fixed admission reserve. It records local pickle payload sizes and samples process RSS at batch boundaries; those are neither physical IPC/network bytes nor reliable transient peak-memory measurements. Its pool construction is lazy, so startup is included in the first batch rather than the pool-constructor timer. **Do not report performance from it until the full reference equivalence passes** and process-tree sampling, cold/warm trials, actual CPU-budget controls and workload repetitions are implemented.

## Reproduction

Requires the existing saved v1 model, frozen reference, thresholds, staged development shards and bounded-replay event oracle. Use unique paths; `results/` is Git-ignored.

```sh
python3 -m experiments.parallel_replay_store --source results/bounded_store_20261125 --output results/parallel_store_unique
python3 -m unittest tests.test_parallel_replay tests.test_bounded_replay
python3 -m experiments.local_parallel_replay --store results/parallel_store_unique --output results/parallel_direct_unique --workers 0
python3 -m experiments.local_parallel_replay --store results/parallel_store_unique --output results/parallel_pool1_unique --workers 1
python3 -m experiments.local_parallel_replay --store results/parallel_store_unique --output results/parallel_pool2_unique --workers 2
```

The latter commands fail closed if available memory is below the reserve plus 1.7 GiB per loading process. `--workers 0` runs the map/reduce directly; 1/2/4/8 use spawned processes. They are candidates for correctness verification, **not** the completed benchmark matrix. The current per-worker full-file checksum scans each batch file once per task and is included in worker read time. No hardware affinity is enforced. The labels and policy are not processed in these runs.

## Remaining milestones and AWS handoff

1. On a host satisfying the approved memory admission rule, verify the entire development trace in direct, one-worker and two-worker modes before measuring speed. Add stronger per-process RSS/USS sampling, true startup/model-load timing, fixed-output tracing and three alternating-order trials; only then consider 4/8 workers.
2. Integrate the unchanged delayed-label schedule, disk-backed cumulative labels and scheduled gate. Add model-artifact publication and worker reload checks on acceptance, including a synthetic accepted-update fixture. Current workers pin one model for their lifetime and do **not** yet implement model-version changes.
3. Implement active alarm policy, cooldown and post-accept detector recalibration; compare against an independent sequential active-monitor oracle. Physically isolated development training/calibration inputs are needed before a real adaptive run. Then separately execute the 1×/4×/8× in-memory vs disk and scheduled/alarm matrices from the specification.
4. Worker tasks currently contain local file paths and Python dataclasses; a remote transport needs versioned wire schemas, immutable S3 artifact locators and checksums, model publication barriers, explicit reducer synchronization and IPC/network accounting. Coordinate those details with the AWS owner; the present code does not launch cloud jobs or claim network scalability.
