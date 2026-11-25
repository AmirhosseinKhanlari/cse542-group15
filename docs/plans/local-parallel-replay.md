# Local parallel adaptive replay: implementation specification

**Status:** implementation in progress. This document restores the approved plan from the prior conversation: it was presented to the team but, because that session was read-only, was never written to the requested path. The [project roadmap](scalable-adaptive-replay.md) remains authoritative for project goals. Implementation checklist and deviations belong here; results belong in the developer guide.

## Contract

- A single ordered coordinator holds policy, release schedule, model version and detector thresholds. Workers have private state and process contiguous partitions of one logical batch using one pinned model and frozen reference. Do not schedule the next batch before the current batch's update decision and post-accept recalibration are resolved.
- Use spawn-based `ProcessPoolExecutor`, long-lived workers, one CPU thread per worker, immutable hash-identified model/reference/threshold artifacts, explicit serializable task/result objects, one logical batch in flight and at most P outstanding tasks. Use the same map/reduce kernel directly for the single-thread reference. A worker verifies artifact versions; the reducer rejects duplicate, missing, overlapping, out-of-order or stale partitions, restores rows by ordinal and sums integer histograms before existing smoothing/PSI/alarm calculations.
- Preserve strict threshold rules, record ordered row IDs, exact probabilities where deterministic, integer counts, detector signals, alarms, label-release timing, update decisions, cooldown and model versions. Test synthetic acceptance followed immediately by a new-model batch; do not claim alarm-triggered/recalibrated replay until it is implemented and verified.
- Repartition existing **development-only staged shards**, not the shared raw dataset, to one Parquet file per logical batch with eight contiguous 125-row groups. Separate coordinator-only label/release sidecars from worker features. Validate original shard hash, capture whitelist and reserve guard before writing. Preparation is separately benchmarked; this does not make the original in-memory mixed-plan builder out of core.
- Keep cumulative labels on disk; load ordered label features only at update boundaries where needed, and explicitly report that the current sklearn RF full fit remains in memory. Existing saved plans, policies, models and historical outputs must remain intact.

## Checklist

- [ ] Pin inputs, per-process threading and baseline; inspect available memory and CPU topology.
- [ ] Build isolated bounded row-group preparation and label sidecars; verify every row and label rank.
- [ ] Implement explicit task/result and fixed-bin histogram map/reduce with deterministic ordering.
- [ ] Test training-free direct vs one/two-worker equality, including delayed/out-of-order, duplicate, missing and stale results.
- [ ] Test scheduled gate equivalence including accepted update and first subsequent model version.
- [ ] Test active alarm policy, cooldown and detector recalibration on an accepted update; use synthetic inputs if physically isolated calibration data are unavailable.
- [ ] Only after correctness, run processing and adaptive benchmarks using same fixed workloads and record startup, preparation, latency, throughput, IPC, aggregate/worker RSS, training and synchronization. Compare 1/2/4/8 workers with sequential and native multicore where safe. Use three trials, original/4×/8× systems-only replay and report skipped configurations.
- [ ] Publish reproduction instructions, results, explicit deviations and AWS handoff; no cloud infrastructure changes.

## Fixed resource and benchmarking rules

Single-thread RF scoring per worker and single-thread BLAS/OpenMP/Arrow; coordinator/reducer CPU is counted, and P workers + coordinator are reported separately from available cores. On the observed 8-core, 16-GiB M2, first estimate incremental worker footprint and reserve 4 GiB for the OS and other processes; do not escalate while admission would violate the reserve or materially increase swap. Eight workers plus a coordinator are oversubscribed; report as such if safely runnable. Record cold startup separately from warm steady-state replay, aggregate concurrent RSS and per-process peaks without adding independent peaks as though simultaneous; RSS can double-count shared pages. IPC is serialized task/result payload, not physical network traffic. Fixed-workload speedup is `T_sequential/T_parallel`, worker efficiency `speedup/P`; report `speedup/(P+1)` conservatively as well. No claim of actual multi-machine network performance.

## Required tests and blockers

Re-use `tests/test_bounded_replay.py`, `tests/test_replay_regression.py`, gate/policy tests and standalone detector tests. Exact counts and alarms must match; no results from failed equivalence runs count as performance evidence. If physical isolation, memory admission or a required adaptive reference is unavailable, record the blocker and leave that benchmark unexecuted. Compute timings and memory must distinguish preparation, loading/model broadcast, inference, histogramming, reduction/barriers, label handling, training, validation/recalibration and output; do not add overlapping parallel worker times as wall time. Amdahl's law is descriptive using the measured direct baseline. AWS artifacts, scheduling and deployment are owned by the teammate and remain untouched.
