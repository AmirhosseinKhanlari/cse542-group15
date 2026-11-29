# Mergeable and parallel PSI aggregation: audit and integration plan

**Status: M5 implemented (2026-11-29): B1m (mergeable PSI, local inline or process workers, rows from memory, the
exported store or offline bins) runs on the coordinator; B1d is prepared (CESNET store export consumed unchanged by
`spark/psi_dev.py`) and refused locally. Implementation, tests and measurements: §6–§8. Sections 1–5 are the audit and
plan written during M4.**
- It is a **separate milestone after M4** (M5 in the [architecture plan](pipeline-ablation-architecture.md#9-staged-implementation-and-migration-plan)).
- The B1 sequential monitor (M3) stays unchanged as the **baseline**.
- The comparison is registered as the planned family `psi_aggregation`, with arms B0 (PSI disabled), B1 (sequential PSI), B1m (mergeable PSI, `psi_aggregation.workers` 1, 2, 4) and B1d (distributed aggregation, AWS, export only). Its matrices are `configs/bench/matrices/psi-aggregation-{baselines,planned}.yaml`; their B1m and B1d cells are refused until implemented.

## 1. Audit: what exists, where, and in which language

| Implementation | Where (branch) | Language | What it does | State |
| --- | --- | --- | --- | --- |
| `drift_psi.bin_indices`, `psi_from_bins`, `_smooth`, `psi`, `calibrate`, `alarms` | `drift_detection/drift_psi.py` (all branches; teammate-owned) | Python (pandas, NumPy) | Sequential reference: bin every row once, then per-feature `bincount`, smoothing and PSI | Used by B1 (M3) unchanged |
| `merged_psi` | `experiments/bounded_replay.py` (this branch) | Python, NumPy | **Local mergeable proof:** per-part `bin_indices`, int64 `bincount` per feature, counts summed, then `_smooth` + `psi` once | Tested equal to `score_window` (edges, empty bins, NaN/inf, invalid feature) and byte-identical on the 130-batch Android development replay. Sequential, one process |
| `pipeline/parallel_replay.py`: `Task`, `Result`, `map_partition`, `reduce_batch`, `dispatch_batch` | this branch | Python, `concurrent.futures` process pools | **Local MapReduce:** versioned, hash-checked tasks per row group. The worker does RF inference, binning, int64 counts, and flag and uncertainty counts. The reducer validates identities, order and versions, sums counts and finalizes PSI and alarms once. Bounded dispatch with payload accounting | `tests/test_parallel_replay.py` (direct, 1 and 2 workers, synthetic). Real-data direct and 1-worker runs matched all 130 Android batches. **Two real-model workers were never run** (host memory admission). **Binary-only** (`classes_.index(1)`, adware flag rate). Not connected to labels, policy or updates |
| `experiments/local_parallel_replay.py`, `experiments/parallel_replay_store.py` | this branch | Python | Training-free runner and per-batch Parquet store for the Android development workload | Correctness candidates only; no performance claims ([guide](../developer/local-parallel-replay.md)) |
| `spark/psi_spark.py` (S, D1–D4), `psi_bench.py`, `psi_dev.py`, `psi_summary.py` | this branch (from `docs/research-roadmap-20261128`; AWS owner) | Python (PySpark) | **Distributed MapReduce** of the same integer counts. D4 = in-mapper numpy histograms + `reduceByKey(np.add)`. `psi_dev` has versioned tasks and coordinator-side checks | Run on EC2 (2026-11-25): every variant equal to S. D4 is 2.2× faster with 4 workers at ×10 (1,000-flow windows) ([results](../developer/aws-spark.md#full-benchmark-2026-11-25)). `psi_dev` tested locally, not on EC2 |
| Rust (`rust/flow_index`) | this and the Rust/AWS branches | Rust | **No PSI implementation.** Its "histogram" code is kNN distance histograms and Mantis/bitmap retrieval | Not relevant to PSI aggregation |
| `pipeline/kernel/monitor.py` (B1) | this branch (M3) | Python | `bins(...)` = `bin_indices`, then `psi_from_bins`, per coordinator batch | **M3 uses the standalone detector's sequential functions, not the mergeable implementation** |

**Equivalence of semantics.** `psi_from_bins` per feature computes `psi(expected, _smooth(bincount(col[col >= 0]).astype(float)))`. The mergeable path computes `psi(expected, _smooth(Σ_parts bincount(col_part[col_part >= 0])))`. Integer sums are exact and order-independent, and `_smooth` divides by the same total, so the two give **bitwise-identical** PSI. The probe below checks this on real CESNET batches. Averaging worker-local PSI would not be equivalent and is never done.

## 2. Where B1's 4.6 ms per batch goes, and what aggregation can buy

`experiments/pipeline-ablation/probes/psi_aggregation_probe.py` was run read-only on the S0 100K workload with its M3 calibration. Evidence: `experiments/pipeline-ablation/evidence/m4_20261129/psi_aggregation_probe.json`. Results are filled in §2.1 below.

### 2.1 Probe results

Linux container, one thread, S0 100K STREAM (111 features), up to 200 batches per size, best of 3. The *k* parts run **in one process**, so the table measures the per-part fixed cost; it is not a parallel run. All times are ms per batch.

| Batch rows | Sequential B1 path | of which `bin_indices` | of which `psi_from_bins` | Merged, k = 1 | k = 2 | k = 4 | Map per part (k = 4) | Reduce + PSI | PSI bitwise equal | Features pickled per part (k = 1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 5.7 | 4.0 | 1.7 | 6.0 | 10.1 | 18.1 | 4.1 | 1.6 | yes (all batches, all k) | 44 KB |
| 500 | 7.0 | 4.9 | 2.0 | 7.6 | 11.9 | 19.5 | 4.5 | 1.6 | yes | 218 KB |
| 2,000 | 11.8 | 8.6 | 3.3 | 13.4 | 17.3 | 25.5 | 6.0 | 1.6 | yes | 872 KB |
| 5,000 | 21.1 | 15.7 | 5.6 | 24.7 | 29.0 | 37.2 | 8.9 | 1.6 | yes | 2.2 MB |

- The sequential path costs 7.0 ms at 500 rows here, against 4.6 ms for the monitor span measured inside the M3 runs. Host load differs between sessions; compare only within one session.
- Result payloads are 6.9 KB per part (int64 counts) at every size.

### 2.2 Interpretation

- **The cost is mostly fixed per call, not per row.**
  - Binning costs about 3.8 ms per call for 111 features (a pandas conversion and a `searchsorted` per feature), plus about 2.4 µs per row.
  - Reduce + PSI costs a constant 1.6 ms per batch: 111 Python-level `_smooth` + `psi` calls.
- **Splitting a batch repeats the fixed cost.**
  - Even with perfect parallelism and free communication, the best case is the per-part map time plus the reduce.
  - 500-row batch with 4 workers: 4.5 + 1.6 = 6.1 ms, against 7.0 ms sequential, so at most about 13% faster.
  - 100 rows: no gain.
  - 5,000 rows: 8.9 + 1.6 = 10.5 ms, against 21.1 ms, so about 2× at best.
- **Process workers add serialization and transfer:** 218 KB of features per 500-row batch, unless workers read their own row ranges from the materialized shards, as `parallel_replay` does. That transfer is not measured here.
- **Conclusion: the 4.6 ms at 500-row batches cannot be reduced meaningfully by row-parallel aggregation.** It can be reduced by semantics-preserving *sequential* changes, measured as separate variants under the same bitwise gates:
  - vectorized binning without the per-feature pandas conversion;
  - a vectorized reduce over the 111 features;
  - pre-binned int8 shards written offline with the schema edges.
- Mergeability matters for **scale and placement**: windows of several thousand flows, pipelining whole batches across workers (batch-parallel rather than row-parallel), and multiple hosts. It is what keeps parallel and distributed monitoring exact. The `psi_aggregation` comparison must therefore include larger batch sizes, not only 100 and 500.

## 3. Integration into the shared coordinator

The architecture already splits the monitor into `map` (per partition, integer counts, mergeable) and `decide` (reduce, PSI, alarms) (§4.1 `Monitor.map/decide`). The plan reuses the existing pieces.

| Piece | Reuse | New |
| --- | --- | --- |
| Count map | `merged_psi`'s per-part `bin_indices` + int64 `bincount`; `parallel_replay.map_partition`'s counting (without the forest for a monitor-only map) | A `HistogramMap` callable over `(rows, X)` returning int64 counts per feature and the valid-row totals |
| Reduce and decide | `parallel_replay.reduce_batch`'s validation (identities, order, versions, dimensions, no negative counts), then `drift_psi._smooth` + `psi` + `alarms` once | Multi-class uncertainty: the count of `max_probability < confidence` from the coordinator's inference output. The flag rate is held at 0, exactly as B1 |
| Executors | `dispatch_batch` (bounded outstanding tasks, payload bytes) with `spawn` process pools and one thread per worker; Spark `psi_dev` for B1d | `inline` (merged in the coordinator process: isolates the merge cost), `process` (1, 2, 4 workers), `spark` (export to the AWS workstream) |
| Monitor component | `PsiMonitor` interface (`start`, `observe`, `model_changed`) | `MergeablePsiMonitor`: same thresholds, same reference, same events, same `psi.npy`; `observe` = map over row partitions, then decide. `AdaptivePsiMonitor`'s recalibration applies unchanged, because recalibration uses the same `calibrate` |
| Configuration | arm = aggregation implementation (`drift.aggregation`: sequential B1, mergeable B1m, distributed B1d) | `psi_aggregation.workers`, `.executor`, `.partition`: separate settings, part of the cell identity only for non-sequential arms (B1 ids unchanged) |

**Ordering and determinism.** The coordinator stays the single decision path. For a given batch, `observe` returns only after the reduce, so alarms, policies and updates see exactly the same signals in the same order. Pipelining (mapping batch *t* + 1 while batch *t* is decided) is a later variant and must keep this property.

**Data isolation.** Workers receive features (or shard row ranges) and the frozen reference and threshold hashes, never labels: the same rule as `parallel_replay` and `features_only`.

**Model updates (M4 arms).** A monitor-only map needs no model: the uncertainty counts come from the coordinator's inference. If inference is also mapped (the M7 parallel map stage), worker model versions follow `parallel_replay`'s version and hash checks, and publication uses M4's versioned artifacts.

## 4. Benchmark design (`psi_aggregation` family)

| Configuration | Arm | Setting |
| --- | --- | --- |
| PSI disabled | B0 | — |
| Sequential PSI (baseline) | B1 | — |
| Mergeable, 1 worker | B1m | `psi_aggregation.workers: 1` (`executor: inline` and `process`, to separate merge cost from IPC) |
| Mergeable, 2 workers | B1m | `workers: 2` |
| Mergeable, 4 workers | B1m | `workers: 4` |
| Distributed aggregation | B1d | AWS experiment later (export only; Spark `psi_dev` transport) |

**Fixed:** workload, model artifact, reference, binning, smoothing, thresholds and alarm rule; monitoring every batch; core budget (workers + coordinator ≤ allotment); memory cap; Linux container.

**Varied:** batch size, through workload specs at 100 and 500 flows now, adding 2,000 and 5,000 (new specs, same days and caps); and workers.

**Correctness gates** (a cell is not verified otherwise):
- per-batch PSI bitwise equal to B1;
- identical alarm decisions and `features_over`;
- identical `psi.npy` digest;
- identical predictions (to B0).

**Measurements:**
- histogram construction (map) time;
- reduction time;
- PSI and decision time;
- serialization bytes and time, and communication (submit to result) time;
- end-to-end throughput and batch latency (p50, p95, max);
- peak memory of the process tree (coordinator plus workers, USS where available);
- speedup over B1 and over B1m with 1 worker;
- parallel efficiency (speedup ÷ workers).

## 5. Dependencies and risks

- **Host memory and cores.** The Android parallel runs hit memory admission at two real-model workers (1.7 GiB per process). CESNET models are about 19 MB and a monitor-only map loads no model, so this risk is small for B1m. Colima's VM core count bounds the worker axis: record it, and do not oversubscribe.
- **Teammate code** (`drift_psi.py`) stays unchanged. `parallel_replay.py` and `bounded_replay.merged_psi` are reused by import or adaptation without changing their behaviour. Their tests must keep passing.
- **AWS (B1d)** belongs to the AWS workstream (Spark `psi_dev`). This repository only exports jobs; no provisioning.
- **Expected result** (from §2.1). Splitting a 500-row batch across workers saves at most about 13% before communication costs, so it probably loses. Report that honestly. The headline comparison is at 2,000–5,000-row batches and with batch-parallel pipelining, alongside the sequential optimizations (vectorized binning, vectorized reduce, pre-binned shards), which are measured as separate variants under the same correctness gates.
- **Batch-size workloads.** Specs with 2,000 and 5,000 flows per batch are needed (same days and caps, new workload ids). The label plan scales with the batch, so these workloads also change label granularity. Use them for the monitoring-cost comparison only.
