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

## 6. M5 implementation (2026-11-29)

`pipeline/kernel/aggregation.py`; tests in `tests/test_psi_aggregation.py`.

| Piece | Reused unchanged | New in M5 |
| --- | --- | --- |
| Tasks | `psi_dev.Task` (wire `psi-dev/1`, feature-order, reference and PSI-threshold hashes); `run_id` carries `/v<model version>` | Construction from coordinator batches (`MergeableEngine.tasks`); `partitions` fixed per batch, independent of the worker count |
| Worker, `store` source | `psi_dev.count_shard` (reads its row group of the exported store, `bin_indices`, int64 counts, valid totals) | `export_store`: the workload STREAM in `psi_dev` store format (also the B1d input) |
| Worker, `memory` source | The counting lines of `count_shard` / `merged_psi` | `count_memory`: features sent with the task (pickled) |
| Worker, `bins` source | `bincount` per feature | `count_bins`: offline int8 bins from `bin_indices` (prepare phase P4), memory-mapped by the worker |
| Reducer | `psi_dev.reduce_window` (membership, identity, order, duplicate / stale checks; integer sum; `_smooth` + `psi` once) | — |
| Alarm | `drift_psi.alarms` with the coordinator's uncertainty share (flag rate held at 0, as B1) | `MergeableMixin.observe` (same events, `psi.npy` and signals as `PsiMonitor`) |
| Executors | `concurrent.futures` with spawn processes and one thread per worker (as `parallel_replay`) | `inline` (no workers) and `process` (1, 2, 4) |

Configuration: `psi_aggregation.{mode, executor, workers, source, partitions}`.
- The mode is the arm's `drift.aggregation` (B1m = mergeable, B1d = distributed), or `psi_aggregation.mode` for any other drift arm, for example B3 with mergeable aggregation.
- The section enters the cell identity only when the effective mode is not sequential, so every B0–B4 cell id is unchanged.

## 7. Verification

| Check | Result |
| --- | --- |
| Every source × executor equals sequential B1 (fixture) | `psi.npy`, `drift_events.jsonl` and per-batch signals byte-identical for `memory` / `store` / `bins` × `inline` / 1 / 2 process workers |
| Merged counts = direct counts of the whole batch | Equal per feature and batch; PSI equals `psi_from_bins` |
| Averaging partition PSI would be wrong | Guard test: the mean of two partitions' PSI differs; the merged PSI equals the sequential one |
| Real data, 2 runs × 72 B1 / B1m cells (400K stream, batches of 500 and 5,000, workers 1 / 2 / 4, three sources, inline) | Every cell's `psi.npy`, drift events and signals byte-identical to B1 of the same workload; predictions equal B0 (`m5_psi_summary*.json`) |
| Model-version semantics | Workers hold no model; tasks are stamped with the predicting version, and a result for another version is rejected by `reduce_window` (test). B3 with mergeable aggregation equals sequential B3: decisions, deployments, PSI, predictions and recalibrated thresholds |
| B0–B4 unchanged with aggregation disabled | 18 regression cells (M4 S0 trigger and gate matrices on the M5 code): prediction digests, PSI, update decisions and configuration hashes equal to M4 |
| B1d input | The exported CESNET store passes `psi_dev.validate --no-allowlist`; `psi_dev`'s sequential reduce equals B1's own path bitwise on the same platform (803 / 803 batches of the 400K, 500-flow workload). Against the Linux-computed B1 run, PSI differs by at most 7e-18 on 65 batches (`numpy.log` differs between macOS and Linux in the last unit), with identical alarm decisions and exceed counts (`b1d_store_check_b500.json`) |
| Provenance | Each run on one clean pinned commit (`75bf9b9`, then `ef152d9`); configuration hash recorded per cell |

**Cross-platform rule.** PSI is bitwise reproducible within one platform. Across macOS and Linux it agrees to about 1e-17, with identical decisions on the batches checked. Bitwise comparisons must stay within one platform, as for forests.

## 8. Measurements (Linux container, 5 CPUs allotted to every cell, 3 repeats, medians)

Two runs on the same host:
- **Run 1** (`m5_psi_summary_run1.json`, commit `75bf9b9`): timing reference. Its worker-CPU figures are invalid in 21 of 54 process cells (worker PIDs were collected from warm-up pings; fixed).
- **Run 2** (`m5_psi_summary.json`, commit `ef152d9`): adds container-wide cgroup CPU. A large package download overlapped its mergeable cells, so its timings are slower and noisier.

Conclusions below hold in both runs. Absolute values differ between sessions on this laptop; final numbers need dedicated hosts.

**Monitor time per batch** (ms, coordinator view, map + reduce + alarm; B1 = sequential) and speedup over B1:

| Batch | Configuration | Run 1 | Run 2 |
| --- | --- | --- | --- |
| 500 | B1 sequential | 9.4 | 8.2 |
| 500 | inline, bins (sequential, offline binning) | 5.2 (1.80×) | 8.5 (0.97×) |
| 500 | inline, memory (4 partitions in one process) | 23.3 (0.41×) | 26.6 (0.31×) |
| 500 | process, memory, 1 / 2 / 4 workers | 16.5 / 11.0 / 6.9 (0.57 / 0.86 / 1.37×) | 27.3 / 19.5 / 16.9 (0.30 / 0.42 / 0.49×) |
| 500 | process, store, 1 / 2 / 4 | 19.6 / 11.3 / 8.7 (0.48 / 0.84 / 1.08×) | 32.9 / 21.2 / 19.4 (0.25 / 0.39 / 0.42×) |
| 500 | process, bins, 1 / 2 / 4 | 6.0 / 4.7 / 3.9 (1.57 / 2.01 / 2.42×) | 10.2 / 7.6 / 7.5 (0.81 / 1.08 / 1.10×) |
| 5,000 | B1 sequential | 22.6 | 21.9 |
| 5,000 | inline, bins | 10.4 (2.17×) | 17.2 (1.28×) |
| 5,000 | inline, memory | 29.4 (0.77×) | 44.2 (0.49×) |
| 5,000 | process, memory, 1 / 2 / 4 | 30.0 / 19.2 / 12.4 (0.75 / 1.18 / 1.82×) | 47.6 / 28.4 / 29.0 (0.46 / 0.77 / 0.76×) |
| 5,000 | process, store, 1 / 2 / 4 | 34.5 / 19.2 / 12.2 (0.65 / 1.18 / 1.85×) | 56.8 / 33.8 / 28.9 (0.39 / 0.65 / 0.76×) |
| 5,000 | process, bins, 1 / 2 / 4 | 10.9 / 7.6 / 5.3 (2.06 / 2.99 / 4.25×) | 18.2 / 12.5 / 10.4 (1.20 / 1.76 / 2.10×) |

**Where the time goes** (run 2, ms per batch, p50):

| Batch | Source / workers | Map wall | Slowest partition compute | Reduce + PSI | Communication + sync | Task payload |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | memory / 4 | 10.8 | 8.7 | 4.5 | 2.3 | 217 KiB |
| 500 | bins / 4 | 3.1 | 1.5 | 3.6 | 1.7 | 2 KiB |
| 5,000 | memory / 4 | 22.6 | 15.9 | 4.6 | 6.8 | 2,080 KiB |
| 5,000 | bins / 4 | 6.1 | 4.3 | 3.3 | 1.7 | 2 KiB |

- **Reduce + PSI** (`reduce_window`: checks, sum, 111 Python-level `_smooth` + `psi`) costs about 3 ms per batch whatever the batch size. With bins it is the largest single cost.
- **Worker start-up** (spawn + imports): 1.5–2.7 s, paid once in P5.

**CPU and memory** (run 2; container-wide cgroup CPU over the steady phase, process-tree sampled peak):

| Batch | Configuration | CPU ms per 1,000 flows | Process-tree peak |
| --- | --- | --- | --- |
| 500 | B0 / B1 | 16.0 / 29.9 | 301 / 302 MiB |
| 500 | process memory 1 / 2 / 4 | 69.7 / 84.2 / 101.1 | 429 / 585 / 865 MiB |
| 500 | process bins 1 / 2 / 4 | 34.5 / 35.1 / 42.8 | 471 / 669 / 1,046 MiB |
| 5,000 | B0 / B1 | 6.0 / 10.4 | 247 / 248 MiB |
| 5,000 | process bins 1 / 2 / 4 | 9.8 / 10.4 / 10.8 | 413 / 589 / 886 MiB |

**Offline preparation** (P4, once per workload, reused by every run): offline bins 1.5–4.3 s (int8, 44 MB for 400K rows); psi_dev store 1.4–5.1 s.

**What the measurements say:**
1. **Row-parallel mergeable aggregation does not pay at 500-flow batches when workers re-bin features** (memory or store). It is slower than sequential B1 in run 2 at every worker count, and at most 1.37× faster in run 1. It costs 2–3× the CPU per flow and up to 865 MiB more memory. Keep sequential B1 where it wins.
2. **Offline binning is the effective optimization.** Counting pre-computed bins removes the per-feature binning cost. Sequentially (inline) it is up to 2.2× faster than B1 at 5,000 in run 1. With 4 workers at 5,000-flow batches it is 2.1× (run 2) to 4.3× (run 1). The per-batch reduce (~3 ms) then dominates, so parallel efficiency is 0.34–0.52 at 4 workers.
3. **Each process worker costs about 150–190 MiB RSS** (interpreter, NumPy, pandas, pyarrow). The memory-budget comparison must count it.
4. **Communication** stays below 2 ms per batch with bins (2 KiB tasks). With features sent in memory it reaches 7 ms at 5,000 rows (2 MiB per batch).

These are engineering measurements on one laptop. The headline comparison (E3) reruns them on dedicated hosts with 5 repeats.

## 9. B1d: Spark local mode (engineering check, 2026-11-29)

`aggregation.SparkEngine` uses the same tasks, `psi_dev.count_shard` over the exported store and `psi_dev.reduce_window` as B1m. Spark is the transport: one job per batch, one task per partition (8). Local mode means one JVM with `local[2]` and PySpark Python workers, in the `cse542/pipeline-jre` image (Python 3.12 plus OpenJDK 17) with 5 CPUs allotted. Evidence: `m6_engineering_summary.json`.

The run was deliberately bounded to one repeat per batch size: AWS will produce the final numbers. A planned 30-cell local sweep was stopped once correctness was established; its single interrupted cell was moved aside.

| | Batch 500 | Batch 5,000 |
| --- | --- | --- |
| PSI, drift events, signals, predictions vs B1 | byte-identical | byte-identical |
| Throughput (B1) | 999 (36,486) flows/s | 7,675 (96,811) flows/s |
| Monitor per batch (B1) | 489 (7.6) ms | 577 (22) ms |
| Map wall / slowest partition compute / reduce | 456 / 8.3 / 4.7 ms | 508 / 13.4 / 5.6 ms |
| Spark start-up / teardown | 7.4 / 0.6 s | 6.9 / 0.1 s |
| Container CPU, steady (B1) | 834 (11) s | 104 (3.9) s |
| Container peak (B1) | 1,294 (473) MiB | 1,267 (395) MiB |
| Spark: jobs, tasks, executor run time, GC | 804, 6,425, 725 s, 3.7 s | 86, 681, 92 s, 0.2 s |
| Driver JVM heap / JVM RSS / Python workers RSS (peak) | 96 / 459 / 384 MiB | 255 / 558 / 404 MiB |

**Reading.**
- Spark's per-job framework cost is about 0.45–0.55 s per batch. That covers scheduling, task serialization and the Python worker round trip; the counting itself takes 8–13 ms.
- At pipeline batch sizes it dominates by 25–65× and costs 26–75× the CPU and about 0.8 GiB more memory.
- **This is a measured negative result for per-batch Spark at these batch sizes.** Spark's earlier EC2 advantage (D4, 2.2× with 4 workers) came from large offline windows.
- Local mode cannot show a distributed benefit. The static-cluster configuration (1+1, 1+3 workers) is prepared for AWS (E3, scheduler handoff) and was never run on EC2. No distributed claim is made from local mode.
