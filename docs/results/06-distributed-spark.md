# Distributed aggregation (E3 / P2 Spark)

**Scope actually run:** only P2-minimal, Spark B1d on a static standalone cluster: gangs of 1+1 and 1+3 m7i-flex.large
nodes, 5,000-flow batches, repeat 0. **E3's sequential, mergeable, inline and Spark-local cells (108) were deferred**
(the Free plan offers no > 2-vCPU instance; owner decision), so there is **no speedup vs the sequential B1/B1m baseline**
in this campaign. Table: [`tables/spark_scaling.csv`](tables/spark_scaling.csv); figure
[`figures/p2_spark_gangs.png`](figures/p2_spark_gangs.png).

## Results (rerun `final-spark-202611300500`, both cells verified)

| Gang | Throughput | Batch latency p50 / p95 | Node-hours |
|---|---|---|---|
| 1+1 (2 nodes, 4 vCPU) | 3,765 flows/s | 1,300 / 1,363 ms | 0.20 |
| 1+3 (4 nodes, 8 vCPU) | **8,142 flows/s (×2.16)** | 596 / 661 ms | 0.24 |

- **Correctness:** `psi.npy`, the alarm/PSI signal trace and the prediction trace are byte-identical between the two
  gangs. Shard reads were spread over all member hosts (1+3: 522 / 582 / 528 tasks).
- **Scaling:** 3× the executors gave 2.16× throughput (72% parallel efficiency relative to 1+1). Per-batch latency
  remains ≈ 0.6 s, far above the in-process monitor (B1 p95 ≈ 15–18 ms at 500-flow batches, E7), so Spark pays only
  at large batches — consistent with prior evidence.
- **S3 input cost:** staging 205 files (134 MB) took 0.9 s in-region; estimated request cost ≈ $0.0023 per cell
  (`aws_costs_s3.csv`).

## Implementation failure and fix

- **First run `final-spark-202611300428` failed both cells (no results).** The cell's prepare phase writes the PSI shard
  store to the gang primary's local disk, and the engine broadcast that local path; every remote executor raised
  `FileNotFoundError`. EC2 nodes share no filesystem; local-mode Spark (one host) never exposed this.
- **Fix (`b9976e7`, owner-approved):** for standalone topology the primary stages the store to the run's S3 prefix
  (create-only, SHA-256-checked) and executors read it through psi_dev's existing S3 path. Staging and S3 reads are
  recorded in `run.json` (`store_input`). Details: [aws-spark](../developer/aws-spark.md#pipeline-b1d-on-a-multi-host-gang-shard-input-2026-11-30).
- **Verified before the rerun:** regression test `tests/test_spark_multihost_input.py`; a real-S3 read-back; the exact
  failed cell end to end on a local standalone cluster. Only the two failed cells were rerun, with unchanged
  configurations; the failed run's artifacts are preserved.

## Prior evidence (not re-run here)

- Spark PSI development suite on EC2: 52/52 exact; cold four-worker 5.6× vs sequential; warm four-worker did not beat
  sequential at ×8 (0.96×) ([aws-spark](../developer/aws-spark.md#ec2-results-2026-11-26-cluster-spark-1126-1505)).
- Rust TCP retrieval on EC2: 874 / 1,018 exact runs; tuned Rust 28–56× faster than Spark on the same comparison
  ([aws-rust](../developer/aws-rust.md)).
- Local multicore E3 measurements are reported separately (not part of this AWS evaluation).

**Conclusion:** distributed PSI aggregation is correct across hosts and scales with workers at 5,000-flow batches, but
its per-batch latency (≈ 0.6 s) is ≈ 30–40× the in-process monitor's; it is justified only when a single host cannot
hold or process the window, which this workload never required.
