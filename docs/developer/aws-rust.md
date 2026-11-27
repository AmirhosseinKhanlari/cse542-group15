# Rust retrieval on AWS: single host and 1/2/4 worker hosts

**Status:** infrastructure built and tested locally (2026-11-26); EC2 results below once run.
This runs the evaluation requested after the [native TCP implementation](rust-distributed.md) and its
[local study](../experiment-results/rust-distributed-local.md), following the
[revised AWS plan](aws-rust-integration-revised.md) where it applies. Algorithms, wire format, staging and
oracle are unchanged; this adds only orchestration and measurement.

## What runs

One cluster from CloudShell: a master (coordinator, single-host runs) and up to 4 worker hosts, all
m7i-flex.large (2 vCPU, 8 GiB) in one subnet of the default VPC, Ubuntu 24.04, release build of the locked
crate with Rust 1.100.0 (stable if that toolchain is unavailable; the version is recorded).

1. **Checks.** 39 Rust tests (release) and the Python socket tests on the master; Kalvin's 30K physical package
   (`s3://cse542-g15/inputs/rust-distributed/20261127-c354258-seed542-v1/`, archive SHA-256 and inner
   `SHA256SUMS`) and the certified workload; `audit` of every package (each position, feature row, label and
   query against the certified source). Larger populations are whole copies of the 30K reference made by the
   existing `prepare` (seed 542, multiplicity-aware oracle from the archived base cells) and audited the same way.
2. **Single host, native reproduction** (experiment 1, 2): the existing four-arm campaign at 4K / 16K / 30K
   real positions (`rust_native_stage`, `rust_matched_trials` direct and 4-shard wire, `rust_rss_profile` for
   each arm), every output compared with the archived vote oracle.
3. **Single host, growing reference** (experiment 3): direct mode (no sockets) for A-D at 30K (real) and 60K,
   120K, 240K, 480K, 960K (synthetic copies), tight `(1,5)`, broad `(1000,57)` and the six-configuration grid,
   3 rotated repetitions, plus batch-1 runs at 30K and 960K.
4. **Distributed** (experiments 4, 5): coordinator on the master, one worker process per worker host, a fresh
   set of workers for every epoch (one arm, layout, configuration and repetition), as the protocol requires.
   *Strong scaling:* 30K, 240K and 960K total positions at W = 1, 2, 4. *Weak scaling:* 60K and 240K positions
   per worker (60K/120K/240K and 240K/480K/960K at W = 1/2/4). 3 rotated repetitions, batches of 200; batch-1
   runs at 30K and 960K for single-query latency. Every run is compared with the oracle on every vote cell.

Metrics, from the existing records: build time per worker, logical index bytes, query throughput, batch and
single-query p50/p95, QUERY/SUMMARY application bytes over all links, coordinator serialize / deserialize /
reduce time, summed worker compute, speedup and efficiency against one remote worker, weak-scaling efficiency,
and **peak memory**: the kernel VmHWM of every `flow_distributed` process (coordinator, direct, each worker),
polled every 20 ms by `scripts/proc_hwm.py` outside the measured process.

## How it works

- `scripts/aws_spark_cluster.sh up 4 --script aws_rust_bench.sh` launches a **native** cluster: no Spark daemons;
  every node clones the code bundle; the master creates a cluster-only SSH key and publishes the public half
  under `s3://cse542-g15/clusters/<cluster>/`; each worker installs it and registers its private IP there;
  workers power off when the master's SSH port has been unreachable for 10 minutes, and every node keeps the
  hard time limit. The key prefix is deleted at the end of the run. Spark runs are unaffected.
- `scripts/aws_rust_bench.sh` (on the master) builds once, copies the identical binary to every worker and checks
  commit and SHA-256 there, stages each layout's manifest and shard to its worker, and for every epoch starts
  `scripts/aws_rust_remote_worker.sh` (Kalvin's `aws_rust_distributed_worker.sh` plus the memory poller) on
  each worker, waits for its port file, runs `benchmark_rust_distributed.sh bench --endpoints ...`, and
  collects worker logs and peaks. A failed epoch kills that epoch's workers, is listed in
  `failed_epochs.jsonl` and fails the run at the end; nothing partial is published.
- Records are synced to `s3://cse542-g15/results/rust_aws/<run>/` after each step and every 5 minutes (vote
  arrays excluded: each is verified in place and recorded by SHA-256). `scripts/rust_aws_summary.py` writes
  `summary.md`; `cluster.json` holds the cost estimate.

## Running it (owner)

Publish the branch bundle and pull it in CloudShell as for the [Spark runs](aws-spark.md#running-it), then:

```sh
scripts/aws_spark_cluster.sh status                     # nothing else running (vCPU quota 32: this uses 10)
scripts/aws_spark_cluster.sh up 4 --hours 4 --script aws_rust_bench.sh --autorun "--hosts 4 --tag rust"
aws s3 ls s3://cse542-g15/results/rust_aws/ --recursive | tail          # progress
aws s3 cp s3://cse542-g15/results/rust_aws/<run>/summary.md -           # when done
```

Options after `--autorun` (comma lists): `--hosts`, `--populations`, `--strong`, `--weak` (per worker),
`--latency`, `--workers`, `--arms`, `--grids`, `--reps`, `--skip-native`, `--skip-direct`,
`--skip-distributed`, `--tag`.

**Estimate:** about 2-2.5 h of 5 × m7i-flex.large ($0.0958/h each) including setup, **about $1.0-1.3**; the
4 h limit caps it at about $2.2.

**Local test (2026-11-26).** The whole script ran in a sandbox: once with `REMOTE=local`, once over real SSH to
four loopback addresses (a local sshd and `ubuntu` user standing in for worker hosts): build, tests, audits of
30K/60K/120K packages, native reproduction (its 4-shard wire bytes equal the archived 44,596 / 117,809 /
7,266,087 / 1,367,614), direct runs, staging, 32 distributed epochs at W = 1/2/4 and the summary. All outputs
matched the oracle. Timings there are meaningless (one machine).

## Limitations

- m7i-flex.large is the only instance type used (free-plan eligible, enough memory for the 4.5 GiB admission
  guard); 2 vCPU per host and one worker process per host. "Flex" instances are not guaranteed full CPU at all
  times.
- Populations above 30K are exact copies of the 30K real reference (synthetic system load): they change tie
  multiplicities and are not more diverse data.
- Single-host loopback with 2-4 worker processes is not run: two vCPUs would oversubscribe. The local M2 study
  covers that case.
- No cgroup capacity frontier or offered-load service test (plan steps 2 and 5); peak memory is measured, not
  enforced.
