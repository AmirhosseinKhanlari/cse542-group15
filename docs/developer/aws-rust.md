# Rust retrieval on AWS: single host and 1/2/4 worker hosts

**Status (2026-11-28):** headline results are the
[`x86-64-v3` run](#ec2-results-x86-64-v3-build-2026-11-28-cluster-spark-1128-1419---headline) (1,018 runs, all exact).
The [2026-11-27 run](#ec2-results-2026-11-27-cluster-spark-1127-0250-baseline-build) used the portable x86-64 build
without `popcnt` (874 runs, all exact) and is kept as the baseline of the build-flag ablation: correctness, bytes,
memory and the scaling pattern agree; absolute rates and latencies are 1.1-1.6× lower there. Spark baseline on the
same layouts ([results](#spark-baseline-ec2-results-2026-11-27-cluster-spark-1127-1644)): 42 runs, all exact, 28-56×
slower than Rust B with the tuned build.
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
`--skip-distributed`, `--spark`, `--spark-only`, `--compare`, `--target-cpu`, `--build-ablation`, `--tag`.

**Build flags.** By default the crate is built with `cargo build --locked --release` and no `RUSTFLAGS`: the portable
x86-64 baseline, **without `popcnt`**, which every hot loop needs. `--target-cpu x86-64-v3` builds every binary with
`RUSTFLAGS="-C target-cpu=x86-64-v3"` (popcnt, AVX2, BMI; supported by every m7i host, so the master still builds once
and the workers' SHA-256 check still holds); `build.txt` and every `environment.json` record which binary ran.
`--build-ablation 30000,960000` also builds the baseline and runs direct mode with both binaries at those
populations, alternating their order per repetition, into `ablation/` (summary table "Build-flag ablation"). Each
flag set builds in its own target directory and the harness path only receives copies; the run stops if the two
binaries are identical. Only the EC2 script changes: `Cargo.toml` and local builds are untouched. Never mix builds in
one comparison table.

**Estimate:** the first run took 0.71 h of script time plus about 10 minutes of setup on 5 × m7i-flex.large
($0.0958/h each), **about $0.5**; the 4 h limit caps a run at about $2.2.

**Local test (2026-11-26).** The whole script ran in a sandbox: once with `REMOTE=local`, once over real SSH to
four loopback addresses (a local sshd and `ubuntu` user standing in for worker hosts): build, tests, audits of
30K/60K/120K packages, native reproduction (its 4-shard wire bytes equal the archived 44,596 / 117,809 /
7,266,087 / 1,367,614), direct runs, staging, 32 distributed epochs at W = 1/2/4 and the summary. All outputs
matched the oracle. Timings there are meaningless (one machine).

## Spark baseline (for the Spark / FAISS / native comparison)

The FAISS side is an optional local backend so far ([FAISS kNN backend](faiss-knn.md)): exact on the certified
4K/16K/30K workload and measured on one Mac beside the Rust arms. It is not part of this AWS harness and has not
run on EC2.

`--spark` adds, and `--spark-only` runs alone, a Spark standalone baseline on the same cluster, layouts, queries and
grid: master and driver on the coordinator host, one Spark worker per worker host, **one executor core per
host** (`spark.cores.max = W`, `spark.executor.cores = 1`), as the Rust study uses one compute thread per worker
host. `experiments/spark_knn.py` is plain map-reduce over the existing package:

- *load:* the W shards of the layout (`p<N>/w<W>/worker-*`, staged to every host because Spark chooses where a
  task runs) are read from local disk into a cached RDD, one partition per shard (`MEMORY_ONLY`);
- *map:* each query batch (200) is broadcast; each partition computes its class-distance histogram with
  `experiments.rust_distributed_bench.cells` (the repository's independent NumPy oracle, imported unchanged);
- *reduce:* the driver collects the W partial histograms, sums them and extracts every `(k, r)` with `votes` -
  the HST1 merge of the Rust backends B/C/D, here with pickled NumPy arrays;
- every run is compared with `votes(base cells, copies, grid)` on every cell; batch-1 runs (first 200 queries)
  give single-query latency.

Recorded per run: application start, load + cache time, queries/s, batch latency, collected bytes, driver merge
time, executor hosts and the kernel peak of every executor JVM and Python worker (`proc_hwm.py`). The summary adds
Spark tables (strong/weak scaling, latency) beside Rust B/C. With `--compare s3://.../<earlier Rust run>/` a
`--spark-only` summary takes its Rust columns from that run.

The comparison is between complete systems: Spark + NumPy brute-force counting versus native Rust indexes and a
purpose-built TCP protocol. Language, kernel and framework costs are not separated.

```sh
scripts/aws_spark_cluster.sh up 4 --hours 3 --script aws_rust_bench.sh \
    --autorun "--hosts 4 --tag spark --spark-only --compare s3://cse542-g15/results/rust_aws/rust_spark-1127-0250_20261127_025258/"
```

**Local test (2026-11-27):** over SSH to four loopback hosts as above: Spark master, four workers, staging, 8 runs
(30K-120K, W = 1/2/4, batch 200 and 1), all equal to the oracle; summary tables checked.

### Spark baseline: EC2 results (2026-11-27, cluster `spark-1127-1644`)

Same instance type, AMI, CPU and inputs as the Rust run below; Spark 4.0.1 standalone (Java 17), commit
`1e4ccf4`, `--spark-only --compare` the Rust run. 42 runs (12 layouts × 3 repetitions, batch 200, grid; 6 batch-1
runs on the first 200 queries), **every vote cell equal to the oracle**, executors on W distinct hosts in every
run. Raw records: `s3://cse542-g15/results/rust_aws/spark_spark-1127-1644_20261127_164732/`; summary in
[`results/rust_aws/spark_spark-1127-1644_20261127_164732/summary.md`](../../results/rust_aws/spark_spark-1127-1644_20261127_164732/summary.md).
A first attempt (`spark-1127-1618`) failed every run before querying because the driver read the workers' staging
path; fixed in `1e4ccf4` (about $0.1).

| Positions | W | Spark q/s | Speedup | Efficiency | Rust B q/s | Rust C q/s | Rust B / Spark | Batch p50 ms | Executor JVM / Python peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 30,000 (real) | 1 | 330.7 | 1.00 | 100% | 7,206 | 4,379 | 22× | 586 | 268 / 220 |
| 30,000 (real) | 4 | 668.9 | 2.02 | 51% | 25,581 | 16,094 | 38× | 262 | 262 / 223 |
| 240,000 | 1 | 48.3 | 1.00 | 100% | 921 | 539 | 19× | 4,111 | 350 / 223 |
| 240,000 | 4 | 173.3 | 3.59 | 90% | 3,653 | 2,197 | 21× | 1,125 | 311 / 223 |
| 960,000 | 1 | 11.0 | 1.00 | 100% | 233 | 131 | 21× | 18,267 | 705 / 344 |
| 960,000 | 4 | 46.9 | 4.28 | 107% | 923 | 536 | 20× | 4,233 | 410 / 227 |

(W = 2 rows, 60K/120K/480K and the latency table are in the summary.) Rust columns are the TCP runs of the same
layout, grid and batch size.

1. **Same answers, 19-38× slower than Rust B (11-24× slower than Rust C).** The gap is largest at 30K, where Spark's
   fixed cost per job (roughly 0.1-0.2 s per 200-query batch: scheduling, broadcast, unpickling the cached shard,
   result collection) dominates, and settles at about 20× from 240K up, where the NumPy brute-force count dominates.
2. **Spark scales well once the work is large.** Strong scaling to 4 hosts: 2.0× at 30K (51%), 3.6× at 240K (90%),
   4.3× at 960K (107%, superlinear like Rust C/D); Rust B reaches 3.6×, 4.0× and 4.0×. Weak scaling: 95-97% at
   W = 4 (Rust B/C/D: 99-102%).
3. **Fixed costs are seconds, not milliseconds.** Starting the application takes about 6 s and loading + caching
   the shards about 2-3 s at every size; a Rust worker is ready in 7-460 ms.
4. **Single-query latency is two to three orders of magnitude higher.** One Spark job per query: p50 117-124 ms at
   30K for W = 1-4 (Rust over TCP 0.30-0.39 ms) and 198 ms at 960K on 4 hosts (Rust 1.39 ms).
5. **Memory per host is 5-110× higher.** Executor JVM 262-733 MiB plus Python worker 220-344 MiB per host (about
   0.5-1 GiB), against 4.5-211 MiB for a Rust worker; the cached partition is held as pickled bytes in the JVM and as arrays in Python.
6. **Messages are larger.** Each partition returns its full int64 class-distance histogram (about 186 KB per
   200-query batch, 1.86 MB per worker for 2,000 queries), 2-4× the HST1 bytes of Rust B (0.47-0.91 MB).

**Cost:** 0.62 h of script time ($0.30 EC2 estimate), about $0.35-0.40 with setup; with the failed attempt about
$0.5 for the Spark baseline.

**Fairness and limits.** Same hardware, hosts, layouts, queries, grid, batch size, one compute core per host and the
same oracle. The kernels differ: Spark runs a NumPy brute-force count (the repository's oracle function), Rust runs
its packed and bitmap indexes, so the ratios measure the whole stack (framework + language + kernel), not Spark
alone. Spark reads shards from local disk like Rust (no HDFS/S3 in the query path) and keeps them cached between
batches; batch-1 latency uses 200 queries rather than 2,000.

## EC2 results, `x86-64-v3` build (2026-11-28, cluster `spark-1128-1419`) - headline

Same cluster shape, instance type, AMI, CPU, inputs, matrix and command as the 2026-11-27 run, plus
`--target-cpu x86-64-v3 --build-ablation 30000,960000`; commit `615dcfc`, rustc 1.100.0. 0.74 h of script time
(**about $0.45** with setup). Raw records: `s3://cse542-g15/results/rust_aws/rust-v3_spark-1128-1419_20261128_142155/`;
summary in [`results/rust_aws/rust-v3_spark-1128-1419_20261128_142155/summary.md`](../../results/rust_aws/rust-v3_spark-1128-1419_20261128_142155/summary.md).
**Correctness:** 108 native + 54 wire + 712 harness trials (480 TCP epochs) plus 144 ablation trials, 1,018 runs, all exact; 0 failed.
Native 4-shard encoded bytes and all TCP response bytes are identical to the baseline-build run (bytes do not depend
on the build).

**Build-flag ablation on EC2** (direct, same host, the two binaries alternating per repetition; tuned / baseline
queries/s, medians of 3):

| Arm | 30K tight / broad / grid | 960K tight / broad / grid |
| --- | --- | --- |
| A partition | 1.54 / 1.33 / 1.32 | 1.56 / 1.53 / 1.53 |
| B histogram | 1.58 / 1.54 / 1.53 | 1.59 / 1.51 / 1.51 |
| C bitmap | 1.14 / 1.25 / 1.28 | 1.11 / 1.22 / 1.25 |
| D color bitmap | 1.15 / 1.23 / 1.26 | 1.10 / 1.19 / 1.21 |

`popcnt`/AVX2 speed the packed kernels (A, B) by 1.3-1.6× and the bitmaps (C, D) by 1.1-1.3×, consistently at 30K
and 960K. Every comparison below uses the tuned build only.

**Backends on one host** (native harness, 30K real, median queries/s):

| Configuration | A partition | B histogram | C bitmap | D color bitmap |
| --- | ---: | ---: | ---: | ---: |
| tight (1,5) | 12,584 | 13,337 | 34,016 | **35,250** |
| broad (1000,57) | 6,958 | **12,523** | 6,768 | 6,849 |
| grid | 6,681 | **12,603** | 6,812 | 6,717 |

With the tuned build the bitmaps lead tight queries by 2.6× (was 3.3×) and B leads broad queries and the grid by 1.8×
(was 1.7×); A now ties C/D on broad/grid but is still never fastest. Single-query p50: 29-30 µs (C/D tight),
78-83 µs (B), 80-144 µs (A). Index bytes and peak RSS are identical to the baseline build; build times are similar
or slightly lower.

**Growing reference, direct mode:** 30K → 960K (32×) lowers throughput 32.9× for B grid (12,033 → 366), 32.1× for C
tight (29,396 → 916), 33.9× for D tight (32,648 → 964) and 18.7× for A grid (6,821 → 364); build time 2.0 → 76 ms (A,
B), 4.6 → 153 ms (C), 7.9 → 266 ms (D); peak RSS 9.2 → 211 MiB for every arm.

**Strong scaling** (W = 4 against TCP-1; ranges over tight / broad / grid):

| Positions | A | B | C | D |
| --- | --- | --- | --- | --- |
| 30,000 (real) | 1.54-3.48× | 3.44-3.80× | 2.96-3.65× | 2.99-3.64× |
| 240,000 | 2.61-3.89× | 3.91-3.93× | 4.08-4.11× | 3.80-4.02× |
| 960,000 | 3.40-3.88× | 3.92-3.97× | 4.01-4.30× | 3.99-4.14× |

Representative cells (queries/s, direct / TCP-1 / TCP-2 / TCP-4): 30K B grid 12,033 / 10,683 / 20,717 / 37,230;
30K C tight 29,396 / 27,089 / 47,668 / 80,222; 960K B grid 366 / 343 / 691 / 1,357; 960K C tight 916 / 810 / 1,608 /
3,483. Faster workers make the fixed per-batch cost relatively larger, so scaling at 30K is a little lower than with
the baseline build (C tight 2.96× vs 3.39×); from 240K on it is unchanged (≈ 4×, superlinear up to 1.07 per worker
for C/D).

**Weak scaling** (W = 2 and 4): B 95-100%, C 97-103%, D 93-103%, A 87-99% (A broad/grid at 60K per worker 87%).

**Communication and coordination:** bytes as before (TOP1 3× smaller than HST1 for tight queries, 1.6-3.9× larger for
broad/grid). Coordinator share of wall time: B/C/D at most 7.3% (B grid, 30K, W = 4), A grid up to 45%. Direct is
1.09-1.21× faster than one remote worker at 30K and 1.02-1.13× at 960K.

**Single-query latency** (batch 1, p50 ms): 30K direct 0.03 (C/D tight) to 0.17 (C/D grid), over TCP 0.20-0.38 with
no gain from more workers; 960K: four workers bring p50 1.7-3.1× below direct and 2.2-5.1× below TCP-1 (B grid 2.80
direct, 4.20 TCP-1, 1.03 TCP-4; C grid 5.52 / 6.17 / 1.84). One remote worker adds 0.3-2.3 ms to a 960K query
over direct, more than the network round trip; not investigated.

**Rust vs Spark** (same layouts, queries and grid; the Spark run of 2026-11-27 does not depend on the Rust build):
Rust B over TCP is **28-56× faster** than Spark (56× at 30K with W = 4, 28-32× from 60K up) and Rust C 14-29×
(previously 19-38× and 11-24× with the baseline build).

**Cost so far (Rust/Spark study):** baseline-build run about $0.45-0.50, Spark baseline about $0.5 (including the
failed attempt), this run about $0.45: **about $1.45**.

## EC2 results (2026-11-27, cluster `spark-1127-0250`, baseline build)

*Portable x86-64 build without `popcnt`; superseded as headline by the `x86-64-v3` run above, kept as the build-flag
baseline. All statements in this section refer to that build.*

1 coordinator + 4 worker hosts, m7i-flex.large (2 vCPU, 8 GiB), Intel Xeon Platinum 8488C, us-east-2c, AMI
`ami-09cdee81def788c75` (Ubuntu 24.04), rustc 1.100.0 (0ef1bc386 2026-11-09), release build, commit `9aa4742`
(same algorithms as `5183116`), identical binary SHA-256 on every host. Command as above
(`--hosts 4 --tag rust`, all defaults). Raw records: `s3://cse542-g15/results/rust_aws/rust_spark-1127-0250_20261127_025258/`
(per-trial `trials.jsonl`, `metrics.txt`, worker logs, `*.hwm.json`, `environment.json`, audits, `run.log`);
summary copied to [`results/rust_aws/rust_spark-1127-0250_20261127_025258/summary.md`](../../results/rust_aws/rust_spark-1127-0250_20261127_025258/summary.md).

**Correctness.** 39 Rust tests and 7 Python socket tests passed on the master. All 18 physical layouts (30K-960K
× W = 1/2/4) passed the source audit. The native stage reproduced the archived oracle at 4K/16K/30K. **874 runs, all
exact:** 108 native direct + 54 simulated-wire trials against the archived oracle, and 712 harness trials (232
direct, 480 TCP epochs on separate hosts) against the multiplicity-aware oracle on every vote cell. No failed epoch.
Native 4-shard encoded bytes equal the archived Mac values (44,596 / 117,809 / 7,266,087 / 1,367,614 at 30K).

**Single host, backends compared** (native harness, 30K real positions, median of 3; Mac M2 values from
[the local evaluation](rust-bitmap-knn-evaluation.md) for reference):

| Configuration | A partition | B histogram | C bitmap | D color bitmap |
| --- | ---: | ---: | ---: | ---: |
| tight (1,5), queries/s | 8,174 (M2 9,302) | 8,686 (9,983) | **28,499** (26,601) | 28,314 (26,826) |
| broad (1000,57), queries/s | 5,241 (5,499) | **8,084** (9,109) | 4,847 (5,421) | 4,856 (5,433) |
| grid, queries/s | 5,128 (5,359) | **8,124** (9,108) | 4,800 (5,420) | 4,839 (5,434) |
| build ms / persistent bytes | 2.43 / 990,228 | 2.46 / 990,228 | 4.65 / 1,176,100 | 8.40 / 1,089,804 |
| single-query p50 tight / broad µs | 124 / 193 | 113 / 127 | 36 / 209 | 36 / 202 |

The Mac ordering holds: bitmap C/D are 3.3× faster than packed B for tight queries; B is 1.7× faster than
C/D for broad queries and the grid; A is never fastest. D's index is 7% smaller than C's, builds 1.8× longer and
serves at the same rate.

**Growing reference, single host** (direct mode, no sockets; above 30K = whole copies, synthetic):

| Positions | A grid q/s | B grid q/s | C tight q/s | D tight q/s | B / C / D build ms | Index bytes B / C / D | Peak RSS MiB |
| ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| 30,000 (real) | 5,094 | 7,822 | 26,626 | 26,858 | 2.7 / 5.0 / 8.4 | 0.99 / 1.18 / 1.09 MB | 9.1 |
| 240,000 | 879 | 966 | 3,210 | 3,335 | 21.5 / 40.9 / 68.3 | 7.9 / 9.4 / 8.7 MB | 54.8 |
| 960,000 | 237 | 239 | 710 | 783 | 94.0 / 169.1 / 287.3 | 31.7 / 37.6 / 34.8 MB | 211.3 |

Throughput falls in proportion to the reference (B grid 32.7× lower for 32× the positions, C tight 37.5×); A's
fixed per-query cost makes it fall less (21.5×) and reach B at 960K. Build time and index size grow linearly (33,
39 and 36 bytes per position for A/B, C and D). Peak RSS is the same for every arm (211 MiB at 960K): it is set by
the loaded input arrays, not by the index (32-38 MB).

**Strong scaling** (fixed total positions; median verified queries/s; speedup and efficiency against one remote
worker, as in the local study):

| Positions | Arm | Configuration | Direct | TCP-1 | TCP-2 | TCP-4 | Speedup W=4 | Efficiency W=4 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30,000 (real) | A | grid | 5,094 | 4,446 | 6,313 | 7,694 | 1.73 | 43% |
| 30,000 (real) | B | grid | 7,822 | 7,206 | 13,895 | 25,581 | 3.55 | 89% |
| 30,000 (real) | C | tight | 26,626 | 23,009 | 44,594 | 77,950 | 3.39 | 85% |
| 30,000 (real) | D | grid | 4,705 | 4,364 | 8,515 | 16,142 | 3.70 | 92% |
| 240,000 | A | grid | 879 | 834 | 1,481 | 2,433 | 2.92 | 73% |
| 240,000 | B | grid | 966 | 921 | 1,841 | 3,653 | 3.97 | 99% |
| 960,000 | A | grid | 237 | 229 | 440 | 815 | 3.56 | 89% |
| 960,000 | B | grid | 239 | 233 | 465 | 923 | 3.97 | 99% |
| 960,000 | C | tight | 710 | 703 | 1,449 | 3,018 | 4.30 | 107% |
| 960,000 | D | grid | 139 | 136 | 273 | 548 | 4.04 | 101% |

All 36 arm/configuration/size cells are in the summary. Ranges of the W=4 speedup: at 30K, A 1.73-3.68,
B 3.55-3.80, C 3.39-3.71, D 3.14-3.70; at 240K, A 2.92-3.92, B 3.96-4.00, C 4.06-4.12, D 3.91-4.00; at 960K,
A 3.56-3.93, B 3.97-3.98, C 4.10-4.30, D 4.04-4.19.

**Weak scaling** (same positions per worker, W times the total): B, C and D keep 99-102% of the one-worker rate at
W = 2 and 4 (60K and 240K per worker); A keeps 91-92% for broad/grid at 60K per worker and 98% at 240K.

**Communication and coordination** (TCP, batches of 200, all links, application bytes):

| Positions, W=4 | A / TOP1 tight | B / HST1 tight | A / TOP1 grid | B / HST1 grid | Coordinator share A grid / B grid |
| --- | ---: | ---: | ---: | ---: | --- |
| 30,000 (real) | 44,908 B | 136,715 B | 7,258,035 B | 1,856,027 B | 43.4% / 5.4% |
| 240,000 | 56,644 B | 160,185 B | 6,848,610 B | 1,867,713 B | 12.9% / 0.6% |
| 960,000 | 88,560 B | 285,768 B | 5,988,117 B | 3,648,339 B | 3.5% / 0.2% |

Requests are 115 B per query per link. TOP1 is 3× smaller than HST1 for tight queries and 1.6-3.9× larger for
broad ones and the grid; C/D send the same HST1 payload as B (totals differ by a few bytes of timing text). Coordinator work (deserialize + reduce) is at most 6%
of wall time for B/C/D; for A's broad/grid merge it is 43% at 30K/W=4, which is why A scales worst. Direct mode
is 1.06-1.16× faster than one remote worker at 30K and 1.01-1.04× at 960K (the cost of delegating over TCP).

**Single-query latency** (batch 1, p50 / p95 ms):

| Positions | Arm, configuration | Direct | TCP-1 | TCP-2 | TCP-4 |
| --- | --- | --- | --- | --- | --- |
| 30,000 (real) | B grid | 0.128 / 0.141 | 0.389 / 0.551 | 0.327 / 0.477 | 0.299 / 0.503 |
| 30,000 (real) | C tight | 0.036 / 0.043 | 0.283 / 0.431 | 0.292 / 0.427 | 0.268 / 0.445 |
| 960,000 | B grid | 4.731 / 5.063 | 5.840 / 6.500 | 2.570 / 2.903 | 1.390 / 1.642 |
| 960,000 | C grid | 7.337 / 9.341 | 8.195 / 8.774 | 3.978 / 4.505 | 2.196 / 2.665 |

At 30K the network round trip (about 0.25 ms) dominates and more workers do not help; at 960K four workers cut
single-query p50 latency 2.0-3.4× below direct and 2.7-4.3× below one remote worker (all four arms, tight and grid).

**Memory.** Peak worker RSS halves with each doubling of W (960K: 211 / 107 / 55 MiB at W = 1 / 2 / 4); the
coordinator peaks at 4-25 MiB. Worker build time halves likewise (B at 960K: 93 / 46 / 21 ms).

### Findings

1. **Exact at every scale.** 874 runs on EC2, every vote cell equal to the oracle, including physically separate
   hosts and 32× replicated references.
2. **No single best backend.** Bitmap C/D win tight radii (3.3× B), packed histogram B wins broad radii and the
   grid (1.7× C/D), on EC2 as on the Mac. D trades 7% less index memory for 1.8× longer builds.
3. **Distribution pays off when work per query is large.** At 960K, 4 worker hosts give 3.6-4.3× (B, C, D ≈ 4×,
   superlinear up to 7% for C/D) and cut single-query latency 2.0-3.4× below direct; at 30K, B/C/D still reach
   3.1-3.8× in batch throughput, but single-query latency is worse than direct because of the round trip.
4. **The summary format decides A's scaling.** TOP1 messages are small for tight queries but large for broad ones,
   and the coordinator's TOP1 merge takes up to 43% of wall time; HST1 merging stays below 6%.
5. **Weak scaling is essentially perfect** for B/C/D (99-102%): adding a worker with its own data does not slow
   the query.

### Cost

Script time 0.71 h on 5 nodes ($0.34 EC2 estimate); with setup and shutdown, about 0.8 h for the master and about
1 h per worker (they waited for the 10-minute master watchdog): **about $0.45-0.50** in total. The workers are now
powered off by the master at the end of a run.

### Limitations

- Populations above 30K are whole copies of the 30K real reference: replicated systems load, not more diverse
  data; tie multiplicities change with the copy factor.
- One instance type (m7i-flex.large, burstable "flex" CPU) and one run; three repetitions per cell, latency one
  run per cell. EC2 single-host throughput is within about 15% of the Mac M2 for the native harness.
- Peak RSS is the kernel high-water mark of each process polled every 20 ms, for whole process lifetimes; no
  phase peaks, cgroup budgets or capacity frontier (plan steps 2 and 5 not run).
- Superlinear speedups (up to 1.07 per worker) are measured, not explained; smaller per-worker indexes fitting
  better in cache is a plausible cause.
- Single-query latency includes the coordinator's TCP round trip within one availability zone.
- The binaries were built without `RUSTFLAGS` (baseline x86-64 target, no `popcnt` instruction); an earlier
  synthetic measurement found `target-cpu=native` up to 61% faster for the packed kernel
  ([native packed kNN](rust-knn-bitmap.md)). Cross-system ratios carry this build choice.
- Follow-ups prepared but not yet run on EC2 (k-aware C/D, weighted deduplication, factorial sweeps, a real 60K
  reference, per-shard compute): [AWS follow-ups handoff](../plans/aws-followups-handoff.md).

## Limitations of the setup

- Build: headline numbers use `-C target-cpu=x86-64-v3` on m7i (Sapphire Rapids); the 2026-11-27 run used the
  portable baseline. AVX-512 (`x86-64-v4`) was not tried.

- m7i-flex.large is the only instance type used (free-plan eligible, enough memory for the 4.5 GiB admission
  guard); 2 vCPU per host and one worker process per host. "Flex" instances are not guaranteed full CPU at all
  times.
- Populations above 30K are exact copies of the 30K real reference (synthetic system load): they change tie
  multiplicities and are not more diverse data.
- Single-host loopback with 2-4 worker processes is not run: two vCPUs would oversubscribe. The local M2 study
  covers that case.
- No cgroup capacity frontier or offered-load service test (plan steps 2 and 5); peak memory is measured, not
  enforced.
