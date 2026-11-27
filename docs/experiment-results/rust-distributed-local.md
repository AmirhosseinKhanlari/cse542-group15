# Exact Rust retrieval: local TCP experiment and AWS handoff

**Question.** When a query must return exactly the same class votes, which
local summary is cheapest to produce and combine? Earlier adaptive Random
Forest experiments found limited gains from retraining. Historical-flow
retrieval became a separate systems question. The high cost of CSR posting
lists motivated bitmap and Mantis-inspired color representations; their
workload-dependent performance motivated measuring physically sharded retrieval.
This experiment measures retrieval, not classifier accuracy or retraining policy.

### Three findings for a five-minute presentation

1. **The best backend depends on the query.** At 30K positions and four loopback
   workers, ordinary bitmap C served **133k queries/s** at `(1,5)`, versus
   **61k** for packed histogram B. On the joint grid B served **51k/s** versus
   **32k/s** for C. Color deduplication D reduced logical index bytes relative
   to C, but delivered nearly the same throughput here.
2. **The smaller message also changes with the workload.** Across four links
   at 30K, tight TOP1 replies totaled **44,888 B**, versus **136,715 B**
   for HST1/B. On the joint grid TOP1 needed **7,257,995 B**, versus
   **1,856,027 B** for HST1/B. Both returned the same votes. Their relative
   speed reflects local selection/counting and coordinator work as well as
   transport: A's grid reduction took **45.93 ms**, B's **0.65 ms**.
3. **Adding workers helped batch throughput much more than individual latency.**
   On the 30K grid B scaled **3.30×** from one to four TCP workers
   (83% parallel efficiency); A scaled **1.61×** (40%). B’s single-query
   p95 was **0.070 ms direct**, **0.130 ms TCP-1**, **0.131 ms TCP-4**.
   These are actual batch-size-one observations, not batch latency divided by 200.

### Method and scope

One Apple M2, eight logical CPUs and 16 GiB of shared RAM; native arm64 Rust
1.100.0 release, one computation thread per worker. Direct uses the W=1
shuffled matrix without sockets. TCP uses one coordinator and W separate
processes, one local index each, identical seed-542 position permutation
for each N, balanced physical slices. One application batch of 200 in flight;
worker blocks ≤32. No run reused another run's index. Trials were serial;
three rotated repetitions where reported. Timings include the first query
batch; no standalone warm-up, thermal controls, dedicated cores, WAN delay,
or capacity limits. Headline QPS excludes build, handshake and publication.
Speedup is median TCP-W QPS / median TCP-1 QPS at fixed arm/N/config;
efficiency divides that speedup by W. Direct/TCP-1 instead measures delegation
overhead, **including** producing, encoding, decoding and reducing summaries.

Each run uses the same 2,000 ordered development queries, signed int64 output
in config/query/class order. The 30K real anchor means real **positions**,
not necessarily distinct flows. Synthetic replicas copy features and labels
together. Independent Python bin comparisons produce class-distance cells;
multiply those cells by the copy count **before** computing each kth cutoff
and including all ties. Every completed trial checked its entire output.
Replication changes boundary ties and can affect bitmap equality and locality.
It says nothing about generalization to more distinct real flows.
On 240K (eight copies), multiplying the 30K votes by eight would have
given the **wrong answer in 11,691 of 24,000 grid cells**.

### Fixed-population throughput

Median **thousands of queries per second**. Within each cell the order is
**direct / TCP-1 / TCP-2 / TCP-4**. “Grid” answers all six configurations
in one scan; the denominator is still 2,000 query appearances, not 12,000
configuration-query pairs.

| Positions | Arm | Tight (1,5) | Broad (1000,57) | Grid |
|---:|---|---|---|---|
| 30K | A | 16.05 / 15.84 / 29.95 / 53.76 | 9.53 / 9.14 / 12.96 / 15.27 | 9.28 / 8.54 / 11.83 / 13.73 |
| 30K | B | 17.47 / 17.31 / 33.04 / 60.56 | 15.81 / 15.58 / 29.25 / 51.21 | 15.77 / 15.49 / 29.16 / 51.14 |
| 30K | C | 44.91 / 44.30 / 80.94 / 133.41 | 9.39 / 9.26 / 17.66 / 31.72 | 9.36 / 9.26 / 17.67 / 31.61 |
| 30K | D | 46.36 / 44.63 / 82.06 / 134.23 | 9.41 / 9.30 / 17.71 / 31.60 | 9.40 / 9.28 / 17.71 / 31.63 |
| 240K (8×) | A | 2.06 / 2.04 / 3.97 / 7.10 | 1.78 / 1.76 / 3.05 / 4.53 | 1.78 / 1.73 / 2.98 / 4.44 |
| 240K (8×) | B | 2.18 / 2.18 / 4.22 / 7.69 | 1.97 / 1.96 / 3.82 / 7.00 | 1.97 / 1.96 / 3.82 / 7.00 |
| 240K (8×) | C | 5.81 / 5.76 / 11.13 / 19.97 | 1.16 / 1.16 / 2.27 / 4.15 | 1.16 / 1.16 / 2.27 / 4.13 |
| 240K (8×) | D | 5.86 / 5.82 / 10.96 / 19.05 | 1.17 / 1.16 / 2.27 / 4.24 | 1.17 / 1.16 / 2.27 / 4.26 |
| 960K (32×) | A | 0.52 / 0.52 / 0.98 / 1.92 | 0.49 / 0.49 / 0.92 / 1.60 | 0.49 / 0.49 / 0.92 / 1.37 |
| 960K (32×) | B | 0.54 / 0.54 / 1.06 / 2.04 | 0.49 / 0.49 / 0.96 / 1.76 | 0.49 / 0.49 / 0.96 / 1.79 |
| 960K (32×) | C | 1.42 / 1.41 / 2.73 / 4.77 | 0.29 / 0.29 / 0.55 / 1.03 | 0.29 / 0.29 / 0.56 / 1.00 |
| 960K (32×) | D | 1.44 / 1.43 / 2.68 / 4.69 | 0.29 / 0.29 / 0.55 / 0.97 | 0.29 / 0.29 / 0.57 / 0.99 |

At 240K the four-worker grid speedups were 2.56×, 3.57×, 3.57× and
3.66× for A/B/C/D. D used 8.71 MB of logical index vs C's 9.40 MB, but
its slowest worker took a median 14.52 ms to build vs 7.24 ms for C.
Sharding did not remove the cost of computing broader histograms.
Three observations per cell characterize run-to-run spread, not a confidence
interval for deployment. For the joint four-worker grid at 30K, B ranged
from 50.85k to 51.82k/s; C from 31.36k to 31.71k/s and D from 31.43k to
31.71k/s. The C/D ranges overlap. Across all 48 cells at 240K the median
three-run range divided by median QPS was 1.13%; the widest was 18.04%.

### Communication, latency and memory at 30K

Joint grid, W=4; median of three trials unless noted. Bytes include query,
metrics and frame headers on the application links, excluding TCP/IP and
startup/shutdown. Identical HST1 cells imply identical inner bytes, while
decimal timing text outside them can vary. Batch percentiles pool 30 actual
batches per arm. Compute and codec times can overlap across workers.

At fixed 30K, grid requests rose from 230,720 B with one worker to
461,440 B with two and 922,880 B with four because each worker receives
the queries. TOP1 replies totaled 1.75 / 3.48 / 7.26 MB and HST1/B
0.47 / 0.93 / 1.86 MB across those same links. On this host, parallel
computation outweighed the additional transfer for batched queries.

| Arm | Request / response B | Batch p50 / p95 ms | Summed worker compute ms | Coordinator reduction ms | Total logical index B | Sampled RSS sum MiB |
|---|---:|---:|---:|---:|---:|---:|
| A packed partition / TOP1 | 922,880 / 7,257,995 | 14.46 / 15.33 | 309.74 | 45.93 | 990,912 | 48.7 |
| B packed histogram / HST1 | 922,880 / 1,856,027 | 3.89 / 4.06 | 135.45 | 0.65 | 990,912 | 24.5 |
| C ordinary bitmap / HST1 | 922,880 / 1,856,027 | 6.26 / 6.73 | 231.18 | 0.65 | 1,188,784 | 25.4 |
| D color bitmap / HST1 | 922,880 / 1,856,027 | 6.25 / 6.57 | 231.08 | 0.65 | 1,101,936 | 25.5 |

RSS is the largest simultaneous sampled sum during coordinator execution in
a **separate** run per arm (10 ms sampling), not kernel HWM or unique memory;
shared pages can count multiple times and peaks can be missed. For A the five
processes at that sample occupied 8.38, 8.03, 9.42, 7.84 and 15.02 MiB;
for B, 5.06, 4.80, 5.58, 4.67 and 4.34 MiB. Worker build, startup,
encode/decode and latency records are available separately from headline rates.

For the same 30K grid, the coordinator serialized all ten query batches in
0.045 ms (A) and 0.044 ms (B). Summed worker frame encoding took 12.60
versus 1.94 ms; coordinator deserialization took 15.91 versus 1.86 ms.
The slowest worker built its index in 0.50 / 0.51 / 0.86 / 1.89 ms for
A/B/C/D. Time from launching the first worker to observing all four port
files was about 19–20 ms, including the launcher's 10 ms polling interval.

### Reproduce and hand off

The [developer runbook on the integration branch](https://github.com/AmirhosseinKhanlari/cse542-group15/blob/experiment/aws-rust-integration/docs/developer/rust-distributed.md)
covers Linux compilation, verified download, physical shard assignment,
private port 7400, worker readiness, coordinator CLI, safe publication,
failed epochs and teardown. Native code was built at `110fc2b`; the matrix
driver is at `c354258`; pin `20578ef86a3d1adf4aeeadb42c7d47eef90e148d` for
these commands, including the S3 and Linux wrappers. Use the input package
`s3://cse542-g15/inputs/rust-distributed/20261127-c354258-seed542-v1/`.
No synthesised population, prebuilt index or macOS binary is distributed.

All **432 headline runs** completed with three repetitions per cell; none
were skipped or failed. They checked 4,608,000 vote cells in total. An
additional smoke, 12 single-query trials and 16 RSS trials were verified and
kept outside the headline. Lowest headline admission was 6.00 GiB (minimum
4.50 GiB). A separate source audit checked all physical feature/label pairs
and position coverage in the nine staged layouts. A local ARM64 Linux
container built the pinned release and matched the 30K oracle with four TCP
workers on each arm; its timings are excluded.

**Verified results archive:**
`s3://cse542-g15/results/kalvin_local/rust-distributed-20261127-33c45d1-v1/results.tar.gz`
(154,001 bytes; SHA-256 `8a5d376a84f65ba439f647304d1592865a3d7ccab7be5792bf48a10723ed7c31`).
It contains `summary.csv`, individual trial ledgers, per-PID RSS samples,
environment metadata and test logs. The archive and its checksum object
were downloaded after conditional upload; all 49 inner file checksums passed.
The input archive likewise passed readback and all 37 inner checksums.

```bash
# From the pinned integration checkout with the release binary built:
S=scripts/benchmark_rust_distributed.sh
# INPUT30 = extracted, checksum-verified package; WORKLOAD = approved source.
$S audit --workload "$WORKLOAD" --input "$INPUT30"
$S bench --input "$INPUT30" --out "$R/run30" --reps 3
$S prepare --workload "$WORKLOAD" --population 240000 --out "$R/input240"
$S bench --input "$R/input240" --out "$R/run240" --reps 3
$S prepare --workload "$WORKLOAD" --population 960000 --out "$R/input960"
$S bench --input "$R/input960" --out "$R/run960" --reps 3
$S bench --input "$INPUT30" --out "$R/single" --batch 1 --workers 0 1 4 --grids grid --reps 1
$S bench --input "$INPUT30" --out "$R/profile" --grids grid --profile --reps 1
$S summary --out "$R/summary.csv" "$R/run30" "$R/run240" "$R/run960" "$R/single" "$R/profile"
```

All speedups here are **localhost** measurements: workers share caches, cores,
RAM and memory bandwidth. A Linux single-node anchor, cgroup-enforced build
and serving capacity, real cross-host 1/2/4 strong scaling, physical summary
communication, packed vs bitmap computation and equivalent-service-level
cost remain **open AWS experiments**. No EC2 compute was launched. There is
no evidence here of cloud cost savings, better classification, a useful
pre-retraining decision rule, or production readiness.
