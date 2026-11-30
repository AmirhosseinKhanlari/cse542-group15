# Distributed PSI on Spark (AWS)

Computes the drift detector's PSI histogram counts as a MapReduce job on a Spark standalone cluster of EC2
instances, with a configurable number of workers, and measures execution time, memory, throughput, shuffle
volume and AWS cost. Owner: Wenjun. Status: implemented and run on EC2. Full benchmark on 2026-11-25
(1 master + 4 workers; 1, 2 and 4 workers; x1 and x10; 3 repeats): every run equal to the sequential
counts; in-mapper combining (D4) overtakes the sequential pass between 1 and 2 workers and is 2.2× faster
with 4 workers at x10; 1.93 h, about $0.96 ([results](#full-benchmark-2026-11-25)). The PSI-first EC2 suite of
the [AWS handoff](../plans/flow-retrieval-agent-handoff.md) on the fixed development workload is implemented and
tested locally ([below](#distributed-psi-on-the-development-workload-handoff-section-1)); the development inputs
arrived on 2026-11-25 and passed every check locally; not yet run on EC2.

This is the distributed PSI slice of research question 2 in the
[scalable adaptive replay roadmap](../plans/scalable-adaptive-replay.md) ("start with frozen windows and
shared-bin PSI counts"), run on AWS. It follows that roadmap's PSI contract: the frozen v3 detector reference,
fixed window IDs, integer `(window, feature, bin)` counts summed before smoothing and PSI are applied once,
never an average of shard PSI values. It is the Spark counterpart of the local `merged_psi` proof in the
[disk-backed replay prototype](bounded-replay.md). It does not change the detector: every distributed variant
must produce exactly the counts of the sequential computation, and through them exactly the PSI of
`drift_detection/drift_psi.py`. `psi_bench.py` checks this on every run and exits with status 3 if any
variant differs.

## What is computed

For each window of `--window` flows (default 1,000, the detector's batch size) and each of the 57 detector
features: how many values fall into each reference decile bin. The bins are those of the **frozen v3
detector reference** `results/mixed_replay_20261120_v3_clean/reference.json` (SHA-256 `374ccca5…`, the file
`experiments/bounded_replay.py` pins); binning is `drift_psi.bin_indices` (non-finite values are left out).
PSI per window and feature follows from the counts with the detector's own smoothing. Window `w` holds the
flows with `row_id // window == w`, i.e. consecutive flows in dataset order: these are fixed systems
windows, not the mixed replay batches of the adaptive experiments.

| Variant | Map | Shuffle | Reduce |
| --- | --- | --- | --- |
| S | – (sequential numpy on the driver: the ground truth) | – | – |
| D1 | one `((window, feature, bin), 1)` pair per value | every pair (`partitionBy`, no combiner) | count per key |
| D2 | same pairs | `reduceByKey`: map-side combiner | sum |
| D3 | same pairs as a DataFrame | `groupBy().count()`: Spark SQL partial aggregation | count |
| D4 | in-mapper combining: one numpy histogram per (window, feature) per file | one array per key and file | `reduceByKey(np.add)` |

D1-D3 share the same map function, so their differences are the shuffle and aggregation strategy alone.
One parquet file is one map task; each task reads its file straight from S3 with pyarrow (no Hadoop S3
connector needed). D1 and D3 materialise one record per value, so they are skipped above `--max-d1-rows`
and `--max-d3-rows` (default 2,000,000 rows each, i.e. they run at x1 only; at x10 D3 alone would take
about 30 minutes per run on one worker). Skipped runs are listed at the end of `summary.md`.

## Files

| File | What it does |
| --- | --- |
| `spark/psi_spark.py` | Binning, the five variants, metrics from Spark's REST API (stage totals, executor peaks) |
| `spark/prepare_psi_data.py` | Builds the benchmark data: reference bins, `x<K>/part-*.parquet`, `manifest.json` (local or `s3://`) |
| `spark/psi_bench.py` | One Spark application: runs the chosen variants, checks each against S, writes JSON lines |
| `spark/psi_summary.py` | Markdown table per scale, worker count and variant (median of warm repeats, speedup, cost) |
| `uv.lock` groups core + `spark` | `pyspark==4.0.1` and the core pins, rendered into each node's user data by `aws_spark_cluster.sh` (`python -m scheduler pins --groups spark`); the 2026-11-26 campaign used the archived `requirements-spark.txt` + `requirements-flow-retrieval.txt` (`configs/archive/environments/`) |
| `spark/psi_dev.py` | Development-workload PSI suite: `validate` inputs; `run` sequential reference or Spark workers (handoff section 1) |
| `spark/psi_dev_summary.py` | Markdown table of a development-workload run (speedups, latency, cost, correctness, per-node memory) |
| `scripts/aws_spark_cluster.sh` | From CloudShell: `up N` / `status` / `down CLUSTER` |
| `scripts/aws_spark_node.sh` | User data for master and workers (filled in by `aws_spark_cluster.sh`) |
| `scripts/aws_spark_bench.sh` | On the master: prepare data if missing, run every worker count and scale, upload results |
| `scripts/aws_psi_dev_bench.sh` | On the master: validate, sequential reference, 1/2/4 worker hosts per scheme and replica factor, upload |
| `tests/test_spark_psi.py` | Bins and PSI equal the detector's; D1-D4 equal S in Spark local mode (skipped without pyspark and Java) |
| `tests/test_psi_dev.py` | Reducer equals the in-memory detector; ties, NaN/inf, uneven and empty shards; duplicate, missing, late and stale results; first-mismatch and trace reports; Spark equals sequential with replicas and both schemes |

## Benchmark data

`prepare_psi_data.py` reads the frozen dataset (`inputs/v3`), drops the `final_test` and `excluded` apps of
`splits/app_groups_v3.json` (no reserved final-test flow is written; the source file itself is scanned, as
the roadmap's reserve constraint notes), copies the frozen reference byte for byte after checking its
SHA-256, and writes the remaining 1,321,293 flows in their original order as `x1`, 100,000 rows per file.
`x<K>` repeats them K times with continuing `row_id`s: a synthetic systems workload that grows without
changing the distribution, never more independent apps. `--fit-reference` fits a new reference on the
training apps instead (not the detector's). `manifest.json` records the source and reference hashes; a
destination prepared with another reference or source is refused.

| Scale | Rows | Files (map tasks) | Size |
| --- | --- | --- | --- |
| x1 | 1,321,293 | 14 | 138 MB |
| x10 | 13,212,930 | 140 | about 1.4 GB |

Data lives in `s3://cse542-g15/data/psi/` (`reference.json`, `manifest.json`, `x1/`, `x10/`, ...);
`aws_spark_bench.sh` creates a scale the first time it is asked for and reuses it afterwards. It takes the
frozen reference from `s3://cse542-g15/inputs/v3/results/mixed_replay_20261120_v3_clean/reference.json` if
it is among the frozen inputs, else from `s3://cse542-g15/data/psi/frozen/reference.json`. If neither
exists, upload your local copy of the file (`results/mixed_replay_20261120_v3_clean/reference.json`) to the
second path once; the SHA-256 check rejects any other file.

## Cluster

```
CloudShell                          EC2 (default VPC, us-east-2, security group cse542-spark)
--------------------------------    ---------------------------------------------------------------
aws_spark_cluster.sh up N  ──────▶  master  m7i-flex.large: Spark master :7077 (UI :8080), driver,
                                            clone of code/<branch>.bundle, aws_spark_bench.sh
                                    worker × N  m7i-flex.large: Spark worker, 2 cores, 6 GiB
                                            (one executor per worker: 2 cores, 5 GiB)
S3 results/spark/<run>/   ◀──────── results.jsonl, summary.md, cluster.json, run.log
```

- Every node: Ubuntu 24.04, Java 17, `/opt/venv` with the locked core + `spark` pins (originally `configs/archive/environments/requirements-spark.txt`), 30 GiB gp3,
  instance profile `cse542-ec2` (S3 access to this bucket only), Shutdown behavior **Terminate**, hard
  power-off after `--hours` (default 4).
- Workers power off on their own when the master has been unreachable for 10 minutes, so terminating the
  master (or the master finishing an `--autorun`) ends the whole cluster.
- **Worker counts** inside one cluster: each Spark application asks for `--workers W` executors
  (`spark.cores.max = 2W`), so one cluster of N workers measures 1, 2, ..., N workers in turn.
- The security group allows all traffic between members of the group and SSH (EC2 Instance Connect).
  `aws_spark_cluster.sh` creates it the first time.

## Running it

**1. Publish the code** (your machine). The nodes clone a bundle from S3; only committed work goes in.

```sh
git checkout aws-spark                      # the branch with these files
git bundle create aws-spark.bundle aws-spark
```

Upload `aws-spark.bundle` to `s3://cse542-g15/code/` (S3 console > Upload, or `scripts/aws_publish.sh code`
where the AWS CLI is installed).

**2. Get the scripts into CloudShell** (AWS console, region us-east-2, CloudShell icon):

```sh
aws s3 cp s3://cse542-g15/code/aws-spark.bundle . && git clone -q -b aws-spark aws-spark.bundle cse542-group15
cd cse542-group15
```

After publishing a new commit, `git pull` there from the new bundle (or delete the folder and clone again).

**3. Pilot** (about 15 minutes, about $0.08): 2 workers, x1 only, one repeat.

```sh
scripts/aws_spark_cluster.sh up 2 --autorun "--workers 1,2 --scales 1 --repeats 1 --tag pilot"
```

**4. Full benchmark** (about 2 hours, about $1; see the cost table below): 4 workers, x1 and x10.

```sh
scripts/aws_spark_cluster.sh up 4 --autorun "--workers 1,2,4 --scales 1,10 --repeats 3"
```

With `--autorun` the master runs the benchmark when its workers have registered, uploads the results and
powers off; the workers follow within about 10 minutes. Without it the cluster waits: connect to the master
with EC2 Instance Connect and run `cd ~/cse542-group15 && scripts/aws_spark_bench.sh ...` yourself (in
`tmux`), then `scripts/aws_spark_cluster.sh down <cluster>` from CloudShell.

`aws_spark_bench.sh` options: `--workers 1,2,4` (each at most the cluster's N), `--scales 1,10`,
`--variants S,D1,D2,D3,D4`, `--repeats 3`, `--window 1000`, `--local` (also run each scale in Spark local
mode on the master alone: a no-cluster reference), `--tag NAME`. Lists are comma-separated without spaces.

**5. Watch and stop.**

```sh
scripts/aws_spark_cluster.sh status                 # all spark clusters
scripts/aws_spark_cluster.sh down spark-1125-2040   # terminate one cluster now
```

On the master: `tail -f /var/log/cloud-init-output.log` (setup and the autorun), the Spark UI on port 8080
of the master's private IP (from inside the VPC). Afterwards EC2 > Instances should show every node
**terminated** and EC2 > Volumes nothing left.

**6. Collect.**

```sh
aws s3 ls s3://cse542-g15/results/spark/
aws s3 sync s3://cse542-g15/results/spark/<run> results/spark/<run>
python3 spark/psi_summary.py results/spark/<run>/results.jsonl results/spark/<run>/cluster.json
```

## What is measured

One JSON line per application, variant and repeat in `results.jsonl`:

| Field | Meaning |
| --- | --- |
| `wall_s`, `rows_per_s` | Driver wall time of the variant (read, map, shuffle, reduce, collect); throughput in flows per second |
| `counts_equal_S`, `psi_equal_S` | Exact equality with the sequential counts, and of the PSI computed from them |
| `stages`, `tasks`, `executor_run_ms` | Spark stage totals for this variant (its own job group) |
| `shuffle_write_bytes`, `shuffle_read_bytes`, `shuffle_write_records` | Shuffle volume; for RDD variants records are pickled batches, so compare bytes |
| `memory_spilled_bytes`, `disk_spilled_bytes`, `peak_execution_memory` | Spills and Spark's execution-memory peak |
| `peak_executor_jvm_heap_bytes`, `peak_executor_python_rss_bytes` | Highest executor JVM heap and Python worker memory so far in the application (sampled every 0.5 s) |
| `executor_peaks` | The same peaks per executor (one per worker node): host, Python worker RSS, executor JVM RSS and heap; `summary.md` lists them per node |
| `keys`, `values`, `counts_digest`, `psi_digest`, `psi_on` | Exact digests of the result (below) and where PSI was computed (`driver` or `reducers`) |
| `driver_peak_rss_bytes` | Driver process peak RSS |
| `cost_usd`, `nodes_billed`, `price_per_hour` | `(workers + 1) × price × wall_s / 3600`: the run priced on a cluster of exactly its size (`summary.md` prices S as one machine) |
| `workers`, `scale`, `rows`, `files`, `window`, `repeat`, `label`, `session_start_s`, `python` | Run description |

`summary.md` gives the median of the warm repeats (repeat 0 is reported as the cold run), speedup over one
worker and over S, the equality check per group, and a per-node memory table.

**Exact digests.** Every run reports `keys` (window-feature pairs), `values` (finite values counted) and two
64-bit digests: the sum, modulo 2^64, of a BLAKE2b hash of every `(window, feature, counts)` and of every
`(window, feature, PSI)`. The sums do not depend on partitioning or order, so the driver can check a
distributed result against the sequential one without holding either. A run equals S when keys, values
and both digests match; with `--psi-on driver` the full counts and PSI table are also compared directly
whenever S ran in the same application. A digest collision has probability about 2^-64.

**Reducer-side PSI (`--psi-on reducers`, S and D4).** Collecting every window's counts on the driver grows
with the data (at x100, about 7.5 million window-feature arrays). In this mode each `(window, feature)` is
finalised where it is reduced: its smoothing and PSI are computed there and only the digests are combined
(`treeReduce`); S streams the files in row order and closes each window as soon as no later file can hold
it. This follows the roadmap's contract (sum integer counts first, compute PSI once, never average shard
PSI). D1-D3 keep collecting on the driver; they run at x1 only.

**Sequential truth once per scale.** `aws_spark_bench.sh` passes `--truth results/.../truth_x<K>.json`: the
first application of a scale runs and times S and saves its digests; later applications (other worker
counts) reuse them and do not rerun S. `cluster.json` adds the whole cluster's bill so far: every node
since the master booted, idle workers and setup included (the actual charge, not the per-run cost).

## Full benchmark (2026-11-25)

Cluster `spark-1125-2150`: 1 master + 4 workers, m7i-flex.large (2 vCPU, 8 GiB), us-east-2; frozen reference
(`374ccca5…`), windows of 1,000 flows; 3 repeats per cell, warm median of repeats 1-2; x1 = 1,321,293 flows
(14 files), x10 = 13,212,930 flows (140 files, synthetic copies). Command:
`scripts/aws_spark_cluster.sh up 4 --autorun "--workers 1,2,4 --scales 1,10 --repeats 3 --tag full"`.
Exit status 0. Results: `s3://cse542-g15/results/spark/full_spark-1125-2150_*/` (`summary.md`,
`results.jsonl`, `cluster.json`, `run.log`).

**Correctness.** Every run of every variant, worker count and scale has exactly the sequential counts and
PSI (`counts_equal_S` and `psi_equal_S` true in all lines).

**Wall time, seconds** (speedup over the same variant on 1 worker in brackets):

| Scale | Variant | 1 worker | 2 workers | 4 workers | Shuffle MiB |
| --- | --- | --- | --- | --- | --- |
| x1 | S (driver, 1 machine) | 6.87 | 6.87 | 6.82 | – |
| x1 | D4 in-mapper combining | 8.92 | 5.21 (1.71) | 3.62 (2.47) | 2.1 |
| x1 | D2 `reduceByKey` | 45.80 | 25.59 (1.79) | 17.05 (2.69) | 3.6 |
| x1 | D3 DataFrame `groupBy` | 196.23 | 97.92 (2.00) | 59.53 (3.30) | 6.5 |
| x1 | D1 no combiner | 210.83 | 107.33 (1.96) | 65.66 (3.21) | 26.0 |
| x10 | S (driver, 1 machine) | 71.68 | 70.89 | 70.35 | – |
| x10 | D4 in-mapper combining | 92.07 | 50.70 (1.82) | 32.60 (2.82) | 29.5 |
| x10 | D2 `reduceByKey` | 466.70 | 250.10 (1.87) | 156.63 (2.98) | 44.0 |

D1 and D3 are not run at x10 (`--max-d1-rows`, `--max-d3-rows`). Repeats vary by under 3% in almost every
cell.

**Findings**

1. **Crossover between 1 and 2 workers, for D4 only.** D4 on one worker is 1.3× slower than S at both
   scales; with 2 workers it is 1.3× (x1) and 1.4× (x10) faster, with 4 workers 1.9× and 2.2× faster
   (405,000 vs 188,000 flows/s at x10). D2 never overtakes S: at x10 with 4 workers it is still 2.2×
   slower. D1 and D3 are 9-30× slower than S at x1.
2. **How much is combined before the shuffle decides the outcome.** S and D4 run the same map kernel
   (`part_histograms`), so D4's gap to S is Spark's overhead (scheduling, serialisation, shuffle, reduce);
   D1-D3 emit one record per value and pay for it in Python serialisation even when Spark combines them
   (D2, D3). A combiner cuts the shuffle by 86% (D2 vs D1, x1) and in-mapper combining by 92% (D4).
3. **Scaling.** At x10, D4 reaches 91% parallel efficiency on 2 workers and 71% on 4; D2 94% and 75%. At x1,
   D4 on 4 workers reaches only 2.47×: 14 map tasks on 8 cores run in two waves. Variants with more work per
   record (D1, D3) scale best (3.2-3.3× on 4 workers) but stay slowest in absolute terms.
4. **Distribution buys latency, not cost.** Priced on a cluster of exactly its size, D4 at x10 costs
   $0.0041 (2 workers) and $0.0043 (4 workers) per run against $0.0019 for S on one machine: 2.2-2.3× the
   machine time for a 1.4-2.2× shorter run. At this data size a cluster pays off only when time to result
   matters more than cost.
5. **Memory is not a constraint here.** Peak executor Python RSS 0.59-0.66 GiB; peak executor JVM heap at
   most 1.1 GiB (x10, 4 workers); workers have 8 GiB. These are the highest values over the executors of each
   application, not per node.

**Cost.** Whole cluster 1.93 h × 5 nodes: $0.93 EC2 + $0.03 EBS (estimate from `cluster.json`), including
setup and preparing x10 in S3.

## Distributed PSI on the development workload (handoff section 1)

The handoff's primary deliverable: PSI-only, model-free monitoring of the **130 development windows × 1,000
flows** (`results/parallel_store_20261125`, eight ordered 125-row shards per window) on one coordinator and 1, 2
and 4 EC2 worker hosts, against a direct sequential reference on the same instance type. `spark/psi_dev.py`
(Spark is only the transport between hosts):

- **Workers** get versioned tasks (`psi-dev/1`) naming run, replica, window, shard, row count and row digest,
  feature order and the frozen reference/threshold hashes; they reject any other version. They read their
  shard (S3 or a verified worker-local copy), bin with `drift_psi.bin_indices` and return integer counts per
  feature/bin and valid-row totals (the counting of `pipeline/parallel_replay.map_partition`, without the
  forest). Workers never see labels or capture identities.
- **The coordinator** (the driver) checks membership, identities, row digests, offsets and completeness,
  drops exact duplicate results and rejects conflicting, missing or stale ones, sums the counts, then applies
  `drift_psi._smooth`, `drift_psi.psi` and the existing threshold rule (`drift_psi.alarms`, PSI component)
  once per window, in window order (`pipeline/parallel_replay.reduce_batch`, PSI-only). Shard PSI values are
  never averaged.
- **Equivalence gates.** Every run is compared with the sequential reference: exact integer counts, valid
  totals, NaN masks, PSI values and alarm flags, with the first differing window reported and exit status 3.
  Replica 0 is compared with the saved development trace (`bounded_memory_profile_20261125/events.jsonl`,
  `psi_alarm`, not the combined alarm): identical alarm flags required, PSI differences reported (the trace
  was recorded on another platform). Replicas must equal their original windows.
- **Validation before publishing tasks** (`psi_dev.py validate`, coordinator only): store manifest SHA-256
  `8a428b95…`, every worker file and label sidecar against the manifest, row identities per shard, worker
  files holding only `id` and `x`, the capture allowlist (sidecar captures within the v3 development replay
  and not reserved), and the reference, threshold and trace hashes from the handoff.
- **Measured per run:** wall time, flows/s, windows/s, window latency p50/p95, per-task read and bin time,
  stragglers (p95 over windows of slowest/median task), coordinator reduce + smooth + alarm time, result and
  task payload bytes, bytes read, coordinator and per-node peak memory, cost per run and per million flows.
  **Cold** = a fresh Spark application reading from S3 (with session start and executor registration in
  `cold_end_to_end_s`); **warm** = the store pre-staged on every worker host's disk (verified copies), three
  repeats.
- **Strong scaling** at fixed volume, inputs, partition scheme, worker resources (one executor of 2 cores per
  host, one numeric thread) and jobs in flight (8). Two schemes: `1x1` (one window per Spark job, one shard
  per task: per-window latency) and `16x8` (16 windows per job, one window per task: Spark's per-task cost
  amortised). **Synthetic volume:** replicas 1, 4, 8 repeat whole windows with their own `(replica, window)`
  identities and unchanged boundaries (130, 520, 1,040 windows); labelled synthetic.
- **Environment:** every node installed `pyspark==4.0.1` plus the archived `configs/archive/environments/requirements-flow-retrieval.txt`
  (numpy 1.26.4, pandas 2.3.3, pyarrow 23.0.1, ...), the versions of the Mac trace.

**Local check (sandbox, not a result):** on a synthetic 130-window store in the same format, a standalone
master with two workers on one 2-core machine gave exact equality with the sequential reference and with a
synthetic trace at every worker count, scheme and replica factor. It also showed why the scheme matters: a
shard takes about 1.5 ms to read and bin, while each Spark task costs tens of milliseconds to schedule, so
`1x1` mostly measures scheduling. Timings on EC2 decide.

**Real inputs, local pre-check (2026-11-25, sandbox; not an EC2 result).** Kalvin's artifact package
(`ARTIFACT_MANIFEST.json`, 267 files) matched byte for byte. `psi_dev.py validate --strict-hashes` passed: store
manifest `8a428b95…`, all 130 worker files and label sidecars, every shard's row identities, worker files holding
only `id` and `x`, the capture allowlist, and the reference, threshold and trace hashes. The sequential reference
on the 130 windows (and on 4 replicas) reproduced the saved trace: all 130 `psi_alarm` flags identical (7 alarms),
largest PSI difference 2.8e-17 (numpy 2.5 here, 1.26 on the trace's Mac; the EC2 nodes use 1.26).

**Inputs.** Git-ignored; the handoff forbids regenerating them from the shared raw dataset. Upload once,
keeping the names:

```sh
aws s3 sync parallel_store_20261125/ s3://cse542-g15/inputs/psi-dev/parallel_store_20261125/
aws s3 cp events.jsonl s3://cse542-g15/inputs/psi-dev/bounded_memory_profile_20261125/events.jsonl
aws s3 cp thresholds.json s3://cse542-g15/data/psi/frozen/thresholds.json   # only if not in inputs/v3
```

**Run** (from CloudShell; 1 coordinator + 4 workers, 10 vCPU):

```sh
scripts/aws_spark_cluster.sh up 4 --hours 3 --script aws_psi_dev_bench.sh --autorun "--workers 1,2,4 --replicas 1,4,8 --repeats 3"
```

Defaults since the first attempt: the cold run (from S3) only at replica factor 1 (`--cold-replicas`), the
latency scheme `1x1` only at factor 1 (`--latency-replicas`), the throughput scheme `16x8` at 1, 4 and 8. Results
are synced to S3 after every step and every 5 minutes, and the master's hard limit is 30 minutes later than the
workers', so a run cut short keeps what it finished.

**First EC2 attempt (2026-11-26, cluster `spark-1126-0417`, lost).** The first plan (cold runs at every replica
factor, both schemes at every factor) did not finish within the 4-hour limit, and the bench script uploaded only
at its end, so the results directory was lost with the master (about $1.9 of credits). What the live log showed
before then is an EC2 result on m7i-flex.large with the pinned environment:

| Sequential reference | x1 (130 windows) | x4 (520) | x8 (1,040) |
| --- | --- | --- | --- |
| Cold, every shard read from S3 | 116.1 s (1.12 windows/s, p95 940 ms) | 457.9 s | 897.5 s |
| Warm, verified local copy (3 repeats) | 3.75-3.80 s (34.2-34.6 windows/s, p95 29 ms) | 16.4-16.5 s | 30.7-33.9 s |

Every run was equal to itself across repeats and reproduced the saved trace (`psi_alarm` and PSI). Reading each
125-row shard from S3 (separate requests for the file footer and the row group) costs about 0.9 s per window, about
30 times the work of binning and counting it; S3 request latency, not computation, dominates a cold pass at this
size. The first Spark application (1 worker, scheme `1x1`, x1, cold) took 155.2 s (0.84 windows/s, p95 9.7 s),
also equal to the sequential reference and the trace. These are the reasons for the defaults above.

Results: `s3://cse542-g15/results/psi_dev/<tag>_<cluster>_<time>/` with `validation.json`, `results.jsonl`,
`truth/` (sequential results per replica factor), `summary.md` (`spark/psi_dev_summary.py`), `cluster.json`,
`host.txt`, `pip-freeze.txt`, `run.log`. **Estimate** (from the first attempt): sequential reference about
5 minutes, scheme `1x1` about 4 minutes per worker count, scheme `16x8` about 5 minutes per worker count, plus
setup: about 1 h of 5 nodes, **about $0.50** (actual: 0.73 h, $0.36; see below). The plan's "do four only if the pair is correct" is met by order: 1 and 2 workers run
first and any mismatch stops the run.

### EC2 results (2026-11-26, cluster `spark-1126-1505`)

1 coordinator + 4 worker hosts, m7i-flex.large (2 vCPU, 8 GiB), us-east-2, pinned environment (numpy 1.26.4,
pyspark 4.0.1); one executor of 2 cores per worker host, one numeric thread, 8 jobs in flight. Command as above
(`--workers 1,2,4 --replicas 1,4,8 --repeats 3`, defaults for the rest). Validation passed (`--strict-hashes`),
exit status 0, 0.73 h. Results: `s3://cse542-g15/results/psi_dev/psidev_spark-1126-1505_20261126_150818/`; the
summary is copied to [`results/psi_dev/psidev_spark-1126-1505_20261126_150818/summary.md`](../../results/psi_dev/psidev_spark-1126-1505_20261126_150818/summary.md).

**Correctness.** All 52 measured runs (10 sequential, 42 Spark) are equal to the sequential reference: integer
counts, valid totals, NaN masks, PSI values and alarm flags of every window. Every replica equals its original
window. Replica 0 reproduces the saved development trace in every run: all 130 `psi_alarm` flags identical, largest
PSI difference 1.1e-16. No duplicate, missing or stale results were seen.

**Wall time, seconds** (median of 3 warm repeats; cold is one run; speedup over 1 worker in brackets):

| Phase | Replicas (windows) | Sequential (1 core) | Scheme | 1 worker | 2 workers | 4 workers | 4 workers vs sequential |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cold (S3) | x1 (130) | 117.6 | `16x8` | 71.8 | 38.0 (1.89) | 21.0 (3.42) | **5.6× faster** |
| cold (S3) | x1 (130) | 117.6 | `1x1` | 162.4 | 80.9 (2.01) | 42.9 (3.79) | 2.7× faster |
| warm (local) | x1 (130) | 3.95 | `16x8` | 16.6 | 8.53 (1.95) | 4.79 (3.47) | 0.82× (slower) |
| warm (local) | x4 (520) | 15.8 | `16x8` | 64.3 | 32.8 (1.96) | 16.9 (3.81) | 0.93× (slower) |
| warm (local) | x8 (1,040) | 31.6 | `16x8` | 127.8 | 65.3 (1.96) | 33.0 (3.87) | 0.96× (slower) |
| warm (local) | x1 (130) | 3.95 | `1x1` | 97.1 | 52.0 (1.87) | 26.7 (3.64) | 0.15× (slower) |

Cold end to end, including Spark session start and executor registration: `16x8` 77.5 / 43.3 / 26.7 s and `1x1`
167.9 / 86.3 / 48.7 s on 1 / 2 / 4 workers, against 117.6 s sequential (4.4× faster on 4 workers with `16x8`).
Warm repeats vary by under 5%, except `1x1` on one worker (88.8-103.3 s).

**Findings**

1. **The distributed PSI path scales almost linearly with worker hosts.** At fixed volume, 4 workers are
   3.4-3.9× faster than 1 (85-97% parallel efficiency); efficiency grows with volume (`16x8`: 87% at x1, 95% at
   x4, 97% at x8), because the fixed per-application and per-wave costs are spread over more windows.
2. **Cold (reading from S3): distribution wins clearly.** A cold pass is bound by S3 request latency (about 0.9 s
   per window sequentially, about 30 times the binning work), and Spark overlaps those requests across tasks and
   hosts. Even one worker host with `16x8` beats the sequential pass (1.64×); 4 workers are 5.6× faster (4.4× with
   session start) and, priced on the whole cluster, slightly cheaper per flow ($0.0215 vs $0.0241 per million
   flows).
3. **Warm (data already local): the sequential pass is not beaten on 4 workers.** One sequential core processes
   32.9 windows/s at every volume; Spark reaches 27.2 (x1), 30.8 (x4) and 31.5 windows/s (x8) on 4 workers (8
   cores), at 5× the cost per flow ($0.0042 vs $0.0008 per million flows at x8). One Spark task costs about 0.2 s
   whatever it carries (one shard in `1x1`: 1,040 tasks in 97 s on 2 cores; one 8-shard window in `16x8`: 130 tasks
   in 16.6 s), against about 30 ms for a whole window sequentially, so Spark needs roughly 8 cores to match one
   sequential core. With efficiency near 97% at x8, the crossover is expected at about 5 worker hosts; this was
   not run (the vCPU quota allows up to 15 workers).
4. **Per-window latency favours the sequential pass by far.** Window latency p95 is 30 ms sequentially and 1.7 s
   with `1x1` on 4 workers (6.5 s on 1 worker); `16x8` returns 16 windows together (p95 4-16 s) and is a throughput
   scheme only. For online, window-by-window monitoring at 1,000 flows per window, a single process is the better
   design; distribution pays off when windows have to be fetched from S3 or volume grows.
5. **Memory and traffic are small and flat.** Per worker host: Python workers 450-454 MiB, executor JVM 294-349
   MiB, unchanged from x1 to x8; coordinator peak RSS 922 MiB (8 GiB per node). Each window returns about 38 KiB of
   counts to the coordinator (4.8 MiB per 130 windows) and reads about 100 KiB of shards.

**Cost.** This run: 5 nodes for 0.73 h = $0.35 EC2 + $0.01 EBS (`cluster.json` estimate, setup included). The lost
first attempt cost about $1.9, so item 1 used about $2.3 of credits in total.

**Limitations.** The workload is small (130 windows of 1,000 flows); replicas add windows, not larger windows. The
sequential reference is single-threaded on one of the instance's two vCPUs; a two-process local version (not
measured) would raise the warm bar further. Cold results are one run each and depend on S3 request latency for
many small (125-row) objects. Costs are machine time prorated to each run on a cluster of exactly its size; the
whole-cluster bill is given above. The split of the ~0.2 s per Spark task (scheduling, serialisation, Python
worker, reading) is in `results.jsonl` (`task_read_s_sum`, `task_bin_s_sum`) but not yet analysed. m7i-flex
instances are not guaranteed full CPU at all times, which may add noise.

## Supplementary: large-volume scaling (optional)

Lower priority than the development-workload suite above. Prepared and tested locally (standalone master with two workers: all digests equal across
driver mode, reducer mode, streaming S and the cached truth); not yet run on EC2:

```sh
scripts/aws_spark_cluster.sh up 8 --hours 5 --autorun "--workers 1,2,4,8 --scales 10,100 --variants S,D4 --repeats 3 --psi-on reducers --tag scale"
```

- **Questions.** Does D4's advantage over S grow from 13.2 million (x10) to 132 million flows (x100), and
  how far does it scale to 8 workers? What does moving PSI to the reducers cost or save at x10 (compare
  with the full benchmark's driver-mode D4)? What is each node's peak memory?
- **Scope.** S and D4 only: D2 never overtook S, and D1/D3 are limited to x1. x100 is 140 copies of the
  14-file x1, i.e. 1,400 map tasks and about 14 GB in `s3://cse542-g15/data/psi/x100/` (synthetic copies;
  about $0.32 per month while kept).
- **Needs 18 vCPU** (1 + 8 m7i-flex.large). If the account quota is lower, use `up 7` with
  `--workers 1,2,4,7` (16 vCPU) or fewer.
- **Estimate.** From the full benchmark: x10 about 15 minutes; preparing x100 about 15 minutes; x100 S once
  (3 × about 12 minutes) and D4 on 1, 2, 4, 8 workers (about 46, 23, 15 and 8 minutes); about 2.8 h of
  9 nodes in all, **about $2.40** (with 8 nodes about $2.10).

## Pilot results (local, not EC2)

Full-size x1 (1,321,293 flows, 1,322 windows of 1,000) with the frozen reference, in Spark local mode with
2 cores and 7 GiB, close to one m7i-flex.large; one repeat; local disk instead of S3. All variants equal to S.
On the first 300 windows the PSI also equals `drift_psi.score_window` exactly (largest difference 0).

| Variant | Wall s | Rows/s | Shuffle written |
| --- | --- | --- | --- |
| S | 3.0 | 435,000 | – |
| D4 | 4.1 | 326,000 | 2.1 MB |
| D2 | 18.7 | 71,000 | 3.6 MB |
| D3 | 84.2 | 16,000 | 6.5 MB |
| D1 | 110.2 | 12,000 | 18.6 MB |

At this size the sequential pass is fastest and in-mapper combining (D4) comes closest; emitting one record
per value (D1-D3) costs 6-36×. Whether more workers overturn this at x10 is what the EC2 run measures.

## EC2 pilot (2026-11-25)

Cluster `spark-1125-2118`: 1 master + 2 workers, m7i-flex.large, x1 (1,321,293 flows, 1,322 windows of 1,000),
one repeat each (cold runs only), frozen reference from `data/psi/frozen/`. Exit status 0; every variant equal
to S. Results: `s3://cse542-g15/results/spark/pilot_spark-1125-2118_20261125_212051/`.

| Variant | 1 worker s | 2 workers s | Speedup | Shuffle MiB | Peak executor Python / JVM MiB |
| --- | --- | --- | --- | --- | --- |
| S (driver only) | 6.7 | 6.8 | – | – | – |
| D4 | 9.0 | 5.8 | 1.56 | 2.1 | 620 / 860-980 (shared with D3) |
| D2 | 45.1 | 27.0 | 1.67 | 3.6 | 620 / 125 |
| D3 | 193.6 | 112.0 | 1.73 | 6.5 | 620 / 860-980 |
| D1 | 217.7 | 106.3 | 2.05 | 26.0 | 575 / 125 |

- With two workers, in-mapper combining (D4) overtakes the sequential pass on the driver (5.8 s vs 6.8 s);
  with one worker it does not (9.0 s). One cold repeat per cell: the full run's warm medians decide.
- Each variant is 2-2.5× slower on one EC2 worker than in local mode on the 2-core sandbox (D2 45 s vs
  19 s): tasks read from S3, executors and driver are on different machines. Local timings do not predict
  cloud timings.
- Whole cluster: 0.26 h of 3 nodes, $0.074 EC2 + $0.003 EBS.

## Cost (m7i-flex.large, $0.0958/h, us-east-2)

| Run | Nodes | Hours | EC2 + EBS |
| --- | --- | --- | --- |
| Pilot (1, 2 workers; x1; 1 repeat) | 3 | 0.26 | about $0.08 |
| Full benchmark (1, 2, 4 workers; x1, x10; 3 repeats) | 5 | 1.93 | about $0.96 |

S3 storage for the benchmark data (x1 and x10, about 1.5 GB) is about $0.04 per month. A cluster costs about
(workers + 1) × $0.0958 per hour; `cluster.json` reports each run's figure.

## Limits and notes

- **Free plan:** only m7i-flex.large fits; an account vCPU quota may refuse a large cluster (1 + 4 nodes is
  10 vCPU). If the worker launch fails, `aws_spark_cluster.sh` terminates the master and says so: use fewer
  workers or ask for a quota increase (Service Quotas > EC2 > Running On-Demand Standard instances).
- **Who can launch:** the console user in CloudShell, or an IAM user that additionally has
  `ec2:CreateSecurityGroup`, `ec2:AuthorizeSecurityGroupIngress`, `ec2:CreateTags` and
  `ssm:GetParameter` (for the Ubuntu AMI id).
- The driver runs on the master, which is billed but does not run executors. S runs on the driver.
- Repeat 0 includes Python worker start-up and S3 metadata; compare warm medians.
- The nodes installed the archived `configs/archive/environments/requirements-spark.txt` on Python 3.12; the detector itself is not retrained,
  so the scikit-learn version question of the main AWS pipeline does not arise here.
- Before 2026-11-26 memory was reported only as the highest value over the executors of an application;
  runs since then also record it per executor (node).
- D3 builds its DataFrame from Python records row by row, so its time is dominated by Python-to-JVM
  conversion rather than Spark SQL's aggregation; a vectorised variant (`mapInArrow`) would isolate the
  aggregation. Treat the current D3 as "row-wise DataFrame".
- Not done yet: distributed inference with a pinned model, PSI on the replay plan's own batches (to compare
  with the replay event streams), the inverted index and Mantis, EMR (likely unavailable on the Free plan).

## Pipeline B1d on a multi-host gang: shard input (2026-11-30)

**Failure fixed.** `final-spark-202611300428` failed both P2-minimal cells (`B1d-78bfac0be94c` 1+3, `B1d-a1fd0fa9e76c`
1+1). The cell's `prepare` phase writes the PSI store to the primary's local disk, and `SparkEngine` broadcast that
local path, so every remote executor raised `FileNotFoundError … psi_prepared/<key>/000000.parquet`. There is no
shared filesystem across EC2 nodes. Local-mode B1d (one host) was unaffected.

**Implemented** (`pipeline/kernel/aggregation.py`: `executor_store`, `stage_store_to_s3`):
- **Staging.** With `spark.topology: standalone`, the primary stages the prepared store to the run store before the
  first batch:
  - Target: `s3://cse542-g15/results/pipeline_runner/<run id>/distributed-inputs/<job>/<attempt>/<key>/`.
  - Files: the worker files plus the manifest. Each is checked against the manifest SHA-256 and written create-only
    with an S3-verified `x-amz-checksum-sha256`.
- **Reads.** The engine broadcasts the `s3://` URI, and executors read their row group through `psi_dev.count_shard`'s
  existing S3 branch (`psi_spark._fs_and_path`, pyarrow `S3FileSystem`). `count_shard` still verifies each shard's row
  digest.
- **Scope.** Local topology is unchanged. Cell configurations are unchanged.
- **Scheduler.** It passes `CSE542_RUNNER_STORE` and `AWS_REGION` / `AWS_DEFAULT_REGION` into the job environment
  (`scheduler/worker.py`), and the engine sets them as `spark.executorEnv` for pyarrow.
- **Recorded in `run.json`** (`online` describe → `store_input`):
  - `staging`: URI, files, bytes, seconds, PUT requests, `put_cost_usd_estimate`.
  - `reads`: tasks, bytes read, read seconds, tasks per executor host.
  - `get_requests_estimate` / `get_cost_usd_estimate`.
- **Methodology** (as the cold S3 runs above):
  - Staging is offline: before the first batch, counted in engine start-up.
  - S3 reads happen inside each batch's `map_wall` and latency.
  - Same-region transfer is free; request costs use the S3 Standard us-east-2 prices in `S3_*_USD_PER_1000`.

**Verified before relaunch:**
- **Regression test:** `tests/test_spark_multihost_input.py`. A simulated remote executor without the primary's disk
  gets identical counts through the S3 path, and the old local broadcast fails there. It also covers create-only
  retries, the corrupt-file refusal and fail-closed without a run store.
- **Real-S3 transport check:** all shards were read back through pyarrow S3 with identical counts, under the
  `_preflight/` prefix.
- **End-to-end run** of the exact cell on a local standalone master and worker through the S3 path: see the
  execution handoff §6a.
