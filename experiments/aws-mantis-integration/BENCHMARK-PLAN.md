# Two independent hosts first; physical scaling second

## The comparisons

| Machine / arm | Work performed | How to interpret it |
| --- | --- | --- |
| A: C (`bitmap`) | Production AWS plain `BitmapKnnIndex`, full histogram through radius | Historical deployment baseline. Same user-visible retrieval request and exact answer; deliberately computes extra cells |
| A: Ck | Same index, k-aware extraction | Matched-operation baseline: compare primarily **Ck vs Mt** to isolate the backend change |
| B: Mt (`mantis-bitmap`) | Plain/Tokens, heap, k-aware extraction | Same distance levels required, tie policy, class masks, HST1 codec and coordinator as Ck. Mt's batched inner loop, file layout, loading and padding are part of the treatment |

Use one coordinator and **one loopback worker on each machine**; A and B do not shard a single request between
them. This measures end-to-end service costs without giving one arm a remote link. Run d1 `(1,F)` and top-10
`(10,F)` separately, never a joint grid in the timed runs. `F` is the selected feature count. Both arms request
cells and votes. Compare cells only through the global cutoff against an independent oracle; at W=1 Ck and Mt
also have identical complete exported tensors. No scores require query labels. Direct mode is a correctness
control, not the comparator for a TCP arm. Mmap is a separately labelled sensitivity run.

## Dataset and historical reference

Start with the 447K fold-0 `prepared.npz` used in the completed familiarity study; freeze FS-B and FS-A
separately, using the stored `A_columns`. Take the first 1,024 E queries in their stored order (the short
verification run uses 64); one neutral historical class. No rebinning, refitting, sorting, resampling or
replication. Do not transfer APP/category, holdout status or query outcomes. Package preparation hashes the
source archive/metadata, stages the exact arrays, and computes independent full distance histograms outside
the timed path. The Rust manifest pins source and staged files; pin `package.json` **before transfer**.

The completed local study at ~447K–554K history reported within-length d1 AUROC ~0.831–0.833, FS-B
~835–1,218 q/s, FS-A ~4,292–5,273 q/s, indexes ~27.5–35.6 MB, zero oracle mismatches. Mean top-10 ranked
less well than d1; the gain in familiarity discrimination plateaued beyond ~447K. These are reference ranges,
not AWS thresholds. In particular the local d1 path used `app_max_batched`; this service obtains the same
distance from k-stop histograms, with framing, reduction and per-batch coordination. The host pair does not
estimate AUROC from its query prefix. Recompute that statistic offline only with all folds, the original
length strata, labels and evaluator. A 30K AWS certificate or repetitions of it are not real 447K history.

## Measurement and acceptance

Match instance type, AMI, architecture/CPU flags, effective CPU set, AZ, gp3 size/IOPS/throughput,
filesystem, OS/kernel, swap, power/load conditions, binary digest, optimization flags, package digest and
query order. Build once. Leave clocks/cache policy alone on both hosts. Use otherwise idle dedicated hosts,
one unreported warm-up per cell, three measured fresh-process repetitions. Do not compare mixed build flags,
different storage tiers, FS-A with FS-B, or batch 1 with batch 200. Log failures and rerun the **pair** in a
fresh directory if conditions change; consider a separately labelled host crossover before attributing small
differences to software. Report medians and min–max across reps, not just the fastest run.

| Measure | Record and units |
| --- | --- |
| Q/s | `queries / end_to_end_s`, from first batch preparation to last vote placement; excludes startup, shutdown, verification and file publication |
| P50/P95/P99 | `batch_ns` wall times. Batch **1** measures per-query latency, closed loop. Batch 200 percentiles are batch latency including the tail batch, never single-query tails |
| Peak RSS and CPU | GNU time per process (`worker.usage`, `coordinator.usage`): kernel maximum RSS KiB, user/system seconds and average %CPU over process lifetime, including startup/wait. Do not add maxima as simultaneous RSS; short epochs have low CPU-time resolution |
| Index and construction | `worker.0.index_bytes`: logical resident index buffers for C/Ck versus serialized index length for Mt, not disk bytes for C. `worker.0.build_ns` covers construction (including file build/open for Mt), excludes preceding shard verification/ordinary matrix decode. `worker_start_to_port_s` includes both. Compare both times and RSS |
| Communication | `request_bytes`, `response_bytes` = application QUERY/SUMMARY traffic, including framing, summed across links; loopback initially. Not NIC throughput, handshake/TCP overhead or S3 traffic |
| Exactness | No admitted epoch until votes, d1/ties and every distance count through kth boundary match the oracle for every query. `compare.py` checks pair identity/outputs. Keep timings, hashes, environment and failures |

## Separate, approval-gated strong scaling

Only after the two-host A/B succeeds, run **a dedicated coordinator plus W=1, 2, 4 physical Mt worker hosts**.
The new remote-W=1 anchor is required; the A/B loopback is not a network scaling denominator. Freeze the same
source with `freeze.py --workers W`, same seed/query prefix. Require identical source/query and oracle digests
across layouts (manifest hashes necessarily differ). Follow the [private-host assignment procedure](IMPLEMENTATION-PLAN.md#later-scaling);
keep total N, worker type, processor flags, batch, k, Mt mode and clients fixed. Use the same repetitions.
Compare only the exact prefix; above-cutoff merged cells can legitimately vary with W.

For each W report `S_W=QPS_W/QPS_remote1`, `efficiency=S_W/W`, aggregate bytes/query,
coordinator CPU/RSS, serialize/decode/reduce ns/query and `reduce_ns/end_to_end_ns`. Report compute per
shard and its maximum; link waits and concurrent worker times overlap, so do not subtract their sum from
elapsed time. Smaller shards can increase padding (64,512-row Mt chunks). This is a separate experiment,
budget and result table, not evidence that four workers scale linearly.
