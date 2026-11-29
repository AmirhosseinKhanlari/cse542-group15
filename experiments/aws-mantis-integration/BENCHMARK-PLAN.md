# Single-instance backend comparison

## The comparisons

| Machine / arm | Work performed | How to interpret it |
| --- | --- | --- |
| C (`bitmap`) | Production AWS plain `BitmapKnnIndex`, full histogram through radius | Historical deployment baseline. Same user-visible retrieval request and exact answer; deliberately computes extra cells |
| Ck | Same index, k-aware extraction | Matched-operation baseline: compare primarily **Ck vs Mt** to isolate the backend change |
| Mt (`mantis-bitmap`) | Plain/Tokens, heap, k-aware extraction | Same distance levels required, tie policy, class masks, HST1 codec and coordinator as Ck. Mt's batched inner loop, file layout, loading and padding are part of the treatment |

Run fresh coordinator/worker pairs sequentially on a single native AMD64 host. This measures end-to-end service costs without giving one arm a remote link. Run d1 `(1,F)` and top-10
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
distance from k-stop histograms, with framing, reduction and per-batch coordination. The benchmark does not
estimate AUROC from its query prefix. Recompute that statistic offline only with all folds, the original
length strata, labels and evaluator. A 30K AWS certificate or repetitions of it are not real 447K history.

## Measurement and acceptance

Use the same CPU pins (worker 1/coordinator 0), 2 GiB benchmark-service memory cap with swap disabled, Linux build, input hashes, query order and loopback protocol for every arm. One warm-up rotation precedes three measured rotations per full cell; every backend occupies every position once. OS page caches are shared, not flushed. Report medians and ranges per feature set, k and batch. The smoke profile has one measured rotation only and cannot rank backends.

| Measure | Record and units |
| --- | --- |
| Q/s | `queries / end_to_end_s`, from first batch preparation to last vote placement; excludes startup, shutdown, verification and file publication |
| P50/P95/P99 | `batch_ns` wall times. Batch **1** measures per-query latency, closed loop. Batch 200 percentiles are batch latency including the tail batch, never single-query tails |
| Peak RSS and CPU | GNU time per process (`worker.usage`, `coordinator.usage`): kernel maximum RSS KiB, user/system seconds and average %CPU over process lifetime, including startup/wait. Do not add maxima as simultaneous RSS; short epochs have low CPU-time resolution |
| Index and construction | `worker.0.index_bytes`: logical resident index buffers for C/Ck versus serialized index length for Mt, not disk bytes for C. `worker.0.build_ns` covers construction (including file build/open for Mt), excludes preceding shard verification/ordinary matrix decode. `worker_start_to_port_s` includes both. Compare both times and RSS |
| Communication | `request_bytes`, `response_bytes` = application QUERY/SUMMARY traffic, including framing, summed across links; loopback initially. Not NIC throughput, handshake/TCP overhead or S3 traffic |
| Exactness | No admitted epoch until votes, d1/ties and every distance count through kth boundary match the oracle for every query. `compare.py` checks pair identity/outputs. Keep timings, hashes, environment and failures |

Worker-ready RSS measures the resident service after construction and before queries. `index_open_ns` times Mt's file open only (not applicable for C/Ck); that time is subtracted from construction. The service cgroup peak includes benchmark Python, children and charged page cache, not bootstrap. A single `m7i-flex` host does not control for long-term burst/thermal variance. When comparing small differences, inspect per-rep raw measurements and order. Multi-worker orchestration and classification integration remain separate.
