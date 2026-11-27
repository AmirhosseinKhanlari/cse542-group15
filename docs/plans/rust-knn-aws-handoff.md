# Handoff: future AWS evaluation of native Rust kNN

**Status: historical design.** See the [implemented native worker and
coordinator handoff](../developer/rust-distributed.md) for current commands.
At `753f385`, all four kNN arms ran locally;
there was no Rust AWS job, networked retrieval service, persistent
multiprocess coordinator, or bitmap wire benchmark. Do not provision,
publish, deploy or modify the classifier/detector based on this document.
The AWS owner must approve the code, input transfer, instance choice, budget,
transport, retention and termination before a later agent acts.

The [native evaluation](../developer/rust-bitmap-knn-evaluation.md) is the
source for the exact contract and measured Mac results. Its q/s and RSS are
not EC2 predictions, nor evidence of detection quality or useful
retraining. The [existing AWS pipeline](../developer/aws.md) supplies
versioned code bundles, manifest-verified S3 inputs, job wrappers, result
uploads, host/cost records and shutdown conventions. The current checkout's
[`scripts/aws_retrieval_bench.sh`](../../scripts/aws_retrieval_bench.sh)
orchestrates Python **score-only** retrieval and cgroup budgets; it does not
run this Rust kNN experiment. Do not point the stock wrapper at a Rust binary
and assume integration exists.

The separate cloud report on `origin/aws-spark` at `be6f8e6`,
`docs/developer/aws-retrieval.md`, records a completed single-EC2 Python
retrieval study, including bounded brute force and Linux cgroup budgets; the
same branch's `docs/developer/aws-spark.md` records separate Spark PSI work.
This checkout's older AWS retrieval guide says the transferred workload was
blocked; that status predates the later branch's results. Neither report
deployed this Rust kNN implementation. Resolve branch differences with the
AWS owner rather than overwriting either report or presenting prior Python or
PSI numbers as Rust results.

## Inputs, build and correctness gate

1. Freeze a committed source bundle containing the selected Rust commit,
   `Cargo.lock`, Python benchmark helpers, tests and documentation; record
   commit, source-bundle digest, Rust/Cargo/LLVM versions, release flags,
   target architecture, CPU features and binary digest. `rust/flow_index` is
   dependency-free; install a compatible toolchain through the owner's
   approved process. Build on the target or use an explicitly matched target;
   `target-cpu=native` binaries are not assumed portable. Benchmark all arms
   under the same flags, and preserve the portable build as a control.
2. Transfer only the approved, physically development-only workload
   (`workload.npz`, `workload.json`, `verified.json`) through the existing
   private S3/instance-role mechanism, with a new immutable input manifest.
   Verify workload SHA-256
   `2f85c844d26aded451ca139aa51d6386b63e4114f04bb9e19012cf19d7b7b0fc`
   and certificate SHA-256
   `b028b41cac74757b758209392d71f3ff3886b532678e6aab224b8afe10f7c426`.
   Do not regenerate it from raw data or enable `CSE542_ALLOW_FINAL_TEST`.
   The 30k reference has 29,992 distinct source IDs; preserve duplicate
   positions and their labels. Synthetic replication must be named and must
   not be represented as additional independent traffic.
3. Use `experiments.rust_native_stage` to stage the same 4k/16k/30k prefixes,
   query appearances, bin schema and labels, with the independent unpacked
   Python vote oracle. Its score certificate checks **maximum scores**, not
   kNN votes; kNN correctness requires the separate staged vote oracle.
   Preserve the class vocabulary and feature order. Keep labels, package
   identifiers and evaluation metadata out of query feature vectors.
4. Run the Cargo debug/release tests, relevant Python parity tests and drift
   detector tests; export `bitmap_knn_oracle` fixtures from `09d1243` and
   verify cells and votes. Check output dtype, shape and every value against
   the staged oracle for every arm, configuration and query before retaining
   timing results. Keep the existing host reserve/admission guard (4.50 GiB
   for this harness), including before staging and each trial. No reserve
   override, weakened guard or silent skip.

## Single-instance native pilot — proposed, not implemented

After approval, add a **separate** job or wrapper following the AWS contract
in `docs/developer/aws.md`; preserve the existing score-only job and output
formats. The local commands in the native evaluation guide are already
available as a starting point, but a production AWS wrapper, S3 transfer,
process control and artifact publication need implementation and tests.

* Stage on the instance, then run one fresh process per arm/cell with the
  same sizes, query prefix/order, k, radius, grid, one compute thread and
  output verification. Start with 4k and 30k as a pilot; include 16k for the
  full comparison. Use at least three rotated repeats, warmup, and report
  raw trial timings, medians and variation. Keep maximum-score comparisons
  in a different suite from full kNN voting.
* Record cold input transfer and construction separately from warmed
  query throughput, actual single-query p50/p95/p99 and batch timings.
  Report sample count and clock/overhead. Store all four arms rather than
  selecting a winner from the Mac result. Capture every completed, failed,
  rejected and over-budget trial in uniquely named result directories.
* For memory, run external RSS sampling separately from headline timing and
  retain timestamped samples, mean/median/p95 and sampled maxima by phase.
  Use Linux `/proc/self/clear_refs` and `VmHWM` only after implementing and
  verifying explicit phase resets; also retain a separate lifetime-HWM run.
  Sampled maxima, kernel high-water marks, live allocated bytes, logical
  layout bytes and cgroup usage are different quantities. Read back
  `memory.max` and `memory.swap.max`, set swap to zero for fixed-budget
  trials and record `memory.peak`, events and OOM/exit status. A sampling
  watchdog is not hard enforcement. The current profiler supplies sampled
  RSS and lifetime HWM, **not** Linux phase-reset HWM or allocation traces.
  Quantify sampler/counting-allocator overhead using matched runs.
* Retain a self-describing manifest, exact stage and output hashes, workload
  provenance, configuration, host/core count and affinity, toolchain and
  binary hashes, raw timing and RSS traces, cgroup limits/peaks, failures,
  correctness summaries and cost. Store output under a new S3 result prefix;
  never overwrite the original data or results. Use the owner's scoped
  instance role, incremental upload and time-limited shutdown procedures;
  report instance-hours and cost, including the coordinator when applicable.

## Future distributed interface and acceptance criteria

Implement and validate local physical-shard workers **before** any multi-host
pilot. The current packed 4-shard benchmark is an in-process serialization
simulator, not a distributed measurement. The bitmap API can construct an
index over a physical shard and emit a local `Histogram`, but bitmap
serialization is not wired into `native_bench` and has not been benchmarked.

An eventual persistent worker should load only its own disjoint reference
rows and row-aligned labels, build the selected index once, signal readiness
and accept ordered query blocks. A coordinator must fan out each block and
sum **per-class, per-distance counts** before computing global k/radius
votes. Preserve every boundary tie. Color IDs can differ between shards and
must not be treated as global labels. Packed partition must instead merge
its retained candidate/boundary-overflow summary correctly. The existing
`knn_wire::Frame` provides local `HST1` and `TOP1` payloads, but is not a
complete network protocol: bitmap `Histogram` uses `u64` counts whereas
`Frame::pack_hist` accepts `u32` cells. Define and check safe conversion or a
versioned wider codec; do not silently narrow counts.

The network envelope must identify the run/index epoch, input/bin/class-map
digests, query-block ID and order, query digest, shard ID and population,
schema/version, requested max radius and K, and payload length. Require a
complete disjoint shard manifest, checked arithmetic and bounds; reject
stale, malformed, conflicting, missing or duplicate results, or deduplicate
identical retries exactly once. An empty shard produces a valid empty
summary; a missing shard is an error. Set bounded concurrency, maximum frame
size, timeout and backpressure. Decide with the AWS owner whether to reuse
the existing Spark infrastructure or another transport; there is no current
Rust binding to Spark or AWS.

Before timing, compare physical-shard local cells and merged votes to the
independent Python oracle and centralized Rust at 1/2/4/8 shards, uneven and
empty shards, missing query features, unseen bins, cutoff ties and multiple
configuration grids; test retries and reduction order. Include a literal
tie-inclusive candidate-shipping comparator as well as the existing
compressed `TOP1`. For a later approved cloud pilot, distinguish one
remote worker's transport overhead from strong scaling across multiple hosts;
measure request and response bytes, framing and actual network counters,
worker/coordinator RSS and synchronized aggregate usage, cold staging,
end-to-end latency, throughput, reduction time and cost. A lower serialized
byte count alone does not establish a faster or cheaper distributed system.
