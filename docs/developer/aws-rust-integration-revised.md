# Revised native Rust AWS integration and evaluation plan

**Status: architecture and evaluation plan; the [native TCP implementation and
local verification](rust-distributed.md) now cover the local integration gate.
The [localhost performance study](../experiment-results/rust-distributed-local.md)
compares physical 1/2/4-process partitions and direct controls at fixed N.
The Linux pilot and AWS evaluation have not run.**
This is the current proposed execution plan, revised after Gemini's independent
review. It supersedes conflicting execution choices in
[Astra's complete original plan](aws-rust-integration-plan.md), which remains
unchanged as the historical record and source of further operational detail.
The [report companion](rust-retrieval-report-guide.md) distinguishes completed
evidence from hypotheses.

## Objective, scope and decision changes

Measure the cost of producing the **same exact votes** at the same workload and
service target, including cases where distribution, bitmap indexing, or
Mantis-inspired deduplication are slower, larger, or more expensive. Reuse
the existing EC2/S3 infrastructure and keep Spark PSI independent. Do not
change the four existing Rust retrieval algorithms: A packed partition, B
packed histogram, C ordinary bitmap histogram, D color bitmap histogram.
Integration may expose existing local summaries and add adapters, bounded
buffers, staging, transport, and measurement; it must not silently alter their
selection, indexing, distance or tie algorithms.

Changes from the historical plan: shuffle **physical positions** deterministically
before partitioning; separate network batches from internal compute blocks;
use a smaller fail-fast protocol without retry caches or per-batch digests;
choose native memory caps after inspecting input representation and a Linux
pilot; and reduce detailed profiling to representative cells. These decisions
take precedence over historical contiguous-unshuffled partitions, per-block
network exchanges, and the proposed full profiling/cap matrix. The historical
plan's correctness, resource safety, provenance and teardown gates still apply.

## 1. Freeze inputs and physical partitions

Use the existing approved private development retrieval workload and the
existing staging/oracle tools, not raw shared flows or the reserved final test.
Check the workload, metadata and verification file hashes, feature order, bin
counts, label vocabulary and permitted use. For each requested base size use
the existing per-size 90/10 reference construction, not a naive prefix of the
concatenated 30K reference. Queries are the ordered archived appearances;
evaluation labels, source IDs and other metadata are not distance features.
Store source and toolchain commits, file hashes, query order, configuration
order, seeds, and reproducible staging commands in an immutable manifest.
If inputs are unavailable or hashes do not match, stop; do not recreate them
from the shared raw dataset.

For each frozen population N and worker count W, generate a permutation of
global **position IDs** with a recorded algorithm, implementation version,
seed and permutation hash. Split that permutation into balanced ranges using
`floor(i*N/W)..floor((i+1)*N/W)` and physically write each worker's selected
rows **and aligned labels** in that order. The worker receives only its shard,
not a shared full-reference index. Retain the original position ID mapping
outside the feature matrix. Validate exactly-once coverage of `[0,N)`, no gaps
or duplicates, shard row counts, feature/label file hashes, schema and shared
global class width, including empty and single-class shards. Record per-shard
class, token and color statistics. Repeatable shuffling mitigates class-ordered
imbalance; it does not guarantee balanced work or eliminate all bias. Apply
the same frozen permutation and split to every arm for a given N/W.

For synthetic scale, define position `j = copy*30000 + base_position`, copying
the feature row and its label together before shuffling. Materialize in bounded
streaming chunks, without oversized `np.tile`. Clearly label copy factor,
source, position mapping and per-shard multiplicities. Replicas are distinct
positions but not independent observations: replication changes boundary-tie
multiplicity and can affect posting-list equality, color deduplication and
locality. Measured replicated capacity or speed is not evidence for a larger,
more diverse real population. The 30K unreplicated workload is the real-input
anchor; do not conflate it with synthetic load.

## 2. Worker, coordinator and protocol

One persistent Rust worker process builds one index for one physical shard;
one coordinator holds the manifest and queries, not the reference index.
Reuse the current packed/bitmap implementations, `TopK`, `Histogram` and
`knn_wire` codecs. Build once per worker/epoch, validate local inputs and
schema, release decoded build inputs and widened labels when no longer needed,
and report readiness, process identity, population, layout and build metrics.
Identical semantics and global class width apply even to locally absent classes.
A direct control uses the same loader, lifetimes, thread count and votes without
sockets. No prebuilt-index advantage for one arm.

Coordinator and workers establish one persistent private TCP connection per
worker with `TCP_NODELAY` enabled at both ends. At startup validate a versioned
run/epoch manifest: expected shard ID, population/range or position-map hash,
input/schema/bin/class-map hashes, layout and frame/size limits. Workers verify
their local files before READY. Require exactly the declared membership,
including explicitly empty shards; duplicate IDs or missing READY fail the run.
S3 is staging/checkpoint storage, not a hot-path data source.

Use a small versioned, length-prefixed envelope with message kind, run/epoch,
shard, application batch ID, item count, summary format and bounded payload
length. QUERY carries the ordered batch and requested configurations; SUMMARY
contains ordered TOP1 or HST1 frames. ERROR and SHUTDOWN are explicit. Validate
message lengths, dimensions, format, IDs, ordering, and population before
allocation or merge; enforce negotiated maximum batch, frame and decoded bytes,
read/write deadlines, bounded buffers and backpressure. HST1 is limited to
`u32` local rows: check each query's shape and sum against shard population
before converting u64 cells to u32, and check all arithmetic and total global
population against `i64::MAX`. Check decoded vector lengths before checked
`Histogram::add`; never rely on a truncating zip. Validate TOP1 bounds and
boundary overflow. All-negative-radius configurations produce zero votes
after membership checks without casting negative radii to unsigned.

**Network batch is not a compute block.** Fan out one application batch
concurrently to all workers, with one batch in flight initially. Each worker
processes the batch internally in bounded blocks of at most 32 queries, then
streams or sends ordered bounded summary chunks as needed. The coordinator
collects concurrently until every worker has completed the batch and reduces
in query order. It must not issue a new network request and wait for a round
trip per internal block. Chunking is for bounded memory/backpressure, not
sequential request/response barriers. Measure actual application bytes in
both directions, including framing and all chunks, without double-counting.

Fail fast on invalid, incomplete, duplicate, stale, wrong-epoch or conflicting
responses, timeouts and disconnects; discard the entire incomplete batch
and do not publish partial votes. There are no automatic retries or retry
caches in the initial implementation. Restart with a freshly validated epoch
after failure. Startup file/manifest hashes provide provenance; defer repeated
hot-path payload digests unless a concrete correctness need is demonstrated.
Use an isolated private network and document that this simple protocol is not
a public authenticated service.

## 3. Summary and correctness contract

For each valid query, distance is the count of mismatched valid feature bins;
`-1` query values are ignored, unseen valid bins mismatch, and no valid
features yields zero votes. A reference position is distinct even if its
values or source identity repeat. For each `(k,r)`, count all rows through the
first eligible cumulative distance bin reaching k, **including all ties**;
if fewer than k qualify, count all eligible rows. Clamp upper radius to feature
width; negative radii give zero. Output signed 64-bit
`[configuration, query, class]` in original order.

* **A/TOP1:** expose the existing finalized local partition summary, pack with
  `Frame::pack_top`, validate and merge using existing `TopK`. Its per-class
  omitted boundary overflow must be retained exactly while that boundary
  survives; do not call TOP1 literal or naive candidate shipping.
* **B/C/D/HST1:** adapt local materialized cells to the same class-major wire
  encoding. For each query sum disjoint shard cells `(class,distance)` with
  checked arithmetic and extract every requested `(k,r)` once from the
  global histogram. Never add local final kNN votes. One maximum-radius
  histogram can answer the covered configuration grid.
* A literal candidate-streaming control is optional only after the primary
  TOP1/HST1 comparison works; if added, include every boundary occurrence and
  bounded chunks, not an expanded in-memory tie set. Do not block the primary
  study on it.

Independent Python direct feature comparisons generate per-shard and global
class-distance cells and recompute cutoffs for each configuration. For
replicas use base cells times complete-copy multiplicity plus independently
counted partial positions; validate this shortcut against expanded-row brute
force on small seeded fixtures. Never multiply old votes by the copy factor:
replication changes the kth cutoff. Hash oracle inputs and outputs outside
timing. Compare local decoded HST1 cells, global merged cells and all ordered
votes to the oracle; compare B/C/D HST1 inner bytes for identical cells, and
TOP1 votes rather than tied-record ordering.

Before cloud work, run independent loopback worker processes for 1/2/4 and
tiny 8-shard cases, plus existing direct and simulated interfaces. Cover seeded
uneven and empty shards, physical shuffles, missing local classes, repeated
positions, missing/unseen features, 0/1/63/64/65/129/1025 rows, partial and
zero-query batches, all-equal ties and globally displaced local boundaries
over real sockets, k above eligible count, negative/zero/full radii, multi-grid,
dense/sparse encodings and count-width boundaries. Inject malformed length,
wrong identity, missing/duplicate/out-of-order completion, disconnect and
timeout. Confirm one build and stable PID per epoch, no partial outputs, and
first-difference diagnostics. Run debug and release Rust tests, Python unit
discovery and the teammate PSI test as listed in the historical plan. Any
oracle discrepancy blocks further experiments.

## 4. Linux pilot, memory and reduced profiling

Before choosing caps, inspect and record actual staged `.npy` dtypes, shape,
endianness, file sizes, conversion copies and label widths for each arm.
Measure load/decode, build, input release, ready and serving under the same
worker PID and lifetime policy. A pilot establishes usable native caps and
population brackets; Python's 256/512/1024/2048 MiB budgets are context, not
prescribed native settings. Choose and preregister a small common set of at
least two feasible caps and a tighter boundary where useful, subject to host
reserve, disk and owner approval. Explicitly record measured pilot inputs and
selection before frontier trials; a cap may admit one arm but not another.

Every capacity trial uses a fresh worker and cgroup v2 for **load, decode,
build and sustained serving**, `MemoryMax=B`, `MemorySwapMax=0`, with exact
readback at the worker and effective ancestors. Account for charged input
file page cache as well as anonymous memory, and declare pre-staging and
warm/cold cache policy. A supervisor outside the cgroup captures limits,
`memory.current`, peak, `memory.stat` anon/file, event deltas, phase, exit
status and stderr, including after a kill. Missing swap readback or counters
is not zero; SIGKILL alone is not proof of OOM. Maintain the existing 4.50 GiB
host admission floor and sufficient reserve, reject unsafe cells, and report
admission, OOM, timeout and other failures separately.

Keep detailed profiling representative rather than a Cartesian matrix:

1. At unreplicated 30K, collect phase-specific Linux RSS HWM for A–D on the
   joint grid in dedicated processes; validate `/proc/self/clear_refs=5`
   with touched-and-unmapped test memory, report phase-entry RSS, reset HWM,
   and a separate matched no-reset lifetime HWM. If unavailable, say so.
2. For each arm capture one representative time-stamped external RSS trace
   covering load, build, idle, warmup, sustained query and post-query idle;
   record sample interval/gaps and duration-weighted summaries. Short phases
   may lack meaningful sampled percentiles; use kernel HWM for phase peaks.
3. Run a separate `profile-alloc` build for the same grid and one admitted
   larger synthetic point per arm, if affordable. Distinguish requested live
   allocation from RSS/cgroup memory and identify input, persistent index and
   scratch. Never mix profiled throughput with headline rates.
4. Calibrate measurement overhead on a small matched baseline-versus-full
   profile subset (tight and broad queries, alternating repeats); add isolated
   sampler/allocator/timer ablations only if the observed difference matters.
   Keep profiler-off headline runs and hard caps; do not subtract an invented
   correction.

## 5. Prioritized evaluation and acceptance

Use the same pinned portable Linux binary and release flags across machines;
record AMI, CPU topology, affinity, clocks, toolchain, input and binary hashes.
Pin one compute thread per worker, control numeric library threads and capture
host availability. No Mac/Windows campaign reruns are needed.

1. **Linux single-node anchor:** smoke at 4K, then unreplicated 30K, A–D,
   `{1,128,1000} × {5,57}` and joint grid, 2,000 ordered query appearances,
   three fresh rotated repeats. Warm separately. Record exact output, build
   and ready time, logical bytes, QPS, batch and independently measured
   single-query p50/p95/p99. Measure enough observations for tail claims and
   disclose repetitions, sample size and variation.
2. **Capacity frontier:** at the pilot-selected caps, grow synthetic population
   in whole-copy steps, physically stage and verify all results, and serve a
   fixed grid/batch workload after build. Probe geometrically and confirm
   highest pass and adjacent failure in fresh runs; report phase and reason,
   right-censoring or `≥N` where no failure is observed. Do not infer capacity
   from index bytes or relabel timeouts as OOM.
3. **Physical strong scaling:** choose in advance the largest common feasible
   synthetic N based on the frontier, plus the 30K real-input anchor. Compare
   direct, coordinator + 1, 2 and 4 remote workers at fixed *global* N,
   workload, hardware, cap and batching. All workers build and serve
   concurrently. Record startup, exact votes, end-to-end QPS and real tail
   latencies, per-worker imbalance, coordinator costs and memory. Speedup
   uses remote-1 / remote-W; show direct/remote-1 overhead separately. No
   1-worker baseline means no strong-scaling speedup.
4. **Communication:** measure actual A/TOP1 versus B/HST1 bytes and time
   over persistent TCP at tight and broad settings for 1/2/4 workers, same
   packed computation, batch/block boundaries and inputs. Separate summary
   production, encode/decode, merge and end-to-end, and distinguish concurrent
   critical path from summed worker times. Compare B/C/D under the same HST1
   protocol to isolate producer differences; equal cells imply equal HST1
   bytes. Report real frame/chunk overhead, per-link bytes and skew; compressed
   TOP1 is not literal neighbor shipping.
5. **Equivalent service and cost:** run an independent pilot, freeze workload,
   offered open-loop arrival trace, batching, concurrency and numeric p95/p99
   bounds before comparisons. A practical proposed target is 70% of verified
   two-worker A/TOP1 pilot saturation and 1.10× its corresponding tail
   latencies; record actual values and adjust only before testing alternatives.
   Require exact outputs, zero drops/timeouts, no growing backlog and at least
   99% of offered load with both bounds met in each of three confirmation
   repeats. Include failures, coordinator and all workers, actual elapsed
   instances/volumes and applicable storage/networking. Report actual campaign
   cost and right-sized cost per million verified queries separately; a lower
   cgroup cap on the same instance does not save instance dollars.

Choose optional diagnostics only after these priorities. Report each arm's
measured space/build/query trade-offs; no assumed winner.

## 6. Milestones and operating gates

| Milestone | Deliverable | Gate |
| --- | --- | --- |
| Freeze | Input/schema/toolchain manifests, deterministic permutation and shard coverage | Hashes and exact coverage verified locally |
| Local integration | Existing algorithm adapters, bounded protocol and persistent processes | Existing direct/simulator tests pass; no algorithm changes |
| Local correctness | Independent cells/votes, socket and failure suite | Every configuration exact; no partial batch accepted |
| Linux pilot | Input dtype audit, cgroup/readback and representative profiling calibration | Owner-approved limits, verified measurement and reserve |
| AWS evaluation | Anchor, frontier, 1/2/4 scaling, communication and equal-service cost | Earlier gates pass; explicit run, budget, quota and owner approval |
| Report | Regenerable evidence, negative outcomes and teardown ledger | Another teammate can trace every claim to raw records |

Reuse the existing tagged EC2 launcher, scoped role, private S3 artifacts,
instance metadata, sync and teardown conventions, but add a native bootstrap
without changing Spark behavior. Native workers need verified artifacts on
every host and their own readiness/heartbeat; merely changing the Spark
script is insufficient. Before launch the owner approves exact commit, region,
network, inputs, prices, quota, TTL and spending ceiling. Use unique tags and
result prefixes, per-host checkpoints and independent shutdown timers. Preserve
failures and completed records, verify final uploads, terminate exact tagged
instances and confirm volumes/addresses are not left billable. No provisioning
is authorized by this document. No measured native AWS
performance, adaptive-retraining benefit or service-level savings is implied.
