# Report companion: exact retrieval, indexing and proposed AWS evaluation

This page is a report-writing guide, not a claim that the proposed AWS Rust
experiment has run. Cite the linked detailed evidence and specify dataset,
hardware, workload, metrics and whether inputs are real or synthetic.

Local loopback evidence for 1/2/4 independent Rust workers is now recorded in
the [distributed implementation handoff](rust-distributed.md). Use it for
correctness claims; distributed EC2 latency, scaling and cost remain unmeasured.

For the presentation use the [measured direct/localhost comparison and three
findings](../experiment-results/rust-distributed-local.md). The timing evidence
there supersedes descriptions below of the local TCP study as future work.

## Research motivation and original problem

The broader project investigates drift monitoring and adaptive network
classification under limited resources. An exploratory idea was to compare
current flows with historical flows as a possible evidence signal. The
separate systems question became whether exact retrieval of historical
neighbors and their class votes can be made memory-efficient and distributed.
Efficient retrieval is not itself proof that the evidence improves a classifier
or justifies retraining.

## Previous approaches and negative findings

The initial feature-overlap novelty screen did **not** demonstrate a useful
retraining signal: it alarmed frequently on unfamiliar benign traffic and
showed no consistent response to increasing Selfmite concentration. Small,
correlated development samples and capture/source effects limit inference.
See [the feasibility study](feature-overlap-feasibility.md). This negative
finding must not be recast as demonstrated accuracy improvement.

Earlier retrieval comparisons measured a maximum similarity **score**, not
the later full tie-inclusive kNN vote contract. Brute force, bounded brute
force and CSR/color postings involved different construction and memory
trade-offs. Construction scratch can be bounded while the persistent index
still grows with input; score-only results do not certify kNN votes.

## Evolution from CSR to bitmap indexing and native Rust

Conventional inverted CSR postings map feature/bin tokens to matching row
positions. The Mantis-inspired color approach groups identical postings using
exact refinement; the bounded constructor limits temporary scratch but does
not implement the full Mantis system or MST compression. The native Rust
study then compared one packed reference layout with partition and histogram
aggregation, and two bitmap histogram producers (ordinary and color-grouped).
Bitmap class masks are additional storage. Color IDs are local and repeated
matching tokens still contribute separately. See
[bounded construction](bounded-color-construction.md) and the
[four-arm native evaluation](rust-bitmap-knn-evaluation.md).

## Current system architecture

**Implemented locally:** four single-threaded Rust kNN arms with an exact vote
contract and a packed in-process, serial shard/wire simulator. Bitmap producers
can make local histograms, but a physical distributed Rust service is not yet
implemented. Existing AWS infrastructure supports EC2 jobs and Spark PSI;
the latter is a separate histogram workload, not Spark kNN.

**Proposed:** shuffled, reproducibly materialized physical reference shards;
one long-lived Rust worker/index per shard; a separate coordinator; persistent
bounded TCP messages with `TCP_NODELAY`; application-level network batches
processed in internal 32-query blocks. Existing algorithms remain unchanged.
See the [revised integration plan](aws-rust-integration-revised.md).

## Exact distributed histogram reduction

Each shard emits cells `H[query,class,distance]`. The coordinator sums cells
across disjoint shards, then for each requested `(k,r)` includes complete
distance bins through the first cumulative count reaching k, including every
boundary tie; if fewer rows qualify, all eligible rows vote. One histogram
covering the largest radius can answer multiple configurations. Summing
independently finalized local votes is incorrect. The partition alternative
uses TOP1 retained candidates plus per-class omitted boundary overflow; it
must merge the overflow correctly and is already compressed.

These are the existing local semantics and **proposed** physical reduction;
independent per-shard, global-cell and vote oracles must verify the latter.

## Completed experimental results

* The local Rust campaign reports **108 verified direct runs** across four
  arms, three reference sizes, three configurations and three repeats, each
  checking 2,000 ordered development query appearances against an independent
  Python vote oracle. At 30K, M2 median QPS for A/B/C/D was
  **9,302 / 9,983 / 26,601 / 26,826** at `(k=1,r=5)` and
  **5,499 / 9,109 / 5,421 / 5,433** at `(k=1000,r=57)`. These endpoints
  change both k and radius; they do not isolate either effect. Profiling
  overhead was not calibrated. The 30K reference has 29,992 distinct source
  rows, and appearances are not independent applications.
  [Methods and complete tables](rust-bitmap-knn-evaluation.md).
* The separate Python EC2 **score-only** study reported, at a 256 MiB cap,
  120K original brute-force positions, 240K inverted/color positions and
  at least 960K bounded brute-force positions on synthetic copies. These are
  not native Rust kNN capacity or vote results.
  [AWS retrieval evidence](aws-retrieval.md).
* Spark PSI on the fixed development study reported 52 exact runs against
  sequential results and alarm-trace parity; its performance and task
  semantics cannot predict distributed Rust kNN.
  [Spark evidence](aws-spark.md).

## Proposed AWS experiments

Subject to local correctness, pilot and owner approval: (1) a Linux 30K
single-node anchor; (2) a build-and-serve cgroup capacity frontier using
pilot-calibrated native caps; (3) direct and physical 1/2/4-worker strong
scaling at fixed global population; (4) actual TOP1 versus HST1 traffic and
B/C/D producer comparison; and (5) a predeclared equivalent-service-level
cost comparison. Include startup, tails, failures and coordinator cost.
Use replicated inputs only as explicitly synthetic systems loads; preserve a
real-input anchor. Detailed gates and measures are in the
[revised plan](aws-rust-integration-revised.md).

## Established contributions versus unresolved hypotheses

**Established by cited local studies:** exact four-arm native vote parity for
the tested workload; measured local trade-offs varying by k/radius;
bounded-construction techniques for earlier score indexes; and exact Spark
PSI reductions in the separately documented runs.

**Unresolved:** whether bitmap or color deduplication is better on Linux or
larger diverse references; whether physical distribution improves capacity,
latency, throughput or cost at an equivalent objective; whether retrieval
evidence improves any retraining decision; and whether synthetic scaling
predicts real diverse workloads. Report a negative or mixed result as a result.

## Limitations and threats to validity

Development data has limited applications and correlated captures, ambiguous
flow labels and repeated query appearances. Historical labels are reference
metadata, not model features; query/evaluation labels must not leak into
distance or parameter selection. Results do not establish generalization or
causal retraining benefit. Synthetic copies alter tie multiplicity, posting
deduplication and cache/locality behavior. A cgroup cap includes charged file
cache and is not identical to process RSS or index bytes. M2 and prior
score-only EC2 measurements cannot be relabeled as distributed AWS Rust
results. Small sample tails, instrumentation overhead and virtualized hardware
are additional threats.

## Evidence and reproducibility

* [Four-arm architecture, oracle, detailed results and commands](rust-bitmap-knn-evaluation.md).
* [Python score retrieval, cgroup runs and recorded EC2 summary](aws-retrieval.md).
* [Spark PSI methods and results](aws-spark.md).
* [Earlier score-index construction and tests](bounded-color-construction.md).
* [Negative novelty feasibility study and reproducibility](feature-overlap-feasibility.md).
* [Revised proposed integration and gates](aws-rust-integration-revised.md);
  [Astra's original historical plan](aws-rust-integration-plan.md).

Some raw result directories and input data are Git-ignored or access-controlled;
linked guides identify locations, hashes and environments. Verify availability
and permissions before reproducing, use unique output paths, and do not enable
reserved final-test access or regenerate missing inputs from shared raw data.
