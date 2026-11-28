# LSH feasibility for flow-novelty retrieval

Can we examine fewer historical flows **and** return a sufficiently accurate novelty score faster than optimized exact Rust search? The certified development workload has 30,000 reference rows, but only 15,480 distinct binned vectors. An exact full-vector lookup can already resolve more than half of the query appearances. The relevant comparison is the cost and accuracy of searching the rest.

**Status: Rust LSH implementation is deferred pending the diagnostic gate.** No Rust LSH speedup, scale crossover, or deployment decision is established. These documents record the engineering handoff and the concerns raised in Gemini's review; they do not change the retrieval pipeline.

| Read | Use it to |
|---|---|
| [Diagnostic plan](diagnostic-plan.md) | Reproduce the certified workload, audit leakage, measure exact baselines and decide whether to authorize a pilot. |
| [Design review](design-review.md) | Check the hash family against the metric and interpret the exploratory Python results. |
| [Conditional Rust pilot](conditional-lsh-pilot.md) | Build and verify a small uniform-sampling index **only after approval**. |
| [Independent review checklist](claude-review-checklist.md) | Audit the evidence and identify what is still needed for a decision. |

## What the current system returns

One row is one flow. The [57-feature allowlist](../../pipeline/partitioning.py) defines the input order. [PSI preprocessing](../../drift_detection/drift_psi.py) uses training-reference bin edges to assign a categorical bin to each finite value. For a query $q$ and historical row $x$, let $V(q,x)$ count jointly nonmissing features and $M(q,x)$ count equal bins on those features. Every feature has equal weight. The [Python score contract](../../pipeline/flow_retrieval.py) is

$$
S(q)=\max_{x\in R:\,V(q,x)>0}\frac{M(q,x)}{V(q,x)}.
$$

`-1` is missing. A nonnegative out-of-vocabulary (OOV) query bin is valid but cannot match. If no pair is comparable, including an empty reference, the score is `NaN`. Only for complete 57-feature inputs is the score the maximum match count divided by 57.

The [Rust exhaustive scorer](../../rust/flow_index/src/brute.rs) implements that contract. The novelty experiment uses $1-S(q)$ and then averages flow novelty within each window. The separate [kNN API](../../rust/flow_index/src/knn.rs) aggregates class votes within a radius, including all neighbors tied at the qualifying boundary. It does not return the novelty score. Neither API requires choosing a single arbitrary row among tied best scores.

## Evidence boundary

- **Verified on certified development data:** 8,538 of 16,000 appearances have an identical historical vector; only 2,338 of 7,470 distinct query vectors do. The [diagnostic plan](diagnostic-plan.md) records provenance, per-class counts and nearest-score strata.
- **Preliminary:** a local Rust exact diagnostic has smoke timings; an earlier Python probe measured candidate coverage on 500 appearances. Neither is an exact-versus-LSH Rust benchmark. The uncommitted `rust/exact_diagnostic/` and local `results/lsh_feasibility_diagnostic_20261127_a1/` are not prerequisites for reading these documents.
- **Unresolved:** realized cross-side source/capture/package overlap, session independence, performance on genuine larger references, the operational accuracy/latency targets and queries per index refresh.

This is a standalone retrieval experiment. Bitmap indexing, color-class deduplication, Mantis compression, MST compression and XOR-delta bitmap reconstruction are deferred. Exact deduplication of entire flow vectors is an allowed baseline; it groups identical inputs, not identical postings. Do not change PSI, MapReduce, or the production pipeline as part of the gate.
