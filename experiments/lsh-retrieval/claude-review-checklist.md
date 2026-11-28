# Independent Claude review checklist

For each item mark **verified**, **contradicted**, or **unknown**, with a source path, artifact hash or trial record. Code inspection can establish semantics; it cannot establish latency or statistical independence.

## Scope and Git safety

- [ ] Read [AGENTS.md](../../AGENTS.md) and the [documentation index](../../docs/index.md). Check `git branch --show-current`, `git status --short --branch`, `git diff`, and `git diff --cached`. Stop on the wrong branch or conflicting work.
- [ ] Preserve staged `rust/exact_diagnostic/` additions if present. Do not reset, unstage, use `git add -A`, or include them in a documentation commit. Inspect path-limited commits before sharing; verify unrelated staged blobs are unchanged. Use only the authorized remote and experiment branch, never `main`.
- [ ] Use development inputs and new output paths. No reserved captures, AWS work, pipeline edits or large trials without approval. Confirm bitmap/MST and related compression are outside scope.

## Source and mathematics

- [ ] Trace a flow through [`FEATURE_COLUMNS`](../../pipeline/partitioning.py), [`bin_indices`](../../drift_detection/drift_psi.py), the [Python scorer](../../pipeline/flow_retrieval.py) and [Rust packed/unpacked paths](../../rust/flow_index/src/brute.rs). Which coordinates contribute to numerator and denominator with missing or OOV bins? When is $M/57$ valid? What if nothing is comparable?
- [ ] Compare the scorer to the [tie-inclusive kNN contract](../../rust/flow_index/src/knn.rs). Does any claimed kNN result preserve boundary ties and class multiplicities? Do not accept stable top-ten identities as a vote oracle.
- [ ] Inspect the [collision derivation and probe definitions](design-review.md). Are coordinates distinct within tables? Are tables independent for the probability claim? Does anyone apply a uniform formula to weighted draws, or infer query recall from a single pair's collision probability?

## Data provenance and leakage

- [ ] Follow the [loader](../benchmark_flow_retrieval.py), [sampler](../color_class_feasibility.py) and [frozen configuration](../../configs/feature_overlap_feasibility.json). Verify workload and per-size score hashes, 90/10 prefixes, bin matrix order, 80 window hashes and class layout. Compare the [diagnostic counts](diagnostic-plan.md) to recomputed full-vector membership.
- [ ] Reconcile reference duplicates, exact-reference hits and repeated queries separately. Are both weighting schemes shown? Are vectors shared across query classes handled explicitly?
- [ ] Recover realized row IDs and join to development metadata only **after** reproducing binned matrices. Report source/capture/package intersections under the [actual identity rules](../../pipeline/app_groups.py); mark missing session metadata unknown. Is a purported larger population genuine, eligible and disjoint?

## Correctness, benchmarks and decision

- [ ] Verify random and adversarial scalar-oracle fixtures plus whole-archive score hashes. Inspect `rust/exact_diagnostic/src/index.rs` and `src/bin/exact_bench.rs` locally if available: check arm equivalence, repeated lookups, memory estimates, mapping completeness and singleton dispatch. Distinguish committed controls from local drafts.
- [ ] Compare like with like: Rust release flags, thread count, raw/unique units, original-record mappings, shared exact shortcut, API, input validation, warmup and query order. Use the [native harness](../../rust/flow_index/src/bin/native_bench.rs) as the timing reference. Does the CPU execute any claimed hardware-specific kernel?
- [ ] Require fresh rotated processes, accepted exact baseline, multiple index seeds for randomized results, p50/p95/p99 singleton and window latency, throughput, construction, retained bytes and peak memory. Inspect both hit and miss tails; identify unavailable memory measures.
- [ ] For any approved pilot, verify bucket entries before union, unique IDs afterward, actual scores computed, empty results and exact fallbacks. Check underestimation, non-exact best-score recall and false-novelty flips using both denominators. Distinguish measured candidate counts, Python coverage and Rust timings.
- [ ] Compare total cost per refresh with real volume; check units and sign in the break-even formula. Are limits for accuracy, memory and performance owner-approved in advance? Are smoke measurements, cache capacity and projected scale plainly labeled?

## Expected review report

Return (1) branch, commit, working-tree scope and input hashes; (2) contract and provenance findings with reconciled counts; (3) a table of comparable arms, tests and measurements, including failures; (4) novelty-error/threshold and resource findings; and (5) blockers, missing evidence, and the smallest next measurement with cost and required approval. Distinguish a diagnostic finding from authorization for the [conditional pilot](conditional-lsh-pilot.md). Do not fill an absent measurement with a theoretical result.
