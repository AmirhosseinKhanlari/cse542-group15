# Diagnostic gate: what can exact retrieval already do?

The gate produces a baseline and a decision record, not an LSH implementation. Use the [score contract](README.md) throughout. Record whether each result comes from the certified archive, a new measurement, a theoretical bound or an assumption.

## 1. Repository and provenance audit

Start on `experiment/lsh-retrieval`; follow [AGENTS.md](../../AGENTS.md). Record HEAD, staged and unstaged changes, environment and output path. Preserve existing work. Use a new output directory for each run; leave certified inputs read-only. No final-test override, reserved flows, AWS work, or production edits.

Inspect the [workload loader and scoring certificate protocol](../benchmark_flow_retrieval.py), [original draw order](../color_class_feasibility.py), [window construction](../feature_overlap_feasibility.py), and [frozen configuration](../../configs/feature_overlap_feasibility.json). Local inputs may be Git-ignored; see the [retrieval benchmark guide](../../docs/developer/flow-retrieval-benchmark.md).

| Artifact | Check |
|---|---|
| `results/flow_retrieval_workload_extended_20261125/workload.npz` | SHA-256 `2f85c844d26aded451ca139aa51d6386b63e4114f04bb9e19012cf19d7b7b0fc`; compare with `workload.json` and `verified.json` in the same directory. |
| Reference at size `N` | Let `a = N // 10`; concatenate `benign[:N-a]` and `adware[:a]` **in that order**. Slicing the combined 30K matrix does not give the smaller prefixes. |
| Queries | Use the same 80 archived windows of 200 appearances in order, including repeats. Verify all staged matrices, bin counts and row order against the original arrays. |
| Exact score bytes, 30K | SHA-256 `a6086e13821468b338b1212985386f89253249903af02a654212dd10374a4255` over contiguous little-endian float64 scores, not the `.npy` file header. Check the corresponding certificate for each other size. |

## 2–3. Duplicates, exact hits and nearest scores

Use full-vector equality, not a digest alone. Measure (a) duplicate reference rows, (b) repeated query appearances, and (c) membership of query vectors in the reference. Only (c) is the exact-hash shortcut hit rate.

| Observed at 30K | Count |
|---|---:|
| Reference: benign + adware | 27,000 + 3,000 |
| Distinct reference vectors / excess duplicate rows | 15,480 / 14,520 |
| Query appearances / distinct vectors / excess appearances | 16,000 / 7,470 / 8,530 |
| Features / bins per feature / total feature-bin slots | 57 / 2–10 / 316 |
| Missing or OOV cells in certified references and queries | 0 |

| Query population | Exact match | No exact match | Denominator |
|---|---:|---:|---:|
| All appearances | 8,538 | 7,462 | 16,000 |
| Distinct vectors | 2,338 | 5,132 | 7,470 |
| Benign appearances | 7,912 | 6,488 | 14,400 |
| Adware appearances | 626 | 974 | 1,600 |

Thus $P(\text{exact match})$ is **53.36%** by appearance and **31.30%** by distinct vector. The class breakdown uses the archived window construction (180 benign followed by 20 adware); cross-check labels in the lineage audit. Do not assign a single class to a vector that appears under both labels.

For these **complete** inputs, the certified best scores give the following distribution:

| Best match count $M^*$ | 57 | 54–56 | 50–53 | 45–49 | <45 |
|---|---:|---:|---:|---:|---:|
| Appearances | 8,538 | 5,048 | 1,597 | 684 | 133 |

Deliver a full histogram for every integer 0–57 (including zeros), stratified by exact/non-exact, class, appearances and distinct vectors. Check that exact membership equals `score == 1` on this archive and that every marginal reconciles. For distinct-within-class statistics, state whether a shared vector counts once per class.

## 4. Verify separation on the realized draws

Replay the [reservoirs and class-prefix extensions](../color_class_feasibility.py), including calibration draws that advance the RNG. Verify the resulting feature matrices and every archived `row_ids_sha256` before joining IDs to metadata. Use the [frozen roles](../../splits/feature_overlap_feasibility.json), [bounded replay development shards](../bounded_replay.py) and [package identity rules](../../pipeline/app_groups.py). Keep labels and IDs outside the index.

Report distinct reference and query counts and intersection sizes for source row ID, capture ID and package/APK identity. The workload manifest reports **29,992** distinct source rows in the 30K reference; that says nothing about *cross-side* intersections. Roles are a split intention, not a measurement. Check for a genuine session identifier; report “unverifiable” if absent. Neither a feature-vector match nor a different vector establishes identity or independence.

## 5–8. Exact Rust comparison arms

| Step | Timed arm | Required control |
|---|---|---|
| 5. Existing | Unmodified [Rust `BoundedBruteForce`](../../rust/flow_index/src/brute.rs). Complete narrow-bin references pack 16 features per `u64`; the default 32-query × 2,048-reference tile reuses scratch. XOR, nibble collapse and `count_ones` give mismatch counts. Incomplete/wider references use joint-valid comparison. | Match the [Python implementation](../../pipeline/flow_retrieval.py) bit for bit on the archive. Measure actual hardware instructions before claiming SIMD. |
| 6. Deduplicated | Scan unique reference vectors. A duplicate cannot increase the maximum beyond its representative's score. | Run **the same kernel** on raw rows. Retain a reversible mapping to all original positions and total/benign/adware multiplicities; include their cost. A representative label is insufficient for votes. |
| 7. Hash shortcut | Equality-checked full-vector `HashMap` on complete, in-domain keys. Hit → score 1, miss → exact scan. | Toggle the shortcut on the same exact arm. Measure build, packing plus lookup, hit/miss latency, hit rate, retained and peak bytes. Give any approximate arm the identical shortcut. |
| 8. Optimized exact | Compare sequential packed scans, partial-word rejection using a running minimum, batch size and layout. Test explicit SIMD only against the same scalar/auto-vectorized implementation. | Change one factor at a time. Use equivalent end-to-end score interfaces and input checks. No heap or top-k sort is needed for a maximum score. |

**Handoff smoke evidence, not an accepted comparison:** one M2 bounded worker processed the 16K appearances in 1.757 s with singleton p50/p95/p99 of 108.8/119.8/125.5 μs. One deduplicated, hash-assisted, Gini-ordered **exact** scan took 0.222 s for the windows and matched the certificate. Gini here changes exact comparison order, not feature weights. These single trials do not isolate any optimization.

Audit the local `rust/exact_diagnostic/` additions before relying on them: `dedup` already prunes partial distances; `dedup-hash` and `filter-natural` select equivalent settings. Check redundant miss lookups, representative-only mappings, the `capacity() * 40` hash-memory estimate and whether singleton timing exercises the named kernel. Do not publish these as matched raw/unique or SIMD results.

**Correctness gate:** test against an independent scalar joint-valid oracle on random small matrices, mixed-class duplicates, ties, missing/OOV, all-missing, empty references/queries, wide bins, nibble padding and block boundaries. Specialized paths must explicitly reject unsupported data or delegate to the general exact scorer. Test mapping reconstruction and singleton/batch parity. Require certificate equality on every measured size for every exact arm.

## 9. Measure novelty errors, not just candidate coverage

For a nonempty subset scored with the exact metric, $\hat S(q)\le S(q)$. Report the fraction of all queries with $\hat S=S$ and mean, median, p95, p99 and maximum of $\Delta S=S-\hat S$. Separate exact hits, non-exact queries, class and $M^*$ strata; also report distinct-vector weighting. Report empty-candidate and fallback rates. An empty search has no best score: count it as a best-score failure before fallback, disclose the denominator for error quantiles, and evaluate the deployed empty/fallback policy separately.

For each similarity threshold $\tau$, count flips $\hat S<\tau\le S$. Report flips divided by **all queries** and by **exactly familiar queries** ($S\ge\tau$); mark a zero denominator undefined. Sweep the attainable $m/57$ thresholds on complete inputs unless a validated per-flow threshold exists. A cutoff calibrated on **mean window novelty** is not a per-flow threshold. If evaluating alerts, recompute window means in archived order. If separately evaluating kNN, verify tie-inclusive vote counts, agreement, adware precision/recall/F1 and vote changes from omitted ties. Recall@10 cannot establish vote parity.

## 10. Benchmark, resource budget and break-even

- Use the [native benchmark protocol](../../rust/flow_index/src/bin/native_bench.rs): single-threaded Rust release builds, identical flags/host/inputs, a fixed untimed 200-query warmup, 200-row calls over all queries, and the same 256 evenly spaced singleton calls. Start with a 4K smoke trial; include at least 4K/16K/30K in an approved campaign. Rotate arm order and use at least five fresh workers per accepted arm/size. Process repetitions measure timing noise; independent index seeds measure different candidate sets.
- Report build time, throughput, p50/p95/p99 **separately for singleton and window calls**, persistent payload and actual retained heap, peak build/query heap and process peak RSS. Include hash/mapping/scratch, allocation settings, core/ISA, caches, RAM, compiler, flags and per-trial hashes. On macOS, lifetime RSS is not a per-phase peak. Keep oracle checks and I/O out of query time.
- Compare candidate volume to the same indexed population: bucket entries read before union, unique original IDs or vector IDs after union, represented original records and records actually scored. Report mean, median, p95, p99, maximum, empties and reduction $1-\mathrm{mean}(|C|)/N$, naming the ID unit in both numerator and denominator. Report workload-wide and miss-only figures.
- The reported M2 has 16 GiB RAM and 4/16 MiB cluster L2 caches. At 30K, four words per row occupy **960,000 bytes** before metadata. Fitting by capacity is not evidence of cache residency. Before any large run, supply provenance, eligible distinct source rows, pilot runtime, trial count, estimated wall time/peak RAM/disk, abort limits, and obtain approval. Do not create 100K/500K/1M sets by tiling rows. Verify reference/query separation and class composition for any genuine larger development set.
- Let $b_E,b_L$ be complete build times and $t_E,t_L$ be query times per appearance for the **same mix**. Compare $b+Qt$ per refresh. If $t_E>t_L$, break-even is $\max(0,(b_L-b_E)/(t_E-t_L))$ queries (round up for whole queries). If there is no LSH query-time advantage, extra build cost cannot amortize through faster queries. Until Rust LSH is timed, show the **required** saving, not a measured crossover. Sixteen thousand archived appearances are not a production refresh cadence.

## 11. Decision record and deliverables

Before a randomized comparison, obtain owner-approved numeric targets for sustained throughput, tail latency, non-exact best-score recall/error, threshold flips, build/peak memory and queries per refresh. Freeze the workload, calibration/evaluation split, thresholds, seeds and interval method. Preserve input hashes, overlap report, full distributions, exact parity results, worker records, resource estimates and a summary of unknowns in a new run directory.

| Finding | Decision available to the owner |
|---|---|
| Exact meets requirements or the required savings/accuracy are implausible | Retain exact at the measured scale. |
| A measured exact bottleneck remains and a plausible accuracy/candidate point fits the budget | Authorize only the [bounded pilot](conditional-lsh-pilot.md), with a cost ceiling. |
| Targets, lineage, representative traffic or scale are missing | Record “inconclusive”; name the smallest measurement that would resolve it. |
| A later pilot passes all frozen accuracy, latency, build-amortization and memory criteria at a relevant size | Consider a separate integration review. Report the measured scale and any failed criteria; do not extrapolate to 1M. |
