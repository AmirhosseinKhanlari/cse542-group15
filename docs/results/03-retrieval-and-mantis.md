# Retrieval backends, Mantis / color classes, and fixed-memory capacity

Exact categorical kNN retrieval (tie-inclusive distance histograms, k ∈ {1, 10}) over historical flows. Arms of the
standalone harness `mantis_bench` (binary `eca94058…`): **packed** (packed-row histogram scan), **plain** (token
bitmaps), **ck** (bitmap with exact k-stop), **ck-stream** (ck with streamed two-pass construction), **rrr**
(Mantis-inspired class-grouped RRR-compressed bitmaps). Background and earlier campaigns:
[research/RESEARCH-CONTRIBUTIONS, Track A](../research/RESEARCH-CONTRIBUTIONS.md#track-a--memory-efficient-exact-historical-categorical-knn-retrieval),
[retrieval-backends](../developer/retrieval-backends.md), [aws-retrieval](../developer/aws-retrieval.md).

## R1/R2 scalability (final AWS campaign)

Table: [`tables/retrieval_scaling.csv`](tables/retrieval_scaling.csv) (`experiment = R12`); figure:
[`figures/r12_retrieval_scaling.png`](figures/r12_retrieval_scaling.png). 3 repeats per (rows, feature set); 1,000
queries per arm except RRR (200); every arm exact on its tested queries.

| 5M reference rows | qps, FS-A (22 feat.) | qps, FS-B (110 feat.) | peak MiB, FS-A | peak MiB, FS-B |
|---|---|---|---|---|
| ck | 659 | 49.0 | 212 | 1,052 |
| ck-stream | 677 | 49.1 | 67 | 300 |
| plain | 546 | 75.9 | 112 | 333 |
| packed | 116 | 44.6 | 84 | 278 |
| rrr | 8.8 | 1.6 | 62.5 | 218 |

- **Measured:** throughput falls roughly in proportion to reference size for every arm (447K → 5M, 11.2× the rows:
  10–16× fewer qps); peak memory grows about linearly.
- **ck-stream keeps ck's speed with a smaller construction peak:** ck/ck-stream peak = 3.2–3.5× at 5M,
  2.25–3.35× at smaller sizes. Both serve the same bitmap representation (5M persistent index:
  61.4 MiB on A, 290.9 MiB on B for either arm). The build peak is not a steady-state serving saving.
- **Bitmaps beat the packed scan on FS-A by 4.7–5.8× at 5M**; on FS-B (wide, 110 final retrieval features) plain is fastest and the
  arms converge (packed within 1.1× of ck), consistent with the prior M4-Q crossover (bitmap advantage shrinks at broad
  radii; FS-B crossover near r ≈ 65 of 111, prior evidence).
- **rrr has the smallest peak** (FS-B 5M: 218 MiB, −35% vs plain, −22% vs packed). Run 1 fastest-arm qps / RRR
  qps ranges from **44 to 77** across R1/R2 size × feature-set cells; on R4's matched 800 queries at 2M the ratios
  are **48 (B) and 84 (A)**. Prior M4-M1 separately reported 41–45% index bytes saved; its mixed-run slowdown upper bound is not independently traceable and should not be quoted.
- **Across three independent campaigns** ([10](10-reproducibility.md)) the arm ranking is the same at every size and
  feature set, with two qualifications. ck and ck-stream are tied (qps ratio 0.88–1.03; their order varies by run). In
  one cell (FS-A, 1M, Run 2), ck fell just behind plain.

### FS-B: bitmap vs packed convergence (measured) and a projected crossover (extrapolated, not measured)

Table: [`tables/r12_fsb_convergence.csv`](tables/r12_fsb_convergence.csv) (`python -m experiments.repro_convergence`,
from the three campaigns' per-run tables).

**Measured (M).** On FS-B the batched-throughput advantage of ck-stream over packed shrinks steadily with reference
size. The decline is the same in every campaign:

| Reference rows | ck-stream / packed qps (Runs 1, 2, 3) | ck / packed qps (Runs 1, 2, 3) |
|---|---|---|
| 447K | 1.61, 1.60, 1.53 | 1.60, 1.57, 1.57 |
| 1M | 1.45, 1.39, 1.29 | 1.44, 1.32, 1.16 |
| 2M | 1.25, 1.24, 1.22 | 1.22, 1.21, 1.21 |
| 5M | 1.10, 1.08, 1.13 | 1.10, 1.10, 1.13 |

At the largest measured size, 5M rows, ck-stream is still faster than packed in all three campaigns. **No crossover
was observed.** The cause is consistent with the bitmap arms degrading slightly faster than linearly on FS-B (log-log
qps slope −1.09 to −1.17 vs −0.97 to −1.01 for packed), but no hardware counters were recorded, so any mechanism
(cache or memory bandwidth) is a hypothesis (**H**).

**Historical extrapolation, not independently verified or recommended for report use.** A least-squares line of log(ratio) on log10(rows), pooled over the three campaigns,
falls by 0.34 per decade (SE 0.025). It reaches 1.0, where packed would match ck-stream, at about **9M reference rows**
(7.1–12.3M when the slope varies by ±2 SE; 9.9M, range 7.3–16.9M, when fitted on ≥ 1M rows only). For ck vs packed the
estimate is 8.6M (5.8–16.9M). Treat this as a projection:
- It extends a four-point trend spanning about one decade, and assumes the log-linear form continues.
- The ranges reflect slope uncertainty only. The three campaigns share the same reference sets, so they are not fully
  independent samples.
- It concerns **batched throughput only**. Single-query median latency shows no convergence: packed is 1.9–2.8× slower
  than ck-stream at every size (2.1× at 5M), with no trend.
- Testing it would need 10M–20M-row reference sets. 33.9M eligible rows exist, but the published recipes stop at 5M,
  so this is not run. Report it as future work, not as a finding.

## R3 memory caps (feasibility frontier)

Table: [`tables/retrieval_memory_caps.csv`](tables/retrieval_memory_caps.csv) (one row per arm × cap). Caps 128–2,048
MiB, FS-B; an arm killed at its cap is recorded inside a verified job (`nested_oom_kills`, job `exited`).

| FS-B, 5M rows | 128 MiB | 256 MiB | 512 MiB | 1,024 MiB | 2,048 MiB |
|---|---|---|---|---|---|
| completes | none | **rrr only** | all but ck | all but ck | all |

At 2M rows: 128 MiB admits ck-stream and rrr; 256 MiB all but ck; ≥ 512 MiB all. packed is on the 128 MiB boundary
at 2M (uncapped peak 111–115 MiB): killed in Runs 1 and 2, completed in Run 3 ([10](10-reproducibility.md#the-frontier-observation-and-how-it-relates-to-250--250)). **Measured:** under tight caps the
compressed (rrr) and streamed (ck-stream) layouts are the only ones that run; ck's in-memory construction needs 2 GiB
at 5M × 110 recorded retrieval features. The earlier M4-Q FS-B study used 111 features;
the final pipeline uses 109.

## R4 matched queries and R7

R4 (2M rows, 800 identical queries for every arm, 4 repeats; [`tables/retrieval_scaling.csv`](tables/retrieval_scaling.csv),
`experiment = R4`): FS-A ck-stream 1,567, ck 1,543, plain 1,410, packed 281, rrr 18.7 qps; FS-B plain 165, ck 139,
ck-stream 139, packed 100, rrr 3.5 qps. Same ranking as R1/R2. `single_p50_ms` is not measured in R4 (the harness
writes −1, shown as NA here; −1 in the v1 summary). R7-reduced (2M, FS-B) completed with all arms exact; R7-perf was
dropped before launch.

## Mantis / color classes (prior evidence, not re-run)

| Result | Source |
|---|---|
| Color classes **failed** the packed-size gate on FS-B at 1M: 459 classes vs threshold 448; 24 of 28 merges were zero-padding artifacts; colour layout 2.5% larger than packed. Real redundancy is row duplication after binning. | [M1–M3 results](../../experiments/cesnet-tls22/M1-M3-RESULTS.md#verdict) |
| Colours (D/Dk) gave **no measurable query speedup**; k-stop (Ck) beat packed at every tested point (1,685 timed trials, all exact). | [M4-Q results](../../experiments/cesnet-tls22/M4-Q-RESULTS.md#1-executive-summary) |
| Native class-grouped RRR: 41–45% index bytes saved, 73–78% lower query RSS (streaming ≈ 79% of the reduction), 208/208 reported exact. Historical mixed-run slowdown upper bound is not verified. Not full Mantis (no CQF/MST). | [M4-M1 results](../../experiments/cesnet-tls22/M4-M1-RESULTS.md#research-question-and-deployment) |

**Why the Mantis idea under-delivered here (evidence + hypothesis):** Mantis' colour classes compress sets that many
k-mers share; binned flow tokens have few shared posting sets (measured: 459 classes ≈ packed size), so colour dedup
has little to remove. What does save memory is **streaming construction** (measured: most of the RSS reduction) and
**succinct bitmaps** (RRR), and the latter pays in decode time on every query. Hypothesis (not measured): a hybrid that
keeps hot tokens uncompressed would narrow the speed gap.

## E4 retrieval inside the pipeline

Table: [`tables/e4_retrieval_overhead.csv`](tables/e4_retrieval_overhead.csv). S0, REF 160K, 5 repeats.

| | R0 (no retrieval) | Rk (FAISS familiarity per batch) |
|---|---|---|
| Throughput | 29,901 flows/s | **993 flows/s** |
| Latency p95 | 18.7 ms | 522 ms |
| CPU per 1,000 flows | 0.063 s | 1.15 s |
| Peak memory | 530 MiB | 703 MiB |
| Δ accuracy / Δ macro-F1 vs R0 | — | **0 / 0** (identical predictions, paired by `row_uid`, all 5 repeats) |

**Measured:** passive familiarity costs 30× throughput (FAISS range search ≈ 0.46 s per 500-flow batch) and changes
nothing in classification (recorded only, never in the alarm rule). S1 (REF 20K): ≈ 6,000 flows/s (fold 2: 2,797).
Only FAISS ran in the pipeline; native backends in the pipeline were blocked by design (per-batch subprocess), so
**there is no FAISS-vs-native comparison**.

## E4b fixed-memory capacity

Table: [`tables/e4b_capacity_quality.csv`](tables/e4b_capacity_quality.csv), cells in
[`tables/memory_frontier_cells.csv`](tables/memory_frontier_cells.csv). Every cell under one 1,024 MiB cgroup budget,
Rk (FAISS, REF 160K), model seeds 42–44.

| Forest (trees × max leaves) | Outcome | macro-F1 [t-CI95] | Slice peak |
|---|---|---|---|
| 20 × 2,048 (baseline) | 3/3 complete | 0.755 [0.746, 0.764] | 906 MiB max |
| **20 × 4,096** | 3/3 complete | **0.807 [0.790, 0.825]** | 785 MiB max |
| 40 × 2,048 | 3/3 complete | 0.759 [0.738, 0.780] | 766 MiB max |
| 40 × 4,096 | 3/3 **refused** | — (model 76.0 MB > 64 MiB model budget) | — |
| B0 at TRAIN 400K, 20 × 2,048 | 3/3 complete | 0.763 [0.748, 0.777] | 928 MiB (mean) |

**Measured:** deeper trees are worth far more than more trees or 2.5× more training data here (+0.052 vs +0.004 vs
+0.008 macro-F1). **Not established:** that retrieval-memory savings *fund* the larger forest. At pipeline reference
sizes the FAISS index is ≈ 10 MB, small next to the forest; the R1–R3 savings were measured at 447K–5M rows in a
separate harness. Combining them is a labelled projection, not a measurement.
