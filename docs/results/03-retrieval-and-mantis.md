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
queries; every arm exact on every run.

| 5M reference rows | qps, FS-A (22 feat.) | qps, FS-B (111 feat.) | peak MiB, FS-A | peak MiB, FS-B |
|---|---|---|---|---|
| ck | 659 | 49.0 | 212 | 1,052 |
| ck-stream | 677 | 49.1 | 67 | 300 |
| plain | 546 | 75.9 | 112 | 333 |
| packed | 116 | 44.6 | 84 | 278 |
| rrr | 8.8 | 1.6 | 62.5 | 218 |

- **Measured:** throughput falls roughly in proportion to reference size for every arm (447K → 5M, 11.2× the rows:
  10–16× fewer qps); peak memory grows about linearly.
- **ck-stream keeps ck's speed at 3.2–3.5× lower peak memory** (streamed construction never holds the decoded matrix).
  This is the best speed/memory point measured.
- **Bitmaps beat the packed scan on FS-A by 4.7–5.8× at 5M**; on FS-B (wide, 111 features) plain is fastest and the
  arms converge (packed within 1.1× of ck), consistent with the prior M4-Q crossover (bitmap advantage shrinks at broad
  radii; FS-B crossover near r ≈ 65 of 111, prior evidence).
- **rrr has the smallest footprint** (FS-B 5M: 218 MiB, −35% vs plain, −22% vs packed) **at 30–75× lower throughput**
  than the fastest arm, matching the prior M4-M1 result (41–45% index bytes saved, 70–140× slower batch queries).

## R3 memory caps (feasibility frontier)

Table: [`tables/retrieval_memory_caps.csv`](tables/retrieval_memory_caps.csv) (one row per arm × cap). Caps 128–2,048
MiB, FS-B; an arm killed at its cap is recorded inside a verified job (`nested_oom_kills`, job `exited`).

| FS-B, 5M rows | 128 MiB | 256 MiB | 512 MiB | 1,024 MiB | 2,048 MiB |
|---|---|---|---|---|---|
| completes | none | **rrr only** | all but ck | all but ck | all |

At 2M rows: 128 MiB admits ck-stream and rrr; 256 MiB all but ck; ≥ 512 MiB all. **Measured:** under tight caps the
compressed (rrr) and streamed (ck-stream) layouts are the only ones that run; ck's in-memory construction needs 2 GiB
at 5M × 111 features.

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
| Native class-grouped RRR: 41–45% index bytes saved, 73–78% lower query RSS (streaming ≈ 79% of the reduction), 208/208 exact; 70–140× slower. Not full Mantis (no CQF/MST). | [M4-M1 results](../../experiments/cesnet-tls22/M4-M1-RESULTS.md#research-question-and-deployment) |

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
