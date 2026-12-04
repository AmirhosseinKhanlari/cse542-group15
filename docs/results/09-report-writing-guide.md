# Report-writing guide

For the report and presentation authors. Each row: what we can claim, how strongly, where the numbers are, a suggested
figure, and what must be said alongside. **Evidence labels:** **M** = measured in the verified final campaign;
**N** = measured negative or null result; **P** = prior campaign (cite its report); **H** = hypothesis or
interpretation (state it as such); **X** = extrapolation beyond the measured range (never a finding). Figures in
[`figures/`](figures/) are drafts generated from [`tables/`](tables/) by `python -m experiments.final_figures`; restyle
freely (inputs are the curated CSVs, no S3 needed).

**Performance numbers come from one campaign (Run 1) unless stated.** The matrix was run three times
([10](10-reproducibility.md)). Predictions and paired claim categories are identical; one nested arm status differed.
Memory peaks are close, not identical. Timing varies with the host: a median of
5–10% from Run 1, up to ±15% for absolute throughput. The "Must state" column gives the cross-campaign range where it
matters. Every performance figure (`e1_ingestion`, `r12_retrieval_scaling`, `p2_spark_gangs`) plots Run 1 values;
its caption must say so and give the range, or show the spread with
[`figures/repro_headlines.png`](figures/repro_headlines.png).

| RQ | Conclusion (label) | Tables (`tables/…`) | Suggested figure (x / y / grouping) | Must state |
|---|---|---|---|---|
| Retrieval scalability (R1/R2) | At 5M, ck-stream ≈ ck qps at 3.2–3.5× smaller build peak, equal persistent size. RRR: fastest-arm/RRR qps 44–77× (Run 1); R4 matched: 48–84× (**M**) | `retrieval_scaling.csv` | `r12_retrieval_scaling.png`: rows / qps and peak MiB, facet by feature set | R12: 200 queries for RRR, 1,000 otherwise; R4: 800 each; one instance type, three R12 repeats |
| FS-B bitmap vs packed (R12) | Batched-qps advantage of ck-stream over packed shrinks from 1.5–1.6× (447K) to 1.08–1.13× (5M), in all 3 campaigns (**M**); parity projected near 9M rows (7–12M) (**X**) | `r12_fsb_convergence.csv` | line: reference rows (log) / qps ratio, one line per campaign, dashed extension = projection | crossover not observed; batched qps only (single-query latency does not converge); [03](03-retrieval-and-mantis.md#fs-b-bitmap-vs-packed-convergence-measured-and-a-projected-crossover-extrapolated-not-measured) |
| Memory caps (R3) | Under 256 MiB at 5M rows only rrr completes; ck needs 2 GiB (**M**) | `retrieval_memory_caps.csv` | table or heatmap: cap × arm, cell = completed/killed, facet = rows | kills are recorded results (feasibility frontier) |
| Mantis / colour classes | Colour classes do not compress binned flow tokens (459 vs 448 threshold); RRR saves 41–45% index bytes at 70–140× slower (**P**, confirmed by rrr in R1/R2 **M**) | link prior reports | reuse prior charts (`experiments/cesnet-tls22/evidence/`) | not full Mantis (no CQF/MST) |
| Retrieval in the pipeline (E4) | FAISS familiarity cuts throughput 30×, predictions identical (**M**) | `e4_retrieval_overhead.csv` | bar: arm / throughput and p95 | FAISS only; no native-vs-FAISS comparison |
| Capacity under a budget (E4b) | 20 × 4,096 leaves: macro-F1 0.755 → 0.807 within 1,024 MiB; 40 × 4,096 exceeds the 64 MiB model budget (**M**); retrieval savings funding the forest is **H** (separate measurements) | `e4b_capacity_quality.csv`, `memory_frontier_cells.csv` | dot + CI: capacity / macro-F1; mark refused | 3 seeds; one budget |
| Does retraining help? (E5) | Schedule B2 +0.026–0.048 macro-F1 on all S1 folds; B3 positive on 3/4 admitted folds; small on S0 (**M**) | `e5_claims_vs_frozen.csv`, `e5_paired_differences.csv` | `e5_effect_vs_frozen.png`: Δ macro-F1 with CI per arm × fold | injected drift; one seed per S1 fold; fold 2 refused |
| Single vs repeated refits | B-orc +0.005–0.008 vs frozen, B2 gains about 3–10× as large (**M**) | `e5_claims_timing_gate.csv`, B-orc update log | paired bars by fold | one fit with at most one onset batch of labels; cannot separate label exposure, count and timing |
| Drift timing | B3 non-inferior, never superior to B2r on S0 (**M**); cooldown and count effectively forced half-day schedules | `e5_claims_timing_gate.csv`, [update batches](04-retraining.md) | overlay refits and cooldown; mark S1 onset and suspension | 37–40% S0 alarms; 29–45% pre-onset vs 1–7% admitted HOLD; 3/4 S1 folds suspended, two before onset. No suspension-only quality contrast |
| Gate and harm | 13 candidates fitted per run, 1–2 deployed; on S1 recall vetoes and negligible gains dominate later decisions. No matched **tenure accuracy** loss below −0.01; **whole-stream macro-F1** inferior on fold 4 for B3 (−0.0123) (**M**) | `e5_claims_timing_gate.csv`, `e5_deployments_summary.csv`, [gate reasons](04-retraining.md) | separate early prechecks from fitted decisions; plot differences with CIs | endpoint, time window and comparator (frozen vs incumbent) matter |
| Memory frontier (E2b) | Lowest cap: B0/B1 512 MiB, B4 1,024, B3 > 1,024 (refit transient grows with labels; no leak) (**M**) | `memory_frontier_summary.csv`, `memory_frontier_cells.csv` | `e2b_memory_frontier.png`: cap / slice peak, x = OOM | one cell per cap; probe = positive control |
| Ingestion (E1) | Materialized streaming 3.5× raw streaming (3.5–4.0× over 3 campaigns); break-even 1.3–1.5 replays (**M**) | `e1_ingestion.csv`, `e1_break_even.csv`, `repro_headlines.csv` | `e1_ingestion.png` (Run 1) | raw reads likely page-cache warm |
| Scalability (E6), labels (E2a), instrumentation (E7) | Serving throughput flat 250K–4M (B0 63–80K flows/s over 3 campaigns); disk labels no penalty; L1 overhead B0 2–8%, B1 12–16% over 3 campaigns (**M**, host-dependent) | `e6_scalability.csv`, `e2_label_store.csv`, `e7_instrumentation_overhead.csv`, `repro_headlines.csv` | line: stream size / throughput and peak, per arm; show the campaign range | small n (3–5); never quote one E7 overhead number |
| PSI + kNN (pre-registered) | S0 +0.023 AUROC (small); S1 +0.007 n.s.; flow level d1 ≪ max-probability (**N** mostly); outcome categories (a), (b) | `psi_knn_contrast.csv`, `psi_knn_batch.csv`, `psi_knn_flow.csv` | `psi_knn_auroc.png`: predictor set / OOF AUROC per workload | CAL d1 reconstructed (validated byte-identical); no online claim |
| Distributed aggregation | Multi-host Spark correct and ×2.16 from 1+1 to 1+3 (×2.09–2.16 over 3 campaigns); latency ≈ 0.6 s/batch (**M**); no sequential baseline (E3 deferred) | `spark_scaling.csv` | `p2_spark_gangs.png` (Run 1) | the failure and fix ([06](06-distributed-spark.md)); prior Spark/Rust results are **P** |
| Execution and integrity | 29.4 node-hours, ≈ $2.42; audit 218 ok, 0 missing/invalid; 3 implementation issues fixed (**M**) | `aws_costs.csv`, `audit_status_counts.csv` | timeline (Gantt) of deployments from `aws_costs`/handoff | cost is an estimate |
| Reproducibility | 3 independent campaigns: predictions byte-identical (175/175 cells), job outcomes identical (250/250), 96/96 claims unchanged; memory ±0.1%; timing host-dependent (**M**); ≈ $7.28 for all three | `repro_headlines.csv`, `repro_variability_by_family.csv`, `repro_model.csv`, `repro_claims.csv`, `repro_costs.csv` | `repro_headlines.png` (relative to Run 1); `repro_variability.png` (family × metric CV) | 3 campaigns, one instance type, one day; one nested arm flipped at a memory-cap boundary ([10](10-reproducibility.md)) |

## Suggested report structure

1. Problem and system (architecture overview; arms table from [01](01-campaign-and-methodology.md)).
2. Methodology: workloads, pre-registration, matched controls, statistics, AWS execution.
3. Results: retrieval (R, E4, E4b) → retraining (E5, frontier) → monitoring (PSI + kNN) → systems (E1, E2, E6, E7) →
   distribution (P2).
4. Discussion: early prechecks vs recall vetoes; timing freedom and suspension; limits of familiarity and colour classes.
5. Threats to validity ([07 limitations](07-execution-cost-audit.md#remaining-limitations-and-missing-evidence)).
6. Reproducibility: three independent campaigns ([10](10-reproducibility.md)), artifact index, package checksums,
   commits; test-suite status ([07](07-execution-cost-audit.md#test-suite-status)).
7. Future work: [adaptive monitoring](../plans/adaptive-psi-handoff.md) and [exploratory error prediction](../plans/mse-evaluation-handoff.md)
   are independent proposals. A larger retrieval benchmark would require a practical use case; projected FS-B
   parity at 10–20M is not a measurement.

## Comparisons to avoid

- Spark speedup vs sequential (no baseline ran); FAISS vs native in the pipeline (not run).
- Retrieval memory savings (R) as funding the E4b forest (separate measurements).
- Quality across deployments or workers without matching `workload_id` and `prediction_digest`.
- p99 for runs with < 1,000 batches (suppressed in the tables).
- Absolute timings across deployments or campaigns (host variability: median 5–10%, up to ±15%); timing differences
  of that size between separately run cells are not evidence. Compare ratios measured within one deployment.
- A single E7 instrumentation-overhead figure (it ranged 2–8% for B0 across campaigns).
- The projected FS-B crossover as a result (it is an extrapolation; 5M is the largest measured size).
- Treating all 32 observed negative outcomes as predicted by the pilot; the audit classifies by outcome type.
- Calling 1,256 comparisons identical (1,255 equal; one post-hoc nested-arm exception).
- Extrapolating the 512 MiB frozen cap to every stream length: B0 process peak grew 281.8 → 445.5 → 1,101.8 MiB.
- Ranking triggers independently of suspension or claiming safety across endpoints.
- Effectiveness beyond one week of CESNET-TLS22 XS with injected drift.
