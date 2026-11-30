# Report-writing guide

For the report and presentation authors. Each row: what we can claim, how strongly, where the numbers are, a suggested
figure, and what must be said alongside. **Evidence labels:** **M** = measured in the verified final campaign;
**N** = measured negative or null result; **P** = prior campaign (cite its report); **H** = hypothesis or
interpretation (state it as such). Figures in [`figures/`](figures/) are drafts generated from [`tables/`](tables/) by
`python -m experiments.final_figures`; restyle freely (inputs are the curated CSVs, no S3 needed).

| RQ | Conclusion (label) | Tables (`tables/…`) | Suggested figure (x / y / grouping) | Must state |
|---|---|---|---|---|
| Retrieval scalability (R1/R2) | ck-stream matches the fastest arm at 3.2–3.5× less memory; bitmaps 4.7–5.8× faster than packed on FS-A; rrr smallest but 30–75× slower (**M**) | `retrieval_scaling.csv` (R12) | `r12_retrieval_scaling.png`: reference rows (log) / qps and peak MiB (log), colour = arm, facet = feature set | exact arms only; one instance type; peak = VmHWM; 3 repeats |
| Memory caps (R3) | Under 256 MiB at 5M rows only rrr completes; ck needs 2 GiB (**M**) | `retrieval_memory_caps.csv` | table or heatmap: cap × arm, cell = completed/killed, facet = rows | kills are recorded results (feasibility frontier) |
| Mantis / colour classes | Colour classes do not compress binned flow tokens (459 vs 448 threshold); RRR saves 41–45% index bytes at 70–140× slower (**P**, confirmed by rrr in R1/R2 **M**) | link prior reports | reuse prior charts (`experiments/cesnet-tls22/evidence/`) | not full Mantis (no CQF/MST) |
| Retrieval in the pipeline (E4) | FAISS familiarity cuts throughput 30×, predictions identical (**M**) | `e4_retrieval_overhead.csv` | bar: arm / throughput and p95 | FAISS only; no native-vs-FAISS comparison |
| Capacity under a budget (E4b) | 20 × 4,096 leaves: macro-F1 0.755 → 0.807 within 1,024 MiB; 40 × 4,096 exceeds the 64 MiB model budget (**M**); retrieval savings funding the forest is **H** (separate measurements) | `e4b_capacity_quality.csv`, `memory_frontier_cells.csv` | dot + CI: capacity / macro-F1; mark refused | 3 seeds; one budget |
| Does retraining help? (E5) | Schedule B2 +0.026–0.048 macro-F1 on all S1 folds; B3 positive on 3/4 admitted folds; small on S0 (**M**) | `e5_claims_vs_frozen.csv`, `e5_paired_differences.csv` | `e5_effect_vs_frozen.png`: Δ macro-F1 with CI per arm × fold | injected drift; one seed per S1 fold; fold 2 refused |
| What drives the gain? | One oracle-timed refit gains only +0.005–0.008; repeated refits 5–10× more (**M**); "labels accumulate" is the explanation (**H**, consistent) | `e5_claims_timing_gate.csv` (`B2 - B-orc`, `B0 - B-orc`) | paired bars: B-orc vs B2 vs B3 per fold | B-orc is not an upper bound for multi-refit policies |
| Drift timing (B3 vs B2r) | No timing advantage: non-inferior, never superior (**N**) | `e5_claims_timing_gate.csv` (`B3 - B2r`) | forest plot of Δ with CI, 3 timing seeds | pre-registered: no advantage presumed |
| Gate (B4 vs B4u) | Gate mostly lacked evidence (32–63 insufficient-evidence decisions per run) and cost 0.4–2.2 points on S1; no harmful deployment in any arm (**N**) | `e5_claims_timing_gate.csv` (`B4u - B4`), `e5_retraining_activity.csv`, `e5_deployments_summary.csv` | stacked bar of gate decisions per run; Δ forest plot | harm measured vs frozen; benign injected drift |
| Memory frontier (E2b) | Lowest cap: B0/B1 512 MiB, B4 1,024, B3 > 1,024 (refit transient grows with labels; no leak) (**M**) | `memory_frontier_summary.csv`, `memory_frontier_cells.csv` | `e2b_memory_frontier.png`: cap / slice peak, x = OOM | one cell per cap; probe = positive control |
| Ingestion (E1) | Materialized streaming 3.5× raw streaming; break-even 1.3–1.5 replays (**M**) | `e1_ingestion.csv`, `e1_break_even.csv` | `e1_ingestion.png` | raw reads likely page-cache warm |
| Scalability (E6), labels (E2a), instrumentation (E7) | Serving throughput flat 250K–4M; disk labels no penalty; L1 overhead 7% / 16% (**M**) | `e6_scalability.csv`, `e2_label_store.csv`, `e7_instrumentation_overhead.csv` | line: stream size / throughput and peak, per arm | small n (3–5) |
| PSI + kNN (pre-registered) | S0 +0.023 AUROC (small); S1 +0.007 n.s.; flow level d1 ≪ max-probability (**N** mostly); outcome categories (a), (b) | `psi_knn_contrast.csv`, `psi_knn_batch.csv`, `psi_knn_flow.csv` | `psi_knn_auroc.png`: predictor set / OOF AUROC per workload | CAL d1 reconstructed (validated byte-identical); no online claim |
| Distributed aggregation | Multi-host Spark correct and ×2.16 from 1+1 to 1+3; latency ≈ 0.6 s/batch (**M**); no sequential baseline (E3 deferred) | `spark_scaling.csv` | `p2_spark_gangs.png` | the failure and fix ([06](06-distributed-spark.md)); prior Spark/Rust results are **P** |
| Execution and integrity | 29.4 node-hours, ≈ $2.42; audit 218 ok, 0 missing/invalid; 3 implementation issues fixed (**M**) | `aws_costs.csv`, `audit_status_counts.csv` | timeline (Gantt) of deployments from `aws_costs`/handoff | cost is an estimate |

## Suggested report structure

1. Problem and system (architecture overview; arms table from [01](01-campaign-and-methodology.md)).
2. Methodology: workloads, pre-registration, matched controls, statistics, AWS execution.
3. Results: retrieval (R, E4, E4b) → retraining (E5, frontier) → monitoring (PSI + kNN) → systems (E1, E2, E6, E7) →
   distribution (P2).
4. Negative results and why (gate evidence starvation, no timing advantage, familiarity ≈ uncertainty, colour classes).
5. Threats to validity ([07 limitations](07-execution-cost-audit.md#remaining-limitations-and-missing-evidence)).
6. Reproducibility (artifact index, package checksums, commits).

## Comparisons to avoid

- Spark speedup vs sequential (no baseline ran); FAISS vs native in the pipeline (not run).
- Retrieval memory savings (R) as funding the E4b forest (separate measurements).
- Quality across deployments or workers without matching `workload_id` and `prediction_digest`.
- p99 for runs with < 1,000 batches (suppressed in the tables).
- S1 fold refusals or OOM cells as failures (they are pre-registered outcomes).
- "Drift-triggered beats schedule" (it does not here), or "the gate prevents harm" (no harm occurred to prevent).
- Effectiveness beyond one week of CESNET-TLS22 XS with injected drift.
