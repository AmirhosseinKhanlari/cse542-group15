# Figure-generation and value-provenance plan

**Status:** plan only; no figures, fits or experiments were regenerated in this audit.
Target data release: `research-closure-20261203`, commit
`f7b6f0e1a245ba001c722eb277b13fe15460e348`.

Use the [numerical ledger](2026-12-04-numerical-reference-ledger.md) for verification levels
**R** (original records), **P** (preserved predictions), **A** (aggregate arithmetic),
**H** (historical summaries) and **U** (unverified). A plot does not upgrade its source's
verification level. The [audit report](2026-12-04-numerical-verification.md) lists D1–D6
corrections to preserve in figure text.

## Generation contract

1. Read frozen source artifacts; write figures and sidecars to a **new report-specific directory**.
   Never overwrite `docs/results/figures/` or source evidence.
2. Each plotted point, bar, interval endpoint and numerical annotation must have a sidecar row:
   `figure_id,panel,series,x,y,y_low,y_high,unit,source_path,source_sha256,row_selector,
   source_field,formula,verification_level,ledger_id,source_commit`.
   Record missing endpoints as missing, not zero. Distinguish derived ratios from recorded measurements.
3. SHA-256 every input file and the sidecar. Retain full precision in sidecars; round only labels.
   Resolve selections by workload/cell/estimator/arm identifiers rather than fragile CSV row numbers.
4. Error bars must state their estimand and resampling unit. A seed-level t interval, a
   batch-stratified paired interval, a day-block OOF interval and cross-campaign spread are different.
   Do not fabricate confidence intervals for single-run Spark or deterministic request counts.
5. Use the target release for historical inputs and the audit branch's `calculations.json`
   for audited derivations. The figure sidecar must record both identities.
6. Label Run-1 performance as Run 1. Any other campaign's values retain their own selectors.
   Do not present the three hardware repeats as independent traffic samples.

The figure set below covers the report's principal quantitative claims. It is not a recommendation
to put every figure in the final report; use only the panels needed for the narrative.

## Exact mappings for existing draft figure families

Paths beginning `tables/` below mean `docs/results/tables/`. **Q** means
`docs/reviews/numerical-audit-20261204/calculations.json`.

| Figure / panel | Every value's source and selection | Transformation, error bars and verification | Required caption |
|---|---|---|---|
| **F01 Retrieval scaling**, qps | `tables/retrieval_scaling.csv`, `experiment=R12`; unique `(feature_set,arm,reference_rows)`; x=`reference_rows`, y=`qps_mean`, endpoints=`qps_ci95_lo/hi` | Recorded group means; qps reconciled from original arm records, **R**, ledger R01/R02. Existing CI endpoints **A**; no claim that this audit recomputed every retrieval t interval | Three repeats; RRR 200 queries versus1,000 for other arms; final FS-A22, **FS-B110 recorded features** |
| **F01**, peak | Same selectors; y=`peak_mib_mean` | No uncertainty bar unless explicitly using matching peak CI fields, **R/A**, R03/R06; logarithmic axes allowed | Per-phase peak VmHWM, not persistent index size; one instance type |
| **F02 E2b frontier** | `tables/memory_frontier_cells.csv`, `matrix` starts `e2-memory-budget`; x=`job_memory_limit_mib`, y=`job_peak_memory_mib` only for verified/envelope_verified outcomes | Plot successful peak measurements separately from OOM status at cap; **R** envelope corroboration, S07. Preserve128-MiB probe label | One cell/cap; crosses denote failure thresholds, not observed successful peaks; scope1M-stream workload |
| **F03 E5 effectiveness** | `tables/e5_claims_vs_frozen.csv`, `metric=d_macro_f1`; label by full workload ID mapped to fold and arm; x=`point_mean`, endpoints=`ci_lo_min/ci_hi_max` | For S1 B2/B3 prefer Q `paired_macro_f1_recomputed` values keyed by arm/baseline job. **R** for those nine intervals; **A** for remaining table intervals, T01–T03/T11 | S1 one seed/fold; S0 displayed envelope is widest per-seed interval, **not a CI of the mean**. Mark fold2 active refusal as missing, not zero |
| **F04 Familiarity AUROC** | `tables/psi_knn_batch.csv`, `status=ok,with_maxprob=True`; models=`maxprob,psi,knn,psi+knn`, one line/workload; y=`auroc_oof` | No S1 per-workload interval unless supplied by that source. **A/P**, F01/F02/F04 | LODO OOF; S0 worst-decile versus S1 post-onset targets; do not compare their tasks as one population |
| **F05 Spark gangs** | `tables/spark_scaling.csv`, `run_id=final-spark-202611300500,outcome=verified`, no supersession; x=`nodes`, y=`throughput_flows_per_s`; Q `spark` independently corroborates both values | Ratio annotation=`rate(nodes4)/rate(nodes2)`; executor-efficiency annotation=ratio/3; **R**, S11 | 1+1 versus1+3 nodes,5,000-flow batches, one repeat; **2.1627×**,72.09% executor efficiency; no sequential baseline |
| **F06 Ingestion** | `tables/e1_ingestion.csv`, four ingestion strategies parsed from `axes_no_seed`; y=`throughput_flows_per_s_mean`, endpoints=`throughput_flows_per_s_ci95_lo/hi` | Means independently reconciled from raw events **R**; CI endpoints retained as **A**, S01 | Five repeats/strategy; warm-cache caveat. No amortization annotation from the defective mixed-strategy break-even table |

The existing `experiments/final_figures.py` reads these six CSV families and produces drafts.
After the audit is reviewed, it can be run with a **fresh** `--out` directory:

```sh
python -m experiments.final_figures \
  --tables docs/results/tables \
  --out /chosen/new-report-figures
```

This is a plotting command, not an experiment. It was **not run** for this audit.
Its output alone does not provide the sidecars above, updated audit captions or the supplemental panels
below. Do not treat historical draft captions as automatically report-ready.

## Supplemental panels with audited mappings

| Figure / panel | Source selection and exact calculation | Verification / ledger | Caption and bounds |
|---|---|---|---|
| **F07 Streaming construction versus persistent size** | Q `retrieval_means`, keys `R12/5000000/{A,B}/{ck,ck-stream}`. Two panels: `peak_mib` and `persistent_mib`; annotate peak ratio=ck/ck-stream | **R**, R03/R04 | Equal persistent size;3.17×/3.50× peak reduction. Avoid “three times less serving memory” |
| **F08 RRR speed-memory tradeoff** | Same Q family for all five arms at5M; x=`peak_mib`, y=`qps`; optional separate matched-query R4 panel using `R4/2000000/...`; slowdown annotation from Q `rrr_slowdown_ratios` | **R**, R05/R06 | Do not mix R12's unequal query counts with R4's800 matched queries; do not use historical70–140× as final-campaign data |
| **F09 Prior Mantis memory decomposition** | `experiments/cesnet-tls22/evidence/m4m1_20261128/report/summary.json`, `query`: `{fs}/ck/load/b1/tight`, `plain_tokens/heap/b1/tight`, `mantis/heap/b1/tight`; y=`query_vmhwm_mib`; savings=`1-R/C`, streaming share=`(C-P)/(C-R)`; Q `prior_summary_arithmetic.rrr_tradeoff` | **A**, R15 | Prior1M study; loader and index implementation change together; no causal allocation of every byte and no10M measurement |
| **F09**, storage | Same summary `sizes`, `{fs}/{plain_tokens,rrr_tokens}`, `file_bytes`; plot bytes÷2²⁰; savings=`1-compressed/plain` | **A**, R14 | Whole-file savings44.47%/41.09%; do not substitute payload-only percentages |
| **F10 Forest capacity** | Q `capacity`, unique trees/leaves: y=`mean`, endpoints=`ci95`; refusal category from `tables/memory_frontier_cells.csv`,40×4096 | **R**, S05/S06 | Three seeds,1,024-MiB job budget and64-MiB model budget; refused capacity gets no fabricated quality value |
| **F11 Ingestion amortization correction** | Q `ingestion.matched_stream_break_even_replays`, array positions correspond to repeats0–4; plot all five values, range1.418887–1.583070 | **A**, S02/D2 | `build_s/(raw_stream_read_s-materialized_stream_read_s)`; only matched streaming strategies. No rerun or revised historical result |
| **F12 Alarm and update burden** | Q `passive_s0_b1` and `passive_signal_counts`: divide each alarm count by `batches`; distinguish B1 S0 from Rk S0. Q `b3_details`/`e5_raw_activity`: plot actual B3 refit batches and suspension onset | **R**, T07–T09 | PSI and uncertainty overlap; never stack them as exclusive categories unless subtracting overlap. Separate passive and active panels |
| **F13 Adaptive request screen** | `docs/research/adaptive-psi-trace-screen/evidence/policy_replay.csv`, policy=`rolling_8_of_10_gap_0_5d`; Q `adaptive_selected_replay_rows`: S0seed42/43/44, S1fold0/1/3/4. Plot `eligible_requests`; occupancy=`eligible_requests/max_feasible_fits`; actual B2=6 from raw activity | **A** simulated counts / **R** actual B2 counts, A01/A02 | Simulated request bars distinct from actual refit baseline. Fold2 “not admitted”; S1 exceeds75% occupancy. No quality claim |
| **F14 MSE matched contrast** | `docs/research/mse-evaluation/evidence/paired_comparisons.csv`, `metric=mse,contrast_name=full_vs_psi_uncertainty`, workload/estimator keys; x=`delta_first_minus_second`, endpoints=`ci95_lo/hi`; Q recomputed intervals cross-check | **P**, F05/F07/F08 | Raw OOF predictions, negative favorable; conditional day-block intervals; practical5% rule is separate from zero-crossing |
| **F14**, S1 scenario | `s1_equal_fold_comparisons.csv`, `metric=mse`, `contrast` selecting full versus PSI+uncertainty; x=`delta_equal_fold_mean`, endpoints=`ci95_lo/hi`; match Q `mse.s1_equal_fold_ci95` | **P**, F08 | Equal fold weighting with shared calendar-day draws; not independent weeks |
| **F15 MSE raw/clipped sensitivity** | `metrics.csv`, full feature set, S1fold2/3/4, interaction_ols; plot `mse` grouped by `prediction_version` | **P**, F09 | Raw and clipped shown together; clipping is not an accepted remedy under the frozen raw rule |
| **F16 Original AUROC contrasts** | Q `s0_auroc_from_preserved_ols_predictions`; Q `original_s1_auroc_fold_bootstrap.True` | **P/A**, F01/F02 | Different uncertainty methods: S0day bootstrap, S1fold bootstrap. Lower S1 endpoint−0.000176799, not rounded−0.0001 |
| **F17 Reproducibility/accounting** | Q `reproducibility`: tierA1255/1256,tierB175/175,tierC250/250,tierE96/96; performance flags298/3395. Each numerator/denominator separately labeled | **A**, I04/I05 | Nested-arm failure is not job failure; no “100% strict identity” |
| **F18 Cost breakdown** | `tables/aws_costs.csv`, exclude `TOTAL` before summing; plot `usd_estimate` by `run_id`. Q `costs` supplies independently recomputed grand total. Three-campaign inset: `tables/repro_costs.csv`, one bar/campaign | **A**, I01/I02 | Estimated lifetimes and list prices,25 imputed end times; not invoice. Do not double-count TOTAL or add S3 costs again to the recorded grand total |

## Values that need a qualification before plotting

- **Filtered-model MSE sensitivity (Opus P1-1):** the table in the follow-up review may be
  reproduced as an attributed review table, but it does not supply numerical CI endpoints.
  Do not invent error bars for “just excludes zero,” and do not filter frozen OOF predictions
  and label that a reproduction of the filtered-model refits.
- **Historical 70–140× RRR slowdown:** no new matched-mean plot of this range. The verified
  final-campaign ratios and the explicitly selected historical mean ratios are available above.
- **FS-B extrapolated crossover:** an optional plot must separate measured points from a
  dashed extrapolation and label slope-only uncertainty. It is **H**, ledger R10, rather than
  an independently refitted projection in this audit.
- **Older Android/Rust/Spark studies:** use source-study figures only with explicit historical
  attribution and the ledger's H/U status. They are not added to the final-campaign measured series.
- **Three-campaign variability plots:** `tables/repro_headlines.csv` supplies
  `headline,run1,run2,run3`; normalize each run by that row's `run1` only. For
  `repro_variability_by_family.csv`, plot `median_cv` by `(kind,family,metric)`;
  this is descriptive spread, not a confidence interval. These are **A** sources.

## Mythos review and figure acceptance

Before figures are used in a manuscript, review each sidecar against the selected source rows,
check units and denominators, and confirm the caption includes the correct campaign,
configuration and verification level. Use separate output paths and preserve both original drafts
and any revised report figures. The audit is ready for independent numerical review; this document
does not claim that planned figures or sidecars have already been generated.
