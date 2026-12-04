# Report-ready numerical reference ledger — 2026-12-04

Target: `research-closure-20261203` / `f7b6f0e1a245ba001c722eb277b13fe15460e348`.
Use with the [audit findings](2026-12-04-numerical-verification.md) and
[access assessment](2026-12-04-evidence-access.md).

## Reading the ledger

**Verification actually performed**

- **R**: recalculated/reconciled against hash-checked original attempt records or arrays.
- **P**: recalculated from preserved OOF predictions; no model refit.
- **A**: arithmetic or counts checked in a checksum-verified aggregate/per-run package or committed table;
  underlying raw trial/prediction reconstruction was not performed for that claim.
- **H**: historical compact summary or independent-review result inspected; not a new raw verification.
- **U**: not independently verified in this audit.

These are evidence levels, not pass/fail grades. A hash does not turn a summary into raw evidence.

**Paths and reproduction keys**

- **G** = `docs/results/tables/` in the target Git commit.
- **F** = `s3://cse542-g15/results/final-evaluation/v2/`.
- **C** = `s3://cse542-g15/results/reproducibility/comparison/`.
- **RAW** = `s3://cse542-g15/results/pipeline_runner/`. Per-run rows identify `run_id`,
  `job_id`, `s3_attempt_prefix`; append `files/results/<cell_id>/...` for pipeline artifacts
  or `files/results/out/...` for retrieval. Do not infer a raw job from a rounded number.
- **ME** = `docs/research/mse-evaluation/evidence/`; S3 copy at
  `s3://cse542-g15/results/research/mse-evaluation/run-20261203-local1/evidence/`.
- **AT** = `docs/research/adaptive-psi-trace-screen/evidence/`; S3 copy at
  `s3://cse542-g15/results/research/adaptive-psi/trace-run-20261203-local9/evidence/`.
- **PR** = `experiments/cesnet-tls22/evidence/` in Git.
- **Q** = run the [read-only audit script](numerical-audit-20261204/recompute.py) using the
  command in the [audit report](2026-12-04-numerical-verification.md#reproduce-this-audit-without-experiments).
  The stated JSON section in each row is the calculation output. Exact raw object SHA-256 values
  are indexed by S3 URI in [`calculations.json`](numerical-audit-20261204/calculations.json).
- **Arithmetic** commands below are formulas over the selected rows, not experiment commands.

**Execution provenance**

All cited Git tables are frozen at the audit target tag. Run-1 pipeline execution lineage is
`78cd301`; retrieval staging fix `18fd13d`; successful multi-host Spark fix `b9976e7`.
Use each F per-run row's `git_commit` for a specific cell. Reproductions use `dc335cc`
(`repro-launch-v2`). Adaptive trace execution is `5263069389d5f43ef8eb8f907be93068dc3cb345`,
register `f070f9587cbe761cda71beb86112807b742b00e4`. MSE execution is
`67f341bde933f204362ba06979f9b4b9aa24bac4`, pre-fit register `16f3e59`;
Opus sensitivity review is `2531395`. Historical M1–M3/M4-Q snapshot `eccd163`;
M4-M1 implementation `d39abf8`, results `6a320ca`. These provenance keys apply to the
corresponding row families below; a documentation commit is not an execution commit.

## Retrieval, construction, compression and feasibility

| ID / report-ready quantitative claim | Verified value and configuration | CSV/JSON selector and fields | Raw evidence / access | Calculation / status |
|---|---|---|---|---|
| R01 — 5M FS-A standalone qps | ck **659.2313**, ck-stream **676.9727**, plain **546.1207**, packed **115.5613**, rrr **8.8463**; 22 features, 3 repeats | G `retrieval_scaling.csv`: `experiment=R12,reference_rows=5000000,feature_set=A`, `qps_mean`; F `tables/per-run/retrieval_runs.csv` | RAW `final-retrieval-202611300321`, R12 jobs, `out/<arm>/record.json` query metrics; private raw | Mean of three recorded qps; Q `retrieval_means`. **R** |
| R02 — 5M FS-B standalone qps | ck **48.9897**, ck-stream **49.0593**, plain **75.9063**, packed **44.5900**, rrr **1.6360**; **110 recorded features**, 3 repeats | Same selectors, `feature_set=B`; `record.json.features` | Same RAW deployment | Mean; Q `retrieval_means`, `retrieval_raw_checks`. **R; D1 configuration-label discrepancy** |
| R03 — Streaming peak reduction | A **212.300/67.0333 = 3.1671×**; B **1051.5333/300.3333 = 3.5012×**, at 5M | G `retrieval_scaling.csv`, `peak_mib_mean`, ck/ck-stream | Attempt `out/summary.json` phase-peak measurements, linked to arm records; private raw | Ratio of means; Q `retrieval_means`. **R**. Peak over construction/loading/query phases, not 3× serving savings |
| R04 — Equal persistent size | ck = ck-stream: **61.4 MiB A; 290.9 MiB B** at 5M | Same rows, `persistent_mib_mean` | Same original arm summaries | Equality by feature set; Q `retrieval_means`. **R**, summary precision 0.1 MiB |
| R05 — RRR final slowdown | R12 fastest/RRR **44.036–76.526×**; R4 **83.970× A, 47.633× B** | G `retrieval_scaling.csv`, group by experiment/rows/feature set; `qps_mean,queries` | R12: RRR 200 queries, other arms 1,000; R4: all arms 800, 2M rows, four repeats | `max(mean_qps)/rrr_mean_qps`; Q `rrr_slowdown_ratios`. **R**. R4 is the matched-query comparison |
| R06 — RRR 5M peak | B **218.0667 MiB**, versus plain 333.1333 and packed 277.8: **34.54% / 21.50% lower** | G R12 5M B `peak_mib_mean` | Original attempt summaries | `1-rrr/baseline`; Q `retrieval_means`. **R**. MiB = 2²⁰ bytes |
| R07 — R3 5M FS-B cap frontier | 128 MiB: none; 256: RRR only; 512/1,024: all except ck; 2,048: all | G `retrieval_memory_caps.csv`: `reference_rows=5000000`, cap/arm/outcome fields; F retrieval per-run rows | RAW R3 jobs; nested arm records and summaries | Q `r3_status_counts`. **R**. Failure is an arm within a completed job |
| R08 — 2M packed boundary flip | At 128 MiB: killed/killed/completed in Runs 1/2/3 | G `repro_identity_failures.csv`; C `tables/comparison/tier_a_identity.csv`, packed/2M/B/cap128 status row | Three raw campaign attempts remain private; only Run-1 raw reconciled here | Compare recorded run1/run2/run3 strings. **A** for three-way result |
| R09 — FS-B qps convergence | ck-stream/packed: 447K **1.61/1.60/1.53**, 5M **1.10/1.08/1.13**, Runs 1/2/3 | G `r12_fsb_convergence.csv`, row count and run selectors; G `repro_headlines.csv` | C `tables/runs/`; private per-run tables | Ratio arithmetic on reported campaign means. **A** for all campaigns; Run 1 also R |
| R10 — ~9M projected parity | Reported projection ~9M, slope-only range 7.1–12.3M; **not a measured crossover** | G `r12_fsb_convergence.csv`; `experiments/repro_convergence.py`; `03-retrieval-and-mantis.md` projection section | Four measured sizes stop at 5M | Regression projection not repeated here. **H**; cite only as extrapolation |
| R11 — Color-class gate | Earlier 1M FS-B: **459 classes vs 448**, color/packed **1.0246061** (+2.46%); FS-A color/packed **0.7812905** | PR `m1_m3_20261127/stats.json`: `results`, `matrix=B_reference` or `A_reference`, `rows=1000000`, `threshold` | Committed compact measured statistics; staged matrices not in Git | Byte-ratio arithmetic; Q `prior_summary_arithmetic`. **A**. Do not generalize FS-B failure to A |
| R12 — Padding contribution | **24/28** duplicate-list merges reported padding-induced | PR `m1_m3_20261127/stats.json` merged classes; M1–M3 results explanation | Compact statistics in Git; original arrays outside Git | Classification of padding-induced merges not reconstructed here. **H** |
| R13 — M4-Q count/exactness | Summary totals **1,080 + 585 = 1,665**; smoke metadata plans another **20**, explaining reported **1,685** timed trials; 20 heap trials separate | PR `m4q_20261128/reports_{100k,1m}/summary.json`; `runs/smoke*meta.json` | Compact summaries committed; original timing trial JSONLs not all committed | Sum trial counts; smoke `arms×configs×reps`; Q `prior_summary_arithmetic`. **A** count reconciliation; **H** all-trial exactness |
| R14 — RRR byte savings, prior study | Whole file reduction: **44.47% A / 41.09% B**, `rrr_tokens` vs `plain_tokens`; payload savings slightly larger | PR `m4m1_20261128/report/summary.json`, `sizes`, `file_bytes` / `payload_bytes` | Committed summary and index hashes; actual index files outside Git | `1-compressed_bytes/plain_bytes`; Q `prior_summary_arithmetic`. **A** |
| R15 — Prior streaming + RRR RSS | Query VmHWM reduction **72.71% A / 77.66% B**; streaming explains **78.81% / 79.51%** of total reduction | Same summary, `query`, `ck/load/b1/tight`, `plain_tokens/heap/b1/tight`, `mantis/heap/b1/tight` | M4-M1 1M, Linux VM, different study from final AWS | `1-R/C`; `(C-P)/(C-R)`; Q `prior_summary_arithmetic.rrr_tradeoff`. **A** |
| R16 — Prior RRR time cost | Matched summary means plain/`rrr_classes`: **66.8–68.1× A**, **66.8–77.2× B**; historical prose says 70–140× under mixed-run baseline range | Same summary `query` tight/broad heap batch-1; M4-M1 §8 | Raw per-trial timing needed to verify broader upper bound | Q `prior_summary_arithmetic.rrr_tradeoff`; **A** for computed means, **H/U** for 140× endpoint; see D5 |
| R17 — Prior correctness/capacity | Summary records **208/208 votes**, **54/54 distance checks**; 1.75–1.8× capacity is extrapolated from 1M | Same `correctness`; M4-M1 report §§6–9 | Compact verification summary in Git; original query outputs outside Git | Counter inspection only, not rerunning oracle; **H**. No 10M measurement |

## Pipeline, memory budgets and distributed aggregation

| ID / claim | Verified value and configuration | Source selector | Raw evidence / access | Calculation / status |
|---|---|---|---|---|
| S01 — Ingestion throughput | Stream materialized **66,484.9869** vs raw **18,760.7704 flows/s**, **3.5438×**; five repeats each | G `e1_ingestion.csv`; F pipeline per-run `matrix=e1-ingestion`, ingestion strategy | RAW `final-systems-p0-202611300248`, `events.jsonl` P7 rows | Sum flows / (last end − first start), then mean repeats; Q `ingestion`. **R** |
| S02 — Ingestion amortization | **1.4189–1.5831 replays**, stream-to-stream by repeat; 56.2716 s construction | F per-run `ingestion_read_s`; G/F `e1_break_even.csv` build cost | Same E1 records; construction cost from published per-run analysis | Build / saved read seconds; Q `ingestion`. **A**, inputs preserved per-run; **D2 discrepancy** |
| S03 — FAISS pipeline penalty | R0 **29,900.8753**, Rk **993.3808 flows/s**, **30.10×** rate ratio; five repeats, S0 REF160K | G `e4_retrieval_overhead.csv`; per-run matrices `e4-retrieval-baseline` / `e4-retrieval` | RAW systems deployment, events and run records | Q `pipeline_group_means`; **R** rates. Passive recording, not a native-vs-FAISS comparison |
| S04 — Pipeline memory | R0 mean job peak **529.7742 MiB**, Rk **703.1891 MiB** | Same rows, `job_peak_memory_mib` | Per-run package has original job-envelope extraction | Average package per-run peaks; **A** for these two peak means |
| S05 — Forest capacity | 20×2048: **0.754965** [0.746257,0.763673]; 20×4096: **0.807476** [0.790421,0.824530]; 40×2048: **0.758878** [0.738217,0.779538] | G `e4b_capacity_quality.csv`; F pipeline rows `matrix=e4b-fixed-memory` by trees/leaves | RAW P1 `confusion_evaluation_only.npy`, three seeds per completed capacity | Mean ± t(.975,2)·sampleSD/√3; Q `capacity`. **R**; +0.052511 = **5.251 macro-F1 points**, not 5.251% relative |
| S06 — Forest refusal | 40×4096: **3/3 refused**, model-budget constraint 64 MiB; not proof that retrieval savings fund larger forests | G `memory_frontier_cells.csv`, capacity row; F pipeline outcome/reason | P1 attempts, budget envelopes and refusal records | Q `memory_envelopes` plus per-run refusal reasons; **R/A**. Refusal reason not an OOM |
| S07 — Pipeline cap frontier | B0/B1 lowest tested success **512 MiB**, B4 **1,024**, B3 **none ≤1,024**; TRAIN400K B3 **3 OOM at1,024** | G `memory_frontier_summary.csv` / `memory_frontier_cells.csv`; selectors by matrix/arm | Hash-checked job-outcome envelopes, 40 relevant cells | Q `memory_envelopes`; **R** outcome corroboration. No continuous minimum or other stream lengths implied |
| S08 — B3 transient diagnosis | Historical trace diagnosis: refit VmHWM **839→1,001 MiB**, versions 1–13; resident ~505–530 MiB | `02-systems.md`, B3 1,024-MiB failed attempt events | Partial failed-run event trace remains private/local | Not recomputed in this audit. **H**; “no leak” is a diagnosis of this trace, not a universal proof |
| S09 — Stream-length throughput/RSS | B0 at 250K/1M/4M: **72,042.7 / 78,816.1 / 80,261.1 flows/s**; process peaks **281.815 / 445.480 / 1,101.781 MiB** | G `e6_scalability.csv`; F `e6-scalability-b0-b1` | Original event throughput checked; process peaks from per-run table | Q `pipeline_group_means`; **R** throughput / **A** memory means. Not bounded in stream length |
| S10 — Instrumentation | Run1 L1 loss **6.70% B0 / 16.22% B1**; historical three-campaign range B0 2–8%, B1 12–16% | G `e7_instrumentation_overhead.csv`, `repro_headlines.csv`; F `e7-diagnostics` | Run1 event traces checked; other campaigns aggregated | `1-L1/L0`; Q group means. **R** Run1; **A** cross-campaign ranges |
| S11 — Spark gang scaling | 1+1 **3,764.662**, 1+3 **8,141.772 flows/s**; ratio **2.1627×**, executor efficiency **72.09%** | G `spark_scaling.csv`, successful deployment `final-spark-202611300500` | RAW two successful B1d attempts; `events.jsonl`, `psi.npy`, `predictions.npy` | Rate ratio /3 executors; Q `spark`. **R**. Both PSI and prediction arrays have identical hashes |
| S12 — Spark batch latency | 1+1 p50/p95 **1,300/1,363 ms**; 1+3 **596/661 ms**; 5,000-flow batches, one repeat | G `spark_scaling.csv`; `06-distributed-spark.md` | Per-run events available privately | Reported rounded latency summary inspected, not freshly percentile-recomputed here. **A/H**; not speedup over 500-flow B1 |

## Retraining, gate, alarms and inference

S1 workload map (full IDs in Q and G): fold0=`b516b5…`, fold1=`cf9fa2…`, fold2=`288e84…`,
fold3=`7422e8…`, fold4=`be1e9c…`. S0 retraining/B1 uses `66b484…`.
S0 passive Rk familiarity uses **`1a1109…`**, a different workload/reference configuration.

| ID / claim | Verified value and configuration | Source selector | Raw evidence / access | Calculation / status |
|---|---|---|---|---|
| T01 — Daily B2 gains | Folds0–4: **+0.047898,+0.041050,+0.026022,+0.031829,+0.030643** macro-F1; all five CIs >0; **six fits each** | G `e5_paired_differences.csv`, B2−B0; G `e5_retraining_activity.csv` | RAW retraining deployment; predictions, row IDs, labels and batch arrays | Q `paired_macro_f1_recomputed`, `e5_raw_activity`; **R**, one seed/fold |
| T02 — B3 vs frozen | Admitted folds0/1/3/4: **+0.003281,+0.048256,+0.023455,−0.012331** | Same table, B3−B0 | Same raw family | Q paired calculations. **R**; fold3 printed +0.024 is D3 rounding discrepancy |
| T03 — Fold4 harm CI | **−0.0123306 [−0.0171797,−0.0076891]** whole-stream macro-F1 | `arm_job_id=B3-78ed2c6f9987.9c5930c6fe`, baseline `B0-e89afa7f6f3d.468c8edb61` | Hash-checked arrays and pinned labels | 1,000 day-stratified batch resamples, seed0; Q paired calculations. **R**; distinct from tenure accuracy |
| T04 — S0 constrained-random contrast | Three `e5-trigger-s0` seed CIs all cross0 and stay above−0.01; points **+0.004191,−0.001708,+0.003573** | G paired table B3−B2r in this matrix; aggregate timing-variant claims in `e5_claims_timing_gate.csv` | Raw paired predictions/labels | Q paired calculations. **R** for these three; **A** for additional timing-variant claims. Non-inferiority ≠ superiority |
| T05 — Gate fits and deployments | Seven E5 B4 runs: **13 fitted candidates/run**, **1–2 deployed/run**; S1 actions: **5 accepted,28 regression,18 negligible,1 unconfirmed** | Raw `adaptation.update_log`, `training_rows>0`, `gate`; G activity tables | Original run.json, not “insufficient” summary counter alone | Q `e5_raw_activity`; **R** action counts. Recall-specific 25/28 veto classification remains prior-review evidence |
| T06 — Tenure safety count | **608 matched tenures**, **0 below−0.01 accuracy**, minimum **−0.00524123** | F `tables/per-run/e5_deployments.csv`, numeric `d_accuracy_vs_frozen`; G summary | Per-version aggregate table; all version-level predictions not recalculated | Q `tenure_table_counts`; **A** |
| T07 — B3 suspensions | S1 fold0 batch **507**, fold3 **941**, fold4 **216**; onset **602/667/676**; fits **4/7/2**; fold1 **14 fits**, no suspension | Raw `adaptation.policy.suspension`, `published_models`, `drift_evaluation` | B3 cells cf18…, cd08…,78ed…,583d… in final retraining deployment | Q `b3_details`, `e5_raw_activity`; **R**. Twice pre-onset; no isolated causal quality effect |
| T08 — Active B3 alarms | S0 seeds42/43/44: **749/2003,757/2003,798/2003 = 37.39%,37.79%,39.84%**; S1 pre-onset **261/602,167/581,241/667,306/676** | Original run alarm arrays/evaluation; AT active-context table | Original B3 run records | Q `b3_details`; counts/rates **R**. Combined alarms, not PSI-only or proven false positives |
| T09 — Passive S0 attribution | B1: **307 PSI,429 uncertainty,729 union/2003 =36.40%** | AT `signal_attribution.csv`; `B1-944e8f0bab43/events.jsonl` | Original B1 trace verified against attempt manifest | Q `passive_s0_b1`; **R**. Rk S0 is different:306/429/731, not a contradiction |
| T10 — Admission/oracle | HOLD rates folds0–4 **3.5%,1%,9%,3.5%,7%**; fold2 refused; B-orc one fit at onset+72; frozen gain about **0.005–0.008** | G `e5_claims_vs_frozen.csv`; raw `drift_admission`, `policy.oracle`, `update_log`; correction ledger | Relevant run records hashed; complete admission/label-release arithmetic not repeated | **A/H** for rates/oracle exposure; raw fit counts recorded. Not a full-future-label upper bound |
| T11 — S0 gated/ungated quality | B4 about **+0.001 macro-F1**, B4u about **+0.007** vs frozen; gated non-inferior, ungated superior under frozen all-seed rule | G `e5_claims_vs_frozen.csv`, S0 workload66b484…, metric `d_macro_f1` | Raw confusion matrices confirm per-run quality; full S0 paired intervals not rerun | **R** per-run quality, **A** interval/claim category |

## Familiarity, MSE and trace-only closure

| ID / claim | Verified value and configuration | Source selector | Raw evidence / access | Calculation / status |
|---|---|---|---|---|
| F01 — Primary S0 AUROC increment | **+0.0233102 [0.00847268,0.04210127]**, full vs PSI with uncertainty | G `psi_knn_contrast.csv`, S0, `with_maxprob=True`; ME OLS predictions | Preserved OOF predictions committed; original Rk inputs private | Day-block bootstrap of OOF AUROC difference,1,000,seed0; Q `s0_auroc_from_preserved_ols_predictions`. **P** |
| F02 — Primary S1 AUROC increment | Equal-fold **+0.00711689 [−0.000176799,0.015368064]** | G contrast rows for five S1 workloads and `all folds`, `with_maxprob=True` | Fold-level contrast values committed; raw fitting not repeated | Original sequential 1,000-draw fold-bootstrap RNG convention; Q `original_s1_auroc_fold_bootstrap`. **A**; D3 rounding |
| F03 — Flow novelty versus uncertainty | Six workloads: d1 **0.69137–0.73357**, uncertainty **0.88647–0.91360** AUROC | G `psi_knn_flow.csv`, `score=d1` or `1-max_probability` | Original Rk `predictions.npy`, `familiarity_d1.npy`, `max_probability.npy`, row IDs and workload labels | Evaluation-only ROC AUC; Q `flow_auroc_recomputed`. **R**; combined logistic model not refitted |
| F04 — OLS parity | **48/48** recorded published R²/AUROC checks pass; original maximum difference ~`4.3e-15` | ME `parity_checks.csv`; `metrics.csv`; G `psi_knn_batch.csv` | ME OOF predictions committed | Recomputed OLS metrics agree with ME metrics; parity file counted. **P/A**. The extra **36** no-uncertainty checks, max `2e-16`, are **H** from Opus |
| F05 — Frozen MSE decisions | **0/18** practical workload/estimator passes, **0/12** nonlinear passes; six workloads, three estimators | ME `decision_rules.csv`, full/PSI MSE, CI bounds, consistency counts, baseline flags | Committed metrics/predictions | Frozen logical conjunction reapplied to component fields; Q `mse`. **P/A**, no new fit |
| F06 — MSE size/integrity | **156,247 predictions**, **156 raw/clipped metric rows**; raw/clipped MSE,RMSE,MAE,R²,AUROC all reproduce | ME `predictions.csv.gz`, `metrics.csv`, source checksums | Complete OOF predictions in Git and S3 | Q `mse`; **P**; 13 model/set outputs per12,019 batches |
| F07 — S0 additive MSE | Full **0.0006855** vs PSI+uncertainty **0.0006981**, ~**1.8% reduction**; below5% practical threshold | ME metrics, `scenario=S0,estimator=ols,prediction_version=raw`, feature sets full/psi_uncertainty | Preserved OOF predictions | Mean squared residuals; Q recomputation. **P** |
| F08 — S1 raw MSE uncertainty | Equal-fold full−PSI 95% intervals: OLS **[−0.00117387,+0.00051514]**, interaction **[−2.379826,+0.0457615]**, RF **[−0.00006009,+0.00004875]** | ME `s1_equal_fold_comparisons.csv`, MSE full-vs-PSI rows | OOF predictions in Git | Shared calendar-day draws, within-fold batch means then unweighted fold mean; Q `mse.s1_equal_fold_ci95`. **P** |
| F09 — Interaction outliers/clipping | S1 folds2/3/4 full raw MSE ~**0.253/0.390/0.469**, clipped ~**0.00182/0.00136/0.00151** | ME metrics, `estimator=interaction_ols,feature_set=full`, raw vs clipped | OOF predictions in Git | Recomputed all156 rows; **P**. Clipping does not change frozen raw decision |
| F10 — Tiny-batch exclusions | Of **12,019 batches**, fewer than100/250/500 flows: **6/17/41** | Original six Rk `evaluation_batches.npz`, `rows` (not evaluation_rows) | Hash-checked arrays; row alignment separately verified | Count thresholds; Q `partial_batch_counts`. **R** |
| F11 — Filtered sensitivity | Opus reports ≥250/full500 S1 additive gain **5.5%**, borderline favorable CI,5/5 directions; one workload pass, fold3 **6.4%**; no nonlinear pass | Review `2026-12-03-followup-research-review.md` P1-1; MSE sensitivity table | Review narrative committed; filtered OOF arrays/CI endpoints not committed or located by this audit | **H**, no refit. Cutoffs post-hoc; frozen0/18,0/12 stand |
| F12 — MSE resources | **1058.84 s wall,1066.40 s CPU,328,056,832 B RSS** (~312.86 MiB) | ME `run_manifest.json.runtime` | Committed run summary | Field inspection / bytes÷2²⁰; **A**. Offline regression, not feature-acquisition cost |
| A01 — Adaptive S0 requests | Rolling8/10,0.5-day: seeds42/43/44 **6/5/4**, B3 **14**; occupancy **42.86/35.71/28.57%** | AT `policy_replay.csv`, selected policy, S0 | Checksummed simulated-replay output committed; raw input traces private | Requests / max_feasible; Q selected rows. **A**, simulated requests, not model refits |
| A02 — Adaptive S1 burden | Folds0/1/3/4 **14/12/12/12** simulated requests; occupancy **100/85.71/85.71/85.71%**; actual daily B2 **6 fits/fold** | AT selected S1 rows; original B2 `published_models` | Replay output + hashed original B2 records | Q selected rows and raw activity. **A/R**; fails S1 occupancy, no active trial justified |
| A03 — Adaptive response | Selected minus unsuspended B3 replay first request: folds0/1/3/4 **−93/−112/+24/+35 batches**; raw alarm delay0 | AT `s1_onset_response.csv`, selected policy; report onset table | Fixed passive-signal replay output committed | Subtract first eligible batches; **A**, no quality, no proof that earlier fits have enough useful labels |

## Costs, reproducibility and final tests

| ID / claim | Verified value and configuration | Source selector | Raw evidence / access | Calculation / status |
|---|---|---|---|---|
| I01 — Run1 AWS estimate | **26 instances,29.388346 node-hours,$2.421843** including ~$0.004661 S3 requests | F `tables/summary/aws_costs_instances.csv`, timestamps/rates; G/F `aws_costs_s3.csv` | CloudTrail/launch records not reaudited; package instance table private | Timestamp lifetime×listed hourly rate + request estimate; Q `costs`. **A**, not an invoice;25 ends imputed |
| I02 — Campaign cost total | Run1/2/3 **$2.422/$2.295/$2.533**, sum **$7.250**, plus ~$0.03 preflight → **~$7.28** | G `repro_costs.csv`; reproducibility report preflight note | Campaign cost tables, preflight historical record | Sum; **A** campaign totals, **H** preflight rounding |
| I03 — Audit inventory | **394 rows =218 ok+32 observed negatives+108 deferred+36 by-design**;32=21OOM+6refused+5blocked;15/15 identity checks | G `audit_status_counts.csv`, `audit_identity_checks.csv`; F `manifests/matrix_audit.csv` | Private per-job inventory; outcome records in RAW | Aggregate count arithmetic. **A**.349 unique pipeline cells+extra probe+44 retrieval rows |
| I04 — Three-way reproducibility | Strict identity **1255/1256**, model digests **175/175**, outcomes **250/250**, claims **96/96** | C `tables/comparison/tier_{a_identity,b_model,c_outcomes,e_claims}.csv` | Full comparison tables private; selected subsets committed | Boolean counts; Q `reproducibility`. **A**, not fresh three-campaign raw rehash |
| I05 — Performance variability | **3,395** comparisons; **298** flagged>25%; reported median memory deviation ~0.1%, host timing variation material | C tier_d table; G `repro_variability_by_family.csv` / `repro_performance_key.csv` | Full metrics private | Q counts; **A** counts, summary-level variability. “±15%” is not a maximum over every cell |
| I06 — Final full tests | **653 counted,32 skipped,621 non-skipped successes,0 failures/errors**,332.725s | Existing `research-closure-main-suite.log`; SHA-256 in audit report | Local historical log; excerpt and hash now in audit calculations | Read original result lines, no rerun; Q `closure_test_log`. **R** historical-log verification |
| I07 — Focused tests | Previously reported MSE14/14,adaptive6/6,standalone PSI20/20 | Opus follow-up review; closure session verification | Historical review/session output, not separate newly inspected full logs | **H**, not rerun in numerical audit |
| I08 — Closure publication | Adaptive18 objects; MSE22; create-only/readback recorded; original manifest preserved, publication config_path sanitized | Both Git publication manifests and `08-artifact-index.md` | Private research S3 prefixes above | Prior closure verification record inspected. **H** for upload procedure; this audit rechecks Git evidence, not every published object again |

## Older research claims: explicit verification limits

The historical research brief includes the following additional numbers. They are not elevated to
independent verification by their appearance in this ledger.

| Historical claim | Source / execution provenance | Evidence needed / status |
|---|---|---|
| Rust AWS **874 /1,018 exact**; tuned Rust **28–56× Spark** | `docs/research/EVIDENCE-INDEX.md`; `docs/developer/aws-rust.md`; implementations `9aa4742` / `615dcfc` | Private `s3://cse542-g15/results/rust_aws/rust_spark-1127-0250_20261127_025258/` and `rust-v3_spark-1128-1419_20261128_142155/`; not downloaded/recomputed here. **H/U** |
| Earlier Spark PSI **52/52**, cold4-worker **5.6×**, warmx8 **0.96×** | `docs/developer/aws-spark.md`, report snapshot `d23f7ca` | Separate development-window campaign; not final P2. **H/U** |
| Bounded replay **130 batches**, disk **3,551 MiB** vs memory **3,242 MiB** | `docs/developer/bounded-replay.md`, `29dab8f` | Historical local run traces; **H/U**, no memory saving demonstrated |
| Selfmite additions **+0.4/+0.5 recall points** | `docs/experiment-results/retraining-part-a.md`, `501df21` | Private/local capture evidence; **H/U**, not final CESNET drift |
| Android ΔPR-AUC **+0.0115 [0.0046,0.0182]**, capped Δlog-loss **−0.0038 [−0.0076,−0.0006]**, permutation **p=.010** | Android pilot `200163d`, `docs/research/EVIDENCE-INDEX.md`, compact pilot evidence | Original fold arrays not audited; **H/U**, exploratory and session-confounded |
| Android same-date overlap **28/32**, median **1.44 h** | Session report `fe8334e`, committed session-overlap summary | Metadata-only source; not rederived; **H/U**. No independent external validation |

For final-report primary evidence, favor R/P rows. A/H rows can be cited with their stated
provenance and limitations; U rows must not be described as verified by this audit.
