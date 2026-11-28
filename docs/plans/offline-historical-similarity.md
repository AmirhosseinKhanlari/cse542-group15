# Offline historical similarity for Android adware RF (plan and frozen protocol)

**Status (2026-11-28):** Phase 0 and the Phase 1 pilot are complete. Results are in [`experiments/android-historical-similarity/RESULTS.md`](../../experiments/android-historical-similarity/RESULTS.md). A full out-of-fold (OOF) run over the same 579 apps is **not planned** (RESULTS.md §10). **Approved next steps (2026-11-28), in order:** a recording-session overlap analysis; a training-only freeze of the complete pipeline; owner review of the frozen protocol and the overlap analysis; then **one** disclosed exploratory check on the detector-calibration group ([draft protocol P18–P30](../../experiments/android-historical-similarity/EXTERNAL-CHECK-PROTOCOL.md)). The RF stays unchanged and similarity remains an optional offline auxiliary score through the existing P11 combiner; no new combiner, classifier or TAGE; separate from PSI and retraining. **Recording-session confound:** 28 of the pilot's 32 held-out adware apps share a recording day with a same-family reference app (median 1.44 h); no session identifiers exist in the data. The pilot's ML findings are **exploratory**. The lift gain depends on the per-app cap and is not significant for PR-AUC, and the training data contain only nine adware families. The main ML experiment keeps the uncompressed exact backend; compressed RRR is limited to the memory-equivalence check (P16).

**Research question:** can exact historical similarity across *independent applications* add predictive information to a Random Forest for **offline** network-traffic classification?

**Contributions:**
- **Systems part (project track A):** memory-efficient exact categorical per-app maximum retrieval. It stands on its own, whatever the classification outcome.
- **Auxiliary-score question (project track C, exploratory):** tested here and possibly negative.

**Not claimed:**
- real-time serving;
- a novel classifier;
- the CQF/MST parts of Mantis, LSH or TAGE.

## Repository facts this plan relies on (checked 2026-11-28)

| Fact | Source |
| --- | --- |
| Cleaned sorted dataset: 1,618,102 flows, 57 numeric features (`pipeline.partitioning.FEATURE_COLUMNS`), label `y` (1 = adware) | `data-cleaning/output/flows_sorted.parquet` (shared checkout, Git-ignored); `docs/developer/classifier.md` |
| Baseline RF: `RandomForestClassifier(n_estimators=100, random_state=42)` with all other options at their defaults, float32 features, no imputation or scaling (NaN/inf rejected) | `pipeline/classifier.py` |
| Baseline numbers: 485,936 flows / 579 apps training; 1,132,166 / 1,225 replay; 75.05 / 53.44 / 33.06 / 40.85% (accuracy / precision / recall / F1 at the default rule P(adware) > 0.5) | `results/app_disjoint_summary.json`, `classifier.md` |
| **The 1,132,166-flow replay is v1 replay.** It contains all 310 captures reserved since 2026-11-20 as the final test | `docs/data/app-groups.md`. The reserve guard blocks these reads, and `CSE542_ALLOW_FINAL_TEST` is **not** used here |
| Training group (v1 = v2 = v3): 579 captures from 574 packages; **only 32 adware captures** (9 families); 547 benign | `splits/app_groups_v3.json` |
| scikit-learn 1.7.2. With `bootstrap=True`, each tree draws `n_samples` indices **uniformly**, and `sample_weight` multiplies the per-row draw counts. `max_samples=int(n_samples)` draws exactly what `None` draws | `sklearn/ensemble/_forest.py` (`_parallel_build_trees`, `_get_n_samples_bootstrap`) |

## Frozen protocol (fixed before any held-out label is examined)

| # | Decision |
| --- | --- |
| P1 | **App** = capture (`app_id`). This is the unit of retrieval aggregation and of every app-level metric. **Folds are grouped by package** (`pipeline.app_groups.package_id`), so the 5 packages with two training captures never span reference and query |
| P2 | **Primary evaluation:** app-grouped CV within the 579 training captures. 5 outer folds; 4 inner folds inside each outer-training set. Stratified by class at package level: within each class, packages are sorted by `sha256("{seed}:{package}")` and assigned round-robin. Seed `20261128`; inner seed `20261128-inner-{o}`. **v3 replay** is **not** used for this question: it has had at least 14 earlier label-reading analyses, and all 18 of its known-family adware captures share a recording day with a same-family training capture (median 1.28 h). *(Amended 2026-11-28; the original text allowed it as a disclosed supplementary check.)* |
| P3 | **RF:** the baseline settings above, with `n_jobs=4` (per-tree seeds don't depend on `n_jobs`; Phase 0 checks this on a small forest). **App-weighted control (exactly one):** `w_i = 1/n_flows(app_i)`, normalized to mean 1, `max_samples = n_train` (an integer equal to the unweighted draw count), everything else unchanged |
| P4 | **Isolation:** for every fold, the retrieval reference holds exactly the flows of the apps that trained that fold's RF; queries come only from held-out apps. Inner folds are app- (package-) disjoint. Outer: RF on all outer-training apps, reference = exactly those apps, queries only from the outer held-out apps |
| P5 | **Quantization:** `drift_detection.drift_psi.fit_reference` decile edges, fitted on the fold's reference flows only. `bin_indices` for reference and queries (−1 = NaN/inf = missing). Constant features are dropped by `fit_reference`, so the binned width F' ≤ 57 |
| P6 | **Similarity:** `S(q,x) = M/V`. M = features with equal bins among those valid in both; V = features valid in both; undefined when V = 0. `s_a(q) = max_x∈a S(q,x)`, and NaN if no row of `a` has a valid comparison |
| P7 | **Size-bias control:** deduplicate exact `(app_id, binned vector)` pairs. Report each app's distinct-vector count `d_a`. **Cap C = ⌊Q₀.₁₀(d_a)⌋** over the fold's reference apps (NumPy default linear quantile, minimum 1), computed from reference data only. Apps with `d_a < C` are **ineligible**. An eligible app keeps the C vectors with the smallest `sha256("{seed}|{app_id}|{vector bytes}")`. **Sensitivity:** uncapped (all distinct vectors, all apps eligible). If the cap excludes many apps of one class, that is reported, not re-tuned |
| P8 | **Lift (primary feature):** `π_A = n_A/(n_A+n_B)` over eligible reference apps. `k_A`, `k_B` = eligible adware / benign apps with `s_a(q) ≥ τ`. `p̃ = (k_A + α·π_A)/(k_A + k_B + α)`, α = 1, `L = logit(p̃) − logit(π_A)`. Zero matches give L = 0 exactly. Record `k_A, k_B, n_A, n_B, L`. No top-k features |
| P9 | **τ** ∈ {0.50, 0.55, …, 1.00}, chosen on inner data only. Criterion: the weighted log-loss of Model 2 under CV with the 4 inner folds as groups; ties go to the larger τ |
| P10 | **Global control:** `S_global(q) = max` over eligible capped reference apps. Report the fraction equal to 1.0, the number of distinct values, tie frequency (queries whose maximum is attained by ≥ 2 apps) and the fraction with no valid comparison |
| P11 | **Combiner:** L2 logistic regression (C = 1.0, lbfgs). Fixed cubic B-spline basis on `z = logit(clip(P_RF, 0.005, 0.995))`: 6 uniform knots on [logit 0.005, logit 0.995]. Model 0 = spline; Model 1 = spline + S_global; Model 2 = spline + L. Extra features are standardized with the inner-training mean and SD. Fit on cross-fitted inner rows, with pilot design weights (P14) normalized to mean 1; evaluate on outer held-out queries. No model search |
| P12 | **Threshold-lowering control:** the RF decision is `P_RF > 0.5`. The lift rescue flags RF-benign flows with `p_M2 > 0.5`. The threshold rescue flags RF-benign flows with `P_RF > t'`, where t' is the lowest RF threshold whose **inner** extra-FP rate does not exceed the lift rescue's inner extra-FP rate. Outer report: TPs recovered, extra FPs, recovered FNs per FP, recall at that cost, and the per-app distribution of recovered FNs. A second, curve-level comparison gives the recall of Models 0/1/2 at the inner-matched FPR of RF@0.5 |
| P13 | **Permutation control:** 100 deterministic shuffles (`numpy.random.default_rng([20261128, p])`) of the eligible reference-app labels, class counts preserved, in every fold reference independently. Recompute k, L, τ and Model 2 from the **stored** per-app maxima (no retrieval reruns). Statistic: outer ΔLogLoss and ΔPR-AUC (Model 2 − Model 0); `p = (1 + #{null ≥ observed})/101` |
| P14 | **Pilot sampling:** 2,000 outer queries per outer fold (10,000 total) and 1,000 inner queries per inner fold (20,000 total). Class allocation is proportional to the fold's class flow shares; within a class the allocation is equal per app (capped by app size, remainder redistributed), and flows within an app are chosen by smallest `sha256` key. Design weight = `n_flows(app)/n_sampled(app)`. Flow-level metrics are design-weighted (estimates of the full held-out population) |
| P15 | **Metrics:** PR-AUC (average precision), log-loss, Brier score, recall at precision ≥ 0.80, recall at matched FP cost. App-level (decision 0.5): macro adware-app recall, app detection rate (adware apps with recall ≥ 0.5), mean benign-app FPR, and the distribution of recovered FNs over apps. 95% CIs from 1,000 **app-cluster bootstrap** replicates, resampling held-out apps with replacement within class |
| P16 | **Backends:** exhaustive exact per-app maxima (no k-stop; a global top-k can miss an app's maximum). Uncompressed backend: Rust plain bitmap (`mantis.rs` `Layout::Plain`, `IndexView::app_max_batched`). Compressed backend (`Layout::Rrr`, `Grouping::Classes`, the M4-M1 class-grouped RRR) **only** on outer fold 0 of the pilot, checked for identical maxima and lift. NumPy oracle in the tests. The Rust kernel needs complete references (true for this dataset), and the NumPy path handles missing values |
| P17 | **Memory admission:** the repository rule from `experiments/benchmark_flow_retrieval.guard`: a 4 GiB host reserve plus the stage's own estimate, i.e. 4.5 GiB for retrieval stages and 5.5 GiB before each RF stage (the documented full-baseline peak is 1.57 GiB). Waits up to 10 min, then refuses |

## Implementation checklist

- [x] Repository inspection (above).
- [x] Branch `experiment/offline-historical-similarity` from `6a320ca` (M4-M1, untouched).
- [x] Rust: `IndexView::app_max_batched` and `mantis_bench appmax`; `tests/appmax.rs` checks it against brute force across plain, RRR and class-grouped layouts, heap and mmap, batch sizes, empty apps and multi-chunk references.
- [x] `experiments/android-historical-similarity/hsim/`: data loading with guard checks; folds; reference build (bins, dedup, cap); similarity (NumPy oracle + Rust); lift, permutation and global control; spline combiner; metrics and bootstrap; threshold control.
- [x] Tests 1–17 (`experiments/android-historical-similarity/tests/`).
- [x] Phase 0: artifact verification, RF reproduction against the saved model, sklearn inspection, app-weight statistics. **Outcome:** the saved metrics are verified from their per-batch records. The retrained RF has the same data hash, seeds, bootstrap and first 2,489 nodes of tree 0, but it is **not bit-identical**: a deep near-tie is resolved differently (AP 0.3665 vs 0.3666 and 97.4% decision agreement on validation flows). Evidence: `experiments/android-historical-similarity/evidence/phase0_20261128/`.
- [x] Pilot (10K outer queries) including the compressed-vs-uncompressed check, memory and runtime, and a full-OOF cost estimate (2026-11-28; `evidence/pilot_20261128/`).
- [x] RESULTS.md report items 1–10.
- [–] Full OOF over the same 579 apps: **not planned** (decided 2026-11-28).
- [x] Recording-session overlap analysis (`scripts/session_overlap.py`, metadata only; [tables](../../experiments/android-historical-similarity/evidence/freeze_20261128/session_overlap.md)).
- [ ] Training-only freeze (P18–P30) and freeze-manifest commit; owner review.
- [ ] One detector-calibration external exploratory check. *(Earlier text:* Full OOF run: **not launched.** It waits for a team decision.*)* The pilot suggests adding independent adware apps rather than running a full OOF over the same 579 apps, and the analysis needs a memory-bounded rewrite first (RESULTS.md §10).
