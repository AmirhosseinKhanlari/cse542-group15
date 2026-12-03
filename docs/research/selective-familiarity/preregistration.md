# Preregistration: selective familiarity and conditional error prediction

**Frozen:** 2026-12-03, before any selective-familiarity metric was computed on the evaluation streams.
**Branch:** `research/selective-familiarity` (from `main` at `734c85c`).
**Status of the evidence:** exploratory. The evaluation streams were inspected in the earlier PSI + kNN and hybrid
experiments. No untouched partition exists in the repository. This register freezes the new analysis anyway, so that
the new metrics are not tuned after seeing their values. It does not upgrade the study to confirmatory.

The mathematical definitions, derivations and counterexamples are in the
[mathematical note](mathematical-note.md). The artifact audit is in [audit.md](audit.md).

## 0. Revision record (pre-evaluation)

This register was revised before any new evaluation metric was computed. The corrections are part of the frozen
analysis, not a post-hoc change:

- The conditional-independence proposition now allows randomised selection policies and proves optimality of a
  threshold on `P(E=1|U)` with randomised tie-breaking when the budget falls inside an atom of `U`.
- The held-out log-loss difference is no longer described as a lower bound on conditional mutual information. The
  decomposition into CMI plus the difference in model approximation errors is stated explicitly.
- Failure to demonstrate incremental value is separated from evidence of practical irrelevance, insufficient power,
  and model failure. The report does not infer `I(E;S|U)=0` from a negative experiment.
- The finite-sample enrichment discussion separates `O(1/n)` ratio bias (whose sign is not universally upward),
  low-coverage variance, and retrospective threshold-selection bias.
- Discrete familiarity scores are handled explicitly: deployable thresholds have attainable coverage, fixed-budget
  ranking splits ties with a label-independent key, and methods are compared at the same selected count.
- The counterexamples use exact population values where available, and the irrelevant-feature construction uses
  multiple differing features so that it is consistent with the binned Hamming distance.
- A label-prevalence audit at the frozen primary endpoint found `P(E=1)=0.8875`, so error enrichment is bounded by
  `1/P(E)=1.1268 < 1.5`; H1 is classified `INCONCLUSIVE (ceiling)` rather than as a negative result about familiarity.
  The endpoint and success criteria are unchanged.

## 1. Hypotheses and decision rules

### H1 — selective error enrichment

There is a practically useful unfamiliarity threshold, or familiar-tail threshold, at which classification errors
are materially enriched.

- **Primary endpoint:** S1 folds 0–4, evaluation-only rows on and after the injected onset day (`D20211013`), restricted
  to the fold's held-out applications and pooled across folds. This is the app-disjoint boundary: each application is
  evaluated in exactly the fold that never saw it, and no STREAM row is counted twice.
- **Deployable threshold policy (primary H1 policy):** for each fold, the threshold is the 0.90 quantile of that fold's
  `CAL` `d_1` (the unfamiliar tail). It is applied unchanged to `STREAM`. The realised STREAM coverage is reported.
  The policy is called **coverage-matched** if the realised coverage is in `[0.08, 0.12]`; otherwise it is reported as
  a coverage miss and the deployable-policy conclusion is `INCONCLUSIVE` for this nominal budget.
- **Matched-budget ranking (fair comparison across methods):** select exactly `m = round(0.10 * n)` rows per fold by
  `d_1`, using the frozen tie key. This is label-free and gives every method the same number of selected rows. It is
  labelled retrospective because the evaluation stream was inspected in earlier experiments.
- **Primary statistic:** error enrichment `R = P(E=1 | selected) / P(E=1)`.
- **Success:** `R >= 1.5`, the 95% cluster-bootstrap lower bound is `> 1.0`, and the selected tail contains at least 5%
  of all errors. For the deployable policy, the realised coverage must also be coverage-matched. All conditions must
  hold.
- **Practical-irrelevance bound:** if the one-sided 95% upper bound on `R` is below `1.5` with adequate support, the
  report says the enrichment is smaller than the pre-declared practical threshold for this tail. It does not say that
  no tail anywhere is enriched.
- **Secondary:** the full grid (100, 50, 25, 10, 5, 2, 1, 0.5%) for both tails, S0 all days, S1 pre-onset and the
  all-app post-onset population (per fold, as in the previous PSI + kNN analysis), and the matched-budget curve. These
  are exploratory and Holm-corrected within the secondary family.
- **Falsification:** `R` is not materially above 1 at the primary endpoint, or its CI includes 1, or the captured-error
  fraction is below 5%, or the result is composition-driven, or support is insufficient.

### H2 — conditional information beyond RF uncertainty

Familiarity carries information about classification errors after conditioning on RF uncertainty:
`P(E=1 | U, S) != P(E=1 | U)`, equivalently `I(E; S | U) > 0` in the population. The empirical question is whether a
`U+S` model predicts held-out errors better than a capacity-matched `U`-only model.

- **Primary endpoint:** same rows as H1. `U = 1 - max_probability`.
- **Models:** all models are fitted on `CAL` with the same L2-penalised logistic regression (`C=1.0`, `lbfgs`,
  `max_iter=2000`) and natural-cubic-spline bases. No hyperparameter is tuned on `STREAM`.
  - `U` only: 10 spline degrees of freedom on `U`;
  - `S` only: 10 spline degrees of freedom on `log1p(d_1)`;
  - `U + S`: 5 spline degrees of freedom on `U` plus 5 on `log1p(d_1)`, additive.
  - The capacity-matched primary contrast is `U+S` (10 df total) versus `U`-only (10 df total). The natural
    `U`-only 5-df model and a linear `U`-only model are reported as sensitivity baselines.
- **Primary metric:** held-out `Delta AUROC = AUROC(U+S) - AUROC(U)` for `E`.
- **Success:** `Delta AUROC >= 0.01` with a 95% paired cluster-bootstrap lower bound `> 0`; at least one of
  `Delta log-loss >= 0.005` nats/flow or `Delta Brier >= 0.001` also positive with its lower bound `> 0` after Holm;
  and conditional enrichment in the high-confidence stratum (`U <= 0.2`) is `>= 1.5` with lower bound `> 1.0`.
- **Empirical incremental predictive value:** the held-out log-loss, Brier and AUROC differences between the fitted
  models. This is a property of the fitted model classes on the evaluation population, not a lower bound on CMI.
- **Conditional mutual information:** reported separately as a stratified Miller–Madow estimator over CAL-calibrated
  `U` deciles × `S` quintiles, with a support check. **Post-freeze mathematical correction:** coarsening the
  conditioning variable can increase or decrease CMI; this estimand is not generally a bound on `I(E;S|U)`.
  The finite-sample estimate can be biased. It is not a decision statistic; the estimator and decision rule are unchanged.
- **Permutation diagnostic:** a within-`U`-bin permutation of `S_bin` is reported as a descriptive diagnostic. Its
  null is `E` independent of `S_bin` given `U_bin`, not `E` independent of `S` given `U`. It is not used for
  GO/NO-GO, and its p-value is labelled with the coarsened null.
- **Model diagnostics:** calibration intercept/slope, ECE (10 bins), overlap of `U` and `S` distributions between
  `CAL` and `STREAM`, solver convergence, and the sign of the `U+S` versus `U` difference. A model failure is reported
  as `INCONCLUSIVE (model failure)`, not as evidence of independence.
- **Falsification:** the combined model does not improve held-out error prediction at matched capacity, or the
  improvement is below the minimum practical size, or it disappears within uncertainty strata. If the one-sided 95%
  upper bound on `Delta AUROC` is below `0.01` and on `Delta log-loss` below `0.005` with adequate support and passing
  diagnostics, the report says the improvement is smaller than the practical threshold for the tested models. It does
  not say `I(E;S|U)=0`.

### H3 — operational utility

Selective familiarity improves an actionable decision at matched budget or matched false-alarm rate.

- **Gate:** H3 is run only if H1 or H2 passes its primary endpoint. If neither passes, C is not run and the report says
  "not run by gate"; this is a deliberate stop rule, not a missing experiment.
- **Primary endpoint (if admitted):** S1 post-onset batch-level drift detection at a 5% false-alarm rate calibrated on
  `CAL`. Compare `PSI + U + selective familiarity` against `PSI + U`. Selective familiarity is the share of flows in a
  batch above the CAL 0.99 quantile of `d_1` (a fixed threshold, not a per-batch aggregate).
- **Success:** detection recall improves by at least 0.05 with a 95% cluster-bootstrap lower bound `> 0`, and alarm
  precision does not fall by more than 0.05. Detection delay is reported; it may not increase by more than one batch.
- **Secondary:** PSI alone, PSI + unrestricted familiarity, PSI + selective familiarity, PSI + U, PSI + U + selective
  familiarity; batch sizes 500/1,000/2,000 flows; S0 worst-decile error batches as a secondary target.
- **Falsification:** no recall improvement at matched false-alarm rate, or the improvement is explained by alarm
  precision loss, or it vanishes across batch sizes/folds.

## 2. Data, splits and what is calibrated where

| Role | S0 | S1 |
| --- | --- | --- |
| Reference (`D_train` for `d_1`) | first 160,000 TRAIN rows | first 20,000 TRAIN rows |
| Error-model training / threshold calibration | CAL (Oct 7, 10) | CAL (Oct 7, 10), held-out apps excluded |
| Evaluation | STREAM (Oct 11–17), evaluation-only rows | STREAM (Oct 11–17), evaluation-only rows; primary post-onset and restricted to the fold's held-out apps |
| Primary drift target | none (natural drift; secondary worst-decile error batches) | post-onset day `D20211013` |

Rules:

- **Thresholds and error models see only `CAL`.** No threshold, spline knot, regularisation constant, or model
  coefficient is fitted on `STREAM` labels. A label-free score-quantile calibration on `STREAM` may be used only for
  the fixed-budget policy and is reported separately.
- **Discrete scores and attainable coverage.** `d_1` is a count with atoms. A deployable threshold's realised coverage
  is `P(S > tau)` (high tail) or `P(S < tau)` (low tail); the nominal coverage may be unattainable. The report gives
  the nominal target, the CAL coverage used to choose the threshold, the realised STREAM coverage, and the boundary
  tie-group size / selected fraction.
- **Ties are broken deterministically** by `hash64(20261203, row_uid)`, a splitmix64 key computed from the row
  identifier and the frozen seed. It never uses labels, predictions, probabilities or scores. The same key is used for
  both tails and across all methods. Selected-set invariance to input row order is tested. A sensitivity analysis with
  two additional hash seeds (20261204, 20261205) is reported for the primary selected sets; the primary result uses
  20261203.
- **Matched budgets.** Every selection comparison uses the same `m = round(c n)` and the same tie key. Deployable
  threshold policies are reported with their realised coverage and are not described as matched-budget unless the
  realised coverages agree within the pre-declared tolerance `[0.08, 0.12]` at the 10% point (and analogous
  tolerances at other coverages).
- **Evaluation-only rows only.** Label-eligible rows are excluded from every metric; they are the delayed-label
  population and are not an unbiased evaluation sample.
- **S1 clusters:** `APP` for the app-aware bootstrap on the app-disjoint pooled set (each app belongs to one fold), and
  `(fold, APP)` for the all-app sensitivity analysis. **S0 clusters:** contiguous 20-batch blocks stratified by day.
  The day-block bootstrap (7 days) is reported as a sensitivity analysis with a warning about few clusters.
- **Paired comparisons** use the same resampled clusters for both methods.
- **Bootstrap:** 2,000 resamples, seed 20261203, percentile 95% intervals. Holm–Bonferroni within each pre-declared
  family (primary H1 is one test; H2 has three model metrics; H3 has five detector contrasts). Secondary coverage
  grid results are Holm-corrected and labelled exploratory.
- **Minimum support:** a selected set with fewer than 50 evaluation-only rows or fewer than 10 errors is reported as
  `insufficient` rather than as a ratio.
- **Composition check:** if pooled enrichment is at least 1.5 but the class-share-weighted within-class enrichment is
  below 1.2, the result is flagged as composition-driven and cannot by itself support GO. The same check is run for
  application composition.
- **Correlated flows.** Flows are not independent. Point estimates are descriptive; all uncertainty statements use the
  cluster bootstrap. Flow-level intervals are not reported as if they were independent draws.

### 2.1 Pre-evaluation feasibility check (2026-12-03)

After rebuilding the pinned workloads and before computing any selective-familiarity statistic, label prevalence was
measured at the frozen primary endpoint. The app-disjoint post-onset population contains 305,174 errors in 343,864
evaluation-only rows, so `pi = P(E=1) = 0.8875`. Because

```
R(tau) = P(E=1 | A_tau) / pi <= 1 / pi = 1.1268,
```

no threshold can reach the pre-declared practical enrichment of `R >= 1.5` at this endpoint. The primary H1 test is
therefore **structurally underpowered**: it is reported as `INCONCLUSIVE (ceiling)`, not as evidence that familiarity
carries no information about errors. The original endpoint, threshold and success criteria are unchanged.

This is a property of the endpoint's error prevalence, not of the familiarity score. The secondary endpoints (S0, S1
pre-onset and S1 all-app post-onset) and the familiar-tail results are reported as exploratory. They cannot by
themselves change the H1 decision, and a significant secondary result is not promoted to the primary endpoint after
the fact. H2 is unaffected: AUROC, log-loss and Brier comparisons do not require a non-degenerate error prevalence.
For the familiar tail, the reported ratio is `R(tau) = P(E=1 | S < tau) / P(E)`; values below one indicate error
depletion, and `1/R` is the depletion factor. H1's success criterion is stated for error enrichment in the unfamiliar
tail; familiar-tail depletion is descriptive unless a future register makes it co-primary.

The same saturation affects H2's conditional-enrichment component. In the pre-declared high-confidence stratum
`U <= 0.2`, the pooled primary endpoint contains 2,027 evaluation-only rows and 1,782 errors, so
`P(E=1 | U<=0.2) = 0.8791` and `R <= 1/0.8791 = 1.138 < 1.5`. The conditional-enrichment success condition is
therefore also unattainable at the frozen endpoint. H2's AUROC, log-loss and Brier contrasts remain estimable; they
are reported as exploratory evidence and cannot satisfy the frozen three-part success rule on their own. H2 is
classified `INCONCLUSIVE (ceiling)`, not as evidence for or against `I(E;S|U)=0`.

The numbers above are label-prevalence and support audits. They do not use `d_1`, a threshold, a selected set or any
selective-familiarity metric.

## 3. Metrics reported at every operating point

Experiment A:

- nominal and realised coverage, CAL coverage, selected `n`, population `n`;
- baseline error probability, selected error probability, enrichment and its CI;
- fraction of all errors captured, and the absolute number captured;
- class-specific error rates (true `CATEGORY`) and selected class shares versus population shares;
- application composition (number of apps, share of the largest app, entropy) and per-app error rates for apps with
  sufficient support;
- correct-versus-incorrect `d_1` distributions (median, IQR, 90th/99th percentiles);
- ROC and precision–recall curves, with the low-FPR region (FPR <= 0.05) shown separately;
- risk–coverage curves for the retained and rejected populations;
- deployable-threshold and matched-budget versions of the primary operating point, with tie-group diagnostics.

Experiment B:

- random, `S`, `U`, and `U+S` at identical `m`, with error capture and enrichment;
- held-out log loss, Brier, AUROC, AUPRC, calibration intercept/slope, ECE (10 bins);
- conditional enrichment within `U` deciles and within pre-declared high-confidence strata (`U <= 0.2`, `U <= 0.1`);
- overlap between the errors captured by `S` and by `U` (unique captures, Jaccard), and the characteristics of the
  errors that only `S` captures;
- class-conditional and app-conditional versions of the main contrasts;
- `delta_logloss` as empirical incremental predictive value, with its KL decomposition caveat;
- `cmi_stratified`, its support check, and the permutation diagnostic with the coarsened null;
- model diagnostics and the negative-result category.

## 4. Minimum practically meaningful improvements

| Hypothesis | Minimum practical effect | Why this value |
| --- | --- | --- |
| H1 | enrichment >= 1.5 and >= 5% of errors captured at <= 10% coverage | A 50% relative increase is large enough to change a monitoring/labeling decision; capturing fewer than 5% of errors is not operationally useful at a 10% budget |
| H2 | Delta AUROC >= 0.01; Delta log-loss >= 0.005 nats; Delta Brier >= 0.001; conditional enrichment >= 1.5 | The previous flow-level gap between `d_1` (AUROC ~0.7) and uncertainty (~0.9) is about 0.2; a 0.01 increment is the smallest change that could matter at a fixed budget. The log-loss/Brier thresholds are roughly 1% of the observed uncertainty-only loss |
| H3 | Delta recall >= 0.05 at 5% FAR; precision drop <= 0.05; delay increase <= 1 batch | A five-point recall gain is a realistic operational threshold; a larger precision loss or a one-batch delay would erase it |

A statistically significant result below these thresholds is reported as a negative operational result, not GO.

These are one-sided practical bounds. An upper confidence bound below the threshold is evidence that the effect is
smaller than the threshold **for the tested models and population**. It is not evidence that the population conditional
mutual information is zero.

## 5. Decision criteria

### 5.1 Result categories

The report classifies each primary hypothesis into one of four categories before assigning GO/CONDITIONAL GO/NO-GO:

1. **Incremental value demonstrated:** the success criteria hold, including the practical size and the conditional
   enrichment check.
2. **Improvement bounded below the practical threshold:** the one-sided 95% upper bound is below the pre-declared
   practical threshold, support is adequate, and model diagnostics pass. This is evidence of practical irrelevance for
   the tested models, not conditional independence.
3. **Insufficient power / inconclusive:** the CI includes both zero and the practical threshold, the minimum detectable
   effect exceeds the threshold, the population prevalence makes the practical effect mathematically unattainable,
   or support is insufficient.

The unattainable-effect case is reported as `INCONCLUSIVE (ceiling)` with the population bound. It is not grouped
with a failure to demonstrate incremental value.
4. **Model failure:** calibration, overlap, convergence, or stability diagnostics fail, or the `U+S` model is worse in a
   way consistent with overfitting. No conclusion about CMI is drawn.

### 5.2 Overall decision

- **GO:** H1 and H2 pass their primary endpoints on S1 post-onset; the direction replicates on S0; the composition
  check does not explain the result; and, if H3 is admitted, H3 passes. The effect must exceed the minimum practical
  sizes above.
- **CONDITIONAL GO:** exactly one of H1/H2 passes, or the effect is confined to a pre-declared, identifiable condition
  (for example the high-confidence stratum or one scenario), and H3 shows a matching operational benefit in that
  condition. The report must name the condition and the cost.
- **NO-GO:** neither H1 nor H2 passes, or the effect is below the minimum practical size, or it is composition-driven,
  or the operational comparison fails. If the practical-irrelevance bound holds, recommend removing familiarity from
  the adaptation pipeline (not from the retrieval-efficiency research line). The report must not say that conditional
  independence has been established.
- **INCONCLUSIVE:** support is insufficient (fewer than 50 selected rows or 10 errors at the primary endpoint), the
  bootstrap CI is too wide to distinguish the null from the practical threshold, the deployable policy misses its
  coverage tolerance, data integrity checks fail, the CAL refit cannot be reconciled with the recorded STREAM
  predictions, or a model-failure diagnostic fires.

## 6. What would change the conclusion

- A new, genuinely untouched evaluation period or dataset with the same workload contract would make a confirmatory
  test possible.
- A retrieval mechanism that answers only a radius/early-termination query at materially lower cost would change the
  systems conclusion, but not the statistical one; it is out of scope here.
- A different classifier or uncertainty representation could change H2; the register fixes the deployed RF and
  `U = 1 - max_probability` and does not search over alternatives.

## 7. Deviations and reporting

Any deviation from this register is reported in the final report with its reason and its effect on the conclusion. In
particular:

- if the CAL refit's STREAM predictions disagree materially with the recorded predictions, the primary H2 analysis is
  replaced by the pre-declared STREAM-only leave-one-day-out cross-fit, and this is labelled a deviation;
- if a workload cannot be rebuilt or a cell fails its hash/row-uid check, that workload is excluded and the report
  states the reduced support;
- if the deployable threshold misses its coverage tolerance, the report gives the realised coverage, labels the
  deployable-policy conclusion `INCONCLUSIVE`, and reports the matched-budget estimate separately;
- if H3 is not run because the gate failed, the report says "not run by gate" rather than "no effect";
- if a model-failure diagnostic fires, the report gives the diagnostic and says that the experiment cannot distinguish
  `I(E;S|U)=0` from a failure of the fitted model class.

## 8. Freeze record

- Preregistration text: this file.
- Revision record: section 0, written before any new evaluation metric was computed.
- Analysis code: `experiments/selective_familiarity/`.
- Configuration: `configs/research/selective_familiarity.json`.
- The SHA-256 of this file and the code commit are recorded in `docs/results/selective-familiarity/preregistration.json`
  at the first analysis commit.
