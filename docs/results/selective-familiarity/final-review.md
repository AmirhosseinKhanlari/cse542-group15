# Final review: selective familiarity

**Recommendation:** close familiarity as an adaptation-monitoring hypothesis for this course project. The formal
outcome remains **INCONCLUSIVE**: the frozen primary enrichment targets were unattainable because error prevalence
was too high, and the primary CAL-trained models transported poorly to STREAM. Nevertheless, the existing
comparisons are evidence against a practically meaningful incremental improvement over RF uncertainty in the
evaluated settings. This is not a claim of conditional independence or universal ineffectiveness of kNN.

All secondary findings below are exploratory and retrospective. This review uses the results committed in `2ee6a6c`;
it does not introduce new experiments or change success criteria.

## Comparison of existing results

`S` is familiarity-only ranking, `U` is raw RF uncertainty ranking, and `U+S` is the CAL-trained combined error
model. Budget entries are **error precision% / capture%**, ordered `S; U; U+S`; capture is the percentage of all
errors in that population selected. Model metrics compare capacity-matched U10 and U+S 5+5 models, so their ranking
need not exactly match raw `U`.

| Population; rows; RF error rate | S AUROC / AUPRC | U10 → U+S AUROC / AUPRC | U10 → U+S log loss / Brier | 10% budget: S; U; U+S | 5% budget: S; U; U+S | 1% budget: S; U; U+S |
|---|---|---|---|---|---|---|
| S0 natural drift; 498,937; 19.89% | 0.727 / 0.364 | 0.9088 / 0.6534 → 0.9093 / 0.6541 | 0.2914 / 0.0964 → 0.2907 / 0.0962 | 41.47 / 20.84; 70.42 / 35.40; 70.58 / 35.48 | 44.75 / 11.25; 75.10 / 18.88; 75.25 / 18.91 | 52.56 / 2.64; 80.10 / 4.03; 80.56 / 4.05 |
| S1 post-onset, all apps; 1,703,964; 31.47% | 0.725 / 0.486 | 0.8948 / 0.7443 → 0.8945 / 0.7426 | 0.4104 / 0.1366 → 0.4113 / 0.1369 | 51.64 / 16.41; 80.83 / 25.69; 80.62 / 25.62 | 54.75 / 8.70; 82.94 / 13.18; 82.70 / 13.14 | 61.54 / 1.96; 86.37 / 2.74; 86.26 / 2.74 |
| S1 pre-onset; 790,915; 16.78% | 0.699 / 0.286 | 0.9152 / 0.6345 → 0.9155 / 0.6345 | 0.2618 / 0.0858 → 0.2614 / 0.0857 | 32.21 / 19.19; 67.67 / 40.32; 67.67 / 40.33 | 35.40 / 10.55; 73.80 / 21.99; 73.87 / 22.01 | 41.13 / 2.45; 80.41 / 4.79; 80.23 / 4.78 |
| S1 post-onset, held-out apps (primary); 343,864; 88.75% | 0.476 / 0.884 | 0.5182 / 0.8950 → 0.5177 / 0.8942 | 1.0011 / 0.3368 → 1.0072 / 0.3385 | 88.23 / 9.94; 89.76 / 10.11; 89.63 / 10.10 | 88.43 / 4.98; 90.71 / 5.11; 90.29 / 5.09 | 87.78 / 0.99; 91.51 / 1.03; 90.72 / 1.02 |

Matched-budget rankings are retrospective, label-free selections, not deployable fixed thresholds. The S1 all-app
populations reuse applications across folds and are not independent replications.

### Incremental-model uncertainty

Existing 95% paired cluster-bootstrap intervals are below. Positive values favor U+S: AUROC difference is
`U+S − U`; loss improvements are `U − U+S`.

| Population | Δ AUROC | Log-loss improvement | Brier improvement |
|---|---:|---:|---:|
| S0 | +0.00049 [0.00038, 0.00061] | +0.00071 [0.00058, 0.00085] | +0.00022 [0.00017, 0.00028] |
| S1 post, all apps | −0.00022 [−0.00061, 0.00018] | −0.00090 [−0.00192, 0.00005] | −0.00024 [−0.00055, 0.00006] |
| S1 pre-onset | +0.00036 [0.00010, 0.00063] | +0.00040 [0.00007, 0.00075] | +0.00012 [0.000006, 0.00024] |
| S1 post, held-out apps | −0.00052 [−0.00300, 0.00172] | −0.00609 [−0.01072, −0.00166] | −0.00173 [−0.00321, −0.00036] |

The primary intervals use 2,000 resamples; secondary intervals use 500 and are descriptive, without validated
familywise correction. Incremental AUPRC confidence intervals were not previously computed. Even positive S0 and
pre-onset estimates are far below the registered practical thresholds of +0.01 AUROC, 0.005 log-loss improvement,
or 0.001 Brier improvement.

## High-confidence predictions and conditional usefulness

The existing conditional analysis selected the top 10% by familiarity within each confidence stratum. Capture is
relative to errors **within that stratum**.

- **S0:** `U ≤ 0.2`: 166,025 rows, baseline error 0.109%; selected precision 0.434%, capture 39.8% of 181 errors.
  `U ≤ 0.1`: 111,513 rows, only 2 errors; insufficient for inference.
- **S1 post-onset, all apps:** `U ≤ 0.2`: 530,041 rows, baseline error 0.437%; selected precision 1.426%, capture
  32.6%. `U ≤ 0.1`: 374,796 rows, baseline error 0.078%; selected precision 0.331%, capture 42.3%.
- **S1 pre-onset:** `U ≤ 0.2`: 291,579 rows, baseline error 0.109%; selected precision 0.298%, capture 27.3%.
  `U ≤ 0.1`: 197,425 rows, baseline error 0.0116%; selected precision 0.0608%, capture 52.2%, based on only
  12 selected errors.
- **S1 held-out apps:** `U ≤ 0.2`: 2,027 rows, baseline error 87.91%; selected precision 91.13%, capture 10.38%,
  enrichment 1.037 [0.743, 1.227]. `U ≤ 0.1`: 270 rows, baseline error 98.15%; only 27 selected rows, below the
  support minimum.

Familiarity identifies some confidently incorrect predictions in secondary populations, but relative enrichment
can look large when absolute error rate and selected precision are low. The existing results do not establish a
practically worthwhile net gain over uncertainty at a matched operational budget in these strata. Stratum-specific
AUROC, AUPRC, log loss, Brier, matched 5% and 1% results, and direct matched-budget U versus U+S contrasts were not
previously computed.

## Interpretation

- **Composition:** At the 10% budget, stored within-class and within-app enrichment summaries remain above one in S0
  and S1 all-app populations. This argues against a purely between-class or between-app explanation for marginal S
  enrichment, but does not establish incremental value conditional on U or rule out residual composition effects.
- **Prevalence:** The held-out-app error rate of 88.75% caps enrichment at 1.127, below the frozen 1.5 target. It
  also makes high AUPRC less impressive in isolation.
- **Capacity:** The primary model comparison matches nominal capacity—10 spline columns for U versus 5+5 for U+S.
  This reduces, but does not eliminate, model-specification concerns.
- **Calibration and shift:** On held-out apps, combined-model ECE is 0.440 and calibration slope is 0.066; CAL to
  STREAM score shift is substantial. The negative loss contrast concerns these fitted models under shift, not proof
  that familiarity contains no conditional information.
- **Consistency:** Small positive model gains appear in S0 and S1 pre-onset; pooled S1 post-onset contrasts are
  negative. Per-fold incremental outcome metrics are unavailable, so pooled findings cannot establish fold
  replication.

## Final research recommendation

1. **Practically meaningful incremental value?** No evaluated population demonstrates it under the registered
   model and effect-size criteria. High-confidence secondary strata are a narrower exploratory signal, not a
   validated matched-budget operational improvement.
2. **Another retrieval-optimization experiment?** Not justified for this familiarity-monitoring objective by these
   results. This does not apply to retrieval-efficiency research with a separate objective.
3. **RF uncertainty alone?** It is the more reasonable tested ranking signal: it captures substantially more errors
   than familiarity alone in broader populations and performs about as well as or better than the combined model at
   reported budgets. Deployment still requires calibration, cost and false-alarm validation.
4. **Previous PSI + kNN findings?** Flow-level results strengthen the earlier observation that uncertainty captures
   most predictive value available from `d₁`. They do not erase the previously observed small S0 batch-level
   PSI+kNN gain, establish a universal negative result for kNN, or constitute a negative result for **Experiment C**,
   which was not run by the registered gate.

Sources: [A/B results and limitations](README.md), [machine-readable model results](experiment_b.json), and
[prior PSI+kNN analysis](../05-psi-knn.md).
