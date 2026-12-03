# Selective familiarity: retrospective investigation

For the course-report comparison and closing recommendation, see the [final review](final-review.md).

**Overall decision: INCONCLUSIVE.** Both registered positive tests are blocked by error-rate ceilings at the
frozen primary endpoint; the deployable H1 threshold also misses its coverage tolerance and the H2 models
are severely miscalibrated on that population. This does not establish conditional independence or that
familiarity is never useful. No operational benefit has been established.

Experiments A and B are retrospective: the S0/S1 workloads were examined previously,
so this is not an untouched confirmatory test. Recorded STREAM predictions and distances are the primary inputs; CAL
model outputs were produced by an earlier local RF refit. No new workload, RF refit, retrieval run, or AWS deployment
was performed for this analysis.

## Frozen endpoint and Experiment A

The primary endpoint is the pooled S1 post-onset, evaluation-only, fold-held-out-app population: 343,864 rows and
305,174 errors, or 88.75%. Error enrichment cannot exceed `1 / 0.8875 = 1.127`; the frozen H1 target is 1.5.
Consequently H1 is **INCONCLUSIVE (ceiling)**, not evidence that the score contains no information.

At the nominal 10% unfamiliar-tail operating point:

| Policy | Realized coverage | Error enrichment | 95% app-bootstrap CI |
| --- | ---: | ---: | ---: |
| Per-fold CAL 90th-percentile threshold | 17.80% | 1.004 | 0.957–1.045 |
| Per-fold exact matched budget | 10.00% | 0.994 | 0.936–1.043 |

The deployable threshold misses its registered 8–12% coverage tolerance. The exact-budget comparison is
retrospective and must not be mistaken for a deployable threshold. `d_1` error AUROC is 0.476 on the primary
population. In exploratory all-app and S0 populations the 10%-budget enrichment is higher (1.64 S1 post-onset,
1.92 S1 pre-onset, and 2.08 S0); these are not independent confirmations or replacements for the endpoint.

The full grid and composition, score, ROC and PR summaries are in [experiment_a.json](experiment_a.json) and
[experiment_a_grid.csv](tables/experiment_a_grid.csv). The primary intervals use 2,000 app-cluster resamples;
secondary intervals currently use 500 resamples and are unadjusted descriptive intervals, not Holm-adjusted
familywise inference. The S0 implementation resamples 20-batch day-contained blocks, but does not separately
stratify draws within each day. A [seven-day bootstrap sensitivity](s0_day_sensitivity.json) gives a 10%-budget
enrichment interval of 1.994–2.258, but seven clusters are few. Interpret intervals and secondary comparisons
accordingly. At the primary matched budget, the two extra tie seeds yield enrichment 0.9941
and 0.9944 versus 0.9942 for the primary seed; see [tie-seed sensitivity](tie_seed_sensitivity.json).
The [matched-budget figure](figures/enrichment.png) shows both primary and exploratory populations.

## Experiment B: incremental prediction beyond uncertainty

**H2: INCONCLUSIVE (ceiling), with a serious model-transport diagnostic.** In the preregistered
`U <= 0.2` stratum there are 2,027 rows and 1,782 errors, so enrichment cannot exceed 1.138, below the 1.5
success threshold. The retrospective top-10%-by-`S` subset contains 203 rows, with enrichment 1.037 and a
descriptive app-bootstrap interval 0.743–1.227 (487 valid out of 500 resamples). At `U <= 0.1`, only 27 rows
are selected, below the 50-row support minimum, so no interval is reported.

The primary CAL-fitted 10-column `U` model and the 5+5-column `U+S` model yield:

| Held-out metric | U only | U + S | Improvement (95% paired app CI) |
| --- | ---: | ---: | ---: |
| AUROC | 0.51823 | 0.51771 | -0.00052 (-0.00300, 0.00172) |
| Log loss | 1.00112 | 1.00721 | -0.00609 (-0.01072, -0.00166) |
| Brier | 0.33678 | 0.33851 | -0.00173 (-0.00321, -0.00036) |

Improvement means `U+S minus U` for AUROC and `U minus U+S` for losses. The combined model was worse on
the observed primary losses, not an operationally meaningful improvement. Its ECE is 0.440 and calibration
slope 0.066; the U-only ECE is 0.438 and slope 0.068. CAL-to-primary KS statistics are 0.579 for `U` and
0.408 for `log1p(S)`. All solvers converged, but convergence does not cure distribution shift. These severe
calibration and overlap diagnostics are consistent with model-transport failure and limit what a negative
model comparison can say about information in the signal.

At the same per-fold 10% budget, random, `S`, `U`, and the fitted `U+S` model capture respectively 9.98%,
9.94%, 10.11%, and 10.10% of primary errors. `S` catches 26,985 errors not selected by `U`, but `U` catches
27,510 not selected by `S`; this is set overlap, not evidence of a net gain at the same budget.
Secondary S0 and S1 pre-onset model AUROC gains are +0.00049 and +0.00036, respectively, far below the
registered +0.01 practical threshold, regardless of apparent statistical significance.

The descriptive Miller–Madow estimate for the **coarsened** primary variables is 0.00252 nats, using 99.92%
of rows. The within-bin permutation diagnostic is 1/201; row-level exchangeability is doubtful for correlated
flows and the conditioning is coarsened, so it is not valid evidence about continuous `I(E;S|U)` or a decision
statistic. The printed bootstrap sign fractions and their Holm transformations in the machine data are
**exploratory diagnostics**, not calibrated null-test p-values. The secondary grid has no validated
Holm-adjusted familywise conclusions. The primary model intervals use 2,000 paired app-cluster resamples;
conditional and selection intervals use at most 500 rather than the registered 2,000. These deviations,
and the 500-replicate secondary intervals, limit inference rather than changing the frozen success criteria.
All model and selection details are in [experiment_b.json](experiment_b.json), with
[model](tables/experiment_b_models.csv), [selection](tables/experiment_b_selection.csv), and
[conditional](tables/experiment_b_conditional.csv) tables.

## Experiment C gate and scope

**C was not run by the registered gate:** neither H1 nor H2 passes its frozen primary success conditions.
This is not a negative measured result for PSI plus selective familiarity. No new PSI experiment or AWS
resources were launched. The study does not justify removing familiarity from other use cases, changing
production behavior, or claiming conditional independence.

## Verification and limitations

The targeted selective tests passed (25 tests), as did the standalone PSI detector suite (20 tests). The full
suite ran 656 tests and failed with 2 failures, 76 errors and 22 skips; failures include Rust distributed worker
backend mismatches (`Ck`, `Dk`, `Bw`, and `Mt`), a Rust parity test, and executable-bit checks. They are outside
the selective analysis; no attempt was made to alter teammate detector or Rust implementations.

Local CAL RF outputs were generated in earlier work with the same recorded model settings but are not bitwise
identical to the recorded Linux STREAM model. Recorded STREAM predictions remain primary. On S0 and S1 fold 0,
local-versus-recorded prediction agreement was about 98%, with similar aggregate error and uncertainty ranking;
this check is not proof of equivalence for all folds. Exact recorded distances were checked on samples in the audit.
The lack of an untouched partition, CAL/STREAM transport shift, clustered dependence, secondary inference
limitations, and support-limited strata preclude a confirmatory or causal interpretation.

## Mathematical correction

Coarsening the conditioning variable does not generally make conditional mutual information smaller. The
discretized estimate is a descriptive *different estimand*, not a lower bound on `I(E;S|U)`. See the corrected
[mathematical note](../../research/selective-familiarity/mathematical-note.md).

## Reproduction

The analysis requires the previously prepared local cache, pinned workloads and recorded final cells. It refuses to
regenerate missing CAL data when the cache is absent:

```bash
.venv/bin/python -m experiments.selective_familiarity.run --root "$CACHE_ROOT" \
  --out "$NEW_OUTPUT_DIR" --experiment A
.venv/bin/python -m experiments.selective_familiarity.run --root "$CACHE_ROOT" \
  --out "$NEW_OUTPUT_DIR" --experiment B
```

Use a fresh output directory. Paths and artifact provenance are documented in the
[audit](../../research/selective-familiarity/audit.md); the parent commit recorded in the output does not include
the then-uncommitted analysis code. The intended frozen protocol is the
[preregistration](../../research/selective-familiarity/preregistration.md), with explicit post-freeze corrections.
