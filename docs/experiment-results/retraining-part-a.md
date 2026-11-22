# E2 Part A results: Selfmite retraining ladder

Results of the [preregistered Part A](../developer/retraining-part-a.md). Add a new dated section for each run; do not overwrite earlier ones. **Everything is exploratory:** Selfmite is one recording session (2 replay captures), so flows are not independent units and there are no flow-level confidence intervals. Evidence comes from replication across the two captures and reboot phases, the seed noise band, and the preregistered effect size.

## 2026-11-21: first locked run (macOS ARM64)

**Run:** `results/e2_part_a_20261121_mac/`. It was started from commit `418341e` with the preregistration locked (`locked: true`). The snapshot's dirty flag is set only because of uncommitted documentation edits; source-file hashes are recorded.

**Environment:** macOS 15.8.3 arm64, 8 cores, 16 GB; Python 3.12.0, numpy 1.26.4, scikit-learn 1.7.2, scipy 1.15.2, pandas 2.3.3, pyarrow 23.0.1, joblib 1.5.2.

**Inputs:**

- dataset `a104b8b5…`;
- frozen model `1a668fc2…`;
- populations `0fbab43d…`;
- seeds 42, 7, 1.

**Cost:**

- 50.7 min wall clock (`/usr/bin/time`);
- 30 full RF refits at 62–75 s each, and 8 CL fits at 1–4 s;
- peak resident memory 2.58 GB (3.21 GB peak footprint).

**Reproduction:** `python3 -m experiments.retraining_part_a report results/e2_part_a_20261121_mac` regenerates `report.md` identically from the saved predictions and masks.

**Read-off.** Every Δ is an arm minus its seed-matched Mac baseline refit, in percentage points of recall at FPR\*, averaged over seeds.

- FPR\* is 37.2%: the realized benign FPR of R0r_s42 on E_b (191,211 benign flows) at 0.20.
- The Mac baseline R0r_s42 is not bitwise equal to the Linux-trained forest, as expected. Its Selfmite recall at FPR\* (65.0% on A, 64.4% on B) is within 0.8 points of the Linux forest's.

### Summary of arms (primary test sets)

| Arm | Training change | Test set | Seeds | Δ recall at FPR\* | Δ non-twin | Noise range | Δ at FPR 0.10 | pAUC: baseline → arm | Known-family Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R3 A→B | + all of A, w = 20 (69,000 effective rows) | B | 3 | +0.4 | +0.1 | 1.1 | −0.1 | 0.552 → 0.553 | −0.7 |
| R3 B→A | + all of B, w = 20 (73,500) | A | 3 | +0.5 | +0.2 | 0.3 | −0.0 | 0.548 → 0.549 | −0.6 |
| R3 A→B, low dose | + all of A, w = 4.1 | B | 1 | +1.6 | +1.3 | 1.1 | +0.4 | 0.552 → 0.554 | −0.3 |
| R3 B→A, low dose | + all of B, w = 4.1 | A | 1 | +0.4 | +0.1 | 0.3 | +0.3 | 0.548 → 0.550 | +0.0 |
| R5 (Kemoge, different day) | + Kemoge, mass-matched | A / B | 3 | −0.6 / −0.2 | −0.7 / −0.3 | 0.3 / 1.1 | −0.5 / −0.6 | ≈ unchanged | −0.4 |
| R5′ (Shuanet, same morning) | + Shuanet, mass-matched | A / B | 3 | +0.2 / +0.3 | +0.0 / +0.1 | 0.3 / 1.1 | +0.0 / −0.0 | ≈ unchanged | −0.6 |
| R4a A | + A's train blocks, w = 20 | A test blocks, pre / post reboot | 3 | +0.5 / −0.5 | +0.1 / −0.5 | 5.9 / 2.3 | +0.4 / +0.2 | ≈ unchanged | −0.4 |
| R4a B | + B's train blocks, w = 20 | B test blocks, pre / post | 3 | −0.4 / −0.7 | −0.4 / −0.7 | 5.9 / 3.3 | +0.6 / −1.0 | ≈ unchanged | −0.2 |
| R4b A / B | + pre-reboot train blocks only | pre-reboot test blocks | 1 | −0.1 / +1.5 | −0.6 / +1.5 | 5.9 | +0.6 / +1.9 | ≈ unchanged | −0.1 |
| R4c A / B (leaky ceiling) | + random half of the capture, w = 20 | other half | 1 | +2.8 / +3.0 | +2.4 / +3.0 | 0.7 / 1.6 | +5.2 / +2.0 | 0.551 → 0.568 / 0.552 → 0.563 | −0.6 / −0.7 |
| CL HistGB, within capture A / B | dedicated: ~1k Selfmite train-block flows vs 50k training benign | test blocks | 1 | −20.5 / −26.8 | same | – | −13.4 / −13.4 | 0.550 → 0.508 / 0.538 → 0.505 | (not comparable) |
| CL RF msl5, within capture A / B | as above | test blocks | 1 | −15.4 / −22.9 | same | – | −10.0 / −13.4 | 0.550 → 0.523 / 0.538 → 0.504 | (not comparable) |
| CL HistGB, cross capture A→B / B→A | dedicated: all of one capture vs 50k training benign | the other capture | 1 | +2.9 / +3.5 | same | 1.1 / 0.3 | +4.0 / +4.4 | 0.552 → 0.574 / 0.548 → 0.575 | (not comparable) |
| CL RF msl5, cross capture A→B / B→A | as above | the other capture | 1 | −0.3 / +3.2 | same | 1.1 / 0.3 | −0.2 / +1.3 | 0.552 → 0.555 / 0.548 → 0.557 | (not comparable) |

**Controls:**

- **Null controls** R0r (seed spread) and N0 (benign perturbation) differ by at most 1.9 points from their seed-matched baselines on any test set. The noise range runs from 0.3 points (A, whole capture) to 5.9 points (pre-reboot test blocks, 236 and 486 flows).
- **Benign2017 FPR** rises at most 0.3 points for any RF arm.
- **Exact twins** of test flows among the added rows are rare: at most 19 of 3,450–3,675 flows.

The full per-test-set table is in the run's `report.md`.

### Preregistered decisions

- **R3 (w = 20):** null in both directions; mean gain +0.4.
- **R5:** −0.4 (null). **R5′:** +0.2 (null).
- **R4a:** null in both phases of both captures (−0.7 to +0.5).
- **CL:** fails for both learners. pAUC falls relative to the baseline by 0.028–0.042 on the within-capture test blocks.
- **Verdict (partition rule): A, flow-level ambiguity.** No flags.

### Observed results, separated from interpretation

**Observed:**

1. **Extra Selfmite weight does not raise recall at matched FPR.** Adding a whole Selfmite capture at 20× weight, which is about 54% of the training adware mass, changes the other capture's recall by +0.4 and +0.5 points, against a 5-point effect size. The noise ranges are 1.1 points (B) and 0.3 points (A).
2. **Lower weight does no better.** At 4.1×: +1.6 and +0.4.
3. **Same-capture data at 20× does not help.** Training blocks interleaved with guard bands, from the same capture, changed recall by −0.7 to +0.5.
4. **Even the leaky upper bound gains little.** Random within-capture halves, where test flows sit next to training flows in time, gained only +2.8 and +3.0 points at FPR\*, and pAUC rose by about 0.01–0.02.
5. **The controls matched to R3 also gained nothing:** −0.4 for the different-day Kemoge control and +0.2 for the same-morning Shuanet control.
6. **Weighting costs known-family recall.** Weighted Selfmite additions lowered known-family recall by 0.3–0.7 points at the arm's FPR\* point.
7. **The within-capture dedicated learners scored far below the baseline.** The cross-capture HistGB, trained on 3.5× more Selfmite flows, gained +2.9 and +3.5 points and pAUC +0.022 and +0.027. That arm is descriptive only.
8. **Low-FPR discrimination of Selfmite is weak for every model.** Standardized pAUC at FPR ≤ 0.10 is 0.50–0.58, where 0.5 is chance.

**Interpretation:**

| Explanation | Status | Evidence |
| --- | --- | --- |
| **D** dilution | **Contradicted on Selfmite** | Up-weighting new labels to a mass comparable with the training adware did not repair Selfmite recall. The retraining null was not caused by the labels being swamped. |
| **S** session/environment lift | **Contradicted** (no lift to explain) | Neither R3 nor the same-morning control gained. |
| **G** generic mass / leaf flip | **Contradicted** | The mass-matched different-day control did not shift scores upward. |
| **K** capture-specific signal | **Contradicted** | Same-capture interleaved training did not help either. |
| **A** flow-level ambiguity | **Supported (the preregistered verdict), not proven** | The strongest evidence is from the RF arms: no Selfmite data, same-capture or not, heavily weighted, moves recall at FPR\* by 5 points, and even the leaky random split adds only about 3. This is consistent with many missed Selfmite flows being indistinguishable from benign flows for this feature set and forest. It does not show they are indistinguishable for every learner or feature set. But the CL "ceiling" was weaker than the baseline (1k positives and 50k benign, against the baseline's 486k-row training set), so CL failing adds little. |
| **L** learner limit | **Not excluded; weakly informative** | The preregistered CL test failed, but it did not test a strong alternative learner. The descriptive cross-capture HistGB gain (+3 points) is below the effect size, but hints that a different learner with more positives might help modestly. Exploratory only. |

**Scope.** These are statements about one Selfmite recording session, the 57 CICFlowMeter features, Random Forests, and the two dedicated learners tried. They do not show that flow features can never detect new adware, or that other families behave the same way.

### What this means

- **For the retraining question (E2):**
  - On this session, dilution does not explain the small Selfmite effect of full retraining (+1.3 at matched FPR in Stage 0). Weighting new labels is not a promising candidate-training strategy for this case. It also costs some known-family recall.
  - Under the preregistered stopping rule, Part A permits **no follow-up update-rule arm**. Weighted re-runs of steps 1 and 2 were allowed only after outcome D, and R6 only after outcome L.
- **For the validation-gated design ([roadmap](../project-roadmap.md)):**
  - For an unseen family like Selfmite, retraining candidates should be expected to show little or no gain at matched benign FPR. A gate should reject them rather than deploy them.
  - Stage 0 showed full retraining does give modest gains on known families (+1 to +3.5 points at matched FPR), so a gate has something to accept there.
- **For E1:** if flow-level ambiguity holds, application-level aggregation becomes more relevant. E1 stays optional and confound-prone ([roadmap](../project-roadmap.md#e1-application-level-aggregation-optional)).
- **Not run:** Part B (Feiwo replication) and Part C (benign shift).
