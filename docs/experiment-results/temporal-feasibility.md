# Temporal feasibility results

Results of the [preregistered temporal feasibility check](../developer/temporal-feasibility.md). Add a new dated section per run; do not overwrite. **Exploratory.**

## 2026-11-21: locked run (macOS ARM64)

**Run:** `results/temporal_feasibility_20261121_mac/`, from commit `a6e0e83`, locked, with a clean tree.

**Environment:** macOS 15.8.3 arm64, Python 3.12, numpy 1.26.4, scikit-learn 1.7.2, hmmlearn 0.3.3. Dataset `a104b8b5…` (canonical v1); populations `1bd07347…`.

**Population:** 46 adware captures in 10 families and 769 benign captures in 754 packages, 479,089 flows in the first 5 minutes. Cross-fitted over 5 family- and package-grouped folds.

**Cost:**

- 438 s wall clock: RF scoring 8 s, HMM fitting 295 s, HMM scoring 0.3 s;
- peak memory 2.2 GB.

**Reproducibility:** `python3 -m experiments.temporal_feasibility report results/temporal_feasibility_20261121_mac` regenerates `report.md` identically.

### Results (capture level, pooled cross-fitted scores)

| Method | AUC [90% CI] | Recall at 5% benign FPR | Recall at 10% benign FPR | Precision / F1 at 10% FPR (TP, FP) |
| --- | --- | --- | --- | --- |
| A: aggregation (mean of window means) | **0.980** [0.970, 0.988] | 0.870 | 0.978 | 0.372 / 0.539 (45, 76) |
| B: ordered HMM | 0.965 [0.944, 0.980] | 0.783 | 0.913 | 0.356 / 0.512 (42, 76) |
| C: shuffled HMM | 0.965 [0.944, 0.979] | 0.783 | 0.870 | 0.345 / 0.494 (40, 76) |

The flow-level AUC of the same flows is 0.682. That is a reference only: it is a different unit of analysis.

| Difference (AUC) | Point | 90% CI | Benign2017-only negatives | Every leave-one-family-out |
| --- | --- | --- | --- | --- |
| B − C (does order matter?) | +0.001 | [−0.005, +0.008] | +0.003 | −0.002 to +0.003 |
| B − A (does the HMM beat aggregation?) | **−0.015** | [−0.032, −0.002] | −0.027 | −0.018 to −0.007 |
| A − flow-level | +0.298 | [+0.276, +0.322] | +0.322 | – |

**Benign2017-only negatives** (the campaign closest in time to the adware recordings): A 0.959, B 0.932, C 0.929; flow level 0.637.

**Precision is low at a 10% benign false-positive rate** because benign captures outnumber adware 17 to 1 here. A 10% benign FPR means 76 false alarms, against 45 detections.

**Preregistered outcome: Outcome 2, aggregation helps, ordering does not.**

### Observed and interpreted

**Observed:**

1. **Window order carries no measurable information.** The ordered HMM and the shuffled HMM are indistinguishable (B − C = +0.001; the interval spans 0; no family changes that).
2. **The HMM does worse than plain aggregation.** B − A = −0.015, with an interval below 0. Discretizing window scores into 4 symbols discards level information that the simple mean keeps.
3. **Combining a capture's first 5 minutes of flow scores separates adware captures from benign captures far better than single flows do.** That holds for every method, and against Benign2017 alone.

**Interpretation:**

- **Temporal order, as far as this data can resolve it** (30-s windows over 5 minutes, 1-s timestamps, concurrent flows), **adds no detection value.** The sequence modelling the HMM adds is not useful here, and an HMM is not justified.
- **Aggregation's large gain is real in the sense measured, but it should not be over-read:**
  - It is a **different task**: one decision per 5-minute capture, not per flow. It gives a detector that needs about 5 minutes of an app's traffic.
  - **Averaging hundreds of weakly informative flow scores** naturally sharpens a capture-level decision. That alone can explain much of the gain, without new behavioural information.
  - **It cannot be separated from recording artifacts.** All adware was recorded on 13–16 June, before almost all benign traffic, and each recording session may carry device or network signatures that an average amplifies. The Benign2017-only check (0.959) narrows the date gap but does not remove it ([E1 caveats](../plans/research-assessment-final.md)).
  - **Few adware sessions.** 46 adware captures from 10 recording sessions support every adware number.

**Scope:** first 5 minutes, frozen forest scores, one dataset. These results do not show that temporal models fail on data with finer timestamps or per-connection sequences.

### Decision

- **Stop HMM work** (preregistered stopping rule for Outcome 2). Temporal modelling should not be integrated.
- **Application- or capture-level aggregation is the more promising direction** if the project revisits representation. It is simple and order-free. It should only be pursued with the confound controls described for E1, and it changes the unit of detection to "an app's first minutes of traffic". **It is not a priority now:** no reruns or extensions follow from this check.
