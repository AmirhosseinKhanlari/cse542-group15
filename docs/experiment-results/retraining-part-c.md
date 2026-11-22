# E2 Part C results: Benign2017 adaptation

Results of the [preregistered Part C](../developer/retraining-part-c.md). Add a new dated section per run; do not overwrite. **Exploratory:** replay has been examined before; H1 and H2 come from one campaign.

## 2026-11-21: locked run (macOS ARM64)

**Run:** `results/e2_part_c_20261121_mac/`, from commit `dab6de7`, locked, with a clean working tree (`dirty: false`). The environment is as in [Part A](retraining-part-a.md): macOS 15.8.3 arm64, Python 3.12, numpy 1.26.4, scikit-learn 1.7.2.

**Cost:** 394 s wall clock (5 refits at 71–82 s each); peak resident memory 3.1 GB.

**Reproducibility:**

- The seed-42 baseline refit equalled Part A's bit for bit.
- The baseline's matched read-off equals its 0.20 FPR.
- `python3 -m experiments.retraining_part_c report results/e2_part_c_20261121_mac` regenerates `report.md` identically.

**Read-off:**

- Target known-family recall is 70.3% (the baseline at 0.20).
- The primary metric is H2 Benign2017 FPR at that recall: 49,917 flows in 53 packages.
- The noise range of the null differences is 0.5 points.

| Arm | Added | H2 FPR at matched known recall: baseline / arm (Δ) | Bootstrap upper bound of Δ (90%) | Other-benign FPR Δ | Selfmite recall Δ | At 0.20: H2 FPR | At 0.20: known recall | AUC known vs H2 | Label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C_w1 | all H1 (34,181), w = 1 | 43.7 / 44.1 (+0.4) | +0.7 | +1.1 | +0.1 | 43.7 → 40.2 | 70.3 → 67.2 | 0.684 → 0.686 | regression |
| C_w5 | all H1, w = 5 | 43.7 / 44.0 (+0.3) | +0.7 | +1.6 | −0.5 | 43.7 → 40.1 | 70.3 → 67.3 | 0.684 → 0.686 | regression |
| Cb_placeholder | 806 H1 flows, w = 1 | 43.7 / 43.9 (+0.3) | +0.4 | +0.2 | +0.3 | 43.7 → 43.6 | 70.3 → 70.1 | 0.684 → 0.684 | null |
| Cb_generous | 4,697 H1 flows, w = 1 | 43.7 / 43.7 (+0.0) | +0.2 | −0.0 | −0.0 | 43.7 → 43.2 | 70.3 → 70.0 | 0.684 → 0.684 | null |
| R0 (Linux forest, historical) | none | 43.7 / 43.9 (+0.2) | – | −0.1 | +0.3 | 43.7 → 43.8 | 70.3 → 70.3 | 0.684 → 0.685 | reference |

**Verdict (preregistered): no pass.** No improvement with abundant Benign2017 labels.

### Observed and interpreted

**Observed:**

1. **Abundant labels: a recall-for-FPR trade.** Adding all 34k H1 Benign2017 flows lowers H2 false positives at the 0.20 threshold by 3.5 points, and known-family recall falls by 3.1 points at the same threshold.
2. **No improvement at matched recall.** At matched known-family recall, H2 FPR does not improve: +0.3 to +0.4, with bootstrap upper bounds above 0. The known-adware-vs-H2 AUC is essentially unchanged.
3. **Other benign sets get worse.** At the matched point, Benign2015/2016 FPR rises 1.1–1.6 points. That trips the preregistered regression limit, so both primary arms are labeled "regression".
4. **The realistic-budget arms changed nothing** measurable.

**Interpretation:**

| Possibility asked about | Finding |
| --- | --- |
| Real improvement in classification | **Not found.** Ranking quality on held-out Benign2017 packages did not change. |
| Threshold-related trade-off | **Yes, for the abundant-label arms.** Extra benign training data shifts scores downward, which looks like a false-positive reduction at a fixed threshold but costs the same in recall. Its preregistered label is "regression", because the matched-point FPR on other benign sets also rose; the trade-off pattern is visible in the fixed-threshold columns. |
| Works only with abundant labels | **No,** not even with abundant labels. |
| Achievable under the replay budget | **No:** both budget arms are null. |

**Scope:** one campaign (Benign2017), one seed per arm, the 57 features and Random Forests. It does not show that no update rule can reduce benign false positives.

### What this means

- **Stopping rule.** No primary arm passed, so no weighted step-2 re-run follows ([final assessment, Section 8](../plans/research-assessment-final.md#8-stopping-criteria)). The alarm-vs-schedule conclusion stands.
- **For the [validation gate](../developer/validation-gate.md):** this replay offers no positive scenario for the FPR route. Candidates trained on extra Benign2017 data would lower false positives only by also lowering recall, and the gate's recall-loss limit should reject them.
  - That is the gate doing its job (avoiding a harmful update), not a demonstration that it accepts beneficial ones.
  - Together with Part A, the only measured gains from retraining on this replay are the modest known-family gains of full retraining in [Stage 0](retraining-stage0.md) (+1 to +3.5 points at matched FPR). They came largely from apps whose own labels were used.
