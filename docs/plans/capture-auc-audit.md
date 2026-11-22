# Research audit: what the 0.980 capture AUC measures

**Verdict:** the score is correct for the 815 eligible development captures. It is not an estimate of detection on a new recording campaign, and the difference from flow AUC is not a 30-point improvement on the same task.

## Verified findings

**Arithmetic and provenance.** The audit used `main` at `db88795` and the local, Git-ignored `results/temporal_feasibility_20261121_mac/` snapshot from clean commit `a6e0e83`. The archived `scores.npz` matched the snapshot hash. Reconstructing the window means from saved flow scores and counting positive–negative pairs reproduced the [locked run](../experiment-results/temporal-feasibility.md), without refitting a model or reading final-test flows:

| Score | AUC | What is ranked |
| --- | ---: | --- |
| Frozen RF | 0.682424 | Flows, labelled by the capture they came from |
| Mean of nonempty 30-second window means | 0.980098 | Captures; 34,670 of 35,374 pairs correctly ordered, no ties |
| Ordered / shuffled HMM | 0.965441 / 0.964762 | Captures; same window symbols, order changed in both training and test |

**Date and support.** Joining the [eligible manifest](../../splits/temporal_populations.json) to the [per-capture start dates](../../data-cleaning/output/per_app_summary.csv) gives 9, 17, 15 and 5 adware captures on June 13–16 respectively. No eligible benign capture starts before June 16. On June 16 there are 5 adware (Feiwo and Gooligan) and 12 benign captures: **only 60 of 35,374 pairs compare captures from the same day**. Ranking by earlier date alone would win all other pairs and tie these 60 (AUC 0.9992). This is a description of the sampling design; date was not an RF feature. Restricting negatives to Benign2017 still gives 0.959, but does not balance the dates.

**Independence and leakage.** No eligible capture or package/APK identity overlapped RF training; no eligible capture was in the reserve. The implementation [selects only model features](../../pipeline/partitioning.py) and [fits HMMs and tertiles on training folds](../../experiments/temporal_feasibility.py). No adware family or benign package crosses its assigned HMM folds. But the mean uses one frozen forest, not five family-held-out forests: **44 of 46 positives belong to families in RF training**; the two Selfmite captures come from one recording stream. Family is a session proxy, not a device/day holdout. Deleting a family from the scored table does not refit the model. The 90% bootstrap interval [0.970, 0.988] resamples families and benign packages with predictions fixed. It does not quantify uncertainty across new campaigns. These development groups had been examined before.

**Operating conditions.** The common five-minute prefix avoids the typical later reboot and benign traffic slowdown. Eligibility nevertheless looks at the *whole* recording (duration ≥10 minutes, internal gaps); all 48 exclusions for short duration were benign. A flow is selected by its **start** time, while its features use the completed flow. The result therefore does not establish a live decision deadline of five minutes. The 10%-FPR threshold is read from the evaluated negatives: 45 detections and 76 false alarms, or 37.2% precision, on this population. It is not an independently calibrated alert budget.

**HMM.** The paired ordered-minus-shuffled difference was +0.00068 AUC (90% interval −0.0052 to +0.0076). The ordered HMM trailed the continuous mean by 0.0147. Once the mean reached 0.980, the preregistered requirement to beat it by 0.03 was unattainable even at AUC 1. The informative comparison is with the shuffled control. Ten symbols (empty or a tertile of mean RF score) do not test order within a window, per connection, or in finer-grained observations.

**Validation gate.** [Part A](../experiment-results/retraining-part-a.md) did not repair this Selfmite session with 20× weighting; [Part C](../experiment-results/retraining-part-c.md) did not improve held-out Benign2017 FPR at matched known-family recall. At the audited commit, the [offline gate](../../pipeline/validation_gate.py) fitted a candidate **before** counting released validation flows and packages. The [feasibility analysis](../developer/validation-gate.md#feasibility-under-the-replays-label-budgets-2026-11-21) found adequate counts at just 2/6 placeholder and 13/25 generous opportunities. Both Selfmite APKs fall in validation, leaving none for candidate training or non-validation outcome metrics. Repeated checks on cumulative packages do not constitute independent safety trials. A rejection for insufficient evidence says nothing about the candidate's quality.

## Hypotheses not resolved by this run

Averaging can expose persistent small differences that are hard to recognize in a single flow. That includes behavioral differences **and** differences in startup traffic, TCP windows, devices, network conditions or within-prefix volume. Their respective contributions are unknown. The folder supplies the label for all flows, including routine phone traffic; it does not identify malicious flows or attribute them individually to the app. A large capture AUC establishes neither a purely behavioral nor a purely environmental explanation.

## Recommendations

- Stop HMM work this semester. The tested representation shows no useful order advantage.
- If investigating aggregation, compare one decision per capture in every arm, at fixed observation budgets, against traffic-volume and recording-fingerprint controls. Treat the small same-day subset as descriptive.
- For the systems project, first test whether checking the **existing** evidence minima before fitting can avoid work with identical deployment decisions and predictions. Compare fit count, training time and wall time against the fit-first gate on the same placeholder plan. Four avoidable fits are a prediction from the counts above, not a measured saving from this audit.
