# PSI + kNN familiarity (pre-registered `analysis_psi_knn`)

**Question (original hypothesis):** does kNN familiarity — d1, the nearest historical distance of each flow — carry
information about classification degradation beyond PSI? Answered offline and threshold-free from the passive Rk
(FAISS) cells: S0 = `e4-retrieval` repeat 0 (REF 160K), S1 = `e4-retrieval-s1` folds 0–4 (REF 20K). Specification:
`configs/bench/preregistration.yaml`; method: [`experiments/final_psi_knn.py`](../../experiments/final_psi_knn.py).
Tables: [`tables/psi_knn_contrast.csv`](tables/psi_knn_contrast.csv), [`psi_knn_batch.csv`](tables/psi_knn_batch.csv),
[`psi_knn_flow.csv`](tables/psi_knn_flow.csv), [`psi_knn_cal_d1.csv`](tables/psi_knn_cal_d1.csv); figure
[`figures/psi_knn_auroc.png`](figures/psi_knn_auroc.png).

## Method in brief

- **Batch level:** predict each batch's evaluation-only error rate with OLS, leave-one-STREAM-day-out. Predictor sets:
  PSI (psi_k, PSI mean and max), kNN (d1 mean, d1 p90, share of flows with d1 above the CAL 0.99 quantile), both;
  each without and with the uncertainty share (fraction of flows with max-probability < 0.8, B1's own signal); plus
  uncertainty alone. Report out-of-fold R² and AUROC for flagging worst-decile batches (S0) or post-onset batches (S1).
- **CAL d1 was not recorded by the cells.** It was reconstructed with the cells' own backend code from the bitwise
  rebuilt workloads; the reconstruction reproduced the recorded STREAM d1 **byte for byte** on 41 batches spread over
  all 7 days for every workload. CAL q0.99 = 34 (S0), 38–39 (S1). This threshold used no STREAM labels;
  the offline regressions fit on six STREAM days and predict the seventh.
- **Flow level:** AUROC of d1, of 1 − max-probability, and of both (logistic, leave-one-day-out) for misclassification
  on evaluation-only rows (labels rebuilt from the pinned workload).

## Results

**Primary contrast, PSI + kNN − PSI (both with the uncertainty share, i.e. the register's "B1 signals"):**

| Scenario | Δ AUROC [CI95] | Δ R² [CI95] |
|---|---|---|
| S0 | **+0.023 [+0.008, +0.042]** | +0.015 [+0.007, +0.022] |
| S1, mean of 5 folds | +0.007 [−0.0002, +0.015] | per fold only |

S0 absolute values (with uncertainty): uncertainty alone AUROC 0.668, PSI 0.660, kNN 0.674, PSI + kNN 0.684 (R² 0.16–0.17).
The S1 interval resamples folds, not independent weeks; two folds contribute nearly all the gain.
The separate MSE extension reports a day-bootstrap interval with a different resampling unit.
On S1, PSI with uncertainty already separates post-onset batches well (out-of-fold AUROC ≥ 0.96 on 3 of 5 folds,
0.78 and 0.86 on the others); adding kNN changes the per-fold AUROC by −0.0003 to +0.021.

**Flow level** (misclassification of evaluation-only flows, 6 workloads): d1 AUROC 0.69–0.73; 1 − max-probability
0.89–0.91; combined ≈ max-probability alone (no gain).

**Without the uncertainty share** the contrasts look large (S1 Δ AUROC +0.56), but only because PSI features alone
generalize poorly to held-out days (out-of-fold R² can be negative). That variant is reported for completeness and is
not the pre-registered contrast.

## Interpretation and outcome category

- **(a) Insufficient calibration** for online use: `retrieval_calibration` was never run, so kNN never entered the alarm
  rule and B1k/B5 were not run (B5 ≡ B4 by definition).
- **(b) No demonstrated predictive benefit** on S1 and at flow level; on S0 a small but significant batch-level gain
  (+0.023 AUROC) — the only positive signal for familiarity.
- **(c)** (negative retraining result) is not available.
- **Why (hypothesis, consistent with the measurements):** d1 measures novelty of the *input*, while errors concentrate
  where the model is *uncertain*; most of what novelty predicts is already visible in the model's own confidence. On
  S1 the injected unseen apps are novel but also low-confidence, so the uncertainty share captures them first.
- **Cost:** recording d1 cuts pipeline throughput 30× ([03](03-retrieval-and-mantis.md#e4-retrieval-inside-the-pipeline)),
  so even S0's small gain would need a far cheaper retrieval path to be worth running online.
