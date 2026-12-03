# Auditing label-aware RF retraining: quantity, recency, delay and PSI

## Executive result

The original pilot's **+1.69 percentage-point post-onset macro-F1** for `O-500` versus `O-now` is reproducible as a paired point difference. On the new S1 fold 1, the same one-refit comparison instead has a **−0.97pp** macro-F1 point difference (95% interval −4.55 to +1.12) and +0.68pp accuracy; this is a direct, inconclusive cross-fold contradiction. Neither contrast isolates post-drift label value: the later model is fitted 29 batches later on 725 more released labels (500 post-onset and 225 additional pre-onset), while serving a different time window. A fixed-time fold-0 sample comparison shows that *which* labels are used matters: at the same end-of-batch refit and matched N, post-onset labels beat pre-onset labels for N=100 and 250 on macro-F1; the N=500 macro-F1 contrast is inconclusive, though accuracy improves. Waiting for 500 post-onset labels beat onset refitting at all four tested delays, but the improvement persists at zero delay; delay alone does not explain it.

Immediate PSI and alarm-then-wait are evaluated only on a newly built S1 fold-1 100K recipe, whose unchanged HOLD check passes. Fold 0 fails admission. No previously saved admitted S1 run artifact was present locally. The fold-1 PSI results and matched-count controls are reported separately; a single passing fold is not a repeated or representative sample of S1.

Machine-readable outputs: [same-time recency/quantity](label-aware-causal-followups/recency-paired.csv), [delay contrasts](label-aware-causal-followups/delay-paired.csv), and the [independent c15cd15 audit](label-aware-causal-followups/original-pilot-audit.csv) with its [refit ledger](label-aware-causal-followups/original-pilot-refits.csv). PSI policy outputs are [paired block-bootstrap comparisons](label-aware-causal-followups/psi-paired-block2.csv), [per-cell summary](label-aware-causal-followups/psi-summary.csv), [daily metrics](label-aware-causal-followups/psi-per_day.csv) and [every refit/label count](label-aware-causal-followups/psi-refits.csv).

## Independent audit of commit `c15cd15`

### Verified semantics

I traced `Coordinator._step`, `LabelFlow`, `LabelStore`, `LabelOracle`, `RefitUpdater` and the saved update logs. The original follow-up correctly predicts and monitors batch *t*, captures its planned features, admits labels at the end of *t*, then evaluates the trigger. Thus an update at *t* may use a label from origin *o* only when `o + delay <= t`; it cannot change the prediction already made for *t*, only later batches. The original O500 fit is after batch 54; model version 1 first predicts batch 55. The 500-label wait counts released origins `>= onset_batch`, keeps the first pending onset despite subsequent alarms, and resets after its one effective fit. The UID digests match the label plan. Evaluation rows are excluded from the label plan and all reported metrics.

The follow-up implementation preserves this order. The zero-delay case is experiment-local: it releases a batch's label only after predicting that batch, and a coordinator test verifies the new model first serves the next batch. Delay values are mapped using the existing mean-batches-per-synthetic-day convention: 0/3/6/12 hours resolve to 0/1/3/6 batches in this 83-batch, seven-day replay.

### Methodological weaknesses in the original causal claim

1. **The main contrast changes timing, sample size and label age at once.** `O-now` fits on 400 pre-onset released rows; `O-500` fits on 1,125 total rows (625 pre-onset + 500 post-onset), 29 batches later. The 1.69pp point improvement cannot identify which change caused the gain. The common-suffix comparison removes the wait period from scoring, not the training-data confound.
2. **The oracle knows true onset.** This is a useful upper-bound diagnostic, not deployable evidence that PSI should wait. Nor does `post-onset` mean “held-out app”: labels are counted by arrival date, not by whether the flow is from a held-out app or a novel CATEGORY class.
3. **The original confidence intervals resample batches independently within each day.** That is a paired batch bootstrap, not a contiguous-time block bootstrap and not a bootstrap over days, app splits, RF seeds or label plans. It cannot represent uncertainty across drift realizations. We re-estimated intervals using paired circular two-batch resampling within day; these remain conditional on this one workload and plan.
4. **No equal-time label-content control was in the pilot.** The new fixed-batch test supplies matched-size pre- and post-onset label sets alongside TRAIN-only.
5. **No prior S1 PSI run was actually admitted on the available fold.** The local S1 fold-0 Mac model's HOLD alarm rate is 24% (48/200; limit 7.5%). The archived M4 engineering record on the same workload ID reports 15% for a different model artifact SHA (`e5ffe…` versus the local `81da…`); both fail. Those model-specific calibrations cannot be mixed or called admitted.

The original +1.69pp point estimate is independently reproduced below. With the two-batch bootstrap, O500−O-now post-onset macro-F1 is +1.69pp (95% interval +1.08 to +2.42); that interval still describes batch resampling on one fixed split, not causal uncertainty.

## Experiments

All cells use the local CESNET-TLS22 XS S1 100K recipe, CATEGORY, FS-B (109 features), 40K TRAIN, the 20-tree seed-42 RF settings, a 25-label-per-batch plan and 20,006 evaluation-only rows unless noted. Workload and model hashes are in each run record. No kNN, AWS or detector changes were made.

### 1. Same-time data recency and quantity — S1 fold 0

Every arm refits once **after batch 54**, so the new model starts at batch 55. At that same time, fit on TRAIN alone, TRAIN plus the latest N available pre-onset labels, or TRAIN plus the first N available post-onset labels. N = 100, 250, 500. The pre/post sets are exactly N, disjoint, and selected only from labels released by batch 54. This is onset-aware sampling used solely as a causal diagnostic. The pre-onset samples contain no held-out-app labels by construction; the post-onset samples contain 29/100, 71/250 and 130/500 held-out-app flows. The N=250 and N=500 post samples each include one CATEGORY-15 label (absent from TRAIN); the pre samples include none. APP and CATEGORY are read only after each run for this composition audit, never supplied as model features. Thus this contrast estimates label-set recency/relevance—including novel-app and class composition—not a pure time effect holding composition fixed.

Post-onset macro-F1 changes (percentage points; paired 2-batch bootstrap 95% interval):

| Fixed-time contrast | Post-onset Δ macro-F1 | Post-onset Δ accuracy | Interpretation |
| --- | ---: | ---: | --- |
| Post100 − pre100 | +0.52 [+0.01, +1.07] | +0.51 [+0.23, +0.83] | Small/borderline F1 advantage; unadjusted interval barely excludes zero. |
| Post250 − pre250 | +0.89 [+0.50, +1.31] | +1.15 [+0.77, +1.55] | Evidence of a recency/content advantage at matched count and refit time. |
| Post500 − pre500 | +0.58 [−0.15, +1.36] | +1.55 [+1.19, +1.91] | Accuracy improves, F1 is inconclusive. |
| Post100 − TRAIN only | +0.68 [+0.18, +1.25] | +0.43 [+0.16, +0.68] | Small post-onset benefit. |
| Post250 − TRAIN only | +1.30 [+0.84, +1.73] | +1.27 [+0.92, +1.68] | Largest F1 gain among these selected N values. |
| Post500 − TRAIN only | +0.94 [+0.40, +1.48] | +1.63 [+1.29, +2.00] | Positive versus base, but smaller F1 than Post250. |
| Post250 − post100 | +0.62 [+0.07, +1.04] | +0.84 [+0.45, +1.22] | Added 150 post labels improved both metrics. |
| Post500 − post250 | −0.36 [−0.85, +0.11] | +0.36 [−0.10, +0.81] | The extra 250 post labels did not demonstrate an F1 gain. |
| Pre100 / pre500 − TRAIN only | +0.16 [−0.51, +0.87] / +0.36 [−0.42, +1.19] | −0.08 [−0.46, +0.28] / +0.08 [−0.24, +0.39] | No clear gain from these pre-onset samples. |

**Evidence that contradicts a simple “more labels always helps” account:** Post500 macro-F1 (0.5858) is lower than Post250 (0.5894) despite twice the post-onset labels. At matched timing, Post500−pre500 F1 is not statistically resolved. The result supports recency/content as a contributor; it does not identify a causal feature of those labels (class mix, covariates and age vary together).

Excluding CATEGORY classes absent from TRAIN gives the same recency pattern: known-class post250−pre250 macro-F1 is +0.94pp [+0.52, +1.37], post100−pre100 is +0.54pp [+0.01, +1.12], and post500−pre500 is +0.61pp [−0.15, +1.42]. Thus the N=250 recency contrast is not explained only by the single novel CATEGORY-15 training label.

On the common suffix from batch 55 (6,576 evaluation rows), Post250−pre250 macro-F1 is +1.72pp [0.76, 2.56]; Post500−pre500 is +1.07pp [−0.39, 2.82]. The result is not just the period waiting for labels: it persists on the same scored batches for the N=250 contrast, but is uncertain for N=500. None of these policies returned to the frozen model's last pre-onset daily accuracy (80.18%) or macro-F1 (78.68%) by the end of the stream.

### 2. Label delay — S1 fold 0, one fit per arm

Compare immediate onset refit with a one-shot wait for 500 released labels whose origins are at or after onset. Both refit once for every delay; the schedule and sampled-label plan stay fixed. “Immediate” means after the onset batch has been predicted, not before that batch. With delay zero, its end-of-batch update can use that batch's newly released labels; delays 1/3/6 batches have no post-onset labels available yet.

| Nominal synthetic delay | Resolved batches | Immediate / wait refit after batch | Post-onset labels at immediate / wait | Post-onset Δ macro-F1, wait−immediate [95%] | Δ accuracy [95%] |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 h | 0 | 25 / 44 | 25 / 500 | +1.89 [+1.29, +2.43] | +2.92 [+2.46, +3.40] |
| 3 h | 1 | 25 / 45 | 0 / 500 | +1.46 [+0.76, +2.07] | +2.81 [+2.40, +3.20] |
| 6 h | 3 | 25 / 47 | 0 / 500 | +1.47 [+0.86, +2.08] | +2.81 [+2.27, +3.46] |
| 12 h | 6 | 25 / 50 | 0 / 500 | +1.65 [+0.84, +2.48] | +2.64 [+2.06, +3.24] |

Wait policies used 1,125 total labels at their fit (625 pre-onset + 500 post-onset); immediate arms used 650, 625, 575 and 500 at 0/3/6/12h. Thus retraining **counts** are controlled, but quantity and timing are not. On the common suffix after both fits, the wait-vs-immediate F1 differences are +2.35 [+1.70, +3.11], +1.87 [+1.32, +2.44], +1.98 [+1.01, +2.93] and +2.01 [+0.94, +3.11]pp respectively. The gain persists when the wait period is omitted from scoring.

Across the four **wait** arms, the training-row UID digest is identical (1,125 labels each: 625 pre-onset + 500 post-onset). Once all four updated models are serving (batch 51 onward), their prediction arrays are exactly identical; paired accuracy/F1 differences are exactly zero. The end-to-end post-onset F1 comparison makes the 12h wait 0.12pp worse than the 0h wait (−0.24 to −0.02), mainly because the incumbent is served longer. The three immediate arms with nonzero delay are not distinguishable from the 0h immediate arm on the common suffix. This is direct evidence that delay shifts *when* the same label set is deployed; it does not change the fitted model when the data are held identical.

Macro-F1 for the wait policy is nearly constant across delays (about 59.2% post-onset), and the gains over immediate do not decline monotonically as delay increases. This **does not support delay alone** as the explanation over this 0–12 synthetic-hour range. The immediate arms still have different released training sets, so they do not isolate delivery delay from label quantity/composition.

Post-onset day-level F1 improves after the waited refit but never reaches the pre-onset frozen-day level. For example, at 0h immediate/wait, D20211013 is 57.43/57.93%, D20211014 59.97/61.54%, D20211015 61.54/64.09%; the complete daily table is linked below.

### 3. PSI-triggered follow-up — admitted S1 fold 1

No previously saved admitted S1 run artifact was present locally. I built a separate 100K-cap fold-1 workload using the official XS source and the committed recipe [`cesnet-s1f1-100k-followup.yaml`](../../configs/workloads/cesnet-s1f1-100k-followup.yaml). Its workload ID is `85162fd1563e7feb02de0b08797f5f93aa97946f9f7a47921ec5e4844bed6c7a`; content ID `d03715ad7c727cf8cea594ed48aa4c0d2e5e4cae27fd842c776067b7466d32d1`; model SHA-256 `e8224b2a4bc35f140dbc339f8b507b96ab3b8d841a7bb692c299380f4b16c16d`.

The unchanged 200-window HOLD admission is **6/200 = 3.0%**, below the existing `1.5 × α = 7.5%` point ceiling (reported one-sided CP upper bound 5.83%). All six HOLD alarms were uncertainty alarms; none were feature-PSI or flag-rate alarms. No thresholds, null rule or admission limit were adjusted. The fold-0 result remains refused: its local model yields 48/200 = 24%; archived M4 engineering used a different artifact SHA and reported 15%. Both are above the limit, and neither is an admitted PSI result.

| Policy | Fits | Overall accuracy / macro-F1 | Post-onset accuracy / macro-F1 | Fit seconds | Replay flows/s | Sampled peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A frozen | 0 | 69.65 / 67.00 | 63.47 / 62.52 | 0 | 79,058 | 226 |
| B daily | 6 | 70.24 / 65.52 | 64.34 / 60.78 | 13.21 | 2,658 | 517 |
| C immediate combined monitor alarm | 11 | 70.46 / 68.06 | 64.64 / 64.10 | 24.27 | 1,148 | 545 |
| D100 / D250 / D500 | 12 / 7 / 3 | 70.64 / 65.99; 70.51 / 67.60; 70.39 / 67.41 | 64.85 / 61.28; 64.73 / 63.42; 64.51 / 63.14 | 26.47 / 15.97 / 6.56 | 1,358 / 2,231 / 5,221 | 474 / 466 / 439 |
| E100 / E250 / E500 | 4 / 3 / 2 | 70.20 / 65.31; 70.16 / 67.40; 70.38 / 67.80 | 64.28 / 60.63; 64.23 / 63.17; 64.49 / 63.67 | 8.64 / 6.50 / 4.32 | 2,928 / 3,800 / 5,205 | 429 / 495 / 432 |

Accuracy/F1 entries are percentages. Paired CIs below are from the same two-batch day-stratified block bootstrap as the other follow-ups.

**The monitor raised many alarms before the injected onset despite passing HOLD admission.** It alarmed on 66/83 batches; 8 were before onset batch 25. Alarm signals overlap: 20 batches had PSI and 64 had uncertainty. C consequently fitted at batches 11 and 24, both pre-onset, then at 30, 36, …, 78. Its first two fits saw 50 and 375 released labels, all pre-onset. The pass criterion is a day-disjoint null check, not a guarantee of no early STREAM alarms.

For E, the first pending anchor was batch **0**, before onset. Its first fit at N=100/250/500 therefore did *not* wait for post-onset labels: it waited for 100/250/500 labels after the early alarm, then refit at batches 13/19/29 with **zero** post-onset labels. Later E fits did include post-onset data:

| Policy | Fit-after batches | Alarm anchors | Released post-alarm labels at fits | Cumulative post-onset labels at fits |
| --- | --- | --- | --- | --- |
| E100 | 13, 37, 56, 75 | 0, 24, 43, 62 | 100 each | 0, 75, 550, 1,025 |
| E250 | 19, 44, 69 | 0, 25, 50 | 250 each | 0, 250, 875 |
| E500 | 29, 64 | 0, 35 | 500 each | 0, 750 |

Thus E implements post-**alarm** accumulation as specified, but an early alarm is not a drift-onset oracle. Its first N500 fit, although after the calendar onset, contains no post-onset labels.
| Matched contrast (fits each) | Overall Δ macro-F1 [95%] | Post-onset Δ macro-F1 [95%] | Reading |
| --- | ---: | ---: | --- |
| E100 − D100 first 4 | 0.00 [−0.72, +0.69] | +0.17 [−0.77, +1.18] | No macro-F1 evidence that PSI gating adds to label-count timing. |
| E250 − D250 first 3 | −0.03 [−4.47, +4.24] | +0.02 [−4.84, +4.88] | Inconclusive; three fits give a wide interval. |
| E500 − D500 first 2 | +0.27 [−0.20, +0.65] | +0.41 [−0.21, +0.93] | No resolved PSI advantage over count-only. |
| D500 − B-spread3 (3) | +0.10 [−0.60, +0.77] | +0.13 [−0.87, +1.05] | Label count and a periodic schedule are indistinguishable here. |
| C first 6 − B daily (6) | +2.30 [+0.01, +4.81] | +2.93 [+0.08, +5.60] | C is front-loaded (11, 24, 30, 36, 42, 48); B continues through 75. Not a timing-only comparison. |
| C first 3 − D250 first 3 | −2.31 [−4.79, −0.08] | −2.86 [−5.42, +0.03] | Count-only is numerically better at three fits; post-onset F1 CI narrowly includes zero. |
| C first 2 − D500 first 2 | −0.67 [−1.14, −0.23] | −0.83 [−1.51, −0.12] | Count-only is better than C's two early fits at equal count on this split. |
| E500 − C first 2 | +0.93 [+0.38, +1.46] | +1.23 [+0.44, +1.95] | Waiting improves over immediate C at two fits, but it does not beat D500 at matched count. |

The count-only refit dates were D100 `[13, 19, 25, …, 79]` (six batches apart after the first fit, where the 6-batch cooldown binds), D250 `[19, 29, 39, …, 79]`, and D500 `[29, 49, 69]`. With exactly 25 labels released each batch, these are regular schedules: D250 is one fit every 10 batches and D500 every 20. The matched periodic D500 control refits at `[24, 53, 75]` and has indistinguishable paired F1/accuracy. Count triggering is therefore equivalent to periodic scheduling for this nearly constant label rate.

The matched C−D controls vary with fit frequency: at two/three fits D count-only outperformed the early C fits in macro-F1, but at six fits the C point estimate was higher and its interval spanned zero. E500 also beat C's first two fits at the same count (+0.93pp overall F1 [+0.38, +1.46]; +1.23pp post-onset [+0.44, +1.95]), but E500 did **not** beat D500-cap2 on macro-F1 (+0.27 [−0.20, +0.65]; post +0.41 [−0.21, +0.93]). This is consistent with early PSI timing hurting some matched comparisons; it does not show a PSI-specific benefit beyond label-count scheduling. Fit dates and label populations differ. E500's first fit was still pre-onset because its alarm anchor was batch 0. At three spread-out periodic refits, D500 was indistinguishable from B-spread3.

Daily retraining was not clearly preferable on fold 1: B improved accuracy over A by 0.59pp [0.25, 0.96], but its macro-F1 was 1.48pp lower (95% interval −3.96 to +0.98). C's 11 updates had higher macro-F1 than B by +2.54pp overall [+0.26, +5.10], but required over four times the fits and had lower throughput. C capped at six fits still had +2.30pp macro-F1 versus B [+0.01, +4.81], but the refits were front-loaded; on the common suffix after B's last update, C-cap6 was 1.41pp lower (−2.31 to −0.62). These one-fold, pointwise results do not settle an operating preference.

C's 11 updates reduced throughput to 1,148 flows/s (versus B's 2,658); D500 and E500 each refit only 3/2 times and achieved about 5.2K flows/s. The work was synchronous and process peak RSS ranged from 226 MiB frozen to 545 MiB C. No measured policy reached the last pre-onset frozen-day accuracy/F1 levels (84.40% / 76.39%) on any later day.

Per-day evaluation-only accuracy / macro-F1 (%):

| Day | A frozen | B daily | C immediate | D250 | D500 | E250 | E500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oct 11 | 84.9 / 79.1 | 84.9 / 79.1 | 84.9 / 79.1 | 84.9 / 79.1 | 84.9 / 79.1 | 84.9 / 79.1 | 84.9 / 79.1 |
| Oct 12 | 84.4 / 76.4 | 84.2 / 76.2 | 84.2 / 76.2 | 84.2 / 76.3 | 84.4 / 76.4 | 84.2 / 76.3 | 84.4 / 76.4 |
| Oct 13 onset | 62.4 / 61.8 | 61.8 / 61.6 | 62.2 / 62.3 | 62.7 / 61.8 | 62.5 / 62.0 | 62.4 / 61.5 | 62.5 / 62.0 |
| Oct 14 | 62.4 / 62.7 | 62.6 / 58.8 | 64.0 / 64.1 | 63.3 / 63.5 | 63.5 / 63.4 | 63.2 / 64.0 | 63.3 / 63.7 |
| Oct 15 | 63.3 / 62.7 | 65.2 / 63.7 | 64.6 / 64.6 | 64.8 / 64.1 | 64.0 / 63.1 | 63.5 / 63.3 | 64.0 / 63.1 |
| Oct 16 | 67.7 / 62.8 | 69.1 / 63.9 | 69.4 / 64.0 | 69.7 / 64.1 | 69.6 / 63.6 | 69.3 / 63.4 | 70.2 / 65.1 |
| Oct 17 | 64.6 / 62.9 | 67.0 / 65.7 | 66.4 / 67.1 | 66.9 / 63.9 | 66.8 / 64.5 | 66.8 / 64.5 | 65.8 / 67.3 |

## Conclusion: measured versus causal

- **Data amount and relevance both matter, but not monotonically.** At one fixed fit time, post-onset N=250 beat pre-onset N=250, while N=500 was uncertain on macro-F1 and had a lower point estimate than N=250. Post-onset does not identify a single mechanism: its labels include unseen-app traffic and a small amount of a class absent from TRAIN.
- **The label-wait gain is not explained by delivery delay alone.** On fold 0, the wait-vs-immediate macro-F1 gain is present at 0h as well as 3/6/12h. With identical released-label UID digests, wait models are prediction-identical after all are deployed; the delay shifts service timing, not the fitted model.
- **The original +1.69pp is split-dependent and confounded.** Fold 1's one-refit O500−O-now post-onset F1 is −0.97pp [−4.55, +1.12], not +1.69pp. On the common suffix from batch 55 it is +1.59pp [+0.81, +2.38]; the end-to-end wait includes serving the incumbent. One fold in each direction is not a causal replicate.
- **Early PSI refits can precede drift, but post-alarm labels need not be post-drift.** On admitted fold 1, alarms begin at batch 0. E's first fit is before onset for N=100/250; at N=500 it is after onset but still uses zero post-onset labels. Count-only D beats C at the matched two-fit contrast; E500 beats C-cap2, but E does not beat D with matched counts. This supports a timing/recency concern in specific comparisons, not a general PSI-specific benefit.
- **Label count is periodic under this budget.** Exactly 25 labels release each batch; D250 and D500 therefore refit every 10 and 20 batches. D500 and a three-fit spread calendar control are indistinguishable. A count trigger offers no demonstrated advantage over scheduling when arrivals are this regular.
- **Daily retraining is not uniformly preferable on this small fold.** Fold 1 B has higher accuracy but lower macro-F1 than A by point estimate; uncertainty spans zero. C has higher F1 but 11 fits, lower throughput, and different timing. One fold cannot reverse prior multi-run evidence.

Taken together, the data support “fresh, relevant labels can improve some refits” more strongly than “waiting for a fixed number of post-drift labels is generally the cause.” The PSI-specific causal claim remains unresolved across workload folds, seeds and label plans.

## Inference and limits

- CIs are paired by evaluation row, with circular two-batch block resampling within each day (1,000 draws, fixed seed). They are pointwise, unadjusted for the several N/delay contrasts. No runs, folds, model seeds or independent label plans are resampled. Near-zero bounds (for example Post100−pre100) are fragile.
- The synthetic “hours” are only a conversion from mean replay batches/day; the workload has no real timestamps or queueing arrivals.
- The S1 label plan samples eligible flows, not specifically held-out applications. “Post-onset” is temporal origin, not a label indicating novelty.
- S1 fold 1 passing admission does not rehabilitate fold 0, establish transfer across folds, or show PSI generally works. HOLD-null windows overlap within the single HOLD day.
- Fit and replay costs are single measurements on arm64 macOS and include synchronous training stalls; they are not cross-host performance estimates.
- The result is evidence that later, post-onset labels can be useful on this split. It is not proof that insufficient labels caused the earlier PSI outcome. PSI remains unevaluated on fold 0 because admission refused it.

## Reproduction

Local artifacts live under `results/label-aware-retraining-followups/` and are gitignored. From the repository root:

```sh
PY="$HOME/data/pipeline-runner/venv-mac/bin/python3"
W=results/hybrid-rf-knn/workloads/s1f0-100k
M=results/hybrid-rf-knn/artifacts/models/19ea553efa1004aea71571af1bca5f6f46bf35c49c26bab6494521552a2f96ff
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$PY" -m experiments.label_aware_followups recency --workload "$W" --model-dir "$M" \
  --out results/label-aware-retraining-followups/recency-rerun
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$PY" -m experiments.label_aware_followups delay --workload "$W" --model-dir "$M" \
  --out results/label-aware-retraining-followups/delay-rerun
"$PY" -m unittest tests.test_label_aware_followups tests.test_label_aware_retraining -v

# Build the small fold-1 workload, then train its matched initial artifact.
TAG=$(date +%Y%m%d-%H%M%S)
W1="results/label-aware-retraining-followups/workloads/s1f1-$TAG"
ART="results/label-aware-retraining-followups/artifacts/$TAG"
OUT="results/label-aware-retraining-followups/psi-s1f1-$TAG"
"$PY" -m pipeline.workload build configs/workloads/cesnet-s1f1-100k-followup.yaml \
  --source h5:$HOME/data/cesnet-tls22/raw/CESNET-TLS22-XS.h5 --out "$W1"
M1=$("$PY" - "$W1" "$ART" <<'PY'
import sys, yaml
from pipeline.kernel.training import train
cfg=yaml.safe_load(open('configs/bench/final/base.yaml'))['model']
cfg['max_model_bytes']=536870912
print(train(sys.argv[1], cfg, sys.argv[2])['path'])
PY
)
"$PY" -m experiments.label_aware_retraining --workload "$W1" --model-dir "$M1" --out "$OUT"
```

The fold-1 recipe changes only the fold and name from the small fold-0 workload. Calibration and the unchanged HOLD rule are evaluated before any active-policy cell; a failing check writes a refusal and no C/E replay. The driver starts one fresh Python process per cell to isolate RSS and avoid multiprocessing spawn issues on macOS. Reports/CSVs in this page are checked-in analyzer outputs; raw run records and predictions remain local under `results/label-aware-retraining-followups/`.

## Verification

- Workload generation completed with all manifest checks true; fold-1 HOLD admission was 3% (6/200), passed at the unchanged 7.5% point-rate limit.
- Focused delay/recency, pending-alarm and LabelStore tests: **20/20 passed**; PSI detector suite: **20/20 passed**.
- Full discovery: **643 tests, 2 failures, 76 errors, 32 skipped**. The failures are the existing Git executable-mode assertion for `scripts/ec2/runner-guest.sh` (100644 vs required 100755) and stale Rust parity output (`unknown method: bitmap*`); Rust backend errors include unknown methods/backends (`Mt`, `Ck`, `bitmap`). `cargo` is unavailable here. These are unrelated to the label-aware changes.
