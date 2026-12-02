# Can waiting for released labels improve RF retraining?

**Waiting helped a single refit at a known onset. Whether it helps a PSI-triggered refit is unresolved.** The deployed detector alarmed on 48 of 200 windows from the held-out day (24.0%; admission ceiling 7.5%). C and all three E arms were refused before replay. With the onset supplied **only** to the oracle, waiting for 500 post-onset labels instead of refitting at onset gained **2.53 accuracy points** (paired 95% interval +2.00 to +3.03) and **1.69 macro-F1 points** (+0.97 to +2.45) over the entire post-onset period, including the wait. Both arms fitted once.

The strongest operational cost result was simpler: the 500-label trigger fitted three times versus six daily fits, with similar measured quality and roughly twice the throughput. Its fit times were exactly periodic on this workload. This is evidence about the placement and cost of updates on one replay, not evidence that a detector alarm came too early.

**Measured tables:** [policy outcomes and costs](label-aware-retraining/summary.csv) · [every refit and its labels](label-aware-retraining/refits.csv) · [daily accuracy and macro-F1](label-aware-retraining/per_day.csv) · [paired differences and intervals](label-aware-retraining/paired.csv). Tables use fractions; differences below are **percentage points**.

## Protocol

This local pilot uses the hybrid experiment's existing CESNET-TLS22 XS S1 fold-0 workload and **the same trained forest**, starting from finalized `main` (`734c85c`). The injected change is the arrival of held-out **applications** on October 13; the prediction task is **CATEGORY**. “Post-onset labels” counts flows arriving from the onset batch onward, regardless of application. It does not mean confirmed novel-app labels.

| Fixed across arms | Value |
| --- | --- |
| Data | 40,000 TRAIN, 10,000 CAL, 10,000 HOLD, 40,000 STREAM; 83 batches across Oct 11–17, 2021. Within-day order is synthetic. |
| Identity | Workload `ca30e7914b4e8c6a59192f9e0a79353195ee19bb521e076a7e8f51358e22113c`; content `cc16e4a1e25095b738ae97f07a8adcad2766e4c36718dab93428ed27ec60fb8c`. |
| RF | Initial artifact SHA-256 `81da456dbe0530bb64bffe9c5f8e187de037ad78f33d9237abc2b52e34d73158`; feature set B (109 columns), seed 42, 20 trees, at most 2,048 leaves, one fit thread. |
| Labels | Fixed plan, seed 20261128, 25 labels per batch, original delay of 10 batches: 2,075 planned, 1,800 released by the last usable decision, 1,825 by end of replay. Label values, release times, partition and onset are never model features. |
| Refit | Same ungated full refit as the existing daily and immediate alarm arms: original TRAIN plus **all** released planned rows. The deterministic 30% validation tag is preserved. None of these policies withholds that share for a gate. |
| Evaluation | 20,006 never-label-eligible STREAM rows, identical row IDs in every replay. Overall and post-onset macro-F1 are pooled over classes present in the corresponding truth; they are not averages of daily F1. |

**Integration.** Inspection of [the coordinator](../developer/coordinator.md) found no shared code change was necessary. In `Coordinator._step`, prediction and monitoring precede label capture/release; `policy.opportunity(t, signals)` runs **after** `LabelStore.admit`. A flow from origin batch `o` is usable for an end-of-batch refit at `t` iff `o + 10 <= t`; the incumbent still serves all of batch `t`. The replacement first serves `t + 1`. The last batch cannot open a refit. The experiment attaches policies to those existing slots and uses `RefitUpdater`, `PredictionFiles` and the repository's metrics. Evaluation independently checks each fit's training-row UID digest against the released plan and confirms no evaluation-only row belongs to it.

| Policy | Information available to the trigger |
| --- | --- |
| A — frozen | Collects the same label stream for comparable cost, never refits. |
| B — daily | End of each STREAM day with another day to serve. |
| C — immediate PSI | Existing `AlarmPolicy` on the calibrated monitor's combined alarm (feature PSI **or** model uncertainty), with standard cooldown and post-update suspension. |
| D — label count | At least N new training labels since the last consumption, regardless of PSI. Labels accumulate during cooldown; a fit consumes the entire new release prefix. |
| E — PSI then labels | First alarm outside cooldown opens a pending request. Only admitted releases with `origin >= original_alarm_batch` count toward N. Repeated alarms leave the anchor unchanged; a non-alarm batch can complete the wait. After a fit the pending anchor clears and cooldown restarts. |

D and E test N = 100, 250, 500. C/D/E use the finalized half-synthetic-day cooldown (6 batches on this stream), after a fit attempt. Both C and E require the same initial HOLD admission and suspend after a failed recalibration. B/D have no passive monitor: they neither need an alarm to refit nor incur its cost. Only the single-refit oracle controls receive the true onset; every other use of onset is post-hoc scoring.

**Count controls.** Each oracle makes exactly one full refit: at the end of the onset batch (`O-now`), at first release from onset (`O-first`, the repository's existing `B-orc`), or at the first release reaching 100/250/500 onset-origin-or-later labels. For operational pairs with unequal positive fit counts, the more frequent scheduler is rerun with a cap equal to the smaller count. It takes its first K fits and serves the final incumbent for the rest of the original week. The cap uses the observed **count**, never the scores. A secondary calendar control addresses the resulting difference in coverage: divide the six daily opportunities into three consecutive pairs and update on the last boundary of each pair. Fit dates, amount of training data and duration of service still differ at equal counts.

## Operational outcomes

Accuracy and macro-F1 are percentages. Costs cover all 40,000 served flows, including refit stalls. Fit seconds are cumulative RF fitting time; replay peak is sampled RSS in MiB.

| Policy | Fits | Overall acc / F1 | Post-onset acc / F1 | Fit s | Flows/s | Replay peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A frozen | 0 | 67.57 / 63.25 | 61.73 / 57.64 | 0 | 77,956 | 227 |
| B daily | 6 | 69.08 / 64.03 | 63.79 / 58.85 | 13.06 | 2,675 | 557 |
| C immediate PSI | refused | — | — | — | — | — |
| D100 | 12 | 69.33 / 64.19 | 64.10 / 58.92 | 27.18 | 1,328 | 592 |
| D250 | 7 | 69.22 / 64.19 | 64.06 / 59.05 | 15.98 | 2,234 | 459 |
| D500 | 3 | 69.14 / 64.33 | 63.99 / 59.13 | 6.84 | 5,021 | 426 |
| E100, E250, E500 | all refused | — | — | — | — | — |

**What failed admission.** All 48 HOLD alarms fired on uncertainty; 0 fired on feature PSI or flag rate. The unchanged rule tests the **combined** alarm's point rate, not the feature-only rate. CAL and HOLD used the finalized settings (200 windows each, seeds 0/1, α = 0.05, factor 1.5). The HOLD windows share a pool of 4,979 flows on October 8; the pipeline's nominal one-sided 95% upper bound was 29.49%, not a bound across independent days. No STREAM alarm times, post-alarm label counts, waits, quality or resource costs exist for C/E. The other policies have no triggering alarm, so their `post_alarm_labels` entries are inapplicable, not zero.

**Daily versus label counts.** B improved on A overall by +1.50 accuracy points [1.06, 1.97] and +0.78 macro-F1 points [0.15, 1.45]. All three unrestricted D–B intervals included zero on both metrics, overall and post-onset. For D500–B, overall accuracy differed by +0.06 [−0.34, +0.50] and F1 by +0.30 [−0.29, +0.86]. This is no demonstrated quality advantage for either scheduler. Three fits rather than six reduced total update wall time from 14.42 to 7.44 s. D100's small numerical accuracy lead required twelve fits.

### What happens at equal refit counts?

| Operational contrast | Fits each | Overall Δaccuracy [95%] | Overall Δmacro-F1 [95%] |
| --- | ---: | ---: | ---: |
| First six D100 − daily | 6 | −1.03 [−1.41, −0.67] | −0.80 [−1.32, −0.33] |
| First six D250 − daily | 6 | +0.13 [−0.25, +0.52] | +0.15 [−0.40, +0.70] |
| D500 − first three daily | 3 | +1.73 [+1.29, +2.20] | +1.43 [+0.69, +2.14] |
| D500 − three spread calendar fits | 3 | +0.36 [+0.005, +0.73] | +0.30 [−0.24, +0.81] |

The first six D100 fits end at batch 43, while the daily policy keeps updating through 75. Conversely, the *first* three daily fits end at 37; D500 keeps updating through 69. In the secondary spread-calendar check (fits at 24, 53 and 75), most of D500's apparent three-fit advantage disappeared. Its accuracy interval only just excludes zero; the macro-F1 interval includes zero. Equalizing counts alone does not equalize coverage of the later days.

**Periodicity is exact here.** Every origin batch contributed 25 labels, although some day-ending batches contained fewer than 500 flows. After the 10-batch delay, D's first fit occurs at `10 + ceil(N/25) − 1`. Subsequent fits are `max(ceil(N/25), 6)` batches apart. Observed end-of-batch decisions:

| Policy | Batches after which a new model was fitted | Newly released labels at fit |
| --- | --- | --- |
| B | 11, 24, 37, 53, 68, 75 | 50, 325, 325, 400, 375, 175 |
| D100 | 13, 19, 25, 31, 37, 43, 49, 55, 61, 67, 73, 79 | 100 first, then 150 each (the 6-batch cooldown binds) |
| D250 | 19, 29, 39, 49, 59, 69, 79 | 250 each |
| D500 | 29, 49, 69 | 500 each; respectively **0, 375, 875** are post-onset labels in the cumulative fit |

A periodic batch scheduler at those dates would see the same ordered training rows and use the same deterministic fitting procedure. Calendar days have different numbers of batches, so daily scheduling is a different timetable. There is no variation here to test a benefit unique to sensing label availability instead of counting batches.

## Controlled single refit

The injected onset is the **start of batch 25**; batch 24 is the *last* batch of October 12. Refitting at onset uses 400 released labels, all from **before** onset. The existing oracle refits at 35, when the first 25 qualifying labels arrive. All later waits use actual releases, not a predicted date.

| Oracle | Refit after batch | Wait from onset, batches | Released total / post-onset | Overall acc / F1 (%) | Post-onset acc / F1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| At onset | 25 | 0 | 400 / 0 | 67.32 / 63.07 | 61.37 / 57.42 |
| First release (`B-orc`) | 35 | 10 | 650 / 25 | 67.37 / 63.32 | 61.44 / 57.72 |
| Wait for 100 | 38 | 13 | 725 / 100 | 67.58 / 63.33 | 61.75 / 57.73 |
| Wait for 250 | 44 | 19 | 875 / 250 | 68.49 / 64.18 | 63.05 / 58.90 |
| Wait for 500 | 54 | 29 | 1,125 / 500 | 69.08 / 64.33 | 63.89 / 59.11 |

Against `O-first`, waiting for **100** was inconclusive post-onset: Δaccuracy +0.31 [−0.06, +0.74], ΔF1 +0.01 [−0.80, +0.76]. At **250**, the differences were +1.62 [+1.18, +2.06] and +1.18 [+0.33, +2.04]; at **500**, +2.46 [+1.99, +2.92] and +1.39 [+0.60, +2.18]. Waiting for 500 produced the same *overall accuracy* as daily; its post-onset advantage over daily was inconclusive on both metrics. No deployable policy was given this advance knowledge.

**Same period under all five fitted models.** From batch 55 onward (6,576 evaluation flows), `O-first` scored 61.37% accuracy / 57.07% F1 and `O-500` scored 66.01% / 59.88%. Paired differences were +4.64 [+3.97, +5.37] and +2.81 [+1.95, +3.77]. Both fits included the same 625 pre-onset releases; `O-500` added 475 more post-onset examples. Thus the advantage on this common suffix is present even when both models are already deployed. The whole-period results above also charge the later policy for serving the incumbent while waiting. Label quantity, recency and class composition changed together; this is not a test that isolates any one of those mechanisms.

## Daily performance and recovery

Each entry is evaluation-only **accuracy / macro-F1 (%)**. The [daily table](label-aware-retraining/per_day.csv) includes all measured thresholds and count controls. Recovery is the first post-onset day to meet the last pre-onset frozen day's level, assessed separately for accuracy (80.18%) and F1 (78.68%). No measured policy reached either level by October 17.

| October day | Evaluation rows | A frozen | B daily | D500 | Oracle first | Oracle 500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 2,952 | 81.78 / 82.34 | 81.78 / 82.34 | 81.78 / 82.34 | 81.78 / 82.34 | 81.78 / 82.34 |
| 12 | 3,128 | 80.18 / 78.68 | 80.63 / 77.69 | 80.18 / 78.68 | 80.18 / 78.68 | 80.18 / 78.68 |
| 13 (onset) | 3,239 | 59.22 / 57.93 | 58.69 / 57.38 | 58.66 / 56.78 | 59.06 / 57.88 | 59.22 / 57.93 |
| 14 | 3,867 | 64.24 / 60.63 | 63.38 / 59.61 | 63.82 / 60.41 | 63.41 / 60.78 | 64.24 / 60.63 |
| 15 | 3,536 | 62.58 / 61.36 | 65.36 / 62.26 | 65.70 / 63.86 | 61.99 / 60.95 | 66.18 / 63.99 |
| 16 | 1,618 | 61.99 / 57.94 | 69.28 / 63.28 | 69.10 / 62.90 | 61.93 / 58.41 | 67.06 / 61.04 |
| 17 | 1,666 | 58.76 / 56.26 | 66.03 / 61.71 | 66.15 / 61.59 | 59.84 / 56.82 | 64.29 / 58.91 |

## Uncertainty and scope

- Intervals are pointwise paired 95% bootstrap percentiles (1,000 resamples, seed 0). The same **whole batches** are drawn within each observed day for both arms; class counts are pooled before recomputing macro-F1. An additional leave-one-day-out range in the CSV shows sensitivity to day composition. Neither analysis resamples training runs, model seeds, label plans or folds. Multiple thresholds were examined without multiplicity adjustment.
- One small fold, one injected onset, one deterministic RF seed, one labeling rate. The 13,926 post-onset evaluation rows do not constitute 13,926 independent drift events. The C/E refusal leaves both “does waiting improve PSI?” and “does PSI add value beyond label counts?” **unanswered**. The oracle result supports the proposed explanation as plausible; it cannot establish why PSI performed differently in prior campaigns.
- Throughput is closed-loop replay, including synchronous fits/publication and excluding offline training, initial calibration, setup and scoring. The refit ledger includes per-event fit time, update wall time and RSS. Waiting batches measure how long the incumbent served; the corresponding local replay seconds are **not** field label latency. For example, the oracle's 29-batch wait took about 0.17 s of incumbent serving on this machine.
- One measured run per cell on arm64 macOS 15.8.3 (Python 3.12.0, scikit-learn 1.7.2, NumPy 1.26.4). RSS is sampled every 20 ms over replay and 10 ms during fits; the CSV also gives the fresh process's high-water mark. The secondary spread-calendar replay was collected separately, for its quality contrast. Neither costs nor confidence intervals support a claim across hardware or workloads.

## Reproduction

From the repository root, using the core Python environment and the existing local artifacts:

```sh
PY="$HOME/data/pipeline-runner/venv-mac/bin/python3"   # or .venv/bin/python after uv sync --frozen
W=results/hybrid-rf-knn/workloads/s1f0-100k
M=results/hybrid-rf-knn/artifacts/models/19ea553efa1004aea71571af1bca5f6f46bf35c49c26bab6494521552a2f96ff
OUT="results/label-aware-retraining/s1f0-$(date +%Y%m%d-%H%M%S)"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$PY" -m experiments.label_aware_retraining --workload "$W" --model-dir "$M" --out "$OUT"
"$PY" -m unittest tests.test_label_aware_retraining -v
```

The driver requires a **new** output directory. It calibrates the original RF once, then runs policies sequentially in fresh processes, including the matched-budget controls. `protocol.json` records inputs, monitor provenance and contrasts. Each completed cell has a release ledger, update log, model versions, batch events, predictions and row IDs; refused cells have a refusal record only. `tables/` is generated post-hoc. To regenerate the tables alone: `"$PY" -m experiments.label_aware_analysis "$OUT" --out "$OUT/tables"`.

If the workload is absent, use `"$PY" -m pipeline.workload build configs/workloads/cesnet-s1f0-100k.yaml --source h5:/path/to/CESNET-TLS22-XS.h5 --out "$W"` with the official, hash-pinned XS file. Use the original `model.joblib` **and** `model.json` for the exact deployed bytes. If these are unavailable, reproduce the initial training procedure locally with the following and use the printed model directory as `M` (a fresh fit may have a different serialized hash):

```sh
"$PY" - "$W" <<'PY'
import sys, yaml
from pathlib import Path
from pipeline.kernel.training import train
settings = yaml.safe_load(Path('configs/bench/final/base.yaml').read_text())['model']
print(train(sys.argv[1], {**settings, 'max_model_bytes': 536870912},
            'results/label-aware-retraining/local-training')['path'])
PY
```

**Verification.** All 14 completed cells shared label-store digests and evaluation row IDs; the audit checked the training-row digest at all 51 fits. A and B reproduced the hybrid experiment's saved predictions and confidence arrays exactly. The focused policy tests passed (6/6), including a coordinator replay that checks the model serving the qualifying-release batch. The standalone PSI tests passed (20/20). Full discovery ran 639 tests (32 skipped), with 2 failures and 76 errors outside this experiment: the existing Rust backend/parity tests and the Git executable-mode check for `scripts/ec2/runner-guest.sh`.
