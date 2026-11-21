# Update-strategy results

Results of the [update-strategy comparison](../developer/update-comparison.md) (step 1) and the [update-policy comparison](../developer/alarm-policy.md) (step 2). Add a new dated section for each run; do not overwrite earlier ones. **The current results are in the [final section](#2026-11-20-final-results-after-the-second-review)**; earlier sections are kept for the record and marked superseded.

How to read the current tables:

- **Recall** is recall on flows from adware-labelled captures. **Benign flagged** is the share of benign flows the classifier flags (its false-positive rate), not a detector alarm. Keep, incremental and full retrain use the 0.20 threshold; threshold-only re-picks it.
- **vs keep** (or alarm minus scheduled, or continuing minus checkpoint) is the pooled difference over the same flows.
  - The 95% CI resamples apps (packages). It is given only when at least 10 apps carry the metric; otherwise the per-app values are listed. The Selfmite traffic comes from just 2 apps, so no CI is possible there.
  - CIs describe this one plan; they do not cover other plans, seeds or app splits.
- **With phase labels** means batches after the first update that could use labels from that phase.
- **Apps with released labels** had at least one label released when the batch was scored. The scoring model has not necessarily trained on those labels yet.

The earlier sections below used a mean per-batch difference with CIs over batches.

## 2026-11-20: placeholder settings

> **Superseded** by the [re-run with corrected code](#2026-11-20-re-run-after-review-corrected-code-and-statistics) below. An adversarial review and a diagnostic replay found these problems in this section:
> - **Observation 2 was an untested hypothesis stated as fact.** "The reason is label timing and volume, not the strategies themselves" was not supported by the sensitivity run below.
> - **The full-retrain recall gain on known families (observation 3) came almost entirely from one Koodous capture,** whose own labelled flows were in the training data. Without the batches containing that capture, the gain in the normal phase is about −0.003.
> - **The CIs treated batches as independent.** Batches share apps, so the recall CIs were too narrow. The re-run resamples apps instead.
> - **The Selfmite phase used 6,978 of the 7,125 Selfmite flows,** not the expected ~6,100, leaving almost none to spare.
> - **Code issues, fixed in the re-run:**
>   - label sampling shared the plan's random generator;
>   - labels at a skipped incremental opportunity were discarded;
>   - opportunities without labels still counted as refits;
>   - the training timer included copying arrays;
>   - prediction was multi-threaded, so probabilities were not bitwise reproducible.

- **Setup:** frozen v3 baseline (`configs/drift_experiment.yaml`) and `configs/update_comparison.yaml`.
- **Replay:** 135 batches of 1,000 flows. Phases: normal 60, Selfmite 35 (all adware from Selfmite), benign shift 40 (all benign from Benign2017).
- **Labels:** 50 per batch, released 10 batches later.
- **Updates:** an opportunity after every 20th batch (6 in total).
- **Artifacts** (local, Git-ignored): `results/update_comparison_20261120_paired/`. It is identical to the first run `results/update_comparison_20261120/`, which used a less useful before/after summary. The runs used uncommitted code (provenance `dirty: true`); the inputs are identified by their hashes.
- **Runtime:** 3 minutes; peak memory 3.4 GiB, after freeing the old forest before each refit (5.9 GiB without that).

### Quality per phase (all batches)

| Phase | Batches | Recall: keep / incremental / full | Benign flagged: keep / incremental / full | F1: keep / incremental / full |
| --- | --- | --- | --- | --- |
| normal | 60 | 0.709 / 0.703 / 0.724 | 0.353 / 0.344 / 0.350 | 0.429 / 0.432 / 0.438 |
| selfmite | 35 | 0.648 / 0.637 / 0.647 | 0.339 / 0.327 / 0.331 | 0.431 / 0.432 / 0.435 |
| benign_shift | 40 | 0.713 / 0.733 / 0.737 | 0.429 / 0.421 / 0.428 | 0.387 / 0.399 / 0.398 |

### Difference from keep, after an update could use the phase's labels

| Phase | Batches | Strategy | Recall vs keep [95% CI] | Benign flagged vs keep [95% CI] |
| --- | --- | --- | --- | --- |
| normal | 40 | incremental | -0.008 [-0.014, -0.003] | -0.013 [-0.015, -0.011] |
| normal | 40 | full_retrain | +0.028 [+0.005, +0.056] | -0.004 [-0.009, -0.000] |
| selfmite | 15 | incremental | -0.003 [-0.011, +0.005] | -0.008 [-0.013, -0.004] |
| selfmite | 15 | full_retrain | +0.000 [-0.010, +0.011] | -0.010 [-0.016, -0.004] |
| benign_shift | 15 | incremental | +0.015 [-0.005, +0.036] | -0.006 [-0.013, +0.000] |
| benign_shift | 15 | full_retrain | +0.014 [-0.006, +0.037] | -0.003 [-0.008, +0.003] |

### Costs

| Strategy | Updates performed | Labels used in training | Training seconds | Inference seconds | Trees at end | Tree nodes at end |
| --- | --- | --- | --- | --- | --- | --- |
| keep | 0 of 6 | 0 | 0.0 | 5.6 | 100 | 15,504,786 |
| incremental | 6 of 6 | 5,500 | 0.2 | 5.7 | 160 | 15,521,424 |
| full_retrain | 6 of 6 | 5,500 | 133.6 | 5.2 | 100 | 15,667,606 |

### Labels available at each update

| Update after batch | Labels released | Selfmite labels | Benign2017 labels |
| --- | --- | --- | --- |
| 19 | 500 | 0 | 0 |
| 39 | 1,500 | 0 | 0 |
| 59 | 2,500 | 0 | 0 |
| 79 | 3,500 | 101 | 0 |
| 99 | 4,500 | 296 | 0 |
| 119 | 5,500 | 353 | 631 |

### Observations

1. **Under these settings, neither update strategy repairs the shifts.**
   - In the Selfmite phase, recall stays at keep's level: incremental −0.003 [−0.011, +0.005], full retrain +0.000 [−0.010, +0.011].
   - In the benign-shift phase, the benign flag rate stays about 8 points above the normal phase (0.429 against 0.353 for keep), and neither strategy lowers it measurably.
2. **The reason is label timing and volume, not the strategies themselves.** Only one update falls inside each shifted phase after its labels arrive, and it sees few of them.
   - Selfmite: 101 labels at the update after batch 79, out of about 489,000 rows for full retrain, or about 100 of the 1,000 labels behind 10 new trees out of 140 for incremental.
   - Benign2017: its first 631 labels arrive at the update after batch 119, leaving 15 batches.
   - This is a property of the placeholder label budget (5% of flows), delay (10 batches) and schedule (every 20 batches), not evidence that updating cannot help.
3. **On known families, full retrain helps a little and incremental mostly trades recall for fewer benign flags.** Normal phase, after labels: full retrain recall +0.028 [+0.005, +0.056]; incremental benign flagged −0.013 [−0.015, −0.011] with recall −0.008.
4. **Costs differ by orders of magnitude.** Full retrain spent 134 seconds training (about 22 seconds per refit, all cores) against 0.2 seconds for incremental, for similar quality. Both used the same 5,500 labels, and inference cost is similar.

### Limitations

- One plan, one seed and one app split; one unseen family (2 replay captures) and one benign shift scenario.
- Scheduled opportunities only: this does not show what alarm-triggered updates would do (step 2).
- The CIs treat batches as independent; batches share packages.

## 2026-11-20: sensitivity, plentiful and timely labels

> **Superseded** by the [re-run with corrected code](#2026-11-20-re-run-after-review-corrected-code-and-statistics) below. Corrections from the review and the diagnostic replay:
> - **"Even with over 1,000 Selfmite labels" is wrong.** No model that scored a Selfmite batch had more than 964 Selfmite labels (batches 90-94 only; 534 on average over the measured batches). The 1,113 labels released after batch 94 only reached benign-shift batches.
> - **Incremental's Selfmite recall loss was not caused by the trees fitted on Selfmite labels.** It was caused by the 120 trees added during the normal phase, which never saw Selfmite and score it like benign traffic. With equal votes, they pull the forest's probabilities down. The loss was already −0.078 in batches 60-64, before any Selfmite label was used. About two-thirds of it is due to the fixed 0.20 threshold; the rest is a real loss of ranking quality (AUC 0.710 → 0.698). The trees fitted on Selfmite labels generalised weakly (AUC 0.53-0.60 on later Selfmite flows).
> - **Incremental's 6.9-point benign-shift reduction was not adaptation to Benign2017.** The same reduction (−6.8 points) was already present in batches 95-99, before any Benign2017 label was used. Incremental lowered flag rates in every phase.
> - **"Labelling matters more than the update rule" is unsupported.** The two runs change label budget, delay and schedule together, and within this run the update rule made large differences.
> - **The full-retrain recall gains came mostly from one Koodous capture,** whose labelled flows were in training.
> - **The inference-time comparison was a single noisy run:** full retrain, with 100 trees like keep, was also 55% slower than keep.

- **Config:** `configs/update_comparison_generous_labels.yaml`, the same as above except 200 labels per batch (20% of flows), a 2-batch delay and an update opportunity after every 5th batch (26 in total). This asks whether the strategies can recover at all when labels are generous; it is not a proposal for realistic labelling.
- **Plans differ slightly.** Label sampling shares the plan's random generator, so this plan's batches differ from the placeholder run's in their adware-share draws. Compare strategies within a run, not `keep` across runs.
- **Artifacts** (local, Git-ignored): `results/update_comparison_20261120_generous_labels/`. Runtime 12 minutes; peak memory 3.5 GiB; uncommitted code (`dirty: true`).

### Quality per phase (all batches)

| Phase | Batches | Recall: keep / incremental / full | Benign flagged: keep / incremental / full | F1: keep / incremental / full |
| --- | --- | --- | --- | --- |
| normal | 60 | 0.712 / 0.719 / 0.736 | 0.353 / 0.334 / 0.347 | 0.420 / 0.434 / 0.434 |
| selfmite | 35 | 0.644 / 0.585 / 0.636 | 0.335 / 0.299 / 0.324 | 0.398 / 0.389 / 0.401 |
| benign_shift | 40 | 0.710 / 0.696 / 0.731 | 0.430 / 0.361 / 0.425 | 0.403 / 0.432 / 0.414 |

### Difference from keep, after an update could use the phase's labels

| Phase | Batches | Strategy | Recall vs keep [95% CI] | Benign flagged vs keep [95% CI] |
| --- | --- | --- | --- | --- |
| normal | 55 | incremental | +0.012 [-0.007, +0.039] | -0.020 [-0.025, -0.015] |
| normal | 55 | full_retrain | +0.031 [+0.011, +0.059] | -0.005 [-0.010, -0.001] |
| selfmite | 30 | incremental | -0.058 [-0.070, -0.045] | -0.036 [-0.043, -0.026] |
| selfmite | 30 | full_retrain | -0.009 [-0.015, -0.004] | -0.012 [-0.016, -0.009] |
| benign_shift | 35 | incremental | -0.006 [-0.033, +0.027] | -0.069 [-0.077, -0.061] |
| benign_shift | 35 | full_retrain | +0.030 [+0.009, +0.054] | -0.005 [-0.009, -0.001] |

### Costs

| Strategy | Updates performed | Labels used in training | Training seconds | Inference seconds | Trees at end | Tree nodes at end |
| --- | --- | --- | --- | --- | --- | --- |
| keep | 0 of 26 | 0 | 0.1 | 5.4 | 100 | 15,504,786 |
| incremental | 26 of 26 | 25,600 | 0.8 | 8.9 | 360 | 15,570,592 |
| full_retrain | 26 of 26 | 25,600 | 672.4 | 8.4 | 100 | 16,219,932 |

Shifted-traffic labels available: Selfmite 93 at the first in-phase update (after batch 64), 639 after batch 79 and 1,113 after batch 94. Benign2017: 483 after batch 99, rising to 5,420 after batch 129.

### Observations

1. **With generous labels, incremental updates largely undo the benign shift.** In the benign-shift phase, incremental lowers the benign flag rate by 6.9 points against keep [−7.7, −6.1] (pooled 0.429 → 0.360), with no significant recall change (−0.006 [−0.033, +0.027]). Keep's benign flag rate rises about 7.7 points from the normal to the benign-shift phase (0.353 → 0.430), so most of that rise is removed.
2. **Neither strategy recovers Selfmite recall, even with over 1,000 Selfmite labels.** Full retrain: −0.009 [−0.015, −0.004]. Incremental: −0.058 [−0.070, −0.045], together with 3.6 points fewer benign flags. In this phase incremental updates lower adware probabilities overall, so both recall and false positives fall at the fixed 0.20 threshold.
   - One untested explanation: the Selfmite flows the base model misses may look like ordinary benign traffic at the flow level (labels come from the capture), and new trees fitted on small, imbalanced label sets push probabilities down.
3. **Full retrain helps known-family recall a little and barely changes false positives.** Recall rises about 3 points in the normal and benign-shift phases, but the benign flag rate moves by only about half a point: a few thousand new labels are diluted among roughly 490,000 training rows.
4. **The cost gap stays large.** 672 seconds of training for full retrain (26 refits) against 0.8 seconds for incremental. Incremental's growing forest (360 trees) makes inference about 65% slower than keep.
5. **Labelling matters more than the update rule.** Under the placeholder labelling, no strategy could react in time. With generous labelling, the cheap incremental update was the only one that repaired a shift, and it hurt on another. The threshold was not re-tuned after updates; that interacts with the incremental trade-off and is untested.

### Limitations

- Same as above: one plan, one seed and one app split; one unseen family (2 replay captures) and one benign shift.
- The 0.20 decision threshold stays fixed after every update.

## 2026-11-20: re-run after review (corrected code and statistics)

> **Superseded** by the [final section](#2026-11-20-final-results-after-the-second-review). A second review (external and an adversarial verification pass) found claims in this section stronger than the data. The final section re-runs everything with corrected reporting and states the claims the data support.

This is the current result. Code fixes:
- labelled rows are drawn with a separate generator, so both configs produce identical batches;
- opportunities without new labels are skipped;
- labels from a skipped incremental opportunity carry over;
- the training timer excludes array copying;
- prediction is single-threaded.

Phases: normal 60, Selfmite 30 (5,664 of the 7,125 Selfmite flows used), benign shift 40. Differences from keep are pooled over the same flows, with 95% CIs that **resample apps (packages)**. Artifacts: `results/update_comparison_20261120_fixed/` (placeholder: 50 labels per batch, delay 10, update every 20 batches) and `results/update_comparison_20261120_fixed_generous/` (200 labels, delay 2, every 5 batches). Both were run from uncommitted code on top of `b59b2c7`; the code was committed right after.

| Comparison with keep | Placeholder labels | Generous labels |
| --- | --- | --- |
| Selfmite recall, batches after Selfmite labels reached a model: incremental | −0.013 [−0.019, −0.007] | −0.037 [−0.041, −0.031] |
| same: full retrain | +0.004 [+0.002, +0.006] | −0.002 [−0.009, +0.004] |
| Most Selfmite labels in any model that scored Selfmite batches | 115 | 914 |
| Selfmite recall **before** any Selfmite label: incremental | −0.024 [−0.028, −0.020] | −0.083 [−0.089, −0.070] |
| Benign flagged, benign-shift batches after Benign2017 labels: incremental | −0.021 [−0.028, −0.014] | −0.058 [−0.069, −0.051] |
| same: full retrain | −0.005 [−0.010, +0.002] | −0.007 [−0.011, −0.000] |
| Benign flagged, benign-shift batches **before** any Benign2017 label: incremental | −0.021 [−0.026, −0.018] | −0.054 [−0.073, −0.036] |
| Training seconds: incremental / full retrain | 0.23 / 158 | 1.0 / 739 |

Full tables are in each run's `report.md`.

### Observations

1. **Neither update rule adapts to the shifts in a targeted way.**
   - **Selfmite:** full retrain leaves Selfmite recall unchanged, even with up to 914 Selfmite labels. Incremental lowers it, and the loss is largest before any Selfmite label is used.
   - **Benign shift:** incremental's lower benign flag rate is the same size before Benign2017 labels arrive as after. With generous labels it is also about the same on apps without released labels (−0.054) as on apps with them (−0.059).
2. **Incremental mainly lowers all adware probabilities.** Its added trees are fitted on small, mostly benign label sets and have equal votes. That works like raising the decision threshold: fewer benign flags in every phase, and lost recall where the original model's probabilities were close to 0.20 (Selfmite). The diagnostic replay attributed about two-thirds of the Selfmite loss to the fixed threshold, and the rest to a real loss of ranking quality.
3. **Full retrain changes little, at about 700 times the training time.**
   - Its known-family recall gains are concentrated in one app. With generous labels the normal-phase gain is +0.025 [+0.001, +0.068]; 76% of it comes from one app, and it falls to +0.007 without that app.
   - Its inference also took longer in both runs (31.7 s against keep's 9.8 s with generous labels). This was not investigated and may be a timing artifact.
4. **Updated models are scored on the same replay apps that supplied labels.** All Selfmite flows came from apps with released labels. Splits by app are in each `report.md`.

### Limitations

- One plan, one seed and one app split; one unseen family (2 replay captures) and one benign shift.
- The CIs resample apps within this one plan; they do not cover other plans, seeds or splits.
- The 0.20 threshold stays fixed after every update. A threshold-only update (re-tune the threshold on released labels) is the natural next baseline: observation 2 suggests incremental's benefit may come mostly from moving the threshold.

## 2026-11-20: adding a threshold-only strategy

> **Superseded** by the [final section](#2026-11-20-final-results-after-the-second-review). A second review (external and an adversarial verification pass) found claims in this section stronger than the data. The final section re-runs everything with corrected reporting and states the claims the data support.

**Threshold-only** (`retune_threshold`) keeps the frozen forest. At each update opportunity it re-picks the decision threshold on all released labels, with the rule that chose 0.20 on validation: highest F1 over 0.05–0.95, ties broken by precision, then by the higher threshold. It asks how much of an update's effect is only a threshold move.

- **Artifacts:** `results/update_comparison_20261120_threshold/` (placeholder labels) and `results/update_comparison_20261120_threshold_generous/` (generous labels). Uncommitted code on top of `c42f2d0`.
- **Reproducibility:** keep, incremental and full retrain gave per-batch and per-app results identical to the re-run above, in both configurations.
- **Thresholds chosen:** 0.35 at the first three updates, then 0.30 (placeholder labels); 0.25, then 0.30 (generous labels).

| Phase (all batches) | Recall: keep / threshold-only (placeholder) | Benign flagged: keep / threshold-only (placeholder) | Recall: keep / incremental / threshold-only (generous) | Benign flagged: keep / incremental / threshold-only (generous) |
| --- | --- | --- | --- | --- |
| normal | 0.711 / 0.592 | 0.353 / 0.241 | 0.711 / 0.725 / 0.605 | 0.353 / 0.336 / 0.244 |
| selfmite | 0.642 / 0.455 | 0.341 / 0.192 | 0.642 / 0.596 / 0.496 | 0.341 / 0.303 / 0.220 |
| benign_shift | 0.703 / 0.577 | 0.430 / 0.288 | 0.703 / 0.701 / 0.577 | 0.430 / 0.373 / 0.288 |

### Observations

1. **Re-picking the threshold for F1 is a different operating point, not a repair.** On this replay traffic, the F1 rule prefers a higher threshold (0.25–0.35) than the recall-first 0.20. That cuts benign flags by about 11–16 points but loses about 12–19 points of recall in every phase (app-clustered CIs exclude zero). F1 changes little.
2. **Incremental is not simply this threshold move.** In the benign-shift phase with generous labels, incremental cuts benign flags by about 6 points while matching keep's recall (0.701 against 0.703). Threshold-only cuts more but loses 13 points of recall.
   - Earlier diagnostic, Selfmite phase: there incremental did worse than keep at a matched benign flag rate.
   - Not tested: whether incremental beats a threshold set to match its benign flag rate in the benign-shift phase. That would need per-flow probabilities, which are not saved.
3. **The choice of objective matters more than the update rule.** The F1 rule and the team's recall-first choice pick very different thresholds on the same model, and the resulting difference in benign flags and recall is far larger than anything the model updates produced.

## 2026-11-20: step 2, scheduled versus alarm-triggered updates

> **Superseded** by the [final section](#2026-11-20-final-results-after-the-second-review). A second review (external and an adversarial verification pass) found claims in this section stronger than the data. The final section re-runs everything with corrected reporting and states the claims the data support.

See the [step-2 guide](../developer/alarm-policy.md).

- **Placeholder settings:** step-1 plan, labels and schedule (50 labels per batch, delay 10, every 20 batches); alarm policy with a 10-batch cooldown; detector recalibrated after every performed update.
- **The detector checks every batch** with each strategy's current model and threshold.
- **Its initial thresholds equal the v3 baseline's exactly** (checked in the run).
- **Artifacts:** `results/alarm_policy_20261120/`. Runtime 9 minutes; peak memory 4.2 GiB; uncommitted code on top of `c42f2d0`.

| Strategy | Policy | Alarms: normal / Selfmite / benign shift | Updates performed (after batch) | Recall: normal / Selfmite / benign shift | Benign flagged: normal / Selfmite / benign shift | Training s |
| --- | --- | --- | --- | --- | --- | --- |
| keep | either | 6 / 3 / 11 | 0 | 0.711 / 0.642 / 0.703 | 0.353 / 0.341 / 0.430 | 0 |
| incremental | scheduled | 6 / 4 / 5 | 6 (every 20th) | 0.708 / 0.622 / 0.701 | 0.346 / 0.326 / 0.409 | 0.2 |
| incremental | alarm | 6 / 2 / 5 | 6 (13, 28, 46, 88, 99, 118) | 0.707 / 0.618 / 0.706 | 0.342 / 0.322 / 0.405 | 0.2 |
| full retrain | scheduled | 6 / 4 / 8 | 6 (every 20th) | 0.717 / 0.640 / 0.724 | 0.350 / 0.336 / 0.428 | 123 |
| full retrain | alarm | 6 / 3 / 10 | 8 (13, 28, 46, 65, 88, 99, 109, 124) | 0.722 / 0.641 / 0.727 | 0.351 / 0.336 / 0.428 | 163 |
| threshold only | scheduled | 7 / 4 / 11 | 6 (every 20th) | 0.592 / 0.455 / 0.577 | 0.241 / 0.192 / 0.288 | 0.8 |
| threshold only | alarm | 6 / 5 / 11 | 9 (13, 28, 46, 65, 84, 94, 107, 117, 128) | 0.554 / 0.460 / 0.577 | 0.218 / 0.193 / 0.288 | 1.3 |

Phases: normal (batches 0-59), Selfmite (60-89), benign shift (90-129). Alarm minus scheduled, on the same flows with app-resampled CIs:
- **Incremental and full retrain:** within ±0.5 points in every phase.
- **Threshold only:** −3.7 points recall [−5.7, −1.4] and −2.3 points benign flagged in the normal phase. Its alarm-triggered updates came earlier (after batches 13, 28 and 46 instead of 19 and 39), so more normal batches used the higher threshold. Little or no difference in the shifted phases.

### Observations

1. **The alarm does not save updates or compute here.** With a 10-batch cooldown, alarm-triggered policies performed as many updates as the 20-batch schedule, or more (6, 8 and 9 against 6). They also needed 13-22 investigations, against none for the schedule. Full retrain spent 163 s instead of 123 s.
2. **Most alarm-triggered updates follow false alarms in normal traffic.** The first three updates of every strategy came after alarms in the normal phase (batches 13, 28, 46): the detector alarms on about 10% of normal batches.
3. **The alarms track the benign shift, not Selfmite.** For keep, 11 of 40 benign-shift batches alarmed, against 3 of 30 Selfmite batches and 6 of 60 normal batches, consistent with the detector checks. But as step 1 showed, no update strategy repaired the benign shift's extra flags, so these alarms gave nothing to act on.
4. **Quality barely changes between policies.** Where updates do not help, choosing when to apply them does not matter much.
5. **Under these placeholder settings, the frozen detector's alarm is not worth its investigations as an update trigger.** That could change with a less noisy detector (e.g. a lower calibration budget or a sustained-alarm rule), labels requested only during investigations, or an update rule that actually repairs a shift. None of these were tested.

### Limitations

- One plan, one seed, one app split; placeholder labelling, cooldown and recalibration setting.
- Labels arrive continuously under both policies. Investigations are only counted, not costed.
- The CIs resample apps within this one plan.

## 2026-11-20: final results after the second review

- **Artifacts** (local, Git-ignored):
  - step 1: `results/update_comparison_20261120_final/` (placeholder labels) and `..._final_generous/`;
  - step 2: `results/alarm_policy_20261120_final/`;
  - checkpoint check: `results/update_checkpoint_20261120_final/` and `..._final_generous/`.
- **Code:** the runs used the code committed with this section. It was uncommitted at run time, on top of `c42f2d0`, and no code changed after the runs started.
- **Reproducibility:** every step-2 per-batch output (confusion matrices and detector signals, all 8 runs) is identical to the earlier step-2 run's. Full tables are in each run's `report.md`.

| Comparison (pooled; app-resampled 95% CI, or per-app values for the 2 Selfmite apps) | Placeholder labels | Generous labels |
| --- | --- | --- |
| Selfmite recall vs keep, batches after Selfmite labels: incremental | −0.013 (apps −0.019, −0.007) | −0.037 (−0.031, −0.041) |
| same: full retrain | +0.004 (+0.006, +0.002) | −0.002 (−0.009, +0.004) |
| Checkpoint check, Selfmite recall, incremental: continuing minus checkpoint | +0.005 (+0.005, +0.005) | +0.017 (+0.012, +0.021) |
| same: checkpoint minus keep | −0.018 (−0.024, −0.013) | −0.054 (−0.042, −0.062) |
| Checkpoint check, benign shift, incremental: continuing minus checkpoint, recall / benign flagged | +0.005 [−0.004, +0.014] / −0.002 [−0.006, +0.001] | −0.015 [−0.024, −0.008] / −0.017 [−0.021, −0.013] |
| Checkpoint check, full retrain: continuing minus checkpoint, Selfmite recall | −0.004 (−0.005, −0.004) | −0.007 (−0.010, −0.005) |
| Threshold-only vs keep, all batches: recall / benign flagged | −0.119 to −0.187 / −0.112 to −0.149 | −0.106 to −0.147 / −0.109 to −0.142 |
| Training seconds: incremental / full retrain | 0.22 / 130 (6 refits) | 0.85 / 575 (25 refits) |

### What the data support

1. **Selfmite:**
   - **Full retrain** stayed at keep's level.
   - **Incremental** stayed below keep's level and did not recover to it. Continuing to update with Selfmite labels did raise its Selfmite recall over the checkpoint (both apps), so "did not learn" would be too strong.
   - **Incremental's loss came before any Selfmite label.** The checkpoint model, which never saw a Selfmite label, was already below keep: the trees added during the normal phase caused the loss.
2. **Incremental is not purely a threshold move, but it mostly behaves like one.**
   - **It re-ranks.** In batch 77 (generous), it gets more true positives than keep (87 against 83 of 162) and fewer false positives (241 against 297); a threshold change cannot do both.
   - **Its benign-shift recall match with keep (generous) comes from 2 apps,** Koodous `7865…` (+130 TP) and Gooligan `eda506…` (+110 TP). These are the two apps with the most released labels (303 and 845; the other 16 apps had 49-212).
   - **On the other 16 apps it loses 250 TP: −5.4 points [−7.3, −3.5].** Their recall (0.620) lies on the keep → threshold-only line at the same benign flag rate (0.619).
   - **In the checkpoint check, its later benign-shift updates traded 0.88 points of recall per point of benign flags,** the same ratio as threshold-only against keep (0.88).
   - In short: incremental adapts to heavily labelled apps; elsewhere it looks like a threshold move.
3. **"Released labels" is a real qualifier.** 2,333 of 5,664 Selfmite flows (41%, placeholder) and 777 (14%, generous) were scored before their app had any released label. The superseded statement that all Selfmite flows came from apps with released labels holds only after the first Selfmite-label update.
4. **The threshold difference comes from the selection data, not the objective.**
   - The same F1 rule chose 0.20 on validation (21.8% adware) and picks 0.25-0.35 on released replay labels (17.6% adware in the plan).
   - The superseded observation that "the choice of objective matters more" is withdrawn.
5. **Full retrain costs about 600 (placeholder) to 680 (generous) times incremental's training time** (about 22 s per refit), for small gains concentrated in a few apps.
6. **Step 2** (placeholder labelling; `report.md` has the full table):
   - **Investigations exist only under the alarm policy:** 13 (incremental) to 22 (threshold-only). Under the schedule, alarms are recorded but not acted on.
   - **The alarm policy performed as many updates as the schedule or more:**
     - incremental: 6;
     - full retrain: 8, taking 172 s of training against 130 s;
     - threshold-only: 16 performed, of which 5 changed the threshold (against 6 and 2 under the schedule).
   - **The first three alarm-triggered updates of every strategy followed alarms in normal traffic** (after batches 13, 28 and 46): 3 of 6 for incremental, 3 of 8 for full retrain.
   - **Alarm minus scheduled:**
     - incremental and full retrain: within ±0.5 points;
     - threshold-only: −3.7 points of normal-phase recall [−5.7, −1.5], because its effective updates came earlier.
   - **The run reports "initial thresholds equal the v3 baseline's: False".**
     - Cause: the calibration apps are rescored with all cores, which is not bitwise deterministic. One flow at exactly P = 0.20 lands on either side in 5 of 12 repeated calibrations.
     - Effect: the bootstrap means and SDs (`flag_mean`, `flag_sd`, `unc_mean`, `unc_sd`) move in the 6th decimal. The alarm thresholds (`flag_lo`, `flag_hi`, `unc_hi`, PSI) are unchanged, so no alarm changed.
7. **The diagnostic figures in the superseded sections were not repeated on these runs:** "two-thirds due to the threshold", AUC 0.710 → 0.698, and the matched-benign-flag comparison. They came from the code before the fixes.

### Limitations

- One plan, one seed and one app split; one unseen family (2 Selfmite apps, so no CIs there) and one benign shift.
- CIs resample apps within this plan.
- Keep, incremental and full retrain use the fixed 0.20 threshold.
- The 16-app CI and the label counts come from a separate check of these runs' outputs, not from the run reports.
