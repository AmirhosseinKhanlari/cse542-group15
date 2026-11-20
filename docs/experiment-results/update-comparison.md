# Update-strategy results

Results of the [update-strategy comparison](../developer/update-comparison.md) (step 1: scheduled update opportunities). Add a new dated section for each run; do not overwrite earlier ones.

How to read the tables:

- **Recall** is recall on flows from adware-labelled captures, at the 0.20 threshold. **Benign flagged** is the share of benign flows the classifier flags (its false-positive rate), not a detector alarm.
- **vs keep** is the mean per-batch difference from `keep` on the same batches, with a 95% bootstrap CI over batches.
- **With phase labels** means batches after the first update that could use labels from that phase.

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
