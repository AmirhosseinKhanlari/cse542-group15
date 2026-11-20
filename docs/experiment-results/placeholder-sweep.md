# Placeholder sweep results

This page records results of the [mixed-batch experiment](../developer/mixed-replay.md) for different values of the settings the team has not agreed yet: batch size, normal adware share range and Selfmite schedule. Add a new dated section for each sweep; do not overwrite earlier ones.

## How to run

Variants are defined in `configs/placeholder_sweep.yaml`. Each one starts from `configs/drift_experiment.yaml` and overrides settings by dotted name, for example `windows.size: 500`. Flows are scored once and reused for all variants. Variants therefore cannot change `inputs`, `reference` or `seed`; run those as separate experiments.

```sh
python3 -m experiments.placeholder_sweep --output results/placeholder_sweep_<date>
```

The output directory holds `report.md` (the tables below), `sweep.json` (full summaries with provenance: code version, file hashes), the base config and, per variant, its fully resolved config and batch-level results.

## How to read the columns (current report)

- **K-fold** (development evidence): app-grouped K-fold on detector calibration packages; each fold has its own thresholds. **Frozen**: the final thresholds on normal batches of replay packages, split into app groups. Each normal batch is distinct (no flow reused). The upper bound is a one-sided 95% Clopper-Pearson bound that treats batches as independent; batches share packages, so it is nominal. **Meets acceptance** is yes only if the frozen bound is at most `acceptance_max_rate` (0.05).
- **Paired tables:** each treated batch has a control with the same benign and known-adware rows and the same adware count; only the substituted sub-population differs (Selfmite for a fraction of the adware, or Benign2017 for a fraction of the benign flows). **Degraded batches** are treated batches whose recall fell, or whose benign flag rate rose, by at least 0.05 against their own control. **Alarms when degraded** are detections (the rest are misses); **alarms when not degraded** are unnecessary investigations. **Only treated / only control** are pairs where just one batch alarmed; McNemar p tests them. Changes are means over pairs with 95% bootstrap CIs; pooled rates sum the confusion matrices. Pairs are a common prefix: if a pool runs out at one fraction, every fraction uses the same completed windows.
- **Recall** is recall on flows from adware-labelled captures (P(adware) > 0.20); labels are used for evaluation only.
- Earlier sections used earlier column definitions, described in each section.

## 2026-11-20: first sweep

> **Correction (same day).** In this sweep, when a batch's requested Selfmite count exceeded its drawn adware count, the teammate's `window_counts` raised the batch's total adware count, and the batch tables recorded the drawn share rather than the actual one. As a result:
> - the **selfmite-20** row changed both family and class mix (40 of 64 batches; mean actual adware share 0.216 instead of 0.174);
> - the **selfmite-10** row was affected in 16 of 100 batches;
> - the **share-02-50** replay was affected in 4 of 100 batches, with no change to its reported numbers.
>
> The base, batch-size and share-10-20 rows were not affected. The code now caps Selfmite at the batch's adware count and records the actual shares. See the [paired sweep](#2026-11-20-paired-sweep-after-the-share-fix) below, which replaces the Selfmite rows.

- Inputs: frozen unweighted Random Forest at threshold 0.20, app groups from `splits/app_groups.json`, seed 42 for every variant.
- Base: 1,000-flow batches, adware share 5–30%, then 100 known-only replay batches and 100 batches with Selfmite at 5%.
- Each variant changes one setting from the base.
- Runtime: 81 seconds for all seven variants.
- Artifacts (local, Git-ignored): `results/placeholder_sweep_20261120/`.

Columns in this and the next two v1 sections: *Normal batches tested / Alarms / Upper bound* are the K-fold false-alarm check on detector calibration apps; *Meets 5%?* is yes only if the bound is at most 5%; *Replay alarms* are scheduled-replay batches that alarmed before and after Selfmite was mixed in; *Recall* is the share of adware flows the classifier flags.

| Variant | Batch size | Adware share | Selfmite share | Normal batches tested | Alarms | Upper bound | Meets 5%? | Replay alarms: known only | Replay alarms: with Selfmite | Recall: known only | Recall: with Selfmite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 1000 | 0.05–0.30 | 0.05 | 83 | 6/83 (7%) | 0.138 | no | 5/100 (5%) | 8/100 (8%) | 0.689 | 0.679 |
| batch-500 | 500 | 0.05–0.30 | 0.05 | 183 | 10/183 (5%) | 0.091 | no | 6/100 (6%) | 2/100 (2%) | 0.686 | 0.677 |
| batch-2000 | 2000 | 0.05–0.30 | 0.05 | 41 | 4/41 (10%) | 0.210 | no | 0/100 (0%) | 0/100 (0%) | 0.695 | 0.684 |
| share-10-20 | 1000 | 0.10–0.20 | 0.05 | 94 | 9/94 (10%) | 0.161 | no | 4/100 (4%) | 11/100 (11%) | 0.692 | 0.673 |
| share-02-50 | 1000 | 0.02–0.50 | 0.05 | 59 | 4/59 (7%) | 0.148 | no | 4/100 (4%) | 8/100 (8%) | 0.693 | 0.691 |
| selfmite-10 | 1000 | 0.05–0.30 | 0.1 | 83 | 6/83 (7%) | 0.138 | no | 5/100 (5%) | 7/100 (7%) | 0.689 | 0.666 |
| selfmite-20 | 1000 | 0.05–0.30 | 0.2 | 83 | 6/83 (7%) | 0.138 | no | 5/100 (5%) | 1/64 (2%) (pool ran out) | 0.689 | 0.643 |

The Selfmite variants change only the replay schedule, so their false-alarm check is identical to the base.

Across the whole replay group, the classifier flags 69.6% of known-family adware flows and 63.9% of Selfmite flows.

### Observations

1. **No setting meets the 5% false-alarm target.** Observed rates are 5–10%, and the upper bounds are 9–21%.
2. **Batch size mostly changes how precisely the rate can be measured.** Smaller batches give more distinct test batches: 183 at 500 flows, 41 at 2,000. That tightens the bound (0.091 at 500), but the observed rate stays around 5–10%. At 2,000 flows there are too few test batches to support any claim (bound 0.210).
3. **A wider adware share range uses up known-adware flows faster.** At 2–50% only 59 test batches remain. A narrower range (10–20%) did not lower the alarm rate.
4. **Alarms concentrate in one fold.** In the base variant, the five folds had 0/17, 0/16, 5/19, 0/12 and 1/19 alarming batches. The same fold was highest in every variant (5/41 at 500 flows, 6/22 at 10–20%). The detector calibration group has only 6 adware apps, so each fold's adware apps are missing from that fold's calibration. Some app-specific traffic probably falls outside the calibrated range.
5. **The detector does not react to Selfmite, even at 20% of each batch.** Replay alarm rates with Selfmite (0–11%) are within the range seen before Selfmite arrives. The classifier is only modestly affected: recall falls from 0.689 to 0.643 at a 20% share. For a "check the classifier" alarm, staying quiet is consistent with this small change. It also means this unseen family cannot test whether the alarm would fire on a family the classifier handles badly. The `detection_delay` values in `sweep.json` (0–51 batches) are not meaningful, because pre-onset alarm rates are similar.

### Limitations of the first sweep

- One seed, one app split and one unseen family. The differences between variants are a few alarms each and may not be stable. Repeating with several seeds is cheap (about 4 seconds per variant once flows are scored).
- The replay apps were examined in earlier experiments.
- See the [mixed-batch guide](../developer/mixed-replay.md#limitations) for the recording-period difference between classes and other limitations.

## 2026-11-20: paired sweep after the share fix

> **Superseded by the [fraction-of-adware sweep](#2026-11-20-paired-sweep-with-selfmite-as-a-fraction-of-adware) below.** This sweep capped a whole-batch Selfmite share at the batch's adware count. The class mix stayed correct, but the Selfmite fraction of the adware then varied with the adware share: a low-adware batch at "20%" became all Selfmite. The numbers are kept for the record.

- Same inputs, seed and variants as the first sweep, without the two Selfmite schedule variants. Selfmite shares are now compared in every variant by the **paired check**.
- In each pair, both batches have the same benign flows and the same total adware count. In the second batch, up to the requested share of the batch is moved from known-family adware to Selfmite, capped at the batch's adware count. Requesting 20% therefore gives about 15% on average, recorded as "Mean actual Selfmite share".
- 60 pairs per share. The batch-2000 run at 20% got 43 pairs before Selfmite flows ran out.
- Runtime: 73 seconds. Artifacts (local, Git-ignored): `results/placeholder_sweep_20261120_paired/`.

The false-alarm check and replay results are identical to the first sweep for every row it did not flag as affected. In the table below:

- **Only with Selfmite / Only in control:** pairs where exactly one batch alarmed.
- **McNemar p:** an exact two-sided test on those pairs.
- **Change in F1:** the paired mean, with a 95% bootstrap CI from the teammate's `delta_f1`.

| Variant | Selfmite share requested | Mean actual Selfmite share | Pairs | Alarms: control | Alarms: with Selfmite | Only with Selfmite | Only in control | McNemar p | Recall: control | Recall: with Selfmite | Change in F1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 0.05 | 0.050 | 60 | 3 | 2 | 0 | 1 | 1.00 | 0.702 | 0.671 | -0.011 [-0.017, -0.005] |
| base | 0.10 | 0.094 | 60 | 3 | 4 | 2 | 1 | 1.00 | 0.702 | 0.673 | -0.010 [-0.020, -0.001] |
| base | 0.20 | 0.154 | 60 | 3 | 3 | 2 | 2 | 1.00 | 0.702 | 0.659 | -0.019 [-0.031, -0.007] |
| batch-500 | 0.05 | 0.050 | 60 | 4 | 5 | 1 | 0 | 1.00 | 0.723 | 0.677 | -0.018 [-0.025, -0.010] |
| batch-500 | 0.10 | 0.094 | 60 | 4 | 4 | 1 | 1 | 1.00 | 0.723 | 0.651 | -0.024 [-0.034, -0.014] |
| batch-500 | 0.20 | 0.154 | 60 | 4 | 3 | 1 | 2 | 1.00 | 0.723 | 0.651 | -0.026 [-0.039, -0.011] |
| batch-2000 | 0.05 | 0.050 | 60 | 3 | 3 | 0 | 0 | – | 0.705 | 0.682 | -0.008 [-0.012, -0.003] |
| batch-2000 | 0.10 | 0.094 | 60 | 3 | 5 | 2 | 0 | 0.50 | 0.705 | 0.661 | -0.017 [-0.024, -0.010] |
| batch-2000 | 0.20 | 0.149 | 43 | 3 | 4 | 1 | 0 | 1.00 | 0.709 | 0.642 | -0.027 [-0.038, -0.015] |
| share-10-20 | 0.05 | 0.050 | 60 | 3 | 6 | 3 | 0 | 0.25 | 0.712 | 0.683 | -0.012 [-0.018, -0.006] |
| share-10-20 | 0.10 | 0.100 | 60 | 3 | 6 | 3 | 0 | 0.25 | 0.712 | 0.674 | -0.015 [-0.024, -0.006] |
| share-10-20 | 0.20 | 0.151 | 60 | 3 | 4 | 3 | 2 | 1.00 | 0.712 | 0.655 | -0.023 [-0.035, -0.011] |
| share-02-50 | 0.05 | 0.049 | 60 | 2 | 1 | 0 | 1 | 1.00 | 0.704 | 0.676 | -0.009 [-0.014, -0.003] |
| share-02-50 | 0.10 | 0.092 | 60 | 2 | 4 | 2 | 0 | 0.50 | 0.704 | 0.672 | -0.012 [-0.019, -0.004] |
| share-02-50 | 0.20 | 0.166 | 60 | 2 | 5 | 3 | 0 | 0.25 | 0.704 | 0.660 | -0.020 [-0.031, -0.009] |

### Observations

1. **Selfmite makes the classifier measurably, but slightly, worse.** In every variant and at every share, the paired F1 change is negative, and its 95% CI excludes zero: about -0.01 at 5% Selfmite and -0.02 to -0.03 at about 15%. Recall falls by 0.03 to 0.07.
2. **The detector does not notice.** At most 3 of 60 pairs alarmed only with Selfmite, and up to 2 alarmed only in the control. No McNemar p is below 0.25.
3. Under the alarm's "check the classifier" meaning, this is a miss of a small degradation. Whether a 0.01–0.03 F1 drop should trigger a check is a team decision. Once agreed, it gives the detector a concrete target.
4. The false-alarm conclusions of the first sweep are unchanged. No setting meets the 5% target.

### Limitations of the paired sweep

- Same as the first sweep: one seed, one app split, one unseen family, and replay apps examined before.
- 60 pairs gives little power to detect a small difference in alarm rates; the McNemar p-values reflect that.
- Pairs reuse the same known-adware flows across share levels by design, so levels are not independent of each other.

## 2026-11-20: paired sweep with Selfmite as a fraction of adware

This is the current definition.

- `unseen_fraction` is the **fraction of each batch's adware flows** that are Selfmite instead of known families. With 100 flows and 10 adware, 0.2 means 8 known + 2 Selfmite. The class mix never depends on the Selfmite request, and the family mix within adware is the same in every batch.
- In each pair, both batches have the same benign flows and the same total adware count; only the family of some adware flows differs. Selfmite's share of the whole batch varies with the adware share and is reported as "Mean Selfmite share of batch".
- Fractions 0.25, 0.5 and 1.0 (all adware is Selfmite), 60 pairs each. At 1.0, batch-2000 got 37 pairs and share-02-50 got 49 before Selfmite flows ran out.
- The replay schedule uses fraction 0.25 after 100 known-only batches.
- Same inputs, seed and variants as before. Runtime: 69 seconds. Artifacts (local, Git-ignored): `results/placeholder_sweep_20261120_fraction/`.

The false-alarm check and the known-only replay phase are identical to the previous sweep for every variant; only Selfmite-related results changed.

| Variant | Batch size | Adware share | Selfmite fraction of adware | Normal batches tested | Alarms | Upper bound | Meets 5%? | Replay alarms: known only | Replay alarms: with Selfmite | Recall: known only | Recall: with Selfmite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 1000 | 0.05–0.30 | 0.25 | 83 | 6/83 (7%) | 0.138 | no | 5/100 (5%) | 10/100 (10%) | 0.689 | 0.684 |
| batch-500 | 500 | 0.05–0.30 | 0.25 | 183 | 10/183 (5%) | 0.091 | no | 6/100 (6%) | 1/100 (1%) | 0.686 | 0.680 |
| batch-2000 | 2000 | 0.05–0.30 | 0.25 | 41 | 4/41 (10%) | 0.210 | no | 0/100 (0%) | 3/100 (3%) | 0.695 | 0.684 |
| share-10-20 | 1000 | 0.10–0.20 | 0.25 | 94 | 9/94 (10%) | 0.161 | no | 4/100 (4%) | 8/100 (8%) | 0.692 | 0.679 |
| share-02-50 | 1000 | 0.02–0.50 | 0.25 | 59 | 4/59 (7%) | 0.148 | no | 4/100 (4%) | 7/100 (7%) | 0.693 | 0.688 |

| Variant | Selfmite fraction of adware | Mean Selfmite share of batch | Pairs | Alarms: control | Alarms: with Selfmite | Only with Selfmite | Only in control | McNemar p | Recall: control | Recall: with Selfmite | Change in F1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 0.25 | 0.044 | 60 | 3 | 1 | 0 | 2 | 0.50 | 0.702 | 0.679 | -0.010 [-0.014, -0.005] |
| base | 0.50 | 0.088 | 60 | 3 | 1 | 0 | 2 | 0.50 | 0.702 | 0.675 | -0.011 [-0.019, -0.002] |
| base | 1.00 | 0.177 | 60 | 3 | 4 | 3 | 2 | 1.00 | 0.702 | 0.649 | -0.023 [-0.034, -0.011] |
| batch-500 | 0.25 | 0.044 | 60 | 4 | 4 | 0 | 0 | – | 0.723 | 0.692 | -0.012 [-0.016, -0.007] |
| batch-500 | 0.50 | 0.088 | 60 | 4 | 2 | 0 | 2 | 0.50 | 0.723 | 0.676 | -0.019 [-0.027, -0.010] |
| batch-500 | 1.00 | 0.177 | 60 | 4 | 2 | 1 | 3 | 0.62 | 0.723 | 0.649 | -0.027 [-0.042, -0.012] |
| batch-2000 | 0.25 | 0.044 | 60 | 3 | 3 | 0 | 0 | – | 0.705 | 0.690 | -0.006 [-0.009, -0.002] |
| batch-2000 | 0.50 | 0.088 | 60 | 3 | 4 | 1 | 0 | 1.00 | 0.705 | 0.674 | -0.013 [-0.018, -0.008] |
| batch-2000 | 1.00 | 0.174 | 37 | 3 | 3 | 0 | 0 | – | 0.703 | 0.645 | -0.025 [-0.035, -0.016] |
| share-10-20 | 0.25 | 0.038 | 60 | 3 | 5 | 2 | 0 | 0.50 | 0.712 | 0.689 | -0.010 [-0.015, -0.004] |
| share-10-20 | 0.50 | 0.075 | 60 | 3 | 4 | 1 | 0 | 1.00 | 0.712 | 0.680 | -0.012 [-0.021, -0.004] |
| share-10-20 | 1.00 | 0.151 | 60 | 3 | 4 | 3 | 2 | 1.00 | 0.712 | 0.655 | -0.023 [-0.035, -0.011] |
| share-02-50 | 0.25 | 0.066 | 60 | 2 | 2 | 0 | 0 | – | 0.704 | 0.685 | -0.009 [-0.014, -0.003] |
| share-02-50 | 0.50 | 0.132 | 60 | 2 | 3 | 1 | 0 | 1.00 | 0.704 | 0.676 | -0.012 [-0.020, -0.004] |
| share-02-50 | 1.00 | 0.257 | 49 | 2 | 3 | 1 | 0 | 1.00 | 0.701 | 0.638 | -0.028 [-0.041, -0.015] |

### Observations

1. **The conclusions of the previous sweep hold under the cleaner definition.** Switching known adware to Selfmite lowers F1 in every variant and at every fraction, with every 95% CI below zero. The drop is about 0.01 when a quarter of the adware is Selfmite and 0.02–0.03 when all of it is. Recall falls by 0.02 to 0.06.
2. **The detector still does not respond.** At most 3 of 60 pairs alarmed only with Selfmite. Even with all adware switched to Selfmite (15–26% of the batch), alarms were within one or two of the control. No McNemar p is below 0.5.
3. The degradation grows with the Selfmite fraction, so the paired check gives a dose-response to compare a future detector against. Whether a 0.01–0.03 F1 drop should trigger a check remains a team decision.
4. The false-alarm results are unchanged. No setting meets the 5% target.

### Limitations

- Same as the earlier sweeps: one seed, one app split and one unseen family, and the replay apps were examined before.
- 60 pairs gives little power for small alarm differences.
- Levels share the same control batches and known-adware flows by design.

## 2026-11-20: sweep with v2 app groups and degradation limits

> **Superseded by the [v3 sweep](#2026-11-20-sweep-with-package-disjoint-v3-groups-and-batch-level-alarm-metrics) below. Corrections after an external review:**
> - v2 groups are disjoint by capture, not by package: 42 packages appear in more than one group (5 shared between training and final test), so "new app" could mean another capture of a familiar package.
> - Observation 2 compared a **mean** recall drop with alarm counts. At batch level (recomputed from `results/mixed_replay_20261120_v2/paired_batches.json`), the detector alarmed on 0/8, 2/17 and 2/24 of the batches whose measured recall fell by at least 5 points at fractions 0.25, 0.5 and 1.0, and on 1/32, 1/23 and 1/16 of the other batches. It missed most measured drops, not all of them.
> - Observation 3 is withdrawn (see the note there).
> - Observation 1's "spread over all folds" means alarms occurred in every fold (5, 2, 1, 4, 6), not that they were evenly spread; the bounds are nominal (batches share apps).
> - "Not read" for the final test is true for these runs, but all its captures were evaluated earlier as part of v1 replay.

- **App groups:** `splits/app_groups_v2.json` (see [app groups](../data/app-groups.md)). Training and validation are unchanged, so the same model is used. Detector calibration grows from 122 apps (6 adware) to 448 apps (25 adware, all 9 known families). Replay shrinks to 328 apps (2 Selfmite). A final test group of 328 apps is reserved and not read.
- **Degradation limits (placeholders):** a recall drop of 0.05 or a 5-point rise in benign flows flagged deserves an investigation. In the paired check both batches share their benign flows, so only the recall limit can be crossed there.
- **Paired check:** 40 pairs per fraction, because v2 replay has 7,125 Selfmite flows.
- **Not comparable with earlier sweeps:** the false-alarm check and the replay use different apps.
- Runtime: 68 seconds. Artifacts (local, Git-ignored): `results/placeholder_sweep_20261120_v2/`.

| Variant | Batch size | Adware share | Selfmite fraction of adware | Normal batches tested | Alarms | Upper bound | Meets 5%? | Replay alarms: known only | Replay alarms: with Selfmite | Recall: known only | Recall: with Selfmite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 1000 | 0.05–0.30 | 0.25 | 368 | 18/368 (5%) | 0.072 | no | 8/100 (8%) | 4/100 (4%) | 0.723 | 0.686 |
| batch-500 | 500 | 0.05–0.30 | 0.25 | 742 | 38/742 (5%) | 0.067 | no | 3/100 (3%) | 7/100 (7%) | 0.742 | 0.696 |
| batch-2000 | 2000 | 0.05–0.30 | 0.25 | 180 | 6/180 (3%) | 0.065 | no | 10/100 (10%) | 3/40 (8%) (pool ran out) | 0.712 | 0.681 |
| share-10-20 | 1000 | 0.10–0.20 | 0.25 | 357 | 20/357 (6%) | 0.080 | no | 7/100 (7%) | 3/100 (3%) | 0.729 | 0.684 |
| share-02-50 | 1000 | 0.02–0.50 | 0.25 | 359 | 23/359 (6%) | 0.090 | no | 10/100 (10%) | 8/100 (8%) | 0.716 | 0.684 |

| Variant | Selfmite fraction of adware | Mean Selfmite share of batch | Pairs | Alarms: control | Alarms: with Selfmite | Only with Selfmite | Only in control | McNemar p | Recall: control | Recall: with Selfmite | Recall drop | Crosses limit? | Change in F1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 0.25 | 0.042 | 40 | 1 | 1 | 0 | 0 | – | 0.752 | 0.737 | 0.015 | no | -0.005 [-0.011, -0.000] |
| base | 0.50 | 0.083 | 40 | 1 | 3 | 2 | 0 | 0.50 | 0.752 | 0.722 | 0.030 | no | -0.010 [-0.020, +0.000] |
| base | 1.00 | 0.166 | 40 | 1 | 3 | 2 | 0 | 0.50 | 0.752 | 0.657 | 0.095 | yes | -0.037 [-0.054, -0.020] |
| batch-500 | 0.25 | 0.041 | 40 | 1 | 1 | 0 | 0 | – | 0.719 | 0.697 | 0.022 | no | -0.008 [-0.013, -0.001] |
| batch-500 | 0.50 | 0.083 | 40 | 1 | 1 | 0 | 0 | – | 0.719 | 0.690 | 0.028 | no | -0.012 [-0.024, -0.000] |
| batch-500 | 1.00 | 0.166 | 40 | 1 | 1 | 1 | 1 | 1.00 | 0.719 | 0.669 | 0.050 | yes | -0.022 [-0.042, -0.003] |
| batch-2000 | 0.25 | 0.042 | 40 | 2 | 3 | 1 | 0 | 1.00 | 0.727 | 0.716 | 0.012 | no | -0.005 [-0.010, +0.000] |
| batch-2000 | 0.50 | 0.083 | 40 | 2 | 1 | 0 | 1 | 1.00 | 0.727 | 0.686 | 0.041 | no | -0.017 [-0.024, -0.010] |
| batch-2000 | 1.00 | 0.175 | 20 | 1 | 2 | 1 | 0 | 1.00 | 0.742 | 0.650 | 0.092 | yes | -0.038 [-0.054, -0.023] |
| share-10-20 | 0.25 | 0.037 | 40 | 4 | 5 | 1 | 0 | 1.00 | 0.726 | 0.709 | 0.017 | no | -0.007 [-0.013, -0.001] |
| share-10-20 | 0.50 | 0.073 | 40 | 4 | 5 | 1 | 0 | 1.00 | 0.726 | 0.693 | 0.034 | no | -0.013 [-0.024, -0.003] |
| share-10-20 | 1.00 | 0.146 | 40 | 4 | 5 | 2 | 1 | 1.00 | 0.726 | 0.652 | 0.075 | yes | -0.030 [-0.046, -0.015] |
| share-02-50 | 0.25 | 0.061 | 40 | 4 | 3 | 1 | 2 | 1.00 | 0.757 | 0.731 | 0.027 | no | -0.013 [-0.019, -0.007] |
| share-02-50 | 0.50 | 0.121 | 40 | 4 | 3 | 1 | 2 | 1.00 | 0.757 | 0.706 | 0.052 | yes | -0.024 [-0.031, -0.016] |
| share-02-50 | 1.00 | 0.241 | 28 | 2 | 2 | 0 | 0 | – | 0.738 | 0.654 | 0.084 | yes | -0.039 [-0.055, -0.025] |

False alarms by fold (base): 5/74, 2/74, 1/71, 4/79 and 6/70.

### Observations

1. **Test 1 (normal variation): the detector now behaves as calibrated.** With 25 adware apps in detector calibration, the observed false-alarm rate is 3–6% across settings (4.9% in the base, from 368 test batches), and alarms are spread over all folds. The upper bounds are 6.5–9.0%, so "≤5%" still cannot be claimed. With thresholds calibrated for exactly 5%, the observed rate lands near 5% and the bound sits above it. To claim ≤5%, calibrate for a lower rate; otherwise accept "observed ≈ target." That is a team decision.
2. **Test 2 (degradation limit): the detector does not fire.** Six settings cross the 0.05 recall limit, mostly with all adware switched to Selfmite (recall drops of 0.050–0.095). In those pairs, alarms with Selfmite exceed the control by at most 2 of 40, and no McNemar p is below 0.5.
3. ~~Selfmite hurts the classifier more in v2 replay than in v1; the two v2 Selfmite apps are probably harder.~~ **Withdrawn.** Whole-pool Selfmite recall was 64.9% in v2 against 63.9% in v1, and the two captures are flagged at nearly the same rate (64.7%, 65.1%). The larger drop came mostly from different control batches (control recall 0.752 here against 0.702 in the fraction sweep), so it does not show that these captures are harder.
4. Batch size and share range change these conclusions little.

### Limitations

- One seed, one app split and one unseen family with only 2 replay apps.
- 40 pairs gives little power to detect small alarm differences; a detector that fired on, say, 20% of degraded batches against 3% of controls would still be hard to confirm at this size.
- These runs did not read the final test group, but all its captures were evaluated earlier as part of v1 replay.

## 2026-11-20: sweep with package-disjoint v3 groups and batch-level alarm metrics

This is the current setup. Changes from the v2 sweep, following an external review:

- **App groups:** `splits/app_groups_v3.json`. Detector calibration, replay and final test share no package with each other or with training/validation (24 captures excluded, 17 moved). Training and validation, and therefore the model, are unchanged. Folds, app groups and app pieces are formed by package.
- **Two checks on normal traffic:** the K-fold check (development evidence; each fold has its own thresholds) and a new **frozen-detector check**: the final thresholds on normal batches of replay packages, split into 5 app groups.
- **Calibration budget and acceptance are separate settings** (`detector.calibration_alpha`, `false_alarm_check.acceptance_max_rate`), both 0.05 here.
- **Batch-level alarm metrics:** each treated batch is compared with its own control; alarms are counted for degraded batches (recall drop or benign-flag rise of at least 0.05) and for the others.
- **Benign-shift check (new):** a fraction of each batch's benign flows comes from the Benign2017 collection (recorded in June 2017, like the adware) instead of Benign2015/2016. This tests the benign half of the degradation limit, which the Selfmite check cannot reach because its pairs share benign rows.
- Common-prefix pairs, recorded exhaustion, onset from actual Selfmite rows, unique-fraction and single-onset validation, and full provenance in every output.
- Runtime: 70 seconds. Artifacts (local, Git-ignored): `results/placeholder_sweep_20261120_v3/` (single base run: `results/mixed_replay_20261120_v3/`; it matches the sweep's base variant exactly). Both were reproduced from the clean commit `1aba9aa` (`..._v3_clean/`) with identical results.
- The variants re-use the same packages, so the sweep is a **sensitivity check**, not a replication across families or splits.

### Test 1: alarms on normal traffic

| Variant | Batch size | Adware share | K-fold: alarms | K-fold: nominal upper bound | K-fold: alarms per fold | Frozen: alarms | Frozen: nominal upper bound | Frozen: alarms per app group | Meets acceptance (frozen)? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 1000 | 0.05–0.30 | 17/367 (5%) | 0.069 | 5/73, 3/68, 1/77, 3/72, 5/77 | 23/267 (9%) | 0.120 | 10/71, 4/48, 6/52, 3/53, 0/43 | no |
| batch-500 | 500 | 0.05–0.30 | 29/733 (4%) | 0.054 | 11/146, 0/135, 6/154, 7/146, 5/152 | 47/546 (9%) | 0.108 | 20/141, 10/97, 6/103, 8/108, 3/97 | no |
| batch-2000 | 2000 | 0.05–0.30 | 14/181 (8%) | 0.118 | 6/36, 1/33, 3/38, 2/36, 2/38 | 15/133 (11%) | 0.168 | 5/35, 2/24, 0/26, 7/27, 1/21 | no |
| share-10-20 | 1000 | 0.10–0.20 | 19/357 (5%) | 0.077 | 3/71, 2/66, 2/76, 6/70, 6/74 | 23/265 (9%) | 0.121 | 9/68, 2/47, 4/50, 3/52, 5/48 | no |
| share-02-50 | 1000 | 0.02–0.50 | 20/364 (5%) | 0.079 | 10/79, 0/77, 0/63, 8/67, 2/78 | 33/248 (13%) | 0.174 | 6/55, 4/48, 8/56, 14/61, 1/28 | no |

### Test 2a: Selfmite substitution (fraction of the adware flows)

| Variant | Fraction substituted | Mean substituted share of batch | Pairs | Alarms: control | Alarms: treated | Only treated / only control | McNemar p | Recall: control → treated (pooled) | Drop per pair [95% CI] | Degraded batches | Alarms when degraded | Alarms when not degraded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 0.25 | 0.043 | 40 | 2 | 1 | 0 / 1 | 1.00 | 0.699 → 0.698 | +0.006 [-0.011, +0.022] | 7 | 0/7 (0%) | 1/33 (3%) |
| base | 0.50 | 0.086 | 40 | 2 | 1 | 0 / 1 | 1.00 | 0.699 → 0.675 | +0.027 [-0.002, +0.055] | 17 | 1/17 (6%) | 0/23 (0%) |
| base | 1.00 | 0.173 | 40 | 2 | 3 | 2 / 1 | 1.00 | 0.699 → 0.647 | +0.056 [+0.020, +0.089] | 21 | 0/21 (0%) | 3/19 (16%) |
| batch-500 | 0.25 | 0.043 | 40 | 0 | 0 | 0 / 0 | – | 0.700 → 0.682 | +0.019 [+0.002, +0.036] | 9 | 0/9 (0%) | 0/31 (0%) |
| batch-500 | 0.50 | 0.086 | 40 | 0 | 1 | 1 / 0 | 1.00 | 0.700 → 0.676 | +0.030 [+0.003, +0.055] | 16 | 0/16 (0%) | 1/24 (4%) |
| batch-500 | 1.00 | 0.172 | 40 | 0 | 4 | 4 / 0 | 0.12 | 0.700 → 0.647 | +0.052 [+0.005, +0.099] | 19 | 1/19 (5%) | 3/21 (14%) |
| batch-2000 | 0.25 | 0.048 | 18 | 0 | 0 | 0 / 0 | – | 0.699 → 0.704 | -0.003 [-0.017, +0.011] | 0 | – | 0/18 (0%) |
| batch-2000 | 0.50 | 0.097 | 18 | 0 | 0 | 0 / 0 | – | 0.699 → 0.665 | +0.026 [-0.001, +0.053] | 7 | 0/7 (0%) | 0/11 (0%) |
| batch-2000 | 1.00 | 0.194 | 18 (of 40; substitute ran out) | 0 | 1 | 1 / 0 | 1.00 | 0.699 → 0.647 | +0.040 [+0.002, +0.075] | 8 | 0/8 (0%) | 1/10 (10%) |
| share-10-20 | 0.25 | 0.037 | 40 | 2 | 1 | 0 / 1 | 1.00 | 0.697 → 0.681 | +0.015 [-0.001, +0.031] | 10 | 1/10 (10%) | 0/30 (0%) |
| share-10-20 | 0.50 | 0.075 | 40 | 2 | 1 | 0 / 1 | 1.00 | 0.697 → 0.666 | +0.027 [+0.001, +0.053] | 16 | 1/16 (6%) | 0/24 (0%) |
| share-10-20 | 1.00 | 0.149 | 40 | 2 | 0 | 0 / 2 | 0.50 | 0.697 → 0.645 | +0.054 [+0.007, +0.098] | 19 | 0/19 (0%) | 0/21 (0%) |
| share-02-50 | 0.25 | 0.070 | 25 | 3 | 2 | 0 / 1 | 1.00 | 0.699 → 0.683 | +0.011 [-0.005, +0.028] | 6 | 0/6 (0%) | 2/19 (11%) |
| share-02-50 | 0.50 | 0.139 | 25 | 3 | 2 | 0 / 1 | 1.00 | 0.699 → 0.657 | +0.047 [+0.012, +0.086] | 10 | 2/10 (20%) | 0/15 (0%) |
| share-02-50 | 1.00 | 0.278 | 25 (of 40; substitute ran out) | 3 | 2 | 1 / 2 | 1.00 | 0.699 → 0.647 | +0.043 [-0.004, +0.089] | 11 | 1/11 (9%) | 1/14 (7%) |

### Test 2b: benign shift (fraction of the benign flows from Benign2017)

| Variant | Fraction substituted | Mean substituted share of batch | Pairs | Alarms: control | Alarms: treated | Only treated / only control | McNemar p | Benign flagged: control → treated (pooled) | Rise per pair [95% CI] | Degraded batches | Alarms when degraded | Alarms when not degraded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 0.25 | 0.209 | 40 | 5 | 3 | 0 / 2 | 0.50 | 0.349 → 0.377 | +0.027 [+0.018, +0.035] | 7 | 1/7 (14%) | 2/33 (6%) |
| base | 0.50 | 0.417 | 40 | 5 | 3 | 2 / 4 | 0.69 | 0.349 → 0.395 | +0.046 [+0.030, +0.063] | 18 | 2/18 (11%) | 1/22 (5%) |
| base | 1.00 | 0.834 | 40 | 5 | 11 | 8 / 2 | 0.11 | 0.349 → 0.441 | +0.092 [+0.069, +0.113] | 29 | 10/29 (34%) | 1/11 (9%) |
| batch-500 | 0.25 | 0.208 | 40 | 3 | 3 | 1 / 1 | 1.00 | 0.351 → 0.376 | +0.025 [+0.011, +0.039] | 10 | 2/10 (20%) | 1/30 (3%) |
| batch-500 | 0.50 | 0.417 | 40 | 3 | 2 | 1 / 2 | 1.00 | 0.351 → 0.403 | +0.050 [+0.031, +0.071] | 20 | 1/20 (5%) | 1/20 (5%) |
| batch-500 | 1.00 | 0.835 | 40 | 3 | 4 | 4 / 3 | 1.00 | 0.351 → 0.444 | +0.093 [+0.063, +0.121] | 25 | 4/25 (16%) | 0/15 (0%) |
| batch-2000 | 0.25 | 0.209 | 40 | 8 | 4 | 2 / 6 | 0.29 | 0.348 → 0.375 | +0.027 [+0.020, +0.033] | 6 | 1/6 (17%) | 3/34 (9%) |
| batch-2000 | 0.50 | 0.417 | 40 | 8 | 3 | 3 / 8 | 0.23 | 0.348 → 0.398 | +0.050 [+0.041, +0.058] | 21 | 3/21 (14%) | 0/19 (0%) |
| batch-2000 | 1.00 | 0.835 | 40 | 8 | 19 | 15 / 4 | 0.02 | 0.348 → 0.441 | +0.093 [+0.081, +0.105] | 32 | 19/32 (59%) | 0/8 (0%) |
| share-10-20 | 0.25 | 0.213 | 40 | 5 | 2 | 1 / 4 | 0.38 | 0.349 → 0.377 | +0.028 [+0.016, +0.039] | 10 | 1/10 (10%) | 1/30 (3%) |
| share-10-20 | 0.50 | 0.427 | 40 | 5 | 4 | 3 / 4 | 1.00 | 0.349 → 0.395 | +0.046 [+0.029, +0.060] | 22 | 3/22 (14%) | 1/18 (6%) |
| share-10-20 | 1.00 | 0.854 | 40 | 5 | 10 | 9 / 4 | 0.27 | 0.349 → 0.440 | +0.091 [+0.074, +0.107] | 31 | 10/31 (32%) | 0/9 (0%) |
| share-02-50 | 0.25 | 0.190 | 40 | 5 | 4 | 2 / 3 | 1.00 | 0.347 → 0.382 | +0.035 [+0.025, +0.045] | 12 | 1/12 (8%) | 3/28 (11%) |
| share-02-50 | 0.50 | 0.379 | 40 | 5 | 4 | 4 / 5 | 1.00 | 0.347 → 0.397 | +0.052 [+0.036, +0.070] | 19 | 4/19 (21%) | 0/21 (0%) |
| share-02-50 | 1.00 | 0.758 | 40 | 5 | 8 | 8 / 5 | 0.58 | 0.347 → 0.443 | +0.097 [+0.078, +0.116] | 31 | 7/31 (23%) | 1/9 (11%) |

### Scheduled replay (a quarter of the adware from Selfmite after 100 known-only batches)

| Variant | Selfmite fraction of adware | Alarms before onset | Alarms after onset | First post-onset alarm (batches after onset) | Recall before → after |
| --- | --- | --- | --- | --- | --- |
| base | 0.25 | 1/100 (1%) | 4/100 (4%) | 38 | 0.710 → 0.687 |
| batch-500 | 0.25 | 7/100 (7%) | 8/100 (8%) | 3 | 0.710 → 0.693 |
| batch-2000 | 0.25 | 9/100 (9%) | 6/37 (16%) (pool ran out) | 1 | 0.708 → 0.704 |
| share-10-20 | 0.25 | 8/100 (8%) | 6/100 (6%) | 27 | 0.707 → 0.695 |
| share-02-50 | 0.25 | 3/100 (3%) | 6/100 (6%) | 10 | 0.706 → 0.701 |

### Observations

1. **On new packages, the final detector alarms more often than calibrated.** The K-fold check gives 4–8% across settings (4.6% in the base). The frozen final detector, on replay packages, gives 9–13% (8.6% in the base, nominal bound 12.0%) and varies between app groups (base: 0 to 10 alarms per group). No setting meets a 5% acceptance rate. Calibrating below the requirement is now possible through `calibration_alpha`; whether that is enough is untested.
2. **The detector misses the Selfmite degradation.** With all adware from Selfmite, recall drops by about 0.04–0.06 per pair (CIs above zero in most settings), and roughly half the batches are degraded. Yet across settings only 0–1 degraded batches alarmed. The calibrated normal range of the flag rate is wide (0.32–0.55 in the base), because normal batches vary from 5% to 30% adware. A 5-point recall drop on about 17% adware moves a batch's flag rate by under 1 point, and the share of uncertain predictions does not change. The detector's signals do not see this degradation at this mix variation.
3. **The detector partly detects the benign shift.** With all benign flows from Benign2017, the benign flag rate rises 9 to 10 points per pair, and 16–59% of degraded batches alarmed (base: 10/29), against 0–11% of non-degraded ones. It works best with 2,000-flow batches (19/32; 15 pairs alarmed only with the shift against 4 only in the control, McNemar p = 0.02). In the base run, most of these alarms came from the uncertainty signal (11 of 11; flag rate 3). At smaller shifts (2–5 points), 5–21% of degraded batches alarmed.
4. Per-batch degradation is measured against one paired control from few captures (2 Selfmite captures, one benign collection), so these are noisy estimates for this replay, not general sensitivities. A non-significant McNemar test is not evidence that alarms are unchanged.
5. The scheduled replay's first post-onset alarms (1–38 batches) are within the pre-onset alarm rates (1–9%), so they do not show attribution.

### Limitations

- One seed and one app split; one unseen family (2 replay captures) and one benign shift scenario. The benign-shift scenario was motivated by an earlier observation on v1 replay (Benign2017 is flagged more often), so it is a stress test, not a pre-registered one.
- The bounds are nominal; batches share packages.
- The final test was not read by these runs; all its captures were evaluated earlier as part of v1 replay.
