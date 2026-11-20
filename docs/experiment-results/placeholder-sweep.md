# Placeholder sweep results

This page records results of the [mixed-batch experiment](../developer/mixed-replay.md) for different values of the settings the team has not agreed yet: batch size, normal adware share range and Selfmite schedule. Add a new dated section for each sweep; do not overwrite earlier ones.

## How to run

Variants are defined in `configs/placeholder_sweep.yaml`. Each one starts from `configs/drift_experiment.yaml` and overrides settings by dotted name, for example `windows.size: 500`. Flows are scored once and reused for all variants. Variants therefore cannot change `inputs`, `reference` or `seed`; run those as separate experiments.

```sh
python3 -m experiments.placeholder_sweep --output results/placeholder_sweep_<date>
```

The output directory holds `report.md` (the table below), `sweep.json` (full summaries) and one folder per variant with its batch-level results.

## How to read the columns

- **Normal batches tested / Alarms / Upper bound:** the false-alarm check on detector calibration apps. Each normal batch is distinct (no flow reused). The upper bound is a one-sided 95% Clopper-Pearson bound on the alarm rate. **Meets 5%?** is yes only if the bound is at most 5%, which needs at least 59 batches with no alarm.
- **Replay alarms:** batches that alarmed in the scheduled replay of replay apps, before and after Selfmite is mixed in.
- **Recall:** the share of adware flows the classifier flags (P(adware) > 0.20) in those replay phases. Labels are used for evaluation only.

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
