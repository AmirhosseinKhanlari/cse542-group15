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

### Limitations

- One seed, one app split and one unseen family. The differences between variants are a few alarms each and may not be stable. Repeating with several seeds is cheap (about 4 seconds per variant once flows are scored).
- The replay apps were examined in earlier experiments.
- See the [mixed-batch guide](../developer/mixed-replay.md#limitations) for the recording-period difference between classes and other limitations.
