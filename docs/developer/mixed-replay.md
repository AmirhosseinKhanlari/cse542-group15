# Mixed-batch replay and detector checks

`experiments/mixed_replay_check.py` replaces time-ordered replay with **mixed batches**: each batch combines shuffled pieces of many apps, and its adware share is drawn from an assumed range of normal traffic. It tests the drift detector in two ways:

1. how often it alarms on normal traffic;
2. whether it alarms when the classifier's performance degrades past an agreed limit.

**What an alarm means here:** the traffic looks different from normal, so check whether the classifier is still reliable. An alarm is not a retraining decision, and no retraining or decision engine runs. Detector alarms are also not classifier false positives: the frozen classifier itself flags about 38% of benign flows at the 0.20 threshold.

## Why time-ordered replay was replaced

All adware in the dataset was recorded on 2017-06-13..16. Benign traffic comes from three collections, each recorded in a different period: Benign2017 (June 2017), Benign2016 (July) and Benign2015 (August). Time-ordered batches are therefore almost all-benign or all-adware: of 91 full batches in the [0.20-threshold chronological replay](drift-detection.md#selected-020-baseline-chronological-real-replay-2026-11-04), 65 were 0% adware and 23 were 100% adware, and the detector alarmed on 80. Mixed batches avoid this artifact of collection order. They are a controlled simulation, not a reconstruction of deployment chronology.

Mixing does not remove two other issues:

- **Recording-period fingerprints.** Flow features may carry differences between recording periods (e.g. network conditions). The classifier flags 43.9% of Benign2017 flows (recorded in June, like the adware) but 36.0% of Benign2015 and 34.1% of Benign2016 flows. This is consistent with a period effect but does not prove one, since each collection contains different apps.
- **Weak labels.** Labels come from the capture: every flow of an adware capture counts as adware, including routine traffic such as DNS recorded alongside it. "Recall" below means recall on flows from adware-labelled captures. The classifier flags 63.6% of routine and 72.0% of non-routine flows from known-adware captures, and 43.1% of routine against 36.8% of non-routine benign flows.

## Evaluation contract

| Question | Current answer | Status |
| --- | --- | --- |
| What is a "new app"? | A **package** the model and detector never saw: [v3 app groups](../data/app-groups.md) are package-disjoint | Implemented |
| What is normal traffic? | Mixed batches, 5–30% adware, from known families | Placeholder (simulation assumption, not measured prevalence) |
| What degradation deserves an investigation? | Recall drop ≥ 0.05 or a ≥ 5-point rise in benign flows flagged, against a paired control | Placeholder |
| Unit of investigation | One batch | Open: a sustained episode (e.g. k of n batches) may be more useful |
| When do labels arrive? How many investigations are affordable? | Not decided | Open; needed before comparing update strategies |

## Settings: `configs/drift_experiment.yaml`

All settings are in a YAML file with comments; `pipeline/experiment_config.py` loads it with `yaml.safe_load` and rejects missing, misspelled, out-of-range or duplicated values. Settings listed under `placeholders` have **not been agreed by the team**. Each run saves the config file, the fully resolved settings, the code version (Git commit and whether the working tree had changes) and the hashes of the model, dataset and app-group file.

| Setting | Value | Status |
| --- | --- | --- |
| `inputs.app_groups` | `splits/app_groups_v3.json` (package-disjoint evaluation groups) | Final test and excluded captures are never read |
| `degradation_limits` | Recall drop 0.05; benign flagged rise 0.05 (either one) | Placeholder |
| `classifier.decision_threshold` | 0.20 | Agreed 2026-11-04 |
| `windows.size` | 1,000 flows | Placeholder |
| `windows.adware_share` | 5–30%, drawn uniformly per batch | Placeholder; agree on it without looking at replay labels |
| `windows.app_piece_flows` | 100 | Maximum consecutive flows from one app in a batch piece |
| `detector.calibration_alpha` | 0.05 | Budget used to **set** thresholds (split over the three signals) |
| `false_alarm_check.acceptance_max_rate` | 0.05 | Placeholder. Requirement used to **judge** a measured rate. Separate from the calibration budget, so the detector can be calibrated below the requirement (e.g. 0.03) and still be judged against 0.05 |
| `frozen_normal_check.app_groups` | 5 | Replay apps are split into this many groups to show variation |
| `paired_check` | Selfmite as 25%, 50% and 100% of the adware flows, 40 pairs each | Test design |
| `benign_shift_check` | Benign2017 as 25%, 50% and 100% of the benign flows, 40 pairs each | Test design |
| `replay.schedule` | 100 known-only batches, then 100 with a quarter of the adware from Selfmite | Placeholder; one exposure episode only |
| `detector.*` (other), `reference.*` | As in the earlier 0.20 replay (600 bootstrap batches, 36,000 + 4,000 reference flows, confidence 0.8) | Existing values |

## What the experiment does

1. Fits the PSI reference on training flows.
2. Scores the detector calibration and replay captures once with the frozen Random Forest. Rows are grouped by **package** (`groups.identity`), so all captures of a package fall in the same fold, app group and app pieces. These scored pools belong to this model; a strategy that updates the model must score flows again.
3. **K-fold false-alarm check** (`false_alarm_check`), development evidence. App-grouped K-fold on detector calibration: thresholds are calibrated on the other folds' packages, then tested on distinct, non-overlapping normal batches of the held-out packages. Each fold has its own thresholds, so this checks the calibration procedure, not the final detector.
4. Calibrates the **final thresholds** on all detector calibration packages.
5. **Frozen-detector check** (`frozen_normal_check`): the final thresholds on normal batches from replay packages (never used for calibration), split into app groups. Per-group counts show variation across apps.
6. **Paired substitution checks** (`paired_substitution_check`). In each pair, both batches have the same benign rows, the same known-adware rows and the same adware count, except for the substituted sub-population:
   - *Selfmite*: a fraction of the batch's **adware** flows comes from Selfmite instead of known families (e.g. 100 flows, 10 adware, fraction 0.2 → 90 benign + 8 known + 2 Selfmite);
   - *benign shift*: a fraction of the batch's **benign** flows comes from Benign2017 instead of Benign2015/2016.

   Each treated batch is compared with its own control: it is **degraded** if its recall dropped, or its benign flag rate rose, by at least the limit. Alarms are counted separately for degraded batches (detections and misses) and non-degraded ones (unnecessary investigations). The check also reports pairs where only one batch alarmed (exact McNemar test), pooled and mean-per-batch recall, and paired differences with 95% bootstrap CIs over pairs. Summaries use only the windows completed at every fraction (a common prefix), and record requested and completed pairs and which pool ran out.
7. **Scheduled replay**: known-only batches, then Selfmite mixed in. The onset is the first batch that **actually** contains Selfmite flows; the schedule must not return to zero afterwards. The reported "first post-onset alarm" does not show that Selfmite caused the alarm.

The module reuses the teammate's `drift_detection/drift_psi.py` unchanged (`Pool`, `SequentialStream`, `bootstrap_take`, `calibrate`, `alarms`, `cp_upper`, `detection_delay`, `_app_folds`). The teammate's `window_counts` (a share of the whole batch) is not used. The detector sees only PSI bins and model probabilities; labels, families and collections select rows and are used for evaluation only.

**Nominal bounds.** The Clopper-Pearson upper bounds treat batches as independent trials with one common rate. Batches share packages, so they are nominal bounds, not guarantees, and "59 batches with no alarm" is the independent-trial calculation, not a shortcut around app dependence.

## Run and test

```sh
python3 -m experiments.mixed_replay_check --output results/mixed_replay_repeat
python3 -m experiments.mixed_replay_check --config my_settings.yaml --output results/mixed_replay_mine
python3 -m unittest tests.test_mixed_windows
```

The run needs the sorted dataset, `results/app_disjoint.joblib` and `splits/app_groups_v3.json`. It refuses an existing output directory. It writes `config.yaml`, `resolved_config.yaml`, `summary.json` (results, provenance, classifier rates per pool, per Selfmite capture, per benign collection and for routine traffic), `thresholds.json`, `reference.json`, and one JSON table per check. On the full dataset it takes about 50 seconds with 2.5 GiB peak memory, and two runs with the same config give identical results.

## Results with v3 app groups (2026-11-20)

Base placeholder settings. Local, Git-ignored artifacts: `results/mixed_replay_20261120_v3/`. Reproduced from the clean commit `1aba9aa` (provenance `dirty: false`) in `results/mixed_replay_20261120_v3_clean/`, with identical results and input hashes. **This is the frozen detector baseline** for the update-strategy comparison. Other settings are in the [placeholder sweep results](../experiment-results/placeholder-sweep.md).

### Test 1: alarms on normal traffic

| Check | Normal batches | Alarms | Nominal upper bound | Alarms per group |
| --- | --- | --- | --- | --- |
| K-fold on detector calibration (development) | 367 | 17 (4.6%) | 6.9% | 5/73, 3/68, 1/77, 3/72, 5/77 |
| **Frozen final detector on replay packages** | 267 | **23 (8.6%)** | 12.0% | 10/71, 4/48, 6/52, 3/53, 0/43 |

The K-fold rate is near the 5% calibration budget. The frozen detector, on packages it was never calibrated on, alarms more often (8.6%), and the rate varies between app groups (0% to 14%). Neither meets a 5% requirement. The frozen check is the more relevant one for the final detector; calibrating below the requirement is now possible through `calibration_alpha`.

### Test 2: alarms when the classifier degrades

| Substitution | Fraction | Classifier change (per pair, 95% CI) | Degraded batches | Alarms when degraded | Alarms when not degraded | Control alarms |
| --- | --- | --- | --- | --- | --- | --- |
| Selfmite (of adware) | 0.25 | recall drop +0.006 [−0.011, +0.022] | 7/40 | 0/7 | 1/33 | 2/40 |
| Selfmite (of adware) | 0.50 | recall drop +0.027 [−0.002, +0.055] | 17/40 | 1/17 | 0/23 | 2/40 |
| Selfmite (of adware) | 1.00 | recall drop +0.056 [+0.020, +0.089] | 21/40 | **0/21** | 3/19 | 2/40 |
| Benign2017 (of benign) | 0.25 | benign flagged +2.7 points [+1.8, +3.5] | 7/40 | 1/7 | 2/33 | 5/40 |
| Benign2017 (of benign) | 0.50 | benign flagged +4.6 points [+3.0, +6.3] | 18/40 | 2/18 | 1/22 | 5/40 |
| Benign2017 (of benign) | 1.00 | benign flagged +9.2 points [+6.9, +11.3] | 29/40 | **10/29** | 1/11 | 5/40 |

- **Selfmite.** Replacing all known adware with Selfmite lowers recall (pooled 0.699 → 0.647), yet the detector alarmed on none of the 21 batches whose recall dropped by at least 5 points.

  The mechanism is visible in the signals. Normal batches vary from 5% to 30% adware, so the calibrated normal flag-rate range is wide (0.32–0.55). A 5-point recall drop on about 17% adware moves the batch flag rate by under 1 point (mean 0.444 → 0.435), and the share of uncertain predictions does not change (0.403 → 0.403).

  In numbers: with identical benign rows, a 5-point recall drop on 17% adware changes the batch flag rate by about 0.17 × 0.05 ≈ 0.9 points; a 9.2-point rise in benign flags on 83% benign traffic moves it by about 7.6 points. This explains the flag-rate signal's weak leverage on the Selfmite shift, not the PSI or uncertainty signals.
- **Benign shift.** With all benign flows from Benign2017, the detector alarmed on 10 of 29 degraded batches; only 1 of 11 non-degraded batches alarmed. Treated batches alarmed only in 8 pairs and controls only in 2 (McNemar p = 0.11). Most of these alarms came from the uncertainty signal (11 of 11 treated alarms; flag rate 3).
- Both are batch-level measurements against a paired control from few captures (2 Selfmite captures), so they are noisy estimates for this replay, not population sensitivities. "No significant difference" in alarms is not evidence that the detector is insensitive in general.

### Scheduled replay

1 of 100 known-only batches alarmed, and 4 of 100 after Selfmite arrived (a quarter of the adware, recall 0.710 → 0.687). The first post-onset alarm came 38 batches after onset; with a pre-onset alarm rate of 1%, it does not show attribution.

### Classifier context

Across the replay pools, the classifier flags 70.3% of known-family adware flows, 64.9% of Selfmite flows (64.7% and 65.1% for the two Selfmite captures) and 38.1% of benign flows.

## Earlier results (2026-11-20, before the package fix)

These used capture-disjoint groups and the earlier metrics. Kept for the record; see the [sweep results](../experiment-results/placeholder-sweep.md) for full tables.

- **v1 groups** (`results/mixed_replay_20261120/`): the K-fold check had 83 normal batches from only 6 adware captures; 6 alarmed (7.2%), 5 of them in one fold. Mixed batches alarmed on 5 of 100 known-only batches, compared with 80 of 91 time-ordered batches.
- **v2 groups** (`results/mixed_replay_20261120_v2/`): 18 of 368 K-fold batches alarmed (4.9%, nominal bound 7.2%). The paired Selfmite check was summarized as "recall dropped 0.095 but alarms rose only from 1 to 3 of 40, so the detector does not fire". That compared a mean drop with alarm counts. At batch level, the detector alarmed on 2 of the 24 batches whose measured recall fell by at least 5 points (and 1 of the other 16): it missed most measured drops, not all of them.

  An earlier note that the two v2 Selfmite captures were "probably harder" was wrong. Whole-pool Selfmite recall was 64.9% in v2 against 63.9% in v1, and the two captures are flagged at nearly the same rate. The larger v2 drop came mostly from a different set of control batches.

## Limitations

- Batches are assembled from app pieces, and the 5–30% adware share is an assumption.
- Recording-period fingerprints and capture-level labels (see above) cannot be fixed by batch construction.
- One app split and one seed; one unseen family with 2 replay captures; replay captures were examined in earlier experiments.
- The bounds are nominal; batches are not independent.
- The scored pools cache the frozen model's probabilities. They are not produced as `Batch` objects for `pipeline.orchestrator`, which retraining experiments will need.
