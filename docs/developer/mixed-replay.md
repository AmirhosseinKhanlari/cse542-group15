# Mixed-batch replay and false-alarm check

`experiments/mixed_replay_check.py` replaces time-ordered replay with **mixed batches**: each batch combines shuffled pieces of many apps, and its adware share is drawn from a range of normal traffic. It measures how often the drift detector alarms on normal traffic, then replays the replay apps on a schedule in which the unseen family (Selfmite) arrives partway through.

**What an alarm means here:** the traffic looks different from normal, so check whether the classifier is still reliable. An alarm is not a retraining decision. No retraining or decision engine runs.

## Why time-ordered replay was replaced

All adware in the dataset was recorded on 2017-06-13..16, and benign traffic from 2017-06-16 to 2017-08-09. Time-ordered batches are therefore almost all-benign or all-adware: of 91 full batches in the [0.20-threshold chronological replay](drift-detection.md#selected-020-baseline-chronological-real-replay-2026-11-04), 65 were 0% adware and 23 were 100% adware. The detector was calibrated on 10%-adware batches, so its flag-rate signal fired on 72 of the 91. Mixed batches avoid this artifact of collection order.

Mixing does not remove a second issue. The classes were recorded in different periods, so flow features may carry recording-period differences (for example, network conditions) that the classifier learns along with adware behavior. In the chronological replay, benign flows recorded on 2017-06-16..20 were wrongly flagged 46.5% of the time, compared with about 34% for July and August. This is consistent with a period effect but does not prove one, because each period contains different apps.

## Settings: `configs/drift_experiment.yaml`

All settings are in a YAML file with comments. Settings listed under `placeholders` have **not been agreed by the team**. Each run copies the config into its output and repeats the placeholder list in `summary.json`.

| Setting | Value | Status |
| --- | --- | --- |
| `classifier.decision_threshold` | 0.20 | Agreed 2026-11-04 |
| `windows.size` | 1,000 flows | Placeholder. Chosen so the detector calibration apps yield enough distinct test batches (about 60 are needed to claim a ≤5% false-alarm rate) |
| `windows.adware_share` | 5–30%, drawn uniformly per batch | Placeholder. Must be agreed **without** looking at replay labels |
| `windows.app_piece_flows` | 100 | Maximum consecutive flows from one app in a batch piece |
| `replay.schedule` | 100 known-only batches, then 100 in which a quarter of the adware flows are Selfmite (`unseen_fraction: 0.25`, about 4% of each batch) | Placeholder |
| `paired_check` | `unseen_fractions` 0.25, 0.5 and 1.0 of the adware flows, 60 pairs each | Test design, not an assumption about normal traffic |
| `detector.*`, `reference.*` | Same as the earlier 0.20 replay (alpha 0.05, 600 bootstrap batches, 36,000 + 4,000 reference flows, confidence 0.8) | Existing values |

`pipeline/experiment_config.py` loads the file with `yaml.safe_load` and rejects missing, misspelled or out-of-range settings. PyYAML is listed in `requirements.txt`.

## What the experiment does

1. Fits the PSI reference on training-app flows.
2. Scores the detector calibration apps and replay apps once with the frozen Random Forest.
3. **False-alarm check** (`pipeline.mixed_windows.false_alarm_check`): app-grouped K-fold on the detector calibration apps. For each fold, thresholds are calibrated on the other folds' apps, then tested on distinct, non-overlapping normal batches from the held-out apps. The result is the observed alarm rate and a one-sided 95% Clopper-Pearson upper bound.
4. Calibrates the final thresholds on all detector calibration apps, with the adware share varying over the same range.
5. **Scheduled replay** (`pipeline.mixed_windows.scheduled_replay`): mixed batches from replay apps following `replay.schedule`. No flow is used twice.
6. **Paired check** (`pipeline.mixed_windows.paired_unseen_check`): for each Selfmite fraction in `paired_check.unseen_fractions`, batches paired with a control. Each pair has the same benign flows and the same total adware count; only known-adware flows are swapped for Selfmite. The check reports alarms in each batch, pairs where only one batch alarmed (with an exact McNemar test), and the paired change in recall and F1 (95% CI from the teammate's `delta_f1`).

**Selfmite is a fraction of the adware flows, not of the batch.** Each batch's adware count follows its drawn share. `unseen_fraction` then decides how many of those adware flows are Selfmite instead of known families. For example, with 100 flows and 10 adware, `unseen_fraction: 0.2` gives 90 benign + 8 known adware + 2 Selfmite. So asking for Selfmite never changes the class mix, and the family mix within adware is the same in every batch. Selfmite's share of the whole batch then varies with the adware share. Batch tables record it as `unseen_flow_share`, next to `drawn_adware_share` and the actual `adware_share`.

The teammate's `window_counts` uses a share of the whole batch and raises the adware count when the two conflict, so it is not used here. An earlier version of this code, used for the first two sweeps on 2026-11-20, capped a whole-batch share at the adware count. See [the sweep results](../experiment-results/placeholder-sweep.md) for why it was replaced.

The module reuses the teammate's `drift_detection/drift_psi.py` unchanged: `Pool`, `SequentialStream`, `bootstrap_take`, `calibrate`, `alarms`, `cp_upper` and `detection_delay`. The differences are a per-batch adware share drawn from a range, the classifier's 0.20 threshold for the flag-rate signal (the teammate's default is 0.5), and pools built from the shared [app groups](../data/app-groups.md). The detector sees only PSI bins and model probabilities; labels and families select rows and are used for evaluation only.

## Run and test

```sh
python3 -m experiments.mixed_replay_check --output results/mixed_replay_repeat
python3 -m experiments.mixed_replay_check --config my_settings.yaml --output results/mixed_replay_mine
python3 -m unittest tests.test_mixed_windows
```

The run needs the sorted dataset, `results/app_disjoint.joblib`, and `splits/app_groups.json`. It refuses an existing output directory and writes `config.yaml`, `summary.json`, `thresholds.json`, `reference.json`, `false_alarm_batches.json`, `replay_batches.json` and `paired_batches.json`. On the full dataset it took about 1 minute with 2.5 GiB peak memory. Two runs with the same config gave identical outputs.

## Results with the placeholder settings (2026-11-20)

Local, Git-ignored artifacts: `results/mixed_replay_20261120/`.

**False-alarm check.** The detector calibration apps provide 83 distinct normal test batches (116 benign apps, 6 known-adware apps).

| Signal | Alarms | Rate |
| --- | --- | --- |
| PSI | 2 | 2.4% |
| Flag rate | 2 | 2.4% |
| Uncertainty | 4 | 4.8% |
| **Any** | **6** | **7.2%**, upper bound 13.8% |

The target was 5%. It is **not met**: the upper bound must fall to 5% or below. Five of the six alarms came from one fold (5 of 19 batches); the other four folds had 0, 0, 0 and 1 alarms. With only six adware apps, each held-out fold's adware apps are absent from that fold's calibration, so app-to-app variation is underrepresented.

**Scheduled replay** (200 batches of 1,000 flows, `results/mixed_replay_20261120_fraction/`):

| Phase | Batches | Alarms | Classifier recall | Benign flows flagged |
| --- | --- | --- | --- | --- |
| Known families only | 100 | 5 (5%) | 0.689 | 38.4% |
| A quarter of the adware is Selfmite (4.4% of each batch on average) | 100 | 10 (10%) | 0.684 | 38.2% |

Compare these with the 80 of 91 batches that alarmed in the chronological replay. On normal mixed traffic the detector now alarms about as often as calibrated. Whether it reacts to Selfmite cannot be judged from this sequence; the paired check below is designed for that. The teammate's `detection_delay` reports a first alarm 2 batches after Selfmite arrives, but with a 5% alarm rate before arrival, that alarm is indistinguishable from chance. Across the whole replay group, the classifier flags 63.9% of Selfmite flows and 69.6% of known-family adware flows.

**Paired check (base settings, 60 pairs each):**

| Selfmite fraction of adware | Selfmite share of batch | Alarms: control | Alarms: with Selfmite | Change in F1 [95% CI] |
| --- | --- | --- | --- | --- |
| 0.25 | 4.4% | 3 | 1 | -0.010 [-0.014, -0.005] |
| 0.50 | 8.8% | 3 | 1 | -0.011 [-0.019, -0.002] |
| 1.00 | 17.7% | 3 | 4 | -0.023 [-0.034, -0.011] |

Replacing known adware with Selfmite makes the classifier measurably worse: every CI excludes zero. The detector's alarms do not change.

Results for other batch sizes, share ranges and Selfmite fractions are recorded in [placeholder sweep results](../experiment-results/placeholder-sweep.md); run them with `python3 -m experiments.placeholder_sweep`.

## Limitations

- Batches are assembled from app pieces; they are not a natural deployment stream.
- Six adware apps in the detector calibration group is too few to represent known-adware variation.
- The recording-period difference between classes (see above) cannot be fixed by batch construction.
- One app split, one seed and one unseen family; the replay apps were examined in earlier experiments.
- The results depend on placeholder settings. Agree on the adware share range and schedule, then re-run.
- The mixed batches are evaluated from scored pools. They are not yet produced as `Batch` objects for `pipeline.orchestrator`, which retraining experiments will need.
