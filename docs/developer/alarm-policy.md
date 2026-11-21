# Update-policy comparison (step 2): scheduled vs alarm-triggered

`experiments/alarm_policy_comparison.py` asks **when** to update. It runs every [update strategy](update-comparison.md) (keep, incremental, full retrain, threshold only) under two policies on the same replay plan and labels:

| Policy | Update opportunity |
| --- | --- |
| **scheduled** | After every 20th batch (`schedule.interval_batches` in the step-1 config) |
| **alarm** | After a batch on which the drift detector alarmed, if at least `cooldown_batches` (placeholder: 10) batches have passed since the last effective update (with 10, alarms in the 9 batches after an update are ignored) |

The project question is whether using the alarm saves enough investigations or compute to justify the degradation it misses.

## How it works

- **Same plan and labels** as step 1 (`configs/update_comparison.yaml`): the same batches, labelled rows and delay. Labels arrive continuously under both policies; the policy only decides when to update.
- **The detector** is the frozen v3 detector (`pipeline/update_policies.py`, `DetectorMonitor`). It uses the PSI reference from training flows and alarm thresholds from the detector calibration apps, with the same settings as the [detector baseline](mixed-replay.md). It checks every batch under both policies, using the strategy's **current** model and decision threshold, because the flag-rate and uncertainty signals depend on them.
- **Recalibration** (placeholder: on): after every effective update, the detector's thresholds are re-fitted on the detector calibration apps scored by the updated model, so "normal" means normal for the current model. Without it, a changed model can look like drift. A threshold re-tune that keeps the same threshold is not effective: it triggers neither a recalibration nor a new cooldown. With the frozen model, the initial thresholds equal the v3 baseline's field for field; each run records this check. Runs before 2026-11-21 rescored with scikit-learn's multi-threaded prediction, which could move one flow at P = 0.20 and fail the check on the bootstrap means and SDs alone (see the [final results](../experiment-results/update-comparison.md#2026-11-20-final-results-after-the-second-review)).
- **Under the alarm policy, every alarm is one investigation.** The detector also runs under the schedule, so alarms are counted there too, but nobody acts on them, so the schedule needs no investigations. Opportunities without new labels are skipped, as in step 1; a skipped opportunity does not start the cooldown.

## Settings: `configs/alarm_policy.yaml`

It names the step-1 config (`update_config`), which names the base config, and adds `policy.cooldown_batches` and `detector.recalibrate_after_update`. `pipeline/experiment_config.py` (`load_alarm_config`) validates all three.

## Run and test

```sh
python3 -m experiments.alarm_policy_comparison --output results/alarm_policy_repeat
python3 -m unittest tests.test_update_policies
```

The run refuses an existing output directory. It writes `config.yaml`, `resolved_config.yaml`, one `batches_<strategy>_<policy>.json` per run (with the detector's signals per batch), `summary.json` and `report.md`. The report gives, per strategy and policy:

- alarms per phase and investigations;
- updates performed and effective updates;
- recall and benign flag rate per phase;
- training time;
- detector recalibrations and their time (the initial calibration is recorded separately in `summary.json`);
- alarm-minus-scheduled differences on the same flows, with CIs that resample apps (or per-app values when fewer than 10 apps carry the metric).

Results are recorded in [update-strategy results](../experiment-results/update-comparison.md).

## Limitations

- Labels arrive regardless of alarms. A policy where labels are only requested during an investigation is not implemented.
- The cost of an investigation is not modelled beyond the alarm count.
- Recalibration re-scores about 400,000 calibration flows with all cores. The trees' probabilities are added in tree order, so this is bitwise deterministic. Scores are [cached](caching.md) by model and rows, so a rerun does not rescore.
- One plan, one seed, one app split; one unseen family and one benign shift.
