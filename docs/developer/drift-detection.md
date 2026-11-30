# Drift detector integration

> **Reproducing these results (since 2026-11-20).** The real-data experiments in this guide read v1 replay, which contains captures now reserved as the final test, so the pipeline refuses to run them by default. Prefix a command with `CSE542_ALLOW_FINAL_TEST=1` to reproduce the historical results; do not use them for new tuning. See [app groups](../data/app-groups.md#final-test-guard).

The teammate's detector and tests were copied unchanged from `upstream/drift-detection` (commit `2227276`), without merging that branch. The upstream `.gitignore` and the current branch both change the same lines, so a future merge requires conflict resolution. See [the teammate's guide](../../drift_detection/README_drift.md) for their standalone experiments and their reported results; those results have not been independently reproduced by this integration.

## Inputs and calibration

The integration uses `pipeline.drift_adapter.CalibratedDriftAdapter(reference, thresholds, probability_fn, confidence=0.8)`:

- `reference` is the ordered mapping from `drift_detection.drift_psi.fit_reference(train_features, feature_names)`: quantile-bin edges and expected proportions for each usable, nonconstant feature. It must be fitted on training data, without labels or metadata among the features.
- `thresholds` is the upstream `Thresholds` object from `calibrate(reference, null_windows)`. Its PSI feature order must match the reference. Calibrate with representative no-change windows from **separate calibration apps**, not replay evaluation apps. Window sizes and class/traffic mix matter. The upstream experiment constructs resampled calibration windows and optionally recenters thresholds on assumed drift-free warm-up windows; the adapter does not automatically perform either operation.
- `probability_fn(features)` must return one `P(adware)` per flow in row order. The baseline classifier exposes `predict_adware_probability` using the same schema validation as `predict`. Inference currently traverses the forest separately for hard predictions and probabilities.

The existing app-disjoint partitioner produces only training and replay sets; it does **not** provide independent calibration apps or establish a no-change distribution. The synthetic demo shows how the API connects, but real calibration requires an agreed app-level train/calibration/replay manifest, representative window mix, threshold settings, and possibly warm-up policy. Do not fit thresholds on replay evaluation labels or assume the demo's small calibration sample is validated.

## Replay and outputs

The orchestrator calls `detector.check(batch_id, features, predictions)` after classification. The adapter computes per-feature PSI using the upstream `score_window`, the flag rate from the classifier's **actual hard predictions**, and the fraction with confidence `max(p, 1-p) < 0.8`. It constructs upstream `WindowStats` and uses upstream `alarms` with the calibrated thresholds. The upstream standalone `window_stats` derives its hard flag from `p >= 0.5`; using the supplied classifier predictions can differ when the classifier resolves a probability tie differently.

The returned `DriftResult` has `detected` (any alarm) and numeric measurements: `psi_mean`, `flag_rate`, `uncertain_rate`, `psi_exceed_count`, `alarm_psi`, `alarm_flag`, `alarm_uncertain`, and `psi:<feature>` per reference feature. Individual alarm values are 0.0 or 1.0. The existing orchestrator records the combined signal and flag rate, and uses labels only to calculate evaluation accuracy; the adapter does not receive labels or metadata. `adapter.history` retains full measurements per checked batch by default; pass `retain_history=False` to avoid that growth during long runs. The adapter rejects known label, identity and metadata columns before calling the probability function. The reference and thresholds remain fixed; no automatic recalibration, persistent checkpoint, or state reset is implemented. The upstream `save_json`/`load_reference` helpers and `Thresholds(**json_data)` can be used by callers to manage artifacts, but this integration does not establish artifact provenance or a production checkpoint format.

## Run and test

Install the core dependencies (`uv sync --frozen`; SciPy is included). From the repository root:

```sh
python3 -m experiments.drift_demo --output results/drift_demo.json
python3 -m unittest discover -s tests
python3 drift_detection/test_drift_psi.py
```

The demo trains a small synthetic classifier, fits a reference on synthetic training data, calibrates on separate synthetic windows, and runs replay through the real adapter and a **mock** decision engine. It does not overwrite an existing output. Its 60 calibration windows are for integration only, not a validated false-alarm guarantee. The original `python3 -m experiments.synthetic_demo` and Random Forest baseline remain separate.

To integrate real data, first agree and implement a leakage-safe calibration split and its reference/threshold artifacts. Then instantiate the adapter with those artifacts and the fitted baseline classifier's probability method, and pass it with `parts.replay_batches()` to `pipeline.orchestrator.run`. The decision engine remains a mock; actual model updates, retraining policy, and AWS integration are not implemented.

## Exploratory real-data replay (2026-11-03)

A local diagnostic used the saved seed-42 app-disjoint Random Forest without retraining. Of its original replay apps, 243 were set aside for calibration and 982 for replay; all were disjoint from the model's 579 training apps. The held-out Selfmite family remained in replay. PSI reference bins used a random sample of 36,000 benign and 4,000 adware training flows. Thresholds used 600 app-bootstrap calibration windows of 10,000 flows, with a **90% benign / 10% known-adware** mixture, matching the teammate's nominal experiment design. Calibration labels were used to construct that mix; replay labels were used only to describe/evaluate replay, never as detector inputs.

The remaining **917,953 actual flows** were replayed globally by timestamp in 92 batches. Among the 91 full 10,000-flow batches, the detector alarmed on all 4 containing Selfmite and on **76 of 87 without Selfmite**. The 4 Selfmite windows were each 100% adware, while calibration assumed 10%; 65 other full windows were 0% adware and 23 were 100% adware. Changes in traffic composition or other features can therefore explain alarms; windows without Selfmite are not verified no-change controls. These figures are **not a validated detection rate or false-alarm rate**, and do not establish whether this Random Forest improves on the placeholder. Independent no-change validation and matched controlled comparisons are still required. Training apps can also occur later in time than replay apps, so this is not a causal deployment simulation.

The locally ignored `results/real_drift_check_20261103/` directory contains `summary.json`, `replay_windows.csv`, app assignments, reference, thresholds, and the diagnostic script. It includes one seed and one family holdout; the files are local artifacts, not available to teammates through Git. To repeat on the same local data and saved model using a **new** output directory:

```sh
python3 results/real_drift_check_20261103/watchdog.py results/real_drift_check_repeat
```

The monitor stops at 6.5 GiB process RSS or under 1 GiB available system memory. The completed diagnostic's sampled peak was approximately 2.41 GiB; the OS-reported process high-water mark was approximately 2.51 GiB. Repetition performs inference and calibration, but does not retrain the model. A production or shared experiment still needs an agreed train/calibration/replay manifest, independent false-alarm validation, and matched model comparisons.

## Matched seen/unseen-family comparison (2026-11-03)

To check whether the all-benign alarms above were caused by class-mix differences, a second exploratory experiment used **real flows** with the existing seed-42 Random Forest and the reference and thresholds from the preceding diagnostic. It retained the same app-disjoint 579 training, 243 calibration and 982 replay apps; calibration artifacts were not fitted on replay. The threshold calibration uses 600 bootstrapped 10,000-flow windows with 10% known-adware traffic.

The comparison assembled 25 pairs of 10,000-flow windows from held-out replay apps:

| Condition | Benign | Seen-family adware | Selfmite adware | Combined detector alarms |
| --- | ---: | ---: | ---: | ---: |
| Seen-family control | 9,000 | 1,000 | 0 | 2 / 25 (8%) |
| Selfmite inserted | 9,000 | 500 | 500 | 1 / 25 (4%) |

Within each pair, the windows share the same 9,000 benign and 500 seen-adware flows; the other 500 seen-adware flows are replaced by Selfmite. No flows are reused **across** pairs, though multiple windows can contain traffic from the same app. The sole alarm with Selfmite occurred in a pair whose control also alarmed; one other pair alarmed only in the control. PSI alarmed once in each condition; flag-rate and uncertainty each alarmed once in controls and did not alarm in Selfmite windows.

This is evidence of weak detection for this particular 5% Selfmite mixture under one model and one seeded split, not proof that Selfmite is never detectable. The 2/25 control rate is an observed alarm rate under the constructed seen-family scenario; it is not a certified false-alarm rate, because the sample is small, apps recur across windows, and seen-family app/traffic distributions can still differ from calibration. Windows are assembled from shuffled 200-flow pieces that remain time-ordered within each app, not from a naturally chronological stream. The 25-pair limit is determined by available unseen-family flows. Other families, seeds, calibration mixes, and models have not been tested in this comparison.

The implementation reuses the teammate's binning and alarm functions and follows the integrated classifier's hard-prediction tie convention. Labels and family information select flows into experimental groups, but detector scoring uses only feature bins and model probabilities. The dataset and model training-app signatures were checked before evaluation. The OS-reported peak process RSS was approximately 2.51 GiB. Local, Git-ignored artifacts are `results/controlled_drift_check_20261103/summary.json` and `windows.json`; reference and threshold hashes are recorded in the summary. The calibration artifacts live in `results/real_drift_check_20261103/`, so teammates need local copies or must reproduce the earlier calibration before running this experiment.

To rerun on the same local dataset and artifacts, choose a new output directory:

```sh
python3 -m experiments.controlled_drift_check --output results/controlled_drift_check_repeat
```

The experiment does not retrain the model or recalibrate thresholds. The CLI itself does not enforce a memory limit; the reported run used a separate watchdog that stopped above 6.5 GiB process RSS or below 1 GiB system memory available. Next, repeat over multiple app splits and unseen families, validate thresholds on held-out no-change apps, and compare the placeholder and baseline models using the **same** manifests, calibration and matched windows.

A later [matched model comparison](model-comparison.md) separately recalibrated the detector for LightGBM and the Random Forest using the same calibration windows; neither produced a Selfmite-only alarm in the 25 pairs.

A subsequent [classifier search and matched detector check](model-search.md#detector-check-for-the-validation-winner-2026-11-04) calibrated the selected balanced Random Forest and the original forest on separate reserved apps. On 25 matched pairs, neither configuration established reliable Selfmite detection.

## Selected 0.20 baseline: chronological real replay (2026-11-04)

`experiments.threshold_drift_replay` runs the selected unweighted saved forest with `ThresholdClassifier` and its strict `P(adware) > 0.20` rule. This wrapper implements the existing classifier interface without changing `BaselineClassifier`'s default prediction behavior or saved model. The experiment verifies the Parquet/model training-app signature and non-overlap of training, validation, calibration and replay app assignments. It fits the reference from a seed-42 sample of **36,000 benign and 4,000 adware training flows**. It calibrates new thresholds for this model and threshold using **600 bootstrapped windows** of 9,000 benign and 1,000 known-adware flows drawn from **122 separate calibration apps** (83,498 benign and 24,610 adware calibration flows). Calibration labels only construct the assumed mix; replay labels and metadata are used for evaluation and reporting, never passed to the detector.

The adapter receives features, thresholded predictions, and the same classifier's probabilities. The experiment computes probabilities once per batch and passes them via the adapter callback. It iterates replay apps in the sorted Parquet's chronological order and records per-batch timestamps, app/family counts, predicted/actual adware counts, confusion matrices, individual alarms, and PSI, flag-rate and uncertainty measurements. It evaluates the final partial batch but excludes it from full-window alarm counts because calibration used 10,000-flow windows. It does not call a decision engine or retrain a model.

| Measure | Result |
| --- | ---: |
| Training / calibration / replay apps | 579 / 122 / 982 |
| Replay flows / batches | 917,953 / 92 (91 full and one 7,953-flow batch) |
| Accuracy / precision / adware recall / F1 | 64.10% / 40.33% / 69.33% / 51.00% |
| Confusion matrix `[[TN, FP], [FN, TP]]` | `[[416937, 253682], [75850, 171484]]` |
| Combined alarms, full batches | 80 / 91 |
| Full batches containing Selfmite / alarms | 4 / 4 |
| Full batches without Selfmite / alarms | 87 / 76 |
| Full batches with no adware labels / alarms | 65 / 54 |
| Full batches entirely adware / alarms | 23 / 23 |
| Full batches alarming on PSI / flag rate / uncertainty | 29 / 72 / 32 (signals can overlap) |
| Classifier probability inference / peak process RSS | 34.30 s / 2.51 GiB |

The confusion matrix matches the previously recorded threshold ablation. Selfmite is the only family absent from training. Alarm counts do **not** establish detection or false-alarm rates: chronological windows have dramatically different class compositions from the assumed 90/10 calibration mix, and windows without Selfmite can still contain other distribution changes. Neither no-change behavior nor calibration generalization has been independently validated; the final partial batch has a different size; replay has been examined in prior work; and app-disjoint training is not a causal time cutoff. The thresholds are specific to this forest, threshold, calibration sample and window definition. No alarm is itself a malware classification.

To reproduce with the local sorted Parquet, saved trusted model, and model-search manifest, choose a new output directory:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 -m experiments.threshold_drift_replay --output results/threshold_drift_replay_repeat
```

The Linux memory watchdog stops the process at 6.5 GiB RSS or below 1 GiB available system memory. Local Git-ignored `results/threshold_drift_replay_20261104/` contains `summary.json`, `windows.json`, `reference.json`, `thresholds.json`, and `assignments.json`. The summary records the model SHA-256 and data/training-app signatures; artifacts and the model must be obtained or reproduced locally by teammates. The app/family counts omit unused categorical levels. Existing result directories are not overwritten. Next, assess no-change alarm behavior on independent representative apps and compare controlled changes across multiple families before connecting decisions or retraining.

A [mixed-batch replay](mixed-replay.md) (2026-11-20) replaces this time-ordered replay. Time-ordered batches are almost all-benign or all-adware because of how the data was recorded. On mixed batches the detector alarmed on 5 of 100 known-only batches, and the false-alarm check measured 6 of 83 normal batches (upper bound 13.8%, target 5%).
