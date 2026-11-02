# Drift detector integration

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

Install the root `requirements.txt`, including SciPy. From the repository root:

```sh
python3 -m experiments.drift_demo --output results/drift_demo.json
python3 -m unittest discover -s tests
python3 drift_detection/test_drift_psi.py
```

The demo trains a small synthetic classifier, fits a reference on synthetic training data, calibrates on separate synthetic windows, and runs replay through the real adapter and a **mock** decision engine. It does not overwrite an existing output. Its 60 calibration windows are for integration only, not a validated false-alarm guarantee. The original `python3 -m experiments.synthetic_demo` and Random Forest baseline remain separate.

To integrate real data, first agree and implement a leakage-safe calibration split and its reference/threshold artifacts. Then instantiate the adapter with those artifacts and the fitted baseline classifier's probability method, and pass it with `parts.replay_batches()` to `pipeline.orchestrator.run`. The decision engine remains a mock; actual model updates, retraining policy, and AWS integration are not implemented.
