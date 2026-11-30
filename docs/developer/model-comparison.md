# Random Forest and LightGBM comparison

> **Reproducing these results (since 2026-11-20).** The real-data experiments in this guide read v1 replay, which contains captures now reserved as the final test, so the pipeline refuses to run them by default. Prefix a command with `CSE542_ALLOW_FINAL_TEST=1` to reproduce the historical results; do not use them for new tuning. See [app groups](../data/app-groups.md#final-test-guard).

On 2026-11-03, we compared the saved Random Forest with an untuned LightGBM classifier on the same real data and app assignments. This is one exploratory run, not evidence that either model will generalize to every unseen family.

## Setup

Both models used the same 485,936 training flows from 579 apps, 57 numeric features, seed 42 and 100 trees. LightGBM 4.7.0 used its default tree settings, one worker, and no class weighting. Its threshold was 0.5; there was no hyperparameter search or threshold tuning. Both were evaluated on the same 917,953 flows from 982 replay apps. The 243 calibration apps were excluded from model training and replay. Selfmite was the one family absent from training.

The detector used the same PSI reference and **separate model-specific thresholds**, fitted from the same 600 bootstrap windows of calibration apps, each with 90% benign and 10% seen-adware traffic. The comparison verifies that re-running Random Forest calibration reproduces its previously stored thresholds and every score from the earlier 25 matched pairs. Each pair shares 95% of its real flows: the control includes 9,000 benign and 1,000 seen-adware flows, while the shifted window substitutes 500 seen-adware flows with 500 Selfmite flows. Detector scoring does not use evaluation labels. Labels and family names are used to construct and evaluate the windows.

## Results

| Measure | Random Forest | LightGBM |
| --- | ---: | ---: |
| Accuracy | 74.80% | 76.31% |
| Adware precision | 55.28% | 74.78% |
| Adware recall | 33.90% | 18.24% |
| Adware F1 | 42.03% | 29.33% |
| Seen-adware recall | 34.26% | 18.79% |
| Selfmite recall | 27.40% | 8.26% |
| Confusion matrix `[[TN, FP], [FN, TP]]` | `[[602,786, 67,833], [163,491, 83,843]]` | `[[655,402, 15,217], [202,218, 45,116]]` |
| Detector alarms, seen-only control | 2 / 25 | 5 / 25 |
| Detector alarms, Selfmite inserted | 1 / 25 | 1 / 25 |
| Selfmite-only alarms within a pair | 0 / 25 | 0 / 25 |

LightGBM produced fewer false positive classifications and higher precision, but missed more adware, including Selfmite, at the default threshold. Its higher accuracy is not sufficient evidence of a better malware detector. Neither model produced an alarm unique to a Selfmite-inserted window in this small test. The control alarm counts are descriptive for these constructed windows, not certified false-alarm rates.

LightGBM fitting took 5.94 seconds; the previously recorded Random Forest fitting time was 170.25 seconds. These were measured in separate runs and are not a controlled timing benchmark. During the comparison, probability inference on all replay flows took approximately 37.11 seconds for Random Forest and 3.13 seconds for LightGBM. The timing paths differ: Random Forest includes its feature validation, while LightGBM's recorded timing excludes the preceding DataFrame-to-array conversion. The combined process high-water RSS was 2.51 GiB; this includes **both models** and cannot be attributed to LightGBM alone.

## Limitations and next steps

This uses one seed, split, held-out family, and LightGBM configuration. The 25 matched pairs share 95% of their flows within each pair, and apps may recur across pairs. Windows are constructed from shuffled app chunks, not a natural chronological stream, and training apps can occur later in time than replay. Neither the control alarm rate nor detection rate has independent false-alarm certification. Compare multiple app splits and unseen families, and use a separate validation set for model selection or threshold tuning before evaluating on held-out replay. Recalibrate the detector for each selected model; changing model weights or thresholds can change its probability signals.

## Reproduction and artifacts

Install the core dependencies plus LightGBM (`uv sync --frozen --group lightgbm`; on macOS LightGBM also needs the OpenMP runtime, e.g. `brew install libomp`). The comparison requires the sorted dataset, `results/app_disjoint.joblib`, the local `results/real_drift_check_20261103/` calibration artifacts, and `results/controlled_drift_check_20261103/windows.json`. These data and model artifacts are Git-ignored and must be obtained or recreated locally. Use a new output directory:

```sh
python3 -m experiments.lightgbm_comparison --output results/lightgbm_comparison_repeat
```

The original run's local `results/lightgbm_comparison_20261103/` contains `summary.json`, both calibrated thresholds, paired `windows.json`, and `lightgbm.joblib`. The saved LightGBM file is an experimental dictionary containing the estimator, feature names, version, and split signature; it is **not** the pipeline's `BaselineClassifier` wrapper. The CLI does not enforce the RAM budget itself. The original run used a separate watchdog stopping at 6.5 GiB RSS or below 1 GiB available system memory.
