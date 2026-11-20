# Random Forest baseline

> **Reproducing these results (since 2026-11-20).** The real-data experiments in this guide read v1 replay, which contains captures now reserved as the final test, so the pipeline refuses to run them by default. Prefix a command with `CSE542_ALLOW_FINAL_TEST=1` to reproduce the historical results; do not use them for new tuning. See [app groups](../data/app-groups.md#final-test-guard).

The local baseline in `pipeline/classifier.py` implements the existing `Classifier.predict(features)` contract without depending on Parquet. It uses scikit-learn's `RandomForestClassifier` and does not implement drift detection or retraining. Its `fit_batches(batches, total_rows)` consumes `Batch` objects containing features and labels, materializes their training rows, checks that both classes exist, and fits once. It records model fitting time, excluding reading and preparing the batches.

The model records the training feature names and order, reorders inference columns to match, and rejects missing, extra, duplicate, non-numeric, NaN, or infinite feature values. It does not impute or scale values. Labels must be 0 (benign) or 1 (adware), and 1 is the positive class. Reproducibility uses `random_state` (default 42); scikit-learn versions and hardware can affect exact behavior and timing.

## Selected baseline for the local drift demo

The team selected the **existing unweighted Random Forest with an adware decision threshold of 0.20** as the fixed starting point for the local drift-detector experiment. Missing adware is the higher-priority error for this demo, and the lower threshold increases recall at the cost of many more benign flags. The saved model is `results/app_disjoint.joblib`, trained with 100 trees and seed 42 on 485,936 flows from 579 apps. The app groups are committed in `splits/app_groups.json` (see [app groups](../data/app-groups.md)); the model and results are local and Git-ignored. Record the model, dataset signature, app manifest, library versions, and decision threshold when reproducing the experiment. Freezing this baseline means keeping this particular model and threshold fixed during a comparison; it does not prevent later classifier improvements.

On 917,953 previously examined replay flows, the 0.20 threshold achieved **69.33% adware recall**, **40.33% precision**, and **51.00% F1**, with **253,682 of 670,619 benign flows flagged** (37.83%). The confusion matrix is `[[416937, 253682], [75850, 171484]]`. At the default 0.50 threshold the same model achieved 33.90% recall and flagged 67,833 benign flows (10.12%). These results are exploratory: the replay has been examined before, and the evaluation holds out only one family. See the [threshold comparison](model-search.md#threshold-check-2026-11-04).

**Implementation status:** `ThresholdClassifier` wraps the fitted model and applies `predict_adware_probability(features) > 0.20` (strictly greater than), while `BaselineClassifier.predict()` still uses its default prediction rule. The saved model itself does not embed the 0.20 threshold. The [real replay experiment](drift-detection.md#selected-020-baseline-chronological-real-replay-2026-11-04) uses the wrapper and newly calibrated detector thresholds on separate apps. Thresholds fitted for the 0.50 model or a different class-balanced model are not interchangeable. Independent no-change validation remains outstanding; keep evaluation labels separate from detector inputs.

## Run

Install dependencies from the repository root:

```sh
python3 -m pip install -r requirements.txt
```

Obtain and globally sort the cleaned dataset as described in [data and partitioning](../data/partitioning.md), then:

```sh
python3 -m experiments.random_forest_baseline data-cleaning/output/flows_sorted.parquet \
  --batch-size 10000 --seed 42 --model-out results/random_forest.joblib \
  --output results/random_forest.json
```

The experiment trains on the earliest 30% and evaluates the remaining 70% batch by batch. Options include `--n-estimators` (default 100) and `--n-jobs` (default 1). To reuse a saved model without fitting again:

```sh
python3 -m experiments.random_forest_baseline data-cleaning/output/flows_sorted.parquet \
  --model-in results/random_forest.joblib --output results/random_forest_loaded.json
```

A saved joblib file contains the estimator, its configuration, training time and row count, and the feature schema. Load **only trusted model files**: joblib deserialization can execute code. Use compatible Python/scikit-learn environments. The model does not record a dataset fingerprint: the caller must ensure that a loaded model was trained on the intended training partition and that the evaluated replay is appropriate. Otherwise the results may leak training data or be misleading. Generated `.joblib` and `.pkl` files are ignored by Git.

## Results

The JSON output records model source (`trained` or `loaded`), original model fitting time and training row count, current dataset row counts, feature names, seed, tree count, and process peak memory in bytes. On a load, fitting time refers to the original training, not the load operation. Each replay batch includes accuracy, precision, recall, F1, a confusion matrix and inference time in seconds. The confusion matrix is `[[TN, FP], [FN, TP]]`; precision, recall and F1 use adware as positive, and are zero when undefined. Inference timing includes feature validation and prediction, but excludes metric calculation. There is no aggregate score or drift/retraining comparison yet.

## Memory and integration

The sorted Parquet reader is lazy, but scikit-learn's forest is not an incremental learner. The baseline preallocates an approximately `training_rows × feature_count × 4` byte float32 feature matrix plus labels, then fits the full forest in memory. At the reported dataset size that matrix alone is roughly 106 MiB; model trees, temporary arrays, batch conversion, and the Python process require additional memory that can substantially exceed it. `process_peak_memory_bytes` is the operating system's approximate high-water mark for the whole process, not a model-only measurement. See the real-data runs below for measured memory and training time; other datasets and settings may differ. If it exceeds the available budget, do not assume this implementation silently switches algorithms.

The standalone baseline experiment does not call a detector or decision engine. A teammate can pass its trained or loaded classifier to the existing orchestrator because `predict` matches the contract; a future integration should agree on detector calibration, label availability, and model lifecycle before adding retraining. The chronological row split can put the same app in training and replay, and it does not reserve unseen families or calibration data. Do not interpret results as app-disjoint generalization.

Run `python3 -m unittest discover -s tests` to exercise the classifier, metrics, persistence, and synthetic Parquet integration. The original mock demo remains available as `python3 -m experiments.synthetic_demo`.

## Real dataset run: partition verification

The local cleaned file was globally sorted with:

```sh
python3 -m pipeline.parquet_replay data-cleaning/output/flows_clean.parquet data-cleaning/output/flows_sorted.parquet
```

The sorted file contains 1,618,102 rows, matching the cleaned input, and its timestamps were checked in order across all batches. With the 30/70 row split, training has 485,430 flows: 63,470 benign and 421,960 adware. Replay has 1,132,672 flows: all benign and no adware. The last training and first replay timestamps both equal `2017-06-18 04:01:42` because equal timestamps can cross the row-count boundary. Two app IDs appear in both partitions. This run cannot evaluate detection of adware in replay, and does not establish app-disjoint generalization.

## Real-data baseline results

Run on 2026-11-02 with Python 3, scikit-learn 1.7.2, the default 100 trees, one training worker, seed 42 and 10,000-flow batches. After the sort command above, the experiment was run as follows, under a process memory watchdog:

```sh
python3 -m experiments.random_forest_baseline data-cleaning/output/flows_sorted.parquet \
  --batch-size 10000 --seed 42 --model-out results/random_forest.joblib \
  --output results/random_forest.json
```

| Measure | Result |
| --- | ---: |
| Training flows / replay flows | 485,430 / 1,132,672 |
| Replay batches | 114 (113 of 10,000; last 2,672) |
| Model fitting time | 168.32 seconds |
| Peak process RSS, training through replay | 1,272,102,912 bytes (1.185 GiB) |
| Replay accuracy | 8.58% |
| Adware precision | 0% |
| Adware recall | Undefined: no positive replay labels |
| F1 | 0% using the implementation's zero-division convention; not meaningful for measuring adware detection here |
| Confusion matrix `[[TN, FP], [FN, TP]]` | `[[97,197, 1,035,475], [0, 0]]` |
| Inference time per batch | 0.296 s mean, 0.294 s median; 0.099–0.454 s range |

Per-batch results and timing are in `results/random_forest.json`; `results/random_forest_summary.json` contains aggregate counts. Both and the 880,600,103-byte saved model are local, Git-ignored artifacts. The saved model was reloaded and its first-batch confusion matrix matched the experiment output. All batch IDs, sizes, and the total replay count were checked. The first ten batches had 13.04% accuracy and the last ten had 5.87% accuracy, but all replay traffic is labeled benign: this is a change in false-positive behavior, not evidence of adware recall degradation. Overall, 91.42% of benign replay flows were falsely flagged.

The watchdog sampled a peak RSS of 1.182 GiB; the OS process high-water mark above includes loading, fitting and inference, not just model memory. The float32 training matrix is approximately 105.6 MiB; the 840 MiB model file is a disk size, not a separate RAM measurement. The exact peak for the earlier sort was not captured, so it cannot be included in the measured process peak. Full-data loading, training and inference stayed below the 8 GiB budget, but this does not establish an 8 GiB guarantee for different data or settings.

Before integrating drift detection, agree on an app-disjoint train/calibration/replay design that includes labeled adware in replay and explicitly introduces unseen families. Do not tune a detector on this replay's evaluation labels. The present split has only benign replay flows and two overlapping apps, so it is unsuitable for assessing adware detection or generalization.

## App-disjoint experiment

Use the app-disjoint strategy to evaluate unseen apps while retaining both classes in training and replay. It draws whole apps separately for benign and adware, using a seeded shuffle and a per-class flow target; the final fraction is approximate. The partitioner scans app-level metadata and filters the sorted Parquet lazily. See [data and partitioning](../data/partitioning.md) for selection, ordering, family holdouts, and the important fact that training timestamps can be later than replay timestamps.

```sh
python3 -m experiments.random_forest_baseline data-cleaning/output/flows_sorted.parquet \
  --partition-strategy app_disjoint --partition-seed 42 --seed 42 \
  --batch-size 10000 --model-out results/app_disjoint.joblib \
  --output results/app_disjoint.json
```

The existing `global_timestamp` strategy remains the default; the CLI refuses to overwrite an existing model or result. `--unseen-family Selfmite` can be repeated to explicitly hold families out. The output records strategy, seed, selected app IDs, class flow counts, and known/unseen replay families. App-disjoint model files record SHA-256 signatures for the sorted Parquet and training app selection; a loaded app-disjoint model is accepted only for the same dataset and selected training apps, and is rejected under global timestamp partitioning. Legacy global-timestamp models still lack dataset provenance and should be used only when the caller can verify their training data.

A different app split uses a different training and evaluation dataset. Scores from it cannot be interpreted as a controlled improvement over the earlier global-time experiment. Agree on app/family assignments, drift calibration, and label availability before connecting a detector or retraining loop.

### App-disjoint real-data results (2026-11-02)

The command above ran with the default 100 trees, one training worker, seed 42, partition seed 42, no explicit family holdout, and 10,000-flow batches. It used the already-sorted dataset and did not overwrite the earlier global-timestamp results.

| Measure | Result |
| --- | ---: |
| Training flows / apps | 485,936 / 579 |
| Training benign / adware flows | 359,006 / 126,930 |
| Replay flows / apps | 1,132,166 / 1,225 |
| Replay benign / adware flows | 837,136 / 295,030 |
| Replay batches | 114 (113 of 10,000; last 2,166) |
| Model fitting time | 170.25 s |
| Peak process RSS, OS high-water mark | 1,685,237,760 bytes (1.570 GiB) |
| Accuracy / adware precision / recall / F1 | 75.05% / 53.44% / 33.06% / 40.85% |
| Confusion matrix `[[TN, FP], [FN, TP]]` | `[[752,164, 84,972], [197,493, 97,537]]` |
| Total / mean inference time | 35.94 s / 0.315 s per batch |

Training and replay share no app IDs. The replay contains nine known adware families (Dowgin, Ewind, Feiwo, Gooligan, Kemoge, Koodous, Mobidash, Shuanet, Youmi) and one family absent from training (Selfmite). Selfmite was absent by chance under seed 42, not by an explicit holdout; the aggregate metrics mix known and unseen families and are not family-specific scores.

The observed watchdog sample peaked at 1.572 GiB; RSS includes data loading, fitting and replay, but does not measure the previous sort. The output model is 1,240,424,147 bytes on disk, and the 485,936-by-57 float32 training matrix alone is about 106 MiB. The 8 GiB budget was not approached in this run; other inputs and model settings may use more memory. `results/app_disjoint.json` includes every batch and app assignment; `results/app_disjoint_summary.json` contains aggregate metrics, and `results/app_disjoint.joblib` is the trained model. These local artifacts are Git-ignored.

This evaluates an app-disjoint sample with chronological order *within replay*, but the app assignment is not a time cutoff: training can include future timestamps relative to replay. The distribution, families, and apps differ from the earlier global-timestamp run, so the two scores do not isolate the effect of any single change. Before adding drift detection or retraining, agree on app/family splits, a separate detector calibration set, and when labels become available; add family-specific metrics for known- versus unseen-family experiments.
