# Exploratory classifier search

> **Reproducing these results (since 2026-11-20).** The real-data experiments in this guide read v1 replay, which contains captures now reserved as the final test, so the pipeline refuses to run them by default. Prefix a command with `CSE542_ALLOW_FINAL_TEST=1` to reproduce the historical results; do not use them for new tuning. See [app groups](../data/app-groups.md#final-test-guard).

This local search compares a small, predefined grid of classifiers; it does not establish the best model for all app families. The implementation is `experiments/model_search.py`.

## Design

- Reuse the same 579 training apps and the same 982 replay apps as the earlier app-disjoint experiments. The previous 243 calibration apps are deterministically divided by class into a model-validation set and a separate reserved detector-calibration set. No app occurs in more than one set.
- Select model and classification threshold by flow-level F1 on validation only. Thresholds from 0.05 to 0.95 in increments of 0.05 are compared, with precision and then threshold used as tie-breakers. Evaluate the selected model and the existing Random Forest baseline on held-out replay after selection.
- Candidates: the saved default 100-tree Random Forest; a 100-tree balanced Random Forest; saved default LightGBM and balanced LightGBM; SGD logistic classifiers with and without balanced class weights; and KNN with 5 or 15 neighbors. The KNN models use a fixed, class-stratified **5,000-flow training sample**; the other candidates use the full training set. Scaling for KNN and SGD is fitted on training flows only.
- The random forest and saved LightGBM model are reused, not retrained. The experiment preserves previous results and writes to a new output directory.

Validation has only a small number of adware apps and does not represent every seen family. The Selfmite family is absent from validation and appears in held-out replay. The replay has been examined in earlier exploratory runs, so it is not a fresh untouched test for the wider research process, even though this search does not use its labels for model or threshold selection. App assignment is not a causal time cutoff. Any drift detector must be calibrated separately on the reserved detector-calibration apps after model and threshold selection.

## Run

Install the core dependencies (`uv sync --frozen`), then choose a new output directory:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 -m experiments.model_search --output results/model_sweep_repeat --knn-sample 5000
```

The experiment requires the sorted Parquet file and saved Random Forest and LightGBM models; it reads the app groups from `splits/app_groups.json` (`--app-groups`). The original run split held-out apps into validation and detector calibration inside this script; that step now lives in [`pipeline/app_groups.py`](../data/app-groups.md) and produces the same apps. The models and results are Git-ignored local artifacts. The CLI does not itself enforce an 8 GB memory limit; monitor memory or use an appropriate watchdog. It writes app assignments, candidate validation results, trained candidate models, and a summary without overwriting an existing output directory. The class-weighted models can produce probability scores whose calibration differs; model confidence and drift thresholds must be calibrated independently rather than assumed equivalent.

## Search results (2026-11-04)

The run compared 19 thresholds for each of eight configurations using 106,105 flows from 121 validation apps. It reserved 122 different apps for detector calibration, then evaluated the selected model once on the same 982 held-out replay apps used by prior diagnostics. The KNN sample contained 5,000 training flows, of which 1,306 were adware.

| Candidate | Best validation F1 | Selected threshold |
| --- | ---: | ---: |
| Random Forest, default | 42.94% | 0.20 |
| Random Forest, class-balanced | **43.09%** | 0.20 |
| LightGBM, default | 41.43% | 0.20 |
| LightGBM, class-balanced | 41.78% | 0.45 |
| SGD logistic, default | 36.03% | 0.20 |
| SGD logistic, class-balanced | 36.10% | 0.45 |
| KNN, 5 neighbors | 36.39% | 0.15 |
| KNN, 15 neighbors | 36.60% | 0.10 |

The two Random Forest validation scores are very close. The selected balanced forest with threshold 0.20 was then compared to the saved default forest at its original 0.50 threshold on 917,953 replay flows:

| Held-out replay metric | Default forest, threshold 0.50 | Selected balanced forest, threshold 0.20 |
| --- | ---: | ---: |
| Accuracy | 74.80% | 64.45% |
| Precision | 55.28% | 40.55% |
| Recall | 33.90% | 68.53% |
| F1 | 42.03% | 50.95% |
| Seen-family adware recall | 34.26% | 68.80% |
| Selfmite recall | 27.40% | 63.69% |
| Confusion matrix `[[TN, FP], [FN, TP]]` | `[[602,786, 67,833], [163,491, 83,843]]` | `[[422,085, 248,534], [77,830, 169,504]]` |

The selected model improves recall at the cost of many more benign flows classified as adware. This comparison changes **both** class weighting and the classification threshold, so it does not isolate their separate effects. It does not prove that the model improves drift detection: detector thresholds must be calibrated for the selected classifier and its chosen decision threshold using the separately reserved apps. Its held-out replay was also used in earlier exploratory work, so it is not a fresh final test. The single validation split contained adware from only five known families, and detector calibration contains six known families, with only two families represented in both sets.

The search process peaked at approximately 3.80 GiB RSS while evaluating two forests; the selected forest fitting time was 206.35 seconds. Timing is not a controlled benchmark, and this memory figure includes the models, data, and runtime, not one classifier alone. Local, Git-ignored artifacts are in `results/model_sweep_20261103/`: `validation.json` records all candidate metrics, `app_assignments.json` records the app split, `summary.json` records held-out results, and `.joblib` files contain trained candidates. The existing Random Forest and LightGBM artifacts remain separate. The original run used a watchdog to stop at 6.5 GiB process RSS or below 1 GiB available system memory.

## Detector check for the validation winner (2026-11-04)

The selected balanced forest at threshold 0.20 was compared with the default forest at threshold 0.50. Each detector was separately calibrated on the same 600 no-change bootstrap windows from the **122 reserved calibration apps**, with a 90% benign / 10% known-adware mix. The two models were then scored on the same 25 matched pairs of held-out replay windows, with 500 of 1,000 seen-adware flows replaced by Selfmite in each changed window. The baseline PSI, flag rate and uncertainty scores match the earlier 25 paired windows before applying the newly calibrated thresholds.

| Detector measure | Default forest | Selected balanced forest |
| --- | ---: | ---: |
| Seen-only control alarms | 1 / 25 | 2 / 25 |
| Selfmite-window alarms | 2 / 25 | 2 / 25 |
| Selfmite-only alarms within a pair | 1 / 25 | 0 / 25 |

The selected model's higher classifier recall did not produce more Selfmite-only drift alarms in this small check. The 122 calibration apps include only six adware apps across six known families; this, the single seed and family, recurring apps, and 25 pairs limit the interpretation. These control alarm counts are empirical for this constructed mixture, not certified false-alarm rates. The calibrated baseline here uses fewer calibration apps than the previous 243-app diagnostic, so its alarm counts should not be compared as if calibration were unchanged.

The 0.20 selected classifier threshold is used to compute its flag-rate signal; uncertainty still uses the detector's fixed `max(p, 1-p) < 0.8` definition. The detector check's process high-water mark was approximately 2.98 GiB. Results and model-specific thresholds are stored locally in `results/model_sweep_drift_20261104/`; they are Git-ignored. To repeat with the same local inputs and a new output directory:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 -m experiments.selected_model_drift --sweep-dir results/model_sweep_20261103 \
  --output results/model_sweep_drift_repeat
```

Neither diagnostic CLI enforces a memory budget itself. The reported detector run used a watchdog that stopped above 6.5 GiB RSS or below 1 GiB available system memory. Repeat with more app splits and unseen families before drawing general conclusions.

## Threshold check (2026-11-04)

After the search, the saved **unweighted** Random Forest was evaluated without retraining at its validation-selected 0.20 threshold on the same replay apps. This separates the threshold change from the change to class-balanced training:

| Held-out replay metric | Default forest, 0.50 | Default forest, 0.20 | Balanced forest, 0.20 |
| --- | ---: | ---: | ---: |
| Accuracy | 74.80% | 64.10% | 64.45% |
| Precision | 55.28% | 40.33% | 40.55% |
| Recall | 33.90% | 69.33% | 68.53% |
| F1 | 42.03% | 51.00% | 50.95% |
| Selfmite recall | 27.40% | 63.92% | 63.69% |
| Benign flows flagged | 67,833 / 670,619 | 253,682 / 670,619 | 248,534 / 670,619 |

The unweighted forest at 0.20 performed similarly to the balanced forest at 0.20 on this replay. Thus, the threshold change accounts for much of the observed recall gain in this specific run; this is not a general causal conclusion. Both lower-threshold models flagged about 37–38% of benign flows, compared with about 10% for the original threshold. The replay was previously examined, and the comparison remains exploratory.

Results are saved locally in `results/model_sweep_20261103/threshold_ablation.json`. To reproduce without retraining and with a new output filename:

```sh
python3 -m experiments.model_threshold_ablation \
  --output results/model_sweep_20261103/threshold_ablation_repeat.json
```

This check did not recalibrate or run the drift detector for the unweighted forest at 0.20. The preceding detector comparison used the default forest at 0.50 and balanced forest at 0.20, with separate detector thresholds.
