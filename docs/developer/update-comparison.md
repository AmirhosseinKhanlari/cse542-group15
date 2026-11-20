# Update-strategy comparison

`experiments/update_comparison.py` compares three ways of keeping the classifier current, on one shared replay:

| Strategy | At each update opportunity with new labels |
| --- | --- |
| **keep** | Nothing: the frozen Random Forest (`results/app_disjoint.joblib`) is never updated |
| **incremental** | Adds new trees (placeholder: 10) fitted only on the labels it has not used yet, using scikit-learn's warm start. Existing trees are never changed, and every tree has an equal vote, so trees added for one kind of traffic also shape predictions on all other traffic |
| **full retrain** | Refits a new forest with the baseline's hyperparameters (100 trees, `random_state=42`) on the original training data plus every released label |

This is **step 1**: update opportunities come on a fixed schedule, so every strategy gets the same chances to act. Step 2 will compare this scheduled policy with alarm-triggered updates. Without step 1, a silent alarm could make the three strategies look identical simply because none of them got to act. The drift detector is not used here.

## Shared replay plan

The plan is built once from v3 replay packages (the same frozen setup as the [detector baseline](mixed-replay.md): data, model, app groups, batch construction, 0.20 threshold, seed) and saved with the results (`replay_plan.npz`: rows, batch boundaries, phases, labelled rows, capture IDs). No flow is used twice.

| Phase (placeholder) | Batches | Content |
| --- | --- | --- |
| normal | 60 | Known families; benign flows from Benign2015/2016 |
| selfmite | 30 | All adware flows from Selfmite (about 5,250 of its 7,125 replay flows expected; each summary reports the flows actually used) |
| benign_shift | 40 | All benign flows from Benign2017 (recorded in June 2017, like the adware) |

Each batch has 1,000 flows with an adware share drawn from 5–30%, as in the detector checks. Labelled rows are drawn with a separate random generator, so the batches are identical for any label budget, delay or schedule.

## Labels and updates

- **Label budget** (placeholder): 50 flows per batch are labelled, chosen at random once in the plan, so every strategy uses the same labelled flows.
- **Label delay** (placeholder): labels of batch t become available after batch t + 10. Every batch is therefore predicted before any of its labels exist (the config rejects a delay below 1).
- **Schedule** (placeholder): an update opportunity after every 20th batch. An update affects the following batches only; each strategy scores every batch with its own current model.
- **Opportunities without new labels** (e.g. before the first labels arrive) are skipped by every strategy; full retrain does not refit on unchanged data.
- **Incremental skips** an opportunity whose new labels contain only one class, because fitting trees on one class would reset the forest's class list. Those labels are kept and used at its next update.
- **Updated models are scored on later flows from the same replay apps** that supplied their labels, as in deployment (labels come from the apps' own traffic). In the reported runs, every Selfmite flow and most Benign2017 flows came from apps with already released labels. Results are therefore also split into flows from apps with and without released labels at the time.

## Measurements

Per batch and per strategy: the confusion matrix with the model version in use, and per-app counts (with whether the app had released labels yet). Per phase: pooled recall (on flows from adware-labelled captures), share of benign flows flagged and F1.

Every strategy scores the **same flows**, so strategies are compared directly against `keep`. Comparing one strategy before and after an update is misleading, because the batches themselves differ: `keep` also changes between segments without ever updating.

- **Pooled difference from keep**, for recall and the benign flag rate, with a 95% bootstrap CI that **resamples apps (packages)**, not batches. Batches are not independent: one app's flows are spread over many batches, and a single app can drive a difference. Each comparison also reports the app contributing most and the difference without it.
- The same difference **split by apps with released labels and apps without**, separating adaptation to apps the model was just trained on from generalisation to other apps.
- A per-batch mean difference with a batch-level CI is kept in `summary.json` for reference only.
- **Segments:** all batches of a phase, and "with phase labels": the batches after the first update that used labels from that phase. Keep and full retrain act at the same opportunities, so this segment is shared by every strategy.
- **Labels by update:** how many released labels, and how many from the unseen family or the shifted benign collection, each update could use. An update's labels only reach the batches after it.

These CIs describe one plan, one fitted model per update and one app split. They do not cover variation across plans, seeds or splits.

Costs: updates performed (opportunities with new labels where the strategy trained), labels used in training, training seconds (the strategy's own update only), inference seconds, trees and tree nodes at the end, and the process's peak memory. Prediction runs single-threaded, which makes probabilities bitwise reproducible; fitting uses all cores. Full retrain releases the old forest before fitting the new one, which keeps peak memory near 3.5 GiB on the real data.

## Settings: `configs/update_comparison.yaml`

The file names its `base` (`configs/drift_experiment.yaml`) for the shared settings, and adds `plan`, `labels`, `schedule` and `strategies`. `pipeline/experiment_config.py` (`load_update_config`) validates both. Placeholders are listed in the file and repeated in every summary. `configs/update_comparison_generous_labels.yaml` is a sensitivity variant with the same plan settings and 200 labels per batch, a 2-batch delay and an update every 5 batches.

## Run and test

```sh
python3 -m experiments.update_comparison --output results/update_comparison_repeat
python3 -m experiments.update_comparison --config configs/update_comparison_generous_labels.yaml \
  --output results/update_comparison_generous_repeat     # sensitivity: 200 labels/batch, delay 2, update every 5
python3 -m unittest tests.test_update_strategies
```

Results are recorded in [update-strategy results](../experiment-results/update-comparison.md).

The run refuses an existing output directory. It writes `config.yaml`, `base_config.yaml`, `resolved_config.yaml`, `replay_plan.npz`, one `batches_<strategy>.json` per strategy, `summary.json` (results, update logs, labels by update, flows used, costs, provenance) and `report.md`. The final test group is never read.

## Design notes and limitations

- **Incremental** is one definition among several. Adding trees does not revise what the old trees learned, and equal votes mean trees added during one phase affect every later phase (see the results). Alternatives such as refitting on a sliding window of recent labels, or re-tuning the threshold after updates, are not implemented.
- **Full retrain** reuses the original training data every time, so new labels are a small share of its training rows and its training cost does not shrink as labels accumulate.
- The 0.20 decision threshold stays fixed after every update.
- Detector thresholds are not involved in step 1. For step 2, decide whether thresholds are recalibrated after a model change, because the flag-rate and uncertainty signals depend on the model.
- One plan, one seed and one app split; one unseen family (2 replay captures) and one benign shift scenario.
- Peak memory is the process high-water mark, not per strategy.
