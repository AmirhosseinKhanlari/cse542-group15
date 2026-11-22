# Update-strategy comparison

`experiments/update_comparison.py` compares four ways of keeping the classifier current, on one shared replay:

| Strategy | At each update opportunity with new labels |
| --- | --- |
| **keep** | Nothing: the frozen Random Forest (`results/app_disjoint.joblib`) is never updated |
| **incremental** | Adds new trees (placeholder: 10) fitted only on the labels it has not used yet, using scikit-learn's warm start. Existing trees are never changed, and every tree has an equal vote, so trees added for one kind of traffic also shape predictions on all other traffic |
| **full retrain** | Refits a new forest with the baseline's hyperparameters (100 trees, `random_state=42`) on the original training data plus every released label |
| **threshold only** (`retune_threshold`) | Keeps the frozen forest, but re-picks the decision threshold on every released label, with the rule that chose 0.20 on validation: highest F1 over 0.05, 0.10, ..., 0.95, ties broken by precision, then by the higher threshold (F1 is computed exactly, so exact ties go to precision). A re-tune that keeps the same threshold counts as performed but not as an effective update. A control for how much of an update's effect is only a threshold shift |

A fifth strategy, **gated retrain** (`pipeline.validation_gate.GatedRetrain`), puts full retraining behind a validation gate. It is not part of the step-1 or step-2 runs; see the [validation gate](validation-gate.md). For it, `run_strategy` also passes the package of each released label to strategies that set `needs_groups = True`. The other strategies receive exactly the same arguments as before.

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
- **Updated models are scored on later flows from the same replay apps** that supplied their labels, as in deployment (labels come from the apps' own traffic). After the first update that used Selfmite labels, every Selfmite flow came from an app with released labels. Over the whole Selfmite phase, 41% (placeholder) and 14% (generous labels) of Selfmite flows were scored before their app had any released label. Results are also split into flows from apps with and without released labels at scoring time. "Released" does not mean the scoring model has trained on them yet: under the schedule, labels can wait up to 19 batches for the next update.

## Measurements

Per batch and per strategy: the confusion matrix with the model version in use, and per-app counts (with whether the app had released labels yet). Per phase: pooled recall (on flows from adware-labelled captures), share of benign flows flagged and F1.

Every strategy scores the **same flows**, so strategies are compared directly against `keep`. Comparing one strategy before and after an update is misleading, because the batches themselves differ: `keep` also changes between segments without ever updating.

- **Pooled difference from keep**, for recall and the benign flag rate, with a 95% bootstrap CI that **resamples apps (packages)**, not batches. Batches are not independent: one app's flows are spread over many batches, and a single app can drive a difference.
  - The CI is given only when at least 10 apps carry the metric. With fewer, a percentile bootstrap just echoes the per-app values, which are listed instead. This always applies to Selfmite, which has 2 apps.
  - Each comparison also reports the app with the largest absolute contribution (its signed contribution in metric units), a concentration measure, and the range of the difference when any one app is left out.
- The same difference **split by apps with released labels and apps without**. This roughly separates apps whose traffic supplied labels from other apps, but not exactly: released labels may not have been used yet.
- A per-batch mean difference with a batch-level CI is kept in `summary.json` for reference only.
- **Segments:** all batches of a phase, and "with phase labels": the batches after the first update that used labels from that phase. Keep and full retrain act at the same opportunities, so this segment is shared by every strategy.
- **Labels by update:** how many released labels, and how many from the unseen family or the shifted benign collection, each update could use. An update's labels only reach the batches after it.

These CIs describe one plan, one fitted model per update and one app split. They do not cover variation across plans, seeds or splits.

Costs: updates performed (opportunities with new labels where the strategy trained), labels used in training, training seconds, inference seconds, trees and tree nodes at the end, and the process's peak memory.

- **Training seconds** are fitting time for incremental and full retrain (for a fit reused from the [cache](caching.md), the time recorded when it was fitted), and the update's own time for threshold-only.
- **Prediction** scores the trees on all cores but adds their probabilities in tree order (`forest_probability`), so probabilities are bitwise identical to single-threaded prediction. Fitting also uses all cores.
- **Full retrain releases the old forest before fitting the new one,** which keeps peak memory near 3.5 GiB on the real data.
- **For cost measurements, run with `--cache off`:** with cached predictions, inference seconds and peak memory describe the cache, not the computation.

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

Fits and predictions are cached, so a rerun with unchanged inputs takes seconds to a minute and gives identical results. See [caching, snapshots and test tiers](caching.md) for `--cache use|refresh|off` and `--report-from DIR` (reprint a report without rerunning).

The run refuses an existing output directory, and writes it atomically: it appears only when the run is complete. It contains:

- `config.yaml`, `base_config.yaml` and `resolved_config.yaml`;
- `replay_plan.npz`, the ordered plan with its label-release schedule;
- one `batches_<strategy>.json` per strategy;
- `predictions.npz`, every flow's P(adware) per strategy;
- `summary.json`: results, update logs, labels by update, flows used, costs, cache use and provenance;
- `report.md`;
- `snapshot.json`, which identifies the run.

The final test group is never read.

## Checkpoint comparison: did continuing to update help?

Comparing a strategy before and after an update mixes the update's effect with differences between batches. `experiments/update_checkpoint_check.py` answers the question directly, for incremental and full retrain:

1. Find T, the first update that could use labels from a shifted phase (Selfmite or benign shift).
2. Replay the strategy with updates stopped from T (`pipeline.update_checkpoints.StopUpdatingAfter`). Every later batch is then scored by the model as it was just before that update: a saved checkpoint. Everything before T is identical to the continuing run, and this is checked. With the cache, the replay up to T reuses the continuing run's fits and predictions; only the checkpoint model's scores on later batches are new.
3. Compare the continuing run with the checkpoint on the same batches of the phase after T, with the same app-resampled statistics. The run also reports checkpoint and continuing results against keep.

```sh
python3 -m experiments.update_checkpoint_check --config configs/update_comparison.yaml --output results/update_checkpoint_repeat
python3 -m unittest tests.test_update_checkpoints
```

## Design notes and limitations

- **Incremental** is one definition among several. Adding trees does not revise what the old trees learned, and equal votes mean trees added during one phase affect every later phase (see the results). Alternatives such as refitting on a sliding window of recent labels, or re-tuning the threshold after updates, are not implemented.
- **Full retrain** reuses the original training data every time, so new labels are a small share of its training rows and its training cost does not shrink as labels accumulate.
- The decision threshold stays at 0.20 for keep, incremental and full retrain; only the threshold-only strategy changes it.
- Detector thresholds are not involved in step 1. For step 2, decide whether thresholds are recalibrated after a model change, because the flag-rate and uncertainty signals depend on the model.
- One plan, one seed and one app split; one unseen family (2 replay captures) and one benign shift scenario.
- Peak memory is the process high-water mark, not per strategy.
