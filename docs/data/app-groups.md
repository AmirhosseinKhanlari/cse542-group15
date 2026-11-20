# App groups

The real-data experiments put each app in exactly one of four groups. `pipeline/app_groups.py` creates, saves, loads and checks the groups. The split is committed in `splits/app_groups.json`, so every teammate uses the same apps.

| Group | Apps | Flows | Used by | Purpose |
| --- | --- | --- | --- | --- |
| Training | 579 | 485,936 | Classifier | Learn benign vs adware |
| Validation | 121 | 106,105 | Classifier | Choose the model and decision threshold (the 0.20 threshold was chosen here) |
| Detector calibration | 122 | 108,108 | Drift detector | Show the detector new-but-normal traffic (known families only) to set its alarm thresholds |
| Replay | 982 | 917,953 | Both | Final test, replayed in time order; contains the unseen family Selfmite |

The flow counts come from the `summary` section of `splits/app_groups.json`. Replay is the only group that contains Selfmite, because Selfmite has no training apps.

## How the groups are created

`AppGroups.create(data)` runs three deterministic steps. With the defaults, it reproduces the split used by the experiments of 2026-11-03 and 2026-11-04 exactly (`tests/test_app_groups.py` checks this when the local dataset exists).

1. **Training vs the rest.** `AppDisjointPartitions` (seed 42) shuffles apps separately for each class and takes whole apps until training holds about 30% of that class's flows. See [data and partitioning](partitioning.md#app-disjoint-partitioning).
2. **Hold some apps out of replay.** From the remaining apps, about 20% of each benign group and each known adware family is held out (seed 42). Unseen-family apps are never held out, so they stay in replay. This step was previously in the Git-ignored `results/real_drift_check_20261103/run_check.py`.
3. **Split the held-out apps.** The held-out apps are split by class in half: validation apps and detector calibration apps (seed 20261103). This step was previously in `experiments/model_search.py`.

The settings, a dataset SHA-256, a per-group summary and each app's family, label and flow count are stored with the app lists.

## Using the groups in an experiment

```python
from pipeline.app_groups import AppGroups

data = 'data-cleaning/output/flows_sorted.parquet'
groups = AppGroups.load()                  # splits/app_groups.json; checks the groups
groups.check_dataset(data)                 # optional: same dataset file (hashes ~200 MB)
parts = groups.partitions(data)            # AppDisjointPartitions with the saved settings, checked to match

for batch in groups.training_batches(data):
    ...                                    # batch.features, batch.labels, batch.metadata
for batch in groups.detector_calibration_batches(data):
    ...
for batch in groups.replay_batches(data):  # chronological
    ...

groups.unseen_families                     # {'Selfmite'}
groups.signature() == model.app_partition_signature   # model was trained on these training apps
```

`batches(data, name)` accepts `'training'`, `'validation'`, `'detector_calibration'` or `'replay'`. Batches keep the shared `Batch` contract: features exclude labels and metadata, and timestamp order is preserved. Group membership, family and label are evaluation metadata and are never model features.

Every real-data experiment takes `--app-groups PATH` (default `splits/app_groups.json`). `controlled_drift_check` and `lightgbm_comparison` reuse detector thresholds calibrated on 2026-11-03, before the held-out apps were split. For those two experiments, calibration means validation and detector calibration apps together, and they check that this matches the app list saved with the thresholds.

## Checks

Loading or creating groups raises `ValueError` if:

- an app is in more than one group, or any app is missing;
- any group is empty or lacks either benign or adware apps;
- an unseen family (in replay but absent from training) appears in validation or detector calibration;
- the file format version is unknown.

`check_dataset` compares the dataset hash, `check_partitions` compares an `AppDisjointPartitions` object, and `check_model` compares a saved classifier's training-app signature.

## Creating a different split

```sh
python3 -m pipeline.app_groups check --data data-cleaning/output/flows_sorted.parquet
python3 -m pipeline.app_groups create --output splits/app_groups_seed7.json --partition-seed 7
python3 -m pipeline.app_groups create --output splits/app_groups_ewind.json --unseen-family Ewind
```

`create` refuses to overwrite an existing file. A new split needs new models, detector calibration and results: saved models record the training apps they used, and `check_model` and the experiments reject a mismatch. Pass the new file to experiments with `--app-groups`.

## Limitations

- This is one seeded split with one unseen family. The replay apps have been examined in earlier experiments, so they are not a fresh untouched test.
- Training is app-disjoint, not a time cutoff: training apps may contain flows recorded after replay flows.
- The detector calibration group provides separate apps for threshold calibration. It does not validate the detector's false-alarm rate on independent unchanged traffic; see [drift detection](../developer/drift-detection.md) and [plans](../plans/next-steps.md).
- The detector calibration group has only six adware families, so it cannot represent every known family.
