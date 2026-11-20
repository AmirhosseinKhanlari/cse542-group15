# App groups

The real-data experiments put each **capture** in exactly one group. A capture is one recording file (`app_id`, e.g. `07_05_2017-be-2016-com.antivirus`). Several captures can record the same Android package (benign) or the same APK hash (adware). `pipeline.app_groups.package_id` extracts that identity: the last `-`-separated part of the capture ID.

`pipeline/app_groups.py` creates, saves, loads and checks the groups. Three versions are committed:

| File | Identity | Used by |
| --- | --- | --- |
| `splits/app_groups.json` (v1) | capture | All experiments up to 2026-11-20; still the default for `--app-groups` |
| `splits/app_groups_v2.json` (v2) | capture | Mixed-batch runs on 2026-11-20 before the package fix; kept as the capture-disjoint baseline |
| `splits/app_groups_v3.json` (v3) | **package** | The mixed-batch experiment (`configs/drift_experiment.yaml`) |

In v1 and v2, groups are disjoint by capture but **not by package**. v2 has 42 packages in more than one group (all benign), including 5 shared between training and final test: for example, `com.antivirus` has a July capture in training and a June capture in final test. A "new app" in v2 can therefore be another recording of a familiar package. v3 fixes this for the groups used in evaluation.

| Group | v1 | v2 | v3 | v3 adware captures | Used by | Purpose |
| --- | --- | --- | --- | --- | --- | --- |
| Training | 579 | 579 | 579 | 32 | Classifier | Learn benign vs adware |
| Validation | 121 | 121 | 121 | 6 | Classifier | Choose the model and decision threshold (0.20 was chosen here) |
| Detector calibration | 122 | 448 | 450 | 25 (all 9 known families) | Drift detector | New-but-normal traffic (known families only) to set alarm thresholds |
| Replay | 982 | 328 | 320 | 20 (incl. 2 Selfmite) | Both | Day-to-day experiments; contains the unseen family Selfmite |
| Final test | – | 328 | 310 | 21 (incl. 2 Selfmite) | Both, **at the end only** | Reserved for the final evaluation |
| Excluded | – | – | 24 | 0 | Nobody | Captures whose package also appears in training or validation |

Training and validation are identical in all three versions, so the saved Random Forest (`results/app_disjoint.joblib`, trained on the 579 training captures) stays valid. Selfmite appears only in replay and final test, because it has no training captures. Flow counts are in the `summary` section of each file.

## History of the final test

Every final-test capture was part of v1 replay, and v1 replay was evaluated by experiments up to 2026-11-04 (all 310 v3 final-test captures appear in the saved v1 chronological replay). The final test is therefore **reserved from 2026-11-20 onward**; it is not a historically untouched test set. For a confirmatory result, either use captures nobody has evaluated (e.g. an external dataset), or report this limitation and run one frozen protocol across several package and family holdouts.

## Final-test guard

`pipeline/reserve.py` keeps the reserve from being reopened by accident. The pipeline's file readers raise `ReservedDataError` if they would read a capture from the v3 final test. These are app-filtered batches (`app_batches`, used by `AppDisjointPartitions` and `AppGroups.batches`), the global-timestamp `ParquetPartitions`, and the legacy CSV loader `load_timestamp_partitions`. The guard fails closed: if `splits/app_groups_v3.json` is missing, these reads are refused unless explicitly allowed. In practice:

- v2 and v3 replay and detector calibration read normally;
- v1 replay and v2 final test are blocked, because they contain reserved captures;
- **experiments written before 2026-11-20** (for example `threshold_drift_replay`, `random_forest_baseline --partition-strategy app_disjoint`, the coverage experiments) read v1 replay and are now blocked. To reproduce their historical results, opt in explicitly:

```sh
CSE542_ALLOW_FINAL_TEST=1 python3 -m experiments.threshold_drift_replay --output results/threshold_drift_replay_repeat
```

- in Python, pass `allow_reserved=True`; for the final evaluation itself, use `groups.final_test_batches(data, final_evaluation=True)`.

Not covered: `pipeline.replay.replay`, which only re-batches data already in memory, and the teammate's standalone `drift_detection/drift_psi.py`, which reads data on its own.

## How the groups are created

`AppGroups.create(data)` builds v1 in three deterministic steps. With the defaults, it reproduces the split used by the experiments of 2026-11-03 and 2026-11-04 exactly (`tests/test_app_groups.py` checks this when the local dataset exists).

1. **Training vs the rest.** `AppDisjointPartitions` (seed 42) shuffles captures separately for each class and takes whole captures until training holds about 30% of that class's flows. See [data and partitioning](partitioning.md#app-disjoint-partitioning).
2. **Hold some captures out of replay.** About 20% of each benign group and each known adware family is held out (seed 42). Unseen-family captures stay in replay. This step was previously in the Git-ignored `results/real_drift_check_20261103/run_check.py`.
3. **Split the held-out captures** by class in half: validation and detector calibration (seed 20261103). This step was previously in `experiments/model_search.py`.

**v2 (`with_final_test`).** Starting from v1, replay captures are split per class and family (seed 20261120): about a third join detector calibration, about a third form the final test, and the rest stay in replay. Unseen-family captures never join detector calibration: half go to the final test and half stay in replay.

**v3 (`package_disjoint`).** Starting from v2, training and validation are unchanged. In detector calibration, replay and final test:

- captures whose package also appears in training or validation move to `excluded` (24 benign captures);
- a package spread over several of these groups moves entirely to the first of detector calibration, replay, final test in which it appears (17 captures moved). The final test only ever loses captures under this rule (328 → 310), never gains any.

Each version records its settings and a hash of the version it came from; the tests check that v1 reproduces v2, and v2 reproduces v3, exactly.

```sh
python3 -m pipeline.app_groups reserve --source splits/app_groups.json --output splits/app_groups_v2.json
python3 -m pipeline.app_groups package-disjoint --source splits/app_groups_v2.json --output splits/app_groups_v3.json
python3 -m pipeline.app_groups overlap --groups splits/app_groups_v2.json    # packages shared between groups
```

Training and validation still share 3 packages in every version. Validation was only used to choose the model and threshold (before this split existed), so this is a historical limitation of that choice, not of the evaluation groups.

## Using the groups in an experiment

```python
from pipeline.app_groups import AppGroups

data = 'data-cleaning/output/flows_sorted.parquet'
groups = AppGroups.load('splits/app_groups_v3.json')   # checks the groups
groups.check_dataset(data)                 # optional: same dataset file (hashes ~200 MB)
parts = groups.partitions(data)            # AppDisjointPartitions with the saved settings, checked to match

for batch in groups.training_batches(data):
    ...                                    # batch.features, batch.labels, batch.metadata
for batch in groups.replay_batches(data):  # chronological
    ...

groups.identity(capture_id)                # package in v3, the capture itself in v1/v2
groups.unseen_families                     # {'Selfmite'}
groups.signature() == model.app_partition_signature   # model was trained on these training captures
```

`batches(data, name)` accepts `'training'`, `'validation'`, `'detector_calibration'`, `'replay'` or `'final_test'` (the last only with an opt-in, see above); `'excluded'` is refused. Batches keep the shared `Batch` contract: features exclude labels and metadata, and timestamp order is preserved. Group membership, family, label and package are evaluation metadata and are never model features.

Code that groups captures, such as the false-alarm folds and app pieces in the mixed-batch experiment, should use `groups.identity`, so that all captures of one package stay together.

Every real-data experiment takes `--app-groups PATH` (default v1). `controlled_drift_check` and `lightgbm_comparison` reuse detector thresholds calibrated on 2026-11-03, before the held-out captures were split. For those two experiments, calibration means validation and detector calibration together, and they check that this matches the app list saved with the thresholds.

## Checks

Loading or creating groups raises `ValueError` if:

- a capture is in more than one group, or any capture is missing;
- any of the four core groups is empty, or any group in use (except `excluded`) lacks either benign or adware captures;
- validation or detector calibration contains an adware family that training does not contain (checked directly, so a family placed outside replay cannot slip through);
- a family requested as held out (`requested_unseen_families`) appears in training, validation or detector calibration;
- with package identity, detector calibration, replay or final test shares a package with any other group;
- the file format version is unknown (versions 1 and 2 are read).

`check_dataset` compares the dataset hash, `check_partitions` compares an `AppDisjointPartitions` object, and `check_model` compares a saved classifier's training signature.

## Creating a different split

```sh
python3 -m pipeline.app_groups check --data data-cleaning/output/flows_sorted.parquet
python3 -m pipeline.app_groups create --output splits/app_groups_seed7.json --partition-seed 7
python3 -m pipeline.app_groups create --output splits/app_groups_ewind.json --unseen-family Ewind
```

`create` refuses to overwrite an existing file. A new split needs a new model, detector calibration and results: saved models record the training captures they used, and `check_model` and the experiments reject a mismatch. A package-disjoint split that also changes training must be refitted, not reused. Pass the new file to experiments with `--app-groups`.

## Limitations

- This is one seeded split with one unseen family (2 replay and 2 final-test captures of Selfmite).
- Training is app-disjoint, not a time cutoff: training captures may contain flows recorded after replay flows.
- Package identity for adware is the APK hash; different versions of one adware package have different hashes and are not grouped.
- See [mixed-batch replay](../developer/mixed-replay.md) for the detector checks and [plans](../plans/next-steps.md) for open decisions.
