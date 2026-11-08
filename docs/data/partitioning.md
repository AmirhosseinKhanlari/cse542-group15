# Data and partitioning

The cleaning script produces a Parquet dataset with 57 numeric flow features, `y` (0 benign, 1 adware), and metadata including timestamp, app ID, and family. Its report records 1,617,519 flows; the cleaned Parquet file is Git-ignored and must be obtained or generated locally. See the [cleaning README](../../data-cleaning/README.md) and [report](../../data-cleaning/output/cleaning_report.md).

This is dataset v2 (2026-11-08), which also fixes extractor errors and the CSVs' 12-hour clock. Results dated up to 2026-11-04 used v1 (1,618,102 flows). A sorted file made from v1 must be regenerated from v2, under a new destination path, before new experiments. Saved models and app lists fail the experiments' signature check against the new sorted file; see [dataset versions](../../data-cleaning/README.md#dataset-versions).

## Capture schedule

`timestamp` records when the lab captured each app, and it is confounded with class. All adware was captured from 13 to 16 June 2017. Benign2017 apps were captured 16–23 June, Benign2016 30 June – 27 July, and Benign2015 4–9 August. 16 June is the only day with flows from both classes. The [cleaning README](../../data-cleaning/README.md#known-data-limitations) gives the exact ranges and counts.

**Only the date is reliable across captures.** The CSVs use a 12-hour clock without AM/PM. Cleaning puts each app's flows back in true order ([step 9](../../data-cleaning/README.md#what-the-script-does-and-why)), but whether a capture ran in the morning or the afternoon is unknown. Within one day, timestamp order therefore mixes morning and afternoon sessions, and it is not the order in which the lab recorded the apps.

**Adware captures include a reboot.** Every adware capture restarts the phone partway through, typically about 24 minutes in (range 2.4–32.7), and 51% of adware flows come after it; only 11 of 1,700 benign captures rejoin the network mid-capture ([known data limitations](../../data-cleaning/README.md#known-data-limitations)). A controlled stream that draws adware from whole captures therefore mixes post-reboot adware traffic with benign traffic that has no counterpart, as the existing [matched seen/unseen comparison](../developer/drift-detection.md#matched-seenunseen-family-comparison-2026-11-03) does. Filter pools with `after_reboot == False`, optionally within a shared `minutes_into_capture` window, when building controlled streams.

This has direct consequences for partitioning:

- **Global-timestamp split:** the earliest 30% of rows contains all adware flows (421,923 in v2; 421,960 in v1), so replay is entirely benign. This follows from the capture schedule, not from a fault in the partitioner.
- **App-disjoint split:** replay batches are processed in timestamp order, so they arrive grouped by class and recording day. Adware comes first, overlapping with benign traffic only on 16 June. The benign sets follow from the newest apps to the oldest. Changes in a detector signal along this order mostly reflect class mix and recording session, not temporal drift.
- **Temporal claims:** neither strategy simulates drift over time. Use controlled streams with a fixed class mix and a known change point to test detection. `benign_set` gives a benign-only comparison by app age, and flows from 16 June a same-day comparison between classes.

## One-time global sort

The cleaner sorts flows within each app, not across the entire dataset. Once the cleaned file is available, create a **new** globally sorted Parquet file:

```sh
python3 -m pipeline.parquet_replay data-cleaning/output/flows_clean.parquet data-cleaning/output/flows_sorted.parquet
```

The destination must not already exist; reuse it in subsequent experiments. To regenerate it, choose a new destination. The input is never modified. The sorter requires an Arrow timestamp column named `timestamp` with no nulls, and retains all columns, types, and metadata from the input (adding a sorted-file marker). Equal timestamps retain original file row order. It creates sorted runs and performs a disk-backed merge with bounded fan-in, then publishes the completed file only on success. Temporary files are created beside the destination and removed afterward. Ensure that directory has sufficient free disk space for the output and intermediate runs, potentially several times the input size. Concurrent preprocessing runs need separate destination paths.

Tune `--chunk-rows` (default 50,000), `--merge-fan-in` (8), and `--merge-read-rows` (2,048) to reduce memory or adjust throughput. Memory depends on row sizes, compression, and Arrow allocation; the approximately 1 GB target is not a hard limit or verified on the full dataset. The merger uses one small input buffer per run plus output buffers and temporary data; it does not load all rows into RAM. It also limits output slice fragmentation, which can produce smaller row groups when many runs interleave.

## Global-timestamp partitioning

```python
from pipeline.parquet_replay import ParquetPartitions

parts = ParquetPartitions('data-cleaning/output/flows_sorted.parquet')
print(parts.train_count, parts.total_count)
for batch in parts.training_batches(batch_size=10000):
    # batch.features, batch.labels, batch.metadata
    pass  # feed a suitable training implementation
for batch in parts.replay_batches():  # default 10,000; last may be smaller
    pass  # or pass this iterator to pipeline.orchestrator.run
```

The first `floor(0.30 * total_rows)` rows form the initial training partition and the remainder forms replay. Both APIs return iterators of existing `Batch` objects. Replay IDs start at 0; training IDs also start at 0 within their own iterator. The 57 features follow the explicit `FEATURE_COLUMNS` list in `pipeline/partitioning.py`; `y` and `timestamp`, `app_id`, `category`, `family`, `benign_set`, `is_routine` metadata are separate. All these columns are required for partitioning. Extra columns remain in the sorted file but are not passed to model batches. The sorter checks timestamp type and nulls; the batch reader checks required columns and the sorter marker, but does not validate numeric values, label values, or independently verify sort order. Use the cleaned dataset as input and do not alter the sorted file outside this process.

Parquet row-group metadata supplies the row count and lets replay skip training-only row groups. Iteration reads and converts only bounded batches, not the full dataset; consumers must avoid storing every batch. A conventional classifier may still require the entire training partition in memory: the [Random Forest baseline](../developer/classifier.md) materializes its training matrix; retraining remains a separate integration decision. Small inputs may yield zero training rows. The older [CSV partitioner](../local-pipeline.md#timestamp-based-dataset-partitioning) remains available, but loads the whole dataset in memory.

A chronological split simulates later traffic after earlier training, but does not ensure unseen families or app-disjoint evaluation. The same app can appear on both sides, creating leakage; timestamps can tie across the boundary. No calibration split is provided. Recorded times reflect separate collection sessions rather than natural deployment drift, and on this dataset they separate the classes; see [capture schedule](#capture-schedule).

## App-disjoint partitioning

`pipeline.app_partitioning.AppDisjointPartitions` assigns each whole app to training or replay. It scans only `app_id`, `family`, and `y` in bounded batches to count flows per app, rejecting missing or inconsistent app labels and families. It then sorts app IDs, uses a fixed seed to shuffle apps separately for each class, and selects the prefix of each shuffled list closest to 30% of that class's flows. At least one app of each class must remain in each partition; fewer than two apps in either class or an incompatible family holdout causes an error. App boundaries and family holdouts can cause the actual flow ratio to deviate from 30/70. This is a reproducible heuristic, not an optimal subset search.

```python
from pipeline.app_partitioning import AppDisjointPartitions

parts = AppDisjointPartitions('data-cleaning/output/flows_sorted.parquet', seed=42)
print(parts.summary)  # flow counts, app IDs, known and unseen replay families
for batch in parts.training_batches(batch_size=10000):
    pass  # train using batch.features and batch.labels
for batch in parts.replay_batches(batch_size=10000):
    pass  # evaluate or pass batches to the existing orchestrator
```

Both iterators scan the globally sorted Parquet and filter by assigned app, preserving timestamp order globally and within every app; final batches may be incomplete. Features, labels and metadata use the same `Batch` contract as the timestamp strategy. App selection is app-disjoint, not a time cutoff: training can include flows recorded after replay flows, so it does not establish a causal online training-before-replay evaluation. The original global-timestamp partitioner remains available for a separate temporal comparison. Comparing scores requires reporting the different training and replay datasets.

**Known gap: versions of the same app.** The partitioner assigns `app_id`s. 39 benign packages were recorded in two or three benign sets under 81 different app IDs, so two versions of one app can land on opposite sides. The cleaned data's `app_group` column identifies these, but the partitioner does not use it yet. The four v2 evaluation columns (`app_group`, `minutes_into_capture`, `is_fragment`, `after_reboot`) stay in the Parquet file but are not part of `METADATA_COLUMNS`, so batches don't carry them; a controlled replay that filters on them must read them directly.

To hold an adware family out of training, supply `unseen_families=('Selfmite',)` in the Python API, or use `--partition-strategy app_disjoint --unseen-family Selfmite` with the baseline experiment. Repeating `--unseen-family` holds out additional families. A requested family must exist and at least one adware app must remain for training; both partitions must retain both classes. Other families can also be absent from training by chance because the default split is stratified by class, not family. Check `parts.summary` for known and unseen replay families; the seed and selected app IDs are included so the split is auditable. This controls family membership, but does not generate synthetic drift or schedule a new family at a prescribed time.

Temporal drift concerns changes over time; app-disjoint replay tests generalization to different apps, while a family holdout tests generalization to a family absent from training. The recorded dataset was collected in separate app sessions, all adware before almost all benign traffic, so time-varying mixtures in replay reflect collection order rather than natural deployment drift. No independent drift-calibration split is implemented; agree on calibration data and when labels are available before connecting a detector.

The metadata scan keeps app-level counts in memory, while the filtered train and replay iterators read bounded flow batches; do not retain all batches in a consumer. The Random Forest still materializes its training matrix and model. These bounds are not a hard 8 GB guarantee: memory also depends on app count, feature widths, Arrow buffers, and estimator settings. Monitor the full process when running the real dataset.

## Tests and future deployment

Run `python3 -m unittest discover -s tests` from the repository root. Small synthetic Parquet files exercise stable ordering, multi-pass merges, row integrity, partitioning and lazy iteration. See the [baseline guide](../developer/classifier.md) for real-data experiment results and limitations. The local temporary-file approach requires a disk-backed filesystem and is independent of AWS; any future S3 or distributed integration must explicitly manage temporary storage, sorting, and artifact lifecycle.
