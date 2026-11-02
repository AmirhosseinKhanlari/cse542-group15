# Local pipeline starter

## Goal and scope

This starter connects synthetic traffic, batch replay, a mock classifier, a mock drift detector, a mock decision engine, and per-batch results. It is independent of AWS and of the cleaned dataset's schema. The mocks are integration examples, not the team's real algorithms. Decisions are recorded only; no model update or retraining is performed.

## Run

From the repository root, install the project dependencies (`python3 -m pip install -r requirements.txt`), then run:

```sh
python3 -m experiments.synthetic_demo
python3 -m unittest discover -s tests
```

The demo writes `results/synthetic_demo.csv`; use `--output PATH` or `--seed N` to change its destination or random seed. Each row records batch size, evaluation accuracy, mock drift and flag rate, action, reason, and illustrative cost. Costs are arbitrary mock values.

## Flow and boundaries

`replay` preserves the supplied row order and yields batches, including a final partial batch. `run` passes features to the classifier, features and predictions to the drift detector, and the drift result to the decision engine. Labels are used by the orchestrator only to calculate evaluation accuracy. The mock detector triggers by batch number, not PSI; the synthetic shift is not an actual unseen malware family.

The demo has no training, calibration, or test split and is only an integration exercise. Before real experiments, agree on app-level splits, label availability, the dataset adapter, detector calibration, retraining interfaces, and cost measurements. Real decisions must not use evaluation labels unless the experiment explicitly models their availability.

## Work log

- Added a small component contract, deterministic batch replay, orchestration loop, mocks, synthetic demo, and integration tests.
- Preserved the existing data-cleaning module. At that stage, real classification, drift detection, retraining, and strategy comparison remained for later integration; see the later work log entries.

## Timestamp-based dataset partitioning

This section describes the older in-memory CSV path. For the disk-backed Parquet sort and lazy Parquet training/replay iterators, see [data and partitioning](data/partitioning.md).

`pipeline.partitioning.load_timestamp_partitions(path)` reads a cleaned **CSV** into memory, validates it, and sorts all flows globally by `timestamp` using a stable sort. It reserves the first `floor(0.30 × row_count)` rows for initial training; all remaining rows are replayed sequentially in batches of a caller-specified size. The final batch may be smaller. Ties retain their original CSV order, even across the split, so the same input file produces the same partition. Empty or very small files can have zero training rows.

Timestamps preserve the recorded order rather than mixing past and future at random; they enable an experiment that observes later traffic after training on earlier traffic. They do not guarantee realistic deployment drift or guarantee that unseen families appear later. The source dataset records apps in separate sessions, so its timeline may reflect collection conditions. This row-based split can place the **same app in training and replay**, creating leakage and optimistic results; it does not implement the app-level or known/unseen-family splits discussed by the team. Decide on an app-disjoint evaluation design before drawing conclusions. Tied timestamps can occur on both sides of the boundary. No separate drift-calibration split is provided.

### Input and outputs

The CSV must contain the 57 numeric feature columns named in `FEATURE_COLUMNS` in `pipeline/partitioning.py`, plus `y` (0 benign, 1 adware) and metadata columns `timestamp`, `app_id`, `category`, `family`, `benign_set`, and `is_routine`. Use unambiguous ISO timestamps such as `2017-06-14 04:22:51`. Missing columns, invalid or missing timestamps, non-finite/non-numeric features, and labels other than 0 or 1 raise an error. Extra columns are ignored. Feature names are an explicit allowlist; metadata and labels never enter the features. See the cleaning report for the complete feature list.

The cleaning script currently produces **Parquet**, not a cleaned CSV. Obtain the cleaned Parquet file first; it is not included in this checkout. If needed, convert it locally once (requires pandas and pyarrow):

```sh
python3 -c 'import pandas as pd; pd.read_parquet("data-cleaning/output/flows_clean.parquet").to_csv("data-cleaning/output/flows_clean.csv", index=False)'
```

Use the API from the repository root:

```python
from pipeline.partitioning import load_timestamp_partitions

parts = load_timestamp_partitions("data-cleaning/output/flows_clean.csv")
train = parts.training  # Batch: features, labels, metadata; batch_id is -1
# Train a real classifier using train.features and train.labels when available.
for batch in parts.replay_batches(batch_size=1000):
    # batch.features: 57 columns; batch.labels: evaluation labels;
    # batch.metadata: timestamp, app/family and other metadata.
    pass
```

`replay_batches` is an iterator and does not write batch files, but CSV loading and sorting are **in memory**, not streaming or out-of-core. The current orchestrator accepts the iterator and calls `classifier.predict(batch.features)`, `detector.check(batch_id, features, predictions)`, and `decision_engine.decide(drift)`; it uses labels only for evaluation and does not pass metadata to those components. It records decisions but does not execute training or retraining. Classifier and detector owners should supply implementations matching these contracts or agree on an adapter; detector calibration is not yet wired up. Run tests with `python3 -m unittest discover -s tests`.

## AI development handoff

- Architecture: local CSV partitioner → initial training data and sequential `Batch` iterator → existing orchestrator → classifier, detector, decision engine → per-batch results. The synthetic demo remains a separate mock-only integration example.
- Existing interfaces live in `pipeline/interfaces.py`; `Batch` contains `batch_id`, `features`, `labels`, and optional `metadata`. The original `pipeline/replay.py` still replays preordered features and labels without metadata. The timestamp partitioner adds an alternative source of batches without changing those interfaces.
- Implemented here: CSV schema validation, stable global chronological ordering, 30/70 row-count partitioning, feature/label/metadata separation, lazy batch slicing, and tests. This module does not implement a classifier, PSI detector, model update, strategy comparison, AWS integration, or calibration pipeline; see the separate [Random Forest baseline](developer/classifier.md).
- Next: obtain real cleaned data; agree on app-disjoint and family-based evaluation, label availability, and detector calibration; integrate teammates' components through the existing contracts or reviewed adapters; add precision, recall, F1 and cost evaluation. Validate memory usage on the full dataset.

## Work log: timestamp partitioning

- Added a cleaned-CSV loader, stable timestamp-based split and batch iterator, and partitioning tests; retained the existing pipeline interfaces and mocks.

## Work log: Parquet preprocessing

- Added disk-backed global timestamp sorting and lazy Parquet training and replay batches, without changing the cleaning script or component interfaces. See [data and partitioning](data/partitioning.md).

## Work log: Random Forest baseline

- Added a standalone Random Forest classifier and evaluation experiment; see the [baseline guide](developer/classifier.md). Drift detection and retraining remain separate work.
