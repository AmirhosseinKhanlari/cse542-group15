# CSE 542 Group 15: drift-aware malware detection

This project prepares Android network-flow data, replays it in batches, classifies flows as benign or adware, and explores drift detection. The Random Forest baseline and a synthetic integration with the teammate's PSI, flag-rate, and uncertainty detector run locally. Real-data drift calibration, retraining decisions, strategy comparison, and AWS integration are still planned.

## Quick start

Run from the repository root:

```sh
python3 -m pip install -r requirements.txt
python3 -m experiments.synthetic_demo --output /tmp/cse542-mock-demo.csv
python3 -m experiments.drift_demo --output /tmp/cse542-drift-demo.json
python3 -m unittest discover -s tests
python3 drift_detection/test_drift_psi.py
```

The first demo uses mocks; the second trains a small synthetic classifier and uses the real detector with synthetic calibration and a mock decision engine. Choose new output paths for repeated runs: the mock demo can overwrite its output, while the drift demo refuses an existing destination. See [getting started](docs/getting-started/local-demo.md).

## Working with the dataset

The cleaned Parquet and generated models/results are Git-ignored and must be obtained or generated locally. To regenerate the cleaned file from the two source ZIPs, follow [data cleaning](data-cleaning/README.md); the cleaning script reads the archives directly. It sorts within each app, so create a globally sorted file once for replay:

```sh
python3 -m pipeline.parquet_replay data-cleaning/output/flows_clean.parquet \
  data-cleaning/output/flows_sorted.parquet
```

The sort refuses to overwrite an existing destination. For a real-data app-disjoint classifier experiment, choose new output paths:

```sh
python3 -m experiments.random_forest_baseline data-cleaning/output/flows_sorted.parquet \
  --partition-strategy app_disjoint --partition-seed 42 --seed 42 --batch-size 10000 \
  --model-out results/app_disjoint_example.joblib --output results/app_disjoint_example.json
```

See [partitioning](docs/data/partitioning.md) and the [classifier guide](docs/developer/classifier.md) for alternatives, memory needs, and evaluation limitations. The current app split does not guarantee that training precedes replay in time. The raw ZIP files are ignored and remain local. Previously committed copies remain in Git history.

## Documentation

Start with the [documentation index](docs/index.md), [architecture](docs/architecture/overview.md), and [component interfaces](docs/developer/interfaces.md). The [drift integration guide](docs/developer/drift-detection.md) explains calibration and the teammate's standalone detector. Real-data experiments share committed app groups (training, validation, detector calibration, replay, and a reserved final test); see [app groups](docs/data/app-groups.md). The pipeline refuses to read the reserved final-test captures; experiments written before 2026-11-20 need `CSE542_ALLOW_FINAL_TEST=1` to reproduce their historical results. The detector's false-alarm rate on independent unchanged traffic still needs validating before real-data drift alarms can be interpreted.
