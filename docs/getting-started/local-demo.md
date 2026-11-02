# Local demo and tests

From the repository root, install the existing dependencies and run:

```sh
python3 -m pip install -r requirements.txt
python3 -m experiments.synthetic_demo
python3 -m unittest discover -s tests
```

The demo writes `results/synthetic_demo.csv` and overwrites that destination if it exists. Pass `--output PATH` or `--seed N` to change the destination or seed. Its classifier, detector, decisions, and costs are mock examples; it does not train or update a real model. See [architecture](../architecture/overview.md) for the flow.

To sort and replay a real cleaned Parquet dataset, see [data and partitioning](../data/partitioning.md). The cleaned Parquet file is Git-ignored; each teammate must obtain or generate it locally.

For the separate real-classifier experiment and model persistence, see the [Random Forest baseline guide](../developer/classifier.md).

The [integrated drift demo](../developer/drift-detection.md#run-and-test) uses a real detector and synthetic calibration; it refuses to overwrite its output.
