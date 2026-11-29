# Pipeline ablation: probes and evidence

Supporting material for [the architecture](../../docs/plans/pipeline-ablation-architecture.md), the
[workload generator](../../docs/developer/workload-generator.md) and the
[experiment framework](../../docs/developer/experiment-framework.md). Raw run directories live under `results/`
(ignored by Git); the summaries here are the committed evidence.

| Path | What it is |
| --- | --- |
| `probes/cesnet_order_probe.py`, `evidence/probes_20261128/cesnet_order.json` | Per-day `ID` order, label adjacency and per-day APP counts of the XS file (architecture appendix A.1) |
| `probes/rf_capacity_probe.py`, `evidence/probes_20261128/rf_capacity.jsonl` | sklearn forest size on staged FS-B bins, APP vs CATEGORY, with capacity bounds (appendix A.2) |
| `probes/hdf5_metadata_probe.py`, `evidence/m1_20261128/hdf5_metadata_probe.json` | Every HDF5 node, attribute and index; CATEGORY is a function of APP (decision 9 check) |
| `evidence/m1_20261128/crosscheck_m2_*.json` | Real-data differential checks of the 100K workloads against the M2 staged sample, edges and bins, and against the familiarity fold rule (`experiments/workload_m2_crosscheck.py`) |
| `evidence/m1_20261128/determinism_*.json` | Workload rebuild and macOS-versus-Linux comparisons (`python -m pipeline.workload compare`) |
| `evidence/m1_20261128/manifest_*.json`, `build_record_*.json` | Manifests and measured build cost of the S0 and S1 100K workloads |
| `evidence/m1_20261128/aggregate_*` | `python -m pipeline.bench aggregate` output over the 26 M1 runs (matrices `b0-100k`, `b0-ingestion-100k`, `b0-memory-100k`) |

Reproduce the M1 runs (local executor on the host, container executor in a Linux VM; see the framework guide for the
container environment):

```sh
python -m pipeline.bench matrix configs/bench/matrices/b0-100k.yaml
python -m pipeline.bench matrix configs/bench/matrices/b0-ingestion-100k.yaml
python -m pipeline.bench matrix configs/bench/matrices/b0-memory-100k.yaml
python -m pipeline.bench aggregate results/bench/b0-100k results/bench/b0-ingestion-100k results/bench/b0-memory-100k \
    --out results/bench/_aggregate-<new>
```

Superseded first attempts of the two container matrices (recorded before the pipeline-peak definition was fixed to
exclude page cache) are kept locally under `results/bench/_superseded-20261128/`.
