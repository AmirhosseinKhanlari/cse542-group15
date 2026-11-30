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

| `evidence/m2_20261129/equivalence_*.json` | M2: coordinator runs versus the M1 run (byte-identical outputs and event traces) and B0L versus B0; label-store digests per backend (`experiments/m2_equivalence_check.py`) |
| `evidence/m2_20261129/overhead_m1_vs_m2_100k.json` | M2: the f72cc59 online code versus the coordinator, alternating fresh processes (`experiments/coordinator_overhead.py`) |
| `evidence/m2_20261129/memory_cap_sweep.json`, `memory_growth_*.json` | M2: online-phase cgroup caps 64–1024 MiB with anon/file split and reclaim counters; 30-pass growth diagnostic (`experiments/coordinator_memory_growth.py`) |
| `evidence/m2_20261129/aggregate_*` | Aggregate over the M2 matrices (`m2-b0-100k`, `m2-b0l-100k`, `m2-b0-10k`, `m2-b0l-10k`, `m2-memory-cap`) |

| `evidence/m3_20261129/psi_crosscheck_*.json` | M3: B1 runs against the standalone detector (reference, per-batch PSI, decisions; `experiments/psi_monitor_crosscheck.py`) |
| `evidence/m3_20261129/memory_cap_sweep_b1.json`, `aggregate_*` | M3: B1 under online-phase caps 128–256 MiB; aggregate over `m3-b1-100k`, `m3-b1-10k`, `m3-b1-s1-100k`, `m3-b1-memory-cap` |

| `evidence/m4_20261129/m4_engineering_summary.json` | M4 engineering runs (46 cells, commit `4ca8d28`): verification states, determinism across repeats, shared inputs, B2r matching, B0 / B1 byte equality with M3, per-arm costs, memory and admission (`experiments/m4_engineering_summary.py`) |
| `evidence/m4_20261129/aggregate_*`, `runs.log` | Aggregate over `m4-b0b1-regression`, `m4-trigger-s0-100k`, `m4-gate-s0-100k`, `m4-trigger-s1-100k`, `m4-gate-s1-100k`, `m4-trigger-s0-10k`, `m4-memory-cap` (two intentional OOM cells at 256 MiB) |
| `evidence/m4_20261129/retraining_memory_growth.json` | 12 refit-and-deploy cycles with tracemalloc: no retained forests, allocator plateau (`experiments/retraining_memory_growth.py`) |
| `evidence/m4_20261129/psi_aggregation_probe.json` | Read-only audit probe: sequential versus merged-count PSI cost by batch size and partition count; bitwise PSI equality (`probes/psi_aggregation_probe.py`) |

| `evidence/m5_20261129/m5_psi_summary.json`, `m5_psi_summary_run1.json` | M5: B0–B4 regression vs M4, B1 / B1m equivalence (72 cells per run), provenance and per batch-size / source / worker performance (`experiments/m5_psi_summary.py`; run 1 worker CPU invalid in 21 cells, run 2 with cgroup CPU) |
| `evidence/m5_20261129/b1d_store_check_b500.json` | M5: CESNET psi_dev store validated and reduced by `psi_dev`, bitwise equal to B1 on the same platform (`experiments/export_psi_store.py`) |
| `evidence/m5_20261129/retraining_pilot.json`, `gate_null_probe.json`, `aggregate_*`, `runs_run*.log` | M5: retraining scale pilot (40K / 160K / 400K TRAIN rows, proposed settings); offline gate false-acceptance probe on HOLD-sel (`experiments/gate_null_probe.py`) |

| `evidence/m6_20261129/m6_engineering_summary.json`, `runs.log` | FAISS through the retrieval contract (arm Rk): backend swap vs the oracle on real data (byte-identical d1 and signals), 18 FAISS cells vs R0 (PSI, alarms, predictions identical; per-batch kernel / convert / extract / adapter costs); Spark local mode (B1d) vs B1 at 500 and 5,000 flows (byte-identical; framework overhead) (`experiments/m6_engineering_summary.py`) |

| `evidence/m6_20261129/spark_standalone_localhost.json` | B1d with topology standalone on a localhost 1+1 Spark cluster started by `scripts/spark_gang_primary.sh` / `spark_gang_member.sh`: PSI and drift events byte-identical to B1 (`experiments/spark_standalone_check.py`) |
| `evidence/m7_20261129/` | Final measurement contract on real data (B1, B4 at L2, S0 100K, proposed settings): artifact inventory, flow reconciliation, per-attempt retraining evidence, and the offline derivation dry run (`experiments/derive_metrics.py`) |

M4 smoke runs (code changed during them; superseded by the clean-commit runs above) are kept locally under
`results/bench/_superseded-20261129-m4smoke/`.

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
