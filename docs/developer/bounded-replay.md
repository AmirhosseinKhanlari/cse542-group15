# Disk-backed adaptive replay: local proof of concept

**Status: exploratory local prototype**, not the production orchestrator or distributed Spark. It replays the existing v3 development placeholder schedule from `results/update_comparison_20261120_final/replay_plan.npz`, preserving order and delayed labels. It uses the existing `GatedRetrain` and the existing scheduled policy. A frozen v3 detector is monitored passively in both arms; the step-1 schedule does not use alarms and the prototype does not recalibrate the detector after a model change. The reserved final-test captures are not selected for output or training.

## How it works

`experiments/bounded_replay.py` leaves the original in-memory runner intact. Preparation streams the hash-pinned NPZ plan member-by-member and scans `groups.replay_batches()` in batches of 2,048. A disk-backed SQLite join maps original replay row IDs into original plan positions; the program verifies capture IDs and writes 130 ordered Parquet shards of 1,000 flows. It stores features, labels, capture identity and label rank, then checks per-shard SHA-256 on replay. The saved NPZ plan was created by the existing in-memory pipeline; this prototype does **not** claim the original plan construction is out of core. The existing app reader scans the source Parquet and filters to replay captures before yielding batches; physical row-group reads may include other captures, although they are not yielded to the experiment.

The disk loop retains at most the configured label-delay queue and one batch, writes released labels and app identities to SQLite, and streams event digests to disk. At update opportunities it reads all cumulative released labels into memory to call the **unchanged** gate. That allocation grows with label volume; fit inputs, validation scores and the Random Forest are not out of core. The `scale` mode uses the same saved forest, batch size, 50 label releases per batch and detector but the `keep` policy; it repeats the 130-batch trace with namespaced row IDs and is a **synthetic throughput/memory workload**, not a new independent traffic population or an adaptive-training benchmark.

The paired benchmark runs the original `run_strategy` and the disk loop on the same plan, default scheduled gate, training group and frozen reference/threshold files. Both compute passive PSI, flag and uncertainty signals: the in-memory arm uses `psi_from_bins`, and the disk arm reduces partitioned integer histograms. Their event files contain batch rows and confusion matrices, row-ID, released-ID, prediction and probability hashes, PSI and alarms, opportunities and normalized update decisions/model version. `compare` requires a byte-identical event stream. The synthetic regression fixture additionally exercises an **accepted** model update and subsequent scoring, with the same passive monitor in each arm. Alarm-triggered policy and recalibration after acceptance are not implemented or validated by this prototype.

## Local measurements

Recorded on macOS 15.8.3 ARM64, Python 3.12, numpy 1.26.4, sklearn 1.7.2, pyarrow 23.0.1; 57 float32 flow features, 100-tree saved forest. One run per arm, disk after memory, no cache; do not interpret small time differences as a speedup. Original placeholder plan SHA-256 `94eaae926fb196bd76c608b4c36272655e3c52a0357ee9ad82ba0204ddb775ab`, sorted dataset `a104b8b5…`, forest `1a668fc2…`. The detector reference and thresholds are hash-pinned in the runner. Result directories below are local and Git-ignored.

### Preparation, measured separately

`results/bounded_prepare_20261125/profile.json`: 318,641 replay-group source rows scanned, 130,000 selected rows. Preparation took **2.57 s wall**, **267.7 MiB** process peak RSS; generated Parquet shards totaled **13,162,240 bytes**. The SQLite join occupied **45,121,536 bytes before cleanup**, plus shards; transient peak disk may be higher. The preparation scan uses bounded row batches and a 2 MiB SQLite page cache; its index and staging data grow **on disk** with the plan. This is a local measurement, not a hard memory guarantee, and excludes generation of the original in-memory plan.

### Adaptive replay equivalence and profiling

| Metric | Existing in-memory | Disk-backed |
| --- | ---: | ---: |
| Batches / flows | 130 / 130,000 | 130 / 130,000 |
| Wall including input preparation for each arm | 72.91 s | 73.88 s |
| Replay loop including gate and reporting | 68.39 s | 70.71 s |
| Sampled RF-fit time | 65.57 s | 67.34 s |
| Sampled monitoring time | 0.40 s | 0.85 s |
| Sampled inference time | 2.02 s | 1.99 s |
| Sampled label management / bookkeeping | 0.18 s | 0.26 s |
| Timed evidence checks, 8 calls | .0054 s | .0027 s |
| Timed post-fit `evaluate`, 2 calls | .0039 s | .0015 s |
| Process peak RSS | 3,242.2 MiB | 3,551.1 MiB |
| Sampled RSS while RF fit executing | 3,071.7 MiB | 2,957.4 MiB |

`evaluate` includes an evidence check, so the two exact timers overlap. Validation scoring and matrix preparation are included in the sampler's `candidate_setup_or_validation` category, not in the pure `evaluate` time. Stage time and RSS use main-thread stack sampling approximately every 10 ms: they are approximate, may misattribute work and may miss short events. Each stage RSS is **whole-process RSS observed during that stage**, not isolated allocations. Process peak is the OS high-water mark, includes model loading, preparation and training, and cannot isolate the sklearn fit. A separate replay-only process below provides a training-free measurement. Disk replay's peak was **higher**, so this pair does not demonstrate lower end-to-end peak memory. Different fit durations and allocator behavior cannot be attributed to storage without repeats.

The two 130-line event streams were byte-identical (SHA-256 `a55a284aceefa84229ccd0dde70da776d3e3c9123107099755eb51509d3a60ae`). This verifies the full recorded probabilities, hard predictions, row and label-release identities, passive drift statistics and alarms, gate outcomes and version transitions for this scheduled replay. The original monitor is separate from step-1 and does not drive updates here. No claims about a dynamically recalibrated alarm-triggered system follow.

### Training-free replay scaling

Fresh-process `keep` runs use the same staged shards, frozen forest, 1,000-flow batches and 50 labels per batch. Namespaced repeated row IDs distinguish synthetic copies, while APK identities and class mix are reused. No fits or new ML experiments occur.

| Flows | Replay seconds | Whole-process peak RSS | RSS sampled while scoring | SQLite label store |
| ---: | ---: | ---: | ---: | ---: |
| 130,000 | 2.84 | 2,387.2 MiB | 1,742.3 MiB | 1,941,504 B |
| 520,000 | 11.50 | 2,346.0 MiB | 1,755.8 MiB | 8,183,808 B |
| 1,040,000 | 22.69 | 1,997.5 MiB | 1,698.6 MiB | 16,576,512 B |

Within this limited 8× replay-only range, measured RSS did **not** grow proportionally with flow volume, while the label store grew on disk. Different process allocator and filesystem conditions make the peaks noisy; this is not a general bound and excludes adaptive update-time cumulative-label materialization. Model-loading peaks exceed replay-stage RSS. Absolute totals include the 1.2 GB model and libraries.

## PSI partition reduction

`merged_psi` uses the existing `bin_indices` with shared frozen boundaries, sums integer counts by feature/bin, then applies the existing `_smooth` and PSI once. The synthetic test checks equality to `score_window` including exact bin edges, empty bins, NaN/infinity, an entirely invalid feature, and combined alarm decisions. The 130-batch byte-identical replay verifies equality on the development windows. This is a local proof of correctness, not a Spark or distributed speedup. No detector algorithm is modified.

## Reproduce

Install the normal requirements plus `psutil` for the prototype's process-RSS sampler. Use unique paths; the saved model, dataset, original plan and v3 frozen detector artifacts must be available at the paths referenced by `configs/drift_experiment.yaml` and `experiments/bounded_replay.py`. The code refuses reserve overrides, mismatched data/model/plan/reference hashes and existing output paths.

```sh
python3 -m experiments.bounded_replay prepare --store results/bounded_store_unique --output results/bounded_prepare_unique
python3 -m experiments.bounded_replay memory --store results/bounded_store_unique --output results/bounded_memory_unique
python3 -m experiments.bounded_replay disk --store results/bounded_store_unique --output results/bounded_disk_unique
python3 -m experiments.bounded_replay compare --store results/bounded_memory_unique --output results/bounded_disk_unique
python3 -m experiments.bounded_replay scale --store results/bounded_store_unique --output results/bounded_scale4_unique --repeat 4
python3 -m unittest tests.test_bounded_replay
```

Use `--repeat 1`, `4` and `8` in separate processes for the table. Each run writes `profile.json` and, for replay, `events.jsonl`; disk modes also write a label database. Exact RF refits can differ across platforms; both paired arms must be run on the same platform. No recorded artifact is overwritten.

## Blockers before Spark/AWS

- A production replay needs a persisted, reproducible plan format and an out-of-core plan builder; stage preparation currently depends on the historical NPZ and SQLite index.
- Store and read cumulative labels in bounded chunks; the current unchanged gate materializes all released labels at update opportunities. Scikit-learn full retraining and model coexistence are still RAM-bound. Measure training in a separate process for per-fit peak attribution.
- Add alarm-triggered policy and actual post-accept detector recalibration, with model/version and delayed-label state recovery; the passive detector here cannot prove those semantics.
- Distributed PSI requires common reference/threshold hashes, deterministic batch/window IDs and bin order, integer-count combines, missing-value and empty-bin semantics, exactly-once or deduplicated rows, and reducer-level alarms after all shards arrive. Measure serialization, network/shuffle, spill, worker RSS, startup and straggler costs; the local prototype supplies no distributed timing.
- Coordinate with the existing AWS owner on publishing immutable input and output artifacts and bundling the new experiment; do not change the teammate's infrastructure or imply independent EC2 jobs are distributed execution.
