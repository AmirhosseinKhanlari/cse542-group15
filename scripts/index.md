# Scripts

Shortcuts for rerunning demos, experiments and checks:

- Run them from anywhere; each changes to the repository root first.
- Each script is a thin wrapper around a documented command, so the guides in [`docs/`](../docs/index.md) stay the reference for what the experiments do.
- Results go to a **new dated folder** under `results/` (Git-ignored), so nothing is overwritten. Set `OUTPUT=results/my_name` to choose the folder.
- Extra options are passed on to the experiment, e.g. `scripts/step1.sh generous --cache off`.

Replay experiments use the local `data-cleaning/output/flows_sorted.parquet` and
`results/app_disjoint.joblib`. The native distributed retrieval scripts instead
use the approved staged retrieval inputs; they do not need raw flows or an RF model.

## Checks

| Script | What it does | Time |
| --- | --- | --- |
| `test.sh` | The fast suite before every commit: all unit tests (including the replay regression fixture), then the teammate's detector tests. No real data needed. | ~30 s |
| `test_integration.sh` | Real-data integration test: on a small slice, cached and uncached runs must match exactly, a warm run must load and fit nothing, and the final-test guard must hold. | ~1 min |
| `update_expected.sh` | After an **intended** behavior change: regenerate the regression fixture's expected outputs and show the diff to review. | seconds |
| `check_data.sh` | Check the v3 app groups and that the local dataset is the file they were built from. | seconds |
| `rust_parity.sh [WORKLOAD_ROOT [SIZES...]]` | Export Python fixtures and check that the Rust port (`rust/flow_index`) reproduces them byte for byte; exit status 1 on a difference ([guide](../docs/developer/rust-port.md)). Needs `cargo`; no real data needed without a workload. | ~4 min, ~8 min with a workload |
| `rust_knn_parity.sh [WORKLOAD_ROOT [SIZES...]]` | Check the Rust kNN and bitmap ports against the Python reference (commit `09d1243`, taken read-only with `git archive`) byte for byte ([guide](../docs/developer/rust-knn-bitmap.md)). Needs `cargo`. | ~2 min, ~6 min with a workload |
| `rust_native_bench.sh WORKLOAD_ROOT [options]` | Stage certified inputs and oracles, then run the native retrieval, kNN and communication benchmark in fresh verified worker processes ([guide](../docs/developer/rust-knn-bitmap.md#benchmark)). Needs `cargo`. | ~10 min |

## Demos and experiments

| Script | What it does | Time |
| --- | --- | --- |
| `demo_synthetic.sh` | The synthetic end-to-end demo with mock components. | seconds |
| `detector_baseline.sh` | The frozen v3 drift-detector baseline: false-alarm check and Selfmite and benign-shift checks ([mixed-batch replay](../docs/developer/mixed-replay.md)). | ~1 min |
| `step1.sh [placeholder\|generous]` | Update-strategy comparison: keep, incremental, full retrain and threshold only, with scheduled updates ([guide](../docs/developer/update-comparison.md)). | 3 or 11 min the first time, seconds after |
| `step2.sh` | Scheduled versus alarm-triggered updates, with the drift detector ([guide](../docs/developer/alarm-policy.md)). | ~7.5 min the first time, ~1 min after |
| `checkpoint.sh [placeholder\|generous]` | Did continuing to update help, compared with the model before the first shifted-label update? | 1-2 min after `step1.sh` |
| `all_update_experiments.sh` | All of the above update experiments into one dated folder, in the order that reuses the most from the cache. | ~30 min the first time, minutes after |
| `cost_benchmark.sh [placeholder\|generous]` | Step 1 with the cache **off**, then training seconds per update for each strategy, for estimating retraining cost (e.g. on AWS). | 3 or 11 min |
| `stage0.sh` | E2 Stage 0: rerun step 1, step 2 and generous step 1 from an empty cache, stop unless each matches the recorded `_final` run exactly, check the cache, then compare frozen vs retrained at matched benign FPR ([guide](../docs/developer/retraining-stage0.md)). Needs `ACCEPT_E1_EXPOSURE=1` or a committed `E1_PREREG`. | ~25 min |
| `feature_sets.sh` | Nine published flow features against the 57-feature forest, both tuned to a 10% validation false-positive budget, on the Step 1 replay plan ([guide](../docs/developer/feature-set-comparison.md)). Needs the Step 1 run `results/update_comparison_20261120_final/`. Not cached: every run refits. | a few minutes, every run |

The first-run times assume an empty cache on a 24-core machine. Later runs reuse every fit and prediction whose inputs and code are unchanged, with identical results ([caching](../docs/developer/caching.md)).

## Looking at results

| Script | What it does |
| --- | --- |
| `report.sh results/<run>` | Reprint a run's report from its `summary.json` without rerunning anything. |
| `compare.sh results/<A> results/<B>` | Same results? Ignores timings, cache use and provenance; exits with status 1 on a difference. |
| `cache.sh [info\|clear]` | Size of the experiment cache, or delete it. Deleting is always safe. |

## AWS

Run any experiment job above on EC2 from frozen inputs in S3; see the [AWS pipeline](../docs/developer/aws.md).

| Script | What it does |
| --- | --- |
| `aws_publish.sh code` / `aws_publish.sh inputs vN PATH...` | Publish the current branch as a bundle, or freeze input files under `inputs/vN` with a `SHA256SUMS` manifest (needs the AWS CLI). |
| `aws_run.sh JOB [options]` | On an instance: fetch and verify the inputs, run `check_data.sh` and `test.sh`, run the job (`smoke`, `all`, or any wrapper above that writes to `$OUTPUT`), upload the run folder to S3. |
| `aws_user_data.sh` | EC2 user data for an unattended run that terminates the instance when done. |
| `aws_cost.py RUN_DIR --price-per-hour P` | Cost per strategy and policy from step-1 and step-2 summaries. |
| `aws_spark_cluster.sh up N` / `status` / `down CLUSTER` | From CloudShell: start a Spark cluster of 1 master + N workers (optionally running the benchmark unattended), list it, or terminate it ([guide](../docs/developer/aws-spark.md)). |
| `aws_spark_node.sh` | User-data template for the Spark nodes, filled in by `aws_spark_cluster.sh`. |
| `aws_spark_bench.sh [--workers 1,2,4] [--scales 1,10] ...` | On the Spark master: prepare the partitioned PSI data in S3 if missing, run the distributed PSI benchmark per worker count and scale, upload results and `summary.md`. |
| `aws_psi_dev_bench.sh [--workers 1,2,4] [--replicas 1,4,8] [--schemes 1x1,16x8]` | On the Spark master (`aws_spark_cluster.sh up 4 --script aws_psi_dev_bench.sh`): the handoff's PSI-first suite on the 130 development windows: input validation, sequential reference, 1/2/4 worker hosts, exact parity and trace checks; uploads results ([guide](../docs/developer/aws-spark.md#distributed-psi-on-the-development-workload-handoff-section-1)). |
| `aws_retrieval_bench.sh [--subset-only] [--budgets 256,512,...]` | On one instance (`aws_spark_cluster.sh up 0 --script aws_retrieval_bench.sh`): the handoff's 18-trial retrieval subset (1,000 and 30,000 rows), then cgroup memory budgets on verified synthetic copies; uploads results ([guide](../docs/developer/aws-retrieval.md)). |
| `aws_rust_bench.sh [--hosts 4] [--populations ...] [--strong ...] [--weak ...]` | On the master of a native cluster (`aws_spark_cluster.sh up 4 --script aws_rust_bench.sh`): build, test, download and audit inputs, single-host native reproduction and growing reference, then coordinator + 1/2/4 worker hosts (strong/weak scaling, batch-1 latency), every output checked against the oracle; uploads results and `summary.md` ([guide](../docs/developer/aws-rust.md)). |
| `aws_rust_remote_worker.sh STAGE ID ARM IP:PORT EPOCH` | On a worker host, over SSH from `aws_rust_bench.sh`: one epoch of `aws_rust_distributed_worker.sh` plus its memory high-water mark. |
| `proc_hwm.py --name EXE --out FILE` | Record the kernel VmHWM of every process with that executable name (Linux), polled outside the measured process. |
| `rust_aws_summary.py RUN_DIR` | Markdown tables (backends, growing reference, strong/weak scaling, communication, latency, memory, cost) for one `aws_rust_bench.sh` run. |
| `retrieval_summary.py RUN_DIR` | Markdown tables of a retrieval run (original matrix, scaling, budgets, cost). |

Experiment wrappers must keep writing to `$OUTPUT` and stay executable; `tests/test_aws_contract.py` checks this.

## Typical uses

```sh
scripts/test.sh                                              # before committing
scripts/step1.sh                                             # rerun step 1 after a change
scripts/compare.sh results/update_comparison_20261120_final results/update_comparison_placeholder_<date>
scripts/cost_benchmark.sh                                    # on a new machine, e.g. an EC2 instance
```

When you add a script, keep it a thin wrapper, give it a header comment (what, usage, time), and add it to this table.
### Native distributed retrieval

- `benchmark_rust_distributed.sh prepare|audit|bench|summary|verify`:
  physical staging and source alignment audit, loopback or private TCP trials,
  independent oracle checks and CSV.
- `aws_rust_distributed_worker.sh`: one supervised Linux worker on a private port.
- `upload_rust_artifacts.py package|publish`: versioned S3 input/result bundles,
  inventory, dry run, conditional writes and SHA-256 readback.

See the [native handoff](../docs/developer/rust-distributed.md).
