# Coding-agent handoff: AWS PSI scalability and exact flow retrieval

Copy the prompt below to the receiving coding agent. **Next priority: benchmark distributed PSI across EC2 workers.** Local retrieval is complete; reproduce only a representative retrieval subset on EC2 after the PSI baseline is established. Verify the receiving checkout and arrange transfer of the Git-ignored inputs before running. The EC2 runs described here are planned, not completed.

---

## Prompt for the receiving coding agent

You are continuing a CSE542 Big Data Systems project. Inspect `AGENTS.md`, the [project history](project-evolution.md), [scalable replay roadmap](scalable-adaptive-replay.md), [retrieval benchmark](../developer/flow-retrieval-benchmark.md), and [AWS contract](../developer/aws.md#contract). Prioritize multi-instance PSI equivalence and scalability, then single-instance retrieval reproduction and memory limits. Preserve the existing classifier, detector, retraining policies and prior results.

### Project context

The project began as an adaptive Android adware detector using CICAndMal2017, a binary Random Forest, PSI/flag/uncertainty drift monitoring, delayed labels and retraining. The team's tested retraining methods did not materially improve Selfmite detection or Benign2017 false positives at matched recall in their limited scenarios. Validation often lacked independent labeled applications. The evidence precheck nevertheless avoided four of six candidate fits while preserving all recorded decisions and predictions in one local replay. Dataset collection dates, recording sessions and reboot states are serious confounders; flow labels are inherited from captures.

The focus shifted toward distributed network-traffic processing, resource-bounded replay, and **memory-efficient exact retrieval of historical flows**. A conventional inverted index stores one list of matching reference-row positions per `(feature, PSI bin)` token. A Mantis-inspired color-class variant stores each *identical* posting list once, maps tokens to it, and weights a class visit by the number of matching query tokens. It is an optimization of exact similarity search, **not** PSI and not the full biological Mantis framework.

Prior capture-level family novelty A/B/C/E macro AUROCs were `.5075/.4989/.5237/.5288`; the tested flow-level feature-overlap novelty signal also produced high benign-control alarms and inconsistent Selfmite response. We accept those negative results. **Do not reintegrate the novelty signal into the retraining pipeline or search for better classifier accuracy.** The retrieval benchmark is a separate systems question: does a color-class layout save space or query work while reproducing the exact brute-force similarity score?

### Repository state and evidence to verify

Verify that your checkout contains `6d5cec2` (retrieval implementation) and `9c9239e` (completed Mac results). Other useful commits: `49eb034` (color-class feasibility), `1dc5064` (negative flow-overlap study), `29dab8f` (bounded replay and local PSI reduction), and `abd9958` (parallel-replay correctness progress). Run `git status --short --branch`, inspect `git log`, and check shared history before editing. Obtain this handoff commit from the sender if it is not on the remote yet.

The implementation is in `pipeline/flow_retrieval.py`:

1. **Vectorized brute force:** packed nibble comparisons for complete, narrow-bin references and a general fallback for missing/wider bins.
2. **Conventional inverted index:** compact uint32 row-position postings and offsets.
3. **Mantis-inspired color classes:** exact posting-list byte equality, unique postings, token-to-color mapping and weighted accumulation. Missing-reference postings preserve the common-valid-feature denominator.

All three return the **maximum matching-bin fraction among jointly valid features**; return `NaN` when no reference shares a valid dimension. `tests/test_flow_retrieval.py` checks missing features, unseen bins, ties, repeated reference rows, color multiplicities and packed-block boundaries. The benchmark is `experiments/benchmark_flow_retrieval.py`; workload reconstruction is in `experiments/color_class_feasibility.py`, with reference roles and historical input settings from `splits/feature_overlap_feasibility.json` and `configs/feature_overlap_feasibility.json`.

**Established correctness:** the sender's run checked exact equality across all three implementations on 16,000 archived query appearances at reference sizes **250, 500, 1,000, 4,000, 16,000 and 30,000**. At 1,000 rows it also compared with the original brute-force novelty oracle. Query appearances are sampled with replacement; they are not 16,000 independent apps. At 30,000 references, the frozen workload contains 29,992 distinct source row IDs because the original 1,000-row reference was drawn with replacement.

**Completed Mac benchmark: 54 of 54 trials.** Host: MacBook Air (Mac14,2), Apple M2 (ARM64), 8 physical/logical CPU cores (4 performance + 4 efficiency), 16 GiB unified memory, macOS 15.8.3 (24H241). Python 3.12.0, NumPy 1.26.4 and psutil 7.2.2; numeric-library thread limits of one, no CPU affinity. The original run produced 46 trials, and the remaining eight ran on the same Mac under the same code, workload and thread limits.

The table gives medians of each trial's reported metrics (three trials per size/method). **Brute** is packed brute force; **Color** is the Mantis-inspired layout. Resident bytes are owned layout arrays; file bytes are the actual uncompressed `.npz` artifacts. Latencies are in ms (`p50 / p95`); process RSS is in MiB (`after build / OS peak`). Throughput comes from warmed 200-query calls. See the [benchmark report](../developer/flow-retrieval-benchmark.md#completed-mac-measurements) for timing boundaries and posting work counts.

| Reference rows | Method | Build ms | Resident bytes | File bytes | Queries/s | Single-row latency | 200-row latency | Process RSS |
| ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| 250 | Brute | .245 | 8,228 | 8,746 | 114,221 | .107 / .113 | 1.73 / 1.85 | 40.9 / 43.7 |
| 250 | Inverted | 1.440 | 58,504 | 59,548 | 3,524 | .287 / .304 | 55.93 / 57.46 | 39.7 / 43.2 |
| 250 | Color | 1.550 | 47,016 | 48,320 | 4,480 | .233 / .265 | 44.46 / 45.17 | 40.2 / 43.0 |
| 500 | Brute | .409 | 16,228 | 16,746 | 71,112 | .111 / .116 | 2.69 / 3.08 | 40.7 / 44.9 |
| 500 | Inverted | 1.650 | 115,504 | 116,548 | 3,217 | .313 / .340 | 61.07 / 62.28 | 39.8 / 42.8 |
| 500 | Color | 1.789 | 93,844 | 95,148 | 4,068 | .251 / .281 | 48.97 / 50.19 | 40.5 / 43.0 |
| 1,000 | Brute | .644 | 32,228 | 32,746 | 41,844 | .116 / .124 | 4.77 / 4.94 | 41.1 / 45.7 |
| 1,000 | Inverted | 2.242 | 229,504 | 230,548 | 2,751 | .373 / .406 | 72.54 / 73.44 | 40.7 / 43.1 |
| 1,000 | Color | 2.418 | 184,904 | 186,208 | 3,393 | .293 / .318 | 57.42 / 58.39 | 40.3 / 42.4 |
| 4,000 | Brute | 2.139 | 128,228 | 128,746 | 10,226 | .241 / .258 | 19.56 / 20.31 | 46.6 / 56.1 |
| 4,000 | Inverted | 5.462 | 913,504 | 914,548 | 1,462 | .686 / .781 | 134.19 / 138.81 | 41.9 / 45.3 |
| 4,000 | Color | 6.165 | 751,280 | 752,584 | 1,888 | .531 / .573 | 105.15 / 107.05 | 42.5 / 46.0 |
| 16,000 | Brute | 8.679 | 512,228 | 512,746 | 2,499 | .887 / .929 | 79.18 / 84.91 | 69.4 / 83.6 |
| 16,000 | Inverted | 17.821 | 3,649,504 | 3,650,548 | 489 | 2.062 / 2.453 | 405.62 / 424.34 | 51.5 / 57.5 |
| 16,000 | Color | 19.991 | 2,991,048 | 2,992,352 | 627 | 1.568 / 2.041 | 310.53 / 333.57 | 51.4 / 55.2 |
| 30,000 | Brute | 16.709 | 960,228 | 960,746 | 1,331 | 1.648 / 1.958 | 146.79 / 159.70 | 94.2 / 113.5 |
| 30,000 | Inverted | 31.766 | 6,841,504 | 6,842,548 | 275 | 3.628 / 4.381 | 725.45 / 739.80 | 58.4 / 67.7 |
| 30,000 | Color | 36.009 | 5,603,972 | 5,605,276 | 365 | 2.677 / 3.132 | 543.63 / 572.20 | 59.9 / 69.0 |

At 30,000 rows, color classes cut indexed artifact storage by **18.1%** and improved median query **throughput by 32.6%** relative to conventional inverted indexing. They did not lower whole-process peak RSS relative to inverted at that size. Packed brute force was fastest and had the smallest saved layout at every tested size, with higher process peak memory. These are local retrieval measurements, not PSI speedups or detection gains; do not pool Mac timings with EC2 timings.

**PSI status:** the local count-reduction proof of concept matched the sequential detector, and direct vs one spawned worker matched the training-free trace on all 130,000 development flows. Two local real-model workers were blocked by memory admission. Since the original handoff, the teammate has implemented a [multi-instance Spark PSI benchmark](../developer/aws-spark.md): the synthetic full EC2 suite is reported complete, and the development-workload suite is implemented but its EC2 run was blocked on these transferred inputs. Active adaptive coordination and recalibration stay on the [parallel-replay checklist](local-parallel-replay.md#checklist).

### 1. Primary deliverable: distributed PSI across EC2 workers

**Scope:** benchmark fixed-bin, PSI-only monitoring first, without loading the forest or running inference, combined alarms, label release or retraining. Use one coordinator and 1, 2, then 4 **EC2 worker instances** on the same approved OS/architecture and instance type, plus a direct sequential reference on the same EC2 instance type. A worker is a host for this comparison; report worker processes and threads per host separately. Two unrelated EC2 jobs or a local process pool are not this experiment. The AWS-owning teammate provisions and tears down resources, sets the budget, and approves the transport and data transfer.

**Inputs:** obtain either the existing `results/parallel_store_20261125/` feature shards with their manifest and guard sidecars, or the staged `results/bounded_store_20261125/` from which to regenerate them. Use the original 130 development windows × 1,000 flows × 57 features, with stable window IDs, row IDs, and eight ordered row groups per window. Validate source manifests and the staged capture allowlist before publishing worker inputs. Workers need only `id` and `x`; keep labels/capture identities out of their tasks. For PSI-only results use the **PSI component** (`psi_alarm`) of the frozen reference trace, not the combined `alarm` flag. Keep the [development reserve constraint](scalable-adaptive-replay.md#reuse-and-missing-functionality): use physically development-only staged inputs, never scan the shared raw dataset to replace missing artifacts.

**Direct-transfer bundle prepared:** `cse542_development_artifacts_20261125.tar.gz`, SHA-256 `b604abe56a8177653b4122605f9dfedf5f1d7b34480bfc159120fd301705b596` (10,739,151 bytes). Request the file directly from the sender. It contains the requested `results/parallel_store_20261125/`, `results/bounded_memory_profile_20261125/events.jsonl` and `results/flow_retrieval_workload_extended_20261125/`, plus the two frozen PSI reference/threshold files in their repository-relative locations. It includes `ARTIFACT_MANIFEST.json` with every payload file's bytes and SHA-256 and `ARTIFACT_README.txt` with extraction instructions. Every sidecar's captures were checked against the v3 replay whitelist and reserve guard; no model, credentials, raw ZIP, or reserved capture was included. The bundle is Git-ignored and is **not** in the shared repository.

Before extraction, confirm the archive SHA-256. From a fresh checkout's root, set `ARCHIVE` to the received file's absolute path, then extract without replacing existing files:

```sh
tar -xkzf "$ARCHIVE"
python -c 'import hashlib,json,pathlib
for entry in json.load(open("ARTIFACT_MANIFEST.json"))["files"]:
    path=pathlib.Path(entry["path"])
    assert path.stat().st_size==entry["bytes"] and hashlib.sha256(path.read_bytes()).hexdigest()==entry["sha256"], path
    print(path,"OK")'
```

The archive contains only `results/` payload files and those two root-level instructions; review existing destinations before extracting. `tar -k` refuses replacement but may partially extract before reporting a collision. A different valid copy of an artifact should be checked before selecting a destination; do not overwrite it silently.

| Git-ignored PSI artifact | Expected SHA-256 |
| --- | --- |
| `results/parallel_store_20261125/manifest.json` | `8a428b95c3dbae5399becd0798e9d1f27351881953b354e2c0a15986f1537dc7` |
| `results/mixed_replay_20261120_v3_clean/reference.json` | `374ccca5ddbd94a9e08cc6133d68745fc279eb38d06ea038f3e8bad6d1452cf6` |
| `results/mixed_replay_20261120_v3_clean/thresholds.json` | `06a11c31664b27d86ed34dd6c08d53efb40ea10d3dfaf26e32792371cabb6076` |
| `results/bounded_memory_profile_20261125/events.jsonl` (saved development PSI/alarm comparison) | `a55a284aceefa84229ccd0dde70da776d3e3c9123107099755eb51509d3a60ae` |

**Implementation and equivalence gates:** the teammate's latest `spark/psi_dev.py` now provides a development-workload PSI harness; consult the [current AWS Spark guide](../developer/aws-spark.md) and its tests rather than assuming a new harness is required. Verify its input hashes, actual worker layout, sequential oracle and parity on the transferred artifacts before interpreting any new timing. Preserve the existing `bin_indices`, `_smooth`, `psi` and PSI threshold rule. Workers return **integer counts** per feature/bin and valid-row totals per feature; sum before smoothing and scoring. Preserve edge ties in the lower-index bin (`searchsorted(..., side="left")`), invalid-feature handling, empty-bin smoothing and NaN for all-invalid columns. Never average worker PSI values. Require exact counts, valid totals, NaN masks and PSI alarm flags at every worker count. Compare PSI values exactly on a pinned runtime where possible; document any predeclared platform tolerance and reject changed alarms. Test uneven/empty shards, ties, missing/nonfinite values and duplicate or late results. Emit a first-differing-window report on mismatch.

**EC2 matrix:** on the fixed development workload measure direct sequential, one remote worker (transport baseline), and two remote workers; do four only if the pair is correct and budget/headroom permit. Keep inputs, logical windows, partition scheme, worker resources and in-flight window limit fixed for strong scaling. Run at least three repetitions per measured arm. Report speedup against both sequential and one-remote-worker baselines, `speedup / worker_count` for the latter, and the coordinator's resources and cost. Measure cold end-to-end and warm pre-staged processing separately. The original workload may be too small to benefit from network execution; report the overhead or crossover rather than assuming a win. See [reporting requirements](#reporting-and-acceptance).

### EC2 environment, setup and command boundaries

After approval, use the team's Ubuntu 24.04/Python 3.12 EC2 environment with a pinned code bundle or checkout and matching dependency versions on coordinator, sequential baseline and workers. Keep EC2 instance family/vCPU/RAM, architecture, AMI, region/AZ, storage and thread limits fixed within comparisons. Use the team's private S3 manifests and instance roles for scoped artifact reads/result writes; do not include credentials in inputs, logs or Git. Have the AWS owner choose the transport, budget, expiry and shutdown settings. Keep the **4 GiB host reserve** and size hosts for effective available memory, not just advertised RAM; for the existing retrieval runner the minimum is **4.50 GiB available**.

These repo-root commands work on an already provisioned host. The pinned file covers the existing local/staging/PSI helpers; pin any new transport dependency in the eventual distributed runner's environment.

```sh
python3.12 -m venv "$HOME/.venvs/cse542-retrieval"
source "$HOME/.venvs/cse542-retrieval/bin/activate"
uv sync --frozen      # historical runs: configs/archive/environments/requirements-flow-retrieval.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
python drift_detection/test_drift_psi.py
python -m unittest tests.test_bounded_replay tests.test_parallel_replay
python -m unittest tests.test_flow_retrieval tests.test_color_class_feasibility tests.test_feature_overlap_feasibility
```

Obtain the owner-approved versioned artifacts with `aws s3 sync "$APPROVED_S3_INPUT_URI/" "$STAGING_DIR/"` (AWS CLI v2, variables set by the owner), then verify from that directory with `sha256sum -c SHA256SUMS` on Ubuntu. Place checked artifacts at the repository-relative paths below. If only the original bounded shards are available, the **existing** prep command is:

```sh
python -m experiments.parallel_replay_store \
  --source results/bounded_store_20261125 --output results/parallel_store_ec2_unique
```

For regenerated shards, record the new manifest hash and check semantic equality (ordered row IDs, bin schema and source membership); do not expect timing metadata or Parquet serialization to be byte-identical across hosts. The teammate's `scripts/aws_psi_dev_bench.sh` and `spark/psi_dev.py` implement the development suite; use the [AWS Spark guide](../developer/aws-spark.md#distributed-psi-on-the-development-workload-handoff-section-1) and coordinate provisioning with the AWS owner. The older `scripts/aws_run.sh` expects its stock data/model inputs; do not point it at a PSI-only or retrieval bundle and assume it will run. The Mac retrieval run used Python 3.12.0, NumPy 1.26.4, PyArrow 23.0.1 and psutil 7.2.2; the pinned requirements and output environment logs let you account for platform differences.

### 2. Secondary deliverable: representative retrieval subset on one EC2 instance

After the PSI baseline, do a single-host EC2 comparison at **1,000 and 30,000 reference rows**, all three methods, with three repeats and the same archived queries. The purpose is to reproduce the ranking and space/time trade-off on EC2, not repeat the completed local matrix. Use one pinned environment and rotate arm order. Require exact score equality before timing. Do not start a separate distributed retrieval service for this step.

#### Preferred input: compact Git-ignored workload

Ask the sender to transfer `results/flow_retrieval_workload_extended_20261125/` (about 5 MiB) through an approved channel. This contains binned development data in `workload.npz`, its `workload.json`, and the sender's `verified.json`. These are ignored by Git and are **not** supplied by the commit. Check the two hashes:

| File | SHA-256 |
| --- | --- |
| `workload.npz` | `2f85c844d26aded451ca139aa51d6386b63e4114f04bb9e19012cf19d7b7b0fc` |
| `verified.json` | `b028b41cac74757b758209392d71f3ff3886b532678e6aab224b8afe10f7c426` |

Reverify on the receiving machine in a fresh directory—`verify` refuses an existing certificate:

```sh
SRC=results/flow_retrieval_workload_extended_20261125
python -c 'import hashlib,sys; print(*[(p,hashlib.sha256(open(p,"rb").read()).hexdigest()) for p in sys.argv[1:]],sep="\n")' "$SRC/workload.npz" "$SRC/verified.json"
mkdir results/flow_retrieval_handoff_workload
cp "$SRC/workload.npz" "$SRC/workload.json" results/flow_retrieval_handoff_workload/
python -m experiments.benchmark_flow_retrieval verify results/flow_retrieval_handoff_workload
```

Check the printed hashes against the table. `verify` checks all six sizes and the original 1,000-row novelty oracle. Compare the receiving `verified.json` workload and per-size score digests with the archive before timing. Use the existing `trial` command for the subset; `benchmark` would run the full matrix. Each `trial` is a fresh process and does not write an aggregate. Use a new output directory for every series; do not overwrite an existing trial's NPZ.

```sh
WORKLOAD=results/flow_retrieval_handoff_workload
OUT=results/flow_retrieval_ec2_subset_unique
mkdir "$OUT" && (
  set -e
  for n in 1000 30000; do
    for repeat in 0 1 2; do
      case "$repeat" in
        0) set -- brute inverted color ;;
        1) set -- inverted color brute ;;
        2) set -- color brute inverted ;;
      esac
      for method in "$@"; do
        python -m experiments.benchmark_flow_retrieval trial \
          "$WORKLOAD" "$OUT" "$n" "$method" "$repeat"
      done
    done
  done
)
```

Validate all 18 JSON/NPZ pairs against the certificate and aggregate those trials into a machine-readable summary. Record build and query timings separately from artifact load/transfer; the existing `trial` times build and warmed queries, not a cold index-load service.

#### Alternative: regenerate the ignored workload

If the compact workload is unavailable, obtain these development-only artifacts at exactly these repository-relative paths:

- `results/bounded_store_20261125/manifest.json` and all 130 numbered Parquet shards. These are already-staged **v3 development replay** data. Their manifest and per-shard hashes are checked. Do not recreate them by scanning the shared raw dataset for this handoff: the old reader can physically scan row groups containing reserved captures before filtering.
- `results/mixed_replay_20261120_v3_clean/reference.json` (training-only PSI edges), SHA-256 `374ccca5ddbd94a9e08cc6133d68745fc279eb38d06ea038f3e8bad6d1452cf6`.
- `results/feature_overlap_feasibility_20261125/windows.json` (80 archived row-ID-hashed query windows), SHA-256 `f952dc1b7b8845e512c37f909ab7cd255a008119595fa57cc0765de09c2737a9`.

The feature-overlap config, v3 app-group manifest and frozen package roles are tracked. Generate and verify new paths:

```sh
python -m experiments.benchmark_flow_retrieval prepare results/flow_retrieval_regenerated
python -m experiments.benchmark_flow_retrieval verify results/flow_retrieval_regenerated
```

Set `WORKLOAD` to the regenerated directory when running the subset. Preparation checks reference bins, staged shard hashes and archived query-row order. No saved RF, prediction archive, raw ZIP or final-test data is required. If an input is missing or its digest fails, obtain the correct artifact from the sender or report the blocker; do not change expected hashes to make the run pass.

### 3. Larger reference sizes and fixed-memory budgets

- **Real references:** after the representative EC2 subset, extend beyond 30,000 only from approved, physically isolated development **reference-role** rows. Freeze sampling, seed, bin schema, reference sizes and query IDs before timing. Keep queries fixed to isolate reference growth. The current runner's list of accepted sizes and workload builder are fixed; extend and test these explicitly instead of pretending the current CLI accepts larger cases. Respect uint32 row/offset limits; report a blocked real-data extension if the input is unavailable.
- **Fixed-memory test:** predeclare a common effective process/job cap. On Linux use an owner-approved cgroup v2 scope or equivalent enforced limit, verify the effective limit and swap policy, and report enforcement separately from the host admission check. Keep the scope, workload and block-size policy fixed across layouts; count build, resident state, query scratch and concurrency under the same budget. Compare the largest **verified** workload that completes under the cap and query throughput at common feasible sizes. Log OOM/cap refusals as outcomes; do not silently permit swap, lower the reserve, or change scoring to make a method fit.
- **Synthetic scaling, only if needed for a useful load:** reproduce the same binned development reference with unique reference positions per copy and unchanged archived queries. For PSI scaling, repeat whole logical windows with unique `(replica, window, row)` identities and unchanged values and boundaries; do not merge replicated windows under one key. E.g., use 1×, 4× and 8× windows and compare worker counts **at each fixed volume**. Document replica factors, hashes, bin coverage and storage. These are systems loads: replication preserves correlation and may preserve repeated posting lists; it is not new traffic, independent captures or detection evidence. Verify exact outputs before each timed scale point.

### Reporting and acceptance

| Suite | Required measurements |
| --- | --- |
| Distributed PSI | End-to-end wall time, rows/s and windows/s, p50/p95 window completion latency, cold startup and staged processing, S3 I/O and transfer, worker bin/count time, reduce/smooth/alarm time, serialization, coordination wait and stragglers. Report actual network/shuffle bytes when instrumented, with serialized payload bytes labeled separately. Record per-worker and coordinator peak RSS, concurrent aggregate memory where observable, spill, retries, correctness and cost per run or million flows. |
| EC2 retrieval | Build time, actual serialized size, resident layout bytes, whole-process peak/sampled RSS, single-query and 200-query p50/p95 latency, queries/s, posting traversals and entries, warm/cold conditions, and build-cost amortization. Keep layout bytes, peak RSS and enforced cgroup usage distinct. Separate load, warmup, build and output overhead; include cap failures and any crossover or lack of one. |

Save raw per-trial JSON, manifests and a `summary.json` (or CSV plus JSON metadata) keyed by suite, host/worker count, workload and repeat. Supply parity results and first mismatches, actual commands, Git commit/dirty state, pinned versions, input/config/reference/threshold/model-free score hashes as applicable, instance/region/AZ/AMI, CPU/RAM/storage, thread limits, run order and startup/transfer inclusion. Report medians and ranges with sample counts. Synthetic rows and cost assumptions must be flagged. A tiny workload, warm caches, shared network or storage and sampled-memory double counting can dominate results; list these limits and avoid generalizing to distributed inference or adaptive retraining.

Return a concise table for each suite with correctness, measured gains or regressions, trial counts and artifact paths. Update the [roadmap](scalable-adaptive-replay.md#prioritized-implementation-roadmap) and relevant checklist with completed, blocked and optional work. Append dated EC2 results alongside the Mac table. Commit source, tests and documentation without datasets, credentials or generated artifacts; include the commit hash, branch, blockers and reproduction commands in the report.

### Optional extensions—only after the PSI baseline and EC2 retrieval subset

- **Distributed Mantis-inspired retrieval:** only if the single-host results show a reason to shard. Compare the same reference partitions under all applicable methods, with exact per-query max across valid shard scores (`NaN` only when no shard has a valid score). Distinguish deduplication within shards from a global index. Include index distribution, query fan-out, result merge, network traffic and warm/cold costs. This is optional; don't trade away PSI scalability to pursue it.
- Resume the separate local parallel adaptive-replay checklist only if assigned. The current retrieval study does not prove distributed inference or adaptive policy equivalence.

### Separate optional local work: MST compression

The local benchmark owner is investigating MST-based delta compression separately on the Mac while the receiving teammate works on AWS scalability. It is outside the receiving agent's scope and the AWS benchmark does not depend on it.

### Non-negotiable constraints

- Do not alter the current RF classifier, PSI detector, retraining-policy semantics or previous negative experiment results.
- Do not deploy feature-overlap novelty or claim it improves classification or retraining.
- Do not repeat the completed Mac timing matrix, read reserved final-test records, set `CSE542_ALLOW_FINAL_TEST`, force-push, overwrite generated outputs, or weaken memory safeguards. The AWS owner must approve provisioning and paid runs; the documentation handoff does not authorize launching them.
- Do not claim a speedup, scalability, memory saving or AWS result that your measurements do not establish. Include startup and construction costs and distinguish artifact bytes, resident layout arrays and whole-process RSS.
- Local multiprocessing or a faster teammate machine is not evidence of multi-machine network scalability. Negative or inconclusive performance is a valid outcome.
