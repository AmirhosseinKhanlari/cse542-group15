# Exact flow retrieval: benchmark and handoff

**Status:** all six reference sizes passed exact-score verification, and **all 54 local trials are complete**. The original Mac run stopped after 46 trials; the eight remaining 30,000-row trials were completed on the same Mac and with the same retrieval code, workload and single-thread limits. The per-trial files are split across the original and recovery directories. This is an interrupted/resumed series, not an uninterrupted timing pass. The next priority is [distributed PSI on EC2](../plans/flow-retrieval-agent-handoff.md#1-primary-deliverable-distributed-psi-across-ec2-workers), followed by a representative retrieval subset on one EC2 host. Do not combine timings from different hosts.

## Reproduce on another machine

From the repo root, with Python 3.12 (recorded run: **3.12.0**, Apple M2 ARM64, macOS) and Git:

```sh
python3.12 -m venv "$HOME/.venvs/cse542-retrieval"
source "$HOME/.venvs/cse542-retrieval/bin/activate"
uv sync --frozen      # core pins; the original timed runs used configs/archive/environments/requirements-flow-retrieval.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
python -m unittest tests.test_flow_retrieval tests.test_color_class_feasibility tests.test_feature_overlap_feasibility
```

The lock file records the benchmark and staging dependencies; sklearn and joblib are imported by staging helpers and used by other repo tools, but this benchmark neither deserializes nor fits a Random Forest. The runner also sets the five thread limits in each timed child. It needs **at least 4.50 GiB available** at admission (4 GiB host reserve plus 512 MiB process budget). Use local storage and leave background workload and power settings stable. No CPU affinity is imposed.

### Git-ignored input transfer

**Fast path:** transfer the entire `results/flow_retrieval_workload_extended_20261125/` directory (about 5 MiB). It includes `workload.npz` (discretized bins only), `workload.json` (input digest and preparation measurements), and `verified.json` (score digests and indexed work counts). Verify the transferred hashes before using the saved certificate. For a fresh receiving-host correctness check, regenerate a certificate in a copy that contains only the first two files:

```sh
SRC=results/flow_retrieval_workload_extended_20261125
python -c 'import hashlib, sys; print(*[(p, hashlib.sha256(open(p, "rb").read()).hexdigest()) for p in sys.argv[1:]], sep="\n")' "$SRC/workload.npz" "$SRC/verified.json"
mkdir results/flow_retrieval_handoff_workload
cp "$SRC/workload.npz" "$SRC/workload.json" results/flow_retrieval_handoff_workload/
python -m experiments.benchmark_flow_retrieval verify results/flow_retrieval_handoff_workload
python -m experiments.benchmark_flow_retrieval benchmark results/flow_retrieval_handoff_workload results/flow_retrieval_benchmark_handoff
```

| Transferred file | Expected SHA-256 |
| --- | --- |
| `workload.npz` | `2f85c844d26aded451ca139aa51d6386b63e4114f04bb9e19012cf19d7b7b0fc` |
| `verified.json` | `b028b41cac74757b758209392d71f3ff3886b532678e6aab224b8afe10f7c426` |

**Regeneration path:** if the compact workload is unavailable, obtain these existing inputs at their repository-relative paths:

- `results/bounded_store_20261125/manifest.json` and all 130 numbered `.parquet` shards of the v3 development replay, staged under v1 cleaning. Each shard is checked against the manifest and the development/holdout guard. Transfer the already staged development artifact rather than scanning the shared raw Parquet.
- `results/mixed_replay_20261120_v3_clean/reference.json`, the original training-only PSI edges (SHA-256 `374ccca5ddbd94a9e08cc6133d68745fc279eb38d06ea038f3e8bad6d1452cf6`).
- `results/feature_overlap_feasibility_20261125/windows.json`, the 80 archived window records with ordered query-ID hashes (SHA-256 `f952dc1b7b8845e512c37f909ab7cd255a008119595fa57cc0765de09c2737a9`).

The feature-overlap config, app-group manifest and population split come from Git. Run `python -m experiments.benchmark_flow_retrieval prepare results/flow_retrieval_regenerated`, then `verify` on that directory, then `benchmark` with a fresh output directory as above. Preparation checks the archived order and reproduces the original five reference prefixes; 30,000 extends those prefixes from the same reference-role reservoirs without adding repeated source IDs (29,992 distinct IDs overall). The frozen forest, prediction traces, raw ZIPs and final-test data are not inputs.

## Interruption and recovery

The `benchmark` command writes each trial's `N_METHOD_REPEAT.npz` and `N_METHOD_REPEAT.json` as it finishes. It requires a **new** output directory every time and writes `summary.json` only at the end. There is **no automatic resume**. An interrupted child can leave a lone archive or a partial JSON; check that both files exist, the JSON parses, its size/arm/trial identifiers and `score_sha256` match `verified.json`, and the archive's byte size matches `artifact_bytes` before accepting a trial. Preserve `results/flow_retrieval_benchmark_20261125/` (about 29 MiB at handoff) to retain the original per-trial data; the tracked tables below record the completed results.

For same-host recovery after the original process has stopped, use the runner's `trial` subcommand for missing combinations, writing them to a separate directory. It uses zero-based repeats `0`, `1`, `2` and inherits the thread limits exported above. For example:

```sh
mkdir results/flow_retrieval_recovery
python -m experiments.benchmark_flow_retrieval trial \
  results/flow_retrieval_workload_extended_20261125 \
  results/flow_retrieval_recovery 30000 inverted 0
```

The eight combinations missing at the original handoff (`30000 brute 1/2`, `30000 inverted 0/1/2`, and `30000 color 0/1/2`) are now saved in `results/flow_retrieval_recovery_20261125/`. Preserve that directory alongside the original results. All 54 unique size/method/repeat combinations were validated across the two directories: each JSON parses, matches its NPZ file size, and agrees with the verified score digest and available work counts. The `trial` subcommand does not generate an aggregate, so there is no single runner-generated `summary.json` for this resumed series. On a new machine, prefer the full `benchmark` command and its automatically emitted `summary.json`.

## Implementation and correctness

The [retrieval module](../../pipeline/flow_retrieval.py) implements three versions of the same score: the largest fraction of matching bins among **jointly valid** features of a query and a reference row. It returns `NaN` when no reference has a common valid dimension. Missing query bins do not enter the denominator. A valid but absent or out-of-vocabulary query bin can enter the denominator without adding a match. Posting IDs identify row positions, so repeating a sampled source row does not collapse its occurrences.

- **Brute force:** bounded NumPy blocks; for the complete decile-binned references here, pack 16 four-bit bins per uint64 and count disagreements via XOR. Fall back to vectorized comparison and explicit common-valid counts for missing reference cells or wider bins.
- **Inverted:** compact uint32 token offsets and postings. Accumulate matches at listed row positions. When reference features are missing, sparse missing-row postings adjust the common-valid denominator.
- **Color classes:** exact byte equality of sorted posting lists; store the unique lists, class offsets and token-to-class map. Count each touched class once with a weight equal to its query-token multiplicity. The denominator semantics are unchanged.

The verified workload contains **16,000 archived query appearances** across 80 windows, with repeated source flows retained. All three produced exactly equal scores at each of the six sizes. At 1,000 references, `1 − similarity` also matched the historical brute-force novelty function exactly. Every saved timed trial matches its verified score digest. Focused fixtures cover missing queries and references, empty/no-overlap cases, unseen tokens, repeated references, repeated color classes, multiplicities and packed-block boundaries. There are no missing cells in the timed traffic.

## Completed Mac measurements

**Benchmark host:** MacBook Air (Mac14,2), Apple M2 (ARM64), 8 physical/logical CPU cores (4 performance + 4 efficiency), 16 GiB unified memory, macOS 15.8.3 (24H241). The timed environment used Python 3.12.0, NumPy 1.26.4 and psutil 7.2.2; [the archived pinned requirements](../../configs/archive/environments/requirements-flow-retrieval.txt) record the staging dependencies. Each trial ran in a fresh process with numeric-library thread limits set to one. CPU affinity was not enforced, so these figures do not isolate a particular core type.

Each timed child builds one layout, warms it on the first window, times all queries in 200-row calls, then separately times 256 fixed, evenly spaced single-row queries. The driver rotates method order over three repeats. Construction excludes workload loading and saving the artifact. **Resident bytes** are the sum of owned layout arrays including mapping/offset arrays and row metadata; **file bytes** are the actual uncompressed NPZ artifact including container headers. Whole-process RSS is measured separately, including runtime, workload and scratch. Layout arrays alone cannot predict process peak. The one preparation run took 1.94 s and reached 246.5 MiB peak RSS.

Numbers below were recomputed from the 54 saved trial records. Each cell is the median of the three trial-level measurements, including for the latency percentiles; percentiles are not pooled across trials. Latencies are milliseconds (`p50 / p95`); process RSS is MiB (`after build / OS peak`). The 30,000-row comparisons span the original run and the later local recovery. Brute force, inverted and color throughput ranges at that size were 1,285–1,378, 270–279 and 357–369 queries/s, respectively.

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

| Reference rows | Indexed traversals: inverted → color | Posting entries: inverted → color |
| ---: | ---: | ---: |
| 250 | 911,955 → 709,181 | 94,871,701 → 64,855,138 |
| 500 | 911,955 → 727,098 | 190,091,812 → 135,082,899 |
| 1,000 | 912,000 → 727,143 | 382,747,587 → 271,250,129 |
| 4,000 | 912,000 → 747,655 | 1,530,356,079 → 1,140,513,527 |
| 16,000 | 912,000 → 747,655 | 6,150,898,391 → 4,577,597,109 |
| 30,000 | 912,000 → 747,655 | 11,537,078,578 → 8,585,038,270 |

Work counts come from instrumented correctness passes, outside timed search. Brute force has no posting traversals. At 30,000, color saves **18.1%** of indexed artifact bytes, visits **25.6%** fewer posting entries and raises median throughput by **32.6%** relative to conventional postings. That storage saving did not translate into a lower whole-process peak: the median was **69.0 MiB** for color versus **67.7 MiB** for inverted. Packed brute force has the smallest saved layout and highest throughput at every tested size; at 30,000 it is **3.65×** as fast as color, at a higher process peak of **113.5 MiB**. The rough color-vs-inverted build-cost crossover is **2–5 queries** across the six sizes (about five at 30,000), calculated as extra median construction time divided by the difference in seconds per query from median window throughput, rounded up. It excludes I/O and process startup, and the build differences are sub-millisecond at the smallest sizes. Neither index has a measured build-cost crossover over brute force: brute builds and queries faster throughout the completed range.

## Handoff recommendation

Use the [AWS handoff](../plans/flow-retrieval-agent-handoff.md) for the next benchmark. Prioritize distributed PSI, then time **1,000 and 30,000 references** on one EC2 host with the same verified queries and all three methods. Retain packed brute force as the throughput and storage baseline; compare its higher process peak under a common enforced memory cap as references grow. The current evidence supports color classes when an inverted layout is otherwise needed, but not as the default search engine. Distributed retrieval is optional and should account for cold artifact load, index distribution and query fan-out. Share only the approved development workload and version/hash metadata. Retrieval has no role in the current retraining policy.

## Local MST compression experiment

The local benchmark owner tested minimum spanning tree (MST) compression separately on the Mac while the AWS owner works on scalability. **Result:** exact four-way scores matched on 128 fixed queries at five reference sizes; at 30,000 references the MST file was 56.9% smaller than the color file but about 7.7× slower per query and did not lower the sampled process peak. See the [MST experiment](mst-color-retrieval.md) for all methods, measured RSS, limitations and commands. It is not an AWS handoff dependency.

- Start from the existing exact color classes. Treat each unique posting list as a node; use the size of the symmetric difference as an edge weight. Store a root list and exact parent-to-child additions/removals. Check reconstructed lists against the originals and require exact scores against packed brute force, including token multiplicities and missing-feature denominators.
- Use the verified development workload and compare with the current color-class layout. Count the root, deltas, parent/offset metadata and token mapping in artifact bytes. Measure tree construction time and peak RSS, reconstruction time and memory, and query latency/throughput under a declared reconstruction/cache policy. Smaller artifacts can still cost more to build or query, especially with deep reconstruction paths; report that trade-off separately from the completed three-method baseline.
