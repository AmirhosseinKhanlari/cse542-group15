# Copyable coding-agent handoff: exact flow retrieval and systems benchmarking

The prompt below is intended to be sent to a teammate's coding agent. It describes the repository and local artifacts as inspected at **`6d5cec2`**; verify the state on the receiving machine rather than assuming nothing has changed. The `6d5cec2` commit was on the sender's local `main` but **not yet pushed** when this handoff was written. Arrange for that commit and the separately ignored input artifacts to be transferred through an agreed channel before running anything.

---

## Prompt for the receiving coding agent

You are continuing a CSE542 Big Data Systems project. Work autonomously, inspect the actual repository first, preserve teammate work, and distinguish established measurements from hypotheses. Read `AGENTS.md`, `docs/index.md`, `docs/plans/project-evolution.md`, `docs/plans/feature-overlap-novelty.md`, and `docs/developer/flow-retrieval-benchmark.md`; consult the implementation and tests rather than relying only on documentation.

### Project context

The project began as an adaptive Android adware detector using CICAndMal2017, a binary Random Forest, PSI/flag/uncertainty drift monitoring, delayed labels and retraining. The team's tested retraining methods did not materially improve Selfmite detection or Benign2017 false positives at matched recall in their limited scenarios. Validation often lacked independent labeled applications. The evidence precheck nevertheless avoided four of six candidate fits while preserving all recorded decisions and predictions in one local replay. Dataset collection dates, recording sessions and reboot states are serious confounders; flow labels are inherited from captures.

The focus shifted toward distributed network-traffic processing, resource-bounded replay, and **memory-efficient exact retrieval of historical flows**. A conventional inverted index stores one list of matching reference-row positions per `(feature, PSI bin)` token. A Mantis-inspired color-class variant stores each *identical* posting list once, maps tokens to it, and weights a class visit by the number of matching query tokens. It is an optimization of exact similarity search, **not** PSI and not the full biological Mantis framework.

Prior capture-level family novelty A/B/C/E macro AUROCs were `.5075/.4989/.5237/.5288`; the tested flow-level feature-overlap novelty signal also produced high benign-control alarms and inconsistent Selfmite response. We accept those negative results. **Do not reintegrate the novelty signal into the retraining pipeline or search for better classifier accuracy.** The retrieval benchmark is a separate systems question: does a color-class layout save space or query work while reproducing the exact brute-force similarity score?

### Repository state and evidence to verify

At the handoff, sender's local `main` was at `6d5cec2` (`experiment: benchmark exact flow retrieval and document handoff`), while its last-known `origin/main` was `49eb034`; `6d5cec2` was not pushed. Do not assume your remote has it. Other relevant history: `49eb034` is color-class feasibility, `1dc5064` preserves the negative flow-overlap study, and `abd9958` preserves local parallel-replay progress. Run `git status --short --branch`, inspect `git log`, fetch as appropriate, and stop on unexpected conflicts. Do not force-push or overwrite teammates' work. If `6d5cec2` is missing, obtain it from the sender through an agreed Git bundle or reviewed push. Do not rewrite history.

The implementation is in `pipeline/flow_retrieval.py`:

1. **Vectorized brute force:** packed nibble comparisons for complete, narrow-bin references and a general fallback for missing/wider bins.
2. **Conventional inverted index:** compact uint32 row-position postings and offsets.
3. **Mantis-inspired color classes:** exact posting-list byte equality, unique postings, token-to-color mapping and weighted accumulation. Missing-reference postings preserve the common-valid-feature denominator.

All three return the **maximum matching-bin fraction among jointly valid features**; return `NaN` when no reference shares a valid dimension. `tests/test_flow_retrieval.py` checks missing features, unseen bins, ties, repeated reference rows, color multiplicities and packed-block boundaries. The benchmark is `experiments/benchmark_flow_retrieval.py`; workload reconstruction is in `experiments/color_class_feasibility.py`, with reference roles and historical input settings from `splits/feature_overlap_feasibility.json` and `configs/feature_overlap_feasibility.json`.

**Established correctness:** the sender's run checked exact equality across all three implementations on 16,000 archived query appearances at reference sizes **250, 500, 1,000, 4,000, 16,000 and 30,000**. At 1,000 rows it also compared with the original brute-force novelty oracle. Query appearances are sampled with replacement; they are not 16,000 independent apps. At 30,000 references, the frozen workload contains 29,992 distinct source row IDs because the original 1,000-row reference was drawn with replacement.

**Existing local results, not universal claims:** at 16,000 references, median over three Mac trials: conventional index **3,650,548-byte** saved NPZ and **489 queries/s**; color-class **2,992,352 bytes** and **627 queries/s**—approximately 18% smaller and 28% higher throughput relative to that conventional index. Packed brute force was **512,746 bytes** and **2,499 queries/s**, faster and smaller than either index at every fully timed size. These are local exact-search results, not PSI speedups or detection gains. Full tables, p50/p95 latency, construction and RSS figures are in `docs/developer/flow-retrieval-benchmark.md`.

The sender's benchmark stopped after **46 of 54 trials**. All three methods have three trials through 16,000 references; only one 30,000-row brute trial finished. Per-trial JSON/NPZ files survived; the final `summary.json` was not produced. The current driver writes completed trials individually but **cannot automatically resume** (`benchmark` requires a new output directory). On another machine, run the whole matrix afresh and do not merge timings across machines. The [existing benchmark guide](../developer/flow-retrieval-benchmark.md#interruption-and-recovery) explains same-host recovery if needed.

The related local parallel replay is **partial**: one real worker matched the direct training-free trace, but two real-model workers were blocked by the sender's 4-GiB host reserve and available memory. Alarm-triggered coordination and model recalibration are unfinished. The [parallel-replay checklist](local-parallel-replay.md#checklist) is preserved; do not claim distributed adaptive replay is complete.

### Environment and data setup

From the repo root, create a separate Python 3.12 environment and install the pinned retrieval/staging dependencies:

```sh
python3.12 -m venv "$HOME/.venvs/cse542-retrieval"
source "$HOME/.venvs/cse542-retrieval/bin/activate"
python -m pip install -r experiments/requirements-flow-retrieval.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
python -m unittest tests.test_flow_retrieval tests.test_color_class_feasibility tests.test_feature_overlap_feasibility
```

The recorded environment used Python 3.12.0, numpy 1.26.4, pandas 2.3.3, pyarrow 23.0.1, scikit-learn 1.7.2 and psutil 7.2.2; `experiments/requirements-flow-retrieval.txt` pins those and staging dependencies. On macOS the full project requirements may additionally need an OpenMP runtime; use the pinned retrieval file above for this task. The runner requires **4.50 GiB available**: a 4 GiB host reserve plus a 512 MiB retrieval-process budget. Do not reduce it. Larger workloads may require *more* headroom than this fixed admission estimate; check actual peak memory and stop rather than swapping heavily or exhausting the host.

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
python -m experiments.benchmark_flow_retrieval benchmark results/flow_retrieval_handoff_workload results/flow_retrieval_benchmark_handoff
```

Use unique paths; both preparation and benchmark refuse to overwrite. `verify` must pass **before** timing; it checks all six sizes and the original 1,000-row novelty oracle. The benchmark creates a fresh subprocess per method/size/repeat, rotates method order over three repeats, saves per-trial NPZ/JSON and writes an aggregate summary only after completion.

#### Alternative: regenerate the ignored workload

If the compact workload is unavailable, obtain these development-only artifacts at exactly these repository-relative paths:

- `results/bounded_store_20261125/manifest.json` and all 130 numbered Parquet shards. These are already-staged **v3 development replay** data. Their manifest and per-shard hashes are checked. Do not recreate them by scanning the shared raw dataset for this handoff: the old reader can physically scan row groups containing reserved captures before filtering.
- `results/mixed_replay_20261120_v3_clean/reference.json` (training-only PSI edges), SHA-256 `374ccca5ddbd94a9e08cc6133d68745fc279eb38d06ea038f3e8bad6d1452cf6`.
- `results/feature_overlap_feasibility_20261125/windows.json` (80 archived row-ID-hashed query windows), SHA-256 `f952dc1b7b8845e512c37f909ab7cd255a008119595fa57cc0765de09c2737a9`.

The feature-overlap config, v3 app-group manifest and frozen package roles are tracked. Generate and verify new paths:

```sh
python -m experiments.benchmark_flow_retrieval prepare results/flow_retrieval_regenerated
python -m experiments.benchmark_flow_retrieval verify results/flow_retrieval_regenerated
python -m experiments.benchmark_flow_retrieval benchmark results/flow_retrieval_regenerated results/flow_retrieval_benchmark_regenerated
```

The workload preparation checks reference bins, staged shard hashes and archived query-row order. No saved RF, prediction archive, raw ZIP or final-test data is required. If any required artifact is missing, **report the blocker**; do not substitute a different split or bypass the reserve.

### Mandatory remaining work

1. **Reproduce and finish the local matrix on one machine.** Run all six reference sizes and all three methods using the same verified workload. Preserve per-trial JSON/NPZ and the aggregate summary in a unique results directory. Confirm all 54 trials finish, not just the 30,000-row missing arms. Keep the sender's Mac results for context only; do not pool them with new host timings.
2. **Verify correctness before interpreting timing.** Require exact score equality among all three methods on the same references and queries, including the archived 1,000-row oracle. Keep tests for missing queries and reference cells, unseen bins, zero common dimensions, duplicate reference rows and color-class multiplicities. Preserve identical definitions, scores, inputs and thread limits across arms. Report a mismatch as a blocker; do not hide it with a tolerance.
3. **Measure real resource trade-offs.** For each size and method report at least three repeated trials, median and range of index construction time, actual serialized size and resident array bytes, whole-process peak/sampled RSS, single-query and 200-query p50/p95 latency, throughput, posting-list traversals and posting entries. Show preprocessing/staging, workload loading, warmup and artifact writing separately. Calculate build-cost amortization explicitly, stating whether there is a measured crossover. Preserve the packed brute-force baseline even when it wins.
4. **Evaluate larger approved reference datasets without changing the scientific claim.** Extend sizes beyond 30,000 when **approved development-only** rows and sufficient resources are available; otherwise record this mandatory evaluation as blocked. Freeze the sampling rule, seed, feature/bin schema and exact-score comparison before running. If insufficient unique reference rows exist, use the synthetic procedure below rather than silently drawing from reserved or evaluation packages. Respect uint32 row/offset capacity and memory-admission limits. Make the implementation change explicit, test it, and save its configuration and hashes.
5. **Synthetic workload scaling:** replicate the verified binned development reference into named copies with **unique reference row positions/IDs** while preserving each copy's feature values. Retain existing duplicate source occurrences as separate rows; do not accidentally deduplicate repeated references or confuse a source ID with a posting position. Keep reference/query generation, bin edges and queries identical across methods and verify scores for each scaled size before timing. Label every such result **synthetic systems scaling**, not new real traffic, independent apps or detection evidence. Report expansion factors and storage/memory overhead. Start small and stop safely if memory or disk requirements are not met.
6. **Update documentation and checklist.** Preserve existing negative results and the sender's incomplete Mac table; append dated receiving-machine findings and machine-readable artifacts rather than replacing them. Update or add an implementation/experiment checklist with completed, blocked and optional items. Record CPU model/topology, RAM, OS, architecture, Python and library versions, git commit/dirty state, input/config/score hashes, batch size, numeric thread limits, repetitions, warm/cold state and admission decisions. Document exact commands and artifact paths. Report RSS and layout bytes separately; shared pages and transient construction memory must not be conflated.
7. **Commit completed source, tests and documentation**, not raw datasets, ignored benchmark artifacts, credentials or unrelated changes. Before committing inspect `git status`, `git diff`, and recent history. Do not push unless your human explicitly requests it. Return a concise report for the sender: commit hash and branch, tests and correctness results, full local benchmark table, data/synthetic scope, unfinished configurations, and any blockers.

### Optional extensions—only after mandatory local correctness and baseline

- Investigate AWS **integration design** with the AWS-owning teammate. The existing EC2 wrapper packages independent jobs; it is not a distributed retrieval service. Define versioned S3 input/result artifacts, cold-start/model-free index load and local-versus-network measurements. Do not modify the teammate's infrastructure or launch paid cloud resources without explicit agreement.
- Resume the separate local parallel adaptive-replay checklist only if assigned. The current retrieval study does not prove distributed inference or adaptive policy equivalence.
- MST-based compression between nonidentical posting lists is **future work**, not part of this task.

### Non-negotiable constraints

- Do not alter the current RF classifier, PSI detector, retraining-policy semantics or previous negative experiment results.
- Do not deploy feature-overlap novelty or claim it improves classification or retraining.
- Do not read reserved final-test records, set `CSE542_ALLOW_FINAL_TEST`, launch AWS resources, force-push, overwrite generated outputs, or silently weaken memory safeguards.
- Do not claim a speedup, scalability, memory saving or AWS result that your measurements do not establish. Include startup and construction costs and distinguish artifact bytes, resident layout arrays and whole-process RSS.
- Local multiprocessing or a faster teammate machine is not evidence of multi-machine network scalability. Negative or inconclusive performance is a valid outcome.
