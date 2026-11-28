# M4-M final handoff (account switch, 2026-11-28)

> **Historical record (2026-11-28, `fdea671`–`6a320ca`); not maintained.** Current priorities: [research roadmap](research-roadmap.md). Numbers: [M4-M1-RESULTS.md](../../experiments/cesnet-tls22/M4-M1-RESULTS.md). Git: [upstream integration plan](upstream-integration-plan.md). Errata: `fdea671` is a merge that also adds files present in neither parent (this page, M4-M1-RESULTS.md, MST-gate and run-2 provenance evidence); the RRR decoder rate is 64–66 MB/s in run 2 (34–40 MB/s was run 1 under host load); test counts are as of `fdea671` (HEAD `200163d` adds `tests/appmax.rs`); the outstanding-work order below is superseded (decoder profiling and the fixed-budget comparison come first, M4-Q2 is optional).

This page is for resuming the CESNET-TLS22 memory-efficiency work from a fresh session or account without repeating it. Read it first, then [PLAN.md](../../experiments/cesnet-tls22/PLAN.md) §0.

## Repository state

| Item | Value |
| --- | --- |
| Branch | `experiment/cesnet-tls22-worktree` (worktree `cse542/cesnet-tls22-worktree`) |
| Remote and tracking | `upstream` = `git@github.com:kalvinliang965/cse542-project.git`; tracks `upstream/experiment/cesnet-tls22-worktree`. Not pushed to `origin`, not merged to `main` |
| Base | `3dc623c` (LSH feasibility docs) on top of `2c10339` (FAISS) |
| Commits on this branch | `eccd163` M1–M3 and M4-Q · `015b4af` M4-M audit · `d39abf8` M4-M1 implementation · `fdea671` merge of `local-research-followups` (committed and pushed by hand during the account switch; tested afterwards) · `75ebbf2` docs in progress · then the final M4-M1 results / docs commit (see `git log upstream/experiment/cesnet-tls22-worktree`) |

**Research objective (unchanged):** memory-efficient **exact** historical kNN retrieval over categorical network-flow data on resource-constrained machines. The target workload is offline historical analysis and batch similarity retrieval, where similarity can add evidence to ML classification. Query speed is secondary; correctness is mandatory.

**Out of scope:** real-time classification, LSH, Spark tuning, new distributed architectures.

## What exists (implemented and verified)

| Milestone | Result | Where |
| --- | --- | --- |
| M1–M3 | Official CESNET-TLS22 XS (10M rows) verified by recomputed S3 multipart ETag. Bounded preprocessing; FS-A (22 features) and FS-B (111 features) at 1M independent rows. Colour classes miss the packed-storage threshold on FS-B (459 vs 448); most merges are padding artifacts | `experiments/cesnet-tls22/{DATASET,M1-M3-RESULTS}.md` |
| M4-Q | Exact kNN query benchmark of B (packed), C (bitmap), D (bitmap + colours), Ck/Dk (k-stop). 1,685 timed trials, all exact. Ck beats packed at every configuration; colours give no speedup; FS-B bitmap crossover near r ≈ 65 | `experiments/cesnet-tls22/M4-Q-RESULTS.md` |
| M4-M | Audit: the repository had no Mantis compression. Published Mantis studied (code + MST paper); CQF and MST are genome-oriented or failed the gate | `experiments/cesnet-tls22/M4-M-MANTIS-RESULTS.md`, `M4-M1-RUST-PLAN.md` |
| M4-M1 | Native Rust **Mantis-inspired, class-grouped RRR bitmap index**: streaming builder, heap and mmap loading, k-stop kernel, exact against the oracle | `experiments/cesnet-tls22/M4-M1-RESULTS.md` |

**Implemented architecture** (`rust/flow_index/src/`):
- Feature-value tokenization (decile bins, from M2).
- Bitmap membership per token.
- Exact colour-class grouping: `partition.rs`, used in `mantis.rs`.
- RRR-63 succinct bit vectors: `rrr.rs`.
- k-stop retrieval: `bitmap_knn.rs::histogram_kstop`, mirrored in `mantis.rs`.
- Streaming construction and loading: `stream.rs`, `mantis.rs::build`.
- Heap or mmap index files: `mantis.rs::IndexFile`.

**Not implemented:** the CQF key map (replaced by a dense token → class array), Mantis-MST, and the decoded-class LRU cache. Don't describe the system as complete Mantis.

## Final M4-M1 results (1M rows)

All exact: 208 / 208 trials with exact votes and 54 / 54 with exact per-distance counts against the M4-Q oracle; 10 / 10 indexes reconstruct exactly. Full tables: [M4-M1-RESULTS.md](../../experiments/cesnet-tls22/M4-M1-RESULTS.md).

**Primary metrics:**

| Metric | FS-A | FS-B |
| --- | ---: | ---: |
| Index payload: plain → RRR → class-grouped RRR | 13.29 → 7.32 → 7.27 MB | 62.83 → 36.96 → 34.27 MB |
| Construction peak RSS (streaming builder) | 4.4–5.6 MiB | 12.6–17.8 MiB |
| Query peak RSS: existing Ck loader → plain streamed → class-grouped RRR | 36.1 → 15.4 → 9.8 MiB | 167 → 63.9 → 37.3 MiB |
| Rows per 64 MiB heap budget: plain → class-grouped RRR (model) | 4.6M → 8.1M | 1.0M → 1.8M |

- **Where the saving comes from:** streaming, then RRR, then class grouping. Abundance-ordered IDs contribute 0 bytes.
- **Fair budget** (FS-A 12 MiB, FS-B 48 MiB):
  - plain heap is OOM-killed;
  - plain mmap survives only through heavy page refaults (up to 3.9M), served from a fast host cache;
  - compressed arms stay resident with 0 refaults.

**Secondary** (offline batch, space-time trade-off): compressed queries run 24.7 / 4.3 q/s (FS-A / FS-B) at batch 1 and 58.1 / 12.2 q/s at batch 8. A 100K-query batch over 1M rows takes 0.5–1 h (FS-A) or 2.3–6.5 h (FS-B), against minutes for plain bitmaps.

## Data and evidence (outside Git)

Under `~/data/cesnet-tls22/` on the original machine (`/Users/kalvinliang/data/cesnet-tls22`):

| Path | Contents |
| --- | --- |
| `raw/CESNET-TLS22-XS.h5` | Official 1.29 GB file. SHA-256 `b8292b40…0fdd` (see DATASET.md) |
| `runs/m1_*`, `runs/m2_*`, `runs/m3_*` | M1–M3 stage outputs (the staged int8 matrices: `runs/m2_stage`) |
| `m4q/stage_100k`, `m4q/stage_1m` | M4-Q kNN stages and NumPy oracles (`{N}_oracle_eval.npy`) |
| `m4q/runs/*` | M4-Q raw trials |
| `m4m1/run1`, `m4m1/run2` | M4-M1 raw trials (`trials.jsonl`), index files, votes and cells outputs |
| `m4m1/report_*` | Generated M4-M1 tables |
| `env/linux-py312` | VM Python venv (numpy 1.26.4, pyarrow 23.0.1, tables 3.11.1, pandas 2.3.3, scipy 1.15.2, matplotlib 3.10.8, contourpy 1.3.3) |
| `rust-target/` | Cargo build output (kept outside the repository) |

Compact, committed evidence: `experiments/cesnet-tls22/evidence/{m1_m3_20261127,m4q_20261128,m4m_20261128,m4m1_20261128}/`.

A new machine must re-download XS (DATASET.md) and rerun M2 staging. The staging is deterministic, and its hashes are in `evidence/m1_m3_20261127/stage.json`.

## How to run

**Environment:**
- Colima VM with Docker; `experiments/cesnet-tls22/run_in_vm.sh` runs Python stages in fresh containers with a 3 GiB cap.
- The 4.5 GiB free-memory guard is enforced.
- Host-side orchestrators use the standard library only.

```sh
D=~/data/cesnet-tls22
# Rust tests and binaries (repository mounted read-only; target outside the repository)
docker run --rm -e CARGO_TARGET_DIR=$D/rust-target -v "$PWD":/repo:ro -v $D/rust-target:$D/rust-target \
  -w /repo/rust/flow_index rust:1.100.0-bookworm sh -c 'cargo test --release --locked --offline &&
  cargo build --release --locked --offline --bin mantis_bench --bin native_bench'
# Focused Python tests
experiments/cesnet-tls22/run_in_vm.sh unittest tests.test_cesnet_tls22
# M4-Q (exact kNN query benchmark): see M4-Q-RESULTS.md "Reproduce"
# M4-M1 (memory benchmark): see M4-M1-RESULTS.md "Reproduce"
python3 -m experiments.cesnet_tls22_mantis_bench run $D/m4m1/NEW_RUN [--phases ...] [--kinds ...]
experiments/cesnet-tls22/run_in_vm.sh experiments.cesnet_tls22_mantis_report $D/m4q/stage_1m $D/m4m1/NEW_REPORT $D/m4m1/RUN ...
```

## Known pitfalls (learned the hard way)

- zsh doesn't word-split `$CMD` variables. Use `bash` scripts for multi-step command lines.
- `colima ssh` reads stdin. The orchestrator now passes `stdin=DEVNULL`; a heredoc-fed shell will otherwise lose its remaining commands.
- Reusing a temporary path across containers on the virtiofs mount produced ENOENT. Use unique paths per trial.
- `pip install matplotlib` into the venv upgrades numpy to 2.x. The pin was restored to numpy 1.26.4 with contourpy 1.3.3.
- `.gitignore` ignores every `results/` directory. Committed evidence lives under `experiments/cesnet-tls22/evidence/`.
- cgroup `memory.peak` includes reclaimable page cache. Report VmHWM and anonymous/file RSS for process memory.

## Outstanding work (none started)

1. **M4-Q2:** multi-class votes (21 categories, 191 services) for B, C and Ck. Class-mask cost scales with classes.
2. **Decoder speed:** table-driven or SIMD RRR block decode. Today about 35–40 MB/s dominates compressed query time.
3. **Slow-storage evaluation of Model B (mmap)**: virtiofs and host caching hide refault cost.
4. **Optional:** a branch-free bounded-radius variant of packed B, as an M4-Q fairness check.
5. **The AWS workstream** (teammate): [aws-followups-handoff.md](aws-followups-handoff.md). Historical EC2 results there are separate from these local CESNET experiments.

## Integration of `experiment/local-research-followups`

Merged in `fdea671`. Already on this branch before the merge (byte-identical, not re-applied): `bitmap_knn.rs` k-stop from `91f35cd`, ported in M4-Q.

**Brought in by the merge:**
- `weighted_knn.rs` (Bw) and its `native_bench` arms (`weighted-histogram`, `weighted-histogram-vectors`).
- The `flow_distributed` Ck/Dk/Bw backends and per-shard compute.
- `rust_distributed_bench` sweeps, `prepare-real` and `audit-real`.
- `factorial_report.py`, `rust_heap_profile.py`, `stage_real_reference.py`.
- `tests/kstop_weighted.rs` and `tests/test_local_followups.py`.
- `docs/developer/local-research-followups.md`, `docs/plans/aws-followups-handoff.md`, and the doc pointers.

**Conflict:** `native_bench.rs` was resolved by hand as a union.
- Kept from M4-Q: `FLOW_BENCH_CLASSES` (default 2), `FLOW_BENCH_CELLS_OUT`, `posting_groups`, and the `200.min(nq)` warmup guard.
- Kept from the follow-up branch: the Bw arms, `distinct_rows` and `FLOW_BENCH_DROP_INPUT`.
- The weighted arms also gained class-count support and a cells path.

**Verified after the merge:**
- `cargo test --release`: 56 passed, 0 failed.
- `tests.test_local_followups`: 10 / 10, including the 2 socket tests with `FLOW_DISTRIBUTED_BIN` set.
- `tests.test_cesnet_tls22`: 9 / 9. Drift checks: 20 / 20.
- The merged `native_bench` with defaults reproduces the certified CIC oracle for all 8 kNN methods (`evidence/m4m1_20261128/provenance/cic_default_check_merged.txt`).

The two k-stop test files (`kstop.rs` from M4-Q and `kstop_weighted.rs`) overlap in coverage; both are kept.
