# AWS follow-ups handoff (factorial sweeps, k-stop, weighted dedup, real reference)

> **Snapshot (written on `experiment/local-research-followups` `60dc3ad`; merged into `experiment/cesnet-tls22-worktree` via `fdea671`). Teammate-owned AWS scope; the current minimal scope is in [workstreams.md](workstreams.md) (prompt WA).** Since writing, Ck/Dk ran locally on CESNET-TLS22 (M4-Q), not on EC2. Whether the local 60K real draw counts as the approved reference-role artifact is a pending team decision.

**For:** the teammate who runs EC2. **Branch:** `experiment/local-research-followups` (from main `2c10339`). **Status:**
implemented and verified locally for exactness (synthetic fixtures; 72-trial 4K smoke run); nothing has run on AWS.
Background, algorithms and limits: [local research follow-ups](../developer/local-research-followups.md).

## What is new and how it reaches EC2

| Item | Ready for EC2? | How |
| --- | --- | --- |
| Arms `Ck`, `Dk` (C/D with k-aware extraction) and `Bw` (B over distinct (vector, label) pairs) | **Yes** | `scripts/aws_rust_bench.sh --arms A,B,C,D,Ck,Dk,Bw` (the worker helpers pass the name through; all are HST1, the coordinator is unchanged) |
| Factorial sweep points | **Yes** | `--grids k1r0,k1r1,…` (names below); each point is its own fresh-worker epoch |
| Per-shard query compute (`worker.N.compute_ns`) | **Yes, automatic** | recorded in every coordinator `metrics.txt`; separates stragglers from working-set effects |
| k-stop levels, distinct rows | Direct mode only | `kstop_levels`, `worker.0.distinct_rows` in direct records |
| Real 60K reference | **Partly** | stage locally or on the master, then run the harness directly (below); `aws_rust_bench.sh` would re-prepare 60K by replication and `rust_aws_summary.py` labels every N ≠ 30K "synthetic copies" |
| Heap by phase | Optional | build `native_bench --features profile-alloc`, run `experiments.rust_heap_profile` on the master |

Sweep point names: radius sweep at k=1 `k1r0 k1r1 k1r2 k1r3 k1r5 k1r8 k1r13 k1r21 k1r34 k1r57`; k sweep at r=57
`k1r57 k2r57 k4r57 k8r57 k16r57 k32r57 k64r57 k128r57 k256r57 k512r57 k1000r57`.

## Before any comparison: the build flags

`scripts/aws_rust_bench.sh` builds with `cargo build --locked --release` and no `RUSTFLAGS`, so the EC2 binaries of the
archived 874-run campaign use the baseline x86-64 target **without the `popcnt` instruction** (every hot loop counts
bits). An earlier Windows/synthetic measurement found `target-cpu=native` 61% faster for the packed kernel and 28% for
bitmaps (`docs/developer/rust-knn-bitmap.md`). Recommended: one interleaved ablation on the master, default vs
`RUSTFLAGS="-C target-cpu=x86-64-v3"` (portable to every m7i host), direct mode, same arms, 3 repetitions. The master
builds once and copies the binary to the workers, and the per-host SHA-256 check confirms they match; record which build
each run used (`toolchain.txt`, `binaries.sha256`, the flag) and never mix builds inside one comparison table.

## Recommended EC2 matrix (cheapest first)

Same cluster shape as the archived run (master + 4 × m7i-flex.large, `scripts/aws_spark_cluster.sh up 4 --script aws_rust_bench.sh …`).

1. **Radius crossover, single host, certified 30K** (no workers needed):
   `--populations 30000 --strong '' --weak '' --latency '' --skip-native --skip-distributed --arms B,C,D,Ck,Dk,Bw --grids k1r0,k1r1,k1r2,k1r3,k1r5,k1r8,k1r13,k1r21,k1r34,k1r57 --reps 3`
   (about 10 × 6 × 3 = 180 short direct runs). Repeat at 240000 and 960000 only for B/C/Ck, and label those replicated.
2. **Communication crossover over TCP, 30K, W = 4**:
   `--populations 30000 --strong 30000 --workers 4 --weak '' --latency '' --skip-native --skip-direct --arms A,B --grids k1r57,k8r57,k64r57,k128r57,k256r57,k1000r57 --reps 3`
   (36 epochs). Response bytes are deterministic and should equal a local loopback run; the timings are the EC2 part.
3. **New arms at the archived scaling layouts** (strong 30K/240K/960K, W = 1, 2, 4): add `--arms Ck,Dk` with
   `--grids tight,broad,grid`. Do **not** report `Bw` on replicated populations: whole copies make it 59× redundant by
   construction. Report `Bw` at the certified 30K and on the real reference only.
4. **Real 60K reference** (manual; see below), W = 0 and 1/2/4 with arms A, B, Bw, C, Ck, D, Dk and grids tight/broad/grid
   plus the sweep points of steps 1–2.

Use `--tag followups-…` so outputs do not collide with archived runs; the scripts already refuse to overwrite.

## Real 60K reference on EC2

```sh
# Inputs on the master: the repository, data-cleaning/output/flows_sorted.parquet (already in the S3 inputs used by
# aws_spark_bench.sh), results/mixed_replay_20261120_v3_clean/reference.json and the certified workload
# results/flow_retrieval_workload_extended_20261125/ (same S3 inputs as the 30K package).
python3 -m experiments.stage_real_reference stage --workload results/flow_retrieval_workload_extended_20261125 \
    --out results/real_reference_60k_followups
python3 -m experiments.stage_real_reference audit --input results/real_reference_60k_followups \
    --workload results/flow_retrieval_workload_extended_20261125 --rebuild
scripts/benchmark_rust_distributed.sh prepare-real --reference results/real_reference_60k_followups --out results/p60k_real
scripts/benchmark_rust_distributed.sh audit-real --input results/p60k_real --reference results/real_reference_60k_followups
# Direct (single host)
scripts/benchmark_rust_distributed.sh bench --input results/p60k_real --out results/real60k_direct --workers 0 \
    --arms A B Bw C Ck D Dk --grids tight broad grid --reps 3
scripts/benchmark_rust_distributed.sh bench --input results/p60k_real --out results/real60k_sweep --workers 0 \
    --arms B Bw C Ck Dk --sweep r k --reps 3
```

Over TCP, either stage `results/p60k_real/w{W}` to the worker hosts and pass `--endpoints` per epoch as
`aws_rust_bench.sh`'s `epoch()` does, or add a `--real-package DIR` option to `aws_rust_bench.sh` that copies the package
to `$inp/p60000-real` and uses it for the layouts instead of replicating (a small script change, left to you). The real
staging should be identical on any host: `audit --rebuild` re-derives it from the dataset, split and seed and compares
every array. Keep the staging `manifest.json` with the results.

## Collecting comparable results

* Keep the raw run directories (`trials.jsonl`, `metrics.txt`, `votes.npy`, `environment.json`, `*.hwm.json`) and copy
  them to S3 with checksums, as before; summaries are regenerated from them.
* Tables: `python3 -m experiments.factorial_report RUN_DIR … --out NEW_DIR` for the sweeps (it reads the `direct/N*/`
  and `dist/*/` run directories directly and labels each point with its reference kind), and
  `scripts/benchmark_rust_distributed.sh summary` (now keyed on reference kind, with the slowest-shard compute column)
  for the scaling layouts. `rust_aws_summary.py` still renders only tight/broad/grid and labels N ≠ 30K as replicated.
* Every record already passed the exact oracle before it was written; a failed epoch is listed in `failed_epochs.jsonl`.
* Report medians with min–max over repetitions, the build flag, the reference kind (certified 30K, replicated, real) and
  W = 0 vs TCP separately. Logical index bytes are not memory measurements; distributed VmHWM still reflects input decoding.

## Cost (estimate)

At $0.0958/h per m7i-flex.large: steps 1–2 about 0.5 h on 5 nodes (≈ $0.25); step 3 about 1 h (≈ $0.5); the build-flag
ablation and the real 60K runs about 0.5 h each. Under $2 in total, excluding setup time.

## Known issues from the archived EC2 campaign (status 2026-11-28; nothing here was re-run on AWS)

These come from an independent review of the archived 874-run Rust and 42-run Spark EC2 campaign (`docs/developer/aws-rust.md`, `results/rust_aws/`). **None is fixed.** Confirmed means confirmed by reading code or archived outputs; hypotheses are marked as such.

| # | Issue | Evidence | Status |
| --- | --- | --- | --- |
| 1 | EC2 binaries were built without `RUSTFLAGS`, so they used the baseline x86-64 target without `popcnt` (hot loops count bits) | `scripts/aws_rust_bench.sh:152` runs `cargo build --locked --release --quiet --manifest-path rust/flow_index/Cargo.toml --bins` with no flags. `aws-rust.md:288-290` discloses the build without `RUSTFLAGS`; its size on EC2 is unmeasured. | **Confirmed in code.** The size of the effect on EC2 is unmeasured; a Windows/synthetic measurement found `target-cpu=native` 61% faster for packed and 28% for bitmaps (`docs/developer/rust-knn-bitmap.md`). All cross-system ratios in `aws-rust.md` carry this confound |
| 2 | Populations above 30K are whole copies of the 30K reference, so they don't support independent-data scaling claims | `scripts/aws_rust_bench.sh:19` ("larger = whole copies of it, synthetic") and `:183` (`prepare --population N` replicates); `aws-rust.md:20,193,279` | **Confirmed.** Under *c* copies, a (k, r) query equals (⌈k/c⌉, r) on the base set. Report >30K only as replicated systems load. A real independent reference is in `experiments.stage_real_reference` (60K, local) and the CESNET-TLS22 stages (1M, local) |
| 3 | Memory monitoring and result collection need verification | Memory: `scripts/proc_hwm.py` polls each process's VmHWM every 20 ms for whole process lifetimes (`aws_rust_bench.sh:191-192`), with no per-phase peaks. Collection: `aws s3 sync … || true` (`aws_rust_bench.sh:88`) ignores sync errors. The archived raw EC2 trial records (874 Rust, 42 Spark) exist **only on S3**; `cse542-aws-rust/results/review-20261127a` is a local Apple M2 campaign, not EC2 | Collection-error suppression **confirmed in code**. **Unverified:** whether every archived run's raw files reached S3 intact. To check: re-list the S3 prefixes and compare file counts and checksums with each run's `trials.jsonl` and `failed_epochs.jsonl` |
| 4 | The real-package execution path is unverified on EC2 | `aws_rust_bench.sh` always re-prepares populations by replication; there is no `--real-package` option (see "Real 60K reference on EC2" above). The real path (`stage_real_reference` → `benchmark_rust_distributed.sh prepare-real`/`audit-real`/`bench`) was verified **locally only** (synthetic fixtures; 4K smoke run) | **Unverified on EC2.** Hypothesis: works as a manual master-host run; TCP needs per-worker staging of `p60k_real/w{W}` |
| 5 | Peak RSS at 960K was about 211 MiB for every arm while the indexes were 32–38 MB; input loading dominates memory | `aws-rust.md:199-204` (table row 960,000: 31.7 / 37.6 / 34.8 MB; peak RSS 211.3 MiB). `flow_distributed` decodes the `.npy` input with a read, then a copy, then a decode (about 2× the int16 reference) | **Confirmed by the archived numbers and the code path.** VmHWM there is not index memory. The local CESNET M4-M1 work shows the fix direction: a streaming loader brings Ck from 167 to 64 MiB at 1M (FS-B), *not* on EC2 |

### Suggested debugging sequence

Cheapest and most informative first:

1. **Reproduce locally before any EC2 time.** Build both binaries and confirm they differ:
   ```sh
   cargo build --release --locked --bins
   RUSTFLAGS='-C target-cpu=x86-64-v3' cargo build --release --locked --bins --target-dir target-v3
   ```
2. **Single-host build-flag ablation on one m7i-flex.large:** direct mode, certified 30K, arms B/C/Ck, default vs `x86-64-v3`, 3 interleaved repetitions. Record `binaries.sha256`, the flag and `toolchain.txt` per run.
3. **Collection audit:** for one archived run, list the S3 prefix, then check counts and checksums against `trials.jsonl`. Remove `|| true` from the sync only after confirming that failures are reported elsewhere. **Don't** change archived data.
4. **Memory attribution:** add per-phase peaks (load / build / query). Either reset `/proc/self/clear_refs` in the worker, or run `native_bench --features profile-alloc` via `experiments.rust_heap_profile`. Expect input decoding to dominate.
5. **Real reference:** run the manual real-60K path on the master in direct mode (commands above). Only then add a `--real-package` option to `aws_rust_bench.sh`.

### Relation to the local CESNET-TLS22 work

The CESNET-TLS22 experiments (M1–M3, M4-Q, M4-M1, `experiments/cesnet-tls22/`) ran **only locally** in a Colima Linux VM on an Apple M2. They don't validate or replace any EC2 number above.

The relevant cross-over is the streaming loader and the heap/mmap index files (`rust/flow_index/src/{stream,mantis}.rs`, binary `mantis_bench`). They address issue 5's input-loading memory but haven't been wired into `flow_distributed` or run on EC2.
