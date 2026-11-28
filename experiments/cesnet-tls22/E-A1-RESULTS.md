# E-A1: fair fixed-memory comparison — packed rows vs bitmap vs RRR

**Status:** completed (2026-11-28). All 96 completed query trials passed exactness; 24 heap query attempts were OOM-killed at the configured memory caps and are retained as feasibility results.
**Scope:** exact offline batch kNN, CESNET-TLS22 1M reference, batch 8. This does not evaluate AWS, online inference, or classifier accuracy.

## Research question and method

Compare the original 4-bit packed-row histogram, plain token bitmaps, and class-grouped RRR-63 under common cgroup budgets. Every arm consumes the same staged int8 rows in bounded chunks during construction. The reference matrix is not retained. All query trials use the same M4-Q evaluation-query order, per-feature-set grid, tie-inclusive oracle, and batch/window size 8.

## Environment and inputs

- Branch/base: `experiment/e-a1-fixed-memory` from `dc438cd3c821bddd712888f295f2cdc5f9b18e48`.
- Docker: `{'ServerVersion': '29.5.2', 'Architecture': 'aarch64', 'NCPU': 6, 'MemTotal': 8306720768, 'CgroupVersion': '2', 'OperatingSystem': 'Ubuntu 24.04.4 LTS', 'KernelVersion': '6.8.0-117-generic'}`; Colima: {'profile': 'default', 'cpus': 6, 'memory_bytes': 8589934592, 'available_bytes_at_start': 7867166720}.
- CPU: host `Apple M2`; guest `model string not exposed`, 6 CPUs; kernel `6.8.0-117-generic`.
- Image ID: `sha256:38a6c6c0511855711ad4d53cac0fe272025df6a672ee89e973844fda9dc698aa`; base image digest: `rust@sha256:75d26c23c24cc6ea1cdabf0714a6bff8fd7bf3248716043fd7ae86dac7f41b94`.
- Experiment source SHA-256: `{'experiments/cesnet_tls22_ea1.py': '1b0d79bb99612b873a6fa7e94c3f4738260e754a3150e7621bdeb3d41675d07b', 'rust/flow_index/Dockerfile.e-a1': '7ebb7dd6de960c8a3e740327dfb5dab6c7bb2456e758c1d6deafc43f226d9339', 'rust/flow_index/src/packed_stream.rs': 'f2ba65b8fd784bc358d984ecb9d86b96bf600110c4c88528268875ccdc400044', 'rust/flow_index/src/bin/mantis_bench.rs': '440c80543663cfada4e26c0e5922251217f5ff7cac6501e0f7712c2555753bbd', 'rust/flow_index/src/brute.rs': '34aa268e6d9093188eea7b233b7a0892e6493b34910b29db6c8ca9ab2ae07b60', 'rust/flow_index/src/knn.rs': '6ffad4935875c137eaf97eb44145914e5a8e9e49fd869e9cee807306169aeca7', 'rust/flow_index/src/lib.rs': '201e8e4cbf09f1f0931ff02cf27ed8299fd0b8d80553aa3cb609eb2beced798b', 'tests/test_cesnet_tls22_ea1.py': '7514cd42e34a0dbd52d6d47538f7dfcd536f06a811d85da8c4a938f9a62e56f5'}`.
- Rust: `rustc 1.100.0 (0ef1bc386 2026-11-09)`; compiler flags: `unset/empty` (none; release profile from Cargo.toml).
- Architecture: ARM64/aarch64; cgroup v2; swap disabled for every capped trial. Docker memory and memory-swap settings are recorded per trial.
- The staged dataset is mounted read-only; outputs/indexes are in the external run directory.

| Feature set | Rows | Features | Reference SHA-256 | Queries SHA-256 | Oracle SHA-256 |
|---|---:|---:|---|---|---|
| FS-A | 1,000,000 | 22 | `bbb8a378685a459035f718683e052e89cdac974dec4d601e38e3bb901350f816` | `d05a6f749a1b23a00682534ba5724904410e0dbe9018a91f3bae6e3f1574cfe0` | `b93a934f8e7d9a9fbd7a6abcd00cb2a6303ee6747e4f2645450b58d62cb34433` |
| FS-B | 1,000,000 | 111 | `5ec20a2c5e40c74fbc1cf6a1dcc86497a32a3097199c2e178631bbc2d39a6f20` | `27fd946530ff4a764ce5bebfc248c20e5601182952fd7f4a775d79811c49def2` | `453c167166645f283f0c21aa7beb75983c791e9e70a108eac19e2385cc5e9da1` |

## Representations

| Arm | Representation | Streaming construction and load |
|---|---|---|
| Packed | Original 4-bit codes, 16 features per u64 word; word-major `words × rows` layout; row labels stored separately | Fixed row chunks, a bounded packed chunk, per-word temporary files, then assembly; heap load |
| Bitmap | Existing plain token bitmaps and bit-sliced exact query kernel | Existing M4-M1 two-pass streaming builder; heap and mmap query loading |
| RRR | Existing class-grouped RRR-63; exact class mapping | Existing M4-M1 streaming builder; heap and mmap query loading |

All three use the same staged bins, label metadata, reference/query/oracle files, and query grid. Packed references must be complete and use at most 15 bins per feature, as in the original baseline. The primary three-way comparison uses heap mode. The existing mmap modes for bitmap and RRR are measured as a labeled supplement under the same budgets; packed has no existing mmap loader, so no new loader architecture is added.

## Construction

Median [min–max] of three builds per cell. `VmHWM` and heap peak are process measurements; temporary disk is sampled externally and can miss sub-25-ms peaks.

| FS | Arm | Build ms | Process VmHWM MiB | Heap peak above start MiB | Build anon/file RSS MiB | Persistent file MB | Build-directory peak MB | Deterministic index bytes |
|---|---|---:|---:|---:|---|---:|---:|---|
| FS-A | packed | 133.22 [131.41–148.55] | 5.25 [5.25–5.25] | 3.47 [3.47–3.47] | 0.27 [0.27–0.28] / 1.86 [1.84–1.87] | 17.00 [17.00–17.00] | 34.00 [34.00–34.00] | identical |
| FS-A | bitmap | 162.48 [155.98–166.58] | 5.37 [5.27–5.38] | 4.12 [4.12–4.12] | 1.38 [1.38–1.38] / 1.87 [1.86–1.87] | 13.42 [13.42–13.42] | 24.30 [13.42–26.71] | identical |
| FS-A | rrr | 281.73 [280.67–285.43] | 6.77 [6.77–6.77] | 5.10 [5.10–5.10] | 4.93 [4.93–4.93] / 1.84 [1.84–1.84] | 7.40 [7.40–7.40] | 7.40 [7.40–8.63] | identical |
| FS-B | packed | 543.89 [509.18–593.02] | 13.25 [13.25–13.25] | 11.45 [11.45–11.45] | 0.30 [0.30–0.30] / 1.87 [1.87–1.87] | 57.00 [57.00–57.00] | 114.00 [114.00–114.00] | identical |
| FS-B | bitmap | 815.46 [772.22–857.04] | 13.97 [13.96–13.98] | 12.56 [12.56–12.56] | 12.10 [12.10–12.11] / 1.87 [1.86–1.87] | 62.97 [62.97–62.97] | 112.74 [104.76–114.18] | identical |
| FS-B | rrr | 1387.51 [1379.04–1569.42] | 18.80 [18.79–18.81] | 16.61 [16.61–16.61] | 0.45 [0.45–0.45] / 1.84 [1.84–1.84] | 34.41 [34.41–34.41] | 59.43 [55.86–67.82] | identical |

## Construction under common memory budgets

Each arm was rebuilt three times per common cap. Successful index hashes were checked against the uncapped deterministic build; Docker HostConfig and cgroup limits are retained per trial.

| FS | Budget MiB | Arm | Completed / 3 | Median build VmHWM MiB | Median cgroup peak MiB | OOM / other failures |
|---|---:|---|---:|---:|---:|---|
| FS-A | 12 | packed | 3/3 | 5.25 | 12.00 | 0 OOM / 0 other |
| FS-A | 12 | bitmap | 3/3 | 5.27 | 12.00 | 0 OOM / 0 other |
| FS-A | 12 | rrr | 3/3 | 6.76 | 12.00 | 0 OOM / 0 other |
| FS-A | 16 | packed | 3/3 | 5.25 | 16.00 | 0 OOM / 0 other |
| FS-A | 16 | bitmap | 3/3 | 5.26 | 16.00 | 0 OOM / 0 other |
| FS-A | 16 | rrr | 3/3 | 6.77 | 16.00 | 0 OOM / 0 other |
| FS-A | 24 | packed | 3/3 | 5.25 | 24.00 | 0 OOM / 0 other |
| FS-A | 24 | bitmap | 3/3 | 5.27 | 24.00 | 0 OOM / 0 other |
| FS-A | 24 | rrr | 3/3 | 6.77 | 24.00 | 0 OOM / 0 other |
| FS-B | 48 | packed | 3/3 | 13.25 | 48.00 | 0 OOM / 0 other |
| FS-B | 48 | bitmap | 3/3 | 13.97 | 48.00 | 0 OOM / 0 other |
| FS-B | 48 | rrr | 3/3 | 18.80 | 48.00 | 0 OOM / 0 other |
| FS-B | 64 | packed | 3/3 | 13.25 | 64.00 | 0 OOM / 0 other |
| FS-B | 64 | bitmap | 3/3 | 13.97 | 64.00 | 0 OOM / 0 other |
| FS-B | 64 | rrr | 3/3 | 18.80 | 64.00 | 0 OOM / 0 other |
| FS-B | 80 | packed | 3/3 | 13.25 | 80.00 | 0 OOM / 0 other |
| FS-B | 80 | bitmap | 3/3 | 13.97 | 80.00 | 0 OOM / 0 other |
| FS-B | 80 | rrr | 3/3 | 18.79 | 80.00 | 0 OOM / 0 other |

## Uncapped query and end-to-end results

Median [min–max] of three repetitions, all 1,500 evaluation queries, batch/window 8. Per-query latency percentiles are the worker’s batch-of-8 windows. End-to-end = median streaming build + median load + median timed query window total; container startup and output verification are excluded.

| FS | Arm/mode | Index MB | Load ms | Load heap MiB | Load VmHWM MiB | Load anon/file MiB | Load minor/major faults | Query q/s | Batch p50/p95 ms | Query VmHWM MiB | Query anon/file MiB | Query minor/major faults | Cgroup peak MiB | Build+load+query s | Exact votes/cells |
|---|---|---:|---:|---:|---:|---|---|---:|---|---:|---|---|---:|---:|---|
| FS-A | packed/heap | 17.00 | 11.46 | 16.21 | 18.29 | 16.41 / 1.87 | 5443 / 0 | 368.90 | 21.28 / 22.35 | 18.58 | 16.71 / 1.87 | 5519 / 0 | 33.81 | 4.21 | 3/3 votes; 1/1 cells checked |
| FS-A | bitmap/heap | 13.42 | 12.30 | 12.80 | 14.87 | 13.00 / 1.87 | 4660 / 0 | 1466.30 | 5.47 / 5.86 | 19.95 | 18.07 / 1.87 | 7222 / 0 | 31.64 | 1.20 | 3/3 votes; 1/1 cells checked |
| FS-A | bitmap/mmap | 13.42 | 1.10 | 0.00 | 2.19 | 0.20 / 1.99 | 1288 / 1 | 1428.02 | 5.52 / 6.41 | 19.95 | 5.28 / 14.67 | 4104 / 117 | 18.84 | 1.21 | 3/3 votes; 1/1 cells checked |
| FS-A | rrr/heap | 7.40 | 5.55 | 7.06 | 9.12 | 7.26 / 1.86 | 3095 / 0 | 33.04 | 238.44 / 269.83 | 14.78 | 12.95 / 1.84 | 5944 / 0 | 20.73 | 45.68 | 3/3 votes; 1/1 cells checked |
| FS-A | rrr/mmap | 7.40 | 1.35 | 0.00 | 2.31 | 0.20 / 2.12 | 1288 / 3 | 33.49 | 237.06 / 262.76 | 14.79 | 5.88 / 8.91 | 4307 / 49 | 13.62 | 45.07 | 3/3 votes; 1/1 cells checked |
| FS-B | packed/heap | 57.00 | 42.78 | 54.36 | 56.59 | 54.72 / 1.87 | 15247 / 0 | 276.21 | 28.64 / 31.16 | 56.92 | 55.05 / 1.87 | 15332 / 0 | 110.80 | 6.02 | 3/3 votes; 1/1 cells checked |
| FS-B | bitmap/heap | 62.97 | 50.65 | 60.05 | 62.27 | 60.41 / 1.87 | 16796 / 0 | 407.81 | 19.62 / 22.94 | 76.04 | 74.18 / 1.87 | 22088 / 0 | 135.35 | 4.54 | 3/3 votes; 1/1 cells checked |
| FS-B | bitmap/mmap | 62.97 | 3.04 | 0.00 | 2.33 | 0.36 / 1.98 | 1424 / 2 | 406.60 | 19.57 / 23.59 | 76.05 | 14.13 / 61.91 | 8000 / 551 | 75.18 | 4.51 | 3/3 votes; 1/1 cells checked |
| FS-B | rrr/heap | 34.41 | 30.00 | 32.81 | 35.04 | 33.17 / 1.87 | 9825 / 0 | 11.91 | 673.75 / 755.59 | 48.84 | 47.00 / 1.84 | 15706 / 0 | 80.82 | 127.40 | 3/3 votes; 1/1 cells checked |
| FS-B | rrr/mmap | 34.41 | 2.84 | 0.00 | 2.46 | 0.36 / 2.11 | 1425 / 4 | 11.74 | 679.22 / 776.51 | 48.84 | 14.18 / 34.66 | 8049 / 165 | 47.86 | 129.16 | 3/3 votes; 1/1 cells checked |

## Fixed-memory query outcomes

Every arm receives the same budget within a feature set. `OOM` means Docker reported OOMKilled; other nonzero exits remain visible in the raw log. Query trial votes are checked against the existing independent distance-histogram oracle whenever the worker completes.

| FS | Budget MiB | Arm/mode | Completed / 3 | Median q/s | Query VmHWM MiB | Cgroup peak MiB | OOM / non-OOM failures |
|---|---:|---|---:|---:|---:|---:|---|
| FS-A | 12 | packed/heap | 0/3 | — | — | — | 3 OOM / 0 other |
| FS-A | 12 | bitmap/heap | 0/3 | — | — | — | 3 OOM / 0 other |
| FS-A | 12 | bitmap/mmap | 3/3 | 419.90 | 13.45 | 12.00 | 0 OOM / 0 other |
| FS-A | 12 | rrr/heap | 0/3 | — | — | — | 3 OOM / 0 other |
| FS-A | 12 | rrr/mmap | 3/3 | 32.44 | 13.51 | 12.00 | 0 OOM / 0 other |
| FS-A | 16 | packed/heap | 0/3 | — | — | — | 3 OOM / 0 other |
| FS-A | 16 | bitmap/heap | 0/3 | — | — | — | 3 OOM / 0 other |
| FS-A | 16 | bitmap/mmap | 3/3 | 417.01 | 17.42 | 16.00 | 0 OOM / 0 other |
| FS-A | 16 | rrr/heap | 3/3 | 33.66 | 14.79 | 16.00 | 0 OOM / 0 other |
| FS-A | 16 | rrr/mmap | 3/3 | 33.74 | 14.79 | 13.66 | 0 OOM / 0 other |
| FS-A | 24 | packed/heap | 3/3 | 371.18 | 18.58 | 24.00 | 0 OOM / 0 other |
| FS-A | 24 | bitmap/heap | 3/3 | 1465.88 | 19.95 | 24.00 | 0 OOM / 0 other |
| FS-A | 24 | bitmap/mmap | 3/3 | 1489.66 | 19.95 | 18.80 | 0 OOM / 0 other |
| FS-A | 24 | rrr/heap | 3/3 | 33.76 | 14.79 | 20.59 | 0 OOM / 0 other |
| FS-A | 24 | rrr/mmap | 3/3 | 33.82 | 14.79 | 13.66 | 0 OOM / 0 other |
| FS-B | 48 | packed/heap | 0/3 | — | — | — | 3 OOM / 0 other |
| FS-B | 48 | bitmap/heap | 0/3 | — | — | — | 3 OOM / 0 other |
| FS-B | 48 | bitmap/mmap | 3/3 | 111.76 | 49.12 | 48.00 | 0 OOM / 0 other |
| FS-B | 48 | rrr/heap | 3/3 | 11.86 | 48.84 | 48.00 | 0 OOM / 0 other |
| FS-B | 48 | rrr/mmap | 3/3 | 11.80 | 48.84 | 47.84 | 0 OOM / 0 other |
| FS-B | 64 | packed/heap | 3/3 | 269.44 | 56.92 | 64.00 | 0 OOM / 0 other |
| FS-B | 64 | bitmap/heap | 0/3 | — | — | — | 3 OOM / 0 other |
| FS-B | 64 | bitmap/mmap | 3/3 | 107.22 | 65.23 | 64.00 | 0 OOM / 0 other |
| FS-B | 64 | rrr/heap | 3/3 | 12.01 | 48.85 | 64.00 | 0 OOM / 0 other |
| FS-B | 64 | rrr/mmap | 3/3 | 11.90 | 48.84 | 47.82 | 0 OOM / 0 other |
| FS-B | 80 | packed/heap | 3/3 | 284.19 | 56.92 | 80.00 | 0 OOM / 0 other |
| FS-B | 80 | bitmap/heap | 3/3 | 402.94 | 76.04 | 80.00 | 0 OOM / 0 other |
| FS-B | 80 | bitmap/mmap | 3/3 | 422.65 | 76.04 | 75.18 | 0 OOM / 0 other |
| FS-B | 80 | rrr/heap | 3/3 | 12.03 | 48.85 | 80.00 | 0 OOM / 0 other |
| FS-B | 80 | rrr/mmap | 3/3 | 12.03 | 48.84 | 47.83 | 0 OOM / 0 other |

## Direct answers to the research questions

### FS-A
- Smallest measured persistent file: **rrr** (7.40 MB).
- Lowest measured query VmHWM: **rrr** (14.78 MiB).
- Fastest uncapped batch-8 heap query arm: **bitmap** (1466.30 q/s).
- RRR vs packed end-to-end: **45.68 s vs 4.21 s** (median heap-mode build + load + query); RRR does not win on this uncapped heap workload.
- At 12 MiB, fastest exact arm/mode completing all repetitions: **bitmap/mmap** (3.73 s capped build + load + query).
- At 16 MiB, fastest exact arm/mode completing all repetitions: **bitmap/mmap** (3.76 s capped build + load + query).
- At 24 MiB, fastest exact arm/mode completing all repetitions: **bitmap/mmap** (1.18 s capped build + load + query).
### FS-B
- Smallest measured persistent file: **rrr** (34.41 MB).
- Lowest measured query VmHWM: **rrr** (48.84 MiB).
- Fastest uncapped batch-8 heap query arm: **bitmap** (407.81 q/s).
- RRR vs packed end-to-end: **127.40 s vs 6.02 s** (median heap-mode build + load + query); RRR does not win on this uncapped heap workload.
- At 48 MiB, fastest exact arm/mode completing all repetitions: **bitmap/mmap** (14.18 s capped build + load + query).
- At 64 MiB, fastest exact arm/mode completing all repetitions: **packed/heap** (6.07 s capped build + load + query).
- At 80 MiB, fastest exact arm/mode completing all repetitions: **bitmap/mmap** (4.29 s capped build + load + query).

## Exactness and reproducibility

- Successful query trials with exact votes: 96/96.
- Trials with cell-oracle checks: 10; exact cells: 10.
- Exactness is per-class count output and per-distance histogram cells through each configured query cutoff. No arm returns or verifies ordered neighbor IDs.
- The host verifies staged-input SHA-256 against the saved `knn_stage.json` before the run and after it; hashes and per-trial logs are stored in the external run directory.
- Docker trial stdout records `memory.max`, `memory.swap.max`, cgroup `memory.peak/events`, process `VmHWM`, `RssAnon`, `RssFile`, and process/page-cache fault counters. OOM state and Docker HostConfig memory values are preserved in `trials.jsonl`.

## Interpretation and claim boundaries

- **Smallest persistent index / least resident memory / fastest:** read from the measured tables above; only claim a winner if all three uncapped query repetitions completed and passed exactness.
- **Best under a fixed budget:** a representation is feasible only if it completes the exact query at that cap. Among feasible arms, compare the median end-to-end time, not q/s alone.
- **Does RRR beat properly streamed packed rows?** This campaign directly answers it only at the measured 1M, 1,500-query, batch-8 workloads and budgets. RRR’s bytes alone do not establish superiority; include build + load + query time and any OOMs.
- **Streaming vs representation:** all three E-A1 arms stream, so their within-campaign differences isolate representation/kernel and format costs after a common input path; E-A1 itself does not include a non-streaming control. In the prior M4-M1 query-RSS comparison, old Ck→streamed plain fell 36.1→15.4 MiB (−57.3%, FS-A) and 167→63.9 MiB (−61.7%, FS-B); streamed plain→class-grouped RRR fell 15.4→9.8 MiB (−36.4%) and 63.9→37.3 MiB (−41.6%). Streaming accounts for roughly 79% of the combined old-Ck→RRR RSS reduction. That historical contrast changes both loader and index path, so it is context, not a new controlled streaming ablation.
- **Measurement caveats:** For mmap under a tight cgroup, process `VmHWM` can exceed `memory.max` (e.g. FS-A bitmap/mmap at 12 MiB: 13.45 MiB process HWM while cgroup peak is 12 MiB and the query completes without OOM). Report process RSS and cgroup accounting separately; do not claim process RSS stayed below the cap. On uncapped repetition 0, the optional distance-cell verification pass runs after the phase `VmHWM` read but before process exit, so cgroup peak may include that extra pass; capped trials do not request cells.
- **Limitations:** one aarch64 Colima VM; local filesystem/virtiofs cache (slow-storage behavior is untested); 1M rows only; finite evaluation set and grid; no packed mmap implementation; sampled temporary-disk peaks are approximate.

## Reproduction

```sh
docker build --platform linux/arm64 -f rust/flow_index/Dockerfile.e-a1 -t cse542-e-a1:2026-11-28 rust/flow_index
python3 experiments/cesnet_tls22_ea1.py run ~/data/cesnet-tls22-e-a1/REPRO --data ~/data/cesnet-tls22
```

Raw logs, exact vote outputs, cells, indexes, input manifests, and container metadata are retained in the specified external run directory, not in Git.
