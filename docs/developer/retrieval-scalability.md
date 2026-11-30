# Retrieval scalability: methodology, local verification and the EC2 plan

**Status (2026-11-29):**
- **Ready:** the five exact backends, the published nested references 447K–5M (`w40full-r1`), the harness (`experiments/cesnet-tls22/shared/scalability.py`) and the guest runner (`scal_guest.py`). The detached EC2 configuration is `configs/mantis-aws-scalability.yaml`.
- **Verified:** locally, for correctness and memory feasibility only (section 5).
- **Not done:** no EC2 run was launched, and **no performance ranking exists yet**. Local Apple-silicon and arm64-Linux timings are feasibility numbers. Emulated x86-64 timings are meaningless.

## 1. Questions

1. Does Mantis keep its peak-memory advantage once conventional bitmap construction is also streamed (Ck-stream)?
2. How does each backend scale from 447K to 5M rows?
3. Does RRR save memory that matters under tight caps, and when does its decode cost outweigh the savings?
4. Does packed brute force stay competitive at larger sizes?
5. How do single and batched calls differ?

## 2. Backends and the work they do

| Arm | Construction | Index at query time | Answer |
|---|---|---|---|
| `ck` | Decode the whole reference matrix, build posting-major Ck, then drop the matrix (`baseline --method ck --drop-input`) | heap postings | **k-stop**: exact cells through the tie-inclusive k-th distance, zeros beyond |
| `ck-stream` | Two-pass streamed build with 8 MiB reads and an incremental SHA-256 re-check (`ck-stream`) | the same postings as `ck` | k-stop |
| `packed` | Streamed E-A1 4-bit packed file (`packed-build`); a separate process loads it | packed rows | **full** histogram: every row, every distance level |
| `plain` | Mantis two-pass builder writing Plain/Tokens chunks (`build --layout plain`); separate heap-load query process | plain bitmaps | k-stop |
| `rrr` | The same builder and grouping with RRR encoding (`build --layout rrr`) | RRR bitmaps, decoded per block | k-stop |

**Matched comparisons (R5).** Each pair changes exactly one thing:
- `ck` vs `ck-stream`: the construction path only (same postings, same query kernel).
- `plain` vs `rrr`: the encoding only (same builder, grouping and query driver).
- `packed` vs the k-stop arms: **different required work.** `packed` computes all F+1 levels over every row; the k-stop arms stop after the cutoff level, though they still read every posting word once. Never present a `packed` vs `ck` speed ratio without this label.

The same reference rows, the same fixed 1,024 queries and the same `(k, F)` configurations (k ∈ {1, 10}, radius = all features) are used for every arm. All arms are single-threaded: `mantis_bench` has no dependencies and spawns no threads.

## 3. Inputs

Published release `w40full-r1` ([dataset contract](cesnet-shared.md#full-w40-retrieval-release-w40full-r1)):

| Size | Recipe URI | Recipe SHA-256 |
|---|---|---|
| 447,000 | `s3://cse542-g15/datasets/cesnet-tls22/v1/familiarity/fold0/w40full-r1/447000/recipe.json` | `a647a00a76e81f6b1e5e77fa6da2bed8ec32230233ff5bc76d40c3cc11e62768` |
| 1,000,000 | `…/w40full-r1/1000000/recipe.json` | `c7fac4cae40732b09dce04ed5c5967190d52fcc09ee3369ad4bfdfd261c68d5f` |
| 2,000,000 | `…/w40full-r1/2000000/recipe.json` | `082f38bdb03f6cbbe401db494deb1e75fe4ba715730ee73ca51fcd4221a6fbf8` |
| 5,000,000 | `…/w40full-r1/5000000/recipe.json` | `7331a3b277d9a6496d4e640803f5912c967e846eeba4a9ddb4fffc31adc8945e` |

The oracle of each size is the sum of its additive per-shard partials. `assemble.py` checks that sum against the manifest digest and writes `oracle-{A,B}.npy`. Oracle computation and every exactness check run **outside** timed regions (after the process that answered has exited).

## 4. Measurements and artifact schema

Each arm writes `<cell>/<arm>/record.json` with these fields:
- `arm`, `fs`, `rows`, `features`, `queries`, `ks`, `window`, `cap`, `wrap` and `index_file_bytes`.
- `phases.{build,query}`, each holding:
  - `status`: `ok`, `killed (SIGKILL: OOM or cap)`, `timeout` or `exit N`.
  - `exit_code`, `wall_s`, `cpu_s`, `user_s`, `system_s`, `minor_faults`, `major_faults`, `voluntary_switches`, `involuntary_switches` and `threads` (1). These come from `os.wait4` per process.
  - `max_rss_bytes`: valid on macOS only. On Linux `mantis_bench` resets the high-water mark between its phases, so use `VmHWM`.
  - `metrics`: every `key value` line `mantis_bench` prints (below).
- `exactness`: `exact`, the check that was applied and `mean_levels_through_cutoff`. The summary's `peak_mib` is the max per-phase `VmHWM` on Linux.

| Quantity | `mantis_bench` key(s) | Notes |
|---|---|---|
| Construction time | `build_ns` (+ Mantis `pass1_ns`, `pass2_ns`, `assemble_ns`) | `ck` adds `load_ns` (input decode) |
| Construction peak | `build_vmhwm_bytes` (Linux), `build_heap_peak_above_*_bytes` (allocator, all platforms) | |
| Logical / serialized size | `persistent_bytes` (Ck), `index_bytes` / `file_bytes`, `section_*_bytes` (Mantis components) | `index_file_bytes` is measured on disk |
| Load and ready-idle | `load_ns`, `load_heap_bytes`, `ready_vmrss_bytes`, `ready_rssanon_bytes`, `ready_rssfile_bytes` | natural ready state; no forced trim |
| Query phase | `query_vmhwm_bytes`, `query_heap_peak_above_*_bytes`, `working_bytes_model` (Mantis) | |
| Throughput / latency | `qps` (window calls), `window_p50_ms` / `window_p95_ms` (per call of `window` queries), `single_p50_ms` / `single_p95_ms` (**actual single-query calls**, sampled across the set) | a window's time divided by its size is never reported as single latency |
| Work | `kstop_levels` (measured levels examined) | k-stop arms |

**Work counters** (`work-counters/<size>-<fs>.json`, computed once per size and outside timed regions). These are exact properties of the data, not runtime counters:
- posting entries per query: the set bits a token-posting scan reads;
- logical bitmap words, V × ⌈N/64⌉;
- logical packed words, N × ⌈4F/64⌉;
- levels through the cutoff vs F+1;
- d1, k-th distance and tie-inclusive vote summaries;
- the exact-twin fraction.

Logical words are **not** measured DRAM traffic. RRR decodes the same logical words from compressed blocks; rank/select operations are not counted.

**Diagnostics (R7):**
- `host/counters-probe.json` records `perf` availability per event (cycles, instructions, LLC loads and misses, dTLB misses, branches and misses, context switches, page faults), the transparent-huge-page settings and `perf_event_paranoid`.
- `diag/*/perf` cells wrap each phase in `perf stat`, appending to `<arm>/perf-stat.csv`. They are skipped and recorded when no counter is available; virtualized flex instances may expose none. No bare-metal host is planned.
- `diag/*/reduced` repeats the cell without single-call sampling as an instrumentation-overhead control.
- Working-set sweeps are the size sweep itself plus FS-A vs FS-B.

## 5. Local verification (correctness and memory feasibility only)

**Environment.**
- Native **arm64** Linux containers in Colima on an Apple M2, one CPU each, with a hard 3 GiB cgroup cap (no swap).
- `mantis_bench` built from the committed source with no `RUSTFLAGS` (`53a1ae23…`).
- Inputs were **fetched back from S3 into fresh directories** and assembled, which re-verifies every object and the oracle sums.
- 64 fixed queries per arm (RRR: 16), window 32, 16 single calls, k ∈ {1, 10}.
- Exactness is checked after each answering process exits.

**Use of these numbers.** Memory structure (postings, file size, peaks) is a property of the algorithms and data and largely transfers across platforms. **Timings do not**: they are not the target platform, and the final comparison runs on native x86-64 EC2.

All 40 arm × size × feature-set cells are exact. Evidence: `experiments/cesnet-tls22/evidence/scal_local_20261129/` (`summary-main.json`, `summary-caps.json`, per-arm `record.json`, `work-counters.json`, `environment.json`).

| FS | Rows | Arm | Exact (queries) | Build s | Peak MiB | Ready RSS MiB | Postings / file MiB | Q/s (window 32) | Single p50 ms |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| A | 447,000 | ck | yes (64) | 0.057 | 20.6 | 17.0 | 5.5 | 2931.9 | 0.31 |
| A | 447,000 | ck-stream | yes (64) | 0.312 | 8.8 | 7.6 | 5.5 | 4277.4 | 0.22 |
| A | 447,000 | packed | yes (64) | 0.071 | 9.2 | 9.2 | 7.2 | 837.2 | 1.23 |
| A | 447,000 | plain | yes (64) | 0.088 | 9.7 | 7.5 | 5.5 | 2167.3 | 0.38 |
| A | 447,000 | rrr | yes (16) | 0.135 | 7.8 | 5.1 | 3.2 | 56.5 | 39.00 |
| A | 1,000,000 | ck | yes (64) | 0.077 | 43.8 | 35.4 | 12.3 | 2310.6 | 0.44 |
| A | 1,000,000 | ck-stream | yes (64) | 0.497 | 15.6 | 14.4 | 12.3 | 2300.2 | 0.43 |
| A | 1,000,000 | packed | yes (64) | 0.151 | 18.2 | 18.2 | 16.2 | 370.0 | 2.81 |
| A | 1,000,000 | plain | yes (64) | 0.156 | 19.6 | 14.7 | 12.7 | 1459.3 | 0.64 |
| A | 1,000,000 | rrr | yes (16) | 0.204 | 14.5 | 9.1 | 7.1 | 31.0 | 75.73 |
| A | 2,000,000 | ck | yes (64) | 0.159 | 85.8 | 26.6 | 24.6 | 1186.7 | 0.74 |
| A | 2,000,000 | ck-stream | yes (64) | 1.001 | 27.9 | 26.7 | 24.6 | 1193.7 | 0.74 |
| A | 2,000,000 | packed | yes (64) | 0.282 | 34.4 | 34.4 | 32.4 | 185.2 | 5.68 |
| A | 2,000,000 | plain | yes (64) | 0.331 | 37.2 | 27.4 | 25.3 | 748.3 | 1.24 |
| A | 2,000,000 | rrr | yes (16) | 0.396 | 26.6 | 16.2 | 14.2 | 15.6 | 152.02 |
| A | 5,000,000 | ck | yes (64) | 0.398 | 211.7 | 63.4 | 61.4 | 476.6 | 1.88 |
| A | 5,000,000 | ck-stream | yes (64) | 2.452 | 66.4 | 63.5 | 61.4 | 471.4 | 1.92 |
| A | 5,000,000 | packed | yes (64) | 0.646 | 83.1 | 83.1 | 81.1 | 74.9 | 13.74 |
| A | 5,000,000 | plain | yes (64) | 0.928 | 87.8 | 63.8 | 61.8 | 318.6 | 2.87 |
| A | 5,000,000 | rrr | yes (16) | 1.317 | 61.8 | 37.2 | 35.2 | 6.0 | 370.70 |
| B | 447,000 | ck | yes (64) | 0.193 | 95.6 | 28.1 | 26.0 | 677.3 | 1.26 |
| B | 447,000 | ck-stream | yes (64) | 1.457 | 34.9 | 28.2 | 26.0 | 594.4 | 1.61 |
| B | 447,000 | packed | yes (64) | 0.305 | 26.5 | 26.4 | 24.3 | 258.5 | 3.87 |
| B | 447,000 | plain | yes (64) | 0.487 | 31.4 | 28.4 | 26.3 | 438.1 | 3.98 |
| B | 447,000 | rrr | yes (16) | 1.01 | 23.5 | 17.9 | 15.8 | 8.8 | 226.80 |
| B | 1,000,000 | ck | yes (64) | 0.401 | 211.7 | 60.3 | 58.2 | 369.8 | 2.22 |
| B | 1,000,000 | ck-stream | yes (64) | 2.519 | 67.0 | 60.4 | 58.2 | 343.0 | 2.22 |
| B | 1,000,000 | packed | yes (64) | 0.504 | 56.6 | 56.5 | 54.4 | 158.9 | 6.47 |
| B | 1,000,000 | plain | yes (64) | 0.861 | 69.1 | 62.2 | 60.0 | 236.5 | 3.69 |
| B | 1,000,000 | rrr | yes (16) | 1.026 | 47.0 | 37.5 | 35.4 | 6.0 | 505.54 |
| B | 2,000,000 | ck | yes (64) | 0.806 | 421.5 | 118.5 | 116.4 | 181.2 | 5.03 |
| B | 2,000,000 | ck-stream | yes (64) | 5.312 | 125.2 | 118.6 | 116.4 | 183.4 | 4.27 |
| B | 2,000,000 | packed | yes (64) | 1.017 | 110.9 | 110.8 | 108.7 | 78.7 | 13.87 |
| B | 2,000,000 | plain | yes (64) | 1.627 | 136.0 | 122.2 | 120.1 | 132.4 | 7.18 |
| B | 2,000,000 | rrr | yes (16) | 2.084 | 89.4 | 73.0 | 70.8 | 3.0 | 988.99 |
| B | 5,000,000 | ck | yes (64) | 2.318 | 1050.9 | 293.0 | 290.9 | 72.2 | 12.80 |
| B | 5,000,000 | ck-stream | yes (64) | 13.287 | 299.8 | 293.1 | 290.9 | 44.6 | 14.94 |
| B | 5,000,000 | packed | yes (64) | 3.043 | 274.0 | 273.9 | 271.8 | 31.4 | 33.34 |
| B | 5,000,000 | plain | yes (64) | 4.874 | 332.5 | 294.9 | 292.7 | 43.2 | 24.22 |
| B | 5,000,000 | rrr | yes (16) | 6.077 | 216.9 | 178.3 | 176.2 | 1.2 | 2516.63 |

Local observations. These are hypotheses for EC2, except the memory structure:
- **Q1, peak memory:**
  - Streaming Ck removes Ck's construction peak. At 5M/FS-B it drops from 1,051 MiB to 300 MiB; the materialized peak is about 2× the decoded input matrix.
  - Streamed Ck then peaks *below* Mantis Plain (333 MiB) on equal-size postings (291 vs 293 MiB).
  - **Mantis Plain has no peak-memory advantage over a streamed conventional bitmap.** The earlier 447K Mt advantage was a construction-path effect.
  - Streaming costs construction time: 13.3 s vs 2.3 s at 5M/FS-B locally.
- **Q3, RRR:** RRR is 40% smaller on disk and 39% smaller at ready-idle than Plain (176 vs 293 MiB file, 178 vs 295 MiB RSS), with a 28% lower peak than streamed Ck. Its local answer rate is 30–50× lower.
- **Q4, packed:** packed has the smallest uncompressed index (272 MiB at 5M/FS-B), but it computes full histograms (different work).
- **Q2, scaling:** every arm's postings, file size and per-query time grow close to linearly in N, as expected for exact scans over all rows.

**Enforced caps.** Each arm phase ran alone in its own Docker cgroup (`--wrap`), with 16–32 queries (RRR 4–8). "OOM" means the kernel killed the phase (SIGKILL); it is a recorded outcome, not a harness error.

| Rows (FS-B) | Cap | ck | ck-stream | packed | plain | rrr |
|---:|---|---|---|---|---|---|
| 2,000,000 | 128MiB | OOM build/query | exact | exact | OOM query | exact |
| 2,000,000 | 256MiB | OOM build/query | exact | exact | exact | exact |
| 2,000,000 | 512MiB | exact | exact | exact | exact | exact |
| 5,000,000 | 256MiB | OOM build/query | OOM build/query | OOM query | OOM query | exact |
| 5,000,000 | 512MiB | OOM build/query | exact | exact | exact | exact |
| 5,000,000 | 1024MiB | OOM build/query | exact | exact | exact | exact |

- At 5M/FS-B, **RRR is the only arm that completes at 256 MiB**.
- Materialized Ck is killed even at 1 GiB. The EC2 sweep therefore adds 2 GiB rather than assume its feasibility point.
- Mantis Plain builds at 128 MiB (2M) but its query process does not fit there. Build feasibility and query feasibility differ.

**Other checks.**
- **x86-64 compatibility:** the pinned `linux/amd64` x86-64-v3 executable (`eca94058…`, built by `docker build -f Dockerfile.mantis-bench-amd64` from commit 0677124's Rust source) answered **exactly on all five arms** for FS-A and FS-B on a 600K reference under a standalone QEMU emulator. This is correctness only; its timings are meaningless.
- **Copilot's prior AMD64 run:** that container's debug suites (`streaming_tests`, `sha256::tests`, `kstop` 5/5, `port` 9/9) passed under AMD64 emulation. Its in-container release build then **hung** in cargo under QEMU (0% CPU, no `rustc`, over 2 h), so the planned 16-query release CLI comparison never ran there. The x86-64 check above replaces it.
- **Guest runner rehearsal:** `scal_guest.py --local-rehearsal` completed main and cap cells with rotated arm orders, all exact. Caps are labels only in that rehearsal; on EC2 `systemd-run --scope` enforces them, and the first EC2 cells will show it.
- **Harness, planning and configuration tests:** `tests.test_retrieval_scalability` (8) and the existing `tests.test_mantis_orchestration` and `tests.test_aws_contract` (20) pass.
- **Read-only launcher `preflight`:** it passes against AWS (identity, bucket, every recipe hash).

## 6. EC2 plan (one dedicated instance, sequential, unattended)

`configs/mantis-aws-scalability.yaml` uses `m7i-flex.large` (x86-64, 2 vCPU, 8 GiB), the same type and AMI as the verified 447K run, and builds with `-Ctarget-cpu=x86-64-v3`. It reuses the verified lifecycle:
- the launcher (`scripts/local/mantis_aws.py`), the cloud Lambda expiry and the guest poweroff timer;
- the user-data bootstrap;
- per-cell S3 checkpoints with `SHA256SUMS`, then `terminal.json`;
- `collect` and `cleanup`.

The only additions are a `kind: scalability` config, recipe-pinned inputs (`inputs/dataset-recipes.json`), the configured executable name and a per-phase `systemd-run --scope -p MemoryMax=… -p MemorySwapMax=0` wrapper.

| Block | Cells | Settings |
|---|---|---|
| R1/R2 backends × size | 4 sizes × {A, B} × 3 reps × 5 arms | window 200, warmup 64, 128 single calls, 1,000 queries = 5 full windows (RRR: first 200 = one full window; final evaluation 2026-11-30, previously 1,024 / 128); arm order rotated per rep |
| R3 memory feasibility | {2M, 5M} × B × caps {128, 256, 512, 1024, 2048} MiB × 5 arms | 64 queries (RRR 16). OOM, timeout and exit are kept as outcomes; no frontier is claimed beyond the tested caps |
| R4 batch size | 2M × {A, B} × windows {1, 8, 32, 200} × 5 arms | **800 queries for every arm, RRR included** (full windows for every window size; matched query set; previously 512 / RRR 64, which made RRR's w200 a single 64-query call), k ∈ {1, 10} |
| R5 mechanism isolation | contained in R1/R2 (`ck`/`ck-stream`, `plain`/`rrr`, `packed`/k-stop) | — |
| R7 diagnostics | 2M × B × {perf, reduced} × 5 arms | R1/R2 query plan (1,000; RRR 200). The final evaluation runs only `reduced`; `perf` is dropped (no `perf` under the scheduler) |

**Runtime and cost estimate.**
- **Method:** the estimate scales the verified EC2 447K rates (Ck FS-B ≈ 1.15 ms per query) linearly in N. It uses the conservative local cost ratios packed ≈ 2.2× Ck and RRR ≈ 77× Ck per query, and counts the uncounted exactness-cells pass.
- **Per block:** R1/R2 ≈ 65 min (B ≈ 50, A ≈ 13), R3 ≈ 10 min, R4 ≈ 8 min, R7 ≈ 2 min, and bootstrap, staging and work counters ≈ 12 min.
- **Total:** an expected **≈ 1.6 h**, under a hard **5 h** guest/cloud deadline.
- **Cost:**
  - Expected ≈ $0.18 compute + IPv4 + EBS, plus the $0.15 ancillary allowance.
  - The ceiling at the deadline is $0.67 (`preflight` estimate), against a $5 authorization.
  - Same-region S3 → EC2 transfer is $0.
  - Result storage is a few MB.
- **Assumption risk:** RRR scaling is the largest uncertainty. A 2× RRR miss adds about 40 minutes, still inside the deadline.

**Before launch (requires owner approval of this exact config):**

```bash
# 1. Commit everything; build the pinned executable from that commit.
MANTIS_CONFIG=configs/mantis-aws-scalability.yaml bash scripts/ec2/build/build-and-verify.sh "$PWD" results/scal-build/amd64
SHA=$(python3 -c 'import json;print(json.load(open("results/scal-build/amd64/build.json"))["executable_sha256"])')
A=scripts/local/mantis-aws-orchestrate.sh; PIN=(--build-manifest results/scal-build/amd64/build.json --expected-binary-sha "$SHA")
# 2. Read-only checks (also verifies every recipe hash in S3), then an EC2 dry run.
"$A" --profile cse542 --config configs/mantis-aws-scalability.yaml "${PIN[@]}" preflight
ID=mantis-scal-$(date -u +%Y%m%dT%H%M%SZ)
"$A" --profile cse542 --config configs/mantis-aws-scalability.yaml "${PIN[@]}" --run-id "$ID" dry-run
# 3. Only with approval: a copy of the config with run.launch_enabled: true, the expiry Lambda/role ARNs exported
#    as for the 447K run, then a detached launch; collect later.
"$A" --profile cse542 --config APPROVED.yaml "${PIN[@]}" --run-id "$ID" launch --authorized-run-id "$ID" --no-wait
"$A" --config APPROVED.yaml --run-id "$ID" collect        # verifies SHA256SUMS, then summarizes every cell
"$A" --config APPROVED.yaml --run-id "$ID" cleanup
```

`collect` downloads `output/`, verifies `terminal.json` and every `SHA256SUMS` entry, checks the run identity against the launch ledger, and writes `<collected>-summary.json` with one row per arm and cell. The local guest rehearsal (`scal_guest.py --local-rehearsal --dataset-root …`) exercises the same runner without S3 or systemd.

## 7. EC2 results

None yet. Add them here after an approved run: the collected summary, the cap grid and the counters probe.

## 8. Commands

```bash
S=experiments/cesnet-tls22/shared
python $S/repository.py fetch familiarity/fold0/w40full-r1/2000000 082f38bdb03f6cbbe401db494deb1e75fe4ba715730ee73ca51fcd4221a6fbf8 RECIPE
python $S/scalability.py cell --bench mantis_bench --recipe-dir RECIPE --rows 2000000 --work WORK --fs B \
  --out OUT --limit 64 --rrr-limit 16              # assembles (verified) then runs the five arms; exit 3 = inexact
python $S/scalability.py summarize OUT --json OUT/summary.json
python -m unittest tests.test_retrieval_scalability   # harness/plan/config checks (no binary)
```

## 9. Limitations

- **Workload scope:** one familiarity fold, one neutral class and static references. This is index-level evidence, not pipeline effectiveness; the pipeline adapter lives on `integration/retrieval-backends`.
- **Repetitions:** three on one instance, with rotation for order. They are not independent hosts. Shared page cache and frequency effects are possible.
- **RRR at large sizes:** the main cells use the first 128 queries only for RRR, because its decode cost makes 1,024 queries per repetition impractical at 5M. Exactness for RRR on all 1,024 queries is established at 447K (prior checkpoint).
- **Packed:** E-A1 loads the packed file onto the heap. Plain/RRR use heap mode; mmap is not measured.
- **Hardware counters** may be unavailable on the flex instance. The plan records that rather than substituting another host.
