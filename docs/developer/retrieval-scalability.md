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

See section 7 for the results table; the commands are in section 8.

## 6. EC2 plan (one dedicated instance, sequential, unattended)

`configs/mantis-aws-scalability.yaml` uses `m7i-flex.large` (x86-64, 2 vCPU, 8 GiB), the same type and AMI as the verified 447K run, and builds with `-Ctarget-cpu=x86-64-v3`. It reuses the verified lifecycle:
- the launcher (`scripts/local/mantis_aws.py`), the cloud Lambda expiry and the guest poweroff timer;
- the user-data bootstrap;
- per-cell S3 checkpoints with `SHA256SUMS`, then `terminal.json`;
- `collect` and `cleanup`.

The only additions are a `kind: scalability` config, recipe-pinned inputs (`inputs/dataset-recipes.json`), the configured executable name and a per-phase `systemd-run --scope -p MemoryMax=… -p MemorySwapMax=0` wrapper.

| Block | Cells | Settings |
|---|---|---|
| R1/R2 backends × size | 4 sizes × {A, B} × 3 reps × 5 arms | window 200, warmup 64, 128 single calls, 1,024 queries (RRR: first 128); arm order rotated per rep |
| R3 memory feasibility | {2M, 5M} × B × caps {128, 256, 512, 1024} MiB × 5 arms | 64 queries (RRR 16). OOM, timeout and exit are kept as outcomes; no frontier is claimed beyond the tested caps |
| R4 batch size | 2M × {A, B} × windows {1, 8, 32, 200} × 5 arms | 512 queries (RRR 64), k ∈ {1, 10} |
| R5 mechanism isolation | contained in R1/R2 (`ck`/`ck-stream`, `plain`/`rrr`, `packed`/k-stop) | — |
| R7 diagnostics | 2M × B × {perf, reduced} × 5 arms | 256 queries (RRR 32) |

**Runtime and cost estimate.**
- **Method:** the estimate scales the verified EC2 447K rates (Ck FS-B ≈ 1.15 ms per query) linearly in N. It uses the conservative local cost ratios packed ≈ 2.2× Ck and RRR ≈ 77× Ck per query, and counts the uncounted exactness-cells pass.
- **Per block:** R1/R2 ≈ 65 min (B ≈ 50, A ≈ 13), R3 ≈ 8 min, R4 ≈ 8 min, R7 ≈ 2 min, and bootstrap, staging and work counters ≈ 12 min.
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

## 7. Results

Section 7 holds the local verification results; EC2 results will be added after an approved run.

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
