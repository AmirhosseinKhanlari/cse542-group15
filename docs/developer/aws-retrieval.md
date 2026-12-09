# Exact flow retrieval on AWS: EC2 subset and fixed memory budgets

Sections 2-3 of the [AWS handoff](../plans/flow-retrieval-agent-handoff.md), on one EC2 instance, reusing the
existing implementations (`pipeline/flow_retrieval.py`) and the existing `trial` command
(`experiments/benchmark_flow_retrieval.py`) unchanged. The handoff puts this after the PSI baseline
([Spark guide](aws-spark.md#distributed-psi-on-the-development-workload-handoff-section-1)). Owner: Wenjun. Status:
implemented and tested locally on a synthetic stand-in workload; the transferred workload arrived on 2026-11-25
and a fresh `verify` in the sandbox produced a certificate identical to the sender's (all six sizes, score digests
and work counts). **Run on EC2 on 2026-11-26** ([results](#ec2-results-2026-11-26-instance-spark-1126-1635), $0.17).
The completed Mac matrix (54/54) is not repeated.

**Bounded brute force (added to the EC2 run on 2026-11-26).** Ralf Pacia implemented `BoundedBruteForce`
and added its initial benchmark harness and tests (`da4c2ce`). Kalvin Liang Wu ran the
[local Mac memory study](bounded-brute-force.md) (`d0fc0fc`), which recommended bounded brute force as the
primary exact-retrieval baseline, with original brute force as a control and inverted/color as comparison
arms. The study noted that exact build/query phase peaks require Linux (`/proc/self/clear_refs`).
Wenjun Fan integrated and ran the existing `experiments/brute_memory_benchmark.py` plans on EC2 using
the Mac study's repeat settings, and evaluated `bounded` (default block sizes 32 / 2048 / 4096) as a fourth
arm in the scaled exactness and cgroup memory-cap comparisons (`d4718d2`, `be6f8e6`).

## What a run does

`scripts/aws_retrieval_bench.sh` on one m7i-flex.large (2 vCPU, 8 GiB), in a venv with the handoff's pinned
the locked core environment (`uv.lock`; formerly `configs/archive/environments/requirements-flow-retrieval.txt`; Python 3.12, numpy 1.26.4), one numeric thread:

1. Downloads the transferred workload and checks the handoff's SHA-256 values (`workload.npz` `2f85c844…`,
   `verified.json` `b028b41c…`).
2. Runs `benchmark_flow_retrieval verify` afresh in a copy without the sender's certificate (all six sizes,
   three methods, the 1,000-row novelty oracle).
3. **EC2 subset** (`retrieval_scaling subset`): requires the receiving `verified.json` to equal the sender's
   (workload digest, per-size score digests and work counts), then runs the existing `trial` for 1,000 and
   30,000 rows × brute / inverted / color × 3 repeats in the handoff's rotated order, checks all 18 JSON/NPZ
   pairs against the certificate (score digest, artifact size) and writes `subset/summary.json`.
4. **A load for the memory test** (`retrieval_scaling verify`): the 30,000-row layouts are at most 7 MB, far
   below any useful cap, and no larger approved real reference exists yet. So the verified 30,000-row
   reference is replicated K = 1, 2, 4, 8, 16, 32 times (up to 960,000 rows) as named copies with unique row
   positions, queries unchanged. At every K all four methods (brute, bounded, inverted, color) must give
   identical scores, equal to the 30,000-row scores (copies cannot change a maximum). Synthetic systems load,
   labelled as such.
5. **Bounded brute force plans** (`experiments.brute_memory_benchmark run`, unchanged, one fresh single-thread
   process per trial, exact-score check against the certificate): `main` (6 sizes × brute / bounded / inverted
   / color × 3 repeats), `diagnose` (tracemalloc and `malloc_trim` at 4,000, 16,000, 30,000 rows, 1 repeat),
   `batch` (query-call sizes 1 / 200 / 2,000 / 16,000, 2 repeats), `scale` (copies ×1, 2, 4, 8 with 2,000
   queries, 2 repeats, 1,024 MiB watchdog) and `chunks` (17 block/chunk settings, 2 repeats). On Linux each
   trial records the **exact** kernel RSS high-water mark of the build and of the query phase, which the Mac run
   could only sample. `--memory-plans` selects plans (`none` skips them).
6. **Fixed memory budgets** (`retrieval_scaling budget`), predeclared: 256, 512, 1,024 and 2,048 MiB per
   process. Each trial runs in its own cgroup v2 scope (`systemd-run --scope -p MemoryMax=B -p
   MemorySwapMax=0`); the trial reads back `memory.max` and `memory.swap.max` and refuses to run unless they
   equal the budget and zero, and records `memory.peak` (the enforced usage) separately from the process RSS
   and the layout bytes. Same workload, block sizes and scoring for all layouts; 200 queries; one trial per
   budget, method and K; the host admission check (4.5 GiB available) is unchanged and reported separately.
   A trial killed by the limit or raising `MemoryError` is recorded as over budget and larger K for that
   method are skipped. Reported: the largest verified reference each method completes under each cap, its
   peak RSS and cgroup peak, and its queries/s. Four methods, bounded included.
7. Optional (`--scaled-timing`): three timed repeats per K with 2,000 queries.

Results are synced to S3 after every step and every 5 minutes, so a run cut short keeps what it finished (the
lesson of the [lost PSI attempt](aws-spark.md#distributed-psi-on-the-development-workload-handoff-section-1)).

Results go to `s3://cse542-g15/results/retrieval/<tag>_<instance>_<UTC time>/`: `subset/` (18 trial JSON and
NPZ files, `summary.json`), `memory_<plan>/` and `memory_<plan>.log` (per-trial JSON, `summary.json`,
`summary.md` of each bounded brute-force plan), `scaled_verified.json`, `budget/` (trial JSON, `summary.json`), `summary.md` (`scripts/retrieval_summary.py`),
`instance.json` (uptime and cost), `host.txt` (`lscpu`, memory, kernel), `pip-freeze.txt`, `run.log`.

## Input

The compact workload `results/flow_retrieval_workload_extended_20261125/` (`workload.npz`, `workload.json`,
`verified.json`, about 5 MiB) exists only on the sender's machine; the regeneration path needs the sender's
staged shards and `windows.json`, which must not be rebuilt from the shared raw dataset. Once received,
upload it once:

```sh
aws s3 cp --recursive flow_retrieval_workload_extended_20261125/ \
    s3://cse542-g15/inputs/retrieval/flow_retrieval_workload_extended_20261125/
```

## Running it

From CloudShell, in a clone of the branch (see [Spark on AWS](aws-spark.md#running-it) for publishing the
bundle):

```sh
scripts/aws_spark_cluster.sh up 0 --hours 3 --script aws_retrieval_bench.sh --autorun "--tag retrieval"
```

One instance, no Spark workers; it powers off when done (hard limit 3 h with `--hours 3`). Options after
`--autorun`: `--subset-only`, `--factors 1,2,4,8,16,32` (keep 1, 2, 4, 8 for the `scale` plan),
`--budgets 256,512,1024,2048`, `--budget-queries 200`, `--memory-plans main,diagnose,batch,scale,chunks`,
`--scaled-timing`, `--queries 2000`, `--tag NAME`. Afterwards:

```sh
aws s3 sync s3://cse542-g15/results/retrieval/<run> results/retrieval/<run>
python3 scripts/retrieval_summary.py results/retrieval/<run>
```

**Estimate:** verification about 5 minutes, the 18-trial subset about 10 minutes, scaled verification about
10 minutes, the five bounded brute-force plans about 45 minutes (scaled from Kalvin's Mac timings), budgets about
20 minutes, plus setup: about 1.5-2 h of one m7i-flex.large, **about $0.15-0.20**.

## EC2 results (2026-11-26, instance `spark-1126-1635`)

One m7i-flex.large (2 vCPU, 8 GiB), us-east-2, Linux 7.0 (AWS kernel), Python 3.12.3, NumPy 1.26.4, one numeric
thread, commit `d4718d2`, default options (`--tag retrieval`). 1.62 h, **$0.16 EC2 + $0.01 EBS**. Results:
`s3://cse542-g15/results/retrieval/retrieval_m7i-flex.large_20261126_163809/`; the summary is copied to
[`results/retrieval/retrieval_m7i-flex.large_20261126_163809/summary.md`](../../results/retrieval/retrieval_m7i-flex.large_20261126_163809/summary.md).

**Correctness.** Unit tests passed on the instance; both handoff hashes matched; the fresh EC2 `verify` gave a
certificate identical to the sender's; all 18 subset trials matched it (score digest and artifact size); the
scaled verification gave identical scores for brute, bounded, inverted and color at every K up to 960,000 rows;
every trial of the five bounded brute-force plans is marked exact. Each budget trial ran under read-back cgroup
limits (`MemoryMax` equal to the budget, swap 0); every failure is a kill by the limit (exit status -9).

**Subset (handoff section 2), real reference prefixes, 16,000 archived queries, median of 3:**

| Rows | Method | Queries/s | Single-row p50 / p95 ms | Build ms | Resident bytes |
| ---: | --- | ---: | --- | ---: | ---: |
| 1,000 | brute | 50,020 | 0.096 / 0.117 | 0.9 | 32,228 |
| 1,000 | inverted | 2,773 | 0.372 / 0.424 | 2.4 | 229,504 |
| 1,000 | color | 3,529 | 0.294 / 0.332 | 2.5 | 184,904 |
| 30,000 | brute | 1,717 | 1.375 / 1.577 | 26.0 | 960,228 |
| 30,000 | inverted | 237 | 4.273 / 5.200 | 48.3 | 6,841,504 |
| 30,000 | color | 316 | 3.190 / 3.712 | 52.5 | 5,603,972 |

The ordering of the Mac matrix holds on EC2: packed brute force is 7.2× faster than the inverted index and 5.4×
faster than color classes at 30,000 rows, with a resident layout 7.1× and 5.8× smaller.

**Fixed memory budgets (handoff section 3), cgroup v2, 200 queries, replicated 30,000-row reference:**

| Budget | brute | bounded | inverted | color |
| ---: | ---: | ---: | ---: | ---: |
| 256 MiB | 120,000 | **≥ 960,000** | 240,000 | 240,000 |
| 512 MiB | 240,000 | **≥ 960,000** | 480,000 | 480,000 |
| 1,024 MiB | 480,000 | ≥ 960,000 | ≥ 960,000 | ≥ 960,000 |
| 2,048 MiB | ≥ 960,000 | ≥ 960,000 | ≥ 960,000 | ≥ 960,000 |

Largest reference completed (≥: the largest tested, 960,000 rows, completed). cgroup peak at 960,000 rows: bounded
200 MiB, inverted 733, color 734, brute 1,513 MiB. Queries/s at 960,000 rows: bounded 53-57, brute 55 (2,048 MiB
only), color 10, inverted 7.

**Exact Linux phase peaks (Wenjun's EC2 evaluation, `experiments/brute_memory_benchmark.py`, real workload):**

| Measure | brute | bounded (default b32 / c2048 / k4096) |
| --- | ---: | ---: |
| Build peak RSS, 30,000 rows (`main`, 3 repeats) | 88.2 MiB | 49.1 MiB |
| Python build allocations, 30,000 rows (`diagnose`, tracemalloc) | 43.3 MiB | 6.9 MiB (6.0-6.9 at 4,000-30,000) |
| Build peak RSS, 240,000 rows (`scale`) | 411.4 MiB | 78.5 MiB |
| Build time, 240,000 rows | 202 ms | 105 ms |
| Query increment, one 16,000-query call (`batch`) | 23.8 MiB | 0.2 MiB |
| Queries/s, 30,000 rows, 200-row calls (`main`) | 1,692 | 1,635 |
| Queries/s, 240,000 rows (`scale`) | 200 | 223 |
| Single-row p50, 30,000 rows (`main`) | 1.39 ms | 1.21 ms |

**Findings**

1. **Bounded brute force removes the construction peak without losing speed.** On Linux, where the kernel's
   high-water mark is exact, the original brute force's build peak grows with the reference (88 MiB at 30,000
   rows, 411 MiB at 240,000) while the bounded build's Python allocations stay at about 7 MiB at every size. The
   resident layout is identical (32 bytes per row), scores are exact, and throughput is within 4% at 30,000 rows
   and 11% higher at 240,000; building is about twice as fast. This confirms Kalvin's sampled Mac result (90 vs
   489 MiB at 240,000 rows) with exact numbers.
2. **Under a fixed memory budget it is the only method that never failed.** With 256 MiB it completed the
   largest tested reference (960,000 rows, 200 MiB cgroup peak): 8× the rows of the original brute force and 4×
   those of the inverted index and color classes. At 960,000 rows it is also the fastest method that fits (53-57
   queries/s against 7-10 for the indexes). The original brute force runs out first at every budget, as the code
   predicted: its scratch (about 1.4 KiB per row) dwarfs its 32-byte layout.
3. **It also bounds query memory.** One call with all 16,000 queries adds 23.8 MiB to the original brute force
   and 0.2 MiB to the bounded one.
4. **Block settings.** The default (32-row query blocks, 2,048-row reference chunks, 4,096-row packing slices) is
   among the fastest of the 17 settings in `chunks`. Larger reference chunks give lower single-query latency
   (0.55 ms at 32,768) at the cost of 15-62 MiB query memory; 256-row chunks raise it to 7 ms; a 512-row packing
   slice lowers the build peak further (43.9 vs 49.1 MiB) at equal throughput, and a 32,768-row slice brings
   back the original peak (89.2 MiB).
5. **The indexes keep their footprint advantage only against the original brute force.** Inverted and color
   indexes are 5-7× larger and 5-8× slower than packed brute force at every size; they fit larger references
   than the original brute force under 256-1,024 MiB only because of its build scratch.

**Limitations.** Beyond 30,000 rows the reference is exact copies of the real one (synthetic system load);
larger approved real references do not exist. Budget trials use 200 queries and one trial per cell; the largest
reference tested is 960,000 rows, so the bounded method's limit under 256 MiB was not reached. cgroup peaks
include the interpreter and the replicated input arrays, not just the retrieval layout. One instance type and
one run; the subset timings compare with each other, not with the Mac table.

## Expectations to test, from the code (not results)

- Packed brute force keeps 32 bytes per reference row, the indexes about 228 bytes (57 uint32 postings). But
  `_pack` builds a padded `rows × 64` uint64 matrix and a shifted copy before reducing it, about 1 KiB of
  temporary memory per row, so under a fixed cap brute force may run out **first** although its final layout is
  the smallest. This is the current implementation's construction scratch, not a property of exhaustive search.
  `BoundedBruteForce` packs in 4,096-row slices, so it should fit the largest K under every cap that holds its
  final layout (Kalvin's Mac `scale` plan: 90 MiB sampled peak at 240,000 rows against 489 MiB for brute).
- Under exact copies the color classes keep their structure, so their saving relative to the conventional
  index should stay near the 30,000-row value.

## Limitations

- Larger **real** references (approved reference-role rows beyond 30,000) are blocked: the runner's sizes and
  workload builder are fixed and no such artifact has been approved. The replicated load is synthetic and says
  nothing about retrieval on more independent traffic, apps or sessions.
- Budget trials use the first 200 archived queries; the subset uses all 16,000.
- One instance type, one run: compare EC2 numbers with each other, not with the Mac table.
- cgroup memory includes page cache charged to the process; the local fallback (`--enforce rlimit`) limits
  virtual address space and is only for testing.
