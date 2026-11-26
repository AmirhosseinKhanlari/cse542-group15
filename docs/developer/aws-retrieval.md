# Exact flow retrieval on AWS: EC2 subset and fixed memory budgets

Sections 2-3 of the [AWS handoff](../plans/flow-retrieval-agent-handoff.md), on one EC2 instance, reusing the
existing implementations (`pipeline/flow_retrieval.py`) and the existing `trial` command
(`experiments/benchmark_flow_retrieval.py`) unchanged. The handoff puts this after the PSI baseline
([Spark guide](aws-spark.md#distributed-psi-on-the-development-workload-handoff-section-1)). Owner: Wenjun. Status:
implemented and tested locally on a synthetic stand-in workload; the transferred workload arrived on 2026-11-25
and a fresh `verify` in the sandbox produced a certificate identical to the sender's (all six sizes, score digests
and work counts). Not yet run on EC2. The completed Mac matrix (54/54) is not
repeated.

**Bounded brute force (added 2026-11-26).** Kalvin's `BoundedBruteForce` and its memory study
([local evaluation](bounded-brute-force.md)) concluded that it should be the primary exact-retrieval baseline on
AWS, with the original brute force as a control and inverted/color as comparison arms, and noted that exact
build/query phase peaks need Linux (`/proc/self/clear_refs`, unavailable on the Mac). The EC2 run therefore adds,
unchanged, his `experiments/brute_memory_benchmark.py` plans with his repeats, and adds `bounded` (default block
sizes 32 / 2048 / 4096) as a fourth arm of the scaled verification and the memory budgets.

## What a run does

`scripts/aws_retrieval_bench.sh` on one m7i-flex.large (2 vCPU, 8 GiB), in a venv with the handoff's pinned
`experiments/requirements-flow-retrieval.txt` (Python 3.12, numpy 1.26.4), one numeric thread:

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
