# Retrieval final milestone report (2026-11-29)

This is the final retrieval-development milestone. It adds no new algorithms. Nothing was pushed or merged, no EC2 resource was provisioned, and no final experiment was launched.

## Commits

| Branch | Commit | Content |
|---|---|---|
| `experiment/aws-mantis-bitmap-integration` | `0677124` | Full-W40 nested 447K–5M preparation, additive per-shard oracle, release-scoped repository, independent dataset checker |
| | `ac3416b` | Five-backend harness (`scalability.py`), guest runner (`scal_guest.py`), `kind: scalability` in the existing detached AWS lifecycle, `mantis_bench` amd64 build |
| | `5a4f87a` | Experiment inventory; recipe staging compatible with the scheduler |
| | (this commit) | Local verification evidence, published URIs, documentation |
| `integration/retrieval-backends` (worktree `../cse542-retrieval-integration`, based on `refactor/pipeline-ablation@6c67e4e`) | `9721b25`, `4c838b9` | Pipeline adapter (`pipeline/kernel/retrieval_backends.py`), backend config, R-family matrix, tests, docs |

## Backend availability

| Backend | Exact | Standalone harness | Pipeline adapter | EC2 config |
|---|---|---|---|---|
| Ck, materialized | yes | `ck` | — (Ck streams in the adapter) | yes |
| Ck, streamed | yes | `ck-stream` | `bitmap_kstop` (rebuilt each call) | yes |
| Packed brute force (full histogram) | yes | `packed` | `packed` | yes |
| Mantis Plain/Tokens | yes | `plain` | `mantis_plain` | yes |
| Mantis RRR/Tokens | yes | `rrr` | `mantis_rrr`; `rrr_classes` for R4 | yes |
| FAISS exact | — | — | not provided here (owned by the FAISS integration) | — |
| HST1 TCP as an adapter transport | — | — | no: one coordinator session per worker | — |

## Datasets

**Eligible history.** The complete W40 CSV members of the H days hold 46,507,013 flows. After excluding held-out APPs (12,099,280) and every prior XS-sample content match (921,760), **33,932,973 eligible historical rows** remain. All requested sizes are available as real data: 447,000 / 1,000,000 / 2,000,000 / 5,000,000. No size is unavailable.

**Gates and checks.**
- All 3,288,868 XS H-day rows were found in the CSV with identical frozen bins.
- The APP mapping is a bijection that covers all 47 held-out codes.
- **The CSV `ID` differs from the XS `ID`**, so the join is by content (DATASET.md corrected).
- A first run **failed closed** on four unmapped APP names. They occur in no XS code, so they are provably not held out (53 rows, labelled APP = −1). The log is kept.

| Rows | Recipe URI (`s3://cse542-g15/datasets/cesnet-tls22/v1/familiarity/fold0/w40full-r1/<rows>/recipe.json`) | Recipe SHA-256 |
|---:|---|---|
| 447,000 | `…/447000/recipe.json` | `a647a00a76e81f6b1e5e77fa6da2bed8ec32230233ff5bc76d40c3cc11e62768` |
| 1,000,000 | `…/1000000/recipe.json` | `c7fac4cae40732b09dce04ed5c5967190d52fcc09ee3369ad4bfdfd261c68d5f` |
| 2,000,000 | `…/2000000/recipe.json` | `082f38bdb03f6cbbe401db494deb1e75fe4ba715730ee73ca51fcd4221a6fbf8` |
| 5,000,000 | `…/5000000/recipe.json` | `7331a3b277d9a6496d4e640803f5912c967e846eeba4a9ddb4fffc31adc8945e` |

The dataset manifest SHA-256, file hashes, partitions and provenance are in each recipe and in [cesnet-shared](cesnet-shared.md#full-w40-retrieval-release-w40full-r1).

**Verification.**
- Every size was fetched back from S3 into fresh directories, every object re-hashed, and the assembled oracle sum matched the manifest digest.
- `check_dataset.py` (independent of the preparation code) passes on both the prepared directory and the S3 copy.
- The base partial oracles equal the archived independent 447K oracles.

**Storage.** The release adds 856 MB in 103 objects: about $0.02/month. Raw data was not uploaded.

## Correctness

| Check | Result |
|---|---|
| Local five arms, 447K/1M/2M/5M × FS-A/B (arm64 Linux, native) | 40/40 exact (64 queries; RRR 16), votes k ∈ {1, 10}; packed full histogram; k-stop cells through the cutoff with zero suffix |
| Prior checkpoint, 447K, all 1,024 queries (macOS) | 5 arms × 2 feature sets exact (Copilot); single calls equal window answers |
| x86-64-v3 executable (`eca94058…`) under emulation, 600K | 5 arms × FS-A/B exact (correctness only) |
| Capped runs, 2M/5M FS-B | every phase either exact or a recorded SIGKILL |
| Pipeline adapter (`tests.test_retrieval_backends`, 16 tests including the boundary tests) | all five backends pass `verify_against_oracle` with missing and out-of-vocabulary queries; fail-closed paths covered; through the unchanged `Coordinator`, all backends give an identical signal trace equal to the oracle |
| Harness, plan and config (`tests.test_retrieval_scalability`, 8) plus existing orchestration (20) | pass |
| Launcher `preflight` (read-only AWS) | passes; every recipe hash checked in S3 |
| Copilot's QEMU AMD64 release CLI check | **not completed**: cargo hung under emulation after its debug suites had passed (kstop 5/5, port 9/9, streaming, sha256). Its container `4a86ff5f4a77` is still idle; stopping it was blocked by the permission classifier. Replaced by the x86-64 check above |

## Engineering measurements (local, arm64 Linux; memory structure only, not a ranking)

At 5M/FS-B:

| Arm | Peak MiB | Ready RSS MiB | Postings / file MiB | Notes |
|---|---:|---:|---:|---|
| `ck` | 1,051 | 293 | 291 | peak = decoded input matrix |
| `ck-stream` | 300 | 293 | 291 | build 13.3 s vs 2.3 s |
| `packed` | 274 | 274 | 272 | full histogram |
| `plain` | 333 | 295 | 293 | no peak advantage over `ck-stream` |
| `rrr` | 217 | 178 | 176 | 30–50× lower local answer rate than Plain |

**Under enforced caps at 5M/FS-B:**
- At 256 MiB only RRR completes.
- At 512 MiB every arm except materialized Ck completes.
- Materialized Ck is killed even at 1 GiB.

The full tables are in [retrieval-scalability](retrieval-scalability.md#5-local-verification-correctness-and-memory-feasibility-only).

## Final experiment configurations

| Experiment | Where | Status |
|---|---|---|
| R1 backend comparison, R2 size scalability, R3 memory feasibility, R4 batch size and k, R5 mechanism isolation, R7 diagnostics | `configs/mantis-aws-scalability.yaml` (one dedicated `m7i-flex.large`, sequential, detached) and `experiments/cesnet-tls22/shared/experiment-inventory.json` (44 jobs for the scheduler) | ready; `launch_enabled: false` pending approval |
| R6 pipeline integration | `integration/retrieval-backends`: `configs/retrieval/backends.yaml`, `configs/bench/matrices/r-retrieval-backend-100k.yaml` | registry refuses the R arms (the M6 monitor and `retrieval_calibration` do not exist); no retraining is enabled |

**Budget.** Expected about 1.6 h on EC2, about $0.18 plus the $0.15 allowance. The hard limit is 5 h and $0.67 (`preflight`). The largest uncertainty is RRR scaling.

**Runtime requirements.**
- Linux x86-64 with cgroup v2 and systemd (for the per-phase caps), Python 3.12 (`requirements-guest.txt`: numpy, boto3, PyYAML), the AWS CLI and optionally `perf`.
- `mantis_bench` is single-threaded and uses only the Rust standard library. It is built by `MANTIS_CONFIG=configs/mantis-aws-scalability.yaml scripts/ec2/build/build-and-verify.sh` (rustc 1.100.0, `-Ctarget-cpu=x86-64-v3`, pinned base image).

## Measurement artifact schema

- One `record.json` per arm and cell. It holds `phases.{build,query}` with status, exit code, wall/CPU/user/system time, minor/major faults, context switches, threads, and every `mantis_bench` metric (build/load times, per-phase VmHWM/RSS/RssAnon/RssFile, allocator peaks, persistent and file bytes, Mantis section bytes, qps, window and single-call p50/p95, k-stop levels). It also records `exactness`.
- `work-counters.json`: data-derived posting entries, logical words, levels vs F+1, d1/k-th distance and vote summaries.
- `environment.json`, `host/counters-probe.json` and the run-level `run.json`, `summary.json`, `SHA256SUMS` and `terminal.json`.
- Full definitions: [retrieval-scalability §4](retrieval-scalability.md#4-measurements-and-artifact-schema).

## Limitations and open items

- No x86-64 performance numbers exist yet. Local timings are not evidence.
- RRR main cells use 128 queries per repetition. Full 1,024-query RRR exactness is established at 447K only.
- The per-phase `systemd-run --scope` cap has not run on EC2 yet; the first cells will confirm it. Docker caps were verified locally.
- Hardware counters on `m7i-flex` are unknown; the probe records them, and perf cells are skipped if none are available.
- The pipeline's Ck in the CLI adapter rebuilds per call. A persistent online Ck needs a multi-session worker (not implemented).
- Retrieval in the pipeline stays refused until the familiarity monitor and its calibration exist. The 447K–5M exactness shows backend correctness, not end-to-end effectiveness.

## Commands

```bash
# Verify the dataset locally and run one bounded cell
S=experiments/cesnet-tls22/shared; export AWS_PROFILE=cse542 AWS_REGION=us-east-2
python $S/repository.py fetch familiarity/fold0/w40full-r1/2000000 082f38bdb03f6cbbe401db494deb1e75fe4ba715730ee73ca51fcd4221a6fbf8 R2M
python $S/scalability.py cell --bench mantis_bench --recipe-dir R2M --rows 2000000 --work W --fs B --out OUT --limit 64 --rrr-limit 16
python -m unittest tests.test_retrieval_scalability tests.test_mantis_orchestration tests.test_aws_contract
# Pipeline adapter (in ../cse542-retrieval-integration)
MANTIS_BENCH=<path>/mantis_bench python -m unittest tests.test_retrieval_backends tests.test_retrieval_boundary
# EC2: build, preflight, dry-run, then the approved detached launch — see retrieval-scalability.md section 6
```
