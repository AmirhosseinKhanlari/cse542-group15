# Scheduler integration handoff (for the pipeline and retrieval workstreams)

Date 2026-11-29. Scheduler branch `infra/aws-pipeline-runner`; integration candidate `integration/final-candidate`
(worktree `../cse542-final-integration`: scheduler + `refactor/pipeline-ablation@ef152d9` +
`experiment/aws-mantis-bitmap-integration@5a4f87a`, merged without conflicts). Guide:
[aws-scheduler.md](../developer/aws-scheduler.md); launch package: `configs/final-experiments/` on the candidate.

## What your code must keep (and nothing else)

**Pipeline (`pipeline.bench`)**: `matrix|run PATH --export-jobs DIR` (`jobs.json`, per-cell `cell_id`, `runnable`,
`reasons`, `config_sha256`, `config` with `arm`, `family`, `execution.executor`); `matrix PATH --only CELL --results
DIR` producing `DIR/CELL/{run.json,snapshot.json}`; `verify CELL_DIR` (exit 0 iff valid); `aggregate ROOTS --out
DIR`. A refused cell must still write its refusal `run.json`. New arms, families, settings and commits need no
scheduler change.

**Specialized benchmarks** (`command` groups): a command that writes under `{results}` and exits 0 on success, and a
verify command that exits 0 iff the output is valid. Large intermediates belong in `{scratch}` (never uploaded).

## One change made in the pipeline (please keep it when you merge)

`pipeline/bench/__main__.py`: `matrix --only CELL` passes the full cell list to `run_matrix(..., only=...)`, so
B2r resolves its matched B3 sibling (previously `--only B2r-…` was always refused: "no unique B3 cell with the same
axes in this matrix"). Regression test: `tests/test_scheduler_pipeline.py`. Your M5 commits do not touch this file.

## Runtime facilities available to your experiments

| Need | How |
| --- | --- |
| Pinned pip packages (e.g. `faiss-cpu==1.12.0`, `pyspark==4.0.1`) | plan `environment.requirements` (exact `==` pins only); one venv per package set + Python version |
| Debian packages (e.g. `openjdk-17-jre-headless`, GNU `time`) | plan `environment.system_packages` (installed as root on EC2, versions recorded; part of the environment id) |
| Multi-node experiment (Spark master + workers, Rust shard servers) | `command` group with `nodes: N` and `member_command`; static gang of N workers for the whole attempt; placeholders `{primary_host}` `{rank}` `{worker_id}` `{node_count}` `{nodes_csv}`; members publish `ready.json` before the primary starts and are stopped when it reports; `sg-043ed1ba115c6fa1b` allows all traffic between members |
| Per-phase memory caps inside one job | `systemd-run --scope --slice={slice} -p MemoryMax=... --` (the job's envelope slice): phases stay inside the job's accounting, limits and cleanup |
| JVM / native children | the job slice contains every descendant; stopping it kills them; cgroup peak, CPU, I/O and pressure cover them |
| Hash-pinned data/models/binaries | inputs `recipe` (dataset repository), `files` (`SHA256SUMS` prefix), `object` (`elf_machine: X86-64`, `mode`) |

Not provided: the pipeline's `container` executor on workers (plans with container cells fail at submission), perf
counters, dynamic clusters.

## Open items per workstream

- **Pipeline:** B1d (Spark) is refused by the registry; once its Spark contract (faiss-cpu 1.12.0, pyspark 4.0.1,
  OpenJDK 17, `{primary_host}`) is committed, express it as a `command` gang group (or add a multi-node contract to
  `pipeline.bench`) and test it with a local gang (`tests/test_scheduler.py::test_dependencies_gang_and_static_pinning`
  shows the mechanics). Freeze `configs/bench/preregistration.yaml` for E03 final. Build and publish
  `cesnet-s0-train160k/400k` for the retraining-scale pilot.
- **Retrieval:** `experiment-inventory.json` is consumed unchanged by
  `configs/final-experiments/tools/retrieval_submission.py` (`--work` → `{scratch}`, `--out` → `{results}/out`,
  R3 wrappers gain `--slice={slice}`). Needed: the `mantis_bench` AMD64 build pinned by SHA. The uncommitted
  changes in your worktree at integration time are not in the candidate.

## Status after the final integration (2026-11-29)

`integration/final-candidate` now also contains `experiment/aws-mantis-bitmap-integration@17d07e2`,
`integration/retrieval-backends@4c838b9` and `refactor/pipeline-ablation@004e64d` (the B2r `--only` fix above is
kept). Resolved or changed since this handoff:
- **Retrieval:** the 44-job inventory converts unchanged; the converter escapes harness placeholders (`{arm_dir}`),
  gives jobs the whole worker CPU and verifies with `configs/final-experiments/tools/verify_retrieval_cell.py`. The
  scheduler no longer classifies a job `oom` when only a nested per-phase cap fired. Still needed: the AMD64
  `mantis_bench` build from the approved commit.
- **Pipeline:** B1d is implemented (Spark local mode or `SPARK_MASTER_URL`); its local mode runs as P1 `p1-m6.yaml`
  (pinned faiss-cpu/pyspark + OpenJDK 17). A multi-instance Spark run still needs a gang `command` wrapper around
  `pipeline.bench` (not built). The two `retrieval_backends.py` modules were split: the native adapter is
  `pipeline/kernel/retrieval_native.py`. The pre-registration is still draft.
