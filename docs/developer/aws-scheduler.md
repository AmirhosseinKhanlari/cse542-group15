# Unattended experiment scheduler on AWS (`scheduler/`)

**Status (2026-11-29):** implemented and verified locally (macOS processes, Linux systemd/cgroup v2 in an Ubuntu
24.04 VM, offline AWS lifecycle against a fake CLI) and with the AWS read-only preflight and `RunInstances --dry-run`.
**No EC2 instance has been launched with it yet**; the two-instance smoke test awaits approval
([launch package](../../configs/final-experiments/README.md)). Local simulation does not establish a working EC2
deployment.

Submit an approved experiment queue once, disconnect, collect verified results from S3 later. The scheduler is
independent of the algorithms: it drives the pinned pipeline only through its CLI contract and never imports
`pipeline`.

## Architecture

```
 Mac (operator)                         S3: s3://cse542-g15/results/pipeline_runner/<run id>/
  python -m scheduler.aws launch  ──►   deployment/settings.json   (deadline, workers, prices: fixed at launch)
  (then disconnect)                     queue/000001.json ─► plans/<sha>.json + code/<commit>.tar.gz
                                        workers/w1/inbox/<seq>.json  ◄── coordinator writes (create-only)
 EC2 coordinator (t3.small)  ◄──────►   reports/<job>/<k>.json       ◄── worker writes last (create-only)
 EC2 worker w1 (m7i-flex.large) ◄───►   attempts/<job>/<k>/files/... + SHA256SUMS
                                        verdicts/<job>/<k>.json      ◄── coordinator, after re-verifying every file
                                        output/plans/<sha>/{aggregate/,jobs.csv,summary.json,report.md,terminal.json}
                                        output/terminal.json         (written last; then control/stop.json)
 Expiry: one EventBridge Scheduler one-shot per instance ─► run-scoped Lambda (terminates only this run's tags)
         + guest poweroff timer (deadline + 1 min) + instance-initiated shutdown = terminate (volumes deleted)
```

S3 alone is enough: there is one writer per decision record (the coordinator assigns and decides, each worker
reports), every decision record is create-only (S3 conditional writes, `If-None-Match: *`), S3 is strongly
consistent for reads and listings, and every upload carries a SHA-256 checksum that S3 verifies. No database,
queue service, inbound port or SSH key is needed; instances need only the existing `cse542-ec2` profile (S3 get/
put/list on the bucket).

**Static topology.** The deployment record lists the workers; the coordinator assigns only to them. No discovery,
autoscaling, load balancing or coordinator replication. Each worker runs **one job at a time** (exclusive resources
for headline measurements).

**Two kinds of workers — do not confuse them:**

| | Experiment (scheduling) workers | Computational workers |
| --- | --- | --- |
| What | EC2 instances `w1..wN` that each run independent benchmark jobs | Processes or nodes cooperating inside **one** experiment |
| Example | three workers running three cells of a matrix in parallel | B1m `psi_aggregation.workers: 1/2/4` (a process pool inside one job); a Spark/Rust cluster for B1d or distributed retrieval |
| Scheduler role | assigns jobs, one per worker | for intra-job processes: nothing (the job's `cpus` and memory envelope bound them); for multi-node experiments: a **gang** (below) |

Parallel independent jobs are throughput, not distributed computation, and never measure scaling.

**Gangs (multi-node experiments).** A `command` group with `nodes: N` reserves N idle workers at once for the
whole attempt: rank 0 runs the job command, ranks 1..N-1 run `member_command` (e.g. a Spark worker or a Rust shard
server) in their own envelopes and are released when the primary reports. Commands get `{primary_host}`, `{rank}`,
`{worker_id}`, `{node_count}`, `{nodes_csv}` (private IPs) and `CSE542_RUNNER_*` variables; every job also gets `{scratch}` (large intermediates, never uploaded, deleted after the attempt).
Since 2026-11-30 every job environment also has `CSE542_RUNNER_STORE` (the run store URI) and the worker's
`AWS_REGION` / `AWS_DEFAULT_REGION`. Multi-host B1d stages its PSI store there for remote executors, because members do not share the
primary's disk ([aws-spark](aws-spark.md#pipeline-b1d-on-a-multi-host-gang-shard-input-2026-11-30)). The existing
`cse542-spark` security group allows all traffic between members. Each node's resources are recorded separately;
the primary waits until every member published `ready.json`. `pipeline.bench` itself has no multi-node contract yet
(B1d is refused by the pipeline), so pipeline matrices are single-node; a distributed experiment is a `command`
group until the pipeline provides one.

## Pipeline contract (what a future pipeline version must keep)

| Call | Used for |
| --- | --- |
| `python -m pipeline.bench matrix\|run PATH --export-jobs DIR` | plan building: `jobs.json` + one JSON per cell (`cell_id`, `runnable`, `reasons`, `config_sha256`, `config`) |
| `python -m pipeline.bench matrix PATH --only CELL --results DIR` | one job; the cell directory appears at `DIR/CELL/` with `run.json` and `snapshot.json` |
| `python -m pipeline.bench verify DIR/CELL` | exit 0 iff the record is schema-valid and every snapshot file matches |
| `python -m pipeline.bench aggregate ROOTS... --out DIR` | per-plan aggregation on the coordinator |

Anything the pinned pipeline refuses (planned arms, unmet pre-registration conditions, final runs before a frozen
pre-registration, B1d) is recorded as `refused` by the pipeline itself; the scheduler never enables or substitutes
arms. The only pipeline change made here: `matrix --only CELL` now resolves B2r's matched sibling among all matrix
cells (it refused B2r whenever `--only` was used; `tests/test_scheduler_pipeline.py`).

**Specialized executors** (`command` groups): `command` + `verify` (exit 0 = verified) + an explicit `id`, hashed
`config_files` and `repeats`. Use only for benchmarks outside `pipeline.bench` (native retrieval, Spark).

## Plans, identity and repetitions

`python -m scheduler plan SUBMISSION.yaml --out PLAN.json` builds a deterministic plan (no timestamps; same
submission and commit → same SHA-256). Submission format: docstring of `scheduler/plan.py`; example:
`configs/runner/smoke-plan.yaml`.

- **Job id** = `<cell id>.<hash>` over: resolved configuration hash, pinned commit, environment key (exact pip pins,
  Python version, Debian `system_packages`), input SHA-256s, resource limits, node count and member command, label,
  command and verify command.
- **Repetitions**: intentional repetitions are distinct jobs (`run.repeat` changes the pipeline cell id; `repeats`
  for command groups). **Attempts are retries**, never repetitions: attempt k of one job keeps its id.
- **Limits per job**: `defaults.limits`, group `limits`, `limits_by_arm`, probe overrides (`memory_mib`, `cpus`,
  `runtime_seconds`, optional `allowed_cpus`).
- **Inputs by manifest** (`scheduler/inputs.py`): `recipe` (the shared dataset repository's recipes:
  `s3://cse542-g15/datasets/cesnet-tls22/v1/...`, recipe SHA-256 pinned, every file checked), `files` (prefix with
  a pinned `SHA256SUMS`, e.g. a model artifact) or `object` (with optional `elf_machine: X86-64` or `AArch64` for
  native executables, checked by parsing the ELF header's `e_machine` in Python: the worker image has no binutils, and
  the earlier `readelf -h` call failed every staging attempt of `final-retrieval-202611300247`). Destinations lie
  under `results/` so the checkout stays clean.
- **Order**: plan order, or `order: {mode: interleave, seed: S}` (seeded, dependency-safe). `waves` express
  dependencies; a dependent job gets its dependencies' verified results hydrated first.
- **Unsupported configurations fail at submission**: unknown arms/families (the pipeline's export fails), pipeline
  executors the workers do not provide (`supported_executors`, default `[local]`), unpinned requirements, unknown
  inputs, plan-level settings/deadlines.

## Execution, limits and failure handling

| Outcome | Meaning | Retried by default |
| --- | --- | --- |
| `verified` | pipeline `complete` + `verify` on the worker, and re-verified on the coordinator after downloading every file | — |
| `refused` | the pipeline refused the cell | no |
| `failed` / `crashed` | failed run record / exited without one | no |
| `oom` / `timeout` | job envelope memory or runtime limit | no (never with different limits) |
| `infrastructure` | staging, environment, hydration or a worker restart mid-attempt | yes (`retry_on`) |
| `corrupt` | evidence missing or checksum mismatch | yes |
| `lost` | worker heartbeats stopped, it exited, or no report by the attempt deadline | yes |

Every attempt keeps its evidence (`attempts/<job>/<k>/`), including partial cell directories. `expect`ed
outcomes (probes, expected refusals) are recorded as met or unmet.

**Envelopes** (`scheduler/limits.py`): on EC2, a transient systemd **slice** per job carries the limits
(`MemoryMax`, `MemorySwapMax=0`, `CPUQuota`, optional `AllowedCPUs`); the job runs as a service inside it with
`RuntimeMaxSec` and `OOMPolicy=continue` (the kernel kills the offending process; the bench runner survives and
writes a failed `run.json`; the slice's `memory.events oom_kill` marks the job `oom`). The slice contains every
descendant (Python, JVM, native children) **and** any `systemd-run --scope --slice={slice}` phase the job starts
(the retrieval harness's per-arm caps), so accounting, limits and cleanup cover them. A job is `oom` only when its
**own** envelope limit fired: the slice's `memory.events` is hierarchical and also counts a process killed by a
nested phase's lower cap (a recorded R3 outcome), so the classification uses `memory.events.local` `oom` (or
systemd's `oom-kill` result for the job service) and records the other kills as `nested_oom_kills` (verified in the
systemd 255 VM; kernels without `.local` count every kill, as before). At the end the slice is
stopped, which kills anything left behind (recorded as `leftover_pids_killed_at_end`). Which process the kernel
kills on OOM depends on sizes: if it is the bench runner itself, the attempt keeps logs and envelope records but no
`run.json` (seen in the local smoke probe). On
macOS/tests: a watchdog (sampled tree RSS, process-group timeout), recorded as `hard: false`.

**Recovery.** The coordinator derives every decision from S3 each loop; a restarted coordinator continues exactly
(`control/incarnations/`). A restarted worker reports its interrupted attempt as `infrastructure`. A lost worker is
detected by heartbeat staleness (or its attempt deadline) and the job moves to another worker. `resume_from: [run
URIs]` (or `--resume-from`) imports verified attempts of identical job ids from earlier runs on the same worker instance types (re-verified, not re-executed); failures are
never imported. Queued plans that share a job id run it once.

**Deadline and spending.** Fixed at launch in `deployment/settings.json` (create-only): plans cannot carry settings,
deadlines or budgets. A job is assigned only if `runtime limit + attempt allowance` fits before `deadline −
finalize reserve`; otherwise it is `not_run_deadline`. Maximum spend = cluster hourly price × (runtime + grace) +
ancillary allowance, checked by preflight against `max_cost_usd`.

**Termination.** When the queue drains (after `idle_shutdown_seconds`), on cancel (`control/cancel.json`), or at
the deadline: the coordinator finalizes every plan, writes `output/terminal.json`, publishes `control/stop.json`,
waits for worker byes; every process exits 0, the guest script uploads its log and powers off (terminate; root
volume deleted). Backstops: workers exit if the coordinator is silent for 20 min; guest poweroff timer at deadline +
1 min; per-instance cloud expiry at deadline + 5 min; `max_restarts` per instance.

## Measurements recorded per job

All in `attempts/<job>/<k>/files/logs/` (`job-envelope.json`, `job-envelope.json.samples.jsonl`, `job-outcome.json`)
and summarized in the report, `jobs.csv` and `summary.json`. Missing values are marked unavailable, never zero.

| Area | Recorded | Source / exactness |
| --- | --- | --- |
| Timing | assigned / picked-up / execution start-end / finished (UTC), monotonic intervals, environment, staging, hydration, gang wait, execution, upload, verification latency; pipeline phase walls from `run.json` | scheduler clocks; cross-host differences rely on chrony (offsets recorded) |
| CPU | cgroup `usage/user/system_usec`, `nr_periods`, `nr_throttled`, `throttled_usec`, `cpu.max`, `cpuset.cpus.effective`, CPU pressure; host steal and context switches; child rusage (voluntary/involuntary switches) | cgroup v2 (exact) |
| Memory | `memory.peak` (exact job peak), `memory.current`, `memory.stat` (anon, file, shmem, file_mapped, pgfault, pgmajfault), `memory.events` (oom, oom_kill), swap limit/current, memory pressure; per-process VmHWM and page faults at the boundaries; PSS every 10 samples | cgroup v2; process figures are never summed into cluster memory |
| I/O, network | cgroup `io.stat` (physical read/write bytes and ops), I/O pressure; host `/proc/net/dev` bytes/packets; ENA `*_allowance_exceeded` | host counters are host-wide and labeled so |
| Samples | per group `instrumentation`: L0 boundary snapshots only, L1 (default) 1 s samples + PSS every 10, L2 0.1 s + PSS every sample; memory/CPU/IO/pressure/steal/network | the sampler runs inside the job cgroup (its cost is included); the level is part of the job identity |
| Cache | `warm: no page-cache eviction was performed` | no global cache drops, ever |
| Host / AWS | instance id/type, AMI, AZ, lifecycle (on-demand/spot), placement group, private IP, CPU model/flags (popcnt, AVX2, AVX-512)/topology (`lscpu`), memory, block devices, OS/kernel/systemd, Python and `pip freeze` hash, Debian package versions; launch ledger with prices, EBS type/size/IOPS/throughput | IMDSv2; launcher config |
| Pipeline | everything in `run.json` (quality, throughput, latency, memory, ingestion, PSI, retraining, validation decisions) | unchanged pipeline records |

Uploaded results: the full cell directory per attempt, verified by checksums; live (unverified) copies of logs and
samples every `checkpoint_seconds` under `attempts/<job>/<k>/live/`. Under sudden instance loss, an attempt keeps
only its live copies; the coordinator records it as `lost`.

## Local verification

```sh
python -m unittest tests.test_scheduler tests.test_scheduler_aws tests.test_scheduler_pipeline   # runner venv
colima ssh -- sh -c "cd $PWD && sudo python3 tests/linux/systemd_limits_check.py ~/data/pipeline-runner/check"
colima ssh -- sh -c "cd $PWD && sudo python3 tests/linux/systemd_deployment_check.py"
python -m scheduler local configs/runner/smoke-plan.yaml --root ~/data/pipeline-runner/local-runs/NEW \
  --python ~/data/pipeline-runner/venv-mac/bin/python --settings configs/runner/local-settings.yaml
```

Results are recorded in [the launch package README](../../configs/final-experiments/README.md#verification).

## Commands

Local: `python -m scheduler {plan,deploy,submit,coordinator,worker,status,cancel,collect,local}` (see
`scheduler/__main__.py`). AWS: `python -m scheduler.aws --config CFG --run-id ID {estimate,preflight,dry-run,
expiry-setup,launch,submit,status,cancel,collect,cleanup}`. The complete runbook with exact commands is in
[`configs/final-experiments/README.md`](../../configs/final-experiments/README.md).
