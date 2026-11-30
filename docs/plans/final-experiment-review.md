# Independent final-experiment review (for the integration agent)

**Reviewed:** `integration/final-candidate` @ `fdb0c6a`, clean tree. It contains `61232e7` (pipeline freeze), `17d07e2`
(retrieval) and `4c838b9` (native adapters).

This was a read-only review: no repository file was changed and no AWS call was made. Runtime figures are the
inventory's laptop sizing rates (`configs/bench/final/inventory.json` `rates_used`), not results. Recompute them with
`scheduler.aws estimate` after regenerating.

---

## 1. Verdict

- **Systems matrix (E1–E4, E6, E7, R1–R4): scientifically sufficient after three configuration fixes.** Without them we
  would have to rerun later on fresh instances:
  - (a) E3 has no best-sequential baseline, so pre-binning cannot be separated from parallelism.
  - (b) RRR's R4 batch-size points are mislabelled.
  - (c) There is no EC2 positive control for job-level `oom`.
- **E5 (effectiveness): valid with one correction at freeze.** B4u and B4 are exposed to post-update suspension
  asymmetrically (§5). Expect B3 vs B2r (timing) to be low-powered on S0, and report an inconclusive result as such.
- **Launch:**
  - `p0-retrieval` can start **now**: it does not use the XS file.
  - Pipeline P0 needs the XS upload, with fixes (a) and (c) committed.
  - `final-retraining` needs the freeze.
  - No architectural change is required.

| Issue | Type | Blocks | Fix |
|---|---|---|---|
| Raw XS HDF5 not in S3 (`xs-raw`, every pipeline submission) | Deployment | All pipeline deployments, not retrieval | Upload, create-only, SHA-256 `b8292b40…0fdd` |
| E3 has no `inline` offline-bins baseline | Methodological | E3 speedup and efficiency claims | Config (§7.3) |
| R4 RRR `--rrr-limit 64` < `--window 200` | Measurement validity | RRR batch-size curve | Config (§7.2) |
| No EC2 `oom` positive control | Verification | Classification only: raw `memory.events` are recorded anyway | Config probe (§7.4) |
| Gate-arm suspension asymmetry | Methodological | B4 vs B4u | Config at freeze (§5) |
| Pre-registration is draft; `configs/final-experiments/preregistration.md` says 200 flows, `base.yaml` 1,000 | Decision | `final-retraining` | Freeze (§5) |
| vCPU quota: ≈38 vCPU if retrieval, systems, aggregation and retraining run together | Deployment check | Concurrency only | Check quota `L-1216C47A` |
| Self-referencing security group | Deployment | P2 gangs only | Owner approval |
| CP-lower suspension, native backends in the pipeline, B1k/B5 | Not implemented / not admitted | — | Stay out of scope |

---

## 2. Gemini recommendation audit

| # | Recommendation | Verdict | Reason and evidence | Action |
|---|---|---|---|---|
| 1 | Keep E1 and amortization | **Accept** | `e1-ingestion` runs 4 strategies × 5 reps on w1 with a trace-digest gate. The first-use build is recorded in `offline.workload_build`; amortization is computed in `experiments/derive_metrics.py` | None. Caveat: after the first build on a worker, raw HDF5 reads are probably page-cache warm. Check per-job `io.stat` rbytes and call the result "warm decode cost" |
| 2 | Keep E2b; verify EC2 OOM | **Modify** | OOM verification is an experiment-level check, not a deployment blocker. `memory.events`/`oom_kill` (`scheduler/jobexec.py`) and `status.phases.*.oom_killed` are recorded regardless. The smoke probe never fired (235 MiB peak under a 256 MiB cap) | Add an `expect: oom` probe (§7.4). The R3 caps also produce nested kernel kills on EC2 |
| 3 | Isolate online from offline binning in E3 | **Accept (modified)** | `e3-aggregation-mergeable.yaml` runs `executor: process` only. In M5 run 1 (`docs/plans/psi-aggregation-integration.md` §8), sequential inline bins were already 1.8× (500) and 2.2× (5,000) faster than B1. Process bins with 4 workers at 5,000 was 4.25× faster than B1 but only ≈2.0× faster than inline bins | New `e3-aggregation-inline.yaml` (§7.3) |
| 4 | Keep E4 as passive-FAISS overhead | **Accept** | R0 vs Rk(faiss), REF 160K, 5 reps on w2. FAISS is **not** in the 447K–5M native benchmark (`experiments/cesnet-tls22/shared/experiment-inventory.json` `not_provided.faiss_exact`), so no FAISS-vs-native comparison exists anywhere | None; state this in the report |
| 5 | Retain static E4b | **Modify** | Only FAISS can run (12 of 48 cells). 40 × 4,096 (≈76 MB) is a deterministic `ModelBudgetError`: a post-fit pickle-size check (`pipeline/kernel/training.py:94`), recorded as a refusal. `run.repeat` repeats one seed, so capacity effects cannot be compared with seed noise. The 1,024 MiB cap is likely not binding (160K refit peak 618 MiB; forests ≤ ≈38 MB) | `model.seed: [42,43,44]` instead of `run.repeat`; backend `[faiss]` (P1, §7.8) |
| 6 | Prioritize E5 after freeze | **Accept (modified)** | E5 needs no P0 result, only the freeze and XS. Two design fixes go into the freeze (§5) | Launch `final-retraining` as soon as it is frozen, quota permitting |
| 7 | Reduce redundant E6/E7 retraining cells | **Accept (modified)** | Five configurations appear twice (`inventory.json` `config_sha256`). Job ids include the matrix path (`scheduler/plan.py:127-134`), so both copies run (list below the table) | Restrict both retraining-scale matrices to 400K (§7.7). Keep E7's L1 cell: it is the same-worker control for L2, and it stops being a duplicate once §5's gate setting applies |
| 8 | Promote R4 to P0 | **Accept (modified)** | 8 jobs, ≈20 min, and the only retrieval batch-size evidence. But `mantis_bench` steps windows over the first `--limit` queries and allows a partial last window (`rust/flow_index/src/bin/mantis_bench.rs:204-227`). RRR's `w200` is therefore one 64-query call, and its `w32` is two calls | `--rrr-limit 200`, then append R4 to the P0 retrieval deployment (§7.2) |
| 9 | Promote a minimal multi-instance Spark run | **Reject as essential; run if time permits** | Genuine multi-host EC2 evidence already exists (`docs/developer/aws-spark.md`): 1–4 worker hosts, exact. D4 was 2.2× faster than sequential at x10 with 71% efficiency at 4 workers; the dev workload reached 85–97% efficiency cold. But it was the **earlier Android workload** (57 features, synthetic x10). On CESNET, B1d per batch costs ≈0.5 s of framework against 8–13 ms of counting (M6), so a per-batch online cluster is predictably slower. The gang path has never run on EC2 and needs a new SG | P2-minimal subset (§3, §7.9); cite the earlier runs as earlier-dataset evidence |
| 10 | Reduce R7 | **Accept** | R7-perf needs `perf`, which has no probe under the scheduler; R7-reduced is 1 job | Drop R7-perf; R7-reduced optional |
| 11 | Check the contract supports all figures without reruns | **Accept** | Checked `configs/bench/metrics.yaml`, the `frozen.py` quality record, `scheduler/jobexec.py` and the retrieval `record.json`. No runtime instrumentation is missing beyond the three config items | Offline items in §4 |

**Duplicate configurations (item 7):**
- `e6-retraining-scale` 160K reps 0–2 = `e6-scalability` B3 1M (`B3-ff0e7cff7525`, `B3-493d1d49b589`, `B3-6c62a221c891`).
  Same worker (w3), same results root.
- `e4b-fixed-memory-retraining` 160K rep 0 = `e2-memory-budget` B3@1024 (`B3-b314a87a2450`).
- `e7-diagnostics-retraining` L1 = `e5-retraining-s0` B4 seed 42 (`B4-566a3a2ff973`).

---

## 3. Final experiment matrix

"nh" means worker node-hours. Every comparison stays within one worker unless stated otherwise.

### Must run tonight (P0)

| Experiment (config) | Comparison | Hypothesis | Required controls | Metrics | Priority | Readiness | Est. |
|---|---|---|---|---|---|---|---|
| R1/R2 (`submissions/p0-retrieval.yaml`, 24) | ck, ck-stream, packed, plain, rrr × 447K/1M/2M/5M × FS-A/B × 3 reps | Costs grow ≈ linearly in N. Construction path (ck vs ck-stream) and encoding (plain vs rrr) trade peak and resident memory against time | Same references and fixed queries, 1 thread, one instance, rotated arm order, exactness checked after the process exits. `packed` computes a full histogram: label it as different work | `build_ns`, build VmHWM, `index_file_bytes`, ready RSS, query VmHWM, `qps`, single p50/p95, `kstop_levels`, work counters | P0 | **Ready now** (no XS) | ≈65 min |
| R3 (same submission, 10) | Per-phase caps 128–2,048 MiB at 2M/5M FS-B | Build and query feasibility differ by backend | systemd scope cap per phase; exact-or-killed verify | Phase status, `nested_oom_kills`, VmHWM | P0 | Ready now | ≈10 min |
| R4 (`p1-retrieval.yaml`, moved into the P0 deployment, 8) | Windows 1/8/32/200 at 2M FS-A/B | Batching amortizes per-query cost differently by backend | RRR answers ≥ 200 queries | `qps`, window p50 | P0 (promoted) | After `--rrr-limit 200` | ≈20 min |
| E1 `e1-ingestion` (20, w1) | 4 ingestion strategies | Materialization cuts online read cost; the build amortizes | Identical trace digest; same model sha | Read span, throughput, p50/p95, load s, build s/bytes, `io.stat` | P0 | After XS | 0.76 nh |
| E2b `e2-memory-budget` B0/B1 (12) + OOM probe (w1) | Caps 192–1,024 MiB | Each arm has a lowest workable cap; monitoring adds little | `memory.max` = cap (`memory_budget_enforced`); workload and model pre-staged by E1 (plan order) | Completion/OOM, `memory.events`, anon/file, reclaim, throughput | P0 | After XS + probe | ≈0.5 nh |
| E4 `e4-retrieval-baseline` + `e4-retrieval` faiss (10, w2) | R0 vs Rk(faiss), REF 160K | Passive exact familiarity costs time and memory and never changes predictions | Same workload, model and PSI; familiarity not in the alarm rule | Query/kernel/convert/extract s, throughput, index bytes, build s, peak; identical predictions | P0 | After XS | ≈1.3 nh |
| E6 `e6-scalability` B0/B1 (18, w3) | STREAM 250K / 1M / 4M | Online cost is linear; memory stays bounded | Same TRAIN-160K model | Throughput, latency, peak, RssAnon slope, build cost | P0 | After XS. The 4M build has never run: check the first cell's `offline.workload_build` | ≈1.0 nh |
| E7 `e7-diagnostics` (20, w3) | L0 vs L1 (B0, B1) | Negligible overhead, identical traces | Everything else fixed | Throughput, latency, CPU, trace digest | P0 | After XS | 0.79 nh |
| E3 `e3-aggregation-baselines` (20) + `-mergeable` (60) + **new `-inline`** (10). w1 = batch 500, w2 = batch 5,000 (c7i.2xlarge) | B0, B1, B1m inline-bins, B1m process {memory, bins} × {1, 2, 4} | Mergeable PSI is exact; offline binning is the main gain; workers pay only with bins at large batches | 5 CPUs, 4 partitions, same windows; bitwise PSI vs B1 (`experiments/m5_psi_summary.py`) | Monitor ms/batch, map wall, slowest compute, reduce+PSI, comm+sync, payload, cgroup CPU per 1k flows, process-tree peak | P0 | After XS + inline matrix | ≈4.1 nh |

### P0 effectiveness (after the freeze; independent of the P0 results)

| Experiment | Comparison | Hypothesis | Required controls | Metrics | Priority | Readiness | Est. |
|---|---|---|---|---|---|---|---|
| E5 `e5-trigger-s0` (9) | B3 vs B2r vs B2 × seeds 42–44 | Drift timing beats matched-random timing | Same artifact per seed, label plan, delay and cooldown; B2r runs after B3; `suspend` | Paired Δmacro-F1/accuracy, attempts, deployments, suspension batch, fit/stall s | P0-eff | After freeze | ≈0.8 nh |
| E5 `e5-retraining-s0` (9) | B0 vs B4u vs B4 × seeds | The gate avoids harmful deployments, net of withheld labels | B4u and B4 both `continue` (§5); same 30% withheld | As above, plus gate reasons | P0-eff | After freeze + `set` | ≈0.7 nh |
| E5 `e5-retraining-s1` (25) + `e5-gate-s1` (10) | S1 folds 0–4. B0, B2 and B-orc always run; B3, B2r, B4u and B4 only where admitted | Retraining recovers after the injected onset; B-orc bounds it | Per-fold admission at run time (fold 0 fails) | Δ vs B0 before/after onset, known vs novel classes, admission outcomes | P0-eff | After freeze | ≈2.8 nh |
| Retraining systems cells | `e2-memory-budget` B3/B4 (12), `e6-scalability` B3 (9), `e6-retraining-scale` 400K (3), `e4b-fixed-memory-retraining` 400K (3), `e7-diagnostics-retraining` (2) | Refit memory and time vs TRAIN size and caps | Caps verified. 400K at 1,024 MiB is a near-limit case (pilot anon peak 975 MiB) | Fit s, peaks, OOM, stall share, L2 evidence | P0-eff | After freeze + dedupe | ≈2.6 nh |

### Run if time and resources permit (P1, in this order)

| Experiment | Comparison | Note | Readiness | Est. |
|---|---|---|---|---|
| `e3-aggregation-spark-local`, trimmed to 12: 5,000 × cores 1/2/4 × 3 reps; 500 × cores 4 × 3 reps | B1d local vs B1/B1m | Queue it in the **same `final-aggregation` deployment**, after P0, so it shares instances with B1/B1m. It confirms the ≈0.5 s/batch overhead on EC2 | Ready | ≈1.6 nh |
| `e2-label-store` (10) | Memory vs disk label store | Self-contained on one worker | Ready | 0.38 nh |
| `e4b-fixed-memory`: faiss × 4 capacities × seeds 42–44 (12, 1,024 MiB) | Capacity vs macro-F1 and model bytes | 40 × 4,096 records a `ModelBudgetError`. Label the result "whole-job feasibility" | After the §7.8 edit | 2.6 nh |
| B0 at TRAIN 400K × seeds (3, new `e4c-train-size-b0.yaml`) | TRAIN 400K vs 160K (the `e5-retraining-s0` B0 cells) | Training data is the knob whose memory scale (≈2.1 KiB/row) matches retrieval savings; forest size is capped at 64 MiB | Config only | 0.2 nh |
| P2-minimal `e3-aggregation-spark-cluster`: 2 gangs (batch 5,000 × workers 1 and 3, rep 0); reps 1–2 only if they verify | 1 vs 3 executor hosts | Cross-host exactness, per-batch overhead, per-node CPU, memory and network | Needs the self-referencing SG; never run on EC2 | ≈0.6–1.8 nh |
| Extra B2r timing seeds (6 B3 + 6 B2r) | Distribution of random timings | Only if the team wants more than one random draw per model seed | Config only | ≈1.1 nh |

**Optional diagnostics:**
- R7-reduced (1 job).
- E05 scheduler-sampler overhead: skip.

**Scientifically blocked (keep refused):**
- E4/E4b native backends (25 + 36 cells): `mantis_bench` runs as one process per batch, reloading the index and
  rebuilding Ck, so its costs are not comparable.
- B1k and B5 (`retrieval_calibration: not_run`).
- S1 alarm-triggered arms on folds that fail admission, and their B2r.
- R7-perf.
- The APP task (≈129 MB model > 64 MiB budget).
- Any FAISS-vs-native ranking, and any measured end-to-end memory reallocation.

**Start order:**
1. `p0-retrieval` with R4 appended: now.
2. XS upload: now, in parallel.
3. `final-systems-p0` and `final-aggregation` (P0 + inline + trimmed Spark local), once XS is verified in S3.
4. `final-retraining`, once frozen.
5. P1 systems (E2a, E4b, B0-400K) as a new two-worker deployment.
6. P2.

Steps 1–3 use 30 vCPU including the coordinators; retraining adds 8. If the quota is 32, start retraining when
`final-systems-p0` finishes.

---

## 4. Measurement gap audit

**Classification of the essential measurements** (only the last two rows are inappropriate for the intended claims):

| Measurement | Status | Source |
|---|---|---|
| Throughput | Recorded (closed loop) | `online.throughput_flows_per_second` |
| Batch latency p50/p95/p99 | Recorded; p99 valid only with ≥ 1,000 batches | `online.latency_ms`; event `start_s`/`end_s` |
| Stage time | Recorded | `online.critical_path_seconds` (spans do not overlap within a batch). The B1m/B1d internals in `adaptation.drift.aggregation` overlap: never sum them |
| Offline build and index cost | Recorded | `offline.*`; `retrieval.backend` build s; `mantis_bench` `build_ns` |
| Amortization and break-even | Derivable | `derive_metrics.py` amortizes per `workload_id`. Break-even = build s ÷ (raw − materialized read s per run) |
| CPU and utilization | Recorded / derivable | `online.steady.{cpu,cgroup_cpu}_seconds`; scheduler `cpu.stat` including throttling. Utilization = cgroup CPU ÷ (wall × cpus) |
| Memory peaks and trajectories | Recorded | Online-process, sampled-tree and cgroup peaks; scheduler exact `memory.peak` and samples; per-batch RssAnon (L1) |
| Cgroup limits and OOM | Recorded; EC2 `oom` classification unverified | `memory.max`, `cpu.max`, `memory.events(.local)`, `status.phases.*.oom_killed` |
| Disk I/O | Recorded, physical block I/O only | Cgroup `io.stat` (page-cache hits are invisible) |
| Network I/O | Host-wide only | `/proc/net/dev` deltas (one job per worker, plus agent traffic); Spark shuffle bytes; B1m payload bytes |
| Worker compute, communication, Spark overhead | Recorded / derivable | `adaptation.drift.aggregation(.spark)`. Overhead = map wall − slowest partition compute, plus start-up/teardown |
| Speedup and efficiency | Derivable | Needs the join in O2 |
| RF size and training capacity | Recorded | `memory.classifier`, `offline.model_train`, `memory.retraining` |
| Accuracy, macro P/R/F1, per day | Recorded | `quality.evaluation_only`, `quality.per_day` |
| Per-class metrics and confusion | Recorded / derivable | `confusion_evaluation_only.npy` |
| Paired CIs | Derivable | `predictions.npy` + `row_uid.npy` + workload labels |
| Attempts, deployments, stalls, labels, suspension | Recorded | `adaptation.update_log`, `update_opportunities`, `labels_*`, `suspension` |
| Model versions and reproducibility | Recorded | `reproducibility.*`, `published_models`, `snapshot.json` |
| Partial and failed runs | Recorded | `status.*`, `flows.{scheduled,processed,unfinished}`, scheduler outcomes, retrieval phase status |
| Instrumentation overhead | Recorded | E7 L0/L1 for B0/B1. L1/L2 for B4 is n = 1, so it is weak |
| Production queueing latency | **Not appropriate** | Closed loop: queueing is 0 by construction |
| Simultaneous cluster memory peak | **Not appropriate** | Per-node peaks are asynchronous: report them per node, never summed |

**Launch-critical gaps (configuration, before launch):**
- **G1.** E3 has no best-sequential cells (inline bins). Without them, speedup vs B1 mixes pre-binning with
  parallelism, and process-1 includes IPC and start-up.
- **G2.** RRR window coverage. In R4, RRR's `w200` is one 64-query call. In R1/R2, RRR's "window 200" is a single
  128-query call.
- **G3.** No positive control for EC2 job-level `oom`.

**Offline analysis (tomorrow; every input is already recorded):**
- **O1.** Paired between-arm differences with CIs (§5 plan). `derive_metrics.py` only gives a per-cell, unpaired
  batch-bootstrap accuracy CI and a point macro-F1.
- **O2.** E3 speedup join. `derive_metrics.py` groups on `(matrix, axes)`, which never matches B1
  (`e3-aggregation-baselines`) with B1m (`e3-aggregation-mergeable`). Join on workload id and repeat, with baselines B1
  and inline bins; efficiency = speedup ÷ workers.
- **O3.** Suppress p99 below 1,000 batches. The 5,000-flow workloads have 200 batches; `derive_metrics.py` prints p99
  regardless.
- **O4.** In R1/R2, the window p95 is the max of 5–6 calls (`mantis_bench.rs:132-140`). Use `qps` for throughput and
  single-call p50/p95 (128 calls) for latency.
- **O5.** Amortization: include each worker's first-use cell in the analyzed roots; otherwise report NA, not 0.
- **O6.** Per-class metrics; gate reasons split into "insufficient evidence" vs "judged and rejected"; count of
  harmful deployments.
- **O7.** Spark cluster runs: report node-hours and total vCPUs, and per-node peaks separately.

---

## 5. Final pre-registration recommendation

Set `status: frozen` and `frozen_on: <UTC date of the freeze commit>` in `configs/bench/preregistration.yaml`.

| Register key | Value | Implementation key |
|---|---|---|
| `primary_task` | CATEGORY (21 classes); APP excluded | `model.task` |
| `final_scale` | TRAIN 160K; STREAM 1M cap; 500-flow batches. 400K only in the retraining-scale cells | `roles.TRAIN.cap`, `roles.STREAM.cap`, `batches.flows` |
| `label_budget_per_batch` | 25 of 500 (5% of flows); one fixed label plan (seed 20261128) | `labels.per_batch`, `labels.seed` (workload) |
| `label_eligible_fraction` | 0.5. The other half is evaluation-only and never labelled | `roles.STREAM.eligible_fraction` |
| `label_delay_batches` | 0.25 synthetic day (≈71 batches at 1M) | `labels.delay_days` |
| Validation share | 0.3 of released labels | `labels.validation_fraction` |
| `cooldown_batches`, `cooldown_after` | 0.5 day (≈143 batches); `attempt` | `retraining.cooldown_days`, `retraining.cooldown_after` |
| Drift (`drift_alpha`, `drift_q_feat`, `drift_confidence`, `drift_calibration_windows`) | 0.05, 0.99, 0.8; 200 windows, one CAL day each, seed 0. Freeze the M3 rule and **drop the "one pre-registered alternative"**: evaluating it now would look like an attempt to admit S1 | `drift.*` |
| `drift_flag_rate` | Neutral: the flag signal is held at 0, so its α/3 share is unused | — |
| `drift_admission` (initial) | HOLD-null point rate ≤ 1.5 × α = 7.5%, enforced for `purpose: final` | `retraining.admission.holdout_null_max_factor: 1.5` |
| Suspension (trigger family and all non-gate retraining cells) | `suspend`, point estimate | `retraining.admission.on_recalibration_failure: suspend` (base) |
| Suspension (gate family: `e5-retraining-s0`, `e5-gate-s1`) | `continue` (rationale below) | Matrix `set:` (§7.7) |
| Gate criteria | Δmacro-F1 ≥ 0.01, and the 90% one-sided cluster-bootstrap lower bound > 0 (1,000 resamples); class-recall loss ≤ 0.05 on classes with ≥ 30 flows; evidence ≥ 1,000 flows and ≥ 10 clusters; cluster = origin batch | `validation.criteria.*` |
| `random_matched` | count = B3's realized `updates_attempted`; min gap = cooldown; seed 0. That is **one timing draw per model seed**: say so in the register, or add the optional seeds | `retraining.random_matched.*` (`registry.py:49`) |
| `evaluation_partitions` | TRAIN Oct 4/5/6/9; CAL Oct 7/10; HOLD Oct 8 (null half for calibration checks, sel half as reference); STREAM Oct 11–17. Metrics only on STREAM evaluation-only rows | Workload `roles` |
| `classifier_budget` | 64 MiB per model version; 20 trees × 2,048 leaves, n_jobs 1. In E5, memory is measured under the 4 GiB job envelope, not enforced; caps are swept only in E2b (192–1,024 MiB) | `model.max_model_bytes: 67108864` |
| `repetitions` | 5 for headline systems comparisons; 3 for E6, E4b and Spark; seeds 42–44 for S0 effectiveness; 1 seed × 5 folds for S1 | Matrix axes |
| `quality_margins` | Non-inferiority margin −0.01 macro-F1 (decision rule below) | — |
| `conditions.retrieval_calibration` | `not_run` (unchanged) | — |

### Suspension rule: point estimate vs Clopper–Pearson (exact binomial, n = 200 windows)

| Rule | Suspends when | P(suspend per check) at a true 5% / 7.5% / 10% / 15% rate | Spurious suspension over 3 / 10 / 13 independent checks (true 5%) |
|---|---|---|---|
| Point estimate (**implemented**) | k ≥ 16 (rate > 7.5%) | 4.4% / 43% / 86% / 99.9% | 13% / 37% / 45% |
| CP 95% lower bound > 7.5% (**not implemented**) | k ≥ 22 (rate ≥ 11%) | 0.05% / 4.6% / 35% / 96% | 0.1% / 0.5% / 0.6% |

**Assumptions.** Both rules treat the 200 windows as independent Bernoulli trials. That does not hold here:
- Every check reuses the same 200 windows (seed `calibration.seed + 1`, `pipeline/kernel/monitor.py:169-189`).
- All windows come from one HOLD day (`D20211008`, ≈10K null rows).
- `recalibrate.py` asserts that the PSI thresholds never change, so only the uncertainty signal can differ between
  checks.

Consequences:
- Checks are not independent across updates, so the M5 figure of a 45% spurious-suspension chance over 10 updates
  overstates the family-wise rate.
- The window count is not the effective sample size for future null days: that is one day.
- The CP interval covers only within-day subsampling error; the point rule is a descriptive single-day check. Neither
  gives a valid error rate for future null days.
- Pilot post-update rates were 3.5–10.5% (`experiments/pipeline-ablation/evidence/m5_20261129/retraining_pilot.json`).

**Implementation.**
- `SuspendOnFailedRecalibration` compares `rate > limit` (`pipeline/kernel/adapt.py:101`), where limit =
  `holdout_null_max_factor × α` (`adapt.py:468`). Initial admission uses the same factor (`pipeline/bench/runner.py:182`).
- The HOLD-null record stores only `cp_upper_95`.
- So the M5 statement that the CP rule is "implemented by the rule's threshold" is not accurate. Emulating it by raising
  the factor would also raise initial admission to 11%, which weakens admission. A CP rule needs a separate key and new
  code: not tonight.

**Recommendation.**
- Use the **point estimate** for B3 and every non-gate retraining cell.
  - It is implemented, it was piloted, and it is the same statistic as admission.
  - It errs toward not acting on alarms whose calibration did not transfer.
  - A spurious suspension costs power, not validity: B2r is matched to B3's realized count.
- Report per check: k/200, `cp_upper_95` and `by_signal`, plus the batch at which a CP rule would first have suspended
  (a counterfactual valid for that point only).
- S1 fold 0 (k = 30, 15%; CP lower bound 11.0%) fails under **either** statistic. Do not retry it under another rule.

**Gate family: `continue`.**
- A rejected candidate triggers no recalibration, so B4 is checked only after accepted deployments while B4u is checked
  after every deployment.
- Pilot at 160K TRAIN rows: B3 made 3 attempts before suspension; B4 made 16 attempts, 9 fits and 2 deployments, with
  2 checks, both at 5%.
- With `suspend`, B4u would be cut off early, and B4 − B4u would mix the gate effect with differential suspension
  exposure. `cooldown_after: attempt` equalizes B4/B4u fit opportunities only when nothing is suspended.
- Initial admission still applies to both arms.

**Gate acceptance and suspension are different decisions.**
- The gate is a per-attempt paired test of candidate vs incumbent macro-F1 on released validation labels. Its error is
  false acceptance: the null probe shows ≤ 0.5% per decision at ≥ 1,000 flows, so a union bound gives ≲ 6–7% over
  ≤ 13 attempts.
- Suspension is a calibration-transfer check of the detector on HOLD-null after a model change.
- They use different data and test different hypotheses.

### Analysis plan (pre-register with the freeze)

- **Primary endpoint:** evaluation-only macro-F1 (CATEGORY), paired by `row_uid` on identical evaluation-only rows.
- **Primary contrasts on S0:**
  1. B4 vs B4u (gate).
  2. B3 vs B2r (timing at matched count).
  3. B2, B3, B4u and B4 each vs B0.
- **Primary contrasts on S1:** B2 vs B0 and B-orc vs B0 (bound); alarm arms only on admitted folds; before and after
  onset reported separately; known vs novel classes.
- **Inference:**
  - Per seed, a 95% paired batch-block bootstrap stratified by STREAM day (1,000 resamples).
  - "Improves" or "harms" only if all three seeds' CIs exclude 0 in the same direction.
  - "Non-inferior" if every lower bound is > −0.01.
  - Otherwise "inconclusive".
  - Sensitivity: leave-one-day-out over the 7 days.
- **Dependence:** within-day order is a keyed permutation, so batch blocks are close to flow sampling within a day.
  Session- or client-level dependence cannot be modelled (CESNET XS has no client identity). State this.
- **Secondary:** accuracy; per-class recall (≥ 30 flows); `per_day_accuracy_difference`;
  `changed_now_correct`/`changed_now_wrong`.
- **Process outcomes:** attempts, deployments, rejections by reason, suspension batch, labels consumed, fit and stall
  seconds. A harmful deployment is a version whose tenure Δaccuracy vs its incumbent is < −0.01 on paired rows.
- **Interpretation notes:**
  - B2r draws positions over `[delay, batches−2]`, while a suspended B3's updates all fall before its suspension
    point: report both sets of positions.
  - S0 alarms are frequent (natural shift), so B3's count is bound by the cooldown (≤ ≈13) or by suspension.
  - Synchronous refits dominate wall time for retraining arms (pilot stall share 90–99%).

**Must remain refused:**
- B1k and B5.
- S1 alarm arms that fail admission, and their B2r.
- Native backends in E4/E4b.
- APP as the primary task.
- Never relax `holdout_null_max_factor`, re-salt the splits, or change the calibration window rule after this freeze.

---

## 6. Final report evidence

| Figure / table | Artifacts | Metrics | Supports | Does not support |
|---|---|---|---|---|
| Ingestion cost and break-even | E1 `run.json`, first-use `offline.workload_build`, `io.stat` | Read span, throughput, p50/p95, build s/bytes | Materialization's online saving and its amortization (warm cache) | Cold-disk I/O |
| Memory feasibility | E2b, the probe, scheduler `memory.peak`/`events` | Completion vs cap, anon/file, reclaim | Lowest workable caps per arm; OOM handling on EC2 | Reallocation |
| PSI aggregation decomposition | E3 (B1, inline, process 1/2/4 × memory/bins), Spark local | ms/batch, speedup vs B1 and vs inline, efficiency, CPU per 1k flows, tree peak | Exactness; pre-binning vs parallelism; per-batch Spark overhead | Distributed online benefit |
| Multi-instance Spark | `docs/developer/aws-spark.md` (earlier dataset); optional P2 | Wall, efficiency, cost per run, per-node memory | Offline-window distributed scaling (earlier dataset); cross-host exactness on CESNET if P2 runs | Benefit for online per-batch monitoring |
| Passive retrieval overhead | E4 R0 vs Rk | Throughput, query span, index bytes, peak | FAISS familiarity's cost at REF 160K | Native backend cost in the pipeline |
| Native retrieval scaling | R1/R2 records, work counters | Build s, peaks, ready RSS, file bytes, qps, single latency vs N | Memory/time trade-offs per backend; mechanism pairs | FAISS vs native; any pipeline effect |
| Cap feasibility grid | R3 | Exact/killed per phase | Which backends fit which caps at 2M/5M | Performance under caps |
| Batch size | R4 | qps vs window | Batching amortization | Pipeline batches of 500/5,000 (the maximum window is 200) |
| RF capacity / TRAIN size vs quality | E4b seeds, B0-400K | macro-F1 ± seed spread, model bytes, peaks | Accuracy return per MiB of each knob; budget arithmetic labelled as a projection | Measured reallocation |
| Stream scalability | E6 | Throughput, peak, slope, refit cost vs TRAIN | Linear scaling; bounded memory | — |
| Instrumentation overhead | E7 | Δthroughput L0/L1, trace equality | Negligible L1 overhead | L2 overhead (n = 1) |
| Effectiveness | E5 records and predictions | Paired Δ vs B0 and between arms; per day, per class; attempts/deployments/suspension | Whether retraining helps at a 5% label budget; whether the gate prevents harm; timing (probably inconclusive) | Concept drift; generality beyond one week |
| Negative results and admission | Refusal records, calibration checks | HOLD-null rates, admission outcomes | S1 calibration failure; B1k/B5 blocked; native pipeline blocked | — |

**Claims that stay unsupported:**
- Retrieval memory savings fund a larger forest or more training data under one budget: separate measurements give
  only a projection.
- Any native-vs-FAISS ranking.
- Familiarity improves detection or adaptation.
- Concept drift: PSI shows covariate shift, and an accuracy decline shows a performance-relevant shift, not a change
  in P(y|x).
- Malware detection: this is TLS traffic classification.
- Detection of unseen classes under CATEGORY.
- Production latency.
- A distributed benefit for online monitoring on CESNET.
- Generality across weeks or datasets.

---

## 7. Action list (prioritized)

1. **[Deployment, needs owner approval: S3 write] Upload the raw XS file.**
   - Copy it create-only to `s3://cse542-g15/datasets/cesnet-tls22/v1/raw/CESNET-TLS22-XS.h5` with
     `--checksum-algorithm SHA256`.
   - Verify SHA-256 `b8292b4033a2f2a11945a8206e0cd9ccf8842e1ac07a6b95c334ca2eae570fdd` (1,290,987,618 bytes).
2. **[Config] Fix R4 and fold it into P0 retrieval, then launch.**
   - In `experiments/cesnet-tls22/shared/experiment-inventory.json`, change the R4 job commands from `--rrr-limit 64` to
     `--rrr-limit 200`.
   - Recommended: also change the R1/R2 `--rrr-limit 128` to `200`, so RRR gets one full window (≈+10 min).
   - Regenerate with `configs/final-experiments/tools/retrieval_submission.py` (binary `eca94058…`): R1/R2, R3, R4, and
     R7-reduced if the tool can select it alone. Drop R7-perf.
   - Add R4 to the `p0-retrieval` deployment's `submissions`, run `scheduler plan` and a dry run, then launch.
3. **[Config] Add the E3 inline baseline.**
   - Create the new file `configs/bench/final/e3-aggregation-inline.yaml`:
     ```yaml
     # E3: mergeable PSI counted inline (no worker processes) from offline bins: the best sequential implementation
     # and the speedup/efficiency baseline for e3-aggregation-mergeable (same partitions, windows and CPUs).
     schema_version: 1
     name: e3-aggregation-inline
     family: psi_aggregation
     base: configs/bench/final/base.yaml
     arms: [B1m]
     set:
       execution: {executor: local, cpus: 5}
       psi_aggregation: {executor: inline, partitions: 4, source: bins}
     axes:
       workload.spec: [configs/workloads/cesnet-final-s0.yaml, configs/workloads/cesnet-final-s0-b5000.yaml]
       run.repeat: [0, 1, 2, 3, 4]
     results: results/bench/final/e3-aggregation
     experiment:
       hypothesis: Sequential counting of offline bins isolates the pre-binning gain from parallelism.
       comparison_arms: B1m inline bins x batch {500, 5000} (vs B1 and B1m process bins 1/2/4)
       controlled: 4 partitions per batch, 5 CPUs, identical windows, reference, thresholds
       metrics: monitor ms/batch, reduce+PSI, CPU per flow, memory, byte equality with B1
     ```
   - In `tools/make_final_submissions.py`, add groups b500 → w1 and b5000 → w2, using `only:` as for the other E3 groups.
   - Regenerate `inventory.json` with `python -m experiments.final_inventory --out configs/bench/final/inventory.json`.
   - Validate with `python -m pipeline.bench matrix configs/bench/final/e3-aggregation-inline.yaml --dry-run`.
4. **[Config] Add the OOM probe to `final-p0-budget`** (through the generator):
   ```yaml
   probes:
     - {label: oom-probe-ec2, group: e2-memory-budget-b0-b1, arm: B0, index: 0, limits: {memory_mib: 128}, expect: oom}
   ```
   - In plan order it runs last on w1, after the workload and model exist.
   - The EC2 10K B0 cell peaked at 235 MiB, so a final-scale B0 cannot fit in 128 MiB.
5. **[Config] Trim Spark local and queue it behind P0 in the same aggregation deployment.**
   - In `final-p1-aggregation`, keep all 9 batch-5,000 cells. For batch 500, restrict `only:` to the 3 cells with
     `psi_aggregation.spark.cores: 4`.
   - Launch the combined `final-aggregation` deployment rather than `final-aggregation-p0`, so B1d shares instances with
     B1/B1m.
6. **Commit 1, then launch systems and aggregation.**
   - Update `configs/final-experiments/final/README.md` and `docs/plans/final-experiment-matrix.md` (AGENTS.md).
   - Run focused tests and `python3 drift_detection/test_drift_psi.py`, then plans and dry runs.
   - Launch `final-systems-p0` and `final-aggregation`.
   - **Checks in the first hour:**
     - The first E1 and E6-4M cells: `offline.workload_build` seconds and peak under 3 GiB.
     - The probe is classified `oom`.
     - R3 kills are classified `exited` with `nested_oom_kills`.
     - `reproducibility.model.sha256` is identical within each family.
7. **[Config + decision] Commit 2: the freeze.**
   - Fill in the register values from §5.
   - In `e5-retraining-s0.yaml` and `e5-gate-s1.yaml`, add
     `set: {retraining: {admission: {on_recalibration_failure: continue}}}`. `_merge` is recursive
     (`registry.py:87-91`); confirm that the resolved config keeps `cooldown_days`, `cooldown_after` and the 1.5 factor.
   - Set `workload.spec: [configs/workloads/cesnet-scale-s0-train400k.yaml]` in `e6-retraining-scale.yaml` and
     `e4b-fixed-memory-retraining.yaml`.
   - Fix `configs/final-experiments/preregistration.md` (200 → 1,000 flows).
   - Regenerate and rebuild `final-retraining`, check the vCPU quota, then launch.
8. **[Config, P1] E4b and the optional TRAIN-size point.**
   - In `e4b-fixed-memory.yaml`, set `retrieval.backend: [faiss]` and replace `run.repeat: [0, 1, 2]` with
     `model.seed: [42, 43, 44]`.
   - Optionally add `e4c-train-size-b0.yaml` (family `frozen_baseline`, arm B0, `set: {workload: {spec:
     configs/workloads/cesnet-scale-s0-train400k.yaml}}`, axes `model.seed: [42, 43, 44]`). Pair it with the
     `e5-retraining-s0` B0 cells after checking `row_uid` equality.
   - Launch a P1 systems deployment: t3.small + 2 × m7i.large, with E2a and B0-400K on w1 and E4b on w2.
9. **[Config + deployment, P2] Minimal Spark cluster.**
   - Needs the owner-approved self-referencing security group.
   - Restrict `final-p2-spark-cluster` to the two batch-5,000 gangs (workers 1 and 3, rep 0).
10. **[Offline analysis, tomorrow]** O1–O7 in §4.

**Major architectural changes: none recommended.** The persistent native retrieval session is postponed.

### Estimated time and cost (sizing; recompute after regeneration)

| Deployment | Instances | nh | Elapsed | Expected | Max (timebox) |
|---|---|---|---|---|---|
| `p0-retrieval` + R4 (+R7r) | t3.small + m7i.large | ≈1.9 | ≈2.0 h | ≈$0.30 | ≈$1 |
| `final-systems-p0` + probe | t3.small + 3 × m7i.large | 4.1 | ≈1.9 h | $0.61 | ≈$2.3–3.0 |
| `final-aggregation` (P0 + inline + trimmed Spark local) | t3.small + 2 × c7i.2xlarge | ≈5.7 | ≈3.3 h | ≈$2.4 | ≈$7 |
| `final-retraining` (deduplicated, gate `continue`) | t3.small + 3 × m7i.large | ≈7.3 | ≈3.5 h | ≈$1.1 | ≈$4.2 |
| P1 systems (E2a, E4b seeds, B0-400K) | t3.small + 2 × m7i.large | ≈3.2 | ≈3.0 h | ≈$0.7 | ≈$2 |
| P2-minimal Spark cluster | t3.small + 4 × m7i.large | ≈0.6–1.8 | ≈0.8 h | ≈$0.3 | ≈$1.5 |
| **Total** | | **≈23** | **≈5–6.5 h from XS upload** (≈4.5 h if the quota allows full concurrency) | **≈$5.5** | **≈$18** |

The previous plan was ≈31 runnable nh, ≈$7.5 expected and ≈$26 worst case. The savings come from the trimmed Spark
local run (−1.9 nh), deferring the full P2 (−5–6 nh) and the duplicates (−0.6 nh). The additions are inline E3
(+0.45 nh), R4 in P0, B0-400K and the probe.
