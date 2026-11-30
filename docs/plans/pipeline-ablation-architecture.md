# Pipeline architecture for controlled baselines, ablations and scalability on CESNET-TLS22

**Status (2026-11-29): feature freeze. M1–M5 implemented, plus the FAISS retrieval adapter (arm Rk), Spark aggregation
(B1d), the final measurement contract and the final experiment matrix ([final matrix](final-experiment-matrix.md),
[integration handoff](../developer/integration-handoff.md)). Final experiments run on AWS after the team approves the
settings and freezes the pre-registration.**
- Branch `refactor/pipeline-ablation`, based on `13ed5f2`. The [research roadmap](research-roadmap.md) stays authoritative for track priorities.
- **M4 delivered:**
  - full-refit retraining (incremental data collection followed by full refitting), the multi-class validation gate, and post-update uncertainty recalibration with a fixed PSI reference;
  - arms B2, B2r, B3, B4u, B4 and B-orc; engineering runs on CESNET ([guide](../developer/retraining.md));
  - proposed settings for review: [M4 experimental settings](m4-experimental-settings.md);
  - the audit and plan for mergeable and parallel PSI, the next milestone: [PSI aggregation](psi-aggregation-integration.md).
- **M3 delivered:** B1, the passive PSI drift monitor, built from the unchanged `drift_psi` and verified against the
  standalone detector on real data ([guide](../developer/drift-monitor.md)).
- **M2 delivered:** the shared coordinator and label store ([guide](../developer/coordinator.md)), arm B0L (label
  collection with no consumer) and the retrieval integration boundary for the backend workstream
  ([contract](../developer/retrieval-integration.md)). B0 runs on the coordinator.
- **M1 delivered:**
  - the workload generator: [guide](../developer/workload-generator.md);
  - the experiment framework, with the B0 frozen-inference arm and ingestion strategies: [guide](../developer/experiment-framework.md).

  See section 0.3 for the decisions and section 9 for the updated plan. No AWS resource was used. No existing result was overwritten.
- Sections 0.1–13 below are the original proposal. Where section 0.3 differs, section 0.3 governs.

**Evidence tags** (as in [the CESNET plan](../../experiments/cesnet-tls22/PLAN.md#evidence-tags)):

| Tag | Meaning |
| --- | --- |
| **[V]** | Verified in this session from code, saved evidence or a probe |
| **[E]** | Existing behaviour, read from code |
| **[P]** | Proposed |
| **[A]** | Assumption that must be verified before anyone relies on it |

---

## 0. Executive summary

### 0.1 Findings that change the requested direction

1. **No end-to-end CESNET pipeline exists [V].** The adaptive components are all binary and Android-specific:
   - the RF wrapper rejects labels other than 0/1 (`pipeline/classifier.py:58`);
   - every scorer takes column `index(1)` (`pipeline/update_strategies.py:349`, `pipeline/parallel_replay.py:115`, `pipeline/validation_gate.py:194`);
   - the gate's criteria are adware recall and benign FPR over package clusters (`pipeline/validation_gate.py:35-112`);
   - the replay plan is built from Android sub-populations (`benign_shift`, `unseen` families; `pipeline/update_strategies.py:100-149`).

   The CESNET code is retrieval-only. It samples rows by hash rank, not in time order (`experiments/cesnet_tls22_prepare.py:245`). The familiarity study states that "no CESNET classifier exists in the repository". **B0 therefore needs new work on CESNET.** It is not a configuration flag.
2. **Retrieval has no defined role inside the adaptive loop [V].** The roadmap separates track A (retrieval) from track B (adaptive retraining): "the adaptive loop imports no retrieval code". It rejects similarity-guided retraining. In the requested B2–B4, the qualifier "without indexed retrieval" is therefore empty, because retrieval never participates in retraining.
   - The only evidence-backed online role is **kNN familiarity as a drift signal**: within-length AUROC 0.803 vs 0.512 for marginal surprise on injected unseen apps.
   - That result is unmerged (`experiment/psi-historical-familiarity-bitmap`). Its batch thresholds **did not transfer**: 6.0% false alarms vs 1.2% for PSI.
   - **Consequence:** "B5 = full pipeline with retrieval" is only defined if retrieval is a monitor signal. It is only admissible after a pre-registered calibration fix (§6.4).
3. **Swapping backends cannot change classification quality [V by design].** Every backend (packed, bitmap, Ck, Mt, RRR) is verified exact against an oracle, so with the same inputs every decision is identical. The backend comparison is therefore purely a systems comparison:
   - quality arms run once;
   - backend arms check that the event trace is identical and measure cost.

   Crossing every backend with every arm would waste AWS time.
4. **CESNET-TLS22 XS has no usable within-day order [V, new probe].** There are no timestamps; the day is the finest time unit ([DATASET.md](../../experiments/cesnet-tls22/DATASET.md)).
   - Within each day table, rows are sorted by `ID`, and `ID` ranges increase from day to day.
   - That order does **not** look like arrival order: adjacent rows share an APP in 0.55–0.82% of cases, against 1.62–1.93% expected under random order. Real traffic would cluster more, not less.
   - "Chronological replay" therefore means **day-ordered replay with a seeded within-day permutation**. Arrival times and rates are always simulated.
5. **There is no natural unseen-class drift [V, probe].**
   - W-41 has 0 apps absent from W-40. One app (375 rows) appears only in W-40.
   - The observed drift is a label-prior shift driven mainly by weekends: total variation between consecutive days is 0.035–0.19, and 0.069 between the two weeks.
   - Retraining can only show a benefit under **injected** novelty (application-holdout arrival), which must be reported as artificial.
6. **Every flow has a label and there is no client or package identity [V].** Label budgets and delays are simulated policies. The gate's package-clustered bootstrap and package-disjoint validation do not transfer. Flows from one client session can fall on both sides of a split, and that cannot be controlled.
7. **A default-parameter forest cannot be trained on CESNET classes [V, new probe].** sklearn stores one float64 per (node, class).
   - With 100 trees on only 100K binned rows: APP (191 classes) pickles to about **6.6 GB**, CATEGORY (21 classes) to **0.9 GB**.
   - Node count grows roughly linearly with rows.
   - The classifier needs a pre-registered capacity budget. Even so, it will dominate end-to-end memory: retrieval indexes are 7–63 MB at 1M rows. **Retrieval memory differences are only visible in per-component measurements.**
8. **Online retrieval may be the bottleneck, and the RRR backend may not fit online [V from E-A1, unmerged].**
   - E-A1 measured FS-B at 1M history, batch 8, on ARM64 Colima: bitmap 408 q/s, packed 276 q/s, RRR 11.9 q/s.
   - One kNN query per flow in a 1,000-flow batch would take about 2.5 s, 3.6 s and 84 s respectively.
   - The RRR memory advantage may suit only the offline-analysis role. The architecture must make role-dependent backend suitability measurable, not assume a winner.
9. **The dataset's own rate is tiny [V, computed].** XS averages 10M flows over 14 days = 8.3 flows/s; ORIG (141.4M) averages about 117 flows/s, after TLS-only filtering and per-service sampling. Any throughput or cost-per-flow scaling experiment therefore uses a **synthetic intensity**, and must say so.
10. **The source is HDF5, not Parquet [V].** Streaming Parquet ingestion requires one bounded, verified conversion. Reading HDF5 directly in every run would put blosc decoding into online timings.

### 0.2 Recommendation

- **Build one shared experiment kernel** by generalizing the loop in `run_strategy` (`pipeline/update_strategies.py:544`), not `pipeline/orchestrator.py`.
  - It has one ordered coordinator, stateless map workers and configuration-selected components behind narrow interfaces.
  - Every arm consumes one materialized, content-addressed workload.
- **Separate the work into three layers:**
  - **offline:** workload, schema, initial model, calibration, index;
  - **online:** ordered replay;
  - **post-hoc:** evaluation joins predictions with labels that the pipeline never sees.
- **Keep retrieval out of retraining.** Admit it to the online loop only as a kNN-familiarity monitor signal, and only if the calibration fix passes. Otherwise the full pipeline reduces to B4, and "retrieval: no online benefit" is a reported result.
- **Make backend comparisons component-level with an end-to-end trace-equality check.** Also run an exact unindexed control in the same language and transport.
- **Smallest change:** new files only, under `pipeline/workload/`, `pipeline/kernel/`, `configs/ablation/`, `experiments/ablation_*.py` and `tests/`. Leave `drift_detection/`, `pipeline/update_strategies.py`, the Rust crate and every AWS script untouched.
- **First milestone (M1, §9):** the workload generator, with manifest, leakage tests and a B0 smoke consumer.

### 0.3 Team decisions (2026-11-28) and how M1 implements them

| # | Decision | Implementation / consequence |
| --- | --- | --- |
| 1 | The 21-category task for initial correctness and infrastructure; keep the 191-app task for the larger evaluation | `model.task: CATEGORY` in the M1 configurations; `APP` is supported end to end (fixed 191-class label space in `schema.json`) |
| 2 | Configurable classifier budget; investigate bounded forests; measure classifier, retrieval, training and total memory separately | `model.params`, `model.max_model_bytes` (a refusal is recorded, not dropped); run records have `memory.classifier`, `memory.training`, `memory.online`, `memory.retrieval` (not applicable in B0) and `memory.total_pipeline_peak_bytes`. The `memory_budget` family varies `max_leaf_nodes` and cgroup budgets |
| 3 | Retrieval integration is conditional; no similarity-guided training selection; benchmark retrieval independently until a pre-registered drift-calibration experiment shows benefit | B1k and B5 are registered as conditional on `retrieval_calibration` (`configs/bench/preregistration.yaml`, status `not_run`). `retrieval.role: training_selection` is a configuration error. No retrieval code is in the online loop |
| 4 | Keep both natural and artificial drift. **Revision of finding 5:** natural changes may affect quality, and *avoiding unnecessary retraining* is itself an evaluation objective | S0 and S1 are both first-class workloads. On S0, the adaptation arms are judged on quality per cost and on avoided updates, not only on gains. B0 already measures natural per-day variation (accuracy 0.759–0.816 across W-41 days vs 0.802 on the in-week HOLD-sel) |
| 5 | For unseen-app drift, separate closed-set classification, novel-class detection and class-incremental retraining; define the task first | See the task definitions after this table. B0 is closed-set |
| 6 | Fixed drift reference for primary experiments; refresh configurable later | Planned `drift.reference_refresh: none` as the default; `on_deploy` is a later sensitivity study |
| 7 | Pre-register label budgets, delays, drift thresholds, validation margins and evaluation partitions before final comparisons | `configs/bench/preregistration.yaml` (draft register). Every run record stores its SHA-256. M1 values are listed as placeholders in the workload specs |
| 8 | Keep the matrix; implement incrementally | Every arm and family is registered in `configs/bench/families.yaml`. Only B0 executes; planned arms are refused with reasons, never substituted |
| 9 | Verify timestamp and ordering semantics before finalizing replay | Verified: the file has no time column, no attributes and no index (the metadata probe); `ID` order is not arrival-like. Replay is day-ordered, with a **synthetic** keyed within-day permutation, labelled as such in every manifest (`semantics.within_day_order`) |

**Task definitions for injected unseen-app drift (decision 5):**
- **Closed-set classification:** the deployed model's output space is the classes present in its training data, inside a fixed global label space. Flows of other classes are counted separately (`quality.novel_class`) and excluded from known-class metrics. A frozen model can never be correct on them. This is B0's task.
- **Novel-class detection:** a per-flow binary task: is the flow from a class absent from the deployed model's training data? It is scored by a monitor signal (max-probability uncertainty, or conditional kNN d1), threshold-free AUROC first. It belongs to the monitor arms (B1, B1k) and needs no retraining.
- **Class-incremental retraining:** after labels of a novel class are released, a retrained model's output space grows. Measured by the novel-class recall from the first released label on, known-class non-regression and time-to-first-correct. It belongs to B2–B5.
- **Measured consequence for the CATEGORY task:** the familiarity folds are category-stratified, so holding out apps leaves almost every category in TRAIN. On S1 fold 0, only 3 evaluation rows (0.015%) had a novel *category*. Under CATEGORY, S1 measures generalization to unseen apps of known classes (accuracy 0.80–0.82 before onset, 0.59–0.64 after). Novel-class detection and class-incremental retraining need the APP task, or category-level holdout folds (not implemented).

---

## 1. Audit of the current architecture

### 1.1 Component inventory

| Responsibility | Files | Status | Coupling and limits | Verdict |
| --- | --- | --- | --- | --- |
| Generic orchestration | `pipeline/orchestrator.py`, `pipeline/interfaces.py`, `pipeline/mocks.py` | [E] Implemented, mock decision engine | Computes accuracy inline from labels carried in `Batch`. Classifier and detector each score, so the forest runs twice. No experiment uses it for retraining | **Do not extend.** Leave it intact for the synthetic demo |
| Adaptive replay engine | `pipeline/update_strategies.py` (`ReplayPlan`, `build_plan`, `run_strategy`, strategies), `pipeline/update_policies.py` (`AlarmPolicy`, `DetectorMonitor`), `pipeline/update_checkpoints.py` | [E] Implemented and tested; the real engine | Already composes strategy × policy × monitor on one shared plan with delayed labels. That is most of an ablation kernel. But `GroupData` carries Android fields (family, capture, benign_set, routine); probabilities are binary; data is in memory; training is synchronous | **Reuse its semantics.** Re-implement the loop in a generic kernel with an equivalence test; do not edit the track-B-owned file |
| Validation gate | `pipeline/validation_gate.py` | [E] Opt-in, placeholder criteria | Binary recall/FPR routes; package-level validation split and bootstrap; evidence precheck before fitting | Reuse the structure (evidence precheck, then fit, then paired decision). **Rewrite the criteria for multi-class** |
| Drift detection | `drift_detection/drift_psi.py` (teammate; preserve), `pipeline/drift_adapter.py`, `DetectorMonitor` | [E] Implemented; PSI, flag-rate and uncertainty signals; calibrated thresholds | Flag rate is binary. `calibrate` splits α/3 per signal. `psi_from_bins` and the integer-count merge are exact | Reuse `fit_reference`, `bin_indices`, `psi_from_bins`, `calibrate` and `alarms` **unchanged** through a multi-class adapter (§4.3) |
| Android ingestion and partitioning | `pipeline/parquet_replay.py` (`sort_parquet`, external merge sort), `app_groups.py`, `app_partitioning.py`, `reserve.py`, `partitioning.py` | [E] Package-disjoint groups; reserved final test guarded | Android schema | Reuse **`sort_parquet`** for the seeded within-day permutation. The rest stays Android-only |
| CESNET ingestion | `experiments/cesnet_tls22_prepare.py` (verify, inspect, sample, edges, stage), `cesnet_tls22_memory.py` | [E] Bounded HDF5 chunk reads; labels in separate files; `mix64` and `row_keys` hashing; projected feature columns; edges from a disjoint subset | Hash-rank sampling (no time order). Stage allocates whole matrices for the sample (`:391`); no schema id; one fixed W-40/W-41 split | Reuse `feature_columns`, `project`, `mix64`, `row_keys`, the `edges` logic and `StageMeter`. **Add** day ordering, roles, manifests and streaming shards |
| CESNET day roles and holdout folds | `experiments/psi-historical-familiarity/fam/data.py` (`H_DAYS`, `C1_DAYS`, `C2_DAYS`, `holdout_folds`), `fam/psi_bridge.py` on the **unmerged** familiarity branch | [V] Pilot-tested; 0 leaked rows | Lives on another branch | Port the day roles and the fold rule with attribution, so folds stay comparable |
| Retrieval (Python) | `pipeline/flow_retrieval.py`, `bounded_indexing.py`, `partition_refinement.py`, `faiss_knn.py`; oracle `experiments/cesnet_tls22_knn_bench.py:61` (`distance_histogram`) | [E] Exact; used as oracles | Too slow for online use at 1M rows | Use as the **test oracle** and as a small-scale reference backend |
| Retrieval (Rust) | `rust/flow_index` (`knn.rs`, `bitmap_knn.rs`, `mantis.rs`, `rrr.rs`, `stream.rs`); binaries `flow_index`, `mantis_bench`, `native_bench`, `flow_distributed`; `distributed/` (`Backend` enum A/B/C/D/Ck/Dk/Bw/Mt, HST1 frames) | [E] Exact; tested; E-A1 packed streaming loader (`packed_stream.rs`) only on `experiment/e-a1-fixed-memory` (`b2bdc4a`) | Copilot is changing `distributed/service.rs` and the EC2 scripts. The A/B uses **one neutral class** (counts only) | Consume through the contract in §11. **Do not modify the crate in this workstream** |
| Parallel execution | `pipeline/parallel_replay.py` (`Task`/`Result`, `map_partition`, `reduce_batch`), `experiments/local_parallel_replay.py`, `spark/psi_*.py` | [E] Training-free; direct vs one worker verified on 130 batches; multi-worker and adaptive paths **not** verified | Binary probabilities; file-path tasks | Reuse the task/result pattern, version pinning and ordered reduce. Generalize to multi-class plus bins plus retrieval cells |
| Disk-backed replay | `experiments/bounded_replay.py` | [E] Byte-identical 130-batch trace | Peak RSS 3,551 vs 3,242 MiB, so **no memory saving**. Cumulative labels are materialized at each update | Reuse the label-store idea (SQLite or append-only npy). Report the update-time materialization |
| Measurement | `cesnet_tls22_memory.StageMeter` (VmHWM, `ru_maxrss`, sampler, cgroup `memory.peak`, tracemalloc), `scripts/proc_hwm.py`, `aws-mantis-integration/epoch.py::measured` (`/usr/bin/time`), `benchmark_flow_retrieval.guard` | [E] | Many experiments use `RUSAGE_SELF` only (for example `experiments/alarm_policy_comparison.py:48`), which **misses child processes**. Local parallel replay samples RSS only at batch boundaries | Consolidate into one instrumentation module (§7). StageMeter is the base |
| Provenance and outputs | `pipeline/provenance.py`, `pipeline/snapshots.py` (atomic snapshot directories, `experiment_key`, `compare` ignoring VOLATILE keys), `pipeline/run_cache.py` | [E] | Hashes cover `pipeline/`, `experiments/` and `drift_detection/`, not Rust binaries | Reuse. Add binary and workload hashes to the snapshot inputs |
| Configuration | `pipeline/experiment_config.py`, `configs/*.yaml` | [E] Validated YAML per experiment family; `placeholders` lists | One schema per experiment, not per component | Follow the same pattern (validated YAML with placeholders) for a component-level schema (§5) |
| AWS | `scripts/aws_*.sh`, `scripts/ec2/**`, `scripts/local/**`, `configs/mantis-aws-ab.yaml`, `experiments/aws-mantis-integration/**` | [E] One job per instance; Copilot's fail-closed A/B, approval-gated | Copilot owns it and it is changing | **Do not touch.** Integrate through the contract only |

### 1.2 Coupling, redundancy and measurement pitfalls

- **Four orchestration loops exist:** `orchestrator.run`, `run_strategy`, the disk loop in `bounded_replay.py` and `local_parallel_replay.py`. Only `run_strategy` implements labels, policies and gate. The others re-implement subsets of it. This is why per-baseline scripts diverge.
- **Three PSI paths exist:** `score_window`, `psi_from_bins` and the merged integer counts. They are equivalent by tests, so the kernel should use exactly one: bins in workers, integer counts reduced once.
- **Labels travel with features in `Batch`** (`pipeline/interfaces.py:12`). The orchestrator does not pass them on, but the type makes leakage easy. The kernel should never receive labels in the stream at all (§4).
- **Online and offline costs are mixed:** `run_strategy` times inference and training but not ingestion, binning or reporting. The existing timers are not comparable across experiments.
- **Memory measurements in older experiments are per-process `ru_maxrss`.** This is wrong for spawned workers and for Rust subprocesses, and double-counts nothing only by accident.

### 1.3 Verified CESNET-TLS22 semantics relevant to the pipeline

| Property | Value | Source |
| --- | --- | --- |
| File and time unit | `CESNET-TLS22-XS.h5`, 14 day tables, 10,000,000 rows; no timestamps, IPs, ports or SNI | [V] DATASET.md |
| Row order | `ID` strictly increasing within every day. Day *d* max < day *d+1* min, so `ID` is a global ordinal consistent with day order | [V] probe |
| Order is not arrival-like | P(same APP for adjacent rows) 0.0055–0.0082 vs 0.0162–0.0193 under random order; the longest same-app run is 4–6 rows | [V] probe |
| Daily volume | 342,760 – 1,074,760 rows; weekends about 45–60% of weekdays | [V] probe |
| Labels | APP (191) and CATEGORY (21) on every flow | [V] inspect.json |
| Class novelty | 0 W-41-only apps; app 37 is W-40-only; 14 apps have a zero-row day | [V] probe |
| Label-prior shift | TV(W-40, W-41) = 0.069; consecutive days 0.035–0.191, largest across weekend boundaries (Fri→Sat 0.154 / 0.107 → 0.191) | [V] probe |
| Feature drift (coarse) | Mean PPI_LEN 15.0–15.8 per day, lower on weekends; share of 30-packet flows 12.9–16.6% | [V] probe |
| Sampling | XS subset method undocumented; per-service sampling (1:15) and TLS-handshake-only filtering at collection | [V] DATASET.md |
| Natural rate | 8.3 flows/s (XS), about 117 flows/s (ORIG), both after sampling | [V] computed |
| Grouping | No client, session or package identity. APP is the label, not a client | [V] DATASET.md |

**Implication for methodology [P]:**
- **The classification task becomes multi-class service classification**, not adware detection. APP is the native task; CATEGORY is a sensitivity analysis.
- **Retraining claims must be split by drift type:**
  - **natural:** prior and weekend shift;
  - **injected:** novel apps arriving.

### 1.4 What is reusable, what needs restructuring

- **Reusable as is:**
  - `drift_psi` (bins, PSI, calibrate, alarms);
  - `forest_probability` (multi-class compatible; only callers slice column 1);
  - `mix64` and `row_keys`;
  - `sort_parquet`;
  - `StageMeter`, `proc_hwm.py` and `snapshots`;
  - the Rust binaries;
  - the oracle `distance_histogram`;
  - the `parallel_replay` version-pinning checks.
- **Reusable after generalization (new code, same semantics):**
  - the `run_strategy` loop;
  - `ScheduledPolicy` and `AlarmPolicy` (already model-agnostic);
  - the `GatedRetrain` structure;
  - the `DetectorMonitor` calibration flow;
  - `parallel_replay` tasks.
- **Needs new design:**
  - day-ordered CESNET workloads with roles and an injection;
  - a multi-class model adapter with a capacity budget;
  - multi-class monitor signals;
  - a multi-class gate;
  - a bounded label store;
  - unified instrumentation;
  - the retrieval adapter.
- **Redundant, to leave frozen (not deleted):** `orchestrator.run` and the per-experiment timing code.

---

## 2. Proposed modular architecture

### 2.1 Data flow

```text
OFFLINE — immutable, content-addressed artifacts; each stage a fresh process, measured and amortized
  raw HDF5 (sha-pinned) ─► [O1 workload generator] ─► workload/<wid>/manifest.json
                                  │                     raw/<role>/<day>/part-*.parquet   features + row_uid, NO labels
                                  │                     labels/<role>/<day>/part-*.parquet  row_uid, APP, CATEGORY (sidecar)
                                  │                     stream/schedule.npy, stream/label_plan.npy
                                  ▼
  [O2 encoder fit]      edges.json + schema_id        from the TRAIN edge-fit subset only
  [O3 initial model]    model_v0 (+ model bytes)      from TRAIN, with the HOLD-sel model-selection split
  [O4 detector calib.]  reference.json, thresholds    expected from REF ⊆ TRAIN; null windows from CAL
  [O5 index build]      index/<backend>/<schema>/<ref-digest>   REF bins; one per backend and mode
  [O6 oracle sample]    fixed exactness-check queries + expected cells
════════════════════════════════════════════════════════════════════════════════════════════════════════
ONLINE — one ordered coordinator; workers are stateless; every batch pinned to (model_v, schema, thresholds_v, index)
  StreamReader ─► batch t: row_uid + raw features ─► map workers ─┬─ Encoder.bins (int8)
                                                                  ├─ Model.predict_proba(model_vK)
                                                                  ├─ Monitor.map → integer PSI counts, uncertainty and class counts
                                                                  └─ Retrieval.query (optional; d1 or cells)
  coordinator: ordered reduce ─► Monitor.decide(alarm, signals) ─► EventSink (predictions, signals, digests)
        │
  LabelOracle.release(t) — labels of batch t−delay, label-eligible rows only ─► LabelStore (append, bounded, spills)
        │
  TriggerPolicy.opportunity(t, monitor) ──yes──► TrainingSelector ─► Trainer ─► Gate ─► Deployer (model_vK+1 from t+1)
                                                                                   └► Monitor.recalibrate(CAL) [+ reference refresh, §12 D7]
════════════════════════════════════════════════════════════════════════════════════════════════════════
POST-HOC — excluded from online timing
  Evaluator: predictions ⋈ label sidecar on eval-only rows → quality per segment, per class, known vs novel
  Instrumentation: spans + process-tree sampler + cgroup → measurements.jsonl ─► run.json (§7.6)
```

### 2.2 Design principles

1. **The workload is the unit of fairness.**
   - Every arm consumes the same `workload_id`, which includes the label-release plan and the injection.
   - Configurations select only components.
   - The kernel refuses a workload whose hashes do not match the manifest.
2. **Labels never enter the stream.**
   - Only `LabelOracle` (coordinator-only) and the post-hoc `Evaluator` read the sidecar.
   - Feature shards contain `row_uid` and features only. The reader rejects label, key or metadata columns, using the same reserved-column check as `pipeline/drift_adapter.py:23`.
3. **Every online quantity is attributable to a component span.** Offline stages run in separate processes and are reported separately (§7.1).
4. **Exactness is enforced, not assumed.** Each run verifies retrieval on a pre-registered subset and fails closed. A backend swap must reproduce the trace digest.
5. **Incremental, not a rewrite.** The new code reproduces `run_strategy` semantics, proved by a regression test on the existing synthetic fixtures, and leaves the Android experiments untouched.

---

## 3. Workload generator design

### 3.1 Responsibilities and outputs

Given a frozen raw source and a workload spec, `pipeline/workload/cesnet.py` [P] writes:

| Artifact | Content | Notes |
| --- | --- | --- |
| `manifest.json` | `workload_id`; dataset id and version; source SHA-256; generator code hash; spec (canonical JSON); seeds; roles with day sets, row counts and the SHA-256 of their sorted `row_uid`; scenario and injection; label policy; batch schedule digest; per-file SHA-256 | `workload_id = sha256(spec ‖ source_sha ‖ generator_sha)` |
| `raw/<role>/<day>/part-*.parquet` | `row_uid` (u32 `ID`) and projected raw features (116 columns, source dtypes), zstd, row groups of ≤ 65,536 rows | Order inside STREAM = the replay order |
| `labels/<role>/<day>/part-*.parquet` | `row_uid`, `APP`, `CATEGORY`, `eligible` (label-eligible vs eval-only) | Sidecar; never opened by workers |
| `stream/schedule.npy` | Per batch: `[day_index, first_offset, rows]` into the STREAM shards | Batches never span a day boundary [P], so day-level effects stay attributable |
| `stream/label_plan.npy` | Per batch *t*: the `row_uid` values whose labels are released after batch *t + delay* | Drawn with a separate generator, as in `build_plan`, so the batches do not depend on the label budget |
| `bins/<schema_id>/…` (optional, derived) | int8 bins of TRAIN, REF, CAL and STREAM | **Variant only** (§6.3, "offline preprocessing"). The primary online path bins on the fly |

**Materialize, and stream from the materialized artifact.** Recommended over streaming from HDF5 on every run because:
- HDF5 blosc decoding would contaminate online timings;
- identical workloads are guaranteed by hash, both locally and on S3;
- it amortizes one conversion across every arm.

A `--verify-from-source` mode regenerates the workload from HDF5 in a bounded scan and compares hashes. It is used for reproducibility checks, never for timing.

### 3.2 Roles and partitions (default, APP task)

The defaults adopt the familiarity day roles, so the folds and calibration days stay comparable:

| Role | Days (2021) | Rows | Purpose | Labels visible to the pipeline |
| --- | --- | --- | --- | --- |
| TRAIN | Mon 4, Tue 5, Wed 6, Sat 9 Oct | All, or a hash-rank cap | Initial model; edge-fit subset; REF subset | Yes (offline training only) |
| EDGE ⊆ TRAIN | same | 100K hash ranks | `fit_reference` edges → schema | No (features only) |
| REF ⊆ TRAIN | same | cap (for example 100K or 1M) | PSI expected proportions; kNN history | Retrieval class column: one neutral class (counts) by default |
| CAL | Thu 7, Sun 10 | ≤ 20K–200K | Detector null windows and thresholds; post-update recalibration | No |
| HOLD | Fri 8 | split by `mix64(row_uid)`: HOLD-sel / HOLD-null | HOLD-sel: model selection and the capacity budget; HOLD-null: independent false-alarm check | HOLD-sel yes (offline); HOLD-null no |
| STREAM | Mon 11 – Sun 17 | All W-41 rows (4,821,414), or a cap | Online replay | Only released labels of label-eligible rows |
| STREAM-L / STREAM-E | — | per-row hash, default 50/50 | L: label-eligible (training; a further 30% hash share goes to gate validation). E: evaluation-only, for **final metrics in every arm** | E never |

**Weekday/weekend composition.** CAL includes a Sunday and TRAIN a Saturday; STREAM spans Mon–Sun. Within W-40, CAL days interleave with TRAIN days (Thu sits between Wed and Sat). All of them precede STREAM. This is the familiarity protocol's documented cost.

### 3.3 Scenarios: observed versus injected

| Property | Category |
| --- | --- |
| Day of each flow; day order; features; labels; prior shift across days | **Observed** |
| Within-day order | **Not observed.** `ID` order is a dataset artifact (§1.3). Default: a seeded permutation through `mix64(seed, day, position)` and the external sort (`sort_parquet`). `ID` order is a sensitivity analysis only |
| Batch boundaries; arrival rate (closed-loop or open-loop); intensity multiplier | **Simulated** |
| Label availability, budget, delay, eligible share | **Simulated** (the dataset labels every flow) |
| S1 application-holdout arrival | **Injected** |
| XS subsampling; per-service sampling | Dataset construction; affects every rate reported |

Two scenarios, each a separate `workload_id`:
- **S0, natural.** No injection. Measures natural degradation, false alarms and the pure cost of adaptation.
- **S1(f, d0), application-holdout arrival.**
  - Fold *f* uses the familiarity rule (`holdout_folds`: category-stratified, `mix64(20261128 ^ APP)`, 5 folds).
  - Its apps are removed from TRAIN, EDGE, REF, CAL and HOLD; the generator asserts 0 leaked rows.
  - In STREAM, the fold's flows are dropped before onset day d0 (default Wed 13 Oct) and kept from d0 on.
  - This positive control for detection and retraining is **artificial**. Five folds give five replicates.

### 3.4 Streaming, memory and determinism

- **Bounded memory.**
  - One day table at a time, in `chunk_rows` (65,536) HDF5 reads, using the existing `_chunks` pattern.
  - The external sort produces the within-day permutation.
  - The only O(rows) in-memory state is the per-day `row_uid` permutation: at most 1.07M × 8 B = 8.6 MB. **Target:** peak RSS ≤ 512 MiB regardless of workload size.
  - **[A]:** to be measured with StageMeter in M1. Prepare stages peaked at 381–537 MiB in M2.
- **Determinism.** Everything is a function of (source SHA-256, spec, seeds). Rebuilding on the macOS host and in the Colima container must give identical `workload_id` and file hashes. Parquet writer metadata is fixed, without timestamps.
- **Schema versioning.**
  - `schema_id = sha256` over:
    - source columns;
    - the PPI channel and position mapping;
    - dtypes;
    - the feature set (A or B);
    - constants dropped;
    - edges;
    - the missing-value rule.
  - The model, monitor and index artifacts record `schema_id`, and the kernel refuses mismatches, as `parallel_replay._load_model` does for feature names.
- **Leakage asserts:**
  - roles pairwise disjoint by `row_uid`;
  - STREAM days strictly later than every other role;
  - S1 fold apps absent outside STREAM;
  - edges fitted on EDGE only;
  - no label or key columns in feature shards;
  - E rows never in `label_plan`.

  The generator also **reports** the cross-role duplicate rate after binning, which is natural but must be disclosed.
- **Intensity and scale.**
  - Scale means larger **real** caps: up to 5.18M W-40 history and 4.82M W-41 stream.
  - An intensity multiplier repeats the **stream only**, with namespaced `row_uid`, and is labeled "replicated".
  - **History is never replicated:** under *c* copies a (k, r) query equals (⌈k/c⌉, r) on the base, an earlier review finding. Repeated queries also warm caches, which is reported.
  - Beyond XS needs a larger datazoo variant or ORIG (the 9.5 GB zip, not downloaded). Sizes and availability are **[A]**.
- **Local and AWS.** Plain Parquet and npy files plus a JSON manifest, uploaded once to an immutable S3 prefix `workloads/<wid>/`. Hosts verify the per-file SHA-256 before use. Uploading is owned by the AWS workstream.

---

## 4. Component interfaces and dependency specification

### 4.1 Interfaces (Python `Protocol`s in a new `pipeline/kernel/contracts.py`; `pipeline/interfaces.py` unchanged)

```python
class StreamReader(Protocol):          # owns: shard iteration order. Never yields labels.
    manifest: WorkloadManifest
    def batches(self) -> Iterator[StreamBatch]          # StreamBatch(t, day, row_uid: u32[n], raw: float32[n, F])
    def role(self, name: str) -> Iterator[FeatureChunk]  # offline roles; features only

class LabelOracle(Protocol):           # coordinator-only; reads the sidecar and label_plan
    def release(self, t: int) -> LabelRelease            # row_uid, y (global class ids), for rows released after batch t

class Encoder(Protocol):               # schema_id, edges; pure
    def bins(self, raw) -> np.ndarray                    # int8 [n, F]; −1 for non-finite values

class Model(Protocol):                 # model_id (sha256), schema_id, classes = GLOBAL class vocabulary
    def predict_proba(self, raw) -> np.ndarray           # float32 [n, C_global]; zero columns for classes never trained
    def nbytes(self) -> int

class Monitor(Protocol):               # owns: reference_v, thresholds_v
    def map(self, bins, proba, retrieval=None) -> MonitorCounts     # integer counts only; mergeable
    def decide(self, t, counts: list[MonitorCounts]) -> MonitorResult   # alarm, per-signal values
    def recalibrate(self, model: Model) -> None          # CAL windows rescored with the new model

class RetrievalBackend(Protocol):      # §11; immutable index during a run (v1)
    def open(self, artifact, mode) -> None
    def query(self, qbins, configs) -> RetrievalResult    # d1 [n], cells [n, classes, F+1], votes [cfg, n, classes]
    def describe(self) -> dict                           # backend id, binary sha, index sha, bytes, mode

class TriggerPolicy(Protocol):         # existing ScheduledPolicy and AlarmPolicy already satisfy this
    def opportunity(self, t, monitor_result) -> bool
    def done(self, t, performed: bool) -> None

class LabelStore(Protocol):            # append-only; spills to disk; materializes only on demand
    def append(self, release: LabelRelease) -> None
    def view(self, spec) -> TrainingView                 # lazy (row_uid, y) with byte accounting

class TrainingSelector(Protocol):      # base_plus_released | sliding_window(days) | reservoir(n); NOT retrieval-based
    def select(self, base, store, gate_split) -> TrainingSet

class Trainer(Protocol):
    def fit(self, data: TrainingSet, template) -> Model

class Gate(Protocol):                  # pure: scores in, decision out (as validation_gate.evaluate)
    def decide(self, candidate_scores, deployed_scores, y, strata) -> GateDecision

class Deployer(Protocol):              # publishes model_vK+1 for batches t+1 onward; hash-pinned
    def publish(self, model) -> ModelVersion
```

### 4.2 Ownership, lifecycle and concurrency

| Component | Owns | Lifecycle | Runs in | Concurrency boundary |
| --- | --- | --- | --- | --- |
| Workload generator | Workload artifacts | Offline, once per `workload_id` | Separate process (Linux container for HDF5) | — |
| StreamReader | Read cursor | Run | Coordinator | One reader; bounded prefetch (≤ 2 batches) |
| Encoder, Model, Monitor.map, Retrieval query | Nothing mutable (pinned versions) | Loaded at start; Model reloaded on publish | Map workers (0 = direct, N = spawned processes) | Stateless tasks, as `parallel_replay.Task`; version checks reject stale results |
| Monitor.decide, policy, LabelOracle, LabelStore, Selector, Trainer, Gate, Deployer | Ordering, versions, labels | Run | **Coordinator only** | Single-threaded decision path. Training is synchronous by default (§12 D8) |
| Retrieval index | Index file | Built offline (O5); opened at start | In process, subprocess, or a TCP service (Copilot's `flow_distributed`) | Its own thread or worker budget, counted in the run's core budget |
| Evaluator | Quality results | After the run | Separate process | — |

**Thread budget.** The total number of cores is fixed per run: map workers + RF `n_jobs` + backend threads ≤ the allotment. `OMP`, `OPENBLAS`, `MKL` and `BLOSC` are set to 1 per worker, as `run_in_vm.sh` does. Oversubscription is a confound (§6.6).

### 4.3 Multi-class monitor adapter, with `drift_psi` unchanged

- **PSI:** per-feature PSI on bins, unchanged.
- **Uncertainty:** the share of flows whose max class probability is below *c*. This is a direct generalization of `max(p, 1−p) < c`, passed as `WindowStats.uncertain`.
- **Prediction drift:** the predicted global class is added as one extra PSI "feature" (categorical, expected proportions from CAL predictions). `calibrate` then sets its threshold jointly with the feature PSIs.
- **Binary flag rate:** neutralized. The adapter passes a constant 0, so `calibrate` sets lo = hi = 0 and it never fires. **Cost:** the α/3 budget of that signal is unused, so the realized false-alarm rate is ≤ 2α/3 nominal. This must be documented in every report.
- **kNN familiarity (optional):** the share of batch flows with d1 above a band threshold τ, calibrated on CAL. It is combined with PSI as in the familiarity protocol (each at half of α) **only after** the batch-calibration fix (§6.4).

### 4.4 Dependency rules (enforced by config validation)

| If you remove… | …this breaks | Treatment |
| --- | --- | --- |
| Inference | Quality metrics; uncertainty and prediction-drift signals | Allowed only for monitor-throughput runs (`inference.enabled: false`); no quality reported |
| Drift monitor | Drift-triggered retraining | `retraining.trigger: drift` requires `drift.enabled` and `drift.mode: active` |
| Retrieval | kNN familiarity signal | `drift.signals ∋ knn_familiarity` requires `retrieval.enabled` and `retrieval.role: monitor` |
| Offline index build | Nothing functional | Allowed: `retrieval.index.prebuilt: false` builds at startup and **counts it online** |
| Labels | Retraining; gate | `retraining.enabled` requires `labels.policy.per_batch > 0` |
| Retraining | Gate | `validation.enabled` requires `retraining.enabled` |
| Gate validation share | Gate | `validation.enabled` reserves `validation.fraction` of STREAM-L; the B4u control uses the same subset (§6.2) |
| — | Rejected direction | `retrieval.role: training_selection` is refused unless `exploratory: true` (roadmap: not justified) |
| — | Binary-only strategy | `retune_threshold` is refused for multi-class tasks |

---

## 5. Configuration schema

One validated YAML per run [P]. Arms are thin overlays on a base config (§6). Validation follows `pipeline/experiment_config.py`: types, ranges, the dependency rules of §4.4, and a `placeholders` list for values the team has not agreed.

```yaml
schema_version: 1
placeholders: [labels.policy, validation.criteria, model.params, drift.alpha]   # not yet agreed

experiment:
  name: s1-fold0-B4
  arm: B4                          # label only; the component settings below are authoritative
  seeds: {model: 42, permutation: 20261127, labels: 20261128, gate_bootstrap: 0}
  output: results/ablation/<unique-run-id>     # must not exist (pipeline.snapshots.begin)

workload:
  manifest: workloads/<wid>/manifest.json
  workload_id: <sha256>            # refused on mismatch
  stream:
    batch_flows: 1000
    max_batches: null
    arrival: {mode: closed_loop}   # or {mode: open_loop, rate_flows_per_s: 50000}  — synthetic
    intensity: 1                   # >1 repeats the STREAM only, with namespaced row_uid; history is never repeated

encoding: {feature_set: B, schema_id: <sha256>}

model:
  task: APP                        # APP | CATEGORY
  family: random_forest
  params: {n_estimators: 100, max_leaf_nodes: 4096, random_state: 42}   # chosen on HOLD-sel before any arm runs
  max_model_bytes: 1073741824      # admission check; recorded per model version
  artifact: {path: models/<sha>.joblib, sha256: <sha>}

inference: {enabled: true}

drift:
  enabled: true
  mode: passive                    # passive: record only (B1); active: feeds the trigger
  signals: [psi, uncertainty, predicted_class_psi]     # + knn_familiarity
  alpha: 0.05
  q_feat: 0.99
  confidence: 0.8
  calibration: {role: CAL, windows: 200}
  recalibrate_after_update: true
  reference_refresh: none          # none | on_deploy   (§12 D7)

retrieval:
  enabled: false
  role: monitor                    # monitor | offline_analysis ; training_selection refused unless exploratory
  backend: none                    # exact_scan | packed | bitmap | bitmap_kstop | mantis_plain | rrr_classes
  mode: heap                       # heap | mmap
  transport: subprocess            # in_process | subprocess | tcp
  index: {prebuilt: true, artifact: index/<...>, sha256: <sha>}
  history: {role: REF, rows: 1000000}
  query: {configs: [[1, 111]], per_batch: all}   # d1 = (k=1, r=F); per_batch: all | <n sampled rows>
  exactness_check: {queries: 250, fail_closed: true}

labels:
  policy: {per_batch: 50, delay_batches: 10, eligible_fraction: 0.5, selection: uniform}   # simulated

retraining:
  enabled: false
  trigger: none                    # schedule | drift | random_matched | oracle_onset
  schedule: {at: day_boundary}     # or {interval_batches: 500}
  cooldown_batches: 200
  selection: {kind: base_plus_released, max_rows: 1000000}
  synchronous: true

validation:
  enabled: false
  fraction: 0.3                    # of STREAM-L by row hash; never used for training in ANY arm that reports gate controls
  criteria:
    min_validation_flows: 5000
    min_macro_f1_gain: 0.01
    max_class_recall_loss: 0.02    # on classes with ≥ 50 validation flows
    bootstrap: {n: 1000, confidence: 0.90, cluster: app}

execution:
  host_profile: colima-linux-arm64 # local-macos-arm64 | colima-linux-arm64 | ec2-<type>
  cores: 4
  map_workers: 2
  memory_budget_mib: null          # cgroup v2 cap (Linux only)

instrumentation: {sample_interval_ms: 100, pss_interval_ms: 1000, per_batch_spans: true, process_tree: true}
```

---

## 6. Baseline and ablation matrix

### 6.1 Adaptation arms (quality and cost)

Every arm runs on identical workloads (S0, and S1 × 5 folds), with the same initial model, schema, label plan and evaluation rows (STREAM-E).

| Arm | Monitor | Retrieval | Trigger | Gate | Labels consumed | Scientific question |
| --- | --- | --- | --- | --- | --- | --- |
| **B0** | off | off | — | — | 0 | Base quality of a frozen model on the stream; inference throughput floor |
| **B1** | PSI + uncertainty + prediction drift, passive | off | — | — | 0 | Monitoring overhead; false alarms (S0); detection delay (S1) |
| **B1k** | B1 + kNN familiarity, passive | monitor | — | — | 0 | Does retrieval add detection beyond PSI at a matched false-alarm rate, and at what cost? *Conditional, §6.4* |
| **B2** | passive | off | schedule (daily boundary) | — | per policy | Is retraining worth anything under this label budget? |
| **B2r** | passive | off | random_matched (B3's realized count, seeded) | — | same as B3 | Isolates the **timing information** of alarms from "retrain more often" |
| **B3** | active (PSI) | off | drift + cooldown | — | per policy | Does drift-triggered timing beat schedule and random timing at equal cost? |
| **B4u** | active (PSI) | off | drift | — | trains on STREAM-L **minus** the gate's validation share | Separates the gate's decision effect from the labels it withholds (from [scalable-adaptive-replay](scalable-adaptive-replay.md#minimum-viable-system-and-acceptance-criteria)) |
| **B4** | active (PSI) | off | drift | multi-class gate | same as B4u | Does gating prevent harmful updates, and what does validation cost? |
| **B5** | active (PSI ∨ kNN) | monitor | drift | gate | same as B4u | Full pipeline: does retrieval-based monitoring change adaptation outcomes or cost? *Conditional; otherwise B5 ≡ B4* |
| **B-orc** (S1 only) | — | off | oracle_onset (first opportunity after d0) | — | same as B3 | Upper bound for any trigger; bounds what better detection could buy |

Not included:
- **`retune_threshold`:** binary-only.
- **Incremental tree addition:** not retained, because track B found no meaningful update benefit. It can be added as a strategy later without changing the kernel.

### 6.2 Retrieval and offline-preprocessing arms (systems; exactness makes quality identical)

Each arm runs on the retrieval-using arm (B1k, or B5 if admitted) with one scenario. Every arm must reproduce the same event-trace digest.

| Arm | Backend | Preprocessing | What it measures |
| --- | --- | --- | --- |
| **R0** | none (retrieval removed) | — | The *functional* contribution of retrieval. The monitor loses a signal and decisions may change. This is B1 vs B1k, or B4 vs B5 |
| **R1** | exact unindexed scan over int8 rows (Rust `brute.rs`, the same transport as R2–R4) | none beyond binning | Baseline for any index: same answers, no index |
| **R1p** | 4-bit packed rows (B; E-A1 streaming loader) | packing | Pre-registered primary representation baseline (E-A1) |
| **R2** | bitmap C / Ck | offline build | Index speed |
| **R2o** | Ck built **at startup**, counted online | offline step disabled | Value of moving construction offline (amortization, §7.3) |
| **R3** | Mantis-inspired plain token bitmap (Mt), heap and mmap | offline build | Copilot's candidate |
| **R4** | class-grouped RRR (`rrr_classes`), heap and mmap | offline build | Memory-minimal candidate; feasibility at online query rates |
| **Rq** | best backend with `query.per_batch: n` sampled flows | — | Statistic noise vs cost. **This changes decisions**, so it is reported as a functional variant, not a systems variant |

Each R arm runs under the common cgroup budgets (as in E-A1), uncapped and capped, heap and mmap. Language and transport are held fixed: a NumPy scan against a Rust index is **not** a fair comparison.

### 6.3 What is distinguished, and how

| Operation | Implemented as | Outputs change? | Legitimate conclusion |
| --- | --- | --- | --- |
| Removing retrieval | R0 (B1 vs B1k; B4 vs B5) | Yes, possibly | Whether the kNN signal changes detection or adaptation **on this workload** |
| Exact unindexed replacement | R1 vs R2–R4 | No (trace digest equal) | The index's time, memory and cost contribution at this history size and budget |
| Disabling offline preprocessing | R2o vs R2; online vs pre-binned encoding | No | The amortization break-even point; the online cost hidden by offline work |
| Disabling retraining | B1 vs B2–B5 | Yes | Value of adaptation under the stated label budget and drift type |
| Disabling the gate | B4 vs B4u (**not** B4 vs B3) | Yes | The gate's decision effect, net of withheld labels |
| Disabling drift triggering | B3 vs B2r (timing), and vs B2 (operational default) | Yes | Information in alarm timing at equal update count |

**Disallowed** (§4.4):
- a gate without retraining;
- a drift trigger without a monitor;
- kNN familiarity without retrieval;
- retrieval-based training selection;
- `retune_threshold` on multi-class tasks;
- a replicated history.

**M4 addition: admission for alarm-triggered retraining.** Alarm-triggered final runs (B3, B4u, B4) require the drift calibration to pass a pre-registered HOLD-null check. The proposed rule is a realized rate ≤ 1.5 × α, the same form as the retrieval rule below. If the check fails, those arms are reported as not admissible on that workload (the M3 S1 result), and only the scheduled (B2), random (B2r) and oracle (B-orc) controls run there.

**PSI aggregation (M5).** The sequential B1 and the mergeable B1m with *k* workers must give bitwise-equal PSI and identical alarms (integer counts summed before smoothing; never averaged PSI). Only cost may differ.

### 6.4 Admission rule for retrieval in the online loop

B1k and B5 are run only if a **pre-registered** batch-level calibration passes on HOLD-null: the realized false-alarm rate of the kNN batch rule is ≤ 1.5 × nominal, with a Clopper–Pearson bound reported. Thresholds are fitted on CAL only.
- This addresses the 6.0% vs 1.2% transfer failure.
- If the rule fails, retrieval is reported as having **no admissible online role on this workload**. B5 ≡ B4.
- Track A's offline-analysis results are unaffected.

This is the main way the plan avoids forcing a positive result.

### 6.5 Allowed and disallowed conclusions

- **Allowed:**
  - "On CESNET-TLS22 XS, under simulated label policy P and natural drift, X costs Y and changes Z."
  - "Under injected app-holdout drift (artificial), …"
  - Component cost shares at stated history sizes and budgets.
- **Not allowed:**
  - generalization to real ISP rates (synthetic intensity);
  - real temporal order within days;
  - unseen *natural* drift;
  - session independence;
  - "Mantis" (Mantis-inspired only);
  - backend quality differences (identical by construction);
  - comparing numbers with the Android adware results;
  - novelty claims for drift-triggered gated retraining or kNN-distance OOD, which are established practice.

### 6.6 Confounders and controls

| Confounder | Control |
| --- | --- |
| Different number of retrains | B2r random-matched count; report cost per update |
| Withheld training labels (gate) | B4u |
| Model size grows across versions | `max_leaf_nodes` bound; record bytes per version; inference time per version |
| Label consumption differs (B0/B1 use none) | Report labels consumed and quality per label; same `label_plan` for all |
| Recalibration cost and timing | Identical recalibration settings in B3–B5; timed separately |
| Persistent drift with frozen references makes alarms repeat after adaptation, so "drift-triggered" degenerates to "every cooldown" | Report alarm counts after each deploy; test `reference_refresh: on_deploy` (§12 D7) |
| Threads, cores and oversubscription | Fixed core budget; one thread per worker; affinity recorded |
| Page cache and run order (mmap) | Fresh container per trial; cold and warm declared; alternating order |
| ISA and build flags (no-popcnt EC2 builds) | Record `RUSTFLAGS` and the binary SHA; one binary per comparison |
| Language and transport | The exact control uses the same language and transport as the indexes |
| Within-day order artifact | Seeded permutation primary; `ID` order sensitivity |
| Weekend composition | Per-day metrics; day-block bootstrap sensitivity |
| Platform | Quality results from one pinned Linux environment; cross-platform equality is tested, not assumed |
| Instrumentation overhead | One run with the sampler off vs on per host profile |
| Novel classes the frozen model cannot predict | Report known-class and novel-class metrics separately; global class vocabulary |

---

## 7. Unified benchmark methodology and result schema

### 7.1 Measurement boundaries

| Phase | Includes | Reported as | In online metrics? |
| --- | --- | --- | --- |
| P0 Workload generation | HDF5 read, projection, sort, write, hashing | Offline, per workload | No |
| P1 Encoder fit | Edge fit on EDGE | Offline | No |
| P2 Initial training and model selection | Fit on TRAIN; HOLD-sel selection | Offline, per model | No |
| P3 Detector calibration | CAL scoring and threshold fit | Offline | No |
| P4 Index build | Streaming build per backend | Offline, per index (amortized) | Only in R2o |
| P5 Load | Model, thresholds and index open (heap or mmap), worker spawn | Startup, cold and warm separately | End-to-end only |
| P6 Warm-up | First N_w batches (default 20) | Excluded from steady state; reported | No |
| P7 Steady-state replay | Batches N_w+1 … end | **Online** | Yes |
| P8 Adaptation events (inside P7) | Label materialization, selection, fit, validation, deploy, recalibration | Separately; also as the stall in P7 latency | Broken out |
| P9 Evaluation | Prediction ⋈ labels; bootstrap | Post-hoc | No |
| P10 Teardown and upload | Result writing, S3 | Cloud cost only | No |

**Reported totals:**
- **Online** = P7.
- **End-to-end** = P5 + P6 + P7.
- **Amortized total** = (P0 + P1 + P2 + P3 + P4) ÷ (number of runs sharing the artifacts) + P5 + P6 + P7.

All three are always reported together, so expensive preprocessing is never hidden.

### 7.2 Online performance

- **Per-batch spans** on the coordinator critical path, using `perf_counter_ns` and non-overlapping spans: `read`, `encode`, `infer`, `monitor_map`, `retrieval`, `reduce`, `decide`, `label_release`, `policy`, `adapt` (with sub-spans `select`, `fit`, `validate`, `deploy`, `recalibrate`) and `sink`. **Invariant:** the spans sum to the batch wall time ± `other`, and `other` is reported.
- **Worker spans** (`read`, `encode`, `infer`, `monitor_map`, `retrieval`) are reported as CPU-seconds and wall time per task, never added to coordinator wall time. Process CPU times (user + system) per process tree avoid double-counting parallel work.
- **Throughput:** flows/s over P7 wall time. Closed-loop gives capacity. Open-loop arrival, at fractions 0.5, 0.8 and 0.95 of measured capacity, gives latency under load. These rates are synthetic.
- **Latency:** per batch, from availability (open-loop release time, or the previous batch's completion when closed-loop) to decision.
  - Reported as p50, p95 and p99, **with and without batches containing adaptation**.
  - p99 is reported only with ≥ 1,000 steady-state batches; otherwise the maximum is labeled as such.
- **CPU utilization:** CPU-seconds ÷ (wall time × allotted cores).
- **Ingestion and I/O:** bytes read, decode time and the `read` span. S3 GET bytes on AWS.

### 7.3 Offline performance and amortization

- Build time, persistent index bytes (file) and logical payload bytes. Build peak memory: VmHWM plus cgroup `memory.peak`, in a fresh container, as in E-A1.
- Serialization and load time, cold and warm. Cold requires a fresh container and dropped caches on Linux, recorded as root-only on EC2; otherwise it is labeled "fresh process, warm cache".
- **Break-even:**
  - N\* = build_time ÷ (t_query(R1) − t_query(index)) queries;
  - batches\* = N\* ÷ queries per batch.

  Both are reported per backend, history size and budget.

### 7.4 Memory (no double counting)

- **Linux (authoritative):**
  - the cgroup v2 `memory.peak` and `memory.current` series for the whole job, split into `anon` and `file` through `memory.stat` (page cache and mmap pages are charged here);
  - per-process VmHWM polled from `/proc/<pid>/status` (as `scripts/proc_hwm.py` does);
  - PSS through `psutil.memory_full_info` at 1 s, for shared mmap indexes across workers.

  Per-process peaks are **never summed** into a host peak: summed maxima are not a simultaneous peak.
- **Steady state:** the median of the sampled cgroup `memory.current` (or process-tree PSS) over P7.
- **Per component:**
  - model bytes, from the in-memory `tree_.value`, node arrays and pickle;
  - index payload and resident pages;
  - label-store bytes, in memory and on disk;
  - PSI references;
  - workers' baseline RSS after imports.
- **macOS:** `ru_maxrss` and psutil only, no cgroups. These numbers are **not** used for memory claims.

### 7.5 Retraining and quality metrics

- **Alarms:** count, batch, day and signal.
  - On S0: the false-alarm rate per null batch, with a Clopper–Pearson upper bound.
  - On S1: the delay from d0 to the first alarm, in batches and flows.
- **Opportunities:** attempted, accepted, rejected and insufficient-evidence (with reasons).
- **Labels:** released, consumed and used in fits.
- **Training:** training rows; fit, validation, deploy and recalibration seconds; model bytes per version.
- **Quality on STREAM-E only:**
  - accuracy and macro-F1, overall, per day and per segment between deployments;
  - per-class recall;
  - known-class vs novel-class (S1) recall;
  - the counterfactual "frozen model on the same flows" difference, paired by flow;
  - uncertainty from an app-cluster bootstrap over pooled folds, with a day-block sensitivity analysis (the familiarity method).

  Margins are pre-registered before any arm is compared.

### 7.6 Cloud efficiency

- **Instance-hours:** billed seconds (launch to terminate, from instance timestamps) × instances.
- **Cost:** the instance price is recorded with its source, region and date; nothing is hard-coded.
  - Add EBS GB-month (pro-rated), S3 requests and bytes, and cross-AZ transfer for multi-host runs.
  - Split into online-only, end-to-end and amortized cost.
  - Extend the existing `scripts/aws_cost.py` field contract; do not replace it.
- **Cost per million flows** = cost ÷ flows × 10⁶, online and amortized. At native dataset rates this is dominated by idle time, so it is reported **per intensity**.
- **Scaling:**
  - strong scaling efficiency T₁ ÷ (W · T_W) at a fixed stream;
  - weak scaling at a fixed stream per worker;
  - across worker counts and instance types;
  - the communication and serialization share reported.

### 7.7 Result schema (machine-readable; written by `pipeline.snapshots`)

`run.json` (one per run) — sketch:

```json
{
  "schema_version": 1,
  "run_id": "…", "experiment_key": "…", "status": "complete | failed | oom | refused",
  "config": {"path": "…", "sha256": "…", "resolved": {}},
  "workload": {"workload_id": "…", "manifest_sha256": "…", "scenario": "S1", "fold": 0, "onset_day": "D20211013"},
  "schema_id": "…",
  "artifacts": {"model_v0": "sha256", "reference": "sha256", "thresholds": "sha256",
                "index": {"backend": "Ck", "mode": "heap", "sha256": "…", "bytes": 0},
                "binaries": {"flow_index": {"sha256": "…", "rustflags": "", "target": "aarch64-unknown-linux-gnu"}}},
  "host": {"profile": "colima-linux-arm64", "arch": "aarch64", "cpu": "…", "cores_allotted": 4,
           "memory_budget_mib": null, "kernel": "…", "cgroup": "v2", "instance_type": null},
  "software": {"git_commit": "…", "dirty": false, "python": "3.12", "numpy": "1.26.4", "sklearn": "1.7.2", "rustc": "…"},
  "seeds": {},
  "phases": {"P0": {"wall_s": 0, "cpu_s": 0, "vmhwm_mib": 0, "cgroup_peak_mib": 0, "reused": true}},
  "online": {"flows": 0, "batches": 0, "warmup_batches": 20, "throughput_flows_s": 0,
             "latency_ms": {"p50": 0, "p95": 0, "p99": null, "max": 0, "excluding_adaptation": {}},
             "critical_path_s": {"read": 0, "encode": 0, "infer": 0, "monitor_map": 0, "retrieval": 0, "other": 0},
             "worker_cpu_s": {}, "cpu_utilization": 0,
             "memory": {"steady_mib": 0, "peak_mib": 0, "anon_mib": 0, "file_mib": 0, "per_component_bytes": {}}},
  "offline": {"index_build_s": 0, "index_build_peak_mib": 0, "load_cold_s": null, "load_warm_s": 0, "break_even_queries": null},
  "adaptation": {"alarms": [], "opportunities": 0, "accepted": 0, "rejected": 0, "insufficient": 0,
                 "labels_released": 0, "labels_used": 0, "fit_s": 0, "validate_s": 0, "deploy_s": 0, "recalibrate_s": 0,
                 "model_versions": [{"version": 0, "sha256": "…", "bytes": 0, "from_batch": 0}]},
  "exactness": {"retrieval_checked_queries": 250, "mismatches": 0, "trace_digest": "sha256 of events.jsonl minus VOLATILE"},
  "quality": "written by the evaluator to quality.json; never by the online process",
  "cost": {"price_usd_per_hour": null, "price_source": null, "billed_s": null, "usd_total": null, "usd_per_million_flows": null}
}
```

Also written:
- `events.jsonl`: one line per batch, with digests, signals, alarm, version and spans.
- `adaptation.jsonl`: one line per opportunity.
- `predictions/*.npy`: int16 global class and float16 max-probability per flow, streamed.
- `measurements.jsonl`: sampler series.
- `snapshot.json`: as now.

Timing keys are added to `snapshots.VOLATILE`, so `snapshots compare` checks results, not timings.

---

## 8. End-to-end evaluation stages and the minimum experiment set

| # | Stage | Where | Arms and scale | Gate to the next stage |
| --- | --- | --- | --- | --- |
| 1 | Small local correctness | macOS ARM64 host (unit tests); Colima for HDF5 | Synthetic source fixture; a "tiny" real workload (≤ 100K TRAIN, 1 STREAM day) | Generator determinism, leakage asserts, kernel unit tests |
| 2 | Local baseline equivalence | macOS + Colima | Kernel vs `run_strategy` on the existing synthetic fixtures (Android adapter); direct vs 1 vs 2 workers; backend trace equality (R1–R4); the same `workload_id` on macOS and Linux | Identical traces; 0 retrieval mismatches |
| 3 | Memory-constrained local | Colima, cgroup v2 (relative evidence only) | B0, B1, B1k at E-A1-style budgets; R arms heap and mmap | No OOM in the admitted configurations; per-component memory reported |
| 4 | AWS single machine | EC2 Linux AMD64, one host | B0, B1 and B4 (systems tier), 3 repetitions | Matches local traces bit for bit (quality) and within ISA expectations (time) |
| 5 | AWS backend-integrated | One host | B1k or B5 with Copilot's selected backend + R1 exact control (+ R1p if not selected); heap and mmap | Trace equality; component cost shares |
| 6 | Larger workloads and parallel scaling | One host first; workers 1, 2, 4, 8 | B1 map stage (inference + PSI + retrieval) at full STREAM and larger real caps; multi-host only if one host saturates | Scaling curve with communication share |
| 7 | Final comparisons | Quality tier: one pinned Linux environment (local container or one EC2 host). Systems tier: EC2 | Quality: all arms × S0 + S1 (5 folds) × 3 seeds on S0. Systems: B0, B1, B4, B5, R-best, R1 | Pre-registered margins applied once |

**Native Linux AMD64 is required for:**
- absolute EC2 throughput, latency and cost;
- ISA-dependent kernels (popcnt, SIMD);
- EBS and slow-storage mmap behaviour;
- instance-type scaling.

**macOS ARM64 or Colima is sufficient for:**
- correctness and determinism;
- trace equality;
- quality metrics, if produced in the same pinned Linux container used for the final quality tier;
- relative cgroup-capped memory comparisons, labeled as ARM64 and VM-based.

**Minimum to support the claims (AWS-frugal):**
1. Run every quality arm locally or on a single host. Quality is platform-independent only if verified, so pin one environment and run them all there.
2. Run on AWS **only** the systems tier: about 6 configurations × 3 repetitions at full stream, plus one scaling sweep.
3. Never cross backends with B-arms on AWS; trace equality makes that redundant.
4. **Rough budget [A]:** about 15–25 instance-hours on a mid-size instance, priced at launch. For scale, the repository's example rate is m7i-flex.large at $0.0958/h (`scripts/aws_cost.py`). The A/B config caps its run at $1.00. Re-check every price before approval.

---

## 9. Staged implementation and migration plan

**Update after M1 (2026-11-28).** M1 delivered the workload generator and the first-class experiment framework that the plan below had deferred to M5. It covers:
- the registry, the unified runner (dry-run, resume, skip-verified, retry, local and container executors, job export), run records with explicit missing markers, and aggregation;
- B0 and configurable ingestion strategies (`ingestion` family).

**Update after M2 (2026-11-28).** M2 delivered:
- the coordinator (`pipeline/kernel/coordinator.py`), differentially equal to `run_strategy` on its existing fixtures, for every strategy under the scheduled and alarm policies;
- the label store with explicit label populations, leakage checks, and memory and disk backends;
- artifact adoption, so one model can be shared across platforms;
- B0 on the coordinator, equal to M1;
- the B0L arm;
- the retrieval boundary.

Results: [coordinator guide](../developer/coordinator.md) and [M2 measurements](../developer/experiment-framework.md#m2-measurements).

**Update after M3 (2026-11-29).** B1 runs on the coordinator as a monitor without a policy (`pipeline/kernel/monitor.py`, calibrate phase). It is equal to the standalone detector on real data (PSI difference 0.0; 209/209 batch decisions). It costs 4.6 ms per 500-flow batch (throughput 152K to 63K flows/s) and +0.3 MiB of anonymous memory. The S1 HOLD-null check shows the uncertainty threshold does not transfer across days for that model. Results: [B1 guide](../developer/drift-monitor.md).

**Update after M4 (2026-11-29).**
- **What was built:**
  - Retraining runs on the coordinator through the existing policy, updater and history slots, with no coordinator change: `pipeline/kernel/{adapt,gate,recalibrate}.py`.
  - The updater refits a new forest from scratch on base TRAIN data plus released labels. It is a differential match: with no released labels it reproduces the artifact bitwise.
  - The multi-class gate keeps the binary gate's structure (evidence precheck, then fit, then paired decision with a cluster bootstrap). Its criteria are macro-F1 gain and per-class recall non-inferiority, clustered by origin batch.
  - Accepted models are published as versioned, hash-pinned artifacts and swapped between batches. Rejected candidates never touch the active model (bitwise B0 predictions when every candidate is rejected).
  - After a deployment the monitor recalibrates only the uncertainty threshold, on the same CAL windows. PSI thresholds are asserted unchanged (decision 6).
- **Admission and settings:**
  - The S1 HOLD-null failure of M3 stays a negative result.
  - Alarm-triggered `purpose: final` runs are refused unless the calibration passes the proposed admission rule.
  - Scheduled, random-matched and oracle arms do not depend on it.
  - `purpose: final` is refused while the pre-registration is a draft.
- **B0 and B1:** cell ids and outputs are unchanged.
- Measurements and the engineering-run caveats are in the [retraining guide](../developer/retraining.md) and the [experiment framework](../developer/experiment-framework.md#m4-measurements).

**Update after M5 (2026-11-29).**
- **Mergeable PSI:** B1m runs on the coordinator. Tasks, the store worker and the reducer are `spark/psi_dev.py`'s; row sources are memory, store and offline bins; executors are inline and 1–4 process workers. It is byte-identical to B1 on 72 real-data cells.
- **B1d:** prepared (CESNET store export consumed unchanged by `psi_dev`).
- **Settings infrastructure:** delay and cooldown in synthetic days; suspension after a failed recalibration.
- **Measurement fixes:** cgroup CPU, and process-pool PIDs from the pool's own table.
- **Pilots:** the retraining pilot and the gate null probe change two proposals: the gate evidence minimum goes to 1,000 flows, and memory caps are set by training scale ([settings review](m5-settings-review.md)).
- **Finding:** parallel aggregation does not pay at 500-flow batches unless bins are prepared offline ([PSI aggregation §8](psi-aggregation-integration.md#8-measurements-linux-container-5-cpus-allotted-to-every-cell-3-repeats-medians)).

Remaining milestones, in order, each with its framework slice:
- **M4:** done (above). `retraining_trigger`, `validation_gate`, `label_policy` and `memory_budget` (retraining arms) are implemented.
- **M5 (done):** mergeable and parallel PSI aggregation (B1m with 1, 2 and 4 workers; B1d distributed, AWS later), with B1 kept as the sequential baseline. Family `psi_aggregation`. It reuses `bounded_replay.merged_psi`, `parallel_replay` (tasks, validated reduction, bounded dispatch) and Spark `psi_dev`. See the [audit and plan](psi-aggregation-integration.md). The instrumentation originally planned as M5 was largely delivered with M1.
- **M6:** retrieval adapters. `retrieval_backend`; `retrieval_integration` only after the pre-registered calibration.
- **M7:** parallel map stage (inference and monitor counts in workers; builds on M5). `worker_scaling`.

Measured M1 results: [experiment framework, "M1 results"](../developer/experiment-framework.md#m1-results-on-real-data-100k-row-workloads-26-verified-runs).

| Milestone | Deliverable | Reuses | New files (no edits to owned files) | Complexity [A] |
| --- | --- | --- | --- | --- |
| **M1 (first)** | Workload generator v0: S0 and S1 specs, manifest, raw and label shards, schedule, label plan, streaming reader, `--verify-from-source`, leakage asserts; B0 smoke consumer (fixed small model, ≤ 100K rows) | `cesnet_tls22_prepare` helpers, `sort_parquet`, `StageMeter`, familiarity day roles and folds (ported) | `pipeline/workload/{__init__,manifest,cesnet,reader}.py`, `configs/ablation/workload-*.yaml`, `tests/test_workload_*.py`, `docs/developer/workload-generator.md` | **M**: about 600–900 lines + tests; 3–5 days |
| M2 | Kernel: coordinator loop with `run_strategy` semantics; `LabelOracle`, `LabelStore` (append-only npy or SQLite), policies (existing classes), event sink; Android adapter for the equivalence test | `run_strategy`, `ScheduledPolicy`, `AlarmPolicy`, `snapshots` | `pipeline/kernel/{contracts,coordinator,labels,events}.py`, `tests/test_kernel_equivalence.py` | **M**: about 500–700 lines; 3–4 days |
| M3 | CESNET model and monitor adapters: global class vocabulary, capacity-budgeted RF, multi-class monitor (§4.3); calibration on CAL; B0 and B1 locally | `forest_probability`, `drift_psi` | `pipeline/kernel/{model,monitor}.py` | **S–M**: about 300–400 lines; 2–3 days, plus the capacity study on HOLD-sel |
| M4 | Adaptation on CESNET: selector, trainer, multi-class gate, B2, B2r, B3, B4u, B4, B-orc; S1 runs at the quality tier | `GatedRetrain` structure, evidence precheck | `pipeline/kernel/{adapt,gate}.py` | **M**: about 400–600 lines; 3–5 days |
| M5 | Instrumentation and result schema: spans, process-tree and cgroup sampler, `run.json`, evaluator, cost extension | `StageMeter`, `proc_hwm.py`, `aws_cost.py` fields | `pipeline/kernel/instrument.py`, `experiments/ablation_evaluate.py` | **M**: about 400–500 lines; 2–3 days |
| M6 | Retrieval adapter: NumPy oracle backend (tests), Rust subprocess backend, optional TCP backend through Copilot's coordinator; familiarity monitor; B1k and B5 behind §6.4 | `distance_histogram`, `mantis_bench`, `flow_distributed` CLIs | `pipeline/kernel/retrieval.py` | **S** (oracle) + **M** (subprocess) + **M–L** (TCP, depends on Copilot); 3–6 days |
| M7 | Parallel map stage: tasks and results generalized from `parallel_replay` (bins + multi-class + retrieval) | `parallel_replay` checks | `pipeline/kernel/workers.py` | **M**; 2–4 days |
| M8–M11 | Stages 3–7 of §8 | — | Configs and run scripts only | Budget- and approval-gated |

**Migration.**
- Existing Android experiments, `orchestrator.run` and `run_strategy` stay as they are.
- The kernel proves equivalence on their synthetic fixtures (M2) and is then used for all CESNET work.
- Retiring the older loops is a later, separate decision.

---

## 10. Correctness and regression testing strategy

All tests are focused and synthetic first. Real-data tests are opt-in through an environment variable. The full suite is not required per change; the existing focused suites listed below are.

| Layer | Tests |
| --- | --- |
| Generator | Determinism (two builds → identical hashes); role disjointness; STREAM later than every other role; S1 zero-leak; no label or key columns in feature shards; label plan only in STREAM-L, only after `delay`; batches never span days; schema id stability; bounded peak RSS on a synthetic source. The HDF5 reader sits behind a `DaySource` interface, so tests use an in-memory fake (PyTables, now a core dependency in `uv.lock`, is not needed by the tests) |
| Kernel | Equivalence to `run_strategy` (rows, log and decisions) on the fixtures of `tests/test_update_strategies.py` and `tests/test_update_policies.py`; labels never visible before release; deploy affects only t+1; stale-version rejection; deterministic events |
| Monitor | Multi-class adapter equals direct `drift_psi` calls; neutral flag never fires; prediction-drift column; integer-count merge equals `psi_from_bins` |
| Gate | Pure-function decisions on constructed score tables; insufficient-evidence route; validation rows never in training |
| Retrieval | Every backend against `distance_histogram`, including ties, missing values (−1), empty shards and d1 without radius censoring; a backend swap gives an identical trace digest; fail-closed on mismatch |
| Execution modes | Direct vs 1 vs N workers give an identical trace |
| Instrumentation | A child process allocating known bytes is captured; spans do not overlap and sum to wall time; the cgroup reader is skipped off Linux |
| Config | Every disallowed combination in §4.4 raises an error |
| Regression (existing) | `tests.test_update_strategies`, `test_update_policies`, `test_validation_gate`, `test_parallel_replay`, `test_bounded_replay`, `test_cesnet_tls22`, and `python3 drift_detection/test_drift_psi.py` |
| Golden small run | The tiny workload's manifest hash and B0 and B1 trace digests in `tests/expected/` (digests only, no data) |

---

## 11. Integration contract for the retrieval backend (Copilot's workstream)

**M2:** the contract below is now maintained as [retrieval-integration.md](../developer/retrieval-integration.md), together with the code boundary (`pipeline/kernel/retrieval.py`) and the list of unresolved dependencies.

The kernel needs only the following. Nothing here requires a particular backend to win.

1. **Semantics:**
   - Distance is the exact count of mismatching query-valid features: query bin `−1` is skipped; an unseen bin counts as a mismatch.
   - References are complete, with 1–15 bins per feature (FS-A and FS-B have 2–10).
   - Results are tie-inclusive. There are no neighbour IDs and no approximation.

   These are the semantics in [the A/B architecture](../../experiments/aws-mantis-integration/ARCHITECTURE.md).
2. **Required outputs per query batch:**
   - **d1:** the first occupied level with configuration `(1, F)`; empty if no row is eligible.
   - Optionally, class × distance cells through the exact cutoff, plus votes for the `(k, r)` configurations.
   - **One neutral class is the minimum.** Multi-class columns are optional, and none of the B-arms needs them.
3. **Inputs:**
   - the reference as int8 C-order `.npy` (rows × F), labels u8 or i16 (all zero for one class), and query int8 `.npy`;
   - the feature `schema_id` and bin counts;
   - a manifest with SHA-256 for every file.
4. **Operations and lifecycle:**
   - `build(reference, labels, out)` is offline and writes a deterministic index file;
   - `open(index, mode ∈ {heap, mmap})`;
   - `query(queries, configs) → d1 | cells | votes`;
   - `close()`.

   The index is immutable for a run (v1). Rebuilding on reference refresh is a separate `build` (§12 D7).
5. **Transport:** any of the following, behind the same Python adapter, with transport time reported separately:
   - in-process;
   - a subprocess exchanging npy files (as with `mantis_bench`);
   - TCP HST1 through `flow_distributed`.
6. **Metadata JSON emitted on every build, open and query:**
   - backend id and name;
   - binary SHA-256, `RUSTFLAGS` and target;
   - index file SHA-256 and bytes (file and payload);
   - mode and worker count;
   - per-phase wall and CPU time;
   - VmHWM, cgroup peak, anon/file and faults.
7. **Exactness:** the kernel checks a pre-registered query subset against the oracle each run. Any mismatch aborts the run. A missing shard is an error, never a zero contribution.
8. **Versioning:** a `contract_version` string. A `schema_id` mismatch is an error, never a fallback.
9. **Out of scope for the contract:** neighbour IDs, approximate search, online inserts, automatic backend selection.

**Merge-conflict surface.**
- This workstream will touch only new files plus one row in `docs/index.md`. That row is placed away from the row Copilot added.
- Do **not** edit:
  - `rust/flow_index/**` (Copilot, and E-A1's `packed_stream.rs`, `mantis_bench.rs`, `brute.rs`, `knn.rs`, `lib.rs`);
  - `scripts/ec2/**`, `scripts/local/**`, `scripts/aws_*`;
  - `configs/mantis-aws-ab.yaml`, `Dockerfile.mantis-amd64`;
  - `experiments/aws-mantis-integration/**`, `experiments/rust_distributed_check.py`;
  - `docs/developer/rust-distributed.md`;
  - `docs/plans/research-roadmap.md` (E-A1 edits it);
  - `pipeline/update_strategies.py` (track-B owner).
- E-A1 (`b2bdc4a`) and the familiarity branch are unmerged. The kernel references their artifacts by path and hash, not by importing their code, until they land.

---

## 12. Unresolved decisions, risks and assumptions

### 12.1 Decisions needed from the team (recommendation first)

| # | Decision | Recommendation | Why it matters |
| --- | --- | --- | --- |
| D1 | Task: APP (191) or CATEGORY (21) | APP primary, CATEGORY sensitivity | APP is the dataset's task and matches the familiarity folds. CATEGORY is 7× smaller per node but blurs app-novelty drift (a novel app in a known category) |
| D2 | Classifier family and capacity budget | Bounded RF (for example `max_leaf_nodes` fixed per tree; budget ≤ 1 GiB), chosen on HOLD-sel before any arm. LightGBM only if RF misses the budget at acceptable quality | The default RF is infeasible (§1, appendix A). Model memory dominates end-to-end memory |
| D3 | Role of retrieval online | Monitor-only, admitted by §6.4; otherwise offline-analysis only | Keeps the rejected similarity-guided retraining out |
| D4 | kNN batch-calibration fix | Pre-register a band-τ batch rule on CAL with a HOLD-null false-alarm check | The 6.0% vs 1.2% transfer failure |
| D5 | Within-day order | Seeded permutation; `ID` order as sensitivity | `ID` order is anti-clustered and not arrival |
| D6 | Label policy and gate margins | Pre-register `per_batch`, `delay` and margins before any comparison | Avoids tuning on outcomes |
| D7 | Reference refresh on deploy (PSI expected and kNN history) | Run frozen (equivalent to the Android semantics) **and** `on_deploy` as a declared variant | With frozen references, persistent S1 drift keeps alarming after adaptation. Index rebuild at 1M rows took 0.13–1.4 s in E-A1, which is small next to RF fits |
| D8 | Synchronous or asynchronous retraining | Synchronous (existing semantics); asynchronous later as a variant | Synchronous fits show up as latency stalls |
| D9 | Scale beyond XS | Defer; use real caps within XS first | Downloading ORIG (9.5 GB zip, 42 GB CSV) changes the storage and preparation budget |
| D10 | Shard format | Parquet (zstd) for raw features and labels; npy for derived bins | Rust readers take npy; Parquet streams by row group |

### 12.2 Risks

- **RF retraining time at 191 classes on 0.5–1M rows is unmeasured [A].** It may force a smaller quality tier, decided in M3 by measurement and recorded.
- **The familiarity calibration may fail.** Retrieval then has no online role. This is an acceptable, reportable negative.
- **Natural drift may be too mild for retraining to matter.** B2–B5 ≈ B0 on S0 is expected and informative about cost only.
- **Leakage between STREAM-L and STREAM-E** through shared sessions cannot be ruled out without client identity.
- **Weekend effects** can dominate false-alarm rates. Report per day.
- **The online kNN cost** could exceed inference by roughly 50–150× at 1M FS-B history (E-A1 rates against about 15 ms of RF inference per 1,000 Android flows; the CESNET inference time is unmeasured) **[A]**.
- **Cross-platform sklearn determinism** is not guaranteed. Pin one environment for quality.
- **The unmerged dependencies** (E-A1 loader, familiarity folds) may change before merge.
- **Concurrent work:** the Colima VM is shared (a `rust:1.100.0-bookworm` container was running during this audit). Use fresh, capped containers and unique output paths.

### 12.3 Assumptions to verify

| Assumption | How it will be verified |
| --- | --- |
| The generator peaks at ≤ 512 MiB at any workload size | StageMeter in M1 |
| Bounded RF quality on HOLD-sel is acceptable at ≤ 1 GiB | M3 capacity study |
| `forest_probability` is bitwise deterministic on multi-class matrices | M3 test |
| A backend swap gives identical traces | Stage 2 |
| Removing S1 fold flows before d0 does not leave degenerate batches | Generator reports batches per day |
| Larger datazoo variants exist with the same schema | Check before D9 |

---

## 13. Alternatives considered and rejected

| Alternative | Why rejected |
| --- | --- |
| One script per baseline (the current pattern) | Four loops already diverge (§1.2); unfair comparisons by construction |
| Extending `pipeline/orchestrator.py` | Mock decision engine; labels inside `Batch`; double scoring; not used by any adaptive experiment |
| A full rewrite on a streaming framework (Ray, Spark Structured Streaming, Flink, Kafka) | Adds framework overhead and confounds (Spark PSI and kNN comparisons were dominated by kernel choice); the dataset's native rate is ≤ 117 flows/s; no evidence that the scheduling layer is the bottleneck |
| Streaming from HDF5 in every run | Decode cost enters online timing; slow random access; harder S3 parity. Kept as a verification mode |
| Replicating data for scale | Changes kNN semantics on the history; replicated queries warm caches. Allowed only for stream intensity, labeled |
| Crossing all backends with all arms | Exactness makes quality identical; a waste of AWS time |
| Retrieval-based training-data selection | Rejected by the roadmap; feature-overlap and capture-novelty signals were negative |
| A kNN classifier replacing the RF | The roadmap rules out new classifiers. The kNN votes exist but are not a planned arm |
| Making Mantis or RRR the default backend | The winner is undecided. RRR is 30–140× slower; its role may be offline only |
| Using the Android dataset for the new evaluation | Kept only as a regression fixture; different task, labels and confounds |
| Treating `ID` order as chronological | The probe contradicts it (anti-clustered labels) |

---

## Appendix A. Probes run for this proposal (read-only, 2026-11-28)

**A.1 Row order and label drift.** Script: [`experiments/pipeline-ablation/probes/cesnet_order_probe.py`](../../experiments/pipeline-ablation/probes/cesnet_order_probe.py). Output: [`evidence/probes_20261128/cesnet_order.json`](../../experiments/pipeline-ablation/evidence/probes_20261128/cesnet_order.json).
- **Environment:** a fresh `python:3.12-slim-bookworm` container in the existing Colima VM (aarch64), 1 GiB hard cap, no swap, one blosc thread. It used the existing Linux venv, read-only.
- **Reads:** the `ID`, `APP` and `PPI_LEN` columns of every day table, in 200K-row chunks. Wall time 41 s.

```sh
D=~/data/cesnet-tls22
docker run --rm -i --memory 1g --memory-swap 1g -e BLOSC_NTHREADS=1 -e OMP_NUM_THREADS=1 \
  -v "$D/raw":/raw:ro -v "$D/env":/env:ro python:3.12-slim-bookworm \
  /env/linux-py312/bin/python -I - /raw/CESNET-TLS22-XS.h5 \
  < experiments/pipeline-ablation/probes/cesnet_order_probe.py > cesnet_order.json
```

**A.2 Random Forest capacity.** Script: [`experiments/pipeline-ablation/probes/rf_capacity_probe.py`](../../experiments/pipeline-ablation/probes/rf_capacity_probe.py). Output: [`evidence/probes_20261128/rf_capacity.jsonl`](../../experiments/pipeline-ablation/evidence/probes_20261128/rf_capacity.jsonl).
- **Environment:** macOS ARM64, a scratch venv (numpy 1.26.4, scikit-learn 1.7.2), `nice`.
- **Input:** the staged M2 FS-B bins (`B_reference`, the first N hash ranks of W-40). Peak RSS 841 MiB. Two runs gave identical numbers.
- **Indicative only:** 4 trees, one seed, int8 bins rather than raw floats, and accuracy on the 2,000 staged W-41 queries. These are not quality results.

| Task | Rows | Parameters | Nodes per tree | Pickle MB per tree | 100-tree estimate | Accuracy (4 trees) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| APP (186 classes seen) | 25K | default | 13,331 | 20.7 | 2.07 GB | 0.633 |
| CATEGORY | 25K | default | 12,613 | 2.9 | 0.29 GB | 0.644 |
| APP (189) | 100K | default | 41,648 | 65.6 | **6.56 GB** | 0.734 |
| CATEGORY | 100K | default | 39,457 | 9.2 | 0.92 GB | 0.750 |
| APP | 100K | `min_samples_leaf=5` | 11,783 | 18.6 | 1.86 GB | 0.735 |
| APP | 100K | `min_samples_leaf=20` | 3,594 | 5.7 | 0.57 GB | 0.669 |
| APP | 100K | `max_leaf_nodes=2048` | 4,095 | 6.5 | 0.65 GB | 0.691 |

Node count grew 3.1× for 4× the rows, so a default APP forest at 1M rows would plausibly need tens of GB. Only a per-tree leaf bound, which does not grow with N, gives a model size independent of training-set growth.
