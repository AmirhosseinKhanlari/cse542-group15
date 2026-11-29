# Fixed-memory RF capacity vs accuracy, and the combined retrieval-memory hypothesis: feasibility assessment

Date 2026-11-29 (final integration). Inputs: the pipeline workstream's M5 retraining pilot
(`experiments/pipeline-ablation/evidence/m5_20261129/retraining_pilot.json`), its draft final configurations
(`configs/bench/final/e4b-fixed-memory*.yaml`, uncommitted at the time of writing), and the retrieval workstream's
local memory evidence (`experiments/cesnet-tls22/evidence/scal_local_20261129/`). Estimates are labelled as such.

## Questions

1. **Fixed-memory RF capacity vs accuracy:** under one fixed memory budget, which forest capacities fit, and what
   accuracy does each buy?
2. **Combined retrieval-memory hypothesis (draft E4b):** at a fixed total budget (1,024 MiB), does a smaller exact
   retrieval index free enough memory to run a larger classifier, or to retrain on more data?

## Measured facts

| Quantity | Value | Source |
|---|---|---|
| Forest, 20 trees × 2,048 max leaves (CATEGORY, FS-B), pickled | 19.0 MB (identical at 40K/160K/400K TRAIN: the leaf cap binds) | M5 pilot |
| Model budget per version (`max_model_bytes`) | 64 MiB = 67.1 MB | proposed pre-registration; draft final base |
| Retraining process peak | 390 MB (40K TRAIN), 648 MB (160K), 1,122 MB (400K) | M5 pilot |
| Native index at 447K rows, FS-B (postings) | Ck/Ck-stream 26.0, packed 24.3, Mantis Plain 26.3, RRR 15.8 MiB; materialized-Ck build peak 95.6 MiB | retrieval local evidence |
| Native index at 5M rows, FS-B | Ck-stream 291, packed 272, Plain 293, RRR 176 MiB; materialized-Ck peak 1,051 MiB | retrieval local evidence |

## Derived (estimates)

- **Forest size scales with trees × leaves** (nodes = 2 × leaves − 1 when the cap binds): 40 × 2,048 or 20 × 4,096 ≈
  38 MB; **40 × 4,096 ≈ 76 MB > the 64 MiB model budget**. The draft E4b capacity axis would see its largest forest
  rejected by `max_model_bytes` (a pre-registration value), unless trees do not reach the leaf cap. Measure the pickled
  size of each capacity before freezing the matrix.
- **Index memory at the pipeline's reference scale** (REF = 160K TRAIN rows), scaling the 447K postings linearly:
  about 9 MiB for Ck-stream/packed/Plain and 6 MiB for RRR. The pipeline's binned feature set differs from the
  retrieval FS-B, so this is an order of magnitude, not a value. The difference between the compact backends
  (≤ ~4 MiB) and even against materialized Ck's build peak (~35 MiB) is **smaller than one capacity step**
  (+19 MB per doubling of trees or leaves) and negligible against the retraining peak (648 MB at 160K).
- **Retraining at 400K TRAIN does not fit 1,024 MiB** (1,122 MB measured peak) whatever the index: the companion
  `e4b-fixed-memory-retraining` 400K cells are expected OOM; 160K fits with ~370 MB headroom.

## Assessment

**1. Fixed-memory RF capacity vs accuracy: feasible without new algorithms.** Accuracy per capacity is deterministic
per seed (it does not depend on the memory limit unless the run is killed), so the experiment measures (a) the
macro-F1 / per-class recall of each capacity on the frozen workload and (b) whether each capacity's whole job fits a
budget (training, online and evaluation phases), with OOM kept as an outcome. What it needs:
- a capacity axis that respects `max_model_bytes` (20×2,048, 40×2,048, 20×4,096; 40×4,096 only if the pre-registered
  model budget is raised, which is a pre-registration decision, not an integration one);
- arms B0 (frozen accuracy) and B1 or R0 (monitoring cost); retraining arms only after the pre-registration is frozen;
- the scheduler's job memory limit as the budget. This is a **whole-job** cgroup budget, not the M2-M4 online-phase
  container cap; label it so. The pipeline workstream's draft adds `budget_enforcer: external` (the run verifies
  `memory.max`); until that is committed, the job limit alone still enforces and records the budget;
- the draft final workloads (`cesnet-final-*`, REF 160K) built and published as hash-pinned recipes (they are not yet
  in S3; until then the published 100K workloads are the fallback).

**2. Combined retrieval-memory hypothesis: not feasible without substantial new implementation, and not informative
at the pipeline's scale.**
- *Implementation:* the native backends (Ck-stream, packed, Mantis) are refused for Rk. A matched end-to-end
  comparison needs a persistent native session (index loaded once, many batches); the existing adapter spawns
  `mantis_bench` per batch, reloading the index (and rebuilding Ck) every call, so its memory is transient and its time
  not comparable with FAISS's in-process index. That is a Rust serving mode plus adapter, verification and a new AMD64
  build: substantial, and outside "no major redesign".
- *Effect size:* at REF = 160K the backends differ by a few MiB, an order of magnitude less than one forest capacity
  step and two orders less than the retraining peak. The answer at this scale is predetermined ("no meaningful
  capacity is freed"). Index memory matters at multi-million-row histories (5M FS-B: 176 vs 291 vs 1,051 MiB), which
  the pipeline does not use: it would need a pipeline workload whose reference is a multi-million-row history with the
  workload's own schema edges (new data engineering) on top of the persistent session.
- *Recommendation:* report the two halves separately, each measured: (i) exact retrieval memory and feasibility at
  447K-5M (R1-R3, isolated harness, enforced per-phase caps); (ii) forest capacity vs accuracy and whole-job
  feasibility under fixed budgets (above). The combination may be presented only as explicit budget arithmetic,
  labelled as a projection, never as an end-to-end measurement. Keep the draft E4b native cells blocked
  (`P2-RETRIEVAL-E2E`); its FAISS-only cells measure capacity under a budget with FAISS recording, which is (ii).
