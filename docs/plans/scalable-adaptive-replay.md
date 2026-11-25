# Scalable and Memory-Efficient Adaptive Network Traffic Classification with Distributed Drift Detection

**Status: authoritative project roadmap.** This is the current course-project direction; [status and next steps](next-steps.md) records project history and links to this roadmap. Architecture and benchmarks below marked **proposed** are not implemented results. Existing binary Random Forest classification, PSI-based monitoring, offline retraining and the teammate-owned AWS execution framework remain the foundation. The objective is resource-efficient adaptive classification with measured behavior, not a claim of improved unseen-family detection.

## Research questions

1. **Out-of-core replay:** Can replay reduce memory requirements while preserving the behavior of the existing in-memory pipeline?
2. **Distributed processing:** Can distributed ingestion, inference and mergeable PSI histogram aggregation improve processing scalability while preserving detection and drift-monitoring semantics?
3. **Selective retraining:** Can selective full retraining reduce unnecessary model updates and computational costs without sacrificing detection performance?

Each is an empirical question. Equivalence of two implementations of the **same policy** is a different claim from comparing the detection performance of **different policies**. Both require measurements.

## Motivation and current evidence

| Established observation | What it supports—and does not |
| --- | --- |
| [E2 Part A](../experiment-results/retraining-part-a.md) found +0.4 to +0.5 percentage points of Selfmite recall after 20× weighted cross-capture retraining; [Part C](../experiment-results/retraining-part-c.md) found no held-out Benign2017 FPR improvement at matched known-family recall. | Tested retraining did not meaningfully repair those shifts. Selfmite is one recording stream and Part C one campaign; this does not rule out all useful adaptation. |
| [Capture novelty A/B/C/E](../developer/capture-novelty-feasibility.md) produced macro AUROCs .5075/.4989/.5237/.5288; the frozen criteria gave a no-go for the tested novelty triggers. | Stop treating unseen-family novelty gains as the primary objective. This does not prove that every possible representation is ineffective. |
| The [binary capture-score audit](capture-auc-audit.md) verifies .980 AUC on the recorded development captures, but only 60 of 35,374 positive–negative pairs share a recording date. | Do not treat .980 as new-campaign generalization or compare it directly with flow-level AUC as an improvement on the same task. |
| The [evidence precheck](../developer/validation-gate.md#fit-first-versus-evidence-first-benchmark-2026-11-22) avoided 4 of 6 fits, with six identical decisions and 130,000 bitwise-identical probabilities; one sequential local pair saved 272.38 s wall time. | A real optimization relative to the fit-first *gate*, not evidence that fewer updates preserve quality relative to unconditional retraining. The timing and fraction saved are not universal. |
| The [disk-backed prototype](../developer/bounded-replay.md) matched the 130-batch scheduled-gate event stream; a synthetic fixture exercised an accepted update. In training-free runs of 130k, 520k and 1.04M repeated flows, process peak RSS did not grow proportionally. | Initial equivalence and replay-only scaling evidence. In the adaptive run, disk peak RSS was **3,551 MiB vs 3,242 MiB** in memory; no lower end-to-end peak or speedup was demonstrated. |
| The same prototype reduces PSI from partitioned integer histograms and matches the existing local detector. | Local numerical correctness on tested fixtures and windows, not distributed execution, network-cost evidence or a Spark speedup. |
| The [AWS job wrapper](../developer/aws.md#first-full-run-2026-11-22) recorded a first full EC2 run. | Frozen inputs and job packaging exist. Independent jobs are not distributed inference or distributed RF training; new system integration remains planned. |

**Hypotheses to test:** bounded replay can reduce replay-only memory at larger sizes; parallel workers plus local PSI combiners can improve useful throughput after startup and communication; and a selective policy can save total cost while meeting a predefined detection-quality budget. None is currently established as an end-to-end or distributed improvement.

## Proposed architecture and responsibilities

```text
versioned data + splits + frozen replay plan
    -> bounded ingestion / stable ordered batch IDs and row identities
    -> inference workers [one pinned model version for each batch]
    -> per-window PSI bin counts + prediction summaries
    -> ordered reducer / combined alarm using pinned reference and thresholds
    -> delayed label release -> existing scheduled or alarm policy
    -> evidence precheck -> full RF candidate fit -> validation -> accept / keep
    -> immutable per-batch events, model versions, metrics and cost snapshot
```

**Data and replay.** A bounded reader and plan generator are responsible for deterministic application membership, row order, stable IDs and output partitioning. A model version and reference/threshold version must be bound to every batch. Labels and metadata remain separate from features. Plan construction and evaluation population selection are not model inputs.

**Inference and monitoring.** Inference workers return ordered probabilities and hard predictions under the batch's pinned model. Parallelism must not reorder outputs or accidentally mix versions. For PSI, all workers use the **same frozen feature order, reference edges and window IDs**; they produce integer `(window, feature, bin)` counts and valid-value counts. Reducers sum counts first, then apply the existing edge conventions, missing-value handling, smoothing and PSI once. Flag and uncertainty counts must be merged against the same predictions. The combined alarm is evaluated only for the complete window. Never average shard PSI values.

**Policy, labels and updates.** The coordinator scores batch `t` before labels from `t` can be available, releases only the prescribed delayed labels, applies the existing schedule or alarm policy, and publishes an accepted model only to subsequent batches. Evidence sufficiency before training and candidate-quality validation after training are separate decisions. Preserve the precheck criteria and package separation unless a new comparison explicitly specifies otherwise. Full Random Forest retraining rebuilds the forest; it is not an incremental update to existing trees.

**AWS.** The teammate owns infrastructure. Agree on immutable S3 input manifests, model/reference hashes, code/environment identity, worker inputs and result collection using the existing [AWS contract](../developer/aws.md#contract). Current EC2 wrappers execute one job per instance; Spark execution, distributed model broadcast and coordinated reducers are not implemented by them. Do not change teammate-owned infrastructure as an implicit part of this plan.

## Reuse and missing functionality

| Component | Current reusable work | Missing for the proposed MVP |
| --- | --- | --- |
| Binary classifier | 57-feature Random Forest, saved model, deterministic parallel tree scoring and threshold behavior | Consistent single model-version artifact across distributed workers; measured batch inference and transfer costs. The generic orchestrator's classifier/detector path can score twice, while the offline runner already shares probabilities. |
| Ingestion and replay | External Parquet sort and bounded readers; staged ordered-batch SQLite/Parquet [proof of concept](../developer/bounded-replay.md) | Out-of-core creation of the original mixed replay plan, stable row IDs and disk-bounded plan/index access; reserve-safe physical source isolation. The existing plan was built in memory. |
| Labels and training | Delayed releases, scheduled and alarm policies, full retrain and opt-in gate in the offline runner | Bounded or spilled cumulative label state at update time; independent measurements of label join, candidate fit and validation. sklearn full-forest training and model coexistence remain in memory. |
| PSI | Existing frozen-bin PSI, alarm thresholds and local integer-count combine proof | A distributed keyed combine/reduce and comparison against the sequential detector, including order, boundaries, empty bins, NaNs, uncertainty and flag-rate semantics. |
| Coordination | Existing deterministic batch order and model handling in offline code | One explicit ordered coordinator for batches, delayed labels, policy/cooldown, candidate validation, model publication and detector recalibration. The generic orchestrator's decision engine is still a mock. |
| Reproducibility | Dataset/model signatures, snapshots, saved plans, cache controls and AWS input bundles | Pin distributed reference/threshold/schema and partition manifests; verify worker model hash and model-version transitions. Existing dataset v2 code is opt-in; its full artifact and app-group split are not yet validated. |

**Reserve constraint:** v3 readers guard the selected capture IDs, but the shared source Parquet may be physically scanned before filtering. For a workload requiring physical non-access, create a separately verified development-only source without reading the reserved data as part of a new evaluation, or obtain such an artifact from a teammate. Do not disable the reserve guard or use final-test labels to tune a system.

## Minimum viable system and acceptance criteria

The MVP is a **local equivalence-checked adaptive replay** plus a **small distributed PSI/inference demonstration**, with reproducible artifacts and resource reporting. An AWS run uses the teammate's agreed execution mechanism if available; a local distributed run can establish the software path, but cannot be presented as an AWS benchmark. A result can be correct even if it does not speed up.

### Correctness gates — mandatory

- On the same development plan, data, model and software environment, compare in-memory and disk-backed replay **per batch**: exact ordered row IDs, batch membership, label IDs and release times, model/reference versions, hard predictions, drift alarm booleans, policy opportunities, gate reasons and deployment decisions. Require bitwise-equal probabilities where deterministic scoring supports them; record any justified numeric tolerance for PSI and require identical alarm decisions even near thresholds.
- Exercise insufficient-evidence rejection **and a synthetic accepted update**, then verify subsequent batches use the accepted model and the correct detector recalibration. Test scheduled and alarm-triggered paths, cooldown and labels delayed across an update. Test edge ties, missing/nonfinite values and empty-bin behavior for PSI.
- Training, validation, evaluation and metadata roles must remain separated by the existing manifest and delayed-release rules. Report the effective APK/session counts. No candidate or threshold may use unreleased or evaluation-only labels.
- Compare full-event logs or checksummed identities **and** provide counts sufficient to locate any mismatch. Any unexplained mismatch is a failure of equivalence, not a performance result.

### Resource and policy gates — measurable, not predetermined wins

- Report original and disk-backed plan preparation and replay **separately**, including source/index construction, time, peak RSS and temporary/final disk bytes. Evaluate at the original workload and at least two larger, clearly labeled synthetic replay volumes in fresh processes while holding batch size, label-release budget per batch and model fixed. Show the memory-versus-volume curve, not a single peak. Repeated traffic measures systems scaling, not independent malware data.
- Measure adaptive update-time peak RSS and sklearn fit time separately from training-free replay RSS. Cumulative-label disk usage and update-boundary materialization must be explicit. Do not call the full system out of core until both are bounded or clearly excluded from the claim.
- On fixed windows and versioned inputs, report sequential versus distributed counts, PSI, predictions and alarms; integer counts must match exactly. Record elapsed time, rows/s, worker count and memory, setup/model broadcast, serialization, shuffle/network bytes, spill and slowest partition. Report a slowdown or crossover point if distribution does not pay off.
- Compare **frozen, scheduled full retrain, alarm-triggered full retrain and evidence-gated full retrain** on the same replay and label-release schedule. Include unconditional full retrain on both all released labels and the gate candidate's non-validation subset to distinguish gate effects from withheld training data. Record recall, benign FPR, fits, accepted/rejected/insufficient-evidence outcomes, investigations, labels/APKs, training/validation time and total cost. A selective policy may be called quality-preserving only if it meets a **predeclared** recall/FPR non-inferiority budget on held-out evaluation data; the existing four-fit saving alone does not establish that.

The team must fix the workload, number of repetitions, resource limits and non-inferiority margins **before** looking at the new comparison. The MVP does not require a positive accuracy gain or forced speedup. Report inconclusive or negative outcomes.

## Prioritized implementation roadmap

For the approved local multiprocess interface, milestones, resource controls and implementation checklist, see [local parallel adaptive replay](local-parallel-replay.md).

1. **Freeze the comparison and strengthen the local reference.** Record v1 data, group, forest, reference, threshold, saved plan and software hashes. Use the current development split, existing delayed-label semantics and unique output directories. Extend equivalence tests for accepted updates and detector recalibration before performance work. Decide quality margins and cost accounting. No reserved final-test access.
2. **Complete disk-backed adaptive replay.** Replace dependence on an already materialized plan with a reproducible out-of-core plan/index path that preserves the selected order; spill cumulative released-label state. Keep sklearn RF fitting explicitly in-memory and isolate its peak. Add scheduled and alarm-triggered replay with correct model-version and post-accept recalibration semantics. Compare with the unchanged in-memory runner.
3. **Implement one small distributed processing slice.** With the teammate, choose a manageable Spark or equivalent local-worker environment. Start with frozen windows and shared-bin PSI counts; add batch inference using a pinned model only after the histogram equivalence contract works. Keep the coordinator's policy decisions ordered. Benchmark startup and communication against local sequential execution; do not assume distributed work is faster.
4. **Evaluate selective updating.** Replay the policy arms and fair label-allocation controls described above, using the same fixed sequence and budgets. Separate a skipped fit for insufficient evidence from a validated rejection. Report quality–cost trade-offs even if the gate remains frozen or fails the quality budget.
5. **Coordinate an AWS run and finish the report.** The AWS owner decides infrastructure and job packaging. Pass immutable manifests and collect versioned snapshots; compare like-for-like machines and versions, and report whole-job cost as well as compute-only time. Existing EC2 job execution does not establish Spark scalability. Advanced fault tolerance, exactly-once recovery and checkpoint restoration are **optional**, beyond the course MVP.

## Benchmarking and interpretation

- **Equivalence first:** do not interpret performance until the required output and policy checks pass. Keep baseline and optimized rows, windows, labels, model/threshold versions, seeds and operating point identical for an implementation comparison.
- **Timing:** repeat both variants on the same host and software stack; alternate order where practical, report median and range, cold/warm cache policy, preparation versus replay, model loading, inference, monitoring, label handling, fit, validation, recalibration and output. Report full elapsed time and initialization; do not sum overlapping timers.
- **Memory:** fresh-process peak RSS and sampling, training-free versus full adaptive replay, per-worker and aggregate distributed peaks, and disk-backed state growth. A whole-process RSS sample during fitting is not the fit's isolated memory allocation. Report batch size, queue limits, active keys and cumulative labels.
- **Throughput and communication:** rows/s and windows/s over original and increasing systems-only volumes. Measure bytes read/written, serialized partials, model transfers, shuffle/network bytes, spill, worker count and skew. Repeating captured flows must be labeled synthetic and never treated as more independent apps.
- **Retraining cost and quality:** fit attempts, actual refits, precheck skips, gate outcomes, training and validation seconds, labels and distinct APKs, latency to usable labels, recall and benign FPR on the same held-out packages, and optional analyst-cost assumptions. Do not infer that a rejected candidate was harmful or that an alarm caused a real-world shift.
- **Provenance:** unique output paths and self-describing snapshots containing source hashes, dataset/manifest/model/plan/reference/threshold hashes, configs, seeds, hardware, library versions, worker layout and code version. Random Forest refits can differ across architectures and library versions; compare fitted arms within one controlled environment, and separately verify saved-model inference portability.

## Limitations and risks

- CICAndMal2017 capture labels apply to all flows, including routine traffic; flow recall is not proof each flow is malicious. APK hashes are not independent devices or sessions. Date, source, reboot and capture protocol may drive both model scores and apparent shifts. Replay is a controlled simulation, not a reconstruction of natural deployment drift.
- The gate has very few independent positive validation groups: two Selfmite APKs are one recording stream and fall on the validation side under the default split. Evidence minima are heuristics; repeated validation is not a sequential statistical guarantee. Selective retraining may be unable to establish non-inferiority or may merely stay frozen.
- The current disk proof of concept reads cumulative labels at update time, uses a passive frozen detector, and lacks alarm-triggered updates and recalibration. Its training-free 8× memory observations do not prove end-to-end bounded memory.
- The dataset v2 cleaner and added metadata are opt-in; the development artifact, app-group-disjoint split and compatibility checks remain unfinished. Do not silently replace v1 inputs or reuse a v1 model or plan on v2.
- Worker/model transfer costs, shuffle overhead, skew and small-window startup can make distributed execution slower. One EC2 instance per existing job is not a cluster. The local-vs-EC2 historical refits differed under different environments; conclusions must use controlled same-environment comparisons.
- Original proposals, locked preregistrations and negative results remain in the [research history](../index.md#research-plans-and-history) and [results index](../index.md#results). This roadmap changes priorities, not the historical evidence.
