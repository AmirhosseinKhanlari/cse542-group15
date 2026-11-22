# Architecture overview

The project builds a drift-aware Android adware detector that updates its model only when a candidate is validated as better ([goal and roadmap](../project-roadmap.md)). Development is local first; AWS integration is owned by a teammate.

## Current local pipeline

```text
Cleaned Parquet -> disk-backed global sort -> sorted Parquet
               -> app groups (training / validation / detector calibration / replay / reserved final test)
               -> training batches + replay batches -> classifier -> drift detector
                                                   -> decision engine (mock) -> results
```

The orchestrator connects the replay, classifier, detector and decision engine. It evaluates predictions using labels and records decisions; it does not execute retraining.

Retraining is studied **offline**, in separate experiments that replay batches with delayed labels and apply update strategies: [update comparison](../developer/update-comparison.md), [alarm policy](../developer/alarm-policy.md) and the E2 retraining ladder.

For the exact component contracts, see [developer interfaces](../developer/interfaces.md).

## Proposed pipeline (not implemented)

```text
replay batches -> classifier -> drift detector -> (drift + enough labels?) -> train candidate(s)
               -> validate against the deployed model on independent labeled data
               -> deploy if improvement and safety criteria are met, else keep the current model
```

## Implementation status

| Component | Status |
| --- | --- |
| Data cleaning | Implemented. Script and reports are in the repository; the cleaned file is generated locally and ignored by Git. |
| Global sort, partitioning, app groups | Implemented. Package-disjoint v3 groups, with the reserved final test guarded by the readers. |
| Replay and orchestration | Implemented locally. |
| Classifier | Implemented: Random Forest baseline with persistence and a 0.20 threshold wrapper. |
| Drift detector | Implemented. The teammate's PSI, flag-rate and uncertainty detector runs through a calibrated adapter, with mixed-batch real-data checks. |
| Offline retraining experiments | Implemented: keep, incremental, full retrain and threshold-only strategies; scheduled vs alarm-triggered updates; caching and run snapshots; E2 Stage 0 tooling. |
| E2 Stage 0, Part A and Part C | Done (offline experiments; see the results pages). Part B not started. |
| AWS integration | In progress, owned by a teammate. |
| Decision engine in the orchestrator | Mock. |
| Candidate validation gate | Experimental and opt-in: implemented as an offline update strategy (`GatedRetrain`) with tests and a real-data smoke test ([guide](../developer/validation-gate.md)). Not yet in the orchestrator; acceptance criteria are placeholders; not yet evaluated. |
| Evidence-first precheck | Implemented in the gate: evidence minimums are checked before a candidate is fitted. On one v1 replay it gave identical decisions with 4 fewer fits and 56.8% less wall time ([benchmark](../developer/validation-gate.md#fit-first-versus-evidence-first-benchmark-2026-11-22)). |
| Dataset v2 cleaner | Merged as opt-in (`data-cleaning/v2/`). v1 stays the default; the full v2 artifact is not yet validated ([status](../plans/next-steps.md#dataset-v2)). |
| HMM / temporal modelling | Feasibility check done; stopped (no order advantage). |
| Selective deployment in the live pipeline | Planned. |
| Pipeline-integrated retraining, end-to-end evaluation | Planned. |

The synthetic demo exercises the connections with a synthetic distribution change. It does not implement actual unseen-family replay or validate malware detection. See [status and next steps](../plans/next-steps.md) for current priorities.

App-disjoint selection keeps whole apps on one side and can hold out selected adware families. Both strategies replay their selected rows chronologically, but the app-disjoint training data may include timestamps later than replay data. The real-data experiments use shared [app groups](../data/app-groups.md) that also set aside validation and detector calibration apps; the detector's false-alarm rate on independent unchanged traffic is still unvalidated. See [data and partitioning](../data/partitioning.md) before interpreting results.

The [drift adapter](../developer/drift-detection.md) uses separately calibrated PSI, classifier flag-rate, and uncertainty signals; it does not consume replay labels. The synthetic integration demo uses this adapter and a mock decision engine.
