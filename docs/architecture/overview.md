# Architecture overview

The project aims to assess malware detection as traffic changes, comparing model update strategies and costs. The initial goal is a local demo; AWS integration is planned later.

```text
Cleaned Parquet -> disk-backed global sort -> sorted Parquet
               -> partition by timestamp or app ID
               -> training batches + sequential replay -> classifier -> drift detector
                                                   -> decision engine -> results
```

The orchestrator connects the replay, classifier, detector, and decision engine. It evaluates predictions using labels and records decisions; it does not execute retraining. For the exact component contracts, see [developer interfaces](../developer/interfaces.md).

| Component | Current status |
| --- | --- |
| Data cleaning | Script and reports exist; cleaned flow file is generated locally and Git-ignored |
| Partitioning | Global-timestamp or app-disjoint selection over sorted Parquet; legacy CSV path loads in memory |
| Replay and orchestration | Implemented locally |
| Classifier | Standalone Random Forest baseline with batch evaluation and persistence |
| Drift detector | Teammate implementation integrated through a calibrated adapter; real-data calibration is not yet available |
| Decision engine | Mock |
| Model updates and strategy comparison | Planned; decisions are currently recorded only |
| AWS | Planned, not implemented |

The synthetic demo exercises the connections with a synthetic distribution change. It does not implement actual unseen-family replay or validate malware detection. See [plans](../plans/next-steps.md) for outstanding decisions.

App-disjoint selection keeps whole apps on one side and can hold out selected adware families. Both strategies replay their selected rows chronologically, but the app-disjoint training data may include timestamps later than replay data. The real-data experiments use shared [app groups](../data/app-groups.md) that also set aside validation and detector calibration apps; the detector's false-alarm rate on independent unchanged traffic is still unvalidated. See [data and partitioning](../data/partitioning.md) before interpreting results.

The [drift adapter](../developer/drift-detection.md) uses separately calibrated PSI, classifier flag-rate, and uncertainty signals; it does not consume replay labels. The synthetic integration demo uses this adapter and a mock decision engine.
