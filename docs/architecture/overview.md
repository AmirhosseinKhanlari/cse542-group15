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
| Detector and decision engine | Mocks in the starter; real implementations need integration |
| Model updates and strategy comparison | Planned; decisions are currently recorded only |
| AWS | Planned, not implemented |

The synthetic demo exercises the connections with a synthetic distribution change. It does not implement actual unseen-family replay or validate malware detection. See [plans](../plans/next-steps.md) for outstanding decisions.

App-disjoint selection keeps whole apps on one side and can hold out selected adware families. Both strategies replay their selected rows chronologically, but the app-disjoint training data may include timestamps later than replay data. Neither strategy provides a separate drift-calibration split. See [data and partitioning](../data/partitioning.md) before interpreting results.
