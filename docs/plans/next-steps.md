# Next steps and team decisions

The local data partitioners, Random Forest baseline, and calibrated drift adapter are implemented. See [architecture](../architecture/overview.md) and [baseline results](../developer/classifier.md) for current behavior; the existing decision engine is a mock.

1. Agree on app-disjoint training, **independent calibration**, and replay manifests, including known and unseen families. The existing app split has no calibration partition and is not a causal time cutoff.
2. Agree on the no-change traffic mixture, window size, false-alarm target, and whether a drift-free warm-up is justified. Validate thresholds on held-out calibration data before real replay; see [drift calibration](../developer/drift-detection.md).
3. Decide when ground-truth labels become available and how known-family and unseen-family metrics will be reported. Avoid using replay labels for alarm calibration or model selection.
4. Define what an incremental Random Forest update means and how the decision engine compares update and full-retrain costs. Neither real retraining nor cost-aware decisions are implemented.
5. Compare strategies on clearly specified, comparable evaluation data, then consider AWS storage and orchestration after the local pipeline is stable.

The [global-time baseline](../developer/classifier.md#real-data-baseline-results) has no adware in replay; the [app-disjoint baseline](../developer/classifier.md#app-disjoint-real-data-results-2026-11-02) has both classes, but mixes known and unseen families. Its score is not directly comparable to the global-time score. The real-data detector has not yet been calibrated or validated.

Known technical debt includes two forest traversals per batch for predictions and probabilities, no detector artifact provenance or checkpointing, a memory-resident Random Forest training matrix, and previously committed raw ZIP archives in Git history. The current ZIP files are ignored and retained locally; removing old history requires a separate team decision.
