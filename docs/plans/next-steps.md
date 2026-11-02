# Next steps and decisions

These are planned work, not implemented features:

1. Obtain the cleaned flow dataset and run the global Parquet sort and validate real-data correctness, temporary disk use, and peak memory.
2. Agree on app-disjoint and known/unseen-family evaluation, calibration data, and when labels become available. The current time split does not enforce these.
3. Evaluate the Random Forest baseline on real data and inspect teammates' classifier and drift detector interfaces, calibration needs, and tests; connect components using agreed contracts or adapters.
4. Define what an incremental Random Forest update means, then integrate retraining and cost-aware decisions with their owner.
5. Add aggregate metrics and strategy/cost comparisons; the baseline already reports per-batch precision, recall and F1.
6. Consider AWS execution and storage after the local pipeline works.

The immediate demo can continue using clearly labeled mocks where a real component is unavailable.

The real-data baseline has been run; see [results and limitations](../developer/classifier.md#real-data-baseline-results). Its replay contains no adware and has a high false-positive rate, so the next evaluation design must address app separation, family coverage, and calibration before detector integration.

An app-disjoint baseline has also run with both classes in replay; see [its results](../developer/classifier.md#app-disjoint-real-data-results-2026-11-02). The next evaluation should separate known-family and unseen-family metrics and establish a calibration partition before integrating drift detection.
