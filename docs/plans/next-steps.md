# Next steps and team decisions

The local data partitioners, Random Forest baseline, and calibrated drift adapter are implemented. The selected demo baseline is the [unweighted Random Forest at a 0.20 threshold](../developer/classifier.md#selected-baseline-for-the-local-drift-demo); a threshold wrapper and dedicated real-data replay implement this choice; the original classifier default remains unchanged. See [architecture](../architecture/overview.md) and [baseline results](../developer/classifier.md) for current behavior; the existing decision engine is a mock.

1. Agree on app-disjoint training, **independent calibration**, and replay manifests, including known and unseen families. The existing app split has no calibration partition and is not a causal time cutoff.
2. Agree on the no-change traffic mixture, window size, false-alarm target, and whether a drift-free warm-up is justified. Validate thresholds on held-out calibration data before real replay; see [drift calibration](../developer/drift-detection.md).
3. Decide when ground-truth labels become available and how known-family and unseen-family metrics will be reported. Avoid using replay labels for alarm calibration or model selection.
4. Define what an incremental Random Forest update means and how the decision engine compares update and full-retrain costs. Neither real retraining nor cost-aware decisions are implemented.
5. Compare strategies on clearly specified, comparable evaluation data, then consider AWS storage and orchestration after the local pipeline is stable.
6. **Resolved 2026-11-07:** impossible negative feature values. Cleaning now drops 583 flows with overflowed header-length or segment-size values and sets 3,005 negative `Flow IAT Min` values to 0 ([cleaning step 8](../../data-cleaning/README.md#what-the-script-does-and-why)). This is dataset v2 (1,617,519 flows). Earlier models, sorted files and app lists are v1 artifacts: `_app_partition_signature` in `experiments/random_forest_baseline.py` records the sorted file's SHA-256, so they are rejected on v2. Regenerate the sorted file and retrain when the team freezes the shared app lists (step 1), so the data changes only once.

**Capture schedule (verified 2026-11-07).** Capture timestamps separate the classes. All adware was captured 13–16 June 2017, before almost all benign traffic. Timestamp-ordered replay therefore reflects recording sessions and class mix, not temporal drift. This affects how the existing chronological replay results are read and favors controlled replay streams; see [capture schedule](../data/partitioning.md#capture-schedule).

The [global-time baseline](../developer/classifier.md#real-data-baseline-results) has no adware in replay; the [app-disjoint baseline](../developer/classifier.md#app-disjoint-real-data-results-2026-11-02) has both classes, but mixes known and unseen families. Its score is not directly comparable to the global-time score. A preliminary real-data detector replay has been run, but its thresholds and false-alarm behavior have not been independently validated; see [the diagnostic](../developer/drift-detection.md#exploratory-real-data-replay-2026-11-03).

Known technical debt includes two forest traversals per batch for predictions and probabilities, no detector artifact provenance or checkpointing, a memory-resident Random Forest training matrix, and old raw ZIP commits retained on local backup/`wenjun` history. The rewritten `main` excludes them; the ZIP files are ignored and retained locally. Coordinate before publishing those older branches.


## Suggested parallel work and dependencies

| Priority | Work and deliverable | Dependencies / coordination |
| --- | --- | --- |
| 1 | **Data/evaluation owner:** define reproducible app-disjoint train, calibration and replay manifests, including known/unseen families and time-order assumptions. | Agree label availability and prevent the same app appearing in more than one partition. |
| 1 | **Drift owner:** adapt the teammate's existing reference and threshold calibration workflow to the shared manifest and model, then validate false alarms on held-out calibration apps. | Requires the manifest, no-change mix, window size, and calibration policy; the standalone detector has calibration code, but the shared pipeline has no real calibration path yet. |
| 1 | **Classifier owner:** evaluate baseline quality separately for known and unseen families and agree how a frozen model is identified and reused. | Requires the shared manifest; avoid tuning on replay evaluation labels. |
| 2 | **Orchestration owner:** connect the calibrated detector to real replay and persist per-batch detector signals, model version, and evaluation metrics. | Requires frozen classifier, calibration artifacts, and agreement on label timing; current baseline experiment bypasses the detector. |
| 2 | **Retraining/decision owner:** define the actions, label requirements, incremental Random Forest update semantics, and a measurable cost model; implement behind existing interfaces. | Can design and prototype in parallel, but integration depends on label policy and detector/model contracts. The current decision engine is a mock and no updates are executed. |
| 3 | **Evaluation owner:** run the four strategies on the same replay and report precision, recall, F1, confusion matrices, detection behavior, and compute cost. | Requires calibrated replay, model updates, a real decision engine, and consistent measurement. |

AWS migration follows a validated end-to-end local experiment. The two baseline runs used different splits and cannot establish a controlled improvement. The existing drift adapter obtains predictions and probabilities in separate model traversals; optimize only if measurement shows this matters.

The [matched seen/unseen-family diagnostic](../developer/drift-detection.md#matched-seenunseen-family-comparison-2026-11-03) produced 2/25 control alarms and 1/25 Selfmite-window alarms. Expand to multiple splits and families and validate calibration before drawing general conclusions.

A [LightGBM comparison](../developer/model-comparison.md) improved precision but reduced adware recall and F1 on this split; neither model generated a Selfmite-only alarm in the matched test. Consider separate validation for model/threshold tuning, then repeat across families and splits.

A small [classifier search](../developer/model-search.md) selected a class-balanced Random Forest at a validation-chosen 0.20 threshold; it increased replay recall and false positives. A separate matched detector check on reserved calibration apps found no Selfmite-only alarms for the selected model; repeat across app splits and families.

The [threshold check](../developer/model-search.md#threshold-check-2026-11-04) found that the existing unweighted forest at a validation-selected 0.20 cutoff had similar replay F1 to the balanced forest at 0.20, while both flagged substantially more benign traffic than the original 0.50 cutoff. The team selected the unweighted forest at 0.20 for the local demo to prioritize recall; the threshold was applied and detector calibrated for the exploratory real replay; independently validate no-change behavior before interpreting alarms. Validate the tradeoff across more apps and families.

A [nested app-coverage experiment](../developer/app-coverage.md#results-2026-11-04) found only a small overall recall gain from 579 to 822 training apps and no Selfmite recall gain. Since most added apps were benign, test adware-app coverage separately with a fixed benign contribution and multiple held-out families.

The controlled app-coverage experiment in [App coverage experiment](../developer/app-coverage.md) found improved overall F1 with more adware training apps at fixed training-flow counts, but held-out family recall remained low. Additional held-out families and app-balanced sampling were evaluated as described below; reserve a fresh test split before final performance claims and detector calibration decisions.

The subsequent Dowgin, Gooligan and Youmi holdouts also improved overall F1 with more adware training apps, while held-out-family recall varied. App-balanced sampling improved held-out-family recall in five of six comparisons, with modest and inconsistent effects. Reserve a fresh test split and investigate per-app/family errors and label provenance before treating either sampling policy as a final choice; see the [experiment results](../developer/app-coverage.md#balanced-sampling-across-apps).

The [0.20-threshold chronological replay](../developer/drift-detection.md#selected-020-baseline-chronological-real-replay-2026-11-04) processed 917,953 flows with model-specific calibration. The detector alarmed on 80 of 91 full batches; differing class mixtures mean these are not validated detection or false-alarm rates. Prioritize independent calibration validation and controlled comparisons before decision-engine or retraining integration.
