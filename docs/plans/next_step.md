# Next steps and team decisions

## Immediate priorities after the local policy comparison (`fc55744`)

The local experiment is ready to demonstrate **whether an alarm improves update timing**. On the same 130,000 replay flows and label budget, scheduled full retraining made 6 refits in 130 seconds of training for 64.0% Selfmite recall; alarm-triggered full retraining made 8 refits in 172 seconds for 64.1%. This supports a policy comparison on this replay, not a deployment accuracy claim: the frozen classifier caught 64.2% of flows from the two Selfmite captures and flagged 35.3% of benign flows in the normal phase and 43.0% in the benign-shift phase. Report recall and benign false positives alongside cost, rather than headline overall accuracy. See the [final results](../experiment-results/update-comparison.md#2026-11-20-final-results-after-the-second-review).

1. **Make routine regression checks fast.** Use a small deterministic replay fixture that exercises a delayed label release, an alarm, and an effective update. Snapshot expected event order, update counts, and confusion matrices. On each test run, recompute those outputs with the current code; a cached prediction must not stand in for the behavior under test. Leave wall-clock timings out of assertions. The expensive workload is the repeated full-forest experiment, so keep that out of the fast test path.
   - **Status: implemented.** `tests/test_replay_regression.py` runs in about 1 second with the default suite. See [test tiers](../developer/caching.md#test-tiers).
2. **Establish a clean reference run.** Run the full scheduled/alarm comparison from a clean commit into a new output directory. Save the commit, resolved config, dataset/model/split hashes, ordered replay plan and label-release schedule alongside the per-batch results. Reuse those results for presentation or report-only edits. If inputs or plan construction change, regenerate the affected artifacts; if model or policy logic changes, rerun the affected strategy/policy pairs on the same validated inputs.
   - **Status: tooling implemented; the reference run itself is still to do (after these changes are committed).** Details in [caching, snapshots and test tiers](../developer/caching.md):
     - every run directory is written atomically as a snapshot, with `snapshot.json` (commit, dirty flag, source-file hashes, resolved config, input hashes, seeds), `replay_plan.npz` with the label-release schedule, and `predictions.npz`;
     - `--report-from` reprints a report without rerunning;
     - reruns reuse every fit and prediction whose inputs and code are unchanged, so only the affected strategy and policy pairs cost time.
3. **Choose the next milestone based on the course requirement.** If distributed execution is required, put the versioned inputs and plan in S3. Run scheduled full retraining on one EC2 worker and alarm-triggered full retraining on another, with the same CPU limit and instance type. Keep batches ordered inside each job. Merge the two outputs only after their code and input hashes match; compare update events and predictive results against the local reference, and measure elapsed time and total compute cost separately. If AWS is optional and time is limited, prioritize repeating the frozen protocol with a second held-out adware family and a model and detector calibrated for that split. This tests whether the Selfmite result generalizes without tuning on the existing replay.

## Evaluation decisions and experiment history

The local data partitioners, Random Forest baseline, and calibrated drift adapter are implemented. The selected demo baseline is the [unweighted Random Forest at a 0.20 threshold](../developer/classifier.md#selected-baseline-for-the-local-drift-demo); a threshold wrapper and dedicated real-data replay implement this choice; the original classifier default remains unchanged. See [architecture](../architecture/overview.md) and [baseline results](../developer/classifier.md) for current behavior; the existing decision engine is a mock.

1. **Freeze the evaluation contract** (team decisions; see [mixed-batch replay](../developer/mixed-replay.md#evaluation-contract)). The placeholders in `configs/drift_experiment.yaml` are:
   - the normal adware share range and batch size;
   - the **degradation limits** that deserve an investigation (currently a recall drop of 0.05 or a 5-point rise in benign flows flagged);
   - the acceptable false-alarm rate (`acceptance_max_rate`), which is now separate from the calibration budget (`calibration_alpha`);
   - whether the unit of investigation is one batch or a sustained episode;
   - when labels arrive, and how many investigations are affordable.
2. **Detector baseline, frozen at commit `1aba9aa`** (package-disjoint [v3 app groups](../data/app-groups.md), base settings; reproduced from a clean checkout). Further detector tuning is deferred; the next milestone is the update-strategy comparison (items 5 and 6). On this replay, the alarm was more useful for noticing a rise in benign flows being flagged than for noticing missed adware:
   - **Normal traffic:** the K-fold check gives 4.6%, but the frozen final detector alarms on 8.6% of normal batches from new replay packages (nominal bound 12.0%), varying by app group. Try calibrating below the requirement, then re-check on the frozen detector.
   - **Selfmite:** with all adware switched to Selfmite, recall drops about 0.056 per pair, yet the detector alarmed on 0 of 21 degraded batches. Its flag-rate signal has a wide normal range because normal batches vary from 5% to 30% adware, so a recall drop of this size barely moves it. Coordinate detector changes with its owner.
   - **Benign shift:** with all benign flows from Benign2017, the benign flag rate rises about 9 points and the detector alarmed on 10 of 29 degraded batches.

   These come from one split, one seed and a few captures. The final test (310 captures, reserved and guarded from 2026-11-20) was not used, but all of its captures were evaluated earlier as part of v1 replay. A confirmatory result needs unexamined captures or a frozen protocol repeated across several package and family holdouts.
3. Decide when ground-truth labels become available and how known-family and unseen-family metrics will be reported. Avoid using replay labels for alarm calibration or model selection.
4. Agree what an incremental Random Forest update means (currently: added trees with equal votes) and how the decision engine compares update and full-retrain costs. Offline retraining exists in the [step-1 comparison](../developer/update-comparison.md); pipeline-integrated retraining and cost-aware decisions are not implemented.
5. **Update-strategy comparison, step 1 (implemented):** [keep / incremental / full retrain](../developer/update-comparison.md) on one saved replay plan with delayed labels, a label budget and scheduled update opportunities. See the [final results](../experiment-results/update-comparison.md#2026-11-20-final-results-after-the-second-review).
   - **Selfmite:** full retrain stayed at keep's Selfmite recall. Incremental stayed below keep's level and did not recover to it, although later updates with Selfmite labels helped a little.
   - **Benign shift:** incremental re-ranks on the two most heavily labelled apps; elsewhere it behaves like a threshold move.
   - **Cost:** full retrain changed little, at about 600-680 times incremental's training time.
   - **Checkpoint comparison (implemented):** the checkpoint model before the first shifted-label update shows that incremental's Selfmite loss came from normal-phase trees.
   - **Threshold-only baseline (implemented):** re-picking the threshold for F1 on released labels moves it to 0.25-0.35, trading 11-19 points of recall for 11-15 points fewer benign flags. The same rule chose 0.20 on validation; the difference comes from the selection data.
   - Still to decide: a realistic label budget and delay, and what "incremental" should mean.
   - **Step 2 (implemented):** [scheduled versus alarm-triggered updates](../developer/alarm-policy.md). Under the placeholder settings, alarm-triggered policies performed as many updates as the schedule or more, mostly after false alarms in normal traffic, and needed 13-22 investigations, with no quality gain. Options worth testing: a less noisy alarm (lower calibration budget or a sustained-alarm rule), labels requested only during investigations, or an update rule that actually repairs a shift.
6. Compare strategies by recall, benign false-positive rate and F1, alongside investigations, labels consumed, update and inference time, and peak memory. Start locally; AWS is not the blocker.
7. **Feature-set comparison (implemented; not yet run on the real data):** does a forest on nine published flow features catch more adware than the 57-feature forest at the same 10% validation false-positive budget, on the Step 1 replay plan? Run `scripts/feature_sets.sh` on a machine with the data and the Step 1 run, and record the result in [feature-set comparison results](../experiment-results/feature-set-comparison.md). See the [guide](../developer/feature-set-comparison.md).

The [global-time baseline](../developer/classifier.md#real-data-baseline-results) has no adware in replay; the [app-disjoint baseline](../developer/classifier.md#app-disjoint-real-data-results-2026-11-02) has both classes, but mixes known and unseen families. Its score is not directly comparable to the global-time score. A preliminary real-data detector replay has been run, but its thresholds and false-alarm behavior have not been independently validated; see [the diagnostic](../developer/drift-detection.md#exploratory-real-data-replay-2026-11-03).

Known technical debt includes two forest traversals per batch for predictions and probabilities, no detector artifact provenance or checkpointing, a memory-resident Random Forest training matrix, and old raw ZIP commits retained on local backup/`wenjun` history. The rewritten `main` excludes them; the ZIP files are ignored and retained locally. Coordinate before publishing those older branches.


## Suggested parallel work and dependencies

| Priority | Work and deliverable | Dependencies / coordination |
| --- | --- | --- |
| 1 | **Data/evaluation owner:** the shared app groups (`splits/app_groups.json`, `pipeline/app_groups.py`) are implemented and enforce one group per app; decide on additional splits/unseen families and document time-order assumptions. | Agree label availability; new splits need retrained models and recalibrated detectors. |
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

The [mixed-batch replay](../developer/mixed-replay.md) alarmed on 5 of 100 known-only batches and 8 of 100 batches with Selfmite at 5%, compared with 80 of 91 in the chronological replay. The classifier flags 63.9% of Selfmite flows (69.6% for known families), so a 5% Selfmite share barely changes its behavior. Mixed batches are not yet produced as `Batch` objects for the orchestrator, which retraining experiments need.

## Deferred research idea: online model selection as an alternative to some retraining

**Status: hypothesis for discussion only; not an approved implementation task or a change to the frozen evaluation protocol.** Keep the immediate clean-reference-run, course/AWS requirement, fixed-FPR classifier check, and independent-family validation priorities above. This section records an idea for a later review with teammates or Claude.

### Motivation and proposed mechanism

Rather than relying on a single Random Forest, run several already trained classifiers (e.g., Random Forest, XGBoost, LightGBM) on each incoming flow. Maintain a *recent-performance score* for each classifier and choose the currently preferred classifier (or combine their scores) when producing a detection. Once ground-truth labels are legitimately released, update the classifiers' scores according to their past predictions. Use a recent labeled window or a discounted loss rather than cumulative lifetime correct-prediction counts, so the selector can respond to shifts.

The hypothesis is that a change in traffic may hurt the current forest while another **already trained** classifier performs better. In that case, a selector might maintain recall with fewer full retrains. If every classifier makes the same errors, switching cannot solve the problem; retraining, better feature context, improved labels, or additional representative data may be needed. Online selection **does not train the component classifiers** and is not equivalent to incremental learning.

This proposal relates to the current observation that full retraining did not improve Selfmite recall on the local replay, and that the drift alarm was not sensitive to Selfmite-only degradation. Neither result establishes that another model would perform better. The existing LightGBM comparison showed a precision/recall tradeoff; it did not establish complementary per-flow errors.

### Smallest useful feasibility check (before building a selector)

1. On the **same package-disjoint, legitimately held-out examples**, obtain predictions and scores for available pretrained classifiers. Verify identical examples, features, label definitions and split provenance; do not assume older model comparisons are directly compatible.
2. Measure overlap among false negatives and false positives, by family, package and phase. Calculate an *oracle upper bound* (a hypothetical selector that knows which prediction is correct) only as a diagnostic; **do not report oracle performance as deployable**. If all models fail on essentially the same flows, deprioritize this idea.
3. Compare each candidate at **the same prespecified benign false-positive budget** (the proposed 10% is an experiment choice, not a deployment requirement). Select model cutoffs on independent validation packages, not on the evaluation replay. Do not compare a high-FPR high-recall classifier against a low-FPR classifier and attribute the difference to selection.

### Only if error complementarity appears: prospective replay experiment

- Freeze candidate models, initial weights/selection rule, model thresholds, labeled-feedback delay and budget, update cadence, evaluation splits, and costs *before* evaluation. Do not choose the rule after inspecting the reserved final evaluation data.
- Replay flows in order. For each flow, **predict first**, log all candidate outputs and the selector's decision, then update model scores **only when the flow's label is released** by the agreed feedback schedule. In deployment, true labels may be delayed, unavailable, or biased by which flows were investigated; do not silently assume instantaneous perfect ground truth.
- Do not use **unreleased or future replay labels** for selection, threshold calibration, alarm tuning or training. Because the existing evaluation contract says not to use replay labels for model selection, define this online-feedback study as a **separate, prespecified protocol**, explicitly distinguishing legitimate *released-label adaptation* from hindsight model selection. Preserve the original reference run unchanged.
- Prefer loss/utility tracking that penalizes false positives and false negatives according to the agreed goal, rather than a raw count of correct predictions (which favors majority-benign prediction). Start with a simple recent-window utility rule, then consider exponentially weighted experts/Hedge only if justified. Keep a deterministic fixed-model fallback when feedback is insufficient.
- Compare on matching replay inputs: (A) fixed frozen RF, (B) best fixed alternative, (C) static probability ensemble, (D) online selector without retraining, and only if (D) helps, (E) online selector + scheduled/alarm-triggered retraining. Report per-family recall, realized benign FPR, F1, labeled feedback used, switch/update/retrain counts, and compute/inference cost. Verify improvements on an independently held-out family or genuinely unexamined captures rather than tuning on Selfmite again.

### Questions for Claude or a teammate reviewing this file later

Please **critique feasibility before suggesting implementation**:

1. Do existing model artifacts and prediction logs permit a fair *same-flow* disagreement analysis, or would compatible predictions need to be generated?
2. Does the current `replay_plan.npz` and delayed label-release machinery support a causally valid online expert-selector simulation *without changing the frozen baseline or leaking evaluation labels*?
3. Given the existing Selfmite retraining result, LightGBM tradeoff, app-coverage results, and limited independent captures, would this experiment answer a new, defensible research question—or merely add complexity?
4. What is the smallest testable experiment and explicit go/no-go criterion? **Do not implement or reorder the immediate priorities just because this idea is documented.**
