# Next steps and project status

**Current authoritative direction:** [Scalable and Memory-Efficient Adaptive Network Traffic Classification with Distributed Drift Detection](scalable-adaptive-replay.md). That roadmap defines the research questions, MVP, acceptance criteria and implementation priorities. This page retains the prior status, evidence and proposals for historical context; the old priority order below is superseded. Its dated status was **2026-11-22**. The superseded plans of 2026-11-02 to 2026-11-21 remain in the [plan log](#plan-log-superseded-kept-for-the-record).

**Current next steps (2026-11-28):** see the [research roadmap](research-roadmap.md) §3.5. Distributed PSI on EC2, the single-host EC2 retrieval subset with cgroup budgets, and distributed Rust retrieval are complete; larger real references are not run. *Earlier text (2026-11-22), kept for the record:* verify and benchmark **distributed PSI across EC2 workers**, then reproduce a representative retrieval subset on one EC2 host and test larger reference sizes under fixed memory budgets. The [AWS handoff](flow-retrieval-agent-handoff.md) specifies the inputs, gates and measurements. All 54 [local retrieval trials](../developer/flow-retrieval-benchmark.md) are complete. Distributed retrieval is optional; the [parallel adaptive replay checklist](local-parallel-replay.md#checklist) retains unfinished coordination work. AWS infrastructure remains teammate-owned. See the [authoritative priorities](scalable-adaptive-replay.md#prioritized-implementation-roadmap).

## Status

### Completed

| Work | Where | Dataset |
| --- | --- | --- |
| Local data processing and batch replay: cleaning, global sort, package-disjoint app groups with a guarded final test | [partitioning](../data/partitioning.md), [app groups](../data/app-groups.md) | v1 |
| Random Forest baseline (frozen forest, threshold 0.20) | [classifier](../developer/classifier.md) | v1 |
| Drift detector integration (PSI, flag rate, uncertainty) | [drift detector](../developer/drift-detection.md), [mixed replay](../developer/mixed-replay.md) | v1 |
| Scheduled and drift-triggered retraining strategies (offline replay with delayed labels) | [update comparison](../developer/update-comparison.md), [alarm policy](../developer/alarm-policy.md) | v1 |
| Post-training model validation: an experimental, opt-in validation gate | [validation gate](../developer/validation-gate.md) | v1 |
| Evidence-first pre-training validation: check the evidence minimums before fitting a candidate | [validation gate](../developer/validation-gate.md#fit-first-versus-evidence-first-benchmark-2026-11-22) | v1 |
| E2 retraining experiments (Stage 0, Part A, Part C) | [Stage 0](../experiment-results/retraining-stage0.md), [Part A](../experiment-results/retraining-part-a.md), [Part C](../experiment-results/retraining-part-c.md) | v1 |
| Independent research audits | [final assessment](research-assessment-final.md), [capture-AUC audit](capture-auc-audit.md) | v1 |
| HMM feasibility investigation | [temporal feasibility](../experiment-results/temporal-feasibility.md) | v1 |
| AWS pipeline: frozen inputs in S3, one EC2 instance per job with automatic termination, cost tables, contract tests; first full run (`all`, m7i-flex.large, 4.1 h, about $0.39) | [AWS pipeline](../developer/aws.md#first-full-run-2026-11-22) | v1 |

### Partially completed

- **Dataset v2.** The cleaning code is merged as an opt-in development path. The full v2 artifact is not yet validated (see [below](#dataset-v2)).
- **AWS reproducibility.** Runs that only use the saved forest match the local finals batch for batch; runs that retrain trees differ slightly, most likely from the scikit-learn version (1.9.1 on EC2, 1.7.2 locally). Versions are now pinned by `uv.lock` (scikit-learn 1.7.2); a step-2 rerun remains ([details](../developer/aws.md#first-full-run-2026-11-22)).
- **E3-min** (random-flow vs package-disjoint evaluation). Branch `e3-min` holds a paused draft config only. It is not preregistered and cannot run.

### Planned (not implemented)

The bounded adaptive replay, distributed monitoring/inference and final systems evaluation in the [current roadmap](scalable-adaptive-replay.md). The growing-data and E1 proposals below are historical, not the current priority order.

## Verified results to remember

**Evidence-first precheck (v1 placeholder replay, macOS ARM64).** The precheck counts released validation evidence before fitting, so it skips candidates that the gate would reject for insufficient evidence anyway.

| Measure | Before | After | Change |
| --- | --- | --- | --- |
| Candidate fits | 6 | 2 | −4 |
| Candidate-training time | 467.46 s | 195.96 s | −271.50 s |
| End-to-end runtime | 479.15 s | 206.78 s | **−56.8%** wall time |

All six deployment decisions were identical, and all 130,000 prediction probabilities were bitwise identical.

**This is a computational saving, not improved malware detection.** It is one label budget, one machine, one sequential pair of runs.

**Retraining.** None of the completed E2 experiments showed a meaningful improvement in detection:

- Full retraining gained about +1.3 points of Selfmite recall at matched benign FPR (Stage 0).
- Weighted and same-capture retraining did not repair Selfmite (Part A).
- Extra Benign2017 data did not lower false positives at matched known-family recall (Part C).

**Temporal modelling.** The tested HMM representation showed no temporal-order advantage: ordered ≈ shuffled. Plain capture-level averaging reached AUC 0.980. Per the audit, that is **not** evidence of generalization to a new campaign (see the limitations below).

## Dataset v2

**Status: cleaning code merged (commit `aa08d07`), opt-in, not yet validated as a full artifact.**

- **What v2 changes:**
  - It removes 583 rows with extractor overflows and clamps 3,005 negative inter-arrival gaps.
  - It corrects the 12-hour clock: 37,763 timestamps in 46 captures, which fixes order *within* a capture but not AM/PM *across* captures.
  - It adds metadata that must never be used as features: `app_group`, `minutes_into_capture`, `is_fragment`, `after_reboot`.
  - It recognizes the `2016-OK-` package prefix.

  These counts are the upstream full-corpus measurements in the [v2 cleaning report](../../data-cleaning/v2/output/cleaning_report.md), not a fresh validation.
- **Where it lives:** `data-cleaning/v2/clean_data.py`. It requires a new output directory and skips v3 final-test captures before opening their CSVs. v1 (`data-cleaning/clean_data.py`) stays the default, and so does the sorted v1 Parquet. The 57 model features are unchanged.
- **Tests run at integration:**
  - the full unit suite: 250 tests, 3 skipped, including 17 synthetic cleaner tests in `tests/test_clean_data.py`;
  - 20/20 standalone drift tests, including that the new v2 metadata columns are never features.

  No dataset was regenerated.
- **v1 vs v2 results.** **Every recorded result is v1.** That covers the update comparisons, Stage 0, Parts A and C, the evidence precheck and the temporal check. Do not compare v2 numbers with them as if only the data changed.
- **Must be regenerated for v2:**
  - the cleaned and globally sorted Parquet;
  - app groups bound to the v2 dataset hash, using an `app_group`-disjoint split;
  - the frozen forest;
  - drift reference and thresholds;
  - replay plans;
  - population files;
  - every cached fit and prediction.
- **Compatibility checks still incomplete:**
  - the reserve-excluded v2 Parquet's schema and hash;
  - an opt-in `app_group` split;
  - pre-reboot and comparable-window filters;
  - an explicit test that v1 model artifacts are rejected with v2 inputs.

  The existing guards (`AppGroups.check_dataset`, model training-signature checks) should refuse a mismatch but are not yet tested against v2.

## Known research limitations

- **Retraining has not shown a meaningful improvement in detection** in any completed E2 experiment.
- **Recording dates track the labels.** All adware was recorded on 13–16 June 2017, before almost all benign traffic.
- **Adware captures contain a reboot** and the traffic that follows it. Benign captures almost never do.
- **Timestamp-ordered replay does not establish natural concept drift.** It mostly reflects the collection schedule.
- **App versions can leak across partitions unless grouped by package.** v3 groups use package identity; v2 adds `app_group`.
- **The 0.980 capture-level AUC is not evidence of generalization to a new campaign.** Only 60 of 35,374 ranked pairs compare captures from the same day, and 44 of 46 positives come from families in RF training ([audit](capture-auc-audit.md)).
- **The tested HMM representation** (10 × 30-s windows, 4 symbols) showed no useful temporal-order advantage.
- **Evidence for the validation gate is scarce:** too few independent validation packages at most update opportunities.

## Recommended next steps

**Historical priority list (2026-11-22):** superseded by the [scalable adaptive replay roadmap](scalable-adaptive-replay.md#prioritized-implementation-roadmap). Retained for its rationale and dependencies; the capture novelty tests have since concluded with a [no-go](../developer/capture-novelty-feasibility.md#experiment-e-one-nearest-neighbor-follow-up).

### Priority 1: complete the dataset v2 verification

- Generate and verify the reserve-excluded v2 Parquet: schema, row counts and hash.
- Implement and test an opt-in `app_group`-disjoint split.
- Validate the pre-reboot and comparable-observation-window filters.
- Verify that incompatible v1 model artifacts are rejected.
- Establish a reproducible v2 baseline.

### Priority 2: growing-data retraining experiment (the proposed main research direction)

**The idea:** simulate a system whose labeled applications grow over time, starting from a limited set, using **controlled application-level label releases**, not recording timestamps as a deployment timeline. Keep training, validation and evaluation groups independent.

**Compare:**

- frozen model;
- scheduled retraining;
- drift-triggered retraining;
- evidence-gated retraining.

**Measure:**

- detection on independent held-out applications;
- gains from newly available labels;
- model fits;
- training and end-to-end time;
- accepted and rejected updates;
- computational cost.

**Guardrails:** do not weaken the baseline to manufacture gains. Distinguish growing-data adaptation from genuine concept drift.

**Status: planned; not implemented or validated.**

### Priority 3: E1 aggregation validation

Test whether application-level aggregation gives genuine detection benefits:

- control for recording date, capture conditions, traffic volume, reboot artifacts and session fingerprints;
- compare frozen and retrained models on the same capture-level population.

Do not assume the 0.980 AUC generalizes.

### Priority 4: final systems evaluation

With the AWS teammate, benchmark the integrated pipeline: runtime, training cost, model updates and resource use. Keep local research experiments and AWS infrastructure separate.

**Not planned without new evidence:**

- more HMM work;
- dynamic model selection;
- E2 Part B (optional Feiwo replication).

## Proposed research direction: for team discussion

**Historical suggestion (2026-11-22), superseded by the [current roadmap](scalable-adaptive-replay.md).** It proposed making [Priority 2](#priority-2-growing-data-retraining-experiment-the-proposed-main-research-direction) the main experiment and shifting the emphasis from classifier accuracy to **whether retraining pays for its computational cost**. The arms and measurements are listed under Priority 2; this section retains the reasoning, risks and proposed decisions.

**Motivation:**

- In our completed experiments, retraining the existing forest did not meaningfully improve detection, and the dataset's limitations make further accuracy tuning hard to interpret: the date-label correlation, reboot artifacts, few independent adware sessions.
- Real systems often start with few labels and accumulate more.
- The evidence-first precheck already shows that the gating architecture can save compute without changing decisions.

A growing-data scenario asks the systems question directly: **how much detection does each retraining policy buy, and at what cost?**

**A possible design:**

- **Fixed roles.** An app-group-disjoint split into four groups: initial training apps, a release pool, gate validation apps and held-out evaluation apps. The roles are fixed before any fit; the reserved final test is untouched.
- **Releases.** Apps from the pool are released in preregistered batches.
- **Comparison.** Frozen, scheduled, drift-triggered and evidence-gated retraining, compared on the same held-out apps.
- **Reporting.** Detection at a fixed benign-FPR budget on the held-out apps, against labels released, model fits, training and wall time, and accepted vs rejected updates.

**Caveats and weaknesses** (the main one first):

1. **Scale and timing.** Any gain mostly measures the **learning curve, and its size is set by where we start**. Starting smaller makes retraining look better, so a single initial size can manufacture or hide a benefit.
   - Mitigation: report the result over a preregistered grid of initial sizes (for example 25%, 50% and 75% of the available adware app groups), not one chosen size.
   - Mitigation: run a cheap **learning-curve check first**, as a go/no-go.
2. **Existing evidence suggests modest headroom.** Earlier app-coverage runs (v1, examined replay) found more adware apps raised overall F1 by 2–4 points at a fixed training size, while held-out-family recall stayed roughly flat ([app coverage](../developer/app-coverage.md)).
   - Gains may appear for known families only.
   - The experiment may mainly show **compute savings**, which is still a valid systems result if stated that way.
3. **Growing data is not concept drift.** Releasing more apps from the same collection does not shift the distribution in the way the drift detector is built to notice.
   - The drift-triggered arm may rarely fire, or fire for unrelated reasons.
   - A label-volume trigger may be the fairer comparison.
   - Results must not be described as adaptation to drift.
4. **Statistical power.** About 83 adware captures outside the final test, in roughly 10 recording sessions, must be split across four roles. Intervals will be wide, and the validation gate will often lack evidence: the [same limitation](../developer/validation-gate.md#feasibility-under-the-replays-label-budgets-2026-11-21) measured on the replay.
5. **Releasing whole apps is optimistic.** Real labels arrive for apps an analyst chose to label; that selection bias is not modeled.
6. **The confounds remain.** Date, reboot and session artifacts stay. Use the v2 pre-reboot or comparable-window filters once they are verified (Priority 1).

**Open decisions for the team:**

- Primary or secondary? Is this the primary experiment, with E1 secondary, or both?
- Which dataset version: run on v2 after Priority 1, or v1 for comparability with the recorded results?
- Initial-size grid and release schedule (count of apps per release, families held out).
- The primary metric and FPR budget.
- What counts as a meaningful gain, versus a cost-only result.
- How the drift-triggered arm is defined here.
- How the work is divided with the AWS benchmark (Priority 4).

---

## Plan log (superseded, kept for the record)

The sections below are the plans as written between 2026-11-02 and 2026-11-21. They describe the state at the time and are superseded by the status above. The online model-selection idea comes from the former `docs/plans/next_step.md` (removed 2026-11-22; its other content was identical to this file). The final assessment later rejected that idea for this project: see [research-assessment-final.md](research-assessment-final.md), Section 7.

### Plans from `next-steps.md` (2026-11-02 to 2026-11-21)

### Immediate priorities after the local policy comparison (`fc55744`)

The local experiment is ready to demonstrate **whether an alarm improves update timing**. On the same 130,000 replay flows and label budget, scheduled full retraining made 6 refits in 130 seconds of training for 64.0% Selfmite recall; alarm-triggered full retraining made 8 refits in 172 seconds for 64.1%. This supports a policy comparison on this replay, not a deployment accuracy claim: the frozen classifier caught 64.2% of flows from the two Selfmite captures and flagged 35.3% of benign flows in the normal phase and 43.0% in the benign-shift phase. Report recall and benign false positives alongside cost, rather than headline overall accuracy. See the [final results](../experiment-results/update-comparison.md#2026-11-20-final-results-after-the-second-review).

1. **Make routine regression checks fast.** Use a small deterministic replay fixture that exercises a delayed label release, an alarm, and an effective update. Snapshot expected event order, update counts, and confusion matrices. On each test run, recompute those outputs with the current code; a cached prediction must not stand in for the behavior under test. Leave wall-clock timings out of assertions. The expensive workload is the repeated full-forest experiment, so keep that out of the fast test path.
   - **Status: implemented.** `tests/test_replay_regression.py` runs in about 1 second with the default suite. See [test tiers](../developer/caching.md#test-tiers).
2. **Establish a clean reference run.** Run the full scheduled/alarm comparison from a clean commit into a new output directory. Save the commit, resolved config, dataset/model/split hashes, ordered replay plan and label-release schedule alongside the per-batch results. Reuse those results for presentation or report-only edits. If inputs or plan construction change, regenerate the affected artifacts; if model or policy logic changes, rerun the affected strategy/policy pairs on the same validated inputs.
   - **Status: tooling implemented; the reference run itself is still to do (after these changes are committed).** Details in [caching, snapshots and test tiers](../developer/caching.md):
     - every run directory is written atomically as a snapshot, with `snapshot.json` (commit, dirty flag, source-file hashes, resolved config, input hashes, seeds), `replay_plan.npz` with the label-release schedule, and `predictions.npz`;
     - `--report-from` reprints a report without rerunning;
     - reruns reuse every fit and prediction whose inputs and code are unchanged, so only the affected strategy and policy pairs cost time.
3. **Choose the next milestone based on the course requirement.** If distributed execution is required, put the versioned inputs and plan in S3. Run scheduled full retraining on one EC2 worker and alarm-triggered full retraining on another, with the same CPU limit and instance type. Keep batches ordered inside each job. Merge the two outputs only after their code and input hashes match; compare update events and predictive results against the local reference, and measure elapsed time and total compute cost separately. If AWS is optional and time is limited, prioritize repeating the frozen protocol with a second held-out adware family and a model and detector calibrated for that split. This tests whether the Selfmite result generalizes without tuning on the existing replay.
   - **Status (2026-11-21): AWS pipeline implemented** ([guide](../developer/aws.md)): frozen v3 inputs in S3, code bundles, one EC2 instance per job with automatic termination, cost tables. First full cloud run (`all`) done on 2026-11-22 and compared batch by batch with the local reference ([results](../developer/aws.md#first-full-run-2026-11-22)). Jobs run on separate instances, so scheduled and alarm-triggered runs can go in parallel without merging outputs.

### Next: can we beat the current forest's recall without flagging more benign traffic? (planned 2026-11-21)

**Question.** At a fixed benign false-positive budget, can any change to the classifier catch more adware than the current forest? A lower threshold buys recall with more benign flags (in the [threshold check](../developer/model-search.md#threshold-check-2026-11-04), 0.50 → 0.20 took recall from 34% to 69% and benign flags from 10% to 38%). A genuinely better classifier catches more adware **at the same budget**. Class weighting, LightGBM and a broad model sweep have already been tried; answer this one question rather than run another sweep.

**Already built (not merged, not run on real data): branch `feature-set-comparison`** (pushed to `origin`, commit `cf4ccdb`). It contains:

- `experiments/feature_set_comparison.py`, `pipeline/feature_sets.py` and `configs/feature_set_comparison.yaml`;
- tests: `tests/test_feature_set_comparison.py` and `tests/test_feature_set_end_to_end.py`;
- docs: `docs/developer/feature-set-comparison.md` and `docs/experiment-results/feature-set-comparison.md`.

The experiment compares the saved 57-feature forest with a forest trained on nine published CICAndMal2017 flow features. Only the columns differ: same v3 training rows and order, labels, hyperparameters and seed. Each forest's cutoff is the one with the highest validation recall that flags at most 10% of benign validation flows (P > threshold). Validation excludes the 3 packages it shares with training. Both cutoffs are frozen before replay, and both forests are scored on the existing 130,000-flow Step 1 plan. That plan is verified, and the saved forest at 0.20 must reproduce the keep baseline (TN=67,039, FP=40,078, FN=7,059, TP=15,824) or the run stops.

- Synthetic tests pass. **The real-data run has not been done**: it was written on a machine without the dataset, the saved forest or `results/update_comparison_20261120_final/`.
- Row 2 of its table (the current forest at its validation-selected cutoff) is the baseline for every step below.

**Rules for every candidate** (agree before looking at results):

- Each candidate gets its own cutoff, chosen on validation without the training-shared packages, under the same budget (placeholder: at most 10% of benign flows flagged; an example, not a deployment standard).
- Detector calibration, replay and the reserved final test are never used to choose models or cutoffs. Do not transplant cutoffs from earlier replays.
- Candidates change one thing at a time, with the same training rows, order, labels and seed (as in the feature-set experiment).
- If a candidate catches more adware but flags materially more benign flows, report a tradeoff, not a win.

**Steps, in order:**

1. **Clean reference snapshot.** Rerun the reference from a clean commit. The existing Step 2 cache-check snapshot records `dirty: true`.
2. **Run the feature-set comparison on the real data** (branch `feature-set-comparison`):
   - `python3 -m experiments.feature_set_comparison --config configs/feature_set_comparison.yaml --output results/feature_set_comparison_<date>`;
   - investigate any `HistoricalBaselineMismatch` or refit caution before interpreting;
   - record the result in its results doc, then merge the branch.
3. **Add error slices to that experiment's report.** Add:
   - recall per adware family, not only known vs Selfmite;
   - the benign flag rate per benign collection;
   - per package;
   - routine vs non-routine flows (`is_routine`).

   Labels describe the capture: a routine DNS flow recorded while adware ran is labelled adware even if nothing in it distinguishes it from benign DNS. Report these slices; do not drop the difficult rows.
4. **Generalize the experiment to a list of candidate forests** with the same rules, and add Codex's regularized forests: the current forest with `min_samples_leaf` 5 and 20 (hypothesis: less specific leaves generalize better to unfamiliar packages). The nine-feature forest stays a candidate.
5. **Confirm the winner on a second held-out family**, chosen and written down before fitting. Keep its packages out of training and selection, and compare the original and candidate forests on identical evaluation flows. A gain only on the repeatedly examined Selfmite replay is weak evidence. Only if the candidate catches more adware at comparable benign cost across holdouts: recalibrate the drift detector for it, and repeat the scheduled-versus-alarm comparison. The previous policy result stays the baseline.
6. **Paper-style baseline, for context only.** Report the same forest on a random flow-level split of our data (the protocol behind many published CICAndMal2017 scores) next to the app-disjoint result. This explains the gap to the literature. Never use it to choose a model or cutoff. Cite the paper's own numbers only as a different protocol.
7. **Later, if time allows:** classify per time window or per app (combining flow scores) instead of per flow. This targets the capture-level labels and may be the largest gain. It changes the unit of evaluation, so it is a separate experiment with its own baseline, not a row in the flow-level table.

AWS distribution can proceed separately if the course requires it; it does not change this tradeoff.

### Evaluation decisions and experiment history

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


### Suggested parallel work and dependencies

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

### From the former `next_step.md`

7. **Feature-set comparison (implemented; not yet run on the real data):** does a forest on nine published flow features catch more adware than the 57-feature forest at the same 10% validation false-positive budget, on the Step 1 replay plan? Run `scripts/feature_sets.sh` on a machine with the data and the Step 1 run, and record the result in the feature-set comparison results. The script, `docs/experiment-results/feature-set-comparison.md` and the guide `docs/developer/feature-set-comparison.md` exist only on branch `feature-set-comparison`.

### Deferred research idea: online model selection as an alternative to some retraining

**Status: hypothesis for discussion only; not an approved implementation task or a change to the frozen evaluation protocol.** Keep the immediate clean-reference-run, course/AWS requirement, fixed-FPR classifier check, and independent-family validation priorities above. This section records an idea for a later review with teammates or Claude.

#### Motivation and proposed mechanism

Rather than relying on a single Random Forest, run several already trained classifiers (e.g., Random Forest, XGBoost, LightGBM) on each incoming flow. Maintain a *recent-performance score* for each classifier and choose the currently preferred classifier (or combine their scores) when producing a detection. Once ground-truth labels are legitimately released, update the classifiers' scores according to their past predictions. Use a recent labeled window or a discounted loss rather than cumulative lifetime correct-prediction counts, so the selector can respond to shifts.

The hypothesis is that a change in traffic may hurt the current forest while another **already trained** classifier performs better. In that case, a selector might maintain recall with fewer full retrains. If every classifier makes the same errors, switching cannot solve the problem; retraining, better feature context, improved labels, or additional representative data may be needed. Online selection **does not train the component classifiers** and is not equivalent to incremental learning.

This proposal relates to the current observation that full retraining did not improve Selfmite recall on the local replay, and that the drift alarm was not sensitive to Selfmite-only degradation. Neither result establishes that another model would perform better. The existing LightGBM comparison showed a precision/recall tradeoff; it did not establish complementary per-flow errors.

#### Smallest useful feasibility check (before building a selector)

1. On the **same package-disjoint, legitimately held-out examples**, obtain predictions and scores for available pretrained classifiers. Verify identical examples, features, label definitions and split provenance; do not assume older model comparisons are directly compatible.
2. Measure overlap among false negatives and false positives, by family, package and phase. Calculate an *oracle upper bound* (a hypothetical selector that knows which prediction is correct) only as a diagnostic; **do not report oracle performance as deployable**. If all models fail on essentially the same flows, deprioritize this idea.
3. Compare each candidate at **the same prespecified benign false-positive budget** (the proposed 10% is an experiment choice, not a deployment requirement). Select model cutoffs on independent validation packages, not on the evaluation replay. Do not compare a high-FPR high-recall classifier against a low-FPR classifier and attribute the difference to selection.

#### Only if error complementarity appears: prospective replay experiment

- Freeze candidate models, initial weights/selection rule, model thresholds, labeled-feedback delay and budget, update cadence, evaluation splits, and costs *before* evaluation. Do not choose the rule after inspecting the reserved final evaluation data.
- Replay flows in order. For each flow, **predict first**, log all candidate outputs and the selector's decision, then update model scores **only when the flow's label is released** by the agreed feedback schedule. In deployment, true labels may be delayed, unavailable, or biased by which flows were investigated; do not silently assume instantaneous perfect ground truth.
- Do not use **unreleased or future replay labels** for selection, threshold calibration, alarm tuning or training. Because the existing evaluation contract says not to use replay labels for model selection, define this online-feedback study as a **separate, prespecified protocol**, explicitly distinguishing legitimate *released-label adaptation* from hindsight model selection. Preserve the original reference run unchanged.
- Prefer loss/utility tracking that penalizes false positives and false negatives according to the agreed goal, rather than a raw count of correct predictions (which favors majority-benign prediction). Start with a simple recent-window utility rule, then consider exponentially weighted experts/Hedge only if justified. Keep a deterministic fixed-model fallback when feedback is insufficient.
- Compare on matching replay inputs: (A) fixed frozen RF, (B) best fixed alternative, (C) static probability ensemble, (D) online selector without retraining, and only if (D) helps, (E) online selector + scheduled/alarm-triggered retraining. Report per-family recall, realized benign FPR, F1, labeled feedback used, switch/update/retrain counts, and compute/inference cost. Verify improvements on an independently held-out family or genuinely unexamined captures rather than tuning on Selfmite again.

#### Questions for Claude or a teammate reviewing this file later

Please **critique feasibility before suggesting implementation**:

1. Do existing model artifacts and prediction logs permit a fair *same-flow* disagreement analysis, or would compatible predictions need to be generated?
2. Does the current `replay_plan.npz` and delayed label-release machinery support a causally valid online expert-selector simulation *without changing the frozen baseline or leaking evaluation labels*?
3. Given the existing Selfmite retraining result, LightGBM tradeoff, app-coverage results, and limited independent captures, would this experiment answer a new, defensible research question—or merely add complexity?
4. What is the smallest testable experiment and explicit go/no-go criterion? **Do not implement or reorder the immediate priorities just because this idea is documented.**
