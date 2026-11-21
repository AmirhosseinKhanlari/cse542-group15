# Interim research assessment: why does the adware detector generalize poorly? (2026-11-21)

**Status: interim, read-only assessment.** No code was changed and no experiment was run. It combines:

- a repository audit;
- a primary-source check of the original paper;
- four completed reports from an investigation workflow: evaluation methodology and data integrity, classifier and model selection, package-level and temporal modelling, and the paper check.

The workflow was stopped before its cross-examination, planning and red-team stages returned anything, so **the reports below were not adversarially cross-checked against each other**. Points where the reports disagree are flagged.

Labels used throughout:

- **[V]** verified against repository files or git objects;
- **[V-branch]** documented on an unmerged branch, not reproduced by us;
- **[C]** computed by an investigator from committed metadata or published counts;
- **[H]** hypothesis;
- **[U]** unverified.

No dataset, `results/` directory or saved model exists on the machine where this was written, so no numbers were recomputed from flows.

Raw workflow reports, which are local and outside the repository: `~/.claude/projects/-Users-kalvinliang-projects-cse542-cse542-group15/d0e9b838-0844-428d-9abb-f68dc281099d/subagents/workflows/wf_b1a58746-d25/journal.jsonl`.

## 0. Plan files

There is no `next_steps.md`. `docs/plans/next_step.md` (commit `8ce7426`) and `docs/plans/next-steps.md` (main) are **diverged copies of the same document**. They do not contradict each other, but each has content the other lacks. [V]

- **`next-steps.md` (main)** has the 7-step plan for beating the forest at a fixed benign false-positive budget.
- **`next_step.md`** lacks that plan. It adds the feature-set item, which is marked implemented but exists only on branch `feature-set-comparison`, and the deferred online model-selection idea. That idea names XGBoost, but no XGBoost code, model or dependency exists in the repository. It is not linked from `docs/index.md`.
- **Next step:** reconcile them into one file, as the AGENTS.md documentation rule requires.

## 1. Findings for H0–H3

### H0: the gap to published results is mainly an evaluation-protocol difference

**Verified:**

- [V] Our 64% Selfmite recall is measured at **threshold 0.20, where 34–38% of benign flows are flagged** (`docs/experiment-results/update-comparison.md`, final section; `docs/developer/model-search.md`).
  - At threshold 0.50 the same forest gets 33.9% overall recall at a 10.1% benign false-positive rate, and 27.4% on Selfmite (v1 replay).
- [V] The number is flow-weighted and comes from **2 replay captures of one family** (`splits/app_groups_v3.json`).
  - All 4 Selfmite captures were recorded on 06_14_2017 in consecutive roughly 50-minute slots.
  - They have near-identical durations and reboot minutes ([V-branch]), so they are effectively **one recording session, about one independent unit**.
- [V] Known-family adware is flagged at only **70.3%** at the same threshold, against 64.9% for Selfmite (`docs/developer/mixed-replay.md`). The unseen-family penalty is about 5 points; most of the shortfall affects known families too.
- [V] F1 is not usable for ranking models here.
  - Flagging every flow scores F1 = 35.7% on validation, where 21.8% of flows are adware. [C]
  - On v1 replay, RF@0.50 F1 (42.0%) is *below* the flag-everything F1 (42.4%). [C]
- [V] **No random-flow split has been run on our data.** That is `next-steps.md` step 6. This is not a claim that the paper used a random-flow split; see "From the paper" below.
  - The global-timestamp split has no adware in replay, so it says nothing here.
  - The only app-disjoint runs use one seed and split.

**From the paper** (Lashkari et al., ICCST 2018, DOI 10.1109/CCST.2018.8585560; full text checked by the user, 2026-11-21):

- [V] **Split:** 60% training / 40% evaluation, drawn with Weka `Resample` (`noReplacement`), followed by 10-fold cross-validation on the training portion.
  - No app-disjoint or capture-disjoint split is documented.
  - That does **not** establish leakage. Whether flows of one app or capture fell on both sides is not stated, so this is not a verified random-flow split either.
- [V] **Binary task:** benign vs **all four malware categories combined** (adware, ransomware, scareware, SMS malware). It is not adware-only.
- [V] **Result:** Random Forest reached **85.8% precision and 88.3% recall** on the evaluation set (Table IV).
  - [U] The paper does not say whether this recall is weighted over both classes or malware-class recall.
- [V] **Features:** the nine selected features concern packet lengths, TCP window sizes, segment sizes and timing. IPs and ports define the flows but are not among the nine.
- [V] **Capture states:** installation, before reboot and after reboot are explicitly confirmed. This is consistent with the reboot found in every adware capture on the unmerged teammate branch ([V-branch]).
- **No evidence the paper had leakage. Do not claim it.**

**Hypothesis:**

- [H] If the Resample split put flows from the same capture on both sides, capture and recording-campaign fingerprints would inflate the scores. This is plausible given our data, but unverified for the paper.
  - Support ([V-branch], `git show origin/data-cleaning-v2:data-cleaning/README.md`, "Known data limitations"): the same benign packages recorded in two benign sets separate at AUC 0.73–0.83. That is higher than adware vs Benign2017 (0.69).
  - [V] Capture date follows class: all adware was recorded 13–16 Jun; benign from 16 Jun to 9 Aug.

**Verdict:** plausible but untested, and "protocol vs data" is a false choice. Any protocol effect would act *through* data properties: capture and campaign fingerprints, and capture-level labels. Our 64% and the paper's 85.8/88.3 are not comparable numbers:

- **Different task:** its positive class pools all four malware categories; ours is adware, and the 64% is one held-out family.
- **Different split:** a 60/40 resample with no documented app separation, against our package-disjoint replay.
- **Different operating point.**
- **Possibly a different recall definition:** weighted vs class-specific is unknown.

These findings do not change the experiment priorities: E3 remains the way to measure split effects on our own data.

### H1: classifier choice or regularization is the limit; adaptive selection could help

**Verified:**

- [V] **No comparison has been made at a matched benign false-positive budget.**
  - RF and balanced RF at 0.20 give near-identical confusion matrices.
  - LightGBM was only evaluated at 0.50, a different operating point: 18.2% recall at a 2.3% benign false-positive rate.
- [V] There are no same-flow predictions for non-RF models.
  - `model_sweep_20261103/validation.json` holds only aggregate confusion matrices.
  - `predictions.npz` exists only for runs at or after `2ff9ea7`; the recorded `_final` runs predate it.
  - Error overlap therefore **cannot be computed from existing artifacts**.
- [V] The forest is unregularized: defaults, `min_samples_leaf=1`, about 15.5M nodes, 1.24 GB. Regularization is untested. [H] The prior for a large gain is low to moderate, because tiny-capacity LightGBM scores about the same on validation.

**Computed by the classifier/selection investigator (assumption-dependent, not experimental results):**

- [C] **Delayed labels make switching too slow.**
  - Placeholder labelling gives about 9 Selfmite labels per batch.
  - A selector updating every batch has about 179 Selfmite labels by the end of the Selfmite phase.
  - A paired (McNemar) test for a 3–5 point recall difference needs about 155–1,742 discordant-pool labels, depending on the disagreement rate.
  - So, at best, a 5-point difference becomes detectable only when the phase ends.
- [C] **Weights would track the false-positive rate, not recall.** About 41 of each batch's 50 labels are benign, so a selector would mostly act as an adaptive false-positive or threshold controller. That role is already covered by the threshold-only strategy.
- [C] **A 2-bit tournament counter would often pick the worse expert.** It picks the worse expert about 22% of the time in the stationary state, assuming a 3-point gap and 10% discordance.
  - The branch-predictor premises (dense, immediate feedback and strong per-context locality) do not hold: packages and families are new by design.
- **Dynamic Weighted Majority** trains new experts, so it is retraining (a "weighted incremental" strategy), not a way to avoid retraining.
- **Nothing to save on this replay.** The frozen forest already matches retraining, so "selection to reduce retraining" has no retraining cost to reduce.

**Verdict:**

- Whether another classifier does better at a matched budget is **open and cheap to test**.
- Adaptive selection over pretrained experts is **not supported, and essentially untestable on this replay** because of power, label delay and small headroom.
- Do not build a selector until matched-budget complementarity is shown on development data.

### H2: flow-level classification lacks behavioural context; the target should be the app

**Verified:**

- [V] Labels are capture-level: every flow inherits its capture's label. See the `data-cleaning/README.md` step 4. [V-branch] The CSV Label column agrees with the folder on every row.
- [V] The forest flags routine flows from adware captures at 63.6%, against 43.1% for routine benign flows. So the model does *not* treat routine adware traffic as benign-looking. This points either to a session or campaign effect, or to real DNS differences.
- [V] There is **no capture-level code or result** in the repository. `next-steps.md` step 7 lists it as "later".
- [V/C] **Aggregation is highly confound-prone.**
  - Adware captures: median about 48 min and 3,582 flows. Benign: about 12 min and 575 flows.
  - [V-branch] Every adware capture contains a phone reboot, against 11 of 1,700 benign captures, and 51% of adware flows come after the reboot.
  - Any aggregate that encodes duration, flow count or reboot traffic would separate the classes trivially.
- [C] **Only a 10-minute window keeps the benign sets balanced.**
  - At ≥12 minutes, benign retention is 71.5% / 36.8% / 20.8% for Benign2017 / 2016 / 2015 (v2 clock-fixed timestamps). A 12- or 14-minute window would mostly keep Benign2017 and change the negative class.
  - **T = 10 minutes keeps 93.6–95.7% of every benign set.**
- [V] **Ordering within a capture is reliable only roughly.**
  - Timestamps have 1-second resolution and same-second ties keep CSV order, which is not time order.
  - The 12-hour clock bug misorders 46 captures in main's data; the fix exists only on `origin/data-cleaning-v2`.
  - Flows overlap in time, because sockets run concurrently.

**Hypothesis:**

- [H] Aggregation adds behavioural context rather than amplifying campaign signatures.
- [H] Flow order carries signal; that would be needed to justify an HMM.

**Verdict:**

- That flow-level "recall" is a mismatched target: **verified**.
- That package-level aggregation helps: **plausible, probably the largest lever, untested, and confound-prone**.
- An **HMM is not yet justified**: there are only about 83 adware sequences outside the final test, flows are concurrent, and timestamps have 1-second ties. A within-capture order-shuffle ablation should gate it.

### H3: dataset limitations

**Verified:**

- [V] 104 adware captures in 10 families, 4–15 per family.
  - Training holds only 32 adware captures and validation only 6 (5 families); the 0.20 threshold was chosen on those 6.
  - 83 adware captures lie outside the final test.
- [V] The coverage experiments (`docs/developer/app-coverage.md`) varied **captures per family, never the number of families**. Every run had 9 training families, because Selfmite substitutes when another family is held out. They also:
  - compared only two points (low vs high);
  - used a fixed 0.50 threshold without tabulating the benign false-positive rate, so recall changes are confounded with operating-point shifts;
  - evaluated on v1 replay, which includes all 310 final-test captures.
- **What those coverage experiments do not show:** diminishing returns, or whether the number of apps matters more than behavioural diversity.
- [V] The teammate's standalone family-split experiment (`drift_detection/README_drift.md`, around lines 122–136) found about 0 ΔF1 when Gooligan, Youmi or Selfmite was unseen. This supports "family novelty is not the main limit".
- [V] **Correction to the v2 branch.** Its `app_group` regex misses `2016-OK-` prefixes, so its "39 packages" undercounts. Main's `package_id` finds **49 packages in 101 captures**. v3 groups are unaffected.

**Unverified:**

- [V-branch, U] 4.28% of flows have a feature vector that also occurs in the other class, which sets an irreducible flow-level error floor.
- [V-branch, U] 53.7% of flows have at most 2 packets.

**Verdict:** H3 is supported as a **binding limit on what can be concluded**:

- about 83 independent adware units and about 10 family clusters;
- Selfmite is roughly one unit;
- the adware signal cannot be separated from the June recording campaign.

H3 is **not** supported in the strong sense that the dataset is fundamentally insufficient to learn adware.

### Why retraining did not help (64.2% frozen, 64.0% scheduled, 64.1% alarm-triggered)

- [V] Full retraining concatenates about 486k original rows with the released labels, unweighted (`pipeline/update_strategies.py`, around line 449).
  - At most **115** (placeholder) or **914** (generous) Selfmite labels ever reached a model that scored Selfmite flows. That is ≤0.19% of its rows.
- [V] **Headroom was small.** Selfmite sits about 5 points below known families, and the detector cannot see a change that size: a 5-point recall drop moves the batch flag rate by about 0.9 points.
- [V] **Label timing and the detector are not the explanation.**
  - Generous labelling (200 labels per batch, delay 2) did not help either, which rules out label timing alone.
  - Detector insensitivity cannot explain it, because scheduled retraining also failed.
- [H] The remaining candidates have **not been separated**: (a) dilution, (b) the missed flows are ambiguous at flow level, (c) the Selfmite signal is specific to each capture.
- The alarm-vs-schedule comparison is uninformative while the update rule itself repairs nothing.

## 2. Most important limitations

1. **Effective sample size.** About 83 adware captures (outside the final test) in 10 families. The unseen-family result rests on one Selfmite recording session. Flow counts (1.6M) overstate the evidence by orders of magnitude.
2. **Class–recording confounds.**
   - Capture date follows class.
   - Adware captures are about 4× longer and all include a reboot.
   - Recording campaigns are as separable as adware is from benign ([V-branch]).
3. **Capture-level labels.** Flow "recall" means recall on flows recorded during adware captures, including OS, DNS and post-reboot traffic.
4. **Reused evaluation data.** The v3 replay has been examined repeatedly. The final test is reserved but not pristine: all 310 of its captures were evaluated as part of v1 replay before 2026-11-20.
5. **Metric and operating-point inconsistency.** Recall comparisons were made at different benign false-positive rates; F1 is near the trivial baseline. No matched-budget model comparison exists.
6. **Data versioning.**
   - The v2 cleaning (clock fix, extractor fixes, reboot metadata) is unmerged.
   - Adopting it changes the dataset hash, which invalidates the saved forest and replay plans.
   - Within-capture order is reliable only at minute scale.
7. **Missing artifacts.** Same-flow scores for non-RF models were never saved. The dataset and models live on a teammate's machine.

## 3. Top experiments (ranked by information per effort)

The ranking puts the cheapest discriminating tests first, and each is designed so that a negative result is still informative.

| Rank | Experiment | Hypotheses it separates | Training? | Cost |
| --- | --- | --- | --- | --- |
| 1 | **E1: frozen-forest capture-level check in a 10-minute pre-reboot window** | H2 (does aggregation add signal?) vs campaign confound (H3); exact-twin share among missed flows (H2 vs H1) | No forest training (one small logistic-regression baseline, fitted on the selection set) | Half to one day of code; minutes of compute |
| 2 | **E2: Selfmite oracle-retraining ladder** | Retraining failure: dilution vs capture-specific signal vs flow-level ambiguity | About 9–11 RF fits | Half a day of code; about 4 min (24 cores) to about 30 min (1 core) |
| 3 | **E3: protocol ladder with negative controls** | H0 (random-flow vs package vs family-disjoint) and whether the adware signal beats campaign signatures | About 45–55 small RF fits | About 1 day of code; 20–30 min of compute |

### E2 details

- **Arms:**
  - R0: the frozen forest.
  - R1: training plus all of Selfmite capture A, tested on B, and the mirror.
  - R2/R3: A up-weighted by about 4.1 and by 20.
  - R4: the same-capture upper bound: training plus the first half of B, tested on the second half.
  - R5: matched known-family control flows.
- **Cutoffs:** each forest gets its own cutoff at ≤10% benign false-positive rate on validation, excluding the 3 training-shared packages.
- **Readout:**

  | Result | Interpretation |
  | --- | --- |
  | R2/R3 > R0 by ≥5 points and R5 does not gain | Dilution: weighted retraining is the fix |
  | Only R4 > R0 | Capture-specific signal: needs more captures (H3) |
  | R4 ≈ R0 | Flow-level ambiguity: no retraining or selection can fix it (H2) |

- **Caveat:** this explains the Selfmite case only (n = 2 captures). It does not generalize.

### E3 details

- **Pool:** v3 training, validation and detector calibration (1,150 captures; 63 adware in 9 families). Replay and the final test are excluded.
- **Model:** RF on 120k benign + 40k adware sampled flows.
- **Rungs:**
  - R0: random flow split;
  - R1: package-grouped 5-fold;
  - R2: leave-one-family-out (LOFO);
  - R3: adware vs Benign2017 within the first 10 minutes.
- **Negative controls:** benign pseudo-classes under R0 and R1; Benign2017 vs Benign2015.
- **Readout:**
  - R0 ≫ R1 and the benign pseudo-class control is high under R0: random-split inflation through fingerprints.
  - R2 ≈ R1: family novelty is not the limit.
  - R3 ≈ the campaign control: the adware signal is no stronger than campaign signatures.
- **Rules:** every model is diagnostic only and discarded. Never use this experiment to choose a model or cutoff. The 10-minute window replaces the report's 14 minutes, following the window finding in section 1.

**Deferred (gated):**

- **Matched-budget expert panel**, Stage A only: RF, balanced RF, LightGBM ×2 and an `min_samples_leaf=20` RF.
  - Cutoffs at ≤10% benign false-positive rate on validation.
  - Includes a static rank-averaged ensemble, same-flow rescue rates and a per-phase oracle.
  - Build a selector only if a pair rescues ≥15% of misses at matched budget **and** the per-phase oracle gain is ≥3 points.
  - This overlaps `next-steps.md` steps 2–4 and the `feature-set-comparison` branch, which provides the matched-budget cutoff rule. Run it after the three above.
- **HMM**, only after a within-capture shuffle ablation shows order carries signal.

## 4. What remains unverified

- **The paper's remaining open points** (its split, task, Table IV results, feature types and capture states were checked against the full text on 2026-11-21):
  - whether its 88.3% recall is weighted or malware-class recall;
  - whether flows of one app or capture appeared in both its training and evaluation sets (not documented; leakage not established).
- **All [V-branch] dataset claims:** reboot asymmetry, 4.28% cross-class identical vectors, 53.7% fragments, and the campaign AUCs. None have been reproduced by us.
- **Every claim about matched-budget model differences, error overlap, regularization effects, aggregation gains and temporal signal.** No experiment exists for any of them.
- **Every number in section 1 marked [C].** These include the selector power calculations, the counter's 22% error rate and the window retention rates. They are computed from metadata or stated assumptions, not from flows.
- **The superseded diagnostics** (AUC 0.710 → 0.698; Selfmite-only trees at AUC 0.53–0.60). They came from pre-fix code and were never repeated.
- **Missing cross-examination.** The workflow's cross-examination and red-team stages did not run, so conflicts between the investigator reports were not adversarially resolved.
  - **Known disagreement on window length:** the evaluation report proposed 14 minutes, while the package-level report showed 14 minutes is infeasible for Benign2015/2016. This plan adopts 10 minutes.

## 5. Implementation plan for the next experiment (E1: frozen-forest capture-level check)

**Question:** within a common 10-minute window, does aggregating the frozen forest's flow scores per capture separate adware captures from benign captures:

- better than model-free window statistics, and
- better than the same statistic separates recording campaigns?

### Prerequisites

1. **Data and model.** Use the machine that has v1 `data-cleaning/output/flows_sorted.parquet` (SHA-256 must match `dataset_sha256` in `splits/app_groups_v3.json`) and `results/app_disjoint.joblib`. Work on a new branch from `main`.
2. **Preregistration.** Commit a short preregistration (in the experiment's guide) **before scoring**. It fixes:
   - T = 10 min;
   - the aggregator list, with **mean P as the single primary statistic**;
   - the selection and evaluation populations below;
   - capture-level budgets of 5% and 10% benign capture false-positive rate;
   - the go/no-go and stop rules below.
3. **Metadata from the v2 branch (read-only; features stay v1):**
   - per-capture `reboot_minute` from `git show origin/data-cleaning-v2:data-cleaning/output/per_app_summary.csv`;
   - a port of `fix_12_hour_clock` from `origin/data-cleaning-v2:data-cleaning/clean_data.py`, applied to timestamps only, to compute minutes since each capture's first flow.

### Code (new files only; nothing frozen changes)

- `experiments/capture_level_check.py` and `configs/capture_level_check.yaml`.
- **Groups.** Read validation (minus the 3 captures from training-shared packages), detector calibration and replay through `AppGroups` (v3). The reserve guard blocks the final test; refuse to run if `CSE542_ALLOW_FINAL_TEST` is set.
- **Window.** Keep flows with minutes since capture start < 10. Drop:
  - captures shorter than 10 min;
  - captures whose `reboot_minute` is < 10 (expected: one Gooligan and about 3 benign).
- **Scoring.** Score window flows with the saved forest via `forest_probability` (deterministic). The forest is not refitted.
- **Per-capture features:**
  - A0, model-free: flow count, distinct-second count, share of UDP flows, share of flows with ≤2 packets, share of routine flows, median duration and median bytes;
  - **Primary: mean P** over the capture's window flows. It does not depend on the 0.20 cutoff.
  - Exploratory: share of flows with P > 0.20 (that cutoff was chosen on validation), and the median, q75 and q90 of P.
- **Model-free baselines** (the only fitting in E1):
  - each A0 statistic used alone as a score; its direction is fixed on the selection set;
  - a logistic regression on the standardized A0 statistics, fitted on the **selection set only** and applied unchanged to the evaluation set.
- **Thresholds.** Set capture thresholds per aggregator at a 5% and a 10% benign capture false-positive rate, on the **selection set only**: detector calibration plus validation minus the shared packages (about 31 adware, about 475 benign). Apply them unchanged to the evaluation set: **replay only** (about 18 known-family adware plus 2 Selfmite, about 300 benign).
- **Campaign controls (same statistics):**
  - Benign2017 vs Benign2015+2016 capture AUC;
  - paired mean-P differences across package-matched multi-set benign pairs;
  - adware vs Benign2017 only.
- **Diagnostics:**
  - detection vs T for T = 1, 2, 3, 5, 7, 10;
  - per-class intra-capture correlation (ICC) of flag rates;
  - among missed adware window flows, the share with an exact 57-feature benign-training twin, the share with ≤2 packets, and the share that are routine.
- **Selfmite:** report the 2 captures only as positions in the benign score distribution. Exclude them from the decision AUCs and recall. Draw no conclusion.
- **Output.** Write an atomic snapshot to a unique directory, e.g. `results/capture_level_check_<date>/`: `config.yaml`, `summary.json`, per-capture table, `report.md`, `snapshot.json`.

### Metrics and uncertainty

- **Populations.**
  - **Selection (development) set:** detector calibration plus validation minus the 3 training-shared packages.
    - Validation belongs here, not in evaluation. The forest was chosen on it (validation F1) and so was its 0.20 cutoff, so validation is not independent of the scores being aggregated.
    - Thresholds, A0 score directions and the logistic regression are fitted on this set.
  - **Evaluation set:** replay only, known-family captures for the decision metrics.
  - Every go/no-go comparison uses evaluation-set AUCs of the primary statistic (mean P). The other aggregators are exploratory and get no decision weight, which avoids picking a winner among several.
  - AUCs pooled over all groups are descriptive. They are never computed for the logistic regression, because its training captures would be included.
- **Capture-level AUC** (evaluation set for decisions), with 95% CIs from a package bootstrap, plus a family-cluster bootstrap for adware.
- **Recall at 5% and 10% capture false-positive rate**, with Clopper–Pearson and cluster-bootstrap intervals. Descriptive only. With about 18 evaluation adware captures, one capture is about 5.6 recall points.
- **Never compare capture-level numbers with flow-level or published numbers.**
- **What replay can support.** Replay captures have been scored and examined at flow level many times, though never aggregated per capture.
  - **Legitimate:** within-experiment comparisons on identical replay captures with everything fixed beforehand: mean P against the model-free baselines, and adware vs Benign2017 against the campaign control. These can decide whether to *continue* the capture-level track.
  - **Exploratory only:** absolute capture-level AUC or recall as an estimate of performance, any statement about Selfmite, and any comparison chosen or adjusted after seeing replay results.
  - **Confirmatory:** none in E1. A confirmatory capture-level claim needs a preregistered protocol on family-held-out development folds, plus one final-test run at the end of the project. Even the final test was historically part of v1 replay.
- **Sensitivity run:** exclude the clock-affected captures instead of fixing them.

### Decision rules (preregistered)

- **Go to a trained, family-held-out capture classifier** if both hold:
  - on the evaluation set (known-family replay captures), mean-P AUC beats the stronger of the model-free logistic regression and the best single A0 statistic (that statistic chosen on detector calibration) by ≥0.05, with the CI lower bound of the difference > 0;
  - on the evaluation set, adware-vs-Benign2017 AUC beats the Benign2017-vs-rest campaign AUC by ≥0.10.
- **Stop the capture-level track and record a negative or confounded result** if any of these hold:
  - on the evaluation set, the CI of the mean-P minus model-free difference includes 0 (the same baseline as the go rule);
  - the campaign-control AUC is ≥ the adware-vs-Benign2017 AUC minus 0.05;
  - fewer than about 40 adware captures survive the window rules **across the selection and evaluation sets combined** (about 49 expected);
  - fewer than **15 known-family adware captures** survive in the **evaluation set (replay)**. About 18 are expected, so the earlier floor of 20 cannot be met once validation leaves the evaluation set. Below 15, even the AUC difference is too unstable to read.
- **Power caveat:** with about 18 evaluation adware captures, a package-bootstrap CI on an AUC difference may easily span 0.1 or more. An inconclusive result is a likely outcome and must be reported as such, not rescued by pooling in validation or detector calibration.
- **Between the go and stop rules:** if neither rule fires (e.g. a positive difference whose CI is too wide), record the result as inconclusive. Do not adjust T, the aggregators or the budgets after seeing evaluation results.
- **Interpretation of the missed flows:**
  - a large exact-twin share supports flow-level ambiguity (H2) and the retraining explanation;
  - a small share points to model failure (H1).

### Tests and documentation (per AGENTS.md)

- **Synthetic unit tests:**
  - window filtering, including the reboot and short-capture exclusions;
  - the clock-fix port, against v2's documented cases;
  - the capture-threshold rule, including that evaluation labels cannot change thresholds;
  - no read of the final test;
  - aggregate invariance to row order within a capture.
- **Run** `python3 -m unittest discover -s tests` and `python3 drift_detection/test_drift_psi.py`.
- **Docs:** add `docs/developer/capture-level-check.md` and a results page, and link both from `docs/index.md`.

### Integration note (groupmate)

This experiment is offline and needs no AWS change. If capture-level detection were adopted later, the batch contract would need to carry per-capture state (window start, running aggregates) and emit per-capture decisions with time-to-detect. Inference and retraining cost would then be per capture, not per flow.

## 6. How results would change the drift and retraining conclusions

- **E2 shows dilution.** The retraining comparison should be rerun with weighted or rebalanced updates. The current "retraining does not help" result is then an artifact of the update rule.
- **E2 shows flow-level ambiguity.** No flow-level update policy can beat the frozen model on Selfmite. The scheduled-vs-alarm question is moot at flow level and should move to capture level (if E1 passes).
- **E1 passes.** The concept-drift study should be repeated with capture-level detection as the unit, with its own baseline.
- **E1 fails or is confounded.** Report it as a dataset limitation (campaign confound) with evidence, rather than as a modelling failure.
- **E3 shows strong random-split inflation.** The gap to the literature is explained, and our app-disjoint numbers are the honest ones.

Whatever the outcomes, the current conclusion stands: on this replay, alarm-triggered updates gave no quality gain over scheduled ones, at more updates and 13–22 investigations, because no update rule repaired either shift.

## 7. Research question

The broader framing ("under what conditions can model selection and retraining improve detection, and is the limit classifier choice, context or data diversity?") is only partly justified.

- **Justified:** explaining *why* retraining did not help (E2) and whether the flow is the wrong unit (E1). These follow directly from the original result.
- **Not justified:** adding adaptive model selection as a research thread. The evidence gives it no headroom and no statistical power on this replay.

**Recommended framing:** "Why do drift-triggered and scheduled retraining fail to improve Android adware detection on CICAndMal2017, and does changing the unit of detection or the update rule change that?"
