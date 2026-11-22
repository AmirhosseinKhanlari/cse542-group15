# Final research assessment and decision: what to implement first (2026-11-21)

**Status: decision document. Nothing was implemented and no model was trained.** It builds on [the interim assessment](research-assessment-interim.md), its four completed investigation reports, and the user's check of the original paper's full text.

A final review workflow produced the material here:

- **Cross-examination:** three critics, covering H0/H3 with E3, H1 with E2 and model selection, and H2 with E1 and temporal models.
- **Independent red team:** one reviewer on statistics and leakage.
- **Decision panels:** two independent panels. One prioritized defensibility, the other feasibility and coherence with the project.
- **Adversarial review:** one final attack on the chosen first experiment.

Raw outputs are local, outside the repository: `~/.claude/projects/-Users-kalvinliang-projects-cse542-cse542-group15/d0e9b838-0844-428d-9abb-f68dc281099d/subagents/workflows/wf_3f03861e-f72/journal.jsonl`.

Labels:

- **[V]** verified in repository files;
- **[V-branch]** only on unmerged `origin/data-cleaning-v2`;
- **[C]** computed by a reviewer from committed metadata or stated assumptions; spot-checked where noted, not reproduced from flows;
- **[H]** hypothesis;
- **[U]** unverified.

No dataset, results or models exist on the machine where this was written.

## Decision in one paragraph

**Implement E2 first: a corrected "retraining ladder" that tests why retraining did not repair Selfmite.** It starts with a Stage 0 reproduction and matched-false-positive check, and adds a preregistered Feiwo replication.

- Both decision panels independently chose E2 over the interim report's E1-first plan, and the adversarial review confirmed it after merging their designs.
- **Reason:** the project's headline result is that frozen (64.2%), scheduled (64.0%) and alarm-triggered (64.1%) full retraining gave the same Selfmite recall. E2 is the only candidate that tests that result.
- **Every outcome is still a reportable conclusion**, including the null ones.
- **Dissent:** the independent red team and the E1 critic preferred a revised E1 first, because it needs no training. This was overruled for three reasons:
  - a positive E1 cannot be read as adware behaviour, because every adware capture shares the 13–16 Jun recording period;
  - E1's most likely outcome is "inconclusive";
  - E1 says nothing about retraining.
- **Then E3-min** (protocol sensitivity), **then revised E1** with the temporal shuffle test folded in, if time allows.
- **Not pursued this semester:** dynamic model selection and an HMM.

## 1. Final assessment of H0–H3

| Hypothesis | Verdict | Strongest evidence | What overstated it |
| --- | --- | --- | --- |
| **H0** evaluation methodology explains the gap to the paper | **Partly supported; ill-posed as "explains the gap".** | [V] Operating point alone moves our recall by more than 30 points (34% → 69%, threshold 0.50 → 0.20). [V] The paper's binary task pools all four malware categories. Its 60/40 Weka Resample split documents no app separation. Its recall definition is unspecified. | Claiming that a split experiment on our data could *explain* the paper's 85.8/88.3. It can only show those figures are *consistent with* split or metric effects. No leakage claim about the paper. |
| **H1** classifier limits or model selection | **H1 (classifier choice and regularization): untested, prior uninformed. H1b (adaptive selection): not supported and not evaluable here.** | [V] No matched-budget comparison exists. RF and balanced RF at 0.20 give near-identical confusion matrices. LightGBM was only evaluated at a different operating point. | The interim's "low-to-moderate prior" for regularization rested on validation F1, which sits near the flag-everything floor. Selection being "untestable because of power" missed the decisive reason: the unseen phase is 2 captures from one session, on reused replay, with no evidence that models make different errors. |
| **H2** flow-level classification lacks application or temporal context | **H2a (flow "recall" is a mismatched target): supported [V]. H2b (aggregation adds behaviour): untested. H2c (order and HMM): not justified.** | [V] Labels are per capture. [V-branch] Every adware capture contains a reboot, and adware captures run about 4× longer. | "Probably the largest lever" has no supporting evidence. [C] One reviewer's mixture bound suggests about 20 points of flow-level headroom at 10% FPR, which points back toward H1. |
| **H3** dataset limits and recording artifacts | **Strongly supported as a limit on what can be concluded; modestly supported as a limit on what can be learned; "fundamentally insufficient" untested.** | [V] 83 adware captures outside the final test. Family is confounded with source tag and recording day. [V/V-branch] Selfmite is one recording stream: 4 consecutive one-hour slots on 14 Jun, so the final-test Selfmite captures cannot confirm a replay result. | The interim's "inseparable from the June campaign". At a matched time gap, adware vs Benign2017 (0.67–0.69) exceeds within-campaign drift (Benign2016 early vs late: 0.58) [V-branch, one seed]. That is weak evidence of a real adware signal. The family-novelty bullet was cherry-picked: the teammate's own experiment finds dF1 ≈ −0.05 for 4 of 7 families (`drift_detection/README_drift.md`, around lines 129–133). |

**The retraining result (64.2 / 64.0 / 64.1):**

- **The tie is largely structural.** [C] Under placeholder labels, scheduled retraining used Selfmite labels in only about 10 of 30 Selfmite batches, and alarm-triggered retraining in about 1 of 30.
- **Headroom was small:** 5–7 points at 0.20. [V]
- **The detector is neither the cause nor a fix.** It alarmed on 3 of 30 Selfmite batches against 6 of 60 normal batches. [V]
- **The informative null:** generous labels, up to 914 Selfmite labels from the same captures and interleaved across them, gave −0.002 [V]. [C] The same rule lifted one known-family capture, which argues against pure dilution.
- **Still unseparated:**
  - dilution, including leaf-flip effects;
  - capture or session specificity;
  - flow-level ambiguity;
  - a limit of the RF itself.

## 2. Major cross-examination findings

1. **Paper comparison.** "E3 explains the gap to the literature" contradicts the interim's own "not comparable" statement. Rewrite it as "measures our setup's split sensitivity". [V]
2. **App-disjoint numbers are less inflated, but not unconfounded.** Benign-set signatures (campaign *or app version*; the data cannot separate the two) transfer across apps. Report adware vs Benign2017 next to pooled numbers. [V-branch]
3. **Correction of my error in the interim report.** The interim §5 says the frozen forest "was chosen on validation". That is wrong.
   - [V] The deployed forest is the original unweighted RF. The validation-F1 winner was the balanced RF, and it was not adopted (`docs/developer/classifier.md`; `docs/developer/model-search.md`).
   - Only the 0.20 cutoff depends on validation.
   - Also, `detector_calibration` is mostly former v1 replay, so it has the same examination history as replay. Splitting E1 into a selection set and an evaluation set therefore buys no independence, and costs adware captures. (See §4, E1.)
4. **E1 counts.** From metadata [C]: selection set 30 adware / 504 benign; replay 18 known-family adware / 281 benign. The interim estimates were about 31/475 and 18/300.
5. **McNemar wording.** The interim's "155–1,742 discordant-pool labels" are totals of *labelled adware flows*, not discordant labels. [C]
6. **"Nothing to save on retraining" holds for a stronger reason than stated.** Retraining compute is trivial (about 22 s per refit on 24 cores [V]). The binding costs are labels and investigations, and a selector also consumes labels.
7. **Errors in the interim to fix at its next edit:**
   - §6 "gap explained";
   - the selective family-novelty bullet under H3;
   - the rule "small exact-twin share → H1" (twin shares are only a lower bound on ambiguity);
   - "forest chosen on validation";
   - the E1 counts;
   - the E3 fit count.

   This document supersedes those statements.

## 3. Red-team findings and required corrections

**E2 as originally written is not fit to run.** [C, three reviewers]

- Its unweighted arms repeat the existing generous-label run.
- Its "same-capture" arm R4 trained on the first half of a capture and tested on the second. The reboot sits at the midpoint (25.95 of 51.2 min and 26.03 of 51.8 min [V-branch]), so R4 measured pre-reboot → post-reboot transfer.
- It had no non-RF learner, so it could not tell ambiguity apart from a limit of the RF.

The corrected design in §5 fixes all three.

**E1 as written has a stop rule that mislabels underpowered results as negative.**

- With 18 evaluation adware captures, a true +0.10 AUC gain would trigger "stop and record a negative" 50–72% of the time. [C, simulation]
- Its campaign control (Benign2017 vs rest) cannot diagnose anything for an adware-vs-benign forest.
- The 10-minute window is cut short by capture ends: 79/65/24% of Benign2015/2016/2017 windows end within 2 minutes of the capture's end, against 0% of adware [C].

Revisions are listed in §4.

**E3 as written over-claims and has weak rungs.**

- Its family-held-out rung (LOFO) confounds family with source tag and recording day.
- Its campaign-matched rung changes the negative class and the window at once.
- Both largely repeat existing evidence on the v2 branch and in the teammate's drift README.

Reduce it to **E3-min** (§4).

**Shared risk:** the 10-minute window's end-of-capture asymmetry affects E1, E3's campaign rung and the shuffle test. Use a window of [0, 8) minutes with eligibility ≥10 minutes.

## 4. Comparison and ranking

| Rank | Experiment | Validity (after corrections) | Information | Effort | Link to the drift/retraining question |
| --- | --- | --- | --- | --- | --- |
| **1** | **E2: retraining ladder (corrected)** | Moderate. One Selfmite session; Feiwo gives capture-level replication | Highest for the report's central claim. Every outcome is reportable | About 2–3 developer-days of code; about 2–2.5 h of compute (fits, scoring, Stage 0) [C] | **Direct.** It bounds what any flow-level update rule can achieve on this replay |
| 2 | **E3-min: split sensitivity** | High for the paired random-flow vs package-grouped core | Moderate. One measured number on split and metric sensitivity | About 0.5 day of code; under 1 h of compute | None. It supports the evaluation-limits and related-work sections |
| 3 | **E1 revised: capture-level screen** | Low to moderate. A positive cannot be read as behaviour | Moderate for the "is the flow the wrong unit?" question | About 0.5–1 day; minutes of compute, no forest training | Indirect. Capture-level drift would be future work |
| 4 | **T: within-capture order-shuffle test** | High as a control, but the prior is low | Low. It only gates an HMM | About 0.25 day *inside* E1; not worth running on its own | None |

**E3-min, if run:**

- **Core:** paired 5-fold random-flow vs package-grouped evaluation on the same 40k adware / 120k benign sample (v3 training + validation + detector calibration), 3 group seeds.
- **Paper-like split:** one full-density 60/40 class-stratified, Resample-like split, plus its capture-disjoint counterpart.
- **Controls:**
  - benign pseudo-positive captures (63, stratified by set and length);
  - within-family adware halves under random split;
  - a deterministic assertion that no capture or package appears on both sides.
- **Metrics:** AUC, pAUC(FPR ≤ 0.1), class recall at 5% and 10% FPR, and Weka-style weighted precision/recall at 0.5, to show how much the metric definition alone moves the headline.
- **Preregistered margins:**
  - inflation if paired difference ≥ 0.10 with lower bound > 0.05;
  - equivalence if the 90% CI lies within ±0.03.
- **Rules:**
  - Drop LOFO and the campaign rung.
  - Never use it to choose a model, threshold or window.
  - Never claim it explains the paper.
- **Bonus:** running both arms at `min_samples_leaf` ∈ {1, 20} answers the same-app vs cross-app regularization question at no extra cost.

**E1 revised, if run:**

- **Pool:** one examined, frozen-forest-unseen pool: detector calibration, replay, and validation minus the shared packages. That gives 48 known-family adware captures in 9 families [C], instead of a replay-only evaluation set.
- **Window:** [0, 8) minutes, captures ≥10 minutes long. Benign2017 are the decision negatives.
- **Baselines:** cross-fitted, family-held-out model-free baselines, including fingerprints of `Init_Win_bytes`.
- **Tests:**
  - incremental value of mean P beyond the model-free baselines;
  - a date-gradient control within Benign2017 (16–17 Jun vs 20–23 Jun).
- **Decision rules:**
  - futility only if the upper 95% bound of the difference is < +0.05;
  - go only if the difference is ≥ 0.05 and its lower bound > 0;
  - anything else is inconclusive.
- **Scope:** it measures *unseen captures of known families*, not unseen families.

## 5. First experiment: E2 retraining ladder (merged corrected design)

**Question:** Why did unweighted full retraining not repair Selfmite, even with up to 914 same-capture labels? The candidate explanations, all **[H]** and not mutually exclusive:

- **D, dilution:** the new labels are at most 0.19% of training rows.
- **S, session or environment:** gains come from same-morning device or network fingerprints.
- **G, generic mass:** heavy adware weight flips mixed leaves for any family.
- **K, capture-specific:** one capture does not teach another.
- **A, flow-level ambiguity:** the missed flows are inseparable with these 57 features.
- **L, learner limit:** the unregularized RF fails where another learner succeeds.

E2 does **not** "explain the 64.2/64.0/64.1 tie"; label timing largely does. It explains why the generous-label retrain stayed null, and bounds what any flow-level update rule could achieve.

### 5.1 Stage 0: reproduce the reference and read it at a matched false-positive rate (no new modelling)

1. Re-run `experiments.update_comparison` (placeholder and generous configs) and `experiments.alarm_policy_comparison` at the current commit.
   - Write each to a unique `results/` directory, starting from an **empty cache**.
   - The recorded `_final` runs predate `predictions.npz`, so the results cannot be recomputed from saved files [V].
2. **Assert** that every per-batch confusion matrix equals the recorded `_final` reports.
   - If they differ, stop, and do not use `pipeline/run_cache.py` for E2.
   - This is also the first recorded test of the run cache (commit `2ff9ea7`: "result is not recorded").
3. Compute keep vs full retrain (and vs alarm) Selfmite recall at **matched realized benign FPR**, on the batches after Selfmite labels.
   - **If the difference from the fixed-0.20 figures is ≥2 points:** correct `docs/experiment-results/update-comparison.md` first.
   - **If full retrain beats keep by ≥3 points at matched FPR:** the premise changes. Record that, and run only the weighted Part A arms, as confirmation.
4. **Descriptive:** the share of missed vs caught Selfmite flows with an exact or near (rank-distance) 57-feature twin in benign training. This is a lower bound on ambiguity.

### 5.2 Populations (all IDs prelisted in the preregistration)

- **Base training:** v3 training, 579 captures (485,936 rows) [V].
- **Benign evaluation set E_b**, shared by every arm and fixed before any fit:
  - v3 replay benign, minus 4–5 reserve captures for the null-addition arm (stratified by benign set), minus Part C's half H1;
  - **FPR\*** = the frozen forest's realized FPR on E_b at threshold 0.20.
- **Part A (Selfmite, primary):**
  - replay captures `b3a694` (A) and `c12494` (B) [V], same 14-Jun stream;
  - reboot minutes 25.95 and 26.03 [V-branch];
  - both have timestamps_reordered = 0 [V-branch].
  - The final-test Selfmite captures `3d4b49` and `c290b9` are never read. They come from the same stream and could not confirm anything.
- **Session and mass controls:**
  - Kemoge `6a6663` (replay, 13 Jun, 3,856 flows) [V];
  - Shuanet `5e548f` (replay, 14 Jun, same morning, 3,903 flows) [V].
  - Both are removed from the side-effect population, which leaves 16 known-family replay captures.
- **Part B (Feiwo, replication):**
  - Base_F = training minus its 4 Feiwo captures.
  - Pool = the 12 non-final Feiwo captures (training 4, validation 1, detector calibration 4, replay 3 [V]), over 3 recording days.
  - The 2 clock-misordered captures (`40b9b7`, `b3c757` [V-branch]) are used only in cross-capture arms.
  - The 3 final-test Feiwo captures are never read.
- **Part C (Benign2017 shift, secondary):** replay Benign2017 captures split by package into halves H1 and H2.

### 5.3 Arms

All arms are full-data RF refits (100 trees, sklearn defaults) with `sample_weight` on the added rows. Seeds are {42, 7, 1} where marked. **Predictions are saved; models are not** (each is about 1.24 GB). One forest is in memory at a time.

**Part A:**

| Arm | Training additions | Test | Seeds |
| --- | --- | --- | --- |
| R0 | none (the frozen forest) | A, B | none |
| R0r (refit noise) | none (refit) | A, B | 3 |
| N0 (null addition) | about 2,300–3,500 flows from the reserve benign captures, w=1 | A, B | 3 |
| R3 (cross-capture) | A at w=4.1 and w=20 | B; mirror B → A | 3 at w=20, 1 at w=4.1 |
| R5 (generic mass, different day) | Kemoge `6a6663`, mass-matched to R3 at w=20 | A, B | 3 |
| R5′ (same session) | Shuanet `5e548f`, mass-matched | A, B | 3 |
| R4a (within-capture, primary) | per capture: 2-minute blocks in a train / guard / test / guard cycle, built separately before and after the reboot; guards ≥120 s on both sides; drop any training flow whose [start, start+duration] reaches a guard or test block; train blocks at w=20 | that capture's test blocks, per reboot phase, excluding the first 2 min after the reboot | 3 |
| R4b | as R4a, pre-reboot blocks only | pre-reboot test blocks | 1 |
| R4c (leaky ceiling) | random 50/50 within-capture flows, w=20 | the other half; labelled as including adjacency leakage | 1 |
| CL (learnability ceiling, required) | dedicated Selfmite-vs-benign learners on R4a's train blocks vs a fixed 50k benign sample: **`HistGradientBoostingClassifier`** (balanced weights; required) and RF with `min_samples_leaf=5`, balanced; LightGBM optional | R4a test blocks vs a disjoint E_b sample; also cross-capture | small fits |

For the mass-matched contrast for K, pair R3 at w=4.1 (about 14.1k effective rows) with R4a at w=20 (about 17k) [C].

**Part B (preregistered with Part A; runs if at least 1 week remains, whatever Part A shows):**

- Base_F with 3 seeds.
- k=1 added captures (4 day-stratified draws) at w ∈ {1, 4.1, 8, 20}.
- k ∈ {2, 4, 8} at w=1, 2 draws each.
- R4a and CL on two within-capture-eligible captures.
- Test set: the pool minus the added captures.

**Part C (secondary):**

- Training plus H1 at w ∈ {1, 5}, 1 seed.
- **Readout:** H2 Benign2017 FPR at the cutoff that holds known-family replay recall at keep's level.

### 5.4 Selection and threshold rules

- Nothing is selected after the preregistration: arms, weights, seeds, blocks and capture IDs are all fixed in advance.
- **Primary read-off point:** recall where each arm's realized FPR on E_b equals FPR\*, linearly interpolated on the ROC. This is the operating point of the original result.
- **Secondary read-off point:** recall at 10% FPR on E_b. FPR\* is about 0.34, which is unrealistic, so do not generalize from one point to the other.
- **Deployable cutoff (descriptive):** for each forest, the threshold whose validation FPR matches keep@0.20's.
  - Validation excludes the 3 training-shared packages, and the Feiwo validation capture in Part B.
- A fixed 0.20 threshold is never compared across refits.

### 5.5 Metrics

**Primary:**

- **Part A:** Δ recall vs R0 at FPR\*, separately for A and B, on all test flows and on flows without an exact twin in the added rows.
- **Part B:** for each of the 12 pool captures, the mean of (k=1, w=20 minus seed-matched Base_F) over the draws in which it is a test capture.

**Secondary:**

- normalized pAUC(FPR ≤ 0.1) and AUC;
- R4a recall per reboot phase;
- known-family side effects on the 16 remaining captures;
- **realized Benign2017 FPR**: a Part A effect counts only if Benign2017 FPR rises ≤2 points over R0's;
- twin shares;
- CL pAUC.

### 5.6 Decision rules (preregistered)

- **Part A effect:** all four must hold.
  1. Δ ≥ 5 points.
  2. Present in both directions (A → B and B → A), or in both reboot phases for R4a.
  3. Larger than twice the seed range of R0r and N0.
  4. The Benign2017 FPR guard holds.
- **CL:**
  - passes if its pAUC is ≥ R0's on the same flows + 0.10 in both captures;
  - fails if it is < R0 + 0.03 in both;
  - otherwise inconclusive.
- **Part B:**
  - **Effect:** mean Δ ≥ 5 points, at least 10 of 12 captures positive (exact two-sided p = 0.039), and the same sign on all 3 recording days.
  - **Futility:** upper bound of the 90% t-interval < 3 points.
  - **Headroom gate:** Base_F's recall gap at FPR\* between known-family dev-pool captures and its Feiwo pool captures. This avoids the circular "frozen minus Base_F" gate.
  - Report the fixed-W contrast (k=8, w=1 vs k=1, w=8) descriptively only: its best possible sign-test p is 0.125.
- Anything else is **inconclusive**.

### 5.7 Uncertainty and leakage controls

- **Part A has no inferential CI**, because it covers one session.
  - The seed range is the noise band, and a within-capture minute-block bootstrap is descriptive.
  - Flow-level binomial or McNemar intervals are forbidden.
- **Part B:** the unit is the test capture (paired). Results by day (3 clusters) are reported descriptively.
- **Data-access guards:**
  - final-test reserve guard, and refuse to start if `CSE542_ALLOW_FINAL_TEST` is set;
  - prelisted and disjoint E_b, null-addition and Part C halves;
  - guard bands with the flow-extent rule; assert max `Flow Duration` ≤ 120 s in both Selfmite captures.
- **Reboot timing:** convert the reboot to clock time as the v2 `first_time` + `reboot_minute`. Do not add it to the v1 first flow.
- **Twins:** report results on non-twin flows.
- **Isolation:** no E2 output feeds detector thresholds or the drift experiments.
- **Protect E1 first.** Commit E1's preregistration before anyone opens Stage 0 outputs, because E2's saved frozen-forest scores reveal E1's replay units. Otherwise, report E2 side effects pooled only.

### 5.8 Implementation requirements

**New files only:**

- `experiments/retraining_ladder.py` and `configs/retraining_ladder.yaml`;
- `docs/developer/retraining-ladder.md` (the preregistration: commit it before the first fit) and a results page, both linked from `docs/index.md`;
- `tests/test_retraining_ladder.py`, synthetic. It covers:
  - block, guard and flow-extent construction;
  - mass matching;
  - FPR\* interpolation;
  - that replay labels cannot change any threshold;
  - no final-test read;
  - prelisted populations staying disjoint.

**Reuse:**

- `pipeline.app_groups.AppGroups` (v3) and the reserve guard;
- `pipeline.update_strategies` loading and `forest_probability` (deterministic scoring);
- the step-1 configs for Stage 0;
- reboot minutes read-only from the v2 per-app summary.

**Unchanged:** the frozen forest, the saved replay plans, the detector, and every recorded result.

**Run:**

- Stage 0 commands with new `--output` paths and an empty cache;
- then the ladder into `results/retraining_ladder_<date>/`, written atomically as a snapshot;
- `python3 -m unittest discover -s tests` and `python3 drift_detection/test_drift_psi.py`.

**Cost** [C, adversarial review; the decision panels' 1–1.5 days was an underestimate]:

- about 2–3 developer-days;
- about 1 h of scoring (about 318k replay flows per arm, about 70 arms);
- about 26 min of fits;
- 40–60 min of Stage 0 with an empty cache;
- 7 GB RAM on the data machine.

**Interface note (AWS teammate):** no change. If the D (dilution) branch fires, the only future change would be an optional `label_weight` parameter for FullRetrain.

### 5.9 Expected outcomes and how each changes our direction

| Outcome | Interpretation | Next step |
| --- | --- | --- |
| Stage 0: matched-FPR difference ≥2 points from the fixed-0.20 figures | The headline partly reflects operating-point drift | Correct `update-comparison.md`, then read E2 against the corrected baseline |
| R3 (w=20) ≥5 points in both directions; R5 and R5′ under half of that; holds on non-twin flows; Part B shows dose-response | **D (dilution):** the update rule, not the trigger, was the bottleneck | **One** follow-up: re-run step 1 once with weighted full retrain under placeholder and generous labels. Use a preregistered dose-matched weight: the smallest passing arm's effective mass ÷ the Selfmite labels released before batch 89 |
| R5′ (same session) ≈ R3; R5 does not | **S (session lift):** a recording confound, not behaviour | Report it as an H3 confound. No weighted-retraining claim. Move to E3-min |
| R5 (different day) ≈ R3 | **G (generic mass / leaf flip):** weighting acts as a score shift | Report it as such, with the Benign2017 and known-family FPR trade-off |
| R3 null; R4a ≥5 in both phases; or same-day > other-day in Part B | **K (capture-specific):** repair needs many captures per new family | Stop update-rule work. This supports H3 (diversity). Next: E3-min |
| All RF arms null; only R4c gains; CL fails | **A (flow-level ambiguity)** for these 57 features: no flow-level update or selection can repair Selfmite, and alarm vs schedule is moot at flow level | The strongest negative conclusion. Next: E3-min, then revised E1 (unit change) |
| RF arms null; CL passes | **L (learner limit)** | **One** conditional arm, R6: HistGB/LightGBM full retrain on training + A at w=4.1, tested on B. Never a selector |
| R4a gains only after the reboot | A boot-burst artifact | Report it as a recording confound |
| Part B headroom < 3 points | Feiwo cannot test repair | Report Part B as non-informative. Mechanism claims rest on Selfmite with the n = 1 caveat |
| Parts A and B disagree, or A → B ≠ B → A, or 2–5 points within twice the seed range | **Inconclusive** (preregistered) | Report it. No rescue arms, no tuning |
| Part C lowers H2 Benign2017 FPR by ≥3 points at matched known-family recall | An update rule can repair the shift the detector does see | One weighted re-run of step 2 (alarm vs schedule). This is the only route that could change the alarm conclusion |
| Part C null | No update rule repairs the benign shift either | The alarm-vs-schedule conclusion stands robustly |

## 6. Temporal modelling and Markov chains

1. **Is there information beyond aggregation? Low prior.**
   - The "sequence" is the start order of concurrent sockets. An estimated 54–72% of flows share their timestamp second [C], and timestamps resolve only to whole seconds.
   - CSV tie order is extractor emission order.
   - The clearest causal structure, a DNS lookup followed by its connection, lies mostly within one second.
   - The dominant time structure, the reboot and boot burst, is a recording-protocol artifact.
   - What could remain:
     - a within-window trend ("when", not "order");
     - per-destination periodicity, such as ad-refresh timers [H]. Interleaving hides it from any global-stream model, and it would need destination metadata, which is outside the current feature scope.
2. **Enough data and ordering?**
   - With the frozen forest: 48 known-family adware and 785 benign captures with complete pre-reboot windows [C]. Cross-fitting would give about 80 adware.
   - Order is reliable at minute scale only after the v2 clock fix [V-branch]. Sub-second order is never reliable.
   - Data size is not the main obstacle (an HMM over bin histograms has about 20 parameters per class); the absence of a recoverable order is.
3. **Can a shuffle test settle it?** Yes, as a gate, folded into revised E1 at near-zero cost:
   - Use the same captures, window and frozen-forest P.
   - Sort by clock-fixed second, and randomize same-second ties over 20 seeded draws.
   - **Primary statistic:** per-capture lag-1 autocorrelation of P minus its within-capture permutation mean (an effect size, not a z-score).
   - Compare three shuffles:
     - global permutation over fixed timestamps;
     - permutation within 60-s blocks;
     - permutation of block order.
   - Include log flow count as a covariate.
   - Run a benign-vs-benign campaign control.
4. **Evidence that would justify an HMM:** all of the following must hold.
   - (i) Order-effect AUC lower bound > 0.5 and point estimate ≥ 0.60.
   - (ii) Out-of-fold incremental AUC ≥ 0.03 (CI > 0) over bag + mean P + flow count.
   - (iii) The gain survives the block-order shuffle, with the same sign in ≥7 of 9 families.
   - (iv) The benign-vs-benign order effect is smaller.
   - (v) Evidence that an observed-state Markov chain is insufficient: a class-discriminative second-order dependence, overdispersed run lengths, or regime switches in 10–30 s bin histograms.
5. **Simpler models first, in this order:**
   1. per-time-bin histograms;
   2. a first-order Markov chain on 3 discretized states (transition lift);
   3. bigrams;
   4. then a class-conditional HMM over bin histograms (2–3 states). It must beat the Markov features by ≥0.03 AUC on the same folds.

**Default: no HMM this project.** The test is to be reported as future work unless the gate passes.

## 7. Research direction (answers to Phase 4)

- **Explain why retraining failed? Yes, as the central deliverable** (E2). It is the project's own result, it connects to drift, retraining and the teammate's cost work, and every outcome is reportable.
- **Change the unit to captures? Not as the drift unit this semester.** That flow "recall" mismatches the capture labels is verified. That aggregation adds behaviour is untested, and a positive result cannot be separated from the recording period. Run revised E1 later, as a screen only.
- **Demonstrate dataset and evaluation limits? Yes, as measured, bounded statements** (E3-min plus existing evidence):
  - effective n is about 26–83 adware units in 9–10 confounded family/source/day clusters;
  - Selfmite is one recording stream;
  - benign sets differ by campaign or app version;
  - the family-novelty penalty is real but small (about −0.05 dF1);
  - the paper's numbers are not comparable.

  Do not claim the dataset is fundamentally insufficient.
- **Dynamic model selection? No.** It cannot be evaluated here: one unseen session, reused replay, and no evidence that models make different errors. The retraining it would save costs about 22 s. **Reopen only if all three hold:**
  - a static matched-budget panel on development family holdouts (≥3 families, not the Selfmite replay) finds a pair that rescues ≥15% of misses at realized FPR within 1 point;
  - expert rankings reverse, with a split-half-corrected oracle gain ≥3 points;
  - a label regime exists where regime length ≫ label delay + identification time.

  Even then, at most a one-day offline simulation over logged scores, compared against a threshold controller and a static ensemble.
- **Temporal modelling? Unlikely to help; not justified now** (§6).

## 8. Stopping criteria

- **E2 / update rules.** Run Stage 0, then Part A, Part B (calendar-gated only) and Part C once, from the preregistration.
  - Allowed follow-ups, at most:
    - R6 (only if outcome L);
    - one weighted step-1 re-run (only if outcome D);
    - one weighted step-2 re-run (only if Part C passes).
  - No weight search, no arms or seeds added after results, no third family. Inconclusive stays inconclusive.
- **E3-min.** Run once and produce one table. Never extend it to LOFO or the campaign rung. Never use it for selection. Never claim it explains the paper.
- **E1.** Only in revised form, only after E2 and E3-min.
  - **Futility or inconclusive:** close the capture-level track for this semester. Do not tune T or the aggregators.
  - **Go:** permits exactly one cross-fitted, family-held-out capture classifier. A capture-level drift study is future work.
  - If mean P falls clearly with recording day within Benign2017, stop and report it as an H3 confound.
- **Temporal/HMM.** Only the shuffle test inside E1. An HMM only if all five gate conditions hold; otherwise stop.
- **Dynamic selection.** Stopped now. Reopen only under the three conditions in §7.
- **Overall.** After E2, and E3-min if run, write up. No new research thread is opened without a documented reason tied to an E2 outcome.

## 9. Risks to validity (state these in the final report)

- **Selfmite is n = 1 device stream.**
  - Family behaviour and session fingerprint cannot be separated. R5′ controls for day and network, not device.
  - Nothing can confirm a Selfmite result: the final-test Selfmite captures come from the same stream.
- **Everything is exploratory.** Replay, detector calibration and the Feiwo pool have all been examined. Write "consistent with", never "confirmed".
- **Dilution and leaf flipping partly coincide in a fully grown RF.** Matched FPR, R5 and R5′ reduce this but do not remove it. The noise band rests on 3 seeds.
- **"Ambiguity" is conditional** on the 57 features and the learners tried.
- **Selfmite is a weak testbed.** Its unseen-family penalty is about 0 dF1 [V `drift_detection/README_drift.md`] and its headroom is 5–7 points.
- **Feiwo is not a clean unseen case.** It shares the fortinet source tag and recording days with Gooligan, it has 3 day clusters, and futility is hard to reach, so inconclusive is likely.
- **Part C is underpowered.** The halves come from one campaign and about 53 packages.
- **Execution dependencies:**
  - exact reproduction in Stage 0;
  - a cache layer whose test result was never recorded;
  - the v1 dataset hash matching `splits/app_groups_v3.json`;
  - the teammate's machine (7 GB RAM).
  - LightGBM availability and `sample_weight` behaviour at w=20 inside a bootstrapped RF are [U].
- **The gap to the paper stays unexplained.** It is outside E2's scope.

## 10. Revised research question for the final CSE542 report

> **Why did neither scheduled nor drift-triggered full retraining improve detection of an unseen adware family (Selfmite) or reduce false positives under a benign recording shift on CICAndMal2017? Is the limit the update rule (label dilution), the dataset's recording structure (capture- or session-specific signal, one session per unseen family), or information that flow-level features cannot carry? What does this imply for when drift-triggered retraining can pay off?**

**Scope statement:**

- Results are exploratory, from one unseen-family session, one replicated family and one benign shift, on reused replay data.
- Published CICAndMal2017 figures are not comparable: different task, split, features and metric.
- Capture-level detection, adaptive model selection and temporal models are discussed as future work, with the measured reasons they could not be evaluated here.

This keeps the original drift and retraining framing, and narrows the broader "classifier choice vs context vs diversity" question to the parts the evidence can actually address.
