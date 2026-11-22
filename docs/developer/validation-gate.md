# Validation gate

`pipeline/validation_gate.py` implements the smallest practical form of the project's core idea ([roadmap](../project-roadmap.md)): **a retrained candidate replaces the deployed model only if it is better on independent labeled validation data.** Otherwise the deployed model stays.

```text
update opportunity (schedule or drift alarm) -> candidate retraining -> validation -> accept / reject
                                             -> deploy the candidate, or keep the current model
```

**Status: experimental and opt-in.** It is implemented as an offline update strategy, tested on synthetic data, and smoke-tested on real data. No existing experiment or script uses it unless it is constructed explicitly. It is not a demonstrated improvement.

- It is **not** integrated into `pipeline.orchestrator`, whose decision engine is still a mock.
- It has **not** been evaluated against frozen or unconditional retraining.
- The acceptance criteria are placeholders until Part C gives evidence.

## Components

| Piece | What it does |
| --- | --- |
| `validation_packages(identity, fraction, salt)` | Deterministic, **package-level** split by SHA-256 of salt + package. A package is entirely validation or entirely not, and its side does not depend on which other packages are present. |
| `evaluation_mask(...)` | The complement: the packages a gated-retraining comparison may use for its final metrics. |
| `evaluate(candidate_scores, deployed_scores, y, groups, threshold, criteria)` | The decision. Pure: it receives scores for the same validation flows and never trains. |
| `GatedRetrain` | An update strategy for `pipeline.update_strategies.run_strategy`, following full retraining behind the gate. |

## Decision criteria (`GateCriteria`; defaults are placeholders)

Both models are judged on the **same validation flows at the deployed decision threshold** (0.20 in the experiments). The checks run in order:

1. **Invalid → reject.** Mismatched lengths, scores that are not probabilities in [0, 1], or labels other than 0/1.
2. **Insufficient evidence → reject.** Fewer than 200 adware or 1,000 benign validation flows, or fewer than 3 adware or 10 benign packages. Flows of one package are not independent, so packages are counted.
3. **Accept routes.** A candidate qualifies by either route (Δ = candidate − deployed):
   - **recall route:** Δrecall ≥ +2 points and Δbenign FPR ≤ +0.5 points;
   - **FPR route:** Δbenign FPR ≤ −2 points and Δrecall ≥ −0.5 points.
4. **No route.** If neither route holds: **regression** when recall falls by more than 0.5 points or FPR rises by more than 0.5 points; otherwise **negligible improvement**. Both reject.
5. **Package bootstrap** (confidence 0.90, 1,000 resamples of packages; `confidence=None` disables it). For the route taken, the improvement's lower bound must exclude 0, and the other metric's bound must stay within its tolerance. Otherwise: **insufficient evidence** (reject).
6. **Otherwise accept.**

Every decision is returned as a JSON-ready dict. It contains the reason, counts, both models' recall and FPR, the differences, the bootstrap bounds and the criteria. `GatedRetrain` puts it in the update log (`'gate'`), so each run's `summary.json` records every acceptance and rejection.

## How `GatedRetrain` keeps validation independent

At an update opportunity, `run_strategy` passes only **released** labels (batch t's labels arrive after batch t + delay), so no future labels are used. A gated strategy also receives each label's package (`needs_groups`; other strategies are unchanged). Then:

1. **Split.** Released labels of validation packages are held out, and **never used to train a candidate**; a test checks this. The candidate is fitted on the original training data plus the released labels of the other packages, using the base forest's hyperparameters.
2. **Score.** Both the candidate and the deployed model score the held-out validation labels.
3. **Decide.** Only if `evaluate` accepts does the candidate become the deployed model. Otherwise the deployed object is untouched, and every batch is scored exactly as before (tested: identical predictions to `keep`).
4. **Separate roles.** Inference always uses the deployed model; the candidate is only scored on validation rows.
5. **Detector link.** A rejected update reports `changed: False`, so under the alarm policy it neither restarts the cooldown nor triggers detector recalibration.

The candidate fit is not cached, unlike `full_retrain`, because it uses a different training set.

## Use

```python
from pipeline.update_strategies import BaseForest, run_strategy
from pipeline.validation_gate import GateCriteria, GatedRetrain, evaluation_mask

gated = GatedRetrain(BaseForest('results/app_disjoint.joblib'), GateCriteria(), validation_fraction=0.3)
rows, log, timing = run_strategy(gated, plan, replay, train.X, train.y, threshold=0.20, interval=20)
decisions = [u['gate'] for u in log if 'gate' in u]
keep_for_metrics = evaluation_mask(replay.identity, 0.3)   # final metrics only on non-validation packages
```

Tests: `python3 -m unittest tests.test_validation_gate`.

## Smoke test on real data (2026-11-21; plumbing only, not an experiment)

**Setup:** the real frozen forest, v3 training and replay, a 20-batch plan (10 normal, 10 Selfmite), 200 labels per batch, delay 2, one update opportunity after batch 9.

**Result:**

- The candidate fit took 74 s; the whole run took 85 s, with peak memory 2.8 GB on macOS ARM64.
- The gate **rejected for insufficient evidence**. After 1,600 released labels, the validation share held 400 benign flows but only **19 adware flows from 1 package**.
- The deployed model stayed the base forest, and the decision was logged.

## Limitations of the current data

- **Few adware packages.** The replay has only 20 adware captures. With a 30% package split, **4 fall in validation: both Selfmite captures, one Youmi and one Gooligan.** Consequences:
  - For Selfmite, the gate can validate on Selfmite, but no candidate can train on Selfmite labels. With 2 Selfmite captures, package-disjoint training and validation cannot both contain the family.
  - Recall evidence is thin: the smoke test above. Recall-route acceptances will be rare under the default evidence minimums.
- **The benign side is better covered.** 31 Benign2017 packages fall in validation, so the **FPR route** is testable. That is the Part C scenario.
- **Split choice belongs in a preregistration.** The split fraction and salt are fixed defaults. A comparison experiment should preregister them before results, possibly stratified by family. Re-salting after seeing outcomes would be selection.
- **Final evaluation must exclude validation packages.** Validation flows are past flows, but later batches contain the same packages. Final metrics of any frozen vs unconditional vs gated comparison must use `evaluation_mask`.
- **Thresholds stay fixed.** The gate compares models at the deployed threshold, not at matched FPR. A candidate whose scores are merely shifted is judged by the two rates it would actually produce. A matched-FPR read-off is a possible refinement.
- **No final test.** The reserved final test is never involved.

## Feasibility under the replay's label budgets (2026-11-21)

**Method.** The validation evidence the gate would have had at every update opportunity of the two recorded step-1 plans: released labels of the 30% validation packages, counted by class, package and phase. This is computed from `replay_plan.npz` and package identities, with no model involved.

| Plan | Opportunities | Evidence minimums met | Adware packages in validation | Selfmite labels used to train a candidate | Benign2017 validation labels (packages) at the last update |
| --- | --- | --- | --- | --- | --- |
| Placeholder (50 labels/batch, delay 10, every 20) | 6 | 2 (after batches 99 and 119) | 2 until Selfmite arrives, then 4 | 0 (of 294 released) | 452 (23) |
| Generous (200 labels/batch, delay 2, every 5) | 25 | 13 (from batch 64) | 2 until Selfmite arrives, then 4 | 0 (of 1,137 released) | 2,959 (28) |

**Findings:**

1. **Two kinds of rejection must be told apart.** Every rejection records its reason.
   - "insufficient evidence" means the gate could not judge.
   - "regression" and "negligible improvement" mean the candidate was judged and found wanting.

   A comparison must report them separately. On this replay most early rejections would be "insufficient evidence", and that is not evidence that retraining is harmful.
2. **Recall evidence is the binding constraint, and it comes from packages, not flows.**
   - Before any Selfmite label, the validation share holds only 2 adware packages (one Youmi, one Gooligan), so the adware-package minimum cannot be met in the normal phase under either budget.
   - When the minimums are met, there are 4 adware packages, and 2 of them are the same Selfmite session.
   - Lowering the minimums would not create evidence; the package bootstrap would still be uninformative with 2–4 clusters. **The thresholds are kept.**
3. **The package split withholds a whole family.** Both Selfmite captures are validation packages, so a gated candidate never trains on Selfmite, while unconditional retraining used all of its labels.
   - With 2 captures from one session, no package-disjoint split can give Selfmite to both sides.
   - Part A found that even heavily weighted Selfmite labels barely help, so the practical cost here is small. In general, withholding validation packages costs a candidate some training data.
4. **Benign evidence is adequate for the FPR route:** 23–28 Benign2017 validation packages once their labels arrive.

**Recommendations** (not implemented; for approval):

- **Split the decision into two claims, each judged on data that can support it.**
  - **(a) Improvement:** on the recent validation packages, as now. For a benign shift that is the FPR improvement on Benign2017 validation packages.
  - **(b) Recall non-inferiority (safety):** on a **fixed, independent labeled reference set**: the v3 `detector_calibration` adware, 25 captures in 9 known families.

  The reference set is package-disjoint from training, replay and the final test, and never trains a candidate. The drift detector uses its labels only to construct calibration windows. It covers known families only, so it guards against breaking known-family detection, not unseen-family recall. This keeps the evidence thresholds, application separation and final-test isolation.
- **Make recall-route acceptance conditional on enough validation packages.** On this replay that means recall-route updates will mostly be rejected for insufficient evidence. That is the honest outcome, and it is consistent with Part A.
- **Use fair comparison arms.** Compare gated retraining with:
  - **unconditional retraining on all released labels**, the deployment-realistic baseline;
  - **unconditional retraining on the same non-validation labels the candidate saw**, which isolates the effect of gating from the cost of withholding validation labels.

  Do not refit the accepted candidate on the validation labels: the deployed model must be the one that was validated.
- **Preregister the split.** Fix the split fraction and salt (and any family stratification) for the comparison before results. Report final metrics on `evaluation_mask` packages only.
