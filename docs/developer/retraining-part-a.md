# E2 Part A: Selfmite retraining ladder (preregistration)

**Status: preregistration approved 2026-11-21, with the adjustments below.** Execution is local on macOS ARM64.

Once approved, commit these three files together, in the same commit, without changing them:

- this guide;
- `configs/retraining_part_a.yaml`;
- `splits/e2_part_a_populations.json`.

`experiments.retraining_part_a run` refuses to start unless the config and populations files are committed and unchanged, the populations hash matches the config, and the populations rebuilt from the data equal the file.

Design source: [final research assessment](../plans/research-assessment-final.md), Sections 5.2–5.7 (Part A only). Baseline: [Stage 0](retraining-stage0.md). On the original replay, full retraining moved Selfmite recall by +0.4 points at 0.20 and by about +1.3 points at matched FPR. Everything here is **exploratory**: v3 replay has been examined many times, and Selfmite is one recording session.

## Question and explanations

Why did unweighted full retraining barely improve Selfmite? The candidate explanations ([H], not exclusive) are:

| Code | Explanation |
| --- | --- |
| D | dilution of the few new labels |
| S | session or environment fingerprints shared by same-morning captures |
| G | a generic effect of heavy adware weight (leaf flipping) |
| K | capture-specific signal |
| A | flow-level ambiguity of the 57 features |
| L | a limit of the unregularized RF |

## Populations (prelisted in `splits/e2_part_a_populations.json`)

`prepare` built these from the data and the clock-fixed v2 per-capture metadata (read-only from `origin/data-cleaning-v2`), without fitting anything:

- Dataset SHA-256 `a104b8b5…3e72c` (v1); app groups v3.
- Populations file SHA-256 `0fbab43d…a3d824`; config settings digest `f4aa46f2…6d1e`.

| Population | Definition | Size |
| --- | --- | --- |
| Base training | v3 training (579 captures) | 485,936 rows |
| A | replay Selfmite `b3a694ab…` | 3,450 flows |
| B | replay Selfmite `c124947a…` | 3,675 flows |
| R5 control | Kemoge `6a66635b…` (13 Jun, replay), weight 17.894 | 3,856 flows |
| R5′ control | Shuanet `5e548fab…` (14 Jun 01:10, replay), weight 17.679 | 3,903 flows |
| Mass reference | A × 20 | 69,000 effective rows |
| H1 (kept for Part C) | half of the replay Benign2017 packages (seeded shuffle, seed 20261123) | 53 packages, 56 captures, 34,181 flows |
| N0 reserve | 5 replay benign captures outside H1: 2 Benign2015, 2 Benign2016, 1 Benign2017 (seed 20261122, attempt 2 of the 2,300–3,500 flow range) | 2,457 flows |
| E_b (benign evaluation, all arms) | replay benign minus N0 minus H1 | 239 captures, 191,211 flows (Benign2015 57,032; Benign2016 84,262; Benign2017 49,917) |
| Known-family side effects | replay known-family adware minus the two controls | 16 captures, 75,908 flows |
| CL benign sample | 50,000 v3 training benign flows (seed 42) | 50,000 |

**Within-capture blocks (R4a).** The cycle is train / guard / test / guard with 2-minute blocks, restarted at each phase start.

- **Phases:** pre-reboot runs from the capture's first v1 flow; post-reboot runs from the reboot.
- **Reboot clock time:** v2 `first_time` + `reboot_minute`. For A that is 02:59:53 + 25.95 min; for B, 04:03:51 + 26.03 min.
- **Train flows:** a train flow's extent [start, start + duration] must stay at least 120 s from every test block, on both sides. This rule also covers phase boundaries.
- **Test flows** start in a test block. The first 2 minutes after the reboot are never tested.
- **Checks:** neither capture is clock-reordered (v2 `timestamps_reordered = 0`), and the longest flow (119.98 s) is under the guard.

| Capture | Pre-reboot train / test | Post-reboot train / test |
| --- | --- | --- |
| A | 349 / 236 | 632 / 441 |
| B | 320 / 486 | 458 / 357 |

**R4c** is a random half of each capture's flows, drawn with `default_rng([42, 4, ord(label)])`.

## Arms (39; 30 full RF refits)

**RF arms:**

- Full-data refits with the frozen forest's hyperparameters (100 trees, scikit-learn defaults) and the seed shown.
- Added rows carry `sample_weight`; training rows weigh 1.
- Every arm scores **every replay flow**; scores are saved as float64.

**CL arms** are separate Selfmite-vs-benign learners trained on the CL benign sample plus the positives shown.

| Family | Training additions | Test set (positives) | Seeds |
| --- | --- | --- | --- |
| R0 | none: the saved frozen forest | all reference test sets | none |
| R0r | none: refit | all reference test sets | 42, 7, 1 |
| N0 | N0 reserve, w = 1 | all reference test sets | 42, 7, 1 |
| R3 A→B (and B→A) | all of A (B), w = 20 | all of B (A) | 42, 7, 1 |
| R3 A→B (and B→A), low dose | all of A (B), w = 4.1 | all of B (A) | 42 |
| R5 | Kemoge control, w = 17.894 | A and B | 42, 7, 1 |
| R5′ | Shuanet control, w = 17.679 | A and B | 42, 7, 1 |
| R4a A (and B) | the capture's R4a train flows (both phases), w = 20 | the same capture's R4a test flows, per phase | 42, 7, 1 |
| R4b A (and B) | pre-reboot R4a train flows only, w = 20 | pre-reboot test flows | 42 |
| R4c A (and B), leaky ceiling | random half of the capture, w = 20 | the other half (includes adjacency leakage) | 42 |
| CL hgb / rf_msl5, within | R4a train flows of A (B) vs the CL benign sample | R4a test flows of A (B) | 42 |
| CL hgb / rf_msl5, cross | all of A (B) vs the CL benign sample | all of B (A) | 42 |

- **Reference test sets:** for each capture, the whole capture, its R4a test flows (pre, post, both) and its R4c test half.
- **CL learners:**
  - `hgb` is `HistGradientBoostingClassifier(class_weight='balanced', random_state=42)` (required);
  - `rf_msl5` is `RandomForestClassifier(100, min_samples_leaf=5, class_weight='balanced')`.

## Training environment and comparator (adjustment of 2026-11-21)

**Fits are deterministic per platform but differ across platforms.** Stage 0 found this with pinned libraries: fresh fits on macOS ARM64 and Linux x86_64 shared 0 of 100 trees, while predictions from a saved forest were identical. A difference between a Mac-trained arm and the Linux-trained forest would therefore mix the experimental change with the platform. So:

- **Primary comparator:** every arm is compared with its **seed-matched baseline refit R0r_s**. That is the training data only, with the same hyperparameters and the same seed, **fitted on the same machine in the same run**.
  - Single-seed arms (R3 at w = 4.1, R4b, R4c, CL) use R0r_s42.
  - The R0r family is compared with R0r_s42, which shows the seed spread.
- **Historical reference:** the saved Linux-trained frozen forest (R0) is scored and reported as `Δ vs Linux R0 (historical)`. It is never used for a decision, and the R0 row (R0 against the Mac R0r_s42) shows the cross-platform difference descriptively.
- **No mixed platforms:** Linux Stage 0 results are preserved unchanged and are not mixed with Mac fits.

## Read-off and metrics

**Negatives** are E_b for every arm and test set.

**FPR\*** is the first-seed Mac baseline's (R0r_s42) realized FPR on E_b at `P > 0.20`. Each model's recall is read off its ROC at FPR\*, linearly interpolated (`experiments.retraining_stage0.operating_point`). R0r_s42's read-off equals its fixed-threshold recall.

**Per arm and test set:**

- recall at FPR\*, and Δ = arm − seed-matched baseline;
- Δ on flows **without** an exact 57-feature twin among the arm's added rows;
- Δ at FPR 0.10;
- standardized partial AUC, FPR ≤ 0.10 (McClish, scikit-learn `max_fpr`), and AUC;
- Benign2017 FPR (E_b ∩ Benign2017) at the arm's FPR\* point, against the seed-matched baseline's;
- known-family recall (16 captures) at the arm's FPR\* point, against the baseline's;
- Δ against the historical Linux R0 (descriptive).

**Multi-seed arms** report the mean over seeds, plus each seed.

**Noise band:** for each test set, the range (max − min) of six null differences, all fitted on the same machine:

- R0r_s − R0r_s42 for the three seeds, which includes 0;
- N0_s − R0r_s for the three seeds.

Stage 0 found about 1.6 points between equally valid refits on known families. **N0 is a benign perturbation (null) control:** it adds about 2.4k benign flows at w = 1. It is not mass-matched to any malware addition and is never read as a malware control.

**Unit of evidence.** Selfmite is one session, so there are **no flow-level confidence intervals or tests**. Evidence comes from:

- replication across the two captures (directions) and the two reboot phases;
- the seed noise band;
- the pre-specified effect size.

## Decision rules (preregistered)

**Effect on a test set.** All four conditions must hold, on seed means:

1. Δ ≥ 5 points.
2. Non-twin Δ ≥ 5 points.
3. Δ > 2 × the noise band of that test set.
4. Benign2017 FPR rises ≤ 2 points.

**Arm effects:**

| Arm | Effect requires |
| --- | --- |
| R3 (w = 20) | an effect on both A→B and B→A |
| R5, R5′ | an effect on both test captures |
| R4a | an effect in both reboot phases, in both captures |

**Null and comparable:**

- An arm is **null** if all of its primary Δ values are below 3 points.
- A control's gain **matches** R3's if it is at least half of R3's mean gain.

**CL (learnability ceiling), on the within-capture R4a test flows:**

- A learner **passes** if its pAUC ≥ the Mac baseline R0r_s42's + 0.10 on both captures.
- A learner **fails** if its pAUC < R0r_s42's + 0.03 on both captures.
- CL overall **passes** if any learner passes, and **fails** if every learner fails. Otherwise it is inconclusive.

**Outcomes: a partition** (`experiments.retraining_part_a.classify`; corrected 2026-11-21). The draft let S fire through R5′ without any R3 effect. S could then co-occur with K, and its comparison with "half of R3's gain" was meaningless when R3's gain is about 0. The rules now give exactly one label:

1. **R3 has an effect:**
   - **G** (generic mass / leaf flip) if R5's gain ≥ half of R3's;
   - else **S** (session/environment lift) if R5′'s gain ≥ half of R3's;
   - else **D** (dilution).
2. **R3 is neither an effect nor null:** inconclusive.
3. **R3 is null:**
   - **K** (capture-specific) if R4a has an effect;
   - else, if R5, R5′ or R4a is not null: inconclusive;
   - else (all RF arms null): **A** (flow-level ambiguity) if CL fails, **L** if CL passes, inconclusive if CL is inconclusive.

**L is exploratory evidence** that another learner separates these flows on the same features and split. It is not proof that random forests are incapable.

**Flags** qualify a verdict without changing it:

- boot-burst artifact: R4a Δ ≥ 5 after the reboot but < 5 before, in both captures;
- "only the leaky R4c split gains", with A;
- "R5′ has an effect although R3 does not". The test `test_outcome_rules_never_conflict` checks the partition exhaustively.

**Descriptive only** (no decision weight): R3 at w = 4.1, which pairs with R4a as the mass-matched contrast for K; R4b; R4c beyond the A note; the cross-capture CL arms; per-phase views.

**Not part of Part A:**

- Part B (Feiwo) and Part C (Benign2017 weighting).
- The conditional follow-ups R6, weighted step-1 and weighted step-2. They are allowed only after a D outcome, an L outcome or a Part C pass ([final assessment, Section 8](../plans/research-assessment-final.md#8-stopping-criteria)).
- No weight search, and no new arms or seeds after results.

## Clarifications of the final assessment, for approval

The final assessment left these operational details open. They are fixed here before any fit.

1. **E_b excludes H1** although Part C is not run, so that later Parts share one ROC basis (Section 5.2).
2. **N0 reserve:** 5 captures stratified 2/2/1 by benign set, totalling 2,300–3,500 flows. The flow count (about 2.4k) is not mass-matched; it is the plan's w = 1 null addition.
3. **Mass matching:** R5 and R5′ are mass-matched to A at w = 20 (69,000 effective rows) for both test captures.
   - This is exact for A→B.
   - For B→A, R3 adds B × 20 = 73,500 effective rows, so the controls are 6.1% lighter.
   - This was kept as approved: the alternative adds arms, and a 6% mass difference is small next to the 4.1-vs-20 dose contrast.
4. **CL test negatives** are all of E_b, not a separate replay-benign sample. E_b is disjoint from the CL benign sample, which comes from training.
5. **CL learners and pAUC:**
   - CL overall passes if **any** learner passes on both captures; the cross-capture CL arms are descriptive.
   - pAUC is McClish-standardized, where 0.5 is chance at FPR ≤ 0.1.
6. **Definitions:**
   - "Null" means every primary Δ < 3 points.
   - "Matches R3" means a gain ≥ half of R3's.
   - R4a requires both phases **in both captures**.
   - The noise band pools R0r and N0 (six values).
7. **Twins:** exact 57-feature twins only. The near-twin measure, which the plan marked descriptive, is not computed.
8. **The seed-42 Mac refit (R0r_s42) is not assumed equal to the saved Linux forest.** The run records whether it is; on macOS it is expected not to be.

## Environment and run

**Run every arm in one run on one machine.** The approved environment is the user's Mac: macOS ARM64, 8 cores, 16 GB.

- Libraries: Python 3.12, numpy 1.26.4, scikit-learn 1.7.2, scipy 1.15.2, pandas 2.3.3, pyarrow 23.0.1, joblib 1.5.2. These are the Stage 0 versions; only Python differs.
- **Benchmark (2026-11-21), the heaviest arm (training + A × 20):** 66 s to fit on 8 cores, 2.6 s to score 318,641 replay flows, peak memory about 2.8 GB. Expected total: about 35–40 min.
- The snapshot records libraries, platform, CPU count, seeds, configs, the dataset, model and populations hashes, and the Git commit.
- `run` and `check` need the v2 metadata branch: `git fetch origin data-cleaning-v2`.

```sh
python3 -m experiments.retraining_part_a check                     # lock, data and populations; fits nothing
python3 -m experiments.retraining_part_a run --output results/e2_part_a_<date>
python3 -m experiments.retraining_part_a report results/e2_part_a_<date>   # recompute readouts from saved files
python3 -m unittest tests.test_retraining_part_a                    # synthetic tests
```

**Outputs** (atomic snapshot):

- `predictions.npz`: P(adware) per arm for every replay flow;
- `masks.npz`: every population, test and twin mask;
- `arms.json`: additions, weights, seeds, fit seconds, nodes;
- `populations.json` and `config.yaml`;
- `summary.json` and `report.md`;
- `snapshot.json`.

**Population IDs:** `prepare` involves no fitting, only seeded NumPy selection. `run` re-derives the populations and refuses any difference.

**E1:** exploratory. Replay scores of every flow are saved.
