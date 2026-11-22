# E2 Part C: Benign2017 adaptation (preregistration addendum)

**Status: preregistration.** Commit this addendum together with `configs/retraining_part_c.yaml`, `experiments/retraining_part_c.py` and `tests/test_retraining_part_c.py` **before any Part C fit**. `experiments.retraining_part_c run` refuses to start unless the config, this addendum, the Part A config and the Part A populations file are committed and unchanged.

The locked [Part A preregistration](retraining-part-a.md) is not changed. Part C reuses its populations, environment and comparator rules.

Design source: [final research assessment](../plans/research-assessment-final.md), Section 5.3 (Part C) and 5.9. Everything is **exploratory**: replay has been examined before, and the two Benign2017 halves come from one recording campaign.

## Question

Does training on labeled Benign2017 traffic reduce benign false positives on **held-out Benign2017 packages**, without losing known-family recall? The question is asked separately for a real improvement, a threshold trade-off, an abundant-labels-only result, and a result achievable under the replay's label budget.

This is the gate's FPR route ([validation gate](validation-gate.md)). We do **not** assume the answer: earlier full retraining barely moved benign-shift false positives (Stage 0: −0.5 to −0.7 points).

## Populations (from the locked Part A file, `splits/e2_part_a_populations.json`, SHA-256 `0fbab43d…`)

| Population | Definition | Size |
| --- | --- | --- |
| **H1** (training additions) | Replay Benign2017 captures of the 53 packages in Part A's seeded half | 56 captures, 34,181 flows |
| **H2** (primary evaluation) | E_b ∩ Benign2017: the other Benign2017 packages, minus the N0 reserve capture | 49,917 flows |
| Other benign (regression check) | E_b ∩ {Benign2015, Benign2016} | 141,294 flows |
| Known-family adware (matching) | Part A's 16 known-family replay captures | 75,908 flows |
| Selfmite (regression check) | Both replay Selfmite captures | 7,125 flows |

- H1 and H2 are **package-disjoint**, and H2 is never used for training.
- Base training is v3 training (579 captures).
- The final test is never read.

## Arms (one seed, 42; full-data RF refits with the frozen forest's hyperparameters; `sample_weight` on additions)

| Arm | Training additions | Purpose |
| --- | --- | --- |
| R0r_s42 | none (refit) | **Comparator.** It must equal Part A's R0r_s42 bit for bit, or the run stops. |
| **C_w1** | all H1, w = 1 | Primary: abundant labels |
| **C_w5** | all H1, w = 5 | Primary: abundant labels, weighted |
| Cb_placeholder | 806 H1 flows, w = 1 | Realistic budget: the Benign2017 labels released by step 1's last update that reaches the shift phase (placeholder labels) |
| Cb_generous | 4,697 H1 flows, w = 1 | Realistic budget: the same under generous labels |
| R0 | none (saved Linux forest) | Historical reference only |

**Budget samples.** They are nested: the 806 flows are the first 806 of the 4,697, from one permutation of H1 (seed 20261124). They are drawn from H1 only, so H2 stays independent. In the replay itself, the same number of labels would be spread over both halves.

## Read-off and primary metric

- **Target recall** is the baseline's known-family recall at the decision threshold 0.20.
- **Primary metric:** each model's **H2 FPR at the threshold where its known-family recall equals the target**, linearly interpolated on the ROC. Where several thresholds give exactly the target, the lowest-FPR one is used. This compares models at the same malware recall, so a pure threshold shift cannot pass.
- **Δ = arm − baseline**, in percentage points.
- **The read-off uses evaluation labels:** it is a diagnostic, not a deployable cutoff.
- **Also reported:**
  - at 0.20: H2 FPR, known recall, other-benign FPR, Selfmite recall;
  - AUC of known-family adware against H2 benign.

## Decision rules (preregistered)

**An arm is an improvement** if all of these hold:

1. Δ H2 FPR ≤ **−3 points** at matched known-family recall.
2. |Δ| > **2 ×** the null noise range.
3. The **one-sided 90% package bootstrap** upper bound of Δ (2,000 resamples of H2 packages) is **< 0**.
4. Other-benign FPR rises by **at most 1 point** at the matched point.
5. Selfmite recall falls by **at most 2 points** at the matched point.

**Noise range.** For the same metric, the range of six null differences on this machine: 0 (the baseline itself), R0r_s7 and R0r_s1 against R0r_s42, and N0_s42, N0_s7 and N0_s1 against their seed-matched R0r. These are the Part A null arms, loaded from `results/e2_part_a_20261121_mac/predictions.npz` (SHA-256 `74bacf67…`, checked).

**Labels.** Each arm gets exactly one label:

| Label | Condition |
| --- | --- |
| improvement | all five conditions hold |
| regression | condition 4 or 5 fails |
| threshold trade-off | not the above, and H2 FPR at 0.20 falls ≥ 3 points (the reduction comes with a recall change, not better ranking) |
| null | otherwise |

**Verdict:**

| Outcome | Reading |
| --- | --- |
| **Pass**, and a budget arm also improves | "potentially achievable under a realistic label budget" |
| **Pass**, and no budget arm improves | "improvement only with abundant labels" |
| No pass | No primary arm improves. A budget arm improving alone is treated as inconsistent and inconclusive. |

**Pass** means C_w1 or C_w5 is an improvement. With two primary arms there is some multiplicity; both are reported.

**What a pass permits.** It permits exactly one follow-up ([final assessment, Section 8](../plans/research-assessment-final.md#8-stopping-criteria)): one weighted re-run of step 2. Otherwise the alarm-vs-schedule conclusion stands.

## Controls and limitations

- **One seed per arm**, as planned. Refit noise is bounded with the Part A null arms, not with Part C seeds.
- **One campaign.** H1 and H2 come from one campaign and one benign set (about 50 packages each), so a pass says nothing about other benign shifts.
- **Abundant labels.** The w = 1 and w = 5 arms add about 34k Benign2017 flows, far more than any replay label budget. A pass there alone is an upper bound.
- **Replay labels would come from both halves.** Replay labels would come from all Benign2017 packages, including the ones being evaluated. The budget arms draw from H1 only, so the evaluation stays independent. That makes them a conservative proxy for the replay.
- **Same platform throughout.** All Part C fits run on the Mac, like Part A. The comparator is the same-machine baseline refit, and the Linux forest R0 is a historical reference only.

## Run

```sh
python3 -m experiments.retraining_part_c check
python3 -m experiments.retraining_part_c run --output results/e2_part_c_<date>_mac
python3 -m experiments.retraining_part_c report results/e2_part_c_<date>_mac
python3 -m unittest tests.test_retraining_part_c
```

**Cost:** 5 RF refits at about 65–75 s each on the Mac, plus scoring, about 7 min.

**Outputs:** `predictions.npz` (every arm, every replay flow), `masks.npz` (evaluation masks, package identities, each arm's added rows), `arms.json`, `config.yaml`, `summary.json`, `report.md`, `snapshot.json`.
