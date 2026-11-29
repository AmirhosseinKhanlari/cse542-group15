# M4: proposed experimental settings for the retraining comparison (for team review)

**Status: proposal, 2026-11-29. Nothing here is frozen.**
- `configs/bench/preregistration.yaml` stays `status: draft`. Its `proposed` fields copy the recommendations below.
- The runner refuses `purpose: final` until the team freezes the register.
- Every M4 run so far is an **engineering** run: it checks correctness and measures cost with placeholder values.

**How these were chosen.** No proposal below is derived from M4 effectiveness outcomes (quality differences between arms on STREAM evaluation rows). The justifications use only:
- the label plan's arithmetic;
- the measurement resolution of the validation sample;
- offline data (CAL, HOLD);
- engineering costs and memory.

Where an engineering run exposed a *mechanism* (for example, B4 refitting at every alarm), the mechanism is reported. Its outcome is not used to pick a value.

**Scale matters.** The full XS STREAM (W-41) has 4,821,414 flows: about 9,640 batches of 500, roughly 700–1,850 per day. The 100K engineering workloads have about 80 batches, about 11 per day. A setting in *batches* therefore means very different times at the two scales: a delay of 10 batches is about 0.9 day at 100K but under 1% of a day at full XS. **Recommendation: express delay and cooldown as a fraction of a stream day, and convert them to batches per workload.** The workload spec records both values.

## Engineering versus final configurations

| | Engineering (`purpose: engineering`, default) | Final (`purpose: final`) |
| --- | --- | --- |
| Settings | Registry placeholders, workload placeholders | Values frozen in the pre-registration, referenced by its SHA-256 |
| Scale | ≤ 100K-row workloads (S0, S1 fold 0) | Full XS (decided by the team), S0 + S1 × 5 folds |
| Drift admission | Recorded (`enforced: false`) | Enforced for alarm-triggered arms |
| Use | Correctness, determinism, cost and memory | Effectiveness claims |
| Matrices | `configs/bench/matrices/m4-*.yaml` | Not written yet |

## Proposals

| Decision | Proposal | Justification | Alternatives / sensitivity |
| --- | --- | --- | --- |
| **Label budget** | 5% of STREAM flows (10% of label-eligible flows: `per_batch` = 25 of 500). The same plan in every arm | The analyst capacity is unknown, so the budget is a declared policy. 5% keeps the gate's validation stream non-trivial at full scale: 0.05 × 0.3 × ~690K flows/day ≈ 10K validation labels per day. At 100K the same share gives only ~85 per day, so **the gate is evidence-starved at 100K** and engineering B4 results there say little | 1% and 10% (`label_policy` family) |
| **Label delay** | 0.25 stream day, converted per workload (full XS: ~345 batches; 100K: 3 batches) | Labels from manual analysis arrive in hours rather than seconds; a quarter day is a mid-range declared value. Expressing it in days keeps the 100K and full-scale results comparable | 0.05 and 1 day |
| **Retraining cooldown** | 2 × delay; and `cooldown_after: attempt` for alarm arms | After an update at *t*, labels from batches after *t* arrive only from *t* + delay. A cooldown of 2 × delay guarantees at least `delay` batches of labels originating after the previous deployment. `attempt`: with the existing semantics (`deployed`), a gate that rejects may refit at **every** later alarm. In the S0 100K engineering run, B4 fitted 18 candidates against 4 for B4u, which confounds the B4 vs B4u cost and opportunity comparison | `deployed` (Android-compatible) as a sensitivity |
| **B2 schedule** | One opportunity per stream day boundary | Operational default; with 7 stream days, at most 6 updates | `interval_batches` equal to the cooldown |
| **B2r** | Matches B3's realized number of attempted updates, seeded uniform positions with gaps ≥ cooldown | Isolates the timing information in alarms at equal update count and equal minimum spacing | 3 seeds |
| **Gate: macro-F1 gain** | ≥ 0.01 **and** cluster-bootstrap lower bound (90%) > 0 | The point margin rejects refits that change nothing material. The bootstrap guards against noise at small validation sizes. Before freezing, compute the minimum detectable gain offline on HOLD-sel at the expected validation size (resampling HOLD-sel only, never STREAM), and raise the margin if 0.01 is below it | 0.005 and 0.02 |
| **Gate: per-class recall non-inferiority** | Loss ≤ 0.05 on every class with ≥ 30 validation flows | At 30 flows one flow is 3.3 recall points: 0.05 tolerates a one-flow difference but not two. Classes below 30 flows are reported but not judged (too coarse) | 0.02 with ≥ 100 flows at full scale |
| **Bootstrap clustering** | Origin batch | No client or package identity. Flows labelled from one replay batch share a time window, so they are resampled together. APP clusters would use label information beyond the CATEGORY task. Day blocks give only seven clusters | `none` (flow-level) as a sensitivity: shows how much clustering matters |
| **Gate evidence minimum** | 200 validation flows and 10 clusters | Below this, macro-F1 over 21 classes is dominated by empty classes | Scale with the budget |
| **Calibration-window selection** | Keep the M3 rule (one CAL day per window, without replacement) **and** enforce the HOLD-null admission rule (≤ 1.5 × α) for alarm-triggered final runs | Changing the rule after seeing the S1 failure would tune on a negative result. The rule is fixed. S1 alarm arms are then inadmissible (a reported negative), while B2, B2r and B-orc still run on S1 | Pre-register **one** alternative (per-day thresholds taking the maximum across CAL days, or the detector's existing `recenter` warm-up), evaluated on HOLD-null only |
| **Admission after an update** | Re-run the HOLD-null check after each recalibration and record it (implemented). For final runs, if a recalibrated model fails, the alarm trigger is **suspended** for the rest of the run, and later alarms are recorded but not acted on | The engineering S0 B4 run's recalibrated threshold gave 13% HOLD-null alarms against 7.5% allowed. Acting on a miscalibrated alarm makes the B3 vs B2r timing comparison meaningless | Not enforcing it; enforcing by refusing the cell |
| **Model memory budget** | `max_model_bytes` = 64 MiB per model (initial and every candidate); process cap = lowest successful cgroup cap + 25%. Measured at 100K: 288 MiB for B3 and B4 (OOM at 256), so 360 MiB. Re-measure at the final scale, because the training matrix grows with base and released rows | Measured candidates are 19 MB (20 trees × ≤ 2,048 leaves, 21 classes). 64 MiB leaves room for class growth without letting the budget bind silently. A rejection is recorded. The process cap must hold the old model, the candidate and the training matrix at once | 512 MiB (current placeholder) for the APP task |
| **Initial capacity** | Unchanged (20 trees, 2,048 leaves) until the HOLD-sel capacity study (decision 2) | Not an M4 question | — |

## Decisions the team must still take

1. Freeze or replace each proposal above, then set `preregistration.yaml` to `frozen` with a date.
2. Choose the APP task (191 classes) or category-level holdout folds for class-incremental claims. Under CATEGORY, S1 creates almost no novel classes (M1).
3. The scale of the final comparison: full XS, or a capped real subset. At 100K the gate rarely has evidence.
4. Whether B4's extra fits (with `deployed`) are part of the cost being compared, or a confound to remove (`attempt`).
5. Whether arms without a gate should still withhold the validation share (the architecture says no; B4u exists for this).
