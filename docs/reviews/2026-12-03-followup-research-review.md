# Independent review of the adaptive PSI and MSE follow-up research (2026-12-03)

Reviewer: Opus 5.5. No model was retrained, no AWS resource was launched and no reviewed file was changed.

| Branch | Reviewed commit |
|---|---|
| `research/adaptive-psi` | `6248cd3da0cf558a7645a7c07a9af07a2d02a865` |
| `research/mse-evaluation` | `305bc1871aa8f734ac5d2a903a15e3512b36e180` |

## Verdicts

| Decision | Verdict | Condition |
|---|---|---|
| Adaptive PSI trace-screen correctness | **GO** | None |
| MSE evaluation correctness | **CONDITIONAL GO** | Document the partial-batch sensitivity (P1-1) |
| Closing the kNN familiarity investigation, tested configurations | **GO** | Use the wording in section 3 |
| Controlled active retraining experiments | **NO-GO** | See P1-2 |
| Publishing both evidence bundles to S3 | **CONDITIONAL GO** | Add the P1 text to the reports first; owner authorizes the upload |
| Merging `research/adaptive-psi` into `main` | **CONDITIONAL GO** | Add the S1 request counts (P1-2) |
| Merging `research/mse-evaluation` into `main` | **CONDITIONAL GO** | Add the P1-1 text |

No P0 findings. Both conditions are text changes; no experiment needs to be rerun. Whichever branch merges second will
conflict in `docs/index.md`; keep both sets of lines.

## 1. Material findings

### P1-1. A few tiny batches drive the raw OLS errors and affect the MSE conclusion

Some days end in a partial batch. On S1 fold 2 one has 11 flows, against the usual 500. PSI on so few flows is
extreme (up to 226 training standard deviations), and a linear model extrapolates from it. On folds 2–4, one held-out day
accounts for over 99% of the interaction OLS error, and 1–5 batches in that day are badly predicted.

This is **poor generalization to outlier inputs**. It is not a coding error or numerical instability: a separate QR
solver gives the same predictions to within 4×10⁻¹², and the design matrices are well conditioned (condition number ≤107).

I refitted the same models with the small batches removed and applied the frozen rule unchanged:

| Batches kept | Dropped (of 12,019) | Workload passes (of 18) | S1 scenario, additive OLS: full vs PSI + uncertainty | Interaction OLS | Forest |
|---|---:|---:|---|---|---|
| All (frozen result) | 0 | 0 | −5.1%, CI includes 0, 3/5 folds: fails | fails | fails |
| ≥100 flows | 6 | 1 | −5.2%, CI includes 0, 5/5 folds: fails | −0.6%: fails | −0.6%: fails |
| ≥250 flows | 17 | 1 | −5.5%, CI just excludes 0, 5/5 folds: **passes** | −0.2%: fails | −0.5%: fails |
| 500 flows only | 41 | 1 | −5.5%, CI just excludes 0, 5/5 folds: **passes** | −0.1%: fails | −0.3%: fails |

The single workload pass is additive OLS on S1 fold 3 (6.4%). The cutoffs were chosen after seeing the results, so this is
a sensitivity check and the frozen 0/18 and 0/12 stand. It does mean "no benefit under any model" is too strong.

**Required:** add this table and its caveat to `docs/research/mse-evaluation.md`. Do not change the frozen decision.

**Correction to my earlier review.** Its M1 and M3 described the PSI + uncertainty baseline as worse than the mean on
three S1 folds. The numbers were right, but these partial batches are the cause. The extra checks remain valid.

### P1-2. The reduction from 14 requests to 4–6 applies to S0 only

| Workload | Original B3 | Rolling 8/10, 0.5-day gap | Share of feasible fits used |
|---|---:|---:|---:|
| S0, seeds 42 / 43 / 44 | 14 | 6 / 5 / 4 | 29–43% |
| S1 fold 0 | 14 | 14 | 100% |
| S1 folds 1, 3, 4 | 14 | 12 | 86% |

S1 is where the drift was injected and where retraining helped. There the policy becomes close to a half-day schedule,
because alarms stay on after onset. Refitting may not clear them: in the only unsuspended active S1 trace (B3 fold 1),
95% of post-onset batches alarmed despite 14 refits.

An active experiment is therefore not justified:

- S1 exceeds the handoff's 75% occupancy limit on every admitted fold, so a timing claim could not be tested there.
- The daily schedule (B2) already uses 6 fits and improved macro-F1 on all five S1 folds. This policy needs 12–14.
- S0 leaves room to test timing, but the largest retraining gain measured there was +0.007 macro-F1.

Reconsider only if a new trace screen finds a rule that meets the occupancy limit on S1 as well as S0, with B2 as a baseline.

**Required:** add the S1 rows to `docs/research/adaptive-psi-trace-screen.md`. The values are already in
`policy_replay.csv`.

## 2. Adaptive PSI checks

I re-implemented the rolling-window replay and it reproduced the S0 and S1 request counts and the S1 response batches.

- **Attribution:** passive (B1, Rk) and active (B3) traces are kept separate. The passive S0 figures (307 PSI, 429
  uncertainty, 729 combined) are distinct from B3's.
- **Accounting:** cooldown, window reset, label release, eligibility and maximum feasible fits follow the handoff. Release
  counts are checked against the workload label plan and the recorded B3 events.
- **Selection:** 8/10 over 5/5 follows the frozen tie-break but is marginal (median 5 vs 6 requests). On the passive S0
  trace both give 4.
- **Response:** all four admitted folds pass. Earlier is not better here: on folds 0 and 1 the policy fits 93 and 112
  batches before B3, but with 600–650 post-onset labels instead of about 3,000–3,400. I specified this criterion, and it
  measures delay, not usefulness.

Everything here is **fixed-trace development evidence**. The two rolling rules were chosen after seeing the traces. No
live policy improvement has been shown.

## 3. MSE checks and the familiarity conclusion

- **Implementation:** day-disjoint splits, train-only scaling and the three estimators are correct. The 48 parity checks pass.
- **Frozen outcome:** my refit reproduces 0/18 workload passes, so no nonlinear row can pass (0/12).

Terra's four disclosures do not undermine the result:

| Disclosure | Finding |
|---|---|
| Omitted no-uncertainty parity checks | Closed. I ran all 36; the largest difference is 2×10⁻¹⁶ |
| No per-flow ID join | Closed. In all six workloads row IDs match the workload labels, and per-batch evaluation counts and d1 means reproduce exactly |
| Post-run provenance addendum | Acceptable. It is labeled as post-run and changes no threshold |
| S1 scenario-level decision | Add one for clarity. On the frozen data all three estimators fail it; see P1-1 for the sensitivity |

**Why closing is still justified.** The additive gain disappears once PSI and uncertainty can interact. With full batches,
interaction OLS *without* familiarity has a lower S1 error (0.00147) than additive OLS *with* it (0.00154). Collecting
familiarity online also costs about 30× throughput, far above the 10% limit.

Use this wording: *"Familiarity gave no practical increment beyond PSI and uncertainty in the tested configurations. A
borderline 5% gain for additive OLS on S1 appears only when partial batches are excluded, and disappears with
nonlinear models."* Do not say familiarity carries no information: on S1 it lowers error by 5–17% relative to
uncertainty alone. PSI already captures that.

## 4. Protocol, reproducibility and publication

- **Prior conditions:** all seven (A1–A4, M1–M3) were addressed. M2's known OLS table was missing from the frozen register
  and added afterwards.
- **Acceptance criteria:** unchanged after results. The MSE register predates the run. The PSI register was last edited
  before the first run that wrote output. The S1 response gate was added to the PSI code after one complete run, but it
  was already in the handoff and the selected policy did not change.
- **Integrity:** both `SHA256SUMS` files verify, and the compressed predictions match their original hash. The code,
  config and test hashes in the publication manifests are correct.
- **Tests run here:** MSE 14/14, adaptive trace 6/6, PSI 20/20. I did not rerun the full suite or see its log, so the
  647-test result is as reported.
- **Publication:** the evidence is sufficient without reruns. The proposed S3 parent prefix is empty.

P2 items, none blocking:

- The MSE publication manifest says the full-suite log path is in the report; only its hash is.
- `trace_run_manifest.json` contains a local user path. Decide whether that is acceptable before publishing.
