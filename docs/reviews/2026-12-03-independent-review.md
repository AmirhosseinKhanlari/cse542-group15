# Independent review of the corrections and follow-up handoffs (2026-12-03)

Reviewer: Opus 5.5. Target: `research/review` at `b3b6f80`. Scope: the [correction ledger](correction-ledger.md), the
[adaptive PSI handoff](../plans/adaptive-psi-handoff.md), the [MSE handoff](../plans/mse-evaluation-handoff.md) and the
text changes since `main` (`734c85c`). No experiment was rerun, no model was fitted and no AWS resource was launched.

## Verdicts

| Decision | Verdict | Condition |
|---|---|---|
| Merge `research/review` into `main` | **GO** | None. |
| Execute the adaptive PSI handoff | **CONDITIONAL GO** | Apply A1–A4 first. This approves the attribution and trace replay only, not refits. |
| Execute the MSE handoff | **CONDITIONAL GO** | Apply M1–M3 and commit the register before fitting. |

Neither handoff is ready for Copilot to run as written. With the edits below, both are. No other sign-off is needed for
the approved scope; the remaining proposed thresholds and resource ceilings are accepted.

## 1. Research corrections

All five P0 findings and all eight P1 findings are addressed, and the corrected conclusions follow from the evidence.

| Item | Disposition | Checked against |
|---|---|---|
| P0-1 gate | Confirmed | Raw Run 1 records: 7 B4 runs, 13 fits each, 1–2 deployed; prechecks in batches 72–209. S1: 28 regressions (25 recall, 3 macro-F1 only), 18 negligible, 1 unconfirmed |
| P0-2 timing | Confirmed | B3 S0: 14 fits, seed 42 at 76, 225, 370 … 1,970; 749 / 757 / 798 alarms; slack 70 |
| P0-3 suspension | Confirmed | Folds 0 / 3 / 4 suspended at 507 / 941 / 216; fold 1 never |
| P0-4 oracle | Confirmed for one fit per fold; the 25-label bound was not recounted | `update_log`, `oracle_onset` code |
| P0-5 harm | Confirmed | 608 tenures, 0 harmful; fold-4 B3 macro-F1 classified inferior |
| P1 alarm rate, RRR range | Confirmed | Pre-onset 28.7–45.3%; ratios 44–77× (R12) and 48–84× (R4) recomputed from the committed table |
| P1 counts, 1,255/1,256, memory, stale docs, evidence chain, test status | Text reviewed, numbers not recomputed | Diff; AWS contract tests 8/8 |

The old claims no longer appear in the repository's Markdown outside `docs/reviews/`. Links in the changed files resolve.
No results table, figure, config or pipeline code changed. `main` has not moved, so the merge is a fast-forward.

**Outside this merge:** the submitted report and slides are not in the repository. They need the same five P0
corrections if they carry the original wording. This review did not check them.

## 2. Adaptive PSI handoff

Isolation is sound: new branch, new output paths, frozen baseline, labels kept out of the monitor, and reference and
suspension changes tested separately. The safety rule is adequate: its macro-F1 margin vs B2 would have rejected the
fold-4 B3 run, which a tenure-accuracy rule alone would not. The problems are in the screening rules. They were found by replaying the
handoff's own policy table on the recorded B3 traces. This estimates opportunities, not quality.

**A1. The screen selects a fixed schedule, so the timing test can never run.** The first policy in table order that
passes the 30% reduction is the 1-day cooldown. It makes 7 of 7 feasible fits on every S0 seed (100% occupancy, limit
75%). No listed policy meets both limits on all three seeds; consecutive-3 does so on seed 42 only.

- Make ≤75% occupancy on every S0 seed a condition for the timing shortlist, before table order applies.
- Add `5 of 5` and `8 of 10` alarms, each with a 0.5-day gap. On the recorded traces they make 4–6 fits on S0 and 10–13
  on S1. They were chosen after seeing these traces, so any result is development evidence.
- Keep the 1-day cooldown as an operational baseline only.

**A2. The onset criterion rewards fits that have no useful labels.** Labels arrive 72 batches late, so a fit within 72
batches of onset sees at most pre-onset labels, and its cooldown then delays the first useful fit. This repeats the
B-orc flaw (P0-4). With the 1-day cooldown the first fit after post-onset labels exist comes 254–351 batches after
onset, against 111–209 for B3.

- Score detection as an *alarm* within 72 batches of onset.
- Score response as the first *fit* at or after onset + 72. Require it no more than 72 batches later than unsuspended
  B3 on each admitted fold.

**A3. "Eligible request" is undefined, and it changes which policies pass.** B3 logged 26–27 opportunities per S0 run,
but 12–13 were skipped for lack of new labels. Count only opportunities that would start a fit, so the baseline is 14.
Likewise, define new training labels as the rows the arm would actually train on. B3 trains on all released rows,
including the 30% validation partition; excluding them turns the 5,000-label rule into roughly a 1-day cooldown.

**A4. Use the right unchanged-model traces on S1.** B1 was not run on the S1 folds. The passive Rk cells were: same
workloads, model version 0 throughout, all alarm bits recorded. Use B1 for S0 and Rk for S1. After suspension, a B3
trace reflects a model that stopped updating, so label those segments.

Two facts to carry into the register:

- **Uncertainty causes most alarms.** On S0, PSI fires on 307 batches and uncertainty on 451–496. Removing every PSI
  alarm would cut the combined total by only about 38–40%, so the optional reference change has little room to meet its 30% target.
- **Within-day order is synthetic.** Persistence rules here filter noise; they do not measure real temporal persistence.

**Resources:** one process, 4 GiB and 2 CPU-hours is ample for the trace screen. Before any refit request, estimate cost
from the `update_log` timings already recorded, and allow more than 1 GiB, where B3 was OOM-killed.

## 3. MSE handoff

The inputs exist: all six Rk cells load with the existing `find_cells`, and the six CAL q99 files are in S3. Held-out-day
splits, train-only standardization, paired day-block resampling and the leakage tests are appropriate. The three
estimators are fully specified. The problems are in the decision rule.

**M1. The baseline is sometimes worse than predicting the mean.** The published out-of-fold R² of PSI + uncertainty is
negative on three S1 folds. Familiarity can then appear to help by partly repairing a bad baseline.

| Workload | Uncertainty alone | PSI + uncertainty | Full | MSE change, full vs PSI + uncertainty |
|---|---:|---:|---:|---:|
| S0 | 0.172 | 0.158 | 0.173 | −1.8% |
| S1 fold 0 | 0.562 | 0.787 | 0.797 | −4.9% |
| S1 fold 1 | 0.622 | 0.847 | 0.855 | −5.3% |
| S1 fold 2 | 0.168 | −3.397 | −2.780 | −14.0% |
| S1 fold 3 | 0.064 | −0.143 | −0.375 | +20.3% |
| S1 fold 4 | −0.061 | −0.539 | −0.592 | +3.4% |

Require the full model to also beat uncertainty alone (same family) and the constant control on pooled MSE. Always report the [0,1]-clipped sensitivity, for every model.

**M2. The additive OLS result is already known.** The last column follows from published R². OLS misses the proposed rule
on S0 (1.8% against 5%) and on S1 (3 of 5 folds favorable, 4 needed). Record this in the register. Treat OLS as a parity
check; only the interaction and forest results are new. Do not change the thresholds in response.

**M3. The nonlinearity flag can fire on an OLS failure.** On fold 3 the full OLS model is 20% worse than its baseline. A
forest in which familiarity does nothing would still show a favorable difference-in-differences. Raise the flag only if
the nonlinear family passes the full practical-effect rule, including M1, *and* the difference-in-differences interval
excludes zero.

**Resources:** the ceilings are ample. No cloud resources are needed.

## Method

Checks used the local hash-verified Run 1 collection (`final-retraining-202611300250`, the Rk cells and B1), the
committed tables and a read-only S3 listing. The policy replay used recorded alarm bits and label releases, with the
original cooldown rule. It reproduced B3's 14 fits on all three S0 seeds. The replay scripts were not committed.
