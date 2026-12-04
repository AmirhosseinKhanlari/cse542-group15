# Retraining, triggers and the validation gate (E5)

Paired differences are arm − baseline on evaluation-only rows of the same workload and model seed, paired by `row_uid`,
with day-stratified batch-block bootstrap CI95 (1,000) and leave-one-day-out ranges. Claims need all seeds of the
workload to agree (S0: seeds 42–44; S1: one seed per fold, each fold is its own workload). Tables:
[`tables/e5_claims_vs_frozen.csv`](tables/e5_claims_vs_frozen.csv),
[`tables/e5_claims_timing_gate.csv`](tables/e5_claims_timing_gate.csv) (column `difference` gives the sign),
[`tables/e5_paired_differences.csv`](tables/e5_paired_differences.csv) (per seed, with LODO),
[`tables/e5_retraining_activity.csv`](tables/e5_retraining_activity.csv),
[`tables/e5_deployments_summary.csv`](tables/e5_deployments_summary.csv); figure
[`figures/e5_effect_vs_frozen.png`](figures/e5_effect_vs_frozen.png). Workload ids → S1 folds: `b516b5`=0,
`cf9fa2`=1, `288e84`=2, `7422e8`=3, `be1e9c`=4; S0 = `66b484`.

## Drift admission (pre-registered, enforced)

Alarm-triggered arms (B3, B4u, B4) run only where the initial HOLD-null false-alarm point rate ≤ 7.5%. S1 rates: fold 0
3.5%, fold 1 1.0%, **fold 2 9.0% (refused: B3, B4u, B4; its 5 B2r jobs blocked)**, fold 3 3.5%, fold 4 7.0% (admitted;
its Clopper–Pearson upper bound 10.7% exceeds the limit, but the frozen rule uses the point rate). The register's note
"fold 0: 15%" came from an earlier pilot configuration; in this frozen run fold 0 passed and fold 2 failed. Scheduled
(B2) and oracle (B-orc) controls ran on every fold; B2r required a completed B3 count.

## Does retraining help? (vs frozen B0)

| Workload | B2 (schedule) Δ macro-F1 | B3 (drift) Δ macro-F1 | B-orc (one oracle retrain) |
|---|---|---|---|
| S1 fold 0 | +0.048 | +0.003 | +0.005 |
| S1 fold 1 | +0.041 | **+0.048** | +0.005 |
| S1 fold 2 | +0.026 | refused | +0.008 |
| S1 fold 3 | +0.032 | +0.023 | +0.005 |
| S1 fold 4 | +0.031 | **−0.012 (inferior)** | +0.005 |

All B2 and B3 entries except fold 0 B3 (small but CI > 0) have CIs far from 0; accuracy moves the same way (B2 +0.028
to +0.061). On **S0** (no injected drift), gated B4 is non-inferior (+0.001 macro-F1; accuracy +0.003, CI > 0) and
ungated B4u is superior (+0.007 [≥ +0.001]); scheduled/drift arms on S0 have no in-matrix B0, but every deployed
version's tenure beats the frozen model (mean Δ accuracy +0.011 to +0.012, `e5_deployments_summary`).

- **Measured:** under the injected unseen-app arrival, retraining recovers 2.6–4.8 points of macro-F1 with a fixed
  schedule; drift-triggered retraining is less consistent.
- **The oracle single retrain gains only +0.005 to +0.008.** B-orc was planned as an upper bound for any trigger; it
  is not. It refits once, at onset + 72 batches, when labels from the onset batch first become available.
  On fold 4, at batch 748, at most 25 of 16,925 released labels came from batch 676; none came from later batches.
  B2's six refits beat B-orc on every fold (+0.018 to +0.043); the gains vs B0 were about 3–10× as large.
  Timing, number of fits and exposure to later labels all differ. Their contributions cannot be separated here.

## Does drift timing help? (B3 vs B2r and B2)

- **S0, B3 − B2r** (random times, same number of refits; timing seeds 0, 1, 2): non-inferior in all comparisons, point
  differences +0.001 to +0.002 macro-F1, never superior. **Timing freedom was limited.** B3 used all 14 feasible
  refits: for seed 42 the first three were at batches 76, 225 and 370, the last at 1,970 (gaps 143–151;
  cooldown 143). B2r had only `2001 − 72 − 13 × 143 = 70` spare batch positions to distribute across
  the entire schedule; its three first refits were at 73, 74 and 79. These near-periodic policies do not
  establish whether informative alarm timing helps when schedules can differ materially.
- **S0, B3 − B2:** +0.0035, non-inferior.
- **S1, B3 − B2:** worse on folds 0 (−0.045), 3 (−0.008), 4 (−0.043); better on fold 1 (+0.007).
  B3 continued to record alarms but permanently stopped acting on them after a post-refit HOLD check exceeded 7.5%.
  On two folds updates stopped before the injection. This explains the missing update opportunities; the quality
  effect of suspension alone was not measured. B4u continued (14 refits; fold 4 macro-F1 0.7479 vs B2 0.7461)
  but also withheld validation labels, so it is not a suspension-only control.

| B3 fold | Pre-onset alarms / batches | Onset batch | Failed HOLD rate | Suspended from batch | Refits | Later alarms suppressed |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 261/602 | 602 | 12.5% | 507 | 4 | 1,448 |
| 1 | 167/581 | 581 | — | never | 14 | 0 |
| 3 | 241/667 | 667 | 8.5% | 941 | 7 | 1,019 |
| 4 | 306/676 | 676 | 10.5% | 216 | 2 | 1,535 |

On S0, B3 alarmed on 749, 757 and 798 of 2,003 batches (seeds 42–44: 37.4%, 37.8%, 39.8%).
On S1, 28.7–45.3% of pre-onset batches alarmed, vs 1–7% on initial HOLD for admitted folds.
These are combined monitor alarms on naturally varying traffic, not proven false positives or PSI-only rates.
After a swap the uncertainty threshold is recalibrated; the PSI reference stays fixed. Persistent reference
mismatch is one possible explanation, not a demonstrated cause. See the [verification ledger](../reviews/correction-ledger.md).

## Does the gate prevent harm? (B4 vs B4u)

| | S1 folds 0, 1, 3, 4 | S0 (3 seeds) |
|---|---|---|
| B4u − B4, Δ macro-F1 | +0.022, +0.013, +0.004 (n.s.), +0.005 | +0.006 (non-inferior) |
| B4 fitted candidates per run | 13 judged, 1–2 deployed | 13 judged, 1–2 deployed |
| B4u deployments | 14 | 14 |

- **Early opportunities:** all “too few” decisions occurred in batches 72–209 across the seven completed E5 B4 runs.
  They fitted no candidate. The first fit in each run had 1,002–1,033 validation rows.
- **Later decisions:** of the 52 fitted candidates on S1, five deployed. Of the other 47, 28 were classified as
  regressions, 18 had negligible gain, and one gain lacked bootstrap confirmation. Of the 28 regressions,
  25 exceeded the class-recall loss limit (including 14 that also lost macro-F1); three lost macro-F1 alone.
  A recall veto occurred even with a +0.033 validation macro-F1 gain. The published “insufficient” counter
  combines pre-fit checks with the one fitted candidate whose gain lacked bootstrap confirmation.
  B4u − B4 was +0.004 to +0.022 macro-F1 (three of four folds superior).
- **Harm depends on the endpoint:** none of 608 matched version tenures crossed the −0.01 **accuracy** threshold
  vs frozen (minimum −0.0052). On the primary, whole-stream **macro-F1** endpoint, fold-4 B3 was inferior to
  frozen: −0.0123 [−0.0172, −0.0077]. This is not a per-version macro-F1 test or evidence of universal safety.
- **Caveat:** "harm vs frozen", not vs the incumbent, because the incumbent's counterfactual is observed only for
  version 0.

## Retraining cost

From [`tables/e5_retraining_activity.csv`](tables/e5_retraining_activity.csv): frozen B0 serves 63–73K flows/s;
retraining arms 5–17K flows/s, because refits are synchronous (serving stalls during the fit). Memory: see the
[E2b frontier](02-systems.md#e2b-memory-frontier). B3 needs > 1 GiB on a week-long stream.

## Limitations

One week of CESNET-TLS22 XS with a synthetic within-day order; S1 drift is an artificial app holdout; CATEGORY labels
(no unseen-class claim); one model family; synchronous retraining; S1 has one seed per fold. Paired intervals
resample batch blocks within the observed days, not new weeks, seeds or independent arrivals. No arm isolated
the gate's recall criterion, the value of onset knowledge, or the quality effect of suspension.
