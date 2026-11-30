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
(B2), random (B2r) and oracle (B-orc) controls run on every fold.

## Does retraining help? (vs frozen B0)

| Workload | B2 (schedule) Δ macro-F1 | B3 (drift) Δ macro-F1 | B-orc (one oracle retrain) |
|---|---|---|---|
| S1 fold 0 | +0.048 | +0.003 | +0.005 |
| S1 fold 1 | +0.041 | **+0.048** | +0.005 |
| S1 fold 2 | +0.026 | refused | +0.008 |
| S1 fold 3 | +0.032 | +0.024 | +0.005 |
| S1 fold 4 | +0.031 | **−0.012 (inferior)** | +0.005 |

All B2 and B3 entries except fold 0 B3 (small but CI > 0) have CIs far from 0; accuracy moves the same way (B2 +0.028
to +0.061). On **S0** (no injected drift), gated B4 is non-inferior (+0.001 macro-F1; accuracy +0.003, CI > 0) and
ungated B4u is superior (+0.007 [≥ +0.001]); scheduled/drift arms on S0 have no in-matrix B0, but every deployed
version's tenure beats the frozen model (mean Δ accuracy +0.011 to +0.012, `e5_deployments_summary`).

- **Measured:** under the injected unseen-app arrival, retraining recovers 2.6–4.8 points of macro-F1 with a fixed
  schedule; drift-triggered retraining is less consistent.
- **The oracle single retrain gains only +0.005 to +0.008.** B-orc was planned as an upper bound for any trigger; it
  is not, because it refits once. **What drives the gain is accumulating labels over repeated refits, not detecting
  the onset** (measured: B2's 6 refits beat B-orc on every fold by +0.018 to +0.043).

## Does drift timing help? (B3 vs B2r and B2)

- **S0, B3 − B2r** (random times, same number of refits; timing seeds 0, 1, 2): non-inferior in all comparisons, point
  differences +0.001 to +0.002 macro-F1, never superior. **No information in alarm timing was detected.**
- **S0, B3 − B2:** +0.0035, non-inferior.
- **S1, B3 − B2:** worse on folds 0 (−0.045), 3 (−0.008), 4 (−0.043); better on fold 1 (+0.007). The PSI-triggered
  schedule refits at different times and counts per fold (2–14 refits vs B2's 6), and fewer, mistimed refits lose to
  the daily schedule.

## Does the gate prevent harm? (B4 vs B4u)

| | S1 folds 0, 1, 3, 4 | S0 (3 seeds) |
|---|---|---|
| B4u − B4, Δ macro-F1 | +0.022, +0.013, +0.004 (n.s.), +0.005 | +0.006 (non-inferior) |
| B4 decisions per run | 1–2 accepted, **32–63 insufficient evidence**, 11–12 rejected after judging | 1–2 accepted, ≈ 35 insufficient, ≈ 11 rejected (means over seeds) |
| B4u deployments | 14 | 14 |

- **Measured:** the gate mostly could not judge: with 5% labels and a 0.3 validation share, most candidates had fewer
  than the required 1,000 validation flows or 10 clusters. It accepted 1–2 models per run and **cost 0.4–2.2 points of
  macro-F1** relative to deploying every candidate on S1.
- **No harmful deployment occurred in any arm** (every deployed version's tenure accuracy ≥ frozen − 0.0052; threshold
  −0.01; `e5_deployments_summary.csv`, versions with a matched frozen B0). So these streams contained no harm for the
  gate to prevent. This is not evidence that gating is unnecessary in general: the drift is injected and benign to
  retraining.
- **Caveat:** "harm vs frozen", not vs the incumbent, because the incumbent's counterfactual is observed only for
  version 0.

## Retraining cost

From [`tables/e5_retraining_activity.csv`](tables/e5_retraining_activity.csv): frozen B0 serves 63–73K flows/s;
retraining arms 5–17K flows/s, because refits are synchronous (serving stalls during the fit). Memory: see the
[E2b frontier](02-systems.md#e2b-memory-frontier). B3 needs > 1 GiB on a week-long stream.

## Limitations

One week of CESNET-TLS22 XS with a synthetic within-day order; S1 drift is an artificial app holdout; CATEGORY labels
(no unseen-class claim); one model family; synchronous retraining; S1 has one seed per fold; the gate's evidence
thresholds were never met at this label rate (the result says more about evidence starvation than about gate
correctness).
