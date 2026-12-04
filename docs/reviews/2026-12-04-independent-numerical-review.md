# Independent numerical review before report submission (2026-12-04)

Reviewer: Opus 5.5. Reviewed: research tag `research-closure-20261203` (`f7b6f0e`) and the numerical audit at `d4b592a`.
No AWS instance was launched, no model was fitted, and no existing result, tag or S3 object was changed.

## Verdict: CONDITIONAL GO

**The measured results are sound.** Every headline I recomputed from raw records matches the published tables. There are no
P0 findings. The problems are in the prose: six statements need correcting before they go in the report (P1-1 to P1-6).

Conditions for submission:
1. Use the corrected wording in the P1 table.
2. Make the [compact evidence](#what-the-professor-can-check-from-github) reachable from `main`. It is only on this review
   branch now, and without it the professor cannot recompute most AWS results.

## P1: correct before submission

| # | Published statement | Finding | Use in the report |
|---|---|---|---|
| P1-1 | Materialization pays off after 1.3–1.5 replays | `e1_break_even` pairs whichever strategies come first, so it mixes in-memory and streaming runs. It also takes the build time from an E7 cell. With matched streaming runs and E1's own build: 1.44–1.61 (Run 1), 1.56–1.65 (Run 2), 1.61–1.62 (Run 3). The audit's 1.4–1.6 is right for Run 1 only. | "about 1.4–1.7 replays across three campaigns" |
| P1-2 | FS-B has 111 features | True only for the earlier M4-Q study. Final retrieval has **110**, because `PPI_DIR_1` is constant in its edge fit. Pipeline runs (classifier, PSI, FAISS) have **109**. FS-A is 22 in retrieval and 21 in the pipeline. | State the count for each experiment |
| P1-3 | S1 familiarity ΔAUROC +0.007 [−0.0001, 0.015] | The lower bound is −0.0002. The repository also holds a second interval for the same number, [+0.0003, +0.0137], in `s1_equal_fold_comparisons.csv`. They resample different things: folds in the first, days in the second. Resampling both gives [−0.002, +0.022]. Two of five folds supply nearly all of the gain. | "+0.007 [−0.0002, +0.015], fold bootstrap; not demonstrated" |
| P1-4 | "A borderline 5% gain for additive OLS on S1 appears only when partial batches are excluded" | **This was my wording, and it is wrong.** With all batches the pooled gain is already 5.1%, but its interval includes zero and only 3 of 5 folds favour it. Excluding partial batches is what makes it consistent. | "Additive OLS shows a gain of about 5% on S1 that is not reliable across folds; the random forest shows none" |
| P1-5 | RRR is 70–140× slower | Historical, from mixed runs; the upper end cannot be traced to saved data. | "44–77× slower than the fastest arm (48× and 84× with matched queries)" |
| P1-6 | 0/18 MSE cases pass | Correct for the full decision rule. It does **not** mean that no case gained 5%: 4 of 18 did, and failed other conditions. | "0 of 18 met the pre-specified rule" |

Where the old text is:
- **P1-1:** `docs/results/00-executive-summary.md:33`, `02-systems.md:20`, `08-artifact-index.md:45`, `09-report-writing-guide.md:31`
- **P1-2:** `01-campaign-and-methodology.md:53`, `03-retrieval-and-mantis.md:16,29,83`, `docs/developer/drift-monitor.md:14`
- **P1-3:** `00-executive-summary.md:43`, `05-psi-knn.md:31`, `docs/research/mse-evaluation.md:64`
- **P1-4:** `docs/results/README.md:12`, `docs/reviews/2026-12-03-followup-research-review.md:112`
- **P1-5:** `03-retrieval-and-mantis.md:34,99`, `09-report-writing-guide.md:23`

## P2: smaller wording corrections

- S1 fold 3, B3 vs B0 is **+0.023**, not +0.024 (`04-retraining.md:29`).
- "Scales to 5M flows with bounded memory" (`00-executive-summary.md:18`): peak memory grows about linearly with rows.
- "All arms are exact on every run": say every arm that **completed**. 15 of 215 were killed at a memory cap.
- "Colour classes did not compress": true for FS-B at 1M rows. On FS-A they were 22% smaller than the packed layout.
- "Memory reproduces to 0.1%" is a median. One job-memory comparison differs by 30%.
- Stale text: `docs/research/mse-evaluation.md:102` says nothing was uploaded to S3; `09-report-writing-guide.md:48-49` still lists
  the finished adaptive PSI and MSE studies as proposals.

## Numbers ready for the report

"GitHub" means the number can be recomputed from committed files once this branch's evidence is merged.

| Claim | Value | Recomputed from | GitHub |
|---|---|---|---|
| Daily retraining (B2) vs frozen, five drift folds | +0.026 to +0.048 macro-F1; every interval above 0 | predictions and labels | yes |
| Drift-triggered retraining (B3) vs frozen | +0.003, +0.048, +0.023, **−0.012** on folds 0, 1, 3, 4; fold 2 refused | predictions and labels | yes |
| Single retrain after onset (B-orc) vs frozen | +0.005 to +0.008 | predictions and labels | yes |
| No drift (S0) vs frozen | B4 +0.001 (non-inferior), B4u +0.007 | predictions and labels | yes |
| Matched tenures more than 0.01 accuracy below frozen | 0 of 608 | per-version table | yes |
| Streaming construction, 5M rows | peak memory 3.2× (FS-A) and 3.5× (FS-B) lower; same index size | 215 raw arm records | yes |
| 5M throughput, queries/s (ck-stream, packed, RRR) | FS-A 677, 116, 8.8; FS-B 49.1, 44.6, 1.6 | raw arm records | yes |
| 5M FS-B under 256 MiB | only RRR completes | raw arm records | yes |
| Forest with 4,096 instead of 2,048 leaves, 20 trees | macro-F1 0.755 → 0.807 [0.790, 0.825] | per-run table | yes |
| Lowest tested memory cap that works, 1M stream | B0/B1 512 MiB, B4 1,024, B3 none up to 1,024 | 40 raw job records | yes |
| Materialized vs raw streaming | 3.5× (3.5–4.0× over three campaigns) | raw events (Run 1) | yes |
| FAISS familiarity inside the pipeline | 30× lower throughput (30–32×) | raw events (Run 1) | yes |
| Spark, 1+1 to 1+3 nodes | 2.16× with 3× the executors; one run each | raw events | yes |
| S0 familiarity ΔAUROC | +0.023 [0.008, 0.042] | committed predictions | yes |
| Flow-level error AUROC | distance 0.69–0.73; uncertainty 0.89–0.91 | raw arrays, six workloads | table only |
| Reproducibility | 175/175 models, 250/250 job outcomes, 96/96 claims, 1,255/1,256 identity checks | comparison package | 175/175 yes; rest table only |
| AWS cost, three campaigns | $7.25 at list prices ($2.42 for Run 1) | launch times and rates | table only |

**Strength of the retraining intervals.** All 55 paired macro-F1 results match to rounding error. New random draws move no
interval bound by more than 0.0008. Resampling runs of 25 neighbouring batches weakens no conclusion. Each S1 fold still has
only one model seed and one week of traffic, so the intervals do not cover variation between seeds or weeks.

## Cannot be independently verified

Leave these out, or attribute them to their original study:
- The 140× RRR upper bound and the projected ~9M-row crossover. The second is an extrapolation.
- The filtered MSE sensitivity figures in my 3 December review: their outputs were not saved.
- "621 of 653 tests passed": I could not find the log the audit cites. Run the suite once on the submitted commit and quote that.
- The ~$0.03 preflight cost behind "$7.28".
- Earlier Rust, Spark and Android results, and "24 of 28 merges were padding".

## Figures

**Recommended for the 15-page report: four figures and one results table.** Exact plotted values, with source and selector,
are in [`figure_values.csv`](independent-numerical-20261204/figure_values.csv).

| Report figure | Plan ID | Required changes to the current draft |
|---|---|---|
| R1 Retraining effect by fold | F03 | Replace workload hashes with fold names; add B-orc; mark fold 2 B3 as refused. B-orc is stored as B0 − B-orc, so negate it and swap the bounds. |
| R2 Retrieval speed and memory vs rows | F01 | Label FS-A 22 and FS-B 110 features; say that RRR used 200 queries and the others 1,000 |
| R3 Memory frontier | F02 | Remove the "B3 completed" legend entry: no such run exists |
| R4 Familiarity increment | F16, replacing F04 | Show the five fold values beside the mean. F04 joins unordered categories with lines and mixes two prediction tasks. |
| R5 Refit timeline (only if space allows) | F12 | Show B3 suspension at batches 507, 941 and 216 |

| Remaining planned figures | Decision |
|---|---|
| F05 Spark, F06 ingestion, F07 construction memory, F10 forest capacity, F17 reproducibility, F18 cost | Data approved; put the numbers in the table or text. The F06 draft has a clipped axis label. |
| F08 RRR trade-off | Data approved; take the slowdown from R4, where every arm ran the same queries |
| F11 break-even | **Correct first:** use E1's own build time (P1-1) |
| F13 adaptive requests | Data approved; simulated requests, not needed in the report |
| F09 prior memory study, F14 and F15 MSE | Selectors exist; I did not recompute F09 or F15. Leave out. |

## What the professor can check from GitHub

- **With `main` alone:** displayed means, ratios and claim categories, plus the MSE metrics from committed predictions. Not the
  per-repeat AWS results or the retraining intervals.
- **With this branch's [evidence](independent-numerical-20261204/evidence/) (4.8 MB):** per-run results for all three campaigns,
  the tenure table and per-batch class counts. It holds no flow features, row IDs or per-flow labels.
- **One command** checks the main results in a few seconds, including all 55 retraining intervals:

```sh
python docs/reviews/independent-numerical-20261204/verify_from_github.py   # needs numpy, pandas, scipy
```

These files were extracted from private S3 records. They let a reader recompute the statistics, but not confirm the
original measurements; that still needs S3 access.

## How this was checked

I wrote new code instead of rerunning the audit's script, and did not repeat its 917 file checks because nothing suggested a
systematic problem. Both private packages were downloaded again and match their checksums (53 and 76 files).

- [`verify_systems.py`](independent-numerical-20261204/verify_systems.py) → [`results_systems.json`](independent-numerical-20261204/results_systems.json): retrieval, systems, cost, reproducibility
- [`verify_quality.py`](independent-numerical-20261204/verify_quality.py) → [`results_quality.json`](independent-numerical-20261204/results_quality.json): retraining, familiarity, MSE
- [`build_evidence.py`](independent-numerical-20261204/build_evidence.py): produces the evidence and figure values
