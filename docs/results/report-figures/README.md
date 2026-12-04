# Report figures and reproducibility

The four figures are generated from Opus's reviewed
[`figure_values.csv`](../../reviews/independent-numerical-20261204/figure_values.csv), whose `source`
and `selector` columns map each value to its original curated table. Source data and review evidence
are retained unchanged. PDFs are vector, PNGs are 400 dpi. From the repository root:

```sh
python docs/results/report-figures/generate.py --out /path/to/new/figures
```

Dependencies: Python 3.12, NumPy and Matplotlib (root `uv.lock`, analysis dependency group).
No experiment or fitting is performed. The source CSV includes an optional timeline not plotted here.

## Captions

**Figure 1 — Retraining under injected drift.** Paired change in evaluation-only whole-stream macro-F1
versus frozen B0, by S1 fold. Error bars are 95% day-stratified batch-block bootstrap intervals
(1,000 draws); one model seed per fold. B2 uses six daily refits. B-orc uses one refit after onset
labels become available, not future labels. B3 was refused on fold 2; its suspended behavior is
not an isolated timing comparison.

**Figure 2 — Standalone exact retrieval.** Run-1 mean query throughput and per-phase peak VmHWM
versus reference rows, three repeats, FS-A 22 features and FS-B 110. Throughput bars show t-based
95% intervals across repeats. RRR used 200 queries versus 1,000 for other R12 arms; use the
separate R4 matched-800-query results for matched-query slowdown comparisons. Peak memory is
not steady-state serving memory.

**Figure 3 — Tested pipeline memory frontier.** Enforced cgroup cap versus job peak for S0,
1M stream flows. Circles denote completed jobs; crosses are placed at the cap for OOM-killed
jobs and do not measure their unconstrained peaks. One job per arm/cap except the explicit
128 MiB probe; B3 did not complete at any tested cap.

**Figure 4 — Incremental familiarity AUROC.** Difference between PSI+kNN+uncertainty and
PSI+uncertainty, using leave-one-day-out predictions. S0 flags worst-decile batches; S1 flags
post-onset batches, so tasks differ. S0 interval is a day-block bootstrap; S1 mean interval
is a fold bootstrap, not an independent-week interval. Individual S1 fold points have no
interval shown. Two folds supply nearly all of the S1 gain.

## Compact supplementary results table

| Result | Verified value | Scope and source |
|---|---|---|
| Distributed PSI | 3,765 → 8,142 flows/s; 2.16×, 72% executor efficiency | 1+1 vs 1+3 gang, 5,000-flow batches; no sequential baseline; `tables/spark_scaling.csv` |
| Ingestion | 3.5× Run 1; 3.5–4.0× across campaigns; 1.4–1.7 replays | Matched materialized vs raw streaming and E1 build, [independent review](../../reviews/2026-12-04-independent-numerical-review.md) |
| RRR | R12 fastest/RRR 44–77×; R4 48×/84× | R4 has 800 matched queries; `tables/retrieval_scaling.csv` |
| Compression | 41–45% fewer index bytes | Prior 1M study, not a final-pipeline memory saving |
| Reproducibility | 175/175 prediction digests; 250/250 job outcomes; 96/96 claims; 1,255/1,256 strict identities | Three campaigns on the same workloads; one nested-cap flip |
| Familiarity MSE | 0/18 met full rule; 4/18 achieved ≥5% reduction but failed other gates | Exploratory, six workloads × three estimators |
| E4b capacity | 0.755 → 0.807 [0.790, 0.825] macro-F1 | Three seeds, 20 trees and 2,048→4,096 leaves; separate from standalone retrieval |

## Offline verification

After cloning this repository, install NumPy, pandas and SciPy (the root locked environment):

```sh
uv sync --frozen --group analysis
uv run python docs/reviews/independent-numerical-20261204/verify_from_github.py
```

The checker prints `ok` for each comparison and ends with `all checks pass`; it recomputes
all 55 paired macro-F1 intervals from compact per-batch class counts, plus selected retrieval,
capacity, cost-related and reproducibility numbers. It does not need AWS credentials.
This recomputes statistics from preserved derived measurements; it does **not** establish
that original AWS measurements were recorded correctly. Original attempt manifests and raw
objects remain private. The compact package contains no per-flow labels, row IDs or features.

Historical numerical audit documents and their input checksums describe the closure tag; their
older break-even and S1 interpretation are superseded by the independent review. Report
corrections do not change historical evidence.
