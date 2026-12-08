# Final report: figures and build

This directory contains the revised manuscript, architecture diagram, USENIX style, four
quantitative figures and three supplementary figures. Build from the source commit supplied
with the PDF. `final-submission-20261204` (`e7295cf`) preserves the frozen evidence and preceding
manuscript. The revised build is 15 pages including references on TeX Live 2026.
No AWS credentials or raw datasets are needed for these steps.

## Prerequisites

- Python 3.12, `uv`, and `just`. From the repository root install the existing locked environment:
  `uv sync --frozen --group analysis`. Recipes invoke `uv run --frozen --group analysis`; no
  separate package manager or local absolute path is used.
- A TeX distribution with `latexmk`, `pdflatex`, BibTeX and packages used by `main.tex`,
  including TikZ/PGF and the USENIX style's dependencies. `just pages` uses `pdfinfo`,
  or Swift and PDFKit on macOS.
  The bibliography is inline in `main.tex` and is emitted by LaTeX's `filecontents`.
- On the verification host, TeX Live was available via `PATH="/Library/TeX/texbin:$PATH"`.
  No system software was installed.

## Commands (run from `report/`)

| Command | Action |
|---|---|
| `just` | List recipes. |
| `just figures` | Regenerate the seven vector PDFs and 300-dpi PNGs from checked-in evidence. |
| `just verify` | Check evidence manifests, figure mappings, references and byte-for-byte figure regeneration; run the independent compact numerical checker. |
| `just build` | `latexmk -pdf` with BibTeX as needed; stop on TeX errors. |
| `just all` | Verify, regenerate and build. |
| `just pages` | Count pages with `pdfinfo` or macOS PDFKit; fail if over 15. |
| `just clean` | Run `latexmk -c` to remove most auxiliary files, retaining the PDF. `main.bib` and `main.bbl` can also be removed after verification; the bibliography source is in `main.tex`. |
| `just open` | Open `main.pdf` using `open` or `xdg-open`. |
| `just export` | Create `report-overleaf.zip` with `main.tex`, the style, architecture and all graphics referenced by `main.tex`. It refuses to overwrite an existing ZIP. |

Upload the ZIP to Overleaf as a new project, select pdfLaTeX and compile; the inline
bibliography requires no separate source `.bib`. The ZIP deliberately excludes supplemental
plots and figure-generation inputs because they are not referenced by the main document.
The manuscript and committed figures are the export source of record; `just export` does not
rerun experiments or figure generation.

## Manuscript figures and table provenance

[`scripts/figures.py`](scripts/figures.py) reads original verified CSVs in this repository
directly; it does not copy large raw artifacts or fit models. Each run uses the fixed `uv.lock`,
explicit PDF metadata and fixed 300-dpi settings. For an isolated render, run the following
from the repository root, replacing the output path with a scratch directory:

```sh
uv run --frozen --group analysis python report/scripts/figures.py --out /path/to/new/figures
```

`just verify` rerenders in a fresh temporary
directory and checks all 14 files byte-for-byte. Exact byte equality can depend on the Python,
Matplotlib, font and rendering environment; use the locked environment and identical fonts.

The plotted values and original table/row selectors are in
[`figure_values.csv`](../docs/reviews/independent-numerical-20261204/figure_values.csv).
`just build` takes the committed architecture image and the arm table in `main.tex` as source
assets; `just figures` regenerates the quantitative plots using the following selections.

| Report item | Source, selection and interpretation |
|---|---|
| Fig. 1 — `architecture.png` | Committed diagram; inspect the workflow in [`coordinator.py`](../pipeline/kernel/coordinator.py), [`adapt.py`](../pipeline/kernel/adapt.py), and the [architecture overview](../docs/architecture/overview.md). No data or diagram generator is required to build it. |
| Table 1 — pipeline arms | The `tab:experimental-arms` table in `main.tex` summarizes the `arms` entries for B0/B1/B2/B3/B2r/B4u/B4/B-orc/R0/Rk in [`families.yaml`](../configs/bench/families.yaml). The comparisons follow the [campaign methodology](../docs/results/01-campaign-and-methodology.md#system-and-arms). Typesetting the manuscript reproduces the table; no statistical computation is involved. |
| Fig. 2 — `figures/retrieval_tradeoff.*` | `R2 retrieval`, `x=5000000`: throughput and memory for five arms and both feature sets. Source [`retrieval_scaling.csv`](../docs/results/tables/retrieval_scaling.csv), `experiment=R12`, `reference_rows=5000000`, split by arm and feature set. Axes use mean queries/s and mean per-run maximum phase-process VmHWM, not cgroup memory. RRR used 200 queries, other arms 1,000; 256 MiB is a visual reference. |
| Fig. 3 — `figures/retraining_effect.*` | `R1 retraining`, B2 and B3 vs. B0 by S1 fold. Source [`e5_paired_differences.csv`](../docs/results/tables/e5_paired_differences.csv), `matrix=e5-retraining-s1`, `baseline_arm=B0`, with exact workload IDs in the selector. Use paired day-stratified batch-bootstrap intervals and mark B3 fold 2 refused. Dashed line is the −0.01 non-inferiority margin. |
| Fig. 4 — `figures/memory_frontier.*` | `R3 memory frontier`, 1M S0 STREAM and 160K TRAIN. Select the exact job IDs in [`memory_frontier_cells.csv`](../docs/results/tables/memory_frontier_cells.csv), including the separate 128 MiB B0 probe. Filled markers show measured cgroup peaks; OOM crosses are placed at the cap. Small horizontal offsets prevent overplotting. |
| Fig. 5 — `figures/familiarity_gain.*` | `R4 familiarity`, [`psi_knn_contrast.csv`](../docs/results/tables/psi_knn_contrast.csv) with `with_maxprob=True`: PSI+kNN+uncertainty minus PSI+uncertainty. S0 is worst-decile error with a day-bootstrap CI; S1 is pre-/post-onset discrimination with five fold points and a fold-bootstrap mean CI. Individual folds have no CI. |

| Supplementary figure | Committed source and interpretation |
|---|---|
| `figures/supplementary/retrieval_scaling.*` | Reviewed `R2 retrieval` values, 447K–5M; mean qps and process VmHWM. |
| `figures/supplementary/alarm_attribution.*` | Checksummed [`signal_attribution.csv`](../docs/research/adaptive-psi-trace-screen/evidence/signal_attribution.csv), `scope=all_days`: mutually exclusive PSI-only, uncertainty-only and joint components; union percentage is annotated. S0 is passive B1, S1 passive Rk. |
| `figures/supplementary/alarm_accumulation.*` | Checksummed [`policy_replay.csv`](../docs/research/adaptive-psi-trace-screen/evidence/policy_replay.csv), rolling 8/10 simulated requests, and [`observed_b3_updates.csv`](../docs/research/adaptive-psi-trace-screen/evidence/observed_b3_updates.csv), actual B3 refits. The dashed six-fit B2 reference is S1 only; no model was refit in the screen. S1 fold 2 was refused. |

The reviewed CSV contains source and exact row selectors. The verifier checks its original
manifest, the adaptive evidence manifest and the report's [`data/SHA256SUMS`](data/SHA256SUMS)
source hash list, checks source paths and figure inventory, and
performs static checks for labels, inline citations and referenced files. The compact checker
recomputes aggregate statistics and paired intervals from preserved derived counts; this is
not independent confirmation of the original AWS instrumentation.

## Final evidence qualifications

- Exactness applies to completed retrieval configurations, not killed attempts.
- The manuscript omits the total cost estimate because the preflight component is unverified.
- HOLD-null windows come from a separate subset of one HOLD day and can reuse rows.
- Standalone retrieval scaling uses per-phase process **VmHWM**, not job cgroup `memory.peak`.
- Refit process VmHWM and the enforced job cgroup cap are distinct. E6 measures memory
  growth during materialized streaming but does not identify the responsible allocations.

The published numerical correction ledger is
[`docs/results/report-evidence-corrections.md`](../docs/results/report-evidence-corrections.md).
