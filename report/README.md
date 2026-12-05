# Final report: figures and build

This directory contains the manuscript, its existing architecture diagram and USENIX style,
four principal figures and three optional supplementary figures. The branch includes
`report-evidence-ready-20261204` (`93f5e2e`). No AWS credentials or raw datasets are needed.
The manuscript is still a draft; no 15-page claim is made.

## Prerequisites

- Python 3.12, `uv`, and `just`. From the repository root install the existing locked environment:
  `uv sync --frozen --group analysis`. Recipes invoke `uv run --frozen --group analysis`; no
  separate package manager or local absolute path is used.
- A TeX distribution with `latexmk`, `pdflatex`, BibTeX and packages used by `main.tex`,
  including TikZ/PGF and the USENIX style's dependencies. `pdfinfo` is needed by `just pages`.
  The bibliography is inline in `main.tex` and is emitted by LaTeX's `filecontents`.
- On the preparation host, `latexmk`, `pdflatex`, BibTeX and `pdfinfo` were not on `PATH`.
  Nothing was installed at system level. Thus the PDF page count, rendered document, and
  compiler-level citation/cross-reference warnings remain **unverified**.

## Commands (run from `report/`)

| Command | Action |
|---|---|
| `just` | List recipes. |
| `just figures` | Regenerate the seven vector PDFs and 300-dpi PNGs from checked-in evidence. |
| `just verify` | Check evidence manifests, figure mappings, references and byte-for-byte figure regeneration; run the independent compact numerical checker. |
| `just build` | `latexmk -pdf` with BibTeX as needed; stop on TeX errors. |
| `just all` | Verify, regenerate and build. |
| `just pages` | Use `pdfinfo` to report page count and whether it is at most 15. |
| `just clean` | `latexmk -c` removes TeX auxiliary files; figure assets and source are not removed. |
| `just open` | Open `main.pdf` using `open` or `xdg-open`. |
| `just export` | Create `report-overleaf.zip` with `main.tex`, the style, architecture and all graphics referenced by `main.tex`. It refuses to overwrite an existing ZIP. |

Upload the ZIP to Overleaf as a new project, select pdfLaTeX and compile; the inline
bibliography requires no separate source `.bib`. The ZIP deliberately excludes supplemental
plots and figure-generation inputs because they are not referenced by the main document.
The manuscript and committed figures are the export source of record; `just export` does not
rerun experiments or figure generation.

## Figures and provenance

[`scripts/figures.py`](scripts/figures.py) reads original verified CSVs in this repository
directly; it does not copy large raw artifacts or fit models. Each run uses the fixed `uv.lock`,
explicit PDF metadata and fixed 300-dpi settings. `just verify` rerenders in a fresh temporary
directory and checks all 14 files byte-for-byte. Exact byte equality can depend on the Python,
Matplotlib, font and rendering environment; use the locked environment and identical fonts.

| Figure | Committed source and interpretation |
|---|---|
| `figures/retrieval_tradeoff.pdf` / `.png` | Reviewed [`figure_values.csv`](../docs/reviews/independent-numerical-20261204/figure_values.csv), `R2 retrieval`, 5M rows: `qps_mean` and per-phase **process VmHWM** from [`retrieval_scaling.csv`](../docs/results/tables/retrieval_scaling.csv). RRR 200 queries, other R12 arms 1,000; 256 MiB line is a reference, not a measured cgroup feasibility result. |
| `figures/retraining_effect.pdf` / `.png` | Same reviewed values, `R1 retraining`: B2/B3 versus B0, 95% paired day-stratified batch-bootstrap intervals; one model seed/fold, fold-2 B3 refused. Dashed line is the −0.01 non-inferiority margin. |
| `figures/memory_frontier.pdf` / `.png` | Reviewed `R3 memory frontier` values, sourced from [`memory_frontier_cells.csv`](../docs/results/tables/memory_frontier_cells.csv). Filled arm-specific shapes show measured completed cgroup peaks; crossed open shapes are plotted at configured caps and are not unconstrained measured peaks. Small horizontal offsets prevent overplotting. |
| `figures/familiarity_gain.pdf` / `.png` | Reviewed `R4 familiarity` values and [`psi_knn_contrast.csv`](../docs/results/tables/psi_knn_contrast.csv): PSI+kNN+uncertainty minus PSI+uncertainty. S0 uses worst-decile errors and day-bootstrap CI; S1 uses post-onset batches, five fold points and a fold-bootstrap mean CI. The S1 lower limit is −0.0001768. |
| `figures/supplementary/retrieval_scaling.*` | Reviewed `R2 retrieval` values, 447K–5M; mean qps and process VmHWM. |
| `figures/supplementary/alarm_attribution.*` | Checksummed [`signal_attribution.csv`](../docs/research/adaptive-psi-trace-screen/evidence/signal_attribution.csv), `scope=all_days`: mutually exclusive PSI-only, uncertainty-only and joint components; union percentage is annotated. S0 is passive B1, S1 passive Rk. |
| `figures/supplementary/alarm_accumulation.*` | Checksummed [`policy_replay.csv`](../docs/research/adaptive-psi-trace-screen/evidence/policy_replay.csv), rolling 8/10 simulated requests, and [`observed_b3_updates.csv`](../docs/research/adaptive-psi-trace-screen/evidence/observed_b3_updates.csv), actual B3 refits. The dashed six-fit B2 reference is S1 only; no model was refit in the screen. S1 fold 2 was refused. |

The reviewed CSV contains source and exact row selectors. The verifier checks its original
manifest, the adaptive evidence manifest and the report's [`data/SHA256SUMS`](data/SHA256SUMS)
source hash list, checks source paths and figure inventory, and
performs static checks for labels, inline citations and referenced files. The compact checker
recomputes aggregate statistics and paired intervals from preserved derived counts; this is
not independent confirmation of the original AWS instrumentation.

## Editorial flags—not silently changed

- In the abstract, “all retrieval implementations produced exact results” should specify
  **completed** runs; 15 of 215 memory-capped arm attempts were killed.
- The abstract's estimated **$7.28** includes an independently unverified approximately
  $0.03 preflight. The three campaign estimates themselves sum to approximately **$7.25**.
- The manuscript calls the 200 HOLD-null windows “independent.” HOLD-null is separate from
  calibration, but the windows reuse one HOLD day and are not independent future-day samples.
- The manuscript uses “peak job memory” for several standalone retrieval results. The plotted
  source is per-phase process **VmHWM**, not the job cgroup `memory.peak`; the figure and its
  adjacent text are labeled accordingly.
- Earlier figure placeholders for retrieval scaling, the refit memory trace and combined alarm
  behavior were removed from the main figure flow. Their existing label names remain in the
  relevant text; the latter two figure-number references were removed because no corresponding
  main-report figure is included. The scaling and alarm evidence is available as supplementary
  graphics; no unsupported refit-memory time series was invented.

The report's wording, typography, remaining numerical claims and any page-limit reduction need
the separate editorial pass. The published numerical correction ledger is
[`docs/results/report-evidence-corrections.md`](../docs/results/report-evidence-corrections.md).
