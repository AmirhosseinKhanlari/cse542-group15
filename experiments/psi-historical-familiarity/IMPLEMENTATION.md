# Implementation (state on 2026-11-28)

**Reused unchanged:**
- `mantis_bench build|appmax|query` and `IndexView` (plain layout, token grouping; no RRR);
- `hsim.similarity.RustBackend` (process wrapper);
- `drift_detection.drift_psi`: `fit_reference`, `bin_indices`, `psi_from_bins`, `calibrate`, `alarms`;
- the M2 sampler internals in `experiments/cesnet_tls22_prepare.py`;
- the M4-Q NumPy oracle `distance_histogram`.

**Not touched:** RF, the validation gate, AWS code, RRR, `knn.rs`, `mantis_bench.rs` and every shared library file.

## Files

| Path | Contents | State |
| --- | --- | --- |
| `rust/flow_index/tests/familiarity_d1.rs` | Exactness of appmax-derived d1 against brute force and the existing histogram and k-stop paths | Passing (3/3) |
| `fam/familiarity.py` | `d1_from_appmax`; `NO_VALID`/`NO_NEIGHBOR` statuses; `apply_radius`; oracle; length bands; band τ; `unfamiliar`; `summarize_batch` (mean, median, p90, max, count and share above τ, no-neighbour count); `Familiarity` (build or reuse an index; d1 per batch) | Tested |
| `fam/psi_bridge.py` | PSI reference from H bins; batch PSI; the deployed PSI-only calibration and alarm; statistic K | Tested |
| `fam/scenarios.py` | Column shuffle (returns permutations); length-conditioned PPI-block shuffle; composition tempering; injection | Tested |
| `fam/metrics.py` | Mid-rank AUROC; FPR at a TPR; app-cluster bootstrap; matched-rate threshold; Wilson interval | Tested |
| `fam/data.py` | W-41 restage (same keyed hash ranks as M2); holdout draw; role assignment; strict edge refit; binning; bit-for-bit cross-checks against the staged M2 matrices | Role logic implements **v1**; needs v2 |
| `scripts/run_pilot.py` | v1 runner (score, gate, batches) | **Refuses to run** (v1 superseded) |
| `scripts/oracle_d1_probe.py`, `scripts/padding_diagnostic.py` | Read-only, label-free diagnostics | Run; see RESULTS.md |
| `tests/test_fam.py` | 23 focused tests (2 need `FAM_RUST_BIN`) | Passing |

## Changes required for protocol v2 (no Rust change)

1. `data.assign_roles`: H days {4, 5, 6, 9}, C1 {7, 10}, C2 {8}; edge fit on H days; C1 and C2 subsampled to ≤ 20,000 rows.
2. `data.holdout_folds`: 5 category-stratified round-robin folds; per-fold edge refit and binning.
3. Scores: S_NB from the per-fold PSI reference; mean top-10 from `mantis_bench query --cells` (config `10:F`,
   `--warmup 0 --singles 0`), checked against the oracle.
4. `metrics`: WL-AUROC (pooled within exact length), app-weighted AUROC, fold-preserving app bootstrap, day-block bootstrap.
5. Gate v2 with three outcomes (PLAN §7).
6. Batch track with natural consecutive same-day batches, paired contamination and paired batch AUROC.
7. E = 70,000 rows (restage).

## Reproduction (current state)

```sh
# Builds and tests (run in this worktree)
(cd rust/flow_index && cargo test --release --locked --offline --test familiarity_d1)
B=$PWD/rust/flow_index/target/release/mantis_bench
FAM_RUST_BIN=$B python -m unittest discover -s experiments/psi-historical-familiarity/tests

# Diagnostics (read-only; outputs must be new paths)
D=~/data/cesnet-tls22; O=$D/familiarity/diagnostics_NEW
python -I experiments/psi-historical-familiarity/scripts/oracle_d1_probe.py --data $D
python -I experiments/psi-historical-familiarity/scripts/padding_diagnostic.py audit --out $O/padding_audit.json
python -I experiments/psi-historical-familiarity/scripts/padding_diagnostic.py distances --out $O/distances_30k.json
```

The Python environment needs `experiments/requirements-flow-retrieval.txt`. `restage` also needs PyTables,
which the current environment does not have.
