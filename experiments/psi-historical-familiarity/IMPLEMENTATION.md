# Implementation (state on 2026-11-28)

**Reused unchanged:**
- `mantis_bench build|appmax|query` and `IndexView` (plain layout, token grouping; no RRR);
- `hsim.similarity.RustBackend` (process wrapper);
- `drift_detection.drift_psi`: `fit_reference`, `bin_indices`, `psi_from_bins`, `calibrate`, `alarms`;
- the M2 sampler internals in `experiments/cesnet_tls22_prepare.py`;
- the M4-Q NumPy oracle `distance_histogram`.

**Not touched:** RF, the validation gate, AWS code, RRR, `knn.rs`, `mantis_bench.rs` and every shared library file.

## Files (protocol v2, implemented and run)

| Path | Contents |
| --- | --- |
| `rust/flow_index/tests/familiarity_d1.rs` | Exactness of appmax-derived d1 against brute force and the existing histogram and k-stop paths (3/3) |
| `fam/familiarity.py` | `d1_from_appmax`; statuses; `apply_radius`; oracle; length bands; band τ; `unfamiliar`; `summarize_batch`; `topk_from_cells`; `Familiarity` (build or reuse; `d1` via appmax; `mean_topk` via `mantis_bench query --cells`, config k:F) |
| `fam/psi_bridge.py` | PSI reference from H bins; batch PSI; deployed PSI-only calibration and alarm; K; per-flow `marginal_surprise` (S_NB); `batch_marginal_surprise` (from bin counts, so exactly permutation-invariant) |
| `fam/metrics.py` | Mid-rank AUROC; `StratifiedAUC` (weighted Mann–Whitney pooled within strata, O(n) per bootstrap replicate); `cluster_weights` (app and day bootstraps); matched-rate threshold; Wilson |
| `fam/scenarios.py` | Column shuffle (returns permutations); equal-length PPI-block shuffle; composition tempering; injection |
| `fam/data.py` | W-41 restage (M2 hash ranks); `holdout_folds`; v2 `assign_roles`; strict per-fold edge refit and binning; bit-for-bit cross-checks against the staged M2 matrices |
| `scripts/run_pilot.py` | `restage`, `prepare`, `score`, `gate` (frozen `GATE`), `batches` (gate-dependent) |
| `scripts/oracle_d1_probe.py`, `scripts/padding_diagnostic.py` | Read-only, label-free diagnostics |
| `tests/test_fam.py` | 28 focused tests (4 need `FAM_RUST_BIN`) |
| `evidence/pilot_100k_20261128/` | Summaries of every stage plus SHA-256 of the raw outputs |

## Reproduction

```sh
(cd rust/flow_index && cargo test --release --locked --offline --test familiarity_d1)
B=$PWD/rust/flow_index/target/release/mantis_bench
FAM_RUST_BIN=$B python -m unittest discover -s experiments/psi-historical-familiarity/tests

D=~/data/cesnet-tls22; F=$D/familiarity_NEW; R=experiments/psi-historical-familiarity/scripts/run_pilot.py
python $R restage --raw $D/raw/CESNET-TLS22-XS.h5 --rows 70000 --out $F/w41_70k
python $R prepare --sample $D/runs/m2_sample --w41 $F/w41_70k --stage $D/runs/m2_stage \
                  --orig-edges $D/runs/m2_edges/edges.json --h-rows 100000 --out $F/prep_100k
python $R score   --prepared $F/prep_100k --rust-bin $B --out $F/score_100k
python $R gate    --prepared $F/prep_100k --scores $F/score_100k --out $F/gate_100k.json
python $R batches --prepared $F/prep_100k --scores $F/score_100k --gate $F/gate_100k.json --rust-bin $B --out $F/batches_100k
```

The environment is `experiments/requirements-flow-retrieval.txt` plus PyTables (for `restage`); a venv, not
system Python. Each stage refuses an existing output path. Seeds are fixed: holdout 20261128, gate bootstrap
20261128 / 20261129, batches 20261129.
