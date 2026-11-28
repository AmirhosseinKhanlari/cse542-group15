# Implementation notes

This page describes what the code does. The frozen decisions (P1–P16) are in [the plan](../../docs/plans/offline-historical-similarity.md).

## Data and isolation

- **Loading.** `hsim.data.load_flows` streams `flows_sorted.parquet` in 10,000-row batches and keeps the rows of the requested captures in **file order**, as `pipeline.app_partitioning.app_batches` does. Features become float32 in `FEATURE_COLUMNS` order, the same conversion as `BaselineClassifier._features`.
  - The flow ID is the row position in the file, so it is stable across runs and independent of the split.
  - Before reading, the loader calls `pipeline.reserve.check_not_reserved` on the requested captures. Reserved final-test captures are refused, and `hsim.guard` refuses to run at all if `CSE542_ALLOW_FINAL_TEST` is set.
- **Folds** (`hsim.folds`):
  - Package-grouped, class-stratified round-robin over `sha256(seed:package)`; inner folds use the same rule inside each outer-training set.
  - `hsim.pipeline.fold_specs` produces 20 inner and 5 outer fold specifications.
  - `check_isolation` asserts, for every fold and every reference variant, that the reference apps are exactly the RF training apps and that no query app or package is among them. It runs inside `run_fold`, so a violation stops the run.
- **Pilot queries** (`sample_queries`):
  - Class allocation is proportional to the fold's class flow shares, then equal per app with leftovers redistributed, and within an app the flows with the smallest `sha256` key.
  - The design weight `n_app / n_sampled_app` makes weighted flow metrics estimate the held-out population. Unweighted metrics would over-represent small apps.

## RF (`hsim.rf`)

- **Baseline:** `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=4)`; every other option is the scikit-learn 1.7.2 default.
- **App-weighted control:**
  - `sample_weight = (1/n_app) / mean(1/n_app)`, with `max_samples = n_train` (int).
  - In 1.7.2 each tree draws `n_train` bootstrap indices uniformly with its own seed, ignoring weights, then uses `weight × draw count`. The weighted and unweighted forests therefore see the same bootstrap indices, and only the weighting differs.
  - Phase 0 checks this on a small forest (`sklearn_behaviour` in `phase0_baseline.py`).

## Reference and similarity

- **Quantization** (`hsim.reference.Quantizer`): `drift_psi.fit_reference` decile edges fitted on the fold's reference flows (the RF training flows), and `bin_indices` for reference and queries. Constant features are dropped, NaN/inf becomes −1, and bins are stored as int8. The Android training data has no non-finite values (Phase 0), so the real references are complete.
- **Dedup:** `distinct_vectors` sorts rows lexicographically and by app, then drops exact duplicate `(app, vector)` rows. The result doesn't depend on the input row order.
- **Cap:** `cap_rule` computes C = ⌊Q₀.₁₀(d_a)⌋ (at least 1) from the fold reference's distinct counts.
  - `select_capped` keeps the C vectors with the smallest `sha256(seed|app_id|vector bytes)`, which is order-independent and app-specific.
  - Apps with fewer than C distinct vectors are ineligible: they get zero rows, a NaN score and no support count.
- **Exact per-app maxima:**
  - **Oracle:** `per_app_max_numpy` computes M and V per (query, row) feature by feature, then `S = M/V` and `maximum.reduceat` over each app's rows. It is missing-aware.
  - **Rust:** `IndexView::app_max_batched` in `rust/flow_index/src/mantis.rs`. For each query, the posting bitmaps of the query's tokens are summed into bit-sliced counters per 1,024-row block (the existing `BlockCounter`), then `block_max` is applied with each overlapping app's row mask. **Every row is evaluated: no k-stop.**
    - The same code serves `Layout::Plain` (the uncompressed backend) and `Layout::Rrr` (the compressed one; RRR segments are decoded once per chunk per query batch).
    - The bitmap index requires complete references, so `S_a = maxM_a / valid(q)`.
  - `mantis_bench appmax` exposes the kernel, and `hsim.similarity.RustBackend` wraps `build` and `appmax` under macOS `/usr/bin/time -l` (per-process peak RSS).
- **Storage:** per fold, `OUT/folds/<fold>.npz` holds:
  - flow ID, app, label, design weight;
  - RF probabilities (and the app-weighted ones on outer folds);
  - per variant: reference app IDs, labels, eligibility, distinct counts and row counts, and uint8 maxima and valid counts (queries × apps).

  Scores are rebuilt as exact float64 ratios. Comparisons `S ≥ τ` use a 1e-9 tolerance, because ratios with V ≤ 57 differ by more than 3e-4 and a ratio such as 19/20 must count at τ = 0.95.

## Lift, combiners and controls

- **Lift** (`hsim.lift`):
  - `support` and `lift` implement P8 directly; zero support is forced to exactly 0.
  - `hits` precomputes the boolean (queries × apps) matrices per τ, so permutations only redo `hits @ labels`.
- **Combiners** (`hsim.combine`):
  - `SplineTransformer(degree=3, knots=6 uniform on [logit .005, logit .995], extrapolation='constant')` on the clipped RF logit. Extra features are standardized.
  - `LogisticRegression(C=1, lbfgs, max_iter=5000)`; a convergence warning is an error.
  - Fits use design weights normalized to mean 1.
  - `select_tau` minimizes the weighted grouped-CV log-loss of Model 2 over the 4 inner folds (ties to the larger τ).
- **Analysis** (`hsim.analysis.analyze`): for each outer fold, inner rows (cross-fitted: each inner fold scored by an RF and reference that excluded it) train τ and Models 0/1/2; outer rows are predicted once; metrics pool the 5 outer folds.
  - **Threshold control** (`metrics.matched_threshold`, `rescue`): uses only inner rows to set t'. Inner predictions of the combiners are in-sample on inner rows, and only thresholds are taken from them.
  - **Recall at matched FPR:** the inner FPR of RF@0.5 sets each model's threshold on inner rows.
  - **Permutation control:** reruns τ selection and the Model 2 fit on permuted reference-app labels, independently per fold reference, from the stored maxima.
  - **Bootstrap:** resamples held-out apps within class, keeping all of a drawn app's pilot rows and weights.

## Tests

| # | Test (`tests/test_hsim.py`, `rust/flow_index/tests/appmax.rs`) |
| --- | --- |
| 1 | `test_01_exact_categorical_similarity`: hand-computed M/V maxima |
| 2 | `test_02_missing_values`: varying V, all-missing rows and queries give NaN |
| 3 | `test_03_exact_dedup`: within-app duplicates removed, cross-app duplicates kept, order-independent |
| 4 | `test_04_deterministic_per_app_sampling`: order-independent, app- and seed-specific |
| 5 | `test_05_cap_behaviour`: quantile rule, ineligible apps get 0 rows, eligible apps exactly C |
| 6 | `test_06_*`: NumPy oracle and Rust against a pure-Python brute force; Rust `appmax.rs` against brute force (plain/RRR/classes, heap/mmap, batches 1–64, empty apps, multi-chunk) |
| 7 | `test_07_global_max_vs_brute_force` |
| 8 | `test_08_support_counts`, including exact-ratio thresholds |
| 9 | `test_09_lift_calculation` |
| 10 | `test_10_zero_match_lift_is_exactly_zero` |
| 11 | `test_11_prior_adjustment` |
| 12 | `test_12_reference_app_exclusion` (including a deliberately leaking reference that must fail) |
| 13 | `test_13_fold_rf_reference_identity` |
| 14 | `test_14_permutation_control` |
| 15 | `test_15_compressed_vs_uncompressed_and_17b_batches`: identical maxima, scores and lift for plain vs class-grouped RRR, and the oracle |
| 16 | `test_16_stable_flow_id_joins` |
| 17 | `test_17_deterministic_batch_output` (identical fold arrays across runs and `n_jobs`); batch-size invariance in 15 and `appmax.rs` |
