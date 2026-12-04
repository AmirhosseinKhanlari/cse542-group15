# `research/mse-evaluation`: offline batch-error prediction

**Independent, exploratory analysis.** Start from reviewed, corrected `main`, not the adaptive-PSI or
selective-familiarity branch. Question: does adding familiarity improve the *magnitude* of predicted
batch error beyond uncertainty and PSI, enough to justify its cost? AUROC assesses ranking against a binary
target and is unchanged by many transformations that change MSE. MSE complements, never replaces, the
[preregistered AUROC results](../results/05-psi-knn.md). The later [selective-familiarity review](https://github.com/AmirhosseinKhanlari/cse542-group15/blob/f5e3dd4d6deb23dec9516671e008e815c233124b/docs/results/selective-familiarity/final-review.md)
was formally **INCONCLUSIVE**, with no demonstrated practical increment over uncertainty; C was not run by gate.

After the correction merge, run `git fetch --no-tags origin main`, verify the reviewed correction is present
in `origin/main`, then `git worktree add --no-track -b research/mse-evaluation ../cse542-mse-evaluation origin/main`.
Record base SHA; freeze the design below in `configs/research/mse-evaluation/analysis.yaml` after Opus signs off.
Use the root `uv.lock` analysis environment. No new monitor, FAISS index, RF classifier or AWS resources required.

## Inputs: no new inference needed

Use `experiments/final_psi_knn.py` (`find_cells`, `batch_table`, `lodo_ols`, `auroc`) as the compatibility
reference. Map the six verified passive Rk cells by workload ID via the [exact S3 attempt list](../results/cse542-s3-artifact-manifest.md).
S0 repeat 0 uses workload `1a1109…`, **not** E5 S0 `66b484…`; S1 includes folds 0–4, including fold 2
(refusal applied to alarm-triggered refits, not passive Rk). The review found all six `run.json`, `events.jsonl`,
`evaluation_batches.npz` and `familiarity_d1.npy` in the final collection, verified their attempt digests,
and checked batch order, row totals and seven day segments. All six workload-keyed CAL q99 JSONs are in
`s3://cse542-g15/results/final-evaluation/v2/metadata/cal-d1/`. No missing input identified for this batch analysis.
Original CAL flow arrays/model binaries are not required to read a published q99. OOF predictions are not
in the aggregate CSVs: recompute inexpensive regressions, not AWS jobs.

- Join 1:1 on `(workload_id,t)` in recorded order. Require unique batch indices, nonzero evaluation denominator
  for included batches, aligned day, finite signals and `0 ≤ evaluation_correct ≤ evaluation_rows ≤ rows`.
  Join d1 slices by cumulative **all-row** batch counts; use valid `d1 >= 0` for the share strictly above
  `cal_all_flows.d1_q99`. Validate against `psi_knn_cal_d1.csv` and the input manifests. Report excluded
  batches/rows and reasons; use the same eligible batches for all paired models.
- Regression target `y_t = 1 − evaluation_correct_t / evaluation_rows_t` (evaluation-only flows; one equally
  weighted observation per batch). Predictions estimate same-batch error retrospectively; this is not forecasting
  future error or a deployable online calibration study. Never feed errors, labels, day/onset or row IDs into X.

## Protocol to freeze before computing MSE

Use a new driver, e.g. `experiments/mse_evaluation.py --collection DIR --cal-d1 DIR --out NEW_DIR`. Specify
commit/config hashes and bootstrap seed in a new analysis register, without editing the final register. The
published additive OLS already has known results; the review recomputed these from its OOF R² values:

| Workload | OOF R²: uncertainty | OOF R²: PSI + uncertainty | OOF R²: full | MSE change, full vs PSI + uncertainty |
|---|---:|---:|---:|---:|
| S0 | 0.172 | 0.158 | 0.173 | −1.8% |
| S1 fold 0 | 0.562 | 0.787 | 0.797 | −4.9% |
| S1 fold 1 | 0.622 | 0.847 | 0.855 | −5.3% |
| S1 fold 2 | 0.168 | −3.397 | −2.780 | −14.0% |
| S1 fold 3 | 0.064 | −0.143 | −0.375 | +20.3% |
| S1 fold 4 | −0.061 | −0.539 | −0.592 | +3.4% |

MSE change is computed as `(1−R²_full)/(1−R²_PSI+uncertainty)−1`. Thus the additive OLS result misses the
5% rule on S0, and only 3/5 S1 folds improve versus PSI+uncertainty (4/5 are required). Treat additive OLS
as a parity check, **not a new discovery**. Only the interaction and shallow-forest fits are new tests of
nonlinearity. Keep thresholds below unchanged regardless of this known result.

Fit OLS with intercept separately within each workload, holding out each of the original seven STREAM days.
Reuse the original fold-local standardization (zero-variance scale 1) and linear estimator. No global scaling,
imputation, feature selection or tuning. For every model report primary raw predictions **and always report a
sensitivity clipped to `[0,1]`**; show MSE, RMSE, MAE and AUROC for both, using the same OOF rows. Only the
unclipped metrics determine the prespecified effect criteria; do not select a clipping rule by results.

| Model | Inputs |
|---|---|
| Constant control | Mean error of the six training days' eligible batches (recomputed per fold) |
| Uncertainty alone | `uncertain` (share below confidence threshold) |
| PSI + uncertainty | `uncertain, psi_k, psi_mean, psi_max` |
| kNN + uncertainty | `uncertain, knn_d1_mean, knn_d1_p90, d1_share_above_cal_q99` |
| PSI + kNN + uncertainty | Union of the above |

### Does the additive model miss nonlinear familiarity effects?

Cross **all four nonconstant input sets above** with these three regression families (12 cells/workload,
same seven splits and eligible rows; one training-mean control). Preserve the three original no-uncertainty
OLS fits as secondary parity checks. No search or post-hoc model selection:

| Estimator | Fixed specification | What it tests |
|---|---|---|
| Ordinary linear | Original `lodo_ols`, intercept, train-standardized features | Additive linear association |
| Interaction linear | Standardize original columns on six training days; add every distinct pair product `z_i*z_j`, retaining main effects. No squares, higher orders or selection. Fit OLS with intercept via `numpy.linalg.lstsq(..., rcond=None)`; report rank. | Does familiarity's association with error depend on PSI or uncertainty? With one feature this must equal ordinary OLS. |
| Shallow forest | `sklearn.ensemble.RandomForestRegressor(n_estimators=64, max_depth=3, min_samples_leaf=32, max_features=1.0, bootstrap=True, criterion="squared_error", random_state=42, n_jobs=1)` on unscaled inputs. No tuning, feature selection or early stopping. | Threshold and non-additive effects; identical tree capacity with/without familiarity |

Compute all metrics below on the **same held-out predictions** for each estimator. Within family let
`D = MSE(full) − MSE(PSI + uncertainty)`; also report kNN + uncertainty minus uncertainty alone and full
minus uncertainty alone. Negative favors familiarity. A better full forest than full OLS alone does not show
that linearity hid a familiarity effect. Compare `D_interaction − D_OLS` and `D_forest − D_OLS` on paired
batches (negative favors a larger nonlinear familiarity increment); likewise report each no-kNN nonlinear
control vs no-kNN OLS. Record all comparisons, including nulls, with seed 0 for resampling.

1. Save one held-out prediction per eligible batch/model, with scenario, fold, held-out day, batch, eval count,
   observed error, prediction and squared/absolute residual. Record train/test day IDs and fold-local transform.
   Report pooled batch-weighted MSE = mean squared residual, RMSE = √MSE (error-rate units), MAE, and OOF R²
   as a consistency check. Give per-day metrics and paired ΔMSE, plus equal-day summary as a sensitivity.
   Keep distinct workloads separate; give all five S1 fold effects alongside their mean.
2. For AUROC alone reproduce the original **evaluation** labels: worst-decile evaluation-error batches on S0
   using the original quantile convention; S1 post-onset indicator from the spec. Rank the same OOF error
   predictions. Onset and quantile labels are not regression targets or features. Single-class AUROC is
   undefined; record NA and valid resample count. Compare to `psi_knn_batch.csv` and `psi_knn_contrast.csv`
   before interpreting MSE. Preserve preregistered S0 +0.023 and S1 +0.007 contrasts and their intervals.
3. Report uncertainty for *paired* differences: resample whole day blocks with replacement using identical
   indices for all models (1,000 draws, fixed seed), report percentile intervals conditional on fitted OOF
   predictions and leave-one-day-out sensitivity. Seven day clusters give weak precision. When summarizing S1,
   keep shared calendar days aligned; within each draw compute each fold's metric first, then the unweighted
   five-fold mean (including for the practical-effect rule). Report per-fold effects, range and sensitivity to omitting a fold.
   Don't pool batches, folds or three replicated campaigns as independent weeks. Indicate heterogeneity,
   multiplicity of secondary comparisons and that the already examined week is exploratory.
4. Separate offline extraction time, estimator fit time, held-out prediction time/batch, serialized estimator
   size and peak RSS from the **online feature acquisition** cost.
   Report CPU/wall time, bytes and hardware; pair with recorded R0/Rk E4 throughput, latency, memory and REF
   size (160K S0; 20K S1). The observed ≈30× S0 throughput penalty is not the cost of an OLS prediction.

## Validation and decision

Test a hand-computed residual fixture, constant and singular predictors, no valid d1, missing CAL q99,
zero evaluation rows, shuffled/duplicate batch IDs, mismatched lengths/hashes, single-class AUROC and seven
disjoint out-of-fold assignments. Perturb one held-out day's targets: its own predictions and preprocessing
must not change. Verify numeric parity with published OOF R²/AUROC (to CSV precision), identical input row
sets across contrasts and deterministic bootstrap output. Write outputs to a fresh directory, never into the
original `tables/`; record source cells, versioned manifest and skipped inputs. Add `tests/test_mse_evaluation.py`:
verify the interaction column count/order and train-only statistics on a toy two-day fixture; one-feature
interaction parity; forest depth/leaf bounds, deterministic seed and identical held-out IDs for all families.

**Decision rule (Opus-approved; freeze verbatim in the register).** To call a familiarity-enhanced full model
meaningfully better in a workload/scenario, it must satisfy *all* of the following on raw OOF predictions:
(1) full beats PSI + uncertainty by ≥5% pooled batch-weighted MSE; (2) paired 95% day-block interval for
`D = MSE(full)−MSE(PSI+uncertainty)` excludes zero favorably; (3) per-day ΔMSE favors full on ≥5/7 S0
days, or for S1 the per-fold ΔMSE is favorable on ≥4/5 folds (also report the unweighted five-fold mean);
and (4) full also has lower pooled MSE than both uncertainty alone and the training-fold constant-mean
baseline, computed separately within each workload. S1 folds remain separate workloads; do not aggregate their batches to manufacture pooled improvement.
Always show `[0,1]`-clipped sensitivity for every model, but clipping cannot rescue a failed raw-prediction rule.

Only declare **meaningful nonlinear familiarity improvement** if an interaction or forest full model first
passes every criterion above, **and** its paired difference-in-differences versus additive OLS
(`D_nonlinear − D_OLS`) has a day-block 95% interval wholly below zero. This prevents a favorable difference
from an OLS comparator that is itself worse than the constant. Show both contrasts separately and the
no-familiarity control; otherwise call it null or inconclusive. The uncertainty/constant checks prevent
mistaking repair of a poor PSI+uncertainty baseline for kNN value. Do not change these rules after seeing fits.
None of the exploratory results licenses a detector or online trial. Reject an **online** recommendation if added feature collection
and scoring reduce baseline throughput by >10%; a meaningful offline improvement can still be reported.
Run sequentially on one CPU worker, ≤4 GiB process RSS, ≤2 CPU-hours for the full offline matrix; stop rather
than increasing depth, trying seeds or dropping difficult folds. Write to `results/research/mse-evaluation/<run-id>/`;
proposed S3 root `s3://cse542-g15/results/research/mse-evaluation/`. Commit the register before fitting;
publish the validated, immutable evidence manifest and URI explicitly, separately from the Git push.

Stop on failed parity, leakage, missing artifacts or insufficient support. For a missing input name the S3
URI, workload, hash/field and failed validation; attempt verified archival recovery first. Any rerun requires
a separate scope, cost and approval. A lower nominal MSE without meaningful, stable improvement or an
acceptable acquisition cost does not justify kNN optimization. Report negative or inconclusive results.
Only after both independent evaluations may a separate Phase 4 be considered. Use the
[shared provenance and publication contract](../reviews/correction-ledger.md#future-work-and-publication-boundary).
