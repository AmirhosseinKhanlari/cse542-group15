# Exploratory batch-error MSE and nonlinear familiarity evaluation

**Conclusion:** no estimator/predictor set met the frozen criteria for a practically meaningful familiarity benefit.
The ordinary additive OLS reproduction matched the published AUROC/R² values to floating-point precision. Interaction
OLS was unstable on several folds before clipping; shallow Random Forest was more stable but adding familiarity did
not deliver the required MSE gain over the same estimator without familiarity. This is exploratory one-week evidence,
not a replacement for the preregistered AUROC endpoint and not evidence for an online detector.

## Frozen protocol and data

The branch is `research/mse-evaluation`, independently based on corrected-main merge `28e14cd`. The protocol was
committed **before model fitting** as [`analysis.yaml`](../../configs/research/mse-evaluation/analysis.yaml)
(commit `16f3e59`, SHA-256 `3161d40cb8bf9fa6f31da44380c2bf4d58f62a716f75c9f26a220e8067fb3346`).
The implementation commit was `67f341bde933f204362ba06979f9b4b9aa24bac4`.
The reviewed handoff carried the known additive OLS table before fitting; the initial YAML froze its parity
check and acceptance rules but did not duplicate those numeric rows. To preserve that original protocol rather
than rewrite history, [`analysis-addendum.yaml`](../../configs/research/mse-evaluation/analysis-addendum.yaml)
records the pre-existing OLS numbers as a **post-run, non-protocol provenance addendum**. No threshold or
model choice was changed in response.

- Source: six passive Rk records and six existing CAL d1-q99 JSONs, listed with attempt-manifest and input hashes
  in the protocol. Local source was `../cse542-final-integration/results/final-evaluation/{collected,cal-d1}`;
  source packages are `s3://cse542-g15/results/final-evaluation/v2/` and raw attempts
  `s3://cse542-g15/results/pipeline_runner/`. All six cell IDs, 30 pinned input hashes and attempt manifests
  matched before fitting.
- S0 is workload `1a1109…` (2,003 batches); S1 folds 0–4 are five separate workloads (2,002–2,004 batches).
  Fold 2 is included because its **passive Rk** record exists; the active retraining refusal does not remove it.
  Every workload has seven day segments. The join, batch order, all-row d1 offsets, evaluation denominators,
  row IDs and d1 validity checks were enforced before model fitting.
- Target: same-batch evaluation-only error rate. Regression is retrospective and equally weights eligible
  batches; it is not future error forecasting. Predictor sets were uncertainty alone; PSI + uncertainty;
  kNN familiarity + uncertainty; and PSI + kNN + uncertainty. Constant mean is refit on the six training days
  in every LODO split.
- Same seven leave-one-day-out partitions for all models; standardization uses only the six training days.
  Estimators were fixed additive OLS, OLS with all pairwise standardized feature products (no squares/search),
  and a 64-tree, depth-3, 32-leaf Random Forest (seed 42, one worker). Each was evaluated with and without
  kNN. No hyperparameter search or AWS resources.
- Metrics are OOF MSE, RMSE, MAE, R² and AUROC. Each model has raw and `[0,1]`-clipped results; **only raw**
  errors determine acceptance. Paired 95% percentile intervals use 1,000 shared day-block bootstrap draws
  (seed 0), conditional on the fitted OOF predictions. S1 summaries are equal-fold means with the same
  resampled calendar-day blocks; per-fold and leave-one-fold-out results remain available. This does not
  treat five folds or seven days as independent weeks.

## Additive OLS: parity check, not a new finding

MSE change is `(MSE_full/MSE_PSI+uncertainty)−1`; negative is favorable. These are the already known OOF R²
results expressed as an MSE ratio. The full model must also beat uncertainty alone and the training-fold mean,
not just PSI + uncertainty.

| Workload | OOF R²: uncertainty | OOF R²: PSI + uncertainty | OOF R²: full | MSE change, full vs PSI + uncertainty | MSE rule |
|---|---:|---:|---:|---:|---|
| S0 | 0.172 | 0.158 | 0.173 | −1.8% | Fails ≥5% |
| S1 fold 0 | 0.562 | 0.787 | 0.797 | −4.9% | Fails ≥5%; CI includes 0 |
| S1 fold 1 | 0.622 | 0.847 | 0.855 | −5.3% | CI includes 0; S1 consistency also fails |
| S1 fold 2 | 0.168 | −3.397 | −2.780 | −14.0% | Full still loses to uncertainty and constant |
| S1 fold 3 | 0.064 | −0.143 | −0.375 | +20.3% | MSE worsens; full loses to uncertainty and constant |
| S1 fold 4 | −0.061 | −0.539 | −0.592 | +3.4% | MSE worsens; full loses to uncertainty and constant |

Only three of five S1 folds have lower additive full-model MSE than PSI + uncertainty (four are required).
The S0 result also misses the 5% practical threshold. The original additive AUROC parity checks passed: all
48 published OOF R²/AUROC values (six workloads × four model sets × two metrics) differed by at most
`4.3×10⁻¹⁵`, well within the frozen `5×10⁻⁷` tolerance. The preregistered AUROC results remain the
source of record: S0 +0.023 [0.008, 0.042] and S1 +0.007 [−0.0001, 0.015] for PSI + kNN versus PSI with
uncertainty. This extension also computes paired day-block AUROC intervals conditional on the fitted OOF
predictions; these use the MSE extension's resampling scheme and do not replace the original preregistered
intervals. MSE does not replace the preregistered endpoint.

## New estimators and decision rule

The **same frozen full practical-effect rule** applied in every workload: ≥5% raw pooled-MSE reduction vs the
same estimator's PSI + uncertainty model; paired day-block 95% interval wholly favorable; per-day S0 gain on
at least 5/7 days or favorable S1 per-fold direction on at least 4/5 folds; and lower full-model pooled MSE
than both uncertainty alone and the fold-trained constant. S1 comparisons remain per-fold. A nonlinear
familiarity claim additionally requires the paired difference-in-differences `(D_nonlinear − D_OLS)` interval
wholly below zero. No threshold was tuned after seeing outcomes.

| Result | Finding |
|---|---|
| Strict practical rule | **0 of 18** workload × estimator full-model rows passed (six workloads × three estimator families). |
| Nonlinear familiarity rule | **0 of 12** interaction/forest workload rows passed the full rule plus favorable difference-in-differences. |
| S0 additive OLS | Full MSE 0.0006855 vs 0.0006981 (PSI + uncertainty), a 1.8% gain; paired CI excludes zero, but effect is below 5%. It is 0.2% lower than uncertainty alone. |
| S0 interaction OLS | Full MSE 0.0006927 vs 0.0007007 (1.1%); worse than uncertainty alone. Difference-in-differences vs additive OLS is **unfavorable**, +`4.55×10⁻⁶` [3.43×10⁻⁷, `8.42×10⁻⁶`]. |
| S0 shallow RF | Full MSE 0.0006993 vs 0.0006979 (0.2% worse); AUROC is also lower than additive full OLS (0.627 vs 0.684). No practical familiarity increment. |
| S1 additive OLS | Equal-fold `ΔMSE(full−PSI+uncertainty)` = −0.000295 [−0.001174, +0.000515], favorable direction in 3/5 folds; full MSE is higher than uncertainty alone on the equal-fold mean. |
| S1 interaction OLS | Equal-fold full contrast is very imprecise [−2.380, +0.046] and the difference-in-differences interval crosses zero [−2.379, +0.045]. Raw errors are highly unstable in folds 2–4 (full MSE 0.253, 0.390 and 0.469). |
| S1 shallow RF | Full vs PSI + uncertainty ranges from about 2.2% better to 1.2% worse across folds; the equal-fold difference interval crosses zero [−`6.01×10⁻⁵`, +`4.88×10⁻⁵`]. Full is lower than uncertainty and constant on some comparisons, but not enough vs its matched PSI + uncertainty control. Difference-in-differences crosses zero [−`4.74×10⁻⁴`, +`1.15×10⁻³`]. |

The clipped sensitivity can look substantially better when raw interaction OLS extrapolates outside the error-rate
range: on S1 fold 2, full interaction-OLS MSE changes from 0.253 raw to 0.00182 clipped; on fold 3 from 0.390
to 0.00136, and fold 4 from 0.469 to 0.00151. Clipping is shown for every model, but cannot rescue a failed
raw-prediction acceptance rule. The same clipping collapses outliers rather than demonstrating a stable
calibrated predictor. Shallow RF avoids such extreme extrapolation by construction, but does not show a
meaningful familiarity increment over its matched no-kNN baseline.

## Reproducibility, compute and artifacts

The run produced 156,247 OOF batch/model prediction records; `metrics.csv` has 156 raw/clipped metric rows,
`daily_metrics.csv` 1,092 rows, paired contrasts 450 rows, nonlinear differences 60 rows and S1 equal-fold
comparisons 85 rows. All output hashes are recorded in the committed evidence package. The 34 MiB source
`predictions.csv` is stored there as deterministic gzip; its decompressed SHA-256 matches the original run
manifest. No result was uploaded to S3.

Execution on macOS 15.8.3 arm64, Python 3.12.0, NumPy 1.26.4 and scikit-learn 1.7.2 took 1,059 s wall / 1,066 s
process CPU, with 328,056,832 bytes peak RSS—within the frozen single-worker, 4 GiB, 2-hour budget. The 504
fold-estimator fits include 168 RF fits; aggregate estimator fit time was 9.46 s for RF, 0.053 s for interaction
OLS and 0.010 s for additive OLS. The remaining runtime was input/validation, paired day-block bootstrap and
report generation; prediction cost per held-out batch, serialized model bytes and per-fold times are in
[`evidence/timings.csv`](mse-evaluation/evidence/timings.csv). This is **offline regression cost**. It does not
remove or estimate the existing ≈30× Rk feature-acquisition throughput penalty.

- [Full frozen protocol and input hashes](../../configs/research/mse-evaluation/analysis.yaml)
- [Implementation](../../experiments/mse_evaluation.py) and [unit tests](../../tests/test_mse_evaluation.py)
- [Predictions, metrics, comparisons, decisions, timing and checksums](mse-evaluation/evidence/)
- The exploratory Rk values add no justification for kNN optimization or an online trial; outcomes remain
  negative/inconclusive under the prespecified criteria. Further work needs independent days and separate review.
