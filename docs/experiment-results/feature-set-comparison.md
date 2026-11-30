# Feature-set comparison results

Results of the [feature-set comparison](../developer/feature-set-comparison.md): nine published flow features against the saved 57-feature Random Forest, at the same 10% benign false-positive budget on validation, scored on the existing 130,000-flow Step 1 replay plan. Add a new dated section for each run; do not overwrite earlier ones. All results are **exploratory**: the replay has been examined before.

## 2026-11-21: implemented, not yet measured

**No real-data result exists yet.** The experiment was implemented in a checkout without its inputs:

- `data-cleaning/output/flows_sorted.parquet` (Git-ignored);
- `results/app_disjoint.joblib`, the saved 57-feature forest (Git-ignored);
- `results/update_comparison_20261120_final/`, the Step 1 run whose replay plan is scored (Git-ignored).

So the comparison table, the validation counts (packages and flows kept by class) and the frozen thresholds are **not known yet**. Nothing below is a measurement on the real data.

What was implemented and verified on synthetic data (`tests/test_feature_set_comparison.py`, `tests/test_feature_set_end_to_end.py`):

- the nine names match `FEATURE_COLUMNS` exactly, and any renamed, wrong-case, padded, repeated or missing name fails without substitution;
- the threshold rule: highest recall within the budget under P > threshold, distinct cutoffs plus a no-flags option, exact tie-breaks and budget boundary, checked against brute force;
- flipping every replay label leaves `thresholds.json` identical, and the thresholds are frozen before the replay is loaded;
- end to end, against a real Step 1 run on synthetic data:
  - plan provenance, row order, rebuild and package checks pass;
  - the historical forest reproduces Step 1's keep result batch by batch;
  - refitting the 57-feature forest on the same rows reproduces it bitwise;
  - only training, validation and replay captures are read;
  - a rerun gives identical results;
  - a wrong expected keep baseline stops the run before any output is written.

The nine features were checked against the public repository's README at commit `bc381827d7a5e248689cf75d7a6b4f1737e2b5bc` (fetched 2026-11-21). Its `RandomForest.py` trains on the first nine columns of its prepared CSV.

### To produce the result

On a machine with the inputs above, from a clean commit:

```sh
python3 -m experiments.feature_set_comparison --config configs/feature_set_comparison.yaml \
  --output results/feature_set_comparison_<date>
```

Then add a dated section here containing:

- the report's table (three rows; the primary comparison is row 2 against row 3);
- the validation packages and flows kept by class;
- both thresholds and the differences with their package-resampled CIs;
- the verdict. Call it a tradeoff if the forest that catches more adware also flags materially more benign replay flows;
- the plain-language answer: at a 10% validation false-positive budget, which forest caught more adware on replay, and how many benign flows each flagged.

If the run stops with `HistoricalBaselineMismatch`, the saved forest at 0.20 did not reproduce TN=67,039, FP=40,078, FN=7,059, TP=15,824 on the plan. Investigate the cause (inputs, library versions, plan) before interpreting anything. If the answer carries a refit caution, the saved and refitted 57-feature forests differ, and the comparison may include a library or setup difference.
