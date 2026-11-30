# Feature-set comparison: nine published features against 57

`experiments/feature_set_comparison.py` asks one question:

> At the same benign false-positive budget on validation, does a Random Forest on nine published flow features catch more adware than the saved 57-feature forest?

The experiment is separate from the drift detector and the update experiments. It changes only the feature columns, so it isolates the effect of the feature set. It is **exploratory**: the replay plan it scores has been examined before.

**Status (2026-11-21): implemented and tested on synthetic data, not yet run on the real data.** The checkout where it was written lacks the dataset, the saved forest and the Step 1 run. See [results](../experiment-results/feature-set-comparison.md).

## The two models

| | 57-feature forest | Nine-feature forest |
| --- | --- | --- |
| Model | The saved unweighted Random Forest (`results/app_disjoint.joblib`) | Trained by this experiment |
| Features | All 57 of `pipeline.partitioning.FEATURE_COLUMNS` | The nine below, in the same relative column order |
| Training rows | v3 training (579 captures), chronological | **The same rows, in the same order, with the same labels** |
| Hyperparameters | 100 trees, `random_state=42`, no class weights | `sklearn.base.clone` of the saved forest: identical |

The nine features come from the public CICAndMal2017 implementation [locnguyen21/Android-Malware-Dectection](https://github.com/locnguyen21/Android-Malware-Dectection) (README, "Choosing features below", commit `bc38182`):

`Total Length of Bwd Packets`, `Fwd Packet Length Std`, `Bwd Packet Length Min`, `Bwd Packet Length Std`, `Flow IAT Max`, `Fwd IAT Min`, `Init_Win_bytes_forward`, `Init_Win_bytes_backward`, `min_seg_size_forward`.

The list is attributed to that implementation only. It is **not** claimed to be the feature set behind the original CICAndMal2017 paper's reported results.

How "only the columns differ" is enforced:

- **Before training:** the saved forest must match the v3 training-group signature (`AppGroups.check_model`). It must be an unweighted `RandomForestClassifier` with 100 trees, `random_state=42`, and exactly the 57 allowlisted features. The loaded training rows must match its recorded training row count and training captures.
- **Feature names:** `pipeline.feature_sets.verify_feature_set` checks the nine names against the allowlist and the forest's features: exact, case-sensitive matches, no repeats, exactly nine. On a mismatch it raises `FeatureSetError` listing every problem. A close match is mentioned in the message but never used: no column is dropped or substituted. The config must list exactly `PUBLISHED_NINE`, and the column indices must increase, so the nine-feature matrix is the 57-feature matrix with columns deleted.
- **Training matrix:** the nine-feature matrix is a column slice of the 57-feature training matrix. That matrix is read with the same reader (`app_batches` over the training captures, file order) and the same float32 conversion as `BaselineClassifier.fit_batches`, which trained the saved forest.
- **Refit check** (`checks.baseline_refit`, on by default): the 57-feature forest is refitted the same way, and its validation scores are compared bitwise with the saved forest's. The check is advisory: the saved forest stays the baseline, as requested. If the scores differ, the plain-language answer carries a caution, because the comparison could then include a library or setup difference. `summary.json` records the outcome as `forest_9.fit_setup_reproduces_saved_forest`.
- **`n_jobs`** only sets how many cores fit and score. scikit-learn draws every tree's seed before fitting in parallel, and scoring adds tree outputs in tree order (`forest_probability`), so neither changes any score.
- **One known asymmetry:** `max_features='sqrt'` is the same setting for both forests, but it resolves to 7 features per split for 57 features and 3 for nine. That comes with changing the feature set. The summary records it.

## Thresholds: same budget, chosen on validation

- **Data:** v3 validation (121 captures), without the captures whose **package** also occurs in training (validation and training share 3 packages; see [app groups](../data/app-groups.md)). The summary reports packages, captures and flows kept and removed, by class.
- **Rule:** for each forest independently, the threshold with the **highest adware recall** subject to flagging **at most 10%** of benign validation flows. A flow is flagged when P(adware) > threshold (strict, as everywhere in the repository).
- **Candidates:** 0.0, every distinct validation score, and 1.0 (the no-flags option). With the strict rule the flagged set changes only at score values, so this covers every distinct cutoff. The chosen value is the lowest threshold of its interval; any threshold up to the next validation score (`next_higher_validation_score`) flags the same validation flows.
- **Ties:** lower benign false-positive rate, then higher threshold.
- **Exactness:** counts are integers and the budget is an exact fraction (`Fraction('0.1')`), so ties and the 10% boundary are exact.
- **Freeze:** both thresholds, with their validation counts, are written to `thresholds.json` before any replay row is loaded. Its hash is checked again after the replay evaluation. Neither threshold is ever adjusted on replay.

The historical 0.20 threshold is also evaluated on the same filtered validation, so its validation false-positive rate can be shown.

## Replay: the existing Step 1 plan

Both forests score identical rows: the 130,000-flow plan saved by the final [Step 1 run](update-comparison.md) (`results/update_comparison_20261120_final/replay_plan.npz`; 130 batches of normal, Selfmite and benign-shift traffic). The plan is read, never rebuilt for scoring. Before scoring, the experiment checks:

1. **Provenance:** the Step 1 `summary.json` records the same dataset, app groups (package identity) and saved-forest SHA-256 as the current inputs, and 130,000 flows in 130 batches. Its own inputs and classifier settings (`resolved_config.yaml`) match this experiment's base config.
2. **Row order and membership:** the plan's saved capture ID for every row equals the capture of that row in the freshly loaded v3 replay. No row repeats. Every capture is a v3 replay capture. No replay package occurs in training, validation, detector calibration, final test or excluded.
3. **Rebuild:** `build_plan` with the Step 1 run's resolved settings reproduces the saved rows, batch boundaries and phases exactly. The plan code is byte-identical to the code that produced that run (commit `fc55744`).
4. **Historical baseline:** the saved forest at 0.20 must reproduce the frozen keep baseline on this plan: TN=67,039, FP=40,078, FN=7,059, TP=15,824. It must also match Step 1's pooled keep result and every batch of `batches_keep.json`, which is a required input. If it does not, the run stops with `HistoricalBaselineMismatch` before writing any result, so the mismatch can be investigated first.

The run reads only the training, validation and replay groups. It never reads detector-calibration, excluded or final-test captures, and refuses to start if the final-test override (`CSE542_ALLOW_FINAL_TEST=1`) is set.

## Report

One table with three rows:

1. 57-feature forest at 0.20 (historical context);
2. 57-feature forest at its validation-selected cutoff;
3. nine-feature forest at its validation-selected cutoff.

**The primary comparison is row 2 against row 3.** Columns:

- threshold and validation benign false-positive rate;
- replay benign false-positive rate, with flagged / benign counts;
- precision and F1;
- recall on flows from adware-labelled captures, overall, for known families and for Selfmite;
- each of the two Selfmite captures, caught / flows.

Below the table, the differences between rows 3 and 2 on the same flows are given: recall overall, for known families and for Selfmite, and the benign false-positive rate. The 95% CIs resample packages. With fewer than 10 packages (always Selfmite), per-package values are listed instead (`update_strategies.clustered_difference`).

**The verdict** compares adware caught and benign flows flagged. If the forest that catches more adware also has a replay benign false-positive rate at least `comparison.material_benign_fpr_difference` higher (placeholder: 1 percentage point), the result is reported as a **tradeoff**, not a win.

## Run and test

```sh
python3 -m experiments.feature_set_comparison --output results/feature_set_comparison_<date>
scripts/feature_sets.sh                          # same, into a new dated folder
python3 -m experiments.feature_set_comparison --report-from results/feature_set_comparison_<date>   # reprint
python3 -m unittest tests.test_feature_set_comparison tests.test_feature_set_end_to_end
```

The run needs `data-cleaning/output/flows_sorted.parquet`, `results/app_disjoint.joblib`, `splits/app_groups_v3.json` and the Step 1 run directory (`step1_run.directory` in `configs/feature_set_comparison.yaml`) with its `replay_plan.npz`, `summary.json`, `resolved_config.yaml` and `batches_keep.json`. Nothing is cached: every run refits. It checks that they exist before creating any output. Expected cost on the real data:

- fitting one 100-tree forest on the training group: about 22 s on all cores of a 24-core machine. That is Step 1's full-retrain time for a fit of about the same size with 57 features; nine features should be faster;
- the refit check fits a second one;
- peak memory includes the 1.2 GB saved forest and the new forest(s).

The output directory must be new. It is written atomically as a [snapshot](caching.md) and contains:

- `config.yaml`, `base_config.yaml`, `resolved_config.yaml`;
- `thresholds.json`, the frozen thresholds and their validation counts (written before replay);
- `validation_scores.npz`, the filtered validation labels, captures and both forests' scores;
- `predictions.npz`, the plan rows and both forests' replay scores;
- `summary.json`: features and their source, baseline description, validation counts, thresholds, the three rows, differences, verdict, checks, input hashes (dataset, app groups, model, Step 1 plan and summary) and the exact rerun command;
- `report.md`, the table and the plain-language answer;
- `snapshot.json`, with code, config and input hashes.

`scripts/compare.sh A B` checks that two runs have identical results; timings and the rerun command are ignored.

**Tests:**

- `tests/test_feature_set_comparison.py` (synthetic) covers:
  - the feature checks, including renamed, wrong-case, padded, repeated and missing names;
  - the threshold rule: strict cutoff with tied scores, the exact budget boundary, the no-flags option, tie-breaks, and a brute-force comparison;
  - that replay labels cannot change the selected thresholds (replay labels flipped: identical `thresholds.json`), and that the thresholds are frozen before the replay is loaded;
  - the validation package filter, the plan checks against tampered plans, the provenance and historical-baseline checks, and the verdicts.
- `tests/test_feature_set_end_to_end.py` builds a tiny synthetic dataset, app groups and saved forest, runs the real Step 1 experiment on them, and then runs this experiment against that Step 1 output. It checks:
  - which groups were read;
  - all verification steps;
  - the snapshot contents;
  - that a rerun gives identical results;
  - that a wrong expected keep baseline stops the run without creating the output.

## Limitations

- Exploratory: the Step 1 replay has been examined in earlier work.
- One app split, one fit per feature set (seed 42) and one replay plan. Selfmite is the only unseen family, with 2 captures, so there are no Selfmite CIs.
- Validation adware comes from few known families, and thresholds are chosen over flows, not apps. A 10% validation false-positive rate need not carry over to replay: at 0.20, the saved forest flags about 37% of benign replay flows.
- The tradeoff margin (1 point) is a placeholder.
- The nine features follow one public implementation. Other published subsets were not compared.
