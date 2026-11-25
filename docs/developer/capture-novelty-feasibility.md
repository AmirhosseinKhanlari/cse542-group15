# Capture-level unseen-family feasibility

## Frozen development protocol

Exploratory known-adware versus held-out-adware family novelty, not benign-vs-malware detection. Configuration: `configs/capture_novelty_feasibility.json`; population and all splits are saved before fitting in `splits/capture_novelty_feasibility.json`. Development groups only; the reserved final test is never selected. APK hashes represent observed identities, not independently verified devices or recording sessions. The labels, capture IDs, source and day are never predictors in A–C.

Use v1 sorted data and v2 per-capture metadata at `f86f66c` read from Git. Eligibility requires duration ≥10 minutes, no v2 clock reorder and no inferred reboot in the first five minutes. The window is [0, 300) seconds from the v1 first flow; keep only flows whose start plus `Flow Duration` (microseconds) is ≤300 seconds. A capture with no eligible completed flows aborts the run; it is not silently excluded. This retrospective eligibility is not a live five-minute guarantee.

For each holdout family, split each other family deterministically into two calibration, two test, and remaining training APKs; Selfmite cannot supply all roles and is excluded from known roles, but remains an unknown holdout. The forest learns flow family labels on at most 200 sampled flows per training APK, and novelty is the mean of `1-max(p)` over flows. B uses count, packet and byte totals, and population mean/variance/min/max for the 11 configured features. C adds exact p10/p25/p50/p75/p90 and IQR for the same features. A/B/C use 100-tree RF, seed and settings from the config. B and C share identical captures and fit parameters.

Threshold: known calibration score order statistic for at most 10% calibration FPR, strict `>`; report actual known test errors and unknown detections and calibration resolution. D permutes pseudo-labels among the held-out known-test captures of each family, using the same predictions, 100 seeded draws; neither pseudo-group trained or calibrated the detector. Nuisance baseline: rank by flow count. Metadata diagnostic: distance in days to the nearest training capture plus an indicator for absent source; metadata is diagnostic only. Matched-condition subsets require a known test capture sharing both source and day with the held-out unknown; report missing support. Matched comparisons do not prove independence.

Decision criteria fixed here and in the config: B must beat A by 0.05 macro AUC, improve a majority of families, achieve macro AUC ≥0.70, and survive nuisance and collection concerns to be promising. C requires a macro gain ≥0.03 over B, consistency and artifact robustness before considering sketches. The margins are heuristics, not significance guarantees. All families are development data; no confirmatory claims.

## Reproduction

```sh
python3 -m experiments.capture_novelty run --manifest splits/capture_novelty_feasibility.json --output results/capture_novelty_feasibility_unique
python3 -m unittest tests.test_capture_novelty
```

The committed manifest is used directly. To reconstruct it for comparison, run `python3 -m experiments.capture_novelty prepare --output /tmp/capture_novelty_manifest_check.json` with a fresh destination and compare its hash to the committed manifest; `prepare` refuses an existing file. `run` checks input hashes against the supplied manifest, but does not independently pin the manifest itself; the E runner below pins it explicitly and checks all roles. Outputs include per-capture scores and aggregate results; no model is deployed.

## Results: 2026-11-24 development run

**Decision: no-go for claiming a detection improvement from B, and no-go for quantile sketches on this evidence.** The frozen rule required B−A ≥0.05 and macro AUC ≥0.70; neither holds. C−B is +0.0248, below +0.03. This is an exploratory one-split negative result, not proof that capture representations never work.

The run used canonical v1 dataset hash `a104b8b5…`, config SHA-256 `19791dc7f26ae28e94584be0022e417ba1d0c5acd8f50a26ac9eaadd3a271211` and manifest SHA-256 `f74cf350bcfd1c75d98897d794d3a51e08c787367196d3fda16a413b8512b9a6`. Python 3.12, numpy 1.26.4, pandas 2.3.3, scikit-learn 1.7.2; macOS ARM64. `results/capture_novelty_feasibility_20261124/summary.json` (SHA-256 `ed88ba0806b61997ec490b44d4602194fc4a54d43c1e1fc3e26c1354abbb7771`) contains all family-level metrics and 8,100 within-family pseudo-label draws per method; `scores.csv` (SHA-256 `438bbfd0de801d6b4e306a808b3dedcf3572be090f34eb37139aabbdfb9daa97`) has the per-capture scores. These outputs are Git-ignored local artifacts; use the reproduction commands above to regenerate them on a compatible environment.

All 74 frozen APKs have completed flows (53–2,115 per capture); no additional capture was excluded. The 200-flow cap limits but does **not** completely equalize training-APK contributions: captures with fewer than 200 completed flows contribute fewer. Each score is for a distinct capture; APK identity is a hash, not proof of independent environment. A uses 11 features and 5,743–7,097 sampled training flows; B has 49 features; C has 115. The 30–36 training captures include only known families. All folds except Selfmite have 16 known calibration and 16 known test APKs; the Selfmite holdout has 18 of each because it is no longer excluded from known roles. Each known family contributes two test APKs. With 16 calibration captures, allowing one false positive corresponds to 6.25%, not a precise 10% guarantee (18 gives 5.56%); actual test FPR may differ.

| Held-out family | Train APKs | Unknown APKs | A AUC | B AUC | C AUC | B−A | C−B | A FP / TP | B FP / TP | C FP / TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dowgin | 32 | 8 | .625 | .754 | .711 | +.129 | −.043 | 3 / 4 | 0 / 0 | 0 / 1 |
| Ewind | 34 | 6 | .323 | .458 | .458 | +.135 | .000 | 3 / 0 | 0 / 0 | 0 / 0 |
| Feiwo | 30 | 10 | .688 | .181 | .259 | −.506 | +.078 | 3 / 5 | 4 / 1 | 4 / 1 |
| Gooligan | 30 | 10 | .419 | .181 | .203 | −.237 | +.022 | 0 / 3 | 3 / 2 | 5 / 1 |
| Kemoge | 31 | 9 | .361 | .694 | .594 | +.333 | −.101 | 0 / 1 | 1 / 3 | 1 / 1 |
| Koodous | 33 | 7 | .509 | .290 | .379 | −.219 | +.089 | 0 / 0 | 3 / 0 | 4 / 0 |
| Mobidash | 33 | 7 | .750 | .629 | .746 | −.121 | +.116 | 0 / 2 | 3 / 2 | 0 / 1 |
| Selfmite | 36 | 2 | .222 | .528 | .736 | +.306 | +.208 | 1 / 0 | 0 / 0 | 1 / 0 |
| Shuanet | 32 | 8 | .250 | .719 | .605 | +.469 | −.113 | 0 / 0 | 1 / 1 | 0 / 1 |
| Youmi | 33 | 7 | .929 | .554 | .545 | −.375 | −.009 | 1 / 2 | 3 / 2 | 1 / 0 |
| **Macro** | — | — | **.5075** | **.4989** | **.5237** | **−.0086** | **+.0248** | — | — | — |

FP counts are among the 16 (18 for Selfmite) held-out known APKs; TP counts are among the unknown APKs listed. Thresholds are selected solely on known calibration APKs separately for each method. Macro weights each family equally, not each capture. B beats A in 5/10 families and C beats B in 5/10; differences range −.506 to +.469 for B−A, and −.113 to +.208 for C−B. There is no confidently generalizable family-level conclusion from two or even ten correlated APKs.

**Controls.** Across 81 fold/family strata, each has exactly two known-test APKs. Thus every D permutation is a one-versus-one ranking: A yields AUC 0/1 in 4,149/3,951 of 8,100 draws; B yields 0/.5/1 in 3,863/200/4,037; C yields 3,741/400/3,959. These are label randomizations on the same APKs, not 8,100 independent experiments, and cannot establish the absence of family/session artifacts. Flow-count-only macro AUC is .5000; it ranges .273–.722 by holdout. The metadata diagnostic macro AUC is .55: Mobidash is 1.0 because its source is absent from training; all other folds are .5 under this particular distance rule. This diagnostic is weak, pre-specified, and is not a bound on the amount of collection signal available to a more capable model.

**Same source and day.** Only three holdouts have any eligible cross-class pairs in the frozen test partitions: Dowgin 2 pairs (A/B/C .000/1.000/1.000), Feiwo 12 pairs (.917/.125/.208), and Gooligan 6 pairs (.333/.000/.000). The pairs reuse captures; they are not independent trials. No matched pairs exist for Ewind, Kemoge, Koodous, Mobidash, Selfmite, Shuanet or Youmi. Feiwo and Gooligan thus provide the most relevant available matched-condition checks, and B performs poorly on both, but these are still only two family/source/day clusters. We cannot quantify how much of the other results is behavioral versus recording environment.

The practical conclusion is to **revise or abandon this specific detection-improvement hypothesis**, not to assert that all capture features fail. Do not deploy these novelty scores or select a different representation based on these same results as if confirmatory. The fixed-size aggregation systems work remains separately testable, but neither a distributed speedup nor an adaptive retraining benefit was measured here.

**Independent audit of A–D.** The saved score and input hashes matched the documented values; direct pair counting reproduced every family AUC, threshold and detection count. The development population and actual folds were checked for disjoint APK identities and correct family holdouts. A limited check of three development-only Parquet row groups supported the microsecond duration conversion. No code or metric error was found that explains the null result. The 11 flow features were fixed, but no documented evidence establishes that they are sufficient; the existing 57-feature schema includes other non-identifier measurements. RF maximum probability is not a distance from training samples: for B, median maximum probability was .435 for unknown Feiwo vs .305 for known test captures, and .480 vs .300 for Gooligan. In 9 of 12 observed day/source combinations, only one family appears; the metadata control alone cannot exclude collection artifacts. These findings motivate the single fixed E follow-up below, not a change to the original decision rules.

## Experiment E: one nearest-neighbor follow-up

**Decision: no-go for novelty-triggered retraining this semester.** The fixed 1-NN distance test gave macro AUC **0.5288**, versus B **0.4989** (gain **0.0299**), and improved 5/10 families. The predeclared requirements were AUC ≥0.70, gain ≥0.05, and improvement in ≥6/10, plus a collection-strata review. All three numerical checks failed. This does not change the earlier B or C decisions. It does not show that all novelty detectors or capture representations are intrinsically useless.

Protocol fixed before fitting in `configs/capture_novelty_knn.json` (SHA-256 `1c8137a938ce78f86190897cff95cc27b6f9264c0ecaedef96bc53e50762380a`). It pins the original manifest, config, code and per-capture scores. In each original fold, use the exact 49 B features, discard training-constant coordinates, standardize by **training-only** means and population standard deviations, and take Euclidean distance to the single nearest training APK. Exact distance ties go to the first sorted training capture. The score is positive distance, not family-class probability. Thresholding and matched-condition comparisons are identical to B. No feature, scaler, k or split search was performed. All 38 nonconstant coordinates in each fold remain. Both models' known-family predictions are stored alongside the nearest training identity. The 10 family holdouts were previously examined; this is exploratory.

| Unknown family | B AUC | E AUC | E−B | E FP / TP | RF / 1-NN known balanced accuracy | Chance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dowgin | .754 | .398 | −.355 | 0 / 0 | .3125 / .2500 | .125 |
| Ewind | .458 | .562 | +.104 | 0 / 0 | .3750 / .3750 | .125 |
| Feiwo | .181 | .550 | +.369 | 3 / 2 | .2500 / .3750 | .125 |
| Gooligan | .181 | .681 | +.500 | 3 / 5 | .1875 / .3125 | .125 |
| Kemoge | .694 | .444 | −.250 | 1 / 1 | .3125 / .3125 | .125 |
| Koodous | .290 | .634 | +.344 | 0 / 1 | .3125 / .3125 | .125 |
| Mobidash | .629 | .384 | −.246 | 0 / 0 | .1875 / .3125 | .125 |
| Selfmite | .528 | .667 | +.139 | 0 / 0 | .1667 / .3333 | .111 |
| Shuanet | .719 | .484 | −.234 | 0 / 0 | .3750 / .3125 | .125 |
| Youmi | .554 | .482 | −.071 | 0 / 0 | .3125 / .3750 | .125 |
| **Macro** | **.4989** | **.5288** | **+.0299** | **7 / 9** | **.2792 / .3271** | — |

FP is out of 16 held-out known APKs per fold (18 for Selfmite); TP is out of the unknown family count in the earlier table. The pooled 7/162 FP and 9/74 TP count repeated known APKs across folds and are descriptive, not independent trials. The mean known-family balanced accuracies exceed uniform random-class references of 1/8 (1/9 for Selfmite), but each family has only two test APKs and recording conditions may drive discrimination. Excluding Selfmite descriptively gives macro B **.4957**, E **.5134**, gain **.0178**.

Same-day/source matched E AUC for Feiwo is **.500** (12 pairs, 6 unknown APKs and 2 known APKs), and for Gooligan **1.000** (6 pairs, 6 unknown APKs and **one** known APK). Dowgin has 2 pairs (E .500); the other seven folds have none. These reused-pair comparisons cannot resolve device or session confounding. Calibration uses 16 or 18 known APKs, and the realized test FPR can differ from its 10% budget. Several calibrated distance thresholds are unusually high; their cause is untested and no alternative scaler or clipping was tried.

**Reconstruction:** B novelty scores matched the archived per-capture CSV to at most `8.33e-17` absolute error (tolerance `1e-14`; CSV decimal serialization causes last-bit differences). One development run, macOS ARM64, Python 3.12.0, numpy 1.26.4, pandas 2.3.3 and scikit-learn 1.7.2. `results/capture_novelty_knn_20261124/summary.json` SHA-256 `0c2374c7e76144d1cc95d0d5573540b4ca2cb675af6d559a2b3098ad917eba87`; `scores.csv` SHA-256 `1fa93634e2a233894ac47734b181d55b003b9af36de9026e7d38906c5f3e5e30`. These are local Git-ignored snapshots, including provenance and per-capture RF/neighbor predictions; no deployed model is produced.

```sh
python3 -m experiments.capture_novelty_knn --output results/capture_novelty_knn_unique
python3 -m unittest tests.test_capture_novelty_knn
```

The runner requires the archived B `scores.csv`, matching pinned inputs, and the Git object `f86f66c`; it rejects a reserve override, a mismatched digest, overlapping roles, missing completed flows, and reconstructed B scores outside tolerance. Choose a new output directory. Exact refits can differ across platforms; if B reconstruction fails, do not use the E comparison as a reproduced result.
