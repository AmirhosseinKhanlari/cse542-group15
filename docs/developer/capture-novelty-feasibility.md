# Capture-level unseen-family feasibility

## Frozen development protocol

Exploratory known-adware versus held-out-adware family novelty, not benign-vs-malware detection. Configuration: `configs/capture_novelty_feasibility.json`; population and all splits are saved before fitting in `splits/capture_novelty_feasibility.json`. Development groups only; the reserved final test is never selected. APK hashes represent observed identities, not independently verified devices or recording sessions. The labels, capture IDs, source and day are never predictors in A–C.

Use v1 sorted data and v2 per-capture metadata at `f86f66c` read from Git. Eligibility requires duration ≥10 minutes, no v2 clock reorder and no inferred reboot in the first five minutes. The window is [0, 300) seconds from the v1 first flow; keep only flows whose start plus `Flow Duration` (microseconds) is ≤300 seconds. Captures with no eligible completed flows are excluded and reported. This retrospective eligibility is not a live five-minute guarantee.

For each holdout family, split each other family deterministically into two calibration, two test, and remaining training APKs; Selfmite cannot supply all roles and is excluded from known roles, but remains an unknown holdout. The forest learns flow family labels on at most 200 sampled flows per training APK, and novelty is the mean of `1-max(p)` over flows. B uses count, packet and byte totals, and population mean/variance/min/max for the 11 configured features. C adds exact p10/p25/p50/p75/p90 and IQR for the same features. A/B/C use 100-tree RF, seed and settings from the config. B and C share identical captures and fit parameters.

Threshold: known calibration score order statistic for at most 10% calibration FPR, strict `>`; report actual known test errors and unknown detections and calibration resolution. D permutes pseudo-labels among the held-out known-test captures of each family, using the same predictions, 100 seeded draws; neither pseudo-group trained or calibrated the detector. Nuisance baseline: rank by flow count. Metadata diagnostic: distance in days to the nearest training capture plus an indicator for absent source; metadata is diagnostic only. Matched-condition subsets require a known test capture sharing both source and day with the held-out unknown; report missing support. Matched comparisons do not prove independence.

Decision criteria fixed here and in the config: B must beat A by 0.05 macro AUC, improve a majority of families, achieve macro AUC ≥0.70, and survive nuisance and collection concerns to be promising. C requires a macro gain ≥0.03 over B, consistency and artifact robustness before considering sketches. The margins are heuristics, not significance guarantees. All families are development data; no confirmatory claims.

## Reproduction

```sh
python3 -m experiments.capture_novelty prepare --output splits/capture_novelty_feasibility.json
python3 -m experiments.capture_novelty run --manifest splits/capture_novelty_feasibility.json --output results/capture_novelty_feasibility_unique
python3 -m unittest tests.test_capture_novelty
```

`prepare` refuses an existing manifest. `run` validates the manifest against config, dataset and metadata hashes, and refuses an existing output. Outputs include per-capture scores and aggregate results; no model is deployed.

## Results: 2026-11-24 development run

**Decision: no-go for claiming a detection improvement from B, and no-go for quantile sketches on this evidence.** The frozen rule required B−A ≥0.05 and macro AUC ≥0.70; neither holds. C−B is +0.0248, below +0.03. This is an exploratory one-split negative result, not proof that capture representations never work.

The run used canonical v1 dataset hash `a104b8b5…`, config SHA-256 `19791dc7f26ae28e94584be0022e417ba1d0c5acd8f50a26ac9eaadd3a271211` and manifest SHA-256 `f74cf350bcfd1c75d98897d794d3a51e08c787367196d3fda16a413b8512b9a6`. Python 3.12, numpy 1.26.4, pandas 2.3.3, scikit-learn 1.7.2; macOS ARM64. `results/capture_novelty_feasibility_20261124/summary.json` (SHA-256 `ed88ba0806b61997ec490b44d4602194fc4a54d43c1e1fc3e26c1354abbb7771`) contains all family-level metrics and 8,100 within-family pseudo-label draws per method; `scores.csv` (SHA-256 `438bbfd0de801d6b4e306a808b3dedcf3572be090f34eb37139aabbdfb9daa97`) has the per-capture scores. These outputs are Git-ignored local artifacts; use the reproduction commands above to regenerate them on a compatible environment.

All 74 frozen APKs have completed flows (53–2,115 per capture); no additional capture was excluded. The 200-flow cap limits but does **not** completely equalize training-APK contributions: captures with fewer than 200 completed flows contribute fewer. Each score is for a distinct capture; APK identity is a hash, not proof of independent environment. A uses 11 features and 5,743–7,097 sampled training flows; B has 49 features; C has 115. The 32–36 training captures include only known families. All folds except Selfmite have 16 known calibration and 16 known test APKs; the Selfmite holdout has 18 of each because it is no longer excluded from known roles. Each known family contributes two test APKs. With 16 calibration captures, allowing one false positive corresponds to 6.25%, not a precise 10% guarantee (18 gives 5.56%); actual test FPR may differ.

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
