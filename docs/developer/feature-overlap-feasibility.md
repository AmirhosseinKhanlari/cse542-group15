# Feature-overlap versus PSI: initial development screen

**Result: no demonstrated useful retraining signal.** In this small exploratory screen, the score alarmed frequently on unfamiliar benign applications and showed no consistent rise with Selfmite concentration. Do not add it to the retraining policy based on these results. This does not rule out all joint-feature representations or establish a general statistical comparison against PSI.

The two independent research objectives and the frozen protocol are in the [feature-overlap design](../plans/feature-overlap-novelty.md). The 57 fixed PSI bin edges came from the original separate v3 training reference; the 1,000 historical comparison flows were drawn only from reference-role staged replay packages. A query's similarity is the highest fraction of matching discretized features among reference flows, using only jointly valid dimensions. The alarm statistic is **mean** `1 - max similarity` over a 200-flow window. Brute-force search uses 32-query and 128-reference blocks and fixed-cap per-role random-priority reservoirs; it does not instantiate or load a Random Forest. Existing frozen-forest probabilities are read sequentially from the hash-pinned evidence-precheck archive for retrospective evaluation only.

**Inputs and separation.** The 130-batch development replay was split deterministically by package identity into 40% reference, 30% calibration, and 30% evaluation within benign and known-adware strata. A benign identity spanning Benign2017 and older collections keeps one role. Reference contains 7 known-adware APKs; calibration 5; evaluation 6. Both Selfmite APKs, from one recording stream, are unknown evaluation only. Older-benign packages: 75/56/57 across the roles; Benign2017: 41/30/30. Some identities occur in both benign collections **within** a role, so do not add these counts as distinct packages. All data came from the previously staged development replay shards, not the reserved test. Package splitting and threshold fitting are independent of evaluation labels, but source/session/date correlations remain, and a split by APK hash does not prove independent devices or sessions.

**Protocol.** Twenty calibration windows fit the existing PSI-only decision rule (alpha .05, feature quantile .99; `psi_m=11`); twenty additional draws from the same calibration packages set a 5% empirical novelty cutoff **0.08543859649**, with 1/20 calibration alarms. PSI alarmed on 0/20 of its calibration windows. This is very small calibration evidence, the draws share applications, and PSI and novelty are not guaranteed matched false-positive rates on evaluation data. Each evaluation condition contains ten independent *random draws with replacement* of 200 rows, 20 adware; these are not independent captures. Selfmite replaces 0, 2, 6 or 10 known-adware flows, i.e. 0%, 1%, 3% or 5% of the whole batch. Comparisons across concentrations use separate sampled windows, **not paired substitution**. Each number below is alarms / 10; an alarm is not necessarily useful or attributable to the substitution.

| Benign evaluation traffic | Selfmite share of all flows | Novelty alarms | PSI-only alarms | First novelty / PSI alarm (1-indexed) | Frozen RF adware recall | Frozen RF benign FPR |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Older benign | 0% | 3 | 1 | 2 / 10 | .785 | .348 |
| Older benign | 1% | 5 | 0 | 1 / none | .785 | .354 |
| Older benign | 3% | 4 | 1 | 1 / 4 | .770 | .351 |
| Older benign | 5% | 4 | 1 | 4 / 10 | .700 | .357 |
| Benign2017 | 0% | 7 | 2 | 1 / 5 | .820 | .417 |
| Benign2017 | 1% | 5 | 0 | 1 / none | .785 | .410 |
| Benign2017 | 3% | 2 | 0 | 7 / none | .750 | .417 |
| Benign2017 | 5% | 2 | 0 | 4 / none | .725 | .422 |

The first-alarm column is the position of the first alarm in a ten-window constructed condition; it is **not** measured delay after an uninterrupted stable period or time to retraining. Older-benign 0%-Selfmite controls already have a 30% novelty alarm fraction and the Benign2017 control has 70%. Evaluation alarms are therefore not credible evidence of sensitivity to unseen adware. PSI was quieter in this sample, but its 20 calibration windows and marginal thresholds do not establish that it is better calibrated in general. A comparison at a common realized FPR or more sessions cannot be inferred from these numbers.

Within-condition Pearson correlations of window novelty and retrospective frozen-RF adware recall were `.042, −.554, −.631, .022` for older-benign windows at 0/1/3/5%, and `.469, −.015, .349, .469` for Benign2017. These are descriptive across **only ten correlated windows per condition**, with class mix and source effects; they neither establish degradation detection nor show that an alarm predicts a useful update. Saved labels and predictions were never inputs to the novelty statistic. The prior recorder's evidence-first trace retained the same model for this plan; no refit occurred here.

## Reproducibility and cost

One development run on macOS ARM64, Python 3.12, numpy 1.26.4, pandas 2.3.3 and sklearn 1.7.2 took **4.54 s** end to end with **233.9 MiB** process high-water RSS. It read the existing staged Parquet and saved probabilities; it excludes the cost of creating those artifacts. A separate identical-input repeat produced identical `windows.json` and PSI-threshold hashes; its wall time was 5.48 s and peak RSS 280.9 MiB. These are single-run feasibility measurements, not a controlled indexing benchmark or memory bound across arbitrary feature/window sizes.

| Artifact | SHA-256 |
| --- | --- |
| `configs/feature_overlap_feasibility.json` | `4b6f6ab7e1455e4b0a2da8d7bad0c4a5f1a4358586da9a4e7c2edbef20938515` |
| `splits/feature_overlap_feasibility.json` | `1b94ce82455462f83c4a5211301792dfd4421b22e6fcabd4bee460e25c8adbde` |
| `experiments/feature_overlap_feasibility.py` | `52103c0bd68b42fee5c25985f30ab81b345a57a9d0465ba9d8540c00540fa6f9` |
| `results/feature_overlap_feasibility_20261125/summary.json` | `b0e5d7d5aefa695b98f5055088a49a1a0e958786495a1375249480e57646a7ce` |
| `results/feature_overlap_feasibility_20261125/windows.json` | `f952dc1b7b8845e512c37f909ab7cd255a008119595fa57cc0765de09c2737a9` |
| `results/feature_overlap_feasibility_20261125/psi_thresholds.json` | `03e949872b10ad9b1a4ec3b2eacfa6eb1b5181fa9e03ee6f6126fd0689b1dad5` |

Results directories are local and Git-ignored. The output records row-ID hashes, pool counts, calibration and thresholds; the frozen population file records package roles and capture strata. Use the existing manifest; generate a fresh manifest path only for a hash check. The inputs must include the original staged v3 replay, reference/threshold files and evidence-precheck prediction archive named in the config; the program verifies their hashes and refuses a reserve override or existing output.

```sh
python3 -m experiments.feature_overlap_feasibility prepare --output /tmp/feature_overlap_population_check.json
python3 -m experiments.feature_overlap_feasibility run --manifest splits/feature_overlap_feasibility.json --output results/feature_overlap_feasibility_unique
python3 -m unittest tests.test_feature_overlap_feasibility
```

## Recommendation

**Objective A:** do not use this signal for triggering retraining on the present evidence; the negative/control-heavy outcome stays in the record. Another independent malware session and representative, independent no-change benign traffic would be needed before judging generalization. **Objective B:** an exact indexed-search comparison remains a possible *separate systems* study, not a proven need: first decide whether accelerating this fixed 1,000-reference, 57-feature, sub-second-scale query workload is a course priority. Any later inverted index or Mantis-inspired color-class implementation must match brute-force scores including missingness before a speed/memory comparison. No indexed implementation or MST compression is included here.
