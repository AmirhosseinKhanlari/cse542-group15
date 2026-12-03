# Audit: what the repository already contains for selective familiarity

**Question.** Before running anything new, can the existing artifacts answer the selective-familiarity hypotheses, and
were those hypotheses already tested?

**Scope.** Repository state at `main` (`734c85c`) plus the local, git-ignored result directories used by the previous
experiments. No AWS resource was launched. Final-evaluation artifacts were read from the published
`s3://cse542-g15/results/final-evaluation/v2/` package with read-only credentials.

## 1. Summary

| Dataset / experiment | Per-flow RF prediction | Per-flow probability | Per-flow label | Per-flow `d_1` | Day | App / class | Sufficient for this study? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CESNET final S0 (`e4-retrieval`, Rk repeat 0) | yes (`predictions.npy`) | yes (`max_probability.npy`) | rebuildable from the pinned workload | yes (`familiarity_d1.npy`) | yes (batch schedule; workload labels) | yes (`APP`, `CATEGORY` in labels) | **Yes**, after rebuilding the workload labels and CAL `d_1` |
| CESNET final S1 folds 0–4 (`e4-retrieval-s1`) | yes | yes | rebuildable | yes | yes | yes, app-disjoint fold | **Yes**, same |
| Hybrid RF + selective kNN (local `results/hybrid-rf-knn`, S1 fold 0, 100K) | yes | yes | yes (`labels/STREAM`) | **not saved** | yes | yes (`APP`) | **Yes**, by rerunning exact retrieval on a saved 20K reference; useful as a small development set |
| Android historical similarity pilot | only fold summaries and hashes | partial | only aggregate tables | only per-app maxima in the pilot arrays (not local) | capture/date in provenance | app IDs in manifest | **No** without rerunning the Android pipeline; raw per-flow pilot arrays are not in the repository |
| PSI + kNN offline analysis (pre-registered) | yes | yes | yes (rebuilt) | yes | yes | yes | **Yes**, but it already used S0/S1 at batch and flow level |
| `results/` archives (earlier local runs) | some `predictions.npy` / `max_probability.npy` | some | some | no `familiarity_d1.npy` | some | some | Not used: no exact familiarity scores |

The final S0/S1 Rk cells are the strongest reusable source: 6 workloads × 1,000,000 STREAM rows, of which roughly half
are evaluation-only, with the recorded nearest-neighbour distance for every flow. The labels, application IDs and
evaluation-only flags are not in the cell (the pipeline deliberately keeps labels separate); they are rebuilt from
the pinned workload specification and the local `CESNET-TLS22-XS.h5` file. The rebuild is bitwise reproducible and is
the same procedure the pre-registered PSI + kNN analysis used.

## 2. What the previous experiments already did

### 2.1 CESNET PSI + kNN (pre-registered `analysis_psi_knn`)

- **Batch level:** OLS leave-one-day-out prediction of evaluation-only error from PSI, kNN `d_1` statistics, and both,
  with and without the uncertainty share. Primary contrast PSI + kNN − PSI: S0 ΔAUROC +0.023
  [+0.008, +0.042]; S1 mean +0.007 [−0.0001, +0.015]. S0 uncertainty alone 0.668, PSI 0.660, kNN 0.674,
  PSI + kNN 0.684.
- **Flow level:** AUROC for misclassification: `d_1` 0.69–0.73, `1 − max_probability` 0.89–0.91; combining them was
  approximately the same as max-probability alone.
- **Not addressed:** selective coverage, tail enrichment, conditional mutual information, matched-coverage comparison
  of random / S / U / U+S, conditional enrichment within uncertainty strata, error capture at a labeling budget, or
  batch-level selective familiarity.

The new study therefore does not duplicate the previous one: it changes the question from "does a batch aggregate of
`d_1` improve a global regression?" to "does a **selected** familiarity region carry information that uncertainty does
not?" This is exactly the gap left by the negative flow-level result.

### 2.2 Hybrid RF + selective kNN (local, unmerged branch)

- The experiment applied kNN correction only below an RF confidence threshold and measured corrected/harmed counts.
  It was an **always-on correction policy**, not an error-detection or abstention analysis, and it did not retain
  per-flow `d_1`.
- Its confidence-band diagnostic is informative: base accuracy is 0.326 in the 0–0.4 confidence band and 0.999 in the
  0.9–1.0 band. That is consistent with uncertainty being the dominant signal, but it does not test whether familiarity
  adds information **within** a band.
- The saved workload, frozen model and predictions make this a useful small replication set: exact retrieval over the
  saved 20K reference can be rerun locally, and the resulting `d_1`/`d_k` can be checked against the published
  hybrid accuracy at `k = 1`.

### 2.3 Android historical similarity pilot

- The pilot measured whether app-level historical similarity improves adware detection. Its exploratory result was a
  small, cap-sensitive calibration gain and no significant PR-AUC gain; the full out-of-fold run was not launched.
- The per-fold `.npz` arrays referenced by `fold_arrays.sha256` are **not** present in the repository. Only aggregate
  tables, a manifest and hashes are committed. Re-running would require the Android flow data, the Rust backend and the
  pilot pipeline, and would not answer the CESNET selective-familiarity question directly.
- The Android study is therefore cited as motivation, not reused as evidence. This is recorded rather than silently
  dropping it.

### 2.4 Other result directories

`results/` contains many historical runs with predictions and probabilities for the Android/CESNET pipelines, but no
run outside the final Rk cells records an exact per-flow familiarity score. Reusing them would require rerunning
retrieval, which is exactly what this audit tries to avoid. They were not used.

## 3. Artifact inventory and schema

### 3.1 Final Rk cells (S3, read-only)

For each of the six selected cells (S0 repeat 0 and S1 folds 0–4):

| File | Shape / type | Use |
| --- | --- | --- |
| `predictions.npy` | `int16 [rows]` | deployed label |
| `max_probability.npy` | `float32 [rows]` | `U = 1 - max_probability` |
| `row_uid.npy` | `uint32 [rows]` | joins to rebuilt labels; deterministic tie-break |
| `familiarity_d1.npy` | `int16 [rows]` | `S = d_1`; `-1` means no eligible reference row |
| `evaluation_batches.npz` | per-batch counts | cross-check of error rates |
| `events.jsonl` | per-batch PSI / uncertainty / kNN aggregates | Experiment C (if admitted) |
| `run.json` | config, workload id, model settings | provenance and split audit |

The cells do **not** contain `CAL` familiarity or `CAL` predictions. Both are reconstructed locally:

- `CAL d_1`: exact retrieval of every CAL row against the same `REF` rows (TRAIN ranks below the manifest's
  `reference.rows`), using the same `drift_psi.bin_indices` binning and the same exact mismatch distance as the
  pipeline. The recorded STREAM `d_1` is used as an integrity check on a sample and, when recomputed in full for the
  smaller hybrid workload, must match the published kNN accuracy.
- `CAL` predictions: the workload's own RF configuration is deterministic given the workload and seed
  (`n_estimators=20`, `max_leaf_nodes=2048`, seed 42, feature set B, all 160K TRAIN rows). The model is refit locally.
  Cross-platform forests are not bitwise reproducible, so the refit is checked against the recorded STREAM
  predictions; if agreement is high, CAL probabilities are used and the caveat is reported explicitly. The primary
  decisions in this study do not depend on the exact CAL probability values (the U+S model comparison is repeated with
  a cross-fitted STREAM-only analysis as a robustness check).

### 3.2 Workloads

The six final workloads are rebuilt from `configs/workloads/cesnet-final-s0-ref160k.yaml` and
`cesnet-final-s1f{0..4}.yaml` with the local `CESNET-TLS22-XS.h5` (SHA-256 `b8292b40…fdd`). Each provides:

- `features/{TRAIN,CAL,HOLD,STREAM}/<day>.parquet`: float features, no labels;
- `labels/...`: `row_uid`, `rank`, `APP`, `CATEGORY`, `eligible` (STREAM), `source_position`;
- `stream/schedule.npy`: batch → day, row group, row count, offset;
- `manifest.json` and `schema.json`: hashes, role membership, binning edges, feature sets.

The workload build verifies role disjointness, feature/label alignment, the final-test guard, and the delayed-label
plan. Tests in this branch additionally assert the split properties used by the analysis.

### 3.3 Hybrid 100K workload

`results/hybrid-rf-knn/workloads/s1f0-100k` is a 40K-row S1 fold-0 workload (20K TRAIN reference, 10K CAL, 10K HOLD,
40K STREAM, half evaluation-only). It is git-ignored but present locally. The saved frozen model is in
`results/hybrid-rf-knn/artifacts/models/<key>/`. The published diagnostic `C.json` gives the exact kNN accuracy at
`k = 1` on 20,006 evaluation rows (0.6377086873937818), which is used as an end-to-end retrieval check.

## 4. Split suitability and confirmatory status

| Boundary | S0 | S1 folds |
| --- | --- | --- |
| Train / reference | Oct 4–6, 9 | same days; held-out apps removed |
| Validation / calibration | Oct 7, 10 | same days; held-out apps removed |
| Evaluation stream | Oct 11–17 | Oct 11–17; onset Oct 13 |
| Chronology | strict | strict within the synthetic within-day order |
| App disjointness | not applicable (natural drift) | fold-specific held-out apps absent before onset |
| Prior label inspection | yes (PSI + kNN analysis, final report) | yes (same, all five folds) |

**All analyses in this branch are exploratory/retrospective, not confirmatory.** The hypotheses were motivated by the
previous results, and the same S0/S1 evaluation rows were already inspected at batch and flow level. There is no
genuinely untouched evaluation partition in the repository. The plan is nevertheless frozen before the new metrics are
computed, and the report labels every result as exploratory. A future confirmatory test would need a new time period,
new apps, or a held-out dataset that has not influenced the hypothesis.

The hybrid 100K workload is also not confirmatory: it was built for the hybrid experiment and its STREAM was inspected
there. It is used as a development set and a retrieval-correctness check, not as independent evidence.

## 5. What must be rerun, and at what cost

| Item | Needed? | Work |
| --- | --- | --- |
| Download 6 Rk cells' four arrays + events | yes | ≈ 60 MB, already done for this analysis |
| Rebuild 6 workload label/feature trees | yes | ≈ 90 s each locally; ≈ 1.3 GB total |
| Exact CAL `d_1` (S0 160K reference × 100K CAL; S1 20K × 100K CAL) | yes, for validation thresholds | packed exact scan locally, no AWS |
| Refit 6 RFs for CAL probabilities | yes for the primary U+S model | ≈ 10–60 s each locally |
| Recompute `d_k` for k > 1 | only sensitivity / development | hybrid 20K × 20K and a sample of final rows; no full 160K scan |
| Android per-flow arrays | no (not available) | would require rerunning the Android pipeline; out of scope |
| AWS | **no** | explicitly excluded by the brief |

The exact retrieval backend used for the CAL scan is the same `PackedMismatchScanner` already used by the hybrid
experiment and the retrieval benchmarks. It is exact (no approximation) and its distance definition is the project's
mismatch count over valid features. FAISS is not needed for this local workload, and no backend optimisation is
attempted.

## 6. Audit conclusions

1. **The artifacts are sufficient** for Experiments A and B on CESNET S0 and S1 without rerunning STREAM retrieval.
   CAL retrieval and CAL model predictions are the only new computations.
2. **The Android pilot cannot be reused** for per-flow analysis; it is motivation only.
3. **The prior PSI + kNN analysis does not answer H1–H3.** It establishes the negative baseline this study starts
   from (global flow-level familiarity is much weaker than uncertainty).
4. **No confirmatory partition exists.** The study is exploratory and says so; thresholds are still calibrated on CAL
   and never on STREAM.
5. **No AWS resources are required or authorized.** All computation is local on the pinned XS file and the downloaded
   read-only artifacts.

## 7. Pre-evaluation corrections

Before any new evaluation metric was computed, the mathematical note and preregistration were revised to fix:

- randomised selection at coverage boundaries in the conditional-independence proposition;
- the interpretation of held-out log-loss differences (empirical incremental predictive value, not a guaranteed lower
  bound on CMI), with a separate coarse CMI estimate and an explicitly coarsened permutation null;
- the distinction between incremental information, practical irrelevance, insufficient power, and model failure;
- the finite-sample enrichment discussion (no universal upward bias; variance and retrospective selection bias are
  the main low-coverage problems);
- discrete familiarity scores, attainable threshold coverage, matched-budget selection, and label-independent
  tie-breaking;
- the exact population values of the extreme-tail counterexample and the multi-feature irrelevant-novelty
  construction.

The corresponding implementation and tests are in `experiments/selective_familiarity/` and
`tests/test_selective_familiarity.py`. The correction commit is made before the empirical runs.

## 8. Pre-evaluation feasibility check

After the workloads were rebuilt and verified (recorded STREAM `d_1` reproduced exactly on a 20,000-row sample per
scenario), label prevalence was measured before any selective metric:

| Population | evaluation rows | errors | `P(E=1)` | maximum attainable `R` |
| --- | ---: | ---: | ---: | ---: |
| S1 post-onset, app-disjoint holdout (primary H1) | 343,864 | 305,174 | 0.8875 | 1.127 |
| S1 post-onset, all apps (secondary) | 1,703,964 | 536,182 | 0.3147 | 3.178 |
| S1 pre-onset (secondary) | 790,915 | 132,723 | 0.1678 | 5.959 |
| S0 all days (secondary) | 498,937 | 99,257 | 0.1989 | 5.027 |

The primary H1 endpoint cannot reach `R >= 1.5` because `R <= 1/P(E)`. H1 is therefore reported as
`INCONCLUSIVE (ceiling)`. The endpoint, threshold and success criteria are unchanged; the secondary populations are
exploratory. This check uses labels only and does not use `d_1`, uncertainty, a threshold or a selected set.

The pre-declared H2 high-confidence stratum is also saturated: `U <= 0.2` contains 2,027 rows and 1,782 errors
(`P(E)=0.8791`), so conditional error enrichment is bounded by `1.138 < 1.5`. H2's conditional-enrichment success
condition is therefore unattainable at the frozen endpoint. The AUROC, log-loss and Brier contrasts are still
estimated and reported, but H2 is classified `INCONCLUSIVE (ceiling)`, not as evidence of conditional independence.
This second check uses labels and the recorded uncertainty score only; it does not use `d_1` or a selected set.

