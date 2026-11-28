# Results: Phase 0 and the Phase 1 pilot (2026-11-28)

**Scope:** the experiment ran locally only (macOS arm64, M2, 16 GB; Python 3.12.0, scikit-learn 1.7.2, NumPy 1.26.4; native Rust 1.100.0). It used **pilot sampling**: 10,000 outer held-out queries and 20,000 inner cross-fitting queries. The full out-of-fold (OOF) run was **not** launched.

**Where the numbers come from:** every figure here is copied from the generated tables in [`evidence/pilot_20261128/tables.md`](evidence/pilot_20261128/tables.md) (`scripts/report.py`), from `evidence/phase0_20261128/` or from `evidence/pilot_20261128/systems.json`.

**Protocol:** frozen before any held-out label was examined ([plan](../../docs/plans/offline-historical-similarity.md)). No hyperparameter, cap, τ grid or model was changed after results were seen.

**Two code fixes during the run:**
- Scores of apps with zero rows after the cap were set to NaN, matching the oracle. This was found by the unit tests before any real run.
- The full-run cost estimator now uses measured query time. Neither fix changes a pilot result.

## Evidence status: exploratory pilot, not confirmatory

| Status | What it covers |
| --- | --- |
| **Confirmed (verification, not hypothesis tests)** | Phase 0 recomputation of the saved baseline numbers; exactness of the Rust per-app kernel against brute force and the NumPy oracle; identical plain vs RRR maxima; measured index sizes, RSS and query rates |
| **Exploratory (pilot estimates)** | Every ML comparison below (Models 0–2, app weighting, lift, global similarity, permutation and threshold controls). These come from 10,000 sampled outer queries over 579 training apps (32 adware, **9 adware families**). They are hypothesis-generating: no confirmatory test was run, no correction for multiple comparisons was applied, and none of these results should be cited as an established improvement |

**Explicit non-claims:**
- **App-level lift does not give a significant PR-AUC improvement.** Its ΔPR-AUC over Model 0 is +0.0062 with a 95% app-cluster CI of [−0.0013, 0.0131], which includes zero. The permutation p = 0.010 shows only that the observed value depends on the true reference labels; it doesn't show that the gain generalizes to new apps.
- **The lift log-loss gain depends on the per-app cap.** It is significant with the capped reference (−0.0038 [−0.0076, −0.0006]) and not significant with the uncapped one (−0.0016 [−0.0038, 0.0010]). The cap (C = ⌊P10 of the reference apps' distinct-vector counts⌋) was frozen before results were seen, but any confirmatory test must pre-register the cap rule and report both variants.
- **Generalization beyond the nine training adware families is unknown.** Kemoge 5, Mobidash 5, Feiwo 4, Shuanet 4, Koodous 3, Dowgin 3, Gooligan 3, Youmi 3, Ewind 2. Every held-out adware app shares its family with reference apps, so the lift measures "known family" evidence only.

**Backend decision (kept for the main experiment):**
- **Main ML experiment:** uncompressed, exhaustive, exact retrieval (Rust plain bitmap, `Layout::Plain`).
- **Compressed retrieval (class-grouped RRR):** used only in the memory-equivalence pilot (outer fold 0, plus the full-reference systems run), where it gave identical maxima. It is not used to produce ML features, because it is 60–80× slower and saves little actual memory at this scale.

## Summary

| # | Question | Answer (pilot) |
| --- | --- | --- |
| 1 | Baseline reproduced? | **The saved numbers are verified exactly** from their per-batch records (75.05 / 53.44 / 33.06 / 40.85%), without reading the reserved captures. **The RF reproduces in distribution, not bit for bit.** Same data hash, seeds, bootstrap and first 2,489 nodes of tree 0; a deep near-tie resolves differently (validation AP 0.3665 vs 0.3666, 97.4% decision agreement) |
| 2 | Does app weighting help? | **No measurable benefit.** ΔPR-AUC +0.0029 [−0.0024, 0.0079]; raw log-loss is worse, +0.0355 [−0.0029, 0.0749] |
| 3 | Value of global similarity (Model 1) | **Small ranking gain:** ΔPR-AUC +0.0115 [0.0046, 0.0182] over Model 0; no log-loss gain. S_global is saturated: it equals 1.0 for 69–71% of queries, takes 12–14 distinct values, and about 80% of queries tie across ≥ 2 apps |
| 4 | Value of app-level lift (Model 2) | **Small, consistent calibration gain:** Δlog-loss −0.0038 [−0.0076, −0.0006] over Model 0, lower in all 5 outer folds. The PR-AUC gain, +0.0062 [−0.0013, 0.0131], is not significant. **Not robust:** with the uncapped reference, neither gain is significant |
| 5 | Permutation control | The observed lift improvement exceeds all 100 label-shuffled nulls for both log-loss and PR-AUC (p = 0.010, the minimum with 100 shuffles). The gain depends on the true reference-app labels, not just on extra model flexibility. This does **not** make the PR-AUC gain significant across apps: its app-cluster CI includes zero |
| 6 | Lift vs lowering the RF threshold | **Inconclusive by construction.** At its 0.5 rule the lift rescued only 15 RF-benign flows (10 TP, 5 FP, unweighted). Its inner FP cost was below the RF's smallest probability step, so the matched threshold stayed at 0.50 and recovered nothing. At the inner-matched FPR of RF@0.5, recall is RF 32.13%, Model 1 33.03%, Model 2 32.58% |
| 7 | Generalization across apps | Limited evidence: only **32 adware apps** (6–7 per outer fold, 9 families). The direction is consistent across folds, but the effects are small relative to app-level uncertainty |
| 8 | Memory and runtime | Exact per-app retrieval over all 485,936 training flows: **20.2 MB plain bitmap index, 24.5 MiB query-process peak RSS, about 2,000 queries/s**. The capped reference needs 7.6 MB and 12.5 MiB at about 5,100 q/s. The RF model's tree arrays are 1.24 GB, about 60× larger |
| 9 | Compressed equivalence | **Identical** per-app maxima and valid counts: plain vs class-grouped RRR on pilot outer fold 0 (capped and uncapped, 2,000 queries × 460 apps) and on the three full references (1,000 queries each). RRR is 47–62% smaller and 60–80× slower |
| 10 | Larger experiment justified? | **Not as a full OOF over the same 579 apps.** Retrieval is cheap (about 5–11 min), but the binding uncertainty is the 32 adware apps, which a full OOF doesn't increase. See "Is a larger experiment justified?" |

## 1. Phase 0: baseline

### Saved artifacts verified (no reserved data read)

- **Recomputed numbers:** summing the 114 per-batch confusion matrices in `results/app_disjoint.json` gives `[[752,164, 84,972], [197,493, 97,537]]`. That is 1,132,166 flows and accuracy / precision / recall / F1 of **75.05 / 53.44 / 33.06 / 40.85%**, equal to `app_disjoint_summary.json` to 1e-12.
- **Configuration:** training 485,936 flows / 579 apps; 100 trees, seed 42, 57 features.
- **Why not re-read the replay:** those 1,132,166 replay flows are v1 replay, which contains the 310 reserved final-test captures. Re-reading them would need `CSE542_ALLOW_FINAL_TEST`, which this experiment never sets.

### Training group

- **Size:** 485,936 flows (359,006 benign / 126,930 adware) from 579 captures in 574 packages.
- **Only 32 adware captures**, against 547 benign.
- **Missing values:** zero non-finite feature values.
- **Dataset hash:** `flows_sorted.parquet` SHA-256 `a104b8b5…3e72c` equals the saved model's `dataset_sha256`.

### RF reproduction

- **Setup:** same settings, `n_jobs=4`; fit in 117 s; 15,518,618 nodes vs 15,504,786 saved.
- **Why it differs:** rebuilding tree 0 alone with the saved tree's seed reproduces the root (same bootstrap class weights and split) and the first 2,489 nodes. At node 2,489 (176 weighted samples) the saved tree splits on feature 33 and the rebuild on feature 19: a near-tie resolved differently.
- **Most likely cause:** the saved model was trained on another machine or build. `n_jobs` is ruled out (tree 0 was rebuilt single-threaded).
- **Practical equivalence on the 106,105 validation-group flows** (a reproduction record, not an evaluation; validation chose the historical model):

| | AP | ROC-AUC | Precision @ 0.5 | Recall @ 0.5 |
| --- | ---: | ---: | ---: | ---: |
| Saved | 0.36659 | 0.6837 | 0.4173 | 0.2617 |
| Retrained | 0.36649 | 0.6832 | 0.4191 | 0.2630 |

Decisions agree on 97.36% of flows at 0.5 and 93.53% at 0.20; mean |Δp| = 0.032. Details: `evidence/phase0_20261128/reproduction_diagnosis.txt`.

### scikit-learn 1.7.2 behaviour (checked)

- `max_samples=int(n)` gives exactly the forest that `None` gives.
- `n_jobs=4` gives exactly the forest that `n_jobs=1` gives.
- Weighted fits use the same bootstrap indices as unweighted ones, and the weights change the trees.
- **App weights:** range 0.060–7.84 (mean 1). Effective sample size is 320,241 of 485,936. The adware weight share falls from 26.1% of flows to 5.5%: 32 adware apps out of 579.

## 2–7. Pilot: does historical similarity add information?

### Design

- **Folds:** app-grouped (package-grouped) 5 × 4 nested cross-fitting within the 579 training captures. 25 RFs, plus 5 app-weighted RFs on the outer folds.
- **Queries:** 2,000 outer queries per outer fold and 1,000 per inner fold.
- **Sampling:** stratified by class flow share, equal per app within class, design-weighted. All 579 apps appear as held-out apps exactly once.
- **Isolation:** checked in code for every fold and both reference variants. The reference apps equal the RF training apps, and no query app or package is in the reference.

**Cap.** C = 280–309 distinct vectors per app across folds (P10 of the reference apps' distinct counts).
- **Eligibility:** every adware app is eligible in every fold. 33–46 benign apps per fold are excluded (about 10%, as the rule implies).
- **Size bias:** the median distinct-vector count is about 2,300 for adware apps vs about 450 for benign apps, so the uncapped reference is size-biased toward adware apps. That is why the cap exists.

### Flow-level results (capped reference, primary; design-weighted; 95% app-cluster bootstrap CIs)

| Model | PR-AUC | Log-loss | Brier | Recall @ precision ≥ 0.80 |
| --- | ---: | ---: | ---: | ---: |
| RF (raw) | 0.4846 | 0.7423 | 0.1784 | 3.12% |
| RF app-weighted (raw) | 0.4875 | 0.7778 | 0.1788 | 3.07% |
| Model 0 (spline on RF) | 0.4911 | 0.5189 | 0.1705 | 10.59% |
| Model 1 (+ S_global) | 0.5026 | 0.5184 | 0.1699 | 14.95% |
| Model 2 (+ lift L) | 0.4973 | 0.5151 | 0.1696 | 8.56% |

| Difference | ΔPR-AUC | ΔLog-loss | ΔBrier |
| --- | ---: | ---: | ---: |
| M2 − M0 (lift) | +0.0062 [−0.0013, 0.0131] | **−0.0038 [−0.0076, −0.0006]** | −0.0009 [−0.0022, 0.0001] |
| M1 − M0 (global) | **+0.0115 [0.0046, 0.0182]** | −0.0005 [−0.0018, 0.0008] | −0.0006 [−0.0013, −0.0000] |
| M2 − M1 | −0.0053 [−0.0154, 0.0039] | −0.0032 [−0.0070, −0.0000] | −0.0003 [−0.0014, 0.0008] |
| M0 − RF (recalibration) | +0.0066 [−0.0042, 0.0170] | **−0.2235 [−0.3152, −0.1489]** | −0.0079 [−0.0107, −0.0051] |
| RF app-weighted − RF | +0.0029 [−0.0024, 0.0079] | +0.0355 [−0.0029, 0.0749] | +0.0004 [−0.0009, 0.0017] |

**Per outer fold (capped):**
- M2 − M0 log-loss is −0.0019, −0.0084, −0.0011, −0.0050, −0.0018, and PR-AUC is +0.0081, +0.0062, +0.0039, +0.0396, +0.0049: the same direction in all 5 folds.
- M1 − M0 PR-AUC is positive in all 5 folds (+0.0015 to +0.0291), while its log-loss is mixed.

**Uncapped reference (sensitivity):**
- M2 − M0: ΔPR-AUC +0.0095 [−0.0027, 0.0224], Δlog-loss −0.0016 [−0.0038, 0.0010]. Neither is significant.
- M1 − M0: ΔPR-AUC +0.0070 [0.0023, 0.0120].

The lift result is therefore **not robust to the size-bias control**, while the global-max ranking gain survives in both variants.

**Largest effect is recalibration.** The largest single effect in the pilot is that recalibrating the RF (Model 0) cuts log-loss by 0.22: raw RF probabilities are poorly calibrated across unseen apps. Every similarity gain is roughly 50× smaller.

### Lift and global-similarity diagnostics

**Lift.** The inner-selected τ was 1.00, 0.95, 0.95, 0.90, 0.90 across the outer folds.
- **Reference counts:** n_A = 25–26 adware and n_B = 389–394 benign eligible apps.
- **Typical support:** at τ = 0.90 a query matches on average 12 adware and 187 benign apps; at τ = 1.0 only 0.8 and 25.
- **Spread of L:** 10.4% of outer queries have L exactly 0 (no support); the median is −0.03 and the 10–90% range is −2.00 to +0.59.
- **By class:** mean L is −0.045 for adware vs −0.472 for benign queries. The lift separates the classes mainly by giving benign flows evidence *against* adware.

**Global control.** S_global equals 1.0 for 69.4–71.4% of queries, with only 12–14 distinct values and 0% without a valid comparison. 79–80% of queries tie at the maximum across ≥ 2 apps (median 7–8 apps).
- **Interpretation:** most held-out flows have an exact binned twin in *some* other app, so "a global nearest neighbour exists" carries little information. The app-level counts are needed to get more than that.

### Permutation control (100 deterministic shuffles of reference-app labels, all folds independently, τ re-selected)

| Model 2 − Model 0 (outer, capped) | Observed | Null 5% / 50% / 95% | p |
| --- | ---: | ---: | ---: |
| ΔLog-loss | −0.0038 | −0.0003 / +0.0003 / +0.0014 | 0.010 |
| ΔPR-AUC | +0.0062 | −0.0038 / −0.0006 / +0.0030 | 0.010 |

**What the two tests measure:**
- **Permutation null:** holds the held-out apps fixed and asks whether the real labels beat shuffled ones.
- **App-cluster bootstrap:** asks how the effect varies over held-out apps.

For PR-AUC the first rejects and the second does not, so the PR-AUC gain is label-dependent but **not significant** as an improvement over apps.

### Threshold-lowering control (thresholds from inner rows only)

- **Lift rescue:** among RF-benign flows (P_RF ≤ 0.5), Model 2's own rule (p > 0.5) flagged only **15 flows** across the 5 outer folds: 10 TP and 5 FP unweighted. With design weights that is 506 TP and 191 FP, +0.40 points of recall, from 8 apps; the top app holds 33% of the recovered TPs.
- **Why the matched threshold recovered nothing:** the inner extra-FP rate of the lift rescue was 0–0.20% per fold. That is smaller than the FP cost of lowering the RF threshold by one step (RF probabilities are multiples of 0.01). So the matched threshold t′ stayed at 0.50 in every fold.
- **Verdict:** the matched-cost comparison is **degenerate here and doesn't show that lift beats threshold lowering.** The rescue counts are too small to support a ratio.
- **Curve-level comparison (thresholds set on inner rows at the FPR of RF@0.5):**

| Model | Recall | FPR (outer) |
| --- | ---: | ---: |
| RF, Model 0 | 32.13% | 9.86% |
| Model 1 | 33.03% | 9.32% |
| Model 2 | 32.58% | 9.55% |

Models 1 and 2 reach slightly more recall at slightly lower FPR, consistent with the small ranking gains above.

### App-level results (decision 0.5)

| Model | Macro adware-app recall | Adware apps with recall ≥ 0.5 | Mean benign-app FPR |
| --- | ---: | ---: | ---: |
| RF | 30.20% | 2 / 32 | 9.48% |
| RF app-weighted | 31.04% | 2 / 32 | 9.63% |
| Model 0 | 16.89% | 1 / 32 | 3.57% |
| Model 1 | 17.74% | 1 / 32 | 3.19% |
| Model 2 | 17.32% | 1 / 32 | 3.54% |

The calibrated models are more conservative at 0.5. They trade recall for a lower FPR, so compare them with the RF at matched FPR (above), not at 0.5.

**Generalization limits:**
- **Few adware apps:** 32, so each outer fold has 6–7 held-out adware apps.
- **Family overlap:** held-out adware apps share families with reference apps. There are only **nine training adware families** (2–5 apps each), so the family-level sample size is 9. Similarity to same-family apps is legitimate "known family" evidence, but it says nothing about unseen families: Selfmite is absent from training.
- **Recording-session confound (found 2026-11-28, metadata only):** 28 of the 32 held-out adware apps were recorded on the same day as a same-family reference app (median gap 1.44 h). Each family was recorded as back-to-back captures on 13–16 June 2017 and benign captures start on 16 June or later, so the pilot's known-family gains cannot be separated from a recording-session fingerprint. No session identifiers exist in the cleaned data. Details: [EXTERNAL-CHECK-PROTOCOL.md §1](EXTERNAL-CHECK-PROTOCOL.md).
- **Reference size shift:** inner references hold about 3/4 of the outer-training apps, so the combiners are trained on L and S_global computed against smaller references than they are applied to.

## 8–9. Systems (contribution A)

### Full 579-app reference (485,936 flows, 57 binned features, 317 tokens; 1,000 validation-group queries, labels not read)

| Representation | Bytes |
| --- | ---: |
| float32 features | 110,793,408 |
| int8 bins, 57 columns | 27,698,352 |
| **int8 bins padded to 64 B/row (the "~31 MB" estimate)** | **31,099,904** |
| 4-bit packed | 15,549,952 |
| Token bitmaps, exact rows | 19,255,848 |

| Reference | Rows | Backend | Index file | Query-process peak RSS | Queries/s |
| --- | ---: | --- | ---: | ---: | ---: |
| All flows | 485,936 | plain bitmap | 20.19 MB | 24.5 MiB (heap), 24.6 MiB (mmap) | 1,974 |
| All flows | 485,936 | class-grouped RRR | 9.52 MB | 16.8 / 16.3 MiB | 24 |
| Dedup (app, vector) | 353,360 | plain | 15.15 MB | 19.7 MiB | 2,608 |
| Dedup (app, vector) | 353,360 | RRR | 6.03 MB | 13.0 MiB | 43 |
| Capped (C = 294, 521 eligible apps) | 153,174 | plain | 7.57 MB | 12.5 MiB | 5,108 |
| Capped | 153,174 | RRR | 3.50 MB | 10.5 MiB | 68 |

- **Build peak RSS:** 9.3–12.4 MiB (streaming builder).
- **Consistency:** all backends (plain or RRR, heap or mmap) gave identical maxima for every reference.

**Working set besides the index:**
- token map: 317 entries × 4 B;
- app metadata: 10 KB, plus 29 KB of capture IDs;
- per-query output scratch: 2 B × apps (1.2 KB);
- predictions: 8 B per flow (3.9 MB for all training flows).

**Python and RF memory:**
- The Python driver after loading the training and validation groups: 626 MB max RSS, dominated by the 111 MB float32 matrix plus pyarrow/pandas.
- **The RF dominates the memory budget:** the saved model's tree arrays are 1.24 GB (15.5M nodes), and the pilot driver peaked at 4.03 GiB while fitting the forests.
- **Conclusion:** exact per-app retrieval over the whole training history adds about 20 MB, about 2% of the RF model.

**Pilot (per fold):**
- The plain backend ran 3,150–8,816 q/s with a query-process peak RSS of 8.7–19.8 MiB over all 50 fold-variants.
- The NumPy oracle cross-check (200 queries per fold-variant) was identical in **50 / 50**.
- Outer fold 0:

| Reference | Plain index | RRR index | RRR saving | Query RSS (plain → RRR) | Queries/s (plain → RRR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Capped | 5.07 MB | 2.67 MB | −47% | 12.1 → 12.0 MiB | 6,341 → 87 |
| Uncapped | 12.66 MB | 4.87 MB | −62% | 19.5 → 14.0 MiB | 3,215 → 54 |

Maxima and valid counts are identical in both variants.

**Systems interpretation:**
- **Plain backend is enough here:** at Android scale it fits comfortably, so the plain bitmap is the right offline backend.
- **Compression doesn't pay at this size:** RRR saves 47–62% of index bytes, but the process baseline (about 8–9 MiB) dominates RSS at this size, and queries are 60–80× slower.
- **No k-stop needed:** exhaustive exact per-app maxima avoid k-stop entirely, at about 0.13–0.26 ms per query.

## 10. Full OOF cost and whether a larger experiment is justified

**Measured inputs** (`evidence/pilot_20261128/full_estimate.json`):
- **Queries:** a full OOF would score every training flow once as an outer query (485,936) and once per outer fold as an inner query (1,943,744): 2.43M queries in total.

| Stage | Full-OOF estimate | Basis |
| --- | --- | --- |
| RF fits | 0.44 h | As in the pilot: fits don't depend on query count |
| Retrieval | ≈ 5 min capped, 11 min uncapped | 0.13 / 0.26 ms per query, plus about 2.5 s of index builds |
| Stored per-app maxima | 1.4 GB per variant (uint8) | Before compression |
| Analysis | ≈ 9 h single-threaded | Linear extrapolation of the 324 s pilot analysis, dominated by the 100 permutations (45 LR fits each per outer fold) |

**Memory blocker:** the current analysis holds per-τ hit matrices for all folds, about 10 GB at full scale. It would need a memory-bounded rewrite first (one outer fold at a time, bit-packed hits).

**Is a larger experiment justified?** **Not as a full OOF over the same 579 apps.**
- **What a full OOF would and wouldn't fix:** it removes flow-sampling noise, but the CIs above come from resampling **apps**, and a full OOF adds no apps. With 32 adware apps, the app-level uncertainty would stay about where it is.
- **The pilot signal:** a statistically real but small calibration gain from lift (permutation p = 0.010, consistent across folds). It is not robust to the size-bias control, and its ranking gain is not significant. There is also a small ranking gain from global similarity.
- **What would reduce the uncertainty:** more independent adware apps.
- **Decided next step (2026-11-28):** one disclosed exploratory check on the detector-calibration group (450 captures, 25 adware, same 9 families), after a training-only freeze and owner review; no pooling into cross-fitting, and v3 replay is not used for this question. See [EXTERNAL-CHECK-PROTOCOL.md](EXTERNAL-CHECK-PROTOCOL.md). *(Earlier options, superseded: pooling the detector-calibration group into cross-fitting, or one supplementary v3-replay evaluation.)*
- **Not justified by this evidence:** more retrieval engineering. Retrieval is already about 2% of the memory and minutes of time.

## What this does not show

- **No novel classifier:** Models 0–2 are a fixed small logistic recalibration of the existing RF.
- **No real-time capability:** all of this is offline batch evaluation.
- **No conclusions about unseen families or the reserved final test.**
- **No equivalence of ordered neighbour IDs** (only per-app maxima are compared). **No CQF/MST/LSH**, and no AWS.
- **Pilot only:** the flow-level metrics are design-weighted estimates from 10,000 sampled outer queries. The full OOF run was not performed.
