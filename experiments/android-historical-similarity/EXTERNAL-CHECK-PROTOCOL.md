# External exploratory check on the detector-calibration group: protocol (DRAFT)

**Status (2026-11-28):** **approved by the owner with clarifications (2026-11-28); stage 1 (session-overlap analysis and training-only freeze) approved; the external check itself is not yet authorized.** Nothing on detector-calibration data has run.

**What this evaluation is:** a **package-held-out evaluation within previously observed families, with residual recording-session overlap.** It is not an unseen-family test, not pristine and not confirmatory.
- **Frozen when:** this protocol becomes frozen only when the owner approves it **and** a training-only freeze manifest (P28) is committed. No detector-calibration flow is loaded before that commit.
- **Scope:** the check is approved **once**, as a **disclosed exploratory** check.
- **What it is not:** it is not a pristine or confirmatory test, and no parameter may be tuned on its labels.

**Question:** does exact historical similarity to *other* applications give a **modest, reproducible** predictive or calibration improvement when it is added as an optional offline auxiliary score?
- **Baseline:** the **unchanged** Random Forest.
- **Population:** new applications of the same nine adware families.
- **Not the goal:** a large accuracy gain.

**Scope boundaries** (approved decisions, 2026-11-28):
- **RF:** the original RF is unchanged.
- **Combiner:** the pilot's logistic-regression combiner (P11 in the [plan](../../docs/plans/offline-historical-similarity.md)) is reused as implemented. There is no new combiner, no classifier architecture and no TAGE.
- **Separation:** no coupling with PSI monitoring or the retraining framework.
- **Full OOF:** no full out-of-fold run over the 579 training apps.
- **Compute:** local only, no AWS.

## 1. Recording-session overlap analysis (metadata only)

**How it was computed:**
- **Inputs:** only capture metadata. Capture IDs and groups come from `splits/app_groups_v3.json`. Per-capture `first_time`/`last_time` come from `data-cleaning/output/per_app_summary.csv`, using the v2 clock-fixed copy at `f86f66c`. The pilot fold assignment comes from `evidence/pilot_20261128/manifest.json`.
- **Not used:** no flow rows and no detector-calibration flows or predictions were read.
- **Provenance:** the numbers below come from scratch computations on 2026-11-28, cross-checked by two independent scripts. `scripts/session_overlap.py` regenerates them before the freeze, and its output is committed with the manifest.

### 1.1 Are session identifiers available? **No.**

- **Cleaned data:** the cleaned parquet has 64 columns: `app_id, category, family, benign_set, y`, the 57 features, `is_routine` and `timestamp`. Neither cleaner keeps a device, IP, session or recording-batch identifier. `Source IP` (the phone's `10.42.0.x` address), the ports and the raw `Timestamp` are dropped (`data-cleaning/clean_data.py`; `data-cleaning/v2/clean_data.py`).
- **v2 metadata:** `app_group` (APK hash or package) and `after_reboot` (the reboot inside a capture) are not session identifiers.
- **Prior "session" usage:** earlier analyses used **family** as the session proxy (`docs/developer/temporal-feasibility.md`; `docs/plans/capture-auc-audit.md`). Family is a label, so it cannot define a query-side exclusion.
- **Clock:** the source CSV clock is 12-hour without AM/PM. Across captures, only the **date** and the **time modulo 12 h** are reliable.
- **Consequence:** capture-session-level exclusion is not possible. Following the approved fallback, we use a **documented, conservative, label-free time window** (P24).

### 1.2 Recording structure

- **Recording dates:**
  - All 32 training adware captures and all 25 detector-calibration adware captures were recorded on 13–16 June 2017.
  - Benign captures start on 16 June or later.
  - Every training capture recorded on 13, 14 and 15 June is adware. **Date is nearly a label.**
- **Within a family on one date:** captures run back to back, about 42–56 min long with about 10-min gaps, i.e. roughly one slot per hour.
- **Parallel devices:** proven on some dates. On 14 June up to 4 adware captures overlap even on the 12-hour dial.
- **Streams:** for 8 of the 10 families, a derived "recording stream" covers the whole family. Stream fingerprint and family behaviour therefore **cannot be separated** in this dataset.

### 1.3 Session overlap between evaluation apps and their reference apps

| Population | Adware apps with a same-family reference app recorded the same day | Median gap to the nearest same-family reference capture |
| --- | ---: | ---: |
| Pilot outer held-out adware vs other outer folds | **28 / 32** | **1.44 h** (quartiles 1.00 / 1.44 / 2.68, linear interpolation) |
| Detector-calibration adware vs 579 training apps | **21 / 25** | **2.57 h** |
| v3 replay known-family adware vs training (for reference only; not used) | 18 / 18 | 1.82 h |

**Reading:**
- **The pilot is session-confounded.** Its "known-family" gains (RESULTS.md) cannot be separated from a recording-session fingerprint.
- **Detector calibration** has the same structure, with somewhat larger gaps.

### 1.4 Consequences of label-free time-window exclusion

**Rule:** reference capture *r* is excluded for query capture *q* if any AM/PM placement of *r*'s [first, last] interval comes within *W* of any AM/PM placement of *q*'s interval. A placement is the written date plus the time of day modulo 12 h, plus 0 or 12 h.

**How to read the table:**
- **Same-family left:** mean same-family adware reference apps remaining per adware query app, with the range.
- **Zero left:** adware query apps left with no same-family reference.
- **Excluded per query:** mean adware / benign reference apps excluded, for adware and for benign queries.

| W | Pilot (32 adware): same-family left | Pilot: zero left | Pilot: excluded per adware query (ad / ben) | Pilot: excluded per benign query (ad / ben) | Det-cal (25 adware): same-family left | Det-cal: zero left | Det-cal: excluded per adware query (ad / ben) | Det-cal: excluded per benign query (ad / ben) |
| --- | --- | ---: | --- | --- | --- | ---: | --- | --- |
| none | 2.38 (1–4) | 0 | 0 / 0 | 0 / 0 | 3.44 (2–5) | 0 | 0 / 0 | 0 / 0 |
| 0 min | 2.38 (1–4) | 0 | 0.88 / 0.06 | 0.004 / 0.54 | 3.40 (2–5) | 0 | 0.76 / 0 | 0.005 / 0.74 |
| 30 min | 1.75 (0–3) | 5 | 2.00 / 0.16 | 0.009 / 2.46 | 3.12 (2–5) | 0 | 1.36 / 0 | 0.007 / 3.08 |
| **120 min** | **1.31 (0–3)** | **6** | 4.19 / 0.44 | 0.026 / 8.59 | **2.28 (1–4)** | **0** | 4.60 / 0.12 | 0.014 / 10.87 |
| 360 min (≈ same date) | 0.31 (0–3) | 24 | 9.38 / 1.09 | 0.064 / 26.82 | 0.68 (0–2) | 15 | 12.20 / 0.72 | 0.075 / 34.47 |

Values use the v2 clock correction throughout. The [session tables](evidence/freeze_20261128/session_overlap.md) report start-to-start differences in §1.3; the W rule in §1.4 measures the gap between intervals.

**Why W = 120 min:**
- It is at least twice the ~1-h slot cadence, so it always removes the adjacent slots of the same stream and any parallel-device capture in the same window.
- It still leaves every detector-calibration adware app at least one same-family reference.
- Any conservative window of about 5.2 h or more collapses to same-date exclusion. Because date ≈ label, that removes most adware evidence for adware queries and would measure the date confound, not the similarity mechanism.

**What W = 120 min cannot do:**
- It does not remove same-stream captures recorded hours apart. By the reviewer's count, every remaining same-family reference comes from the query's own derived stream for about 20/32 pilot and 17/25 detector-calibration adware queries. The metadata script measures time-window overlap; it does not identify streams.
- The RF itself was trained on same-session apps.
- **So the masked control bounds only the similarity increment. It does not remove the confound.**

## 2. Protocol amendments P18–P30 (frozen after the pilot, before any detector-calibration flow is loaded)

These amend the pilot protocol P1–P17 for this check only. They were written **after** the pilot labels were seen, which is disclosed.

| # | Decision |
| --- | --- |
| P18 | **Gate.** Order: (1) the owner approves this protocol; (2) the training-only freeze runs; (3) the freeze manifest is committed; (4) only then does the external check run, **once**. If a bug is found after the look, both runs are reported. The group is then spent for this question |
| P19 | **Populations.** Everything frozen comes from the 579 training captures only. External queries: **all** 450 detector-calibration captures, **all 410,611 flows**, weight 1, no sampling. No validation, replay or final-test data. The reserve guard stays on; `CSE542_ALLOW_FINAL_TEST` is never set |
| P20 | **RF: the original saved model, unchanged.** The freeze verifies, and records in the manifest: the file sha256; the estimator class and parameters; the 57 feature names in training order (equal to `pipeline.partitioning.FEATURE_COLUMNS`); the preprocessing (raw float features, no scaling, as in the pilot); and that its partition signature matches the 579 training apps. `results/app_disjoint.joblib` (100 trees, seed 42, 57 features), trained on exactly the 579 training apps; Phase 0 checked its partition signature. Its sha256 is recorded at freeze. **Disclosure:** the combiners are fitted on cross-fitted probabilities from the pilot's fold RFs (same recipe, sklearn 1.7.2), which match the saved model in distribution but not bit for bit (RESULTS.md §1) |
| P21 | **Reference = exactly the RF's 579 training apps.** Quantizer (P5 deciles) fitted on all 485,936 training flows; dedup on (app, vector). **Capped (primary): cap = min(d_a, C)** with C = ⌊Q₀.₁₀(d_a)⌋ over the 579 training apps (training-only information), so every RF training app contributes rows; apps with more than C distinct vectors keep the C vectors with the smallest `sha256(seed|app_id|vector bytes)` (deterministic, as in the pilot). This amends P7: in the pilot, apps with d_a < C were left with zero rows (33–46 benign apps per fold). **Uncapped: sensitivity.** The freeze also recomputes the pilot under the amended cap from the stored per-app maxima, using training data only, and reports it next to the published pilot numbers |
| P22 | **One τ per variant.** Grid {0.50, 0.55, …, 1.00}, selected with the existing `combine.select_tau`: weighted log-loss of Model 2, groups = the 5 outer folds, over the pilot's **10,000 cross-fitted outer rows**; ties go to the larger τ. This replaces the pilot's per-fold τ (1.00 / 0.95 / 0.95 / 0.90 / 0.90) |
| P23 | **Combiners: the existing P11 `Combiner`, unchanged.** Frozen together with: α = 1 (lift shrinkage), the spline (cubic, 6 uniform knots on [logit 0.005, logit 0.995], constant extrapolation), L2 C = 1.0, lbfgs, and every decision threshold (0.5 rule, t′, matched-FPR thresholds). Model 0 = spline on the RF logit (recalibration only); Model 1 = + S_global; Model 2 = + lift L at the frozen τ. Each is fitted once on the 10,000 outer rows with the pilot design weights. Coefficients and standardisation are hashed. Disclosed shift: training rows were scored against 460–465-app references; external queries are scored against 579 apps |
| P24 | **Session sensitivity analysis: label-free time window, W = 120 min, AM/PM-conservative** (§1.4). It is a sensitivity analysis only; it does **not** demonstrate that recording-session confounding has been removed. It is applied to the cross-fitted training rows (τ re-selected; Models 1 and 2 refitted; Model 0 unchanged) **and** to the external queries. Excluded reference apps count as non-matching under the fold-level prior. This is a pre-specified control arm, not the primary analysis: it makes the per-query reference a strict subset of the RF apps by design. Same-date exclusion is reported descriptively only |
| P25 | **Primary endpoints, fixed sequence, α = 0.05.** Comparator for both: **Model 0** (the saved RF recalibrated by the frozen spline combiner, no similarity), not the raw RF, so the endpoints isolate the similarity increment. **H1 (first):** ΔPR-AUC = PR-AUC(Model 1) − PR-AUC(Model 0), capped reference. **H2 (second):** Δlog-loss = log-loss(Model 2) − log-loss(Model 0), capped reference. H2 is interpreted as a test only if H1 "supports"; otherwise H2 is reported descriptively. Confidence intervals are 95% percentile intervals over package-cluster bootstrap replicates; they describe uncertainty over packages of the nine known families, not over new families or sessions. A CI excluding 0 is "evidence of a non-zero difference in this population", not proof of generalization. Every other quantity is descriptive. The order was informed by the pilot (H1 was its most stable effect), which is disclosed |
| P26 | **Decision rules** (provisional smallest effects of practical interest, approved by the owner: ΔPR-AUC = +0.005, Δlog-loss = −0.002; **selected after the pilot results were seen**, which is disclosed). 95% percentile CI from 1,000 **package-cluster** bootstrap replicates, resampling within class (existing `cluster_bootstrap` with package codes; seed 20261128). **Supports:** the CI excludes 0 in the benefit direction **and** the point estimate reaches the smallest effect. **Contradicts:** the CI excludes the smallest effect (H1: upper bound < +0.005; H2: lower bound > −0.002). **Inconclusive:** anything else. A result may be called **"robust" only** if the uncapped arm and the W = 120 masked arm have the same sign |
| P27 | **Ablations, all preserved:** RF alone (saved model); Model 0 (recalibration only); Model 1; Model 2; **permuted reference labels** (100 deterministic shuffles, each with one rng for outer references in fold order then the 579-app reference; τ re-selected and Model 2 refitted at freeze time; the external L recomputed from stored maxima). The one-sided permutation p-values are for **M2 − M0** only: (1 + #null ≥ observed)/101 for ΔPR-AUC and (1 + #null ≤ observed)/101 for Δlog-loss. Permutation cannot test H1 because M1 does not use reference labels. **Capped vs uncapped**; **threshold lowering at matched FP cost** (t′ frozen from the pooled training rows as in P12; if t′ = 0.50, the rescue comparison is declared degenerate and curve-level recall at the training-matched FPR of RF@0.5 is reported). The pilot's app-weighted RF control is not carried forward (pilot: no benefit) |
| P28 | **Freeze manifest** (training only): RF sha256; Quantizer edges; C; reference index files and their sha256 (plain bitmap, capped and uncapped); τ per variant and per mask; combiner coefficients; permutation τ_p and models; t′ and matched-FPR thresholds; the W = 120 exclusion matrix and its source-file hash; code, data, groups and binary hashes; git HEAD. The freeze script loads only the `training` group and asserts that no detector-calibration, validation, replay or final-test app is present |
| P29 | **Evaluation safeguards:** the evaluation script refuses unless the manifest sha256 matches and no one-shot marker exists. Every fit function (RF, Quantizer, reference build, `select_tau`, `Combiner.fit`) is blocked. Detector-calibration apps and packages are asserted disjoint from the reference. Predictions are saved and hashed **before** any metric is computed. Retrieval uses the uncompressed plain backend (P16) |
| P30 | **Reporting.** Results go in a new section of RESULTS.md, with every arm, the bootstrap CIs, the permutation p-values, app-level metrics and a per-family table (descriptive; Mobidash n = 1). Effects are also stratified by time to the nearest same-family training capture (same day vs not; descriptive, metadata only). Allowed wording: "consistent / not consistent with a modest improvement on new apps of the nine known families, in overlapping recording sessions" |

## 3. Disclosures (reported with any result)

- **Prior use of its labels:** detector-calibration labels calibrated the PSI, flag-rate and uncertainty thresholds and are used in post-update recalibration.
- **Earlier exposure:**
  - 331 of 450 captures (19 of 25 adware) were in v1 replay;
  - 119 captures (6 adware) were in v1 detector calibration and trained an exploratory app-coverage RF;
  - all 450 were inside the original baseline's aggregate replay evaluation;
  - it was used in the temporal-feasibility and capture-novelty studies.
- **Not independent of training:** it has the same 9 families and source tags, the same recording streams and dates, and the same benign collections. Mobidash has 1 app.
- **Cross-track use:** the validation-gate document proposes this group as a recall reference set. That is unimplemented; if adopted, it would be the same labels, so it can never count as independent confirmation in either track.
- **RF:** the saved RF and the fold RFs used to train the combiners differ slightly (P20).

## 4. Expected power and what must not be claimed

**Rough power** (normal approximation; standard errors scaled from the pilot's app-cluster CIs by √(32/25); true effect = the pilot estimate, which is optimistic):
- H1 (global ΔPR-AUC): about 83%.
- Lift Δlog-loss: about 47%.
- At half the pilot effects: about 31% and 16%.

**An inconclusive result is a likely and acceptable outcome.**

**Do not claim:**
- that similarity improves detection in general, or for unseen families;
- that the check is confirmatory or independent;
- that the lift gain is robust if it depends on the cap or the session mask;
- any real-time or online use;
- any link to PSI or retraining.
