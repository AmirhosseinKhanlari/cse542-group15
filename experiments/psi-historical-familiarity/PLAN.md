# Historical kNN familiarity versus PSI on CESNET-TLS22: protocol v2

**Status (2026-11-28): protocol v2 100K pilot complete — gate PASS (per-flow); batch thresholds did not transfer
to the independent null day; the larger run awaits a decision (§11).** Revised after an external review
([RESPONSE-TO-GEMINI.md](RESPONSE-TO-GEMINI.md)) and label-free diagnostics. Protocol v1 (§12, commit `9bc3fc2`)
is superseded and kept for the record.

- **Paper:** the 47-page SSRN preprint was read in full; see [PAPER-REVIEW.md](PAPER-REVIEW.md). The published
  version was not accessible. Earlier brief-based claims are corrected there: the paper evaluates no MTA or
  MIRAGE-2019 data, and its τ is not calibrated. Protocol v2 was not changed to imitate the paper (PAPER-REVIEW §5).
- **Review:** only a summary of the external review has been received; the full text is still pending.

Branch `experiment/psi-historical-familiarity-bitmap`, based on `dc438cd`. Commits: `fbc3162` (plan),
`9bc3fc2` (v1 pre-registration).

The question: can the paper's nearest-neighbour-distance OOD rule be adapted to our **exact categorical bitmap
kNN**, and does the resulting historical familiarity carry information beyond **flow length**, beyond **marginal
surprise**, and beyond our **marginal PSI** drift detector?

## 1. Prior work and claims we avoid

- **Zion, Dvir, Hajaj, Dubin, Filber (2026)**, *Computer Networks* 289:112739, doi:10.1016/j.comnet.2026.112739;
  read as the SSRN preprint ([PAPER-REVIEW.md](PAPER-REVIEW.md)). Flows are represented as 17 + N handcrafted
  values or CNN/MLP embeddings. Each query is labelled by its single nearest neighbour in Elasticsearch HNSW
  (m = 16, ef_construction = 100; num_candidates 10 for classification, 100 for OOD). OOD = L2 distance to the
  nearest indexed vector above one global τ. On one day of CESNET-TLS22, OOD AUROC is 0.904 (CNN), 0.889 (MLP)
  and 0.791 (handcrafted). τ is never calibrated: AUROC over a fixed score grid, plus Youden points read off
  the evaluation data. The precursor is arXiv:2403.11206 (2024).
- Nearest-neighbour-distance OOD is established methodology. **We claim no novelty for it**, and no literature
  review has been done.
- **In-repository negative precedent:** [feature-overlap versus PSI](../../docs/developer/feature-overlap-feasibility.md)
  (Android) found no useful novelty signal: alarms fired on 30–70% of control windows. Its failure mode
  (unfamiliar-but-benign traffic) remains the main risk.

## 2. Mapping to our system, by provenance

The full verified table is [PAPER-REVIEW.md §4](PAPER-REVIEW.md). In short:

| Borrowed methodology (from the paper) | Existing engineering (this repository) | Our own design for this study |
| --- | --- | --- |
| Single-nearest-neighbour distance as the OOD score; one global threshold; threshold-free AUROC as the primary metric; unseen classes as OOD positives | Decile-binned CESNET features (M2); exact plain bit-sliced bitmap retrieval with streaming build (`mantis`, `appmax`, k-stop); categorical mismatch distance; PSI (`drift_psi`) | Exact recall-1 d1 instead of approximate HNSW; historical τ calibration on held-out days instead of evaluation-set thresholds; week-ahead temporal split; 5 app-holdout folds; within-exact-length AUROC; flow-length and marginal-surprise (S_NB) baselines; band-stratified τ; PSI comparison at matched false-alarm rates |

**Numbers must not be compared across the two works** (different representation, metric, index, split and
threshold procedure). The paper's closest representation to ours, handcrafted features, is its weakest one for
retrieval-based OOD.

## 3. CESNET compatibility and the earlier findings, re-verified

| # | Earlier finding | Re-verification (2026-11-28) | Status |
| --- | --- | --- | --- |
| 1 | PSI and kNN can consume the same batch | `cesnet_tls22_prepare.stage` bins with `drift_psi.bin_indices` using `fit_reference` edges; tests `test_same_batch_feeds_psi_and_knn`, `test_batch_psi_equals_score_window` | Holds |
| 2 | Compatible bins | Same edges, same order (`stage.json`), 2–10 bins per feature, no missing cells | Holds |
| 3 | PSI expected must come from the kNN reference | `psi_bridge.psi_reference` (`_smooth(bincount)` of H) equals `fit_reference` expected on the same rows (`test_expected_equals_fit_reference`) | Holds |
| 4 | FS-A d1 is coarse | 5 distinct values, 76% zeros (1M probe) | Holds; FS-A secondary only |
| 5 | FS-B d1 correlates with length | Spearman 0.66 (1M, W-41 probe) and **0.660 again** on an independent W-40 sample (30K reference, 1,000 queries) | Holds, replicated |
| 6 | Padding stored as ordinary zeros | Confirmed and extended: IPT padding never has its own bin and shares it with real zero gaps (up to 78% of real values); DIR and SIZE padding share bins with real values at positions 4–7 | Holds, sharpened |
| 7 | All W-41 apps exist in W-40 | True for the 2,000 staged W-41 queries | Holds for that sample; the 70K restage may add a few ("other", excluded) |

## 4. The length confound (diagnostics in [RESULTS.md](RESULTS.md))

- **Padding masking is not a remedy.** Treating the query's padding as missing (the existing kernel's
  missing-value rule) leaves Spearman(d1, PPI_LEN) unchanged (0.665 vs 0.660) and barely moves short flows (mean
  d1 1.80 vs 1.89 for 3–5 packets). Padding cells of short flows already matched other short flows.
- **The confound is mostly intrinsic.** Short flows have few real degrees of freedom: 38% of 3–5-packet flows
  have an exact historical twin, against 0% of 20+-packet flows. Normalized d1/valid still rises with length.
- **Ordinal distance** (masked, Σ|bin difference|) equals Hamming over a thermometer encoding, so the existing
  kernel can compute it. It has finer resolution (76 distinct values) but similar confounding (0.62).
- **Therefore:** keep raw Hamming d1 as the paper-faithful primary score; never interpret a global AUROC
  without the length baseline; make the **primary estimand within exact length** (§6). Length-stratified
  thresholds alone are not sufficient: they equalize false-positive rates per band, but they do not show
  information beyond length.

## 5. Scores

| Score | Definition | Role |
| --- | --- | --- |
| **d1** | Exact global nearest-neighbour Hamming distance over valid features, from `appmax` with bounds `[0, |H|]` (full scan, **no radius, so no censoring**) | Primary, paper-faithful |
| Mean top-10 | Mean of the 10 smallest distances (multiset, so ties are irrelevant), from the existing k-stop cells (`mantis_bench query --cells`, config `10:F`, radius F, so uncensored) | Robustness; ρ(d1, top-10) = 0.95 in diagnostics |
| **S_NB** | Marginal surprise `−Σ_j log p̂_j(b_qj)`, with p̂ the PSI expected proportions of H (EPS-smoothed) | Baseline: what independent marginals already say per flow |
| **Length rarity** | `−log((n_H(L) + 1) / (|H| + 28))` | Baseline: flow length alone |
| Length-residualized d1 | `(d1 − μ_C1(L)) / max(σ_C1(L), 1)` per exact L | Descriptive (global comparisons) |

No RF-uncertainty baseline: no CESNET classifier exists in the repository, and the Android RF uses different
data, features and labels, so it is not comparable. Training one is out of scope.

## 6. Protocol v2

### 6.1 Roles (row-disjoint; history and calibration day-disjoint and both mixing weekdays with weekend; evaluation strictly later)

| Role | Rows | Days (2021) | Purpose |
| --- | --- | --- | --- |
| Edge fit | W-40 ranks 1.0M–1.1M on H days, fold apps removed | Mon 4, Tue 5, Wed 6, Sat 9 Oct | Per-fold `fit_reference` refit: bins for both detectors |
| H | The first 100,000 eligible W-40 ranks in 0–1M | Mon 4, Tue 5, Wed 6, Sat 9 Oct | kNN index; PSI and S_NB expected proportions; length rarity |
| C1 | W-40 draw ranks 1.1M–1.4M (subsample ≤ 20,000) | Thu 7, Sun 10 Oct | τ, length statistics, every batch threshold |
| C2 | W-40 draw ranks 1.1M–1.4M (≤ 20,000) | Fri 8 Oct | Independent null: false-alarm rates and τ stability |
| E | 70,000 W-41 rows, hash ranks 0–69,999 under the M2 query seed (ranks 0–1,999 must reproduce the staged queries bit for bit) | Mon 11 – Sun 17 Oct | Evaluation only |

v1 used Sat/Sun for calibration while evaluation spans Mon–Sun, and that was a flaw. The cost of the fix is
that C1 (Thu) precedes part of H (Sat). History and calibration remain day-disjoint, and both precede E.

### 6.2 Folds (unseen-application OOD; Experiment A)

- **Folds:** apps of the 1.4M W-40 sample (191), grouped by majority CATEGORY and ordered by
  `mix64(20261128 ^ APP)`, are dealt round-robin into 5 folds (32–47 apps each). Every app is held out exactly once.
- **Per fold f:** U_f is removed from the edge fit, H, C1 and C2. Its E flows are positives. E flows of apps in
  H_f are negatives; other E flows are excluded and counted.
- **Sample size (from label counts only; no outcome was inspected):** 4,500–20,700 positive flows per fold at
  E = 70K, but only **8–15 effective app clusters** per fold (Kish), because large apps dominate. App clusters are
  the binding constraint, so inference pools all 5 folds with app-cluster resampling, and an app-weighted AUROC
  is reported as a sensitivity.
- **Secondary (only if §7 PASS):** leave-one-category-out for categories with ≥ 5 apps (novel service type).
  Vendor-disjoint folds need app names, which the staged data does not contain; that requires further
  investigation.

### 6.3 Per-flow track (kNN versus baselines; PSI does not apply per flow)

- **Primary estimand: within-length AUROC (WL-AUROC).** Positives are compared with negatives only at the same
  exact PPI_LEN, pooled as `Σ_L n1_L·n0_L·AUC_L / Σ_L n1_L·n0_L`. Length rarity has WL-AUROC = 0.5 by
  construction, so WL-AUROC − 0.5 is the information beyond length.
- **Also reported:** global AUROC for every score (d1 against length rarity shows how much length explains);
  per-band AUROC; app-weighted WL-AUROC; per-E-day WL-AUROC range; FS-A versus FS-B.
- **Controlled false-positive rates:** τ is fit on C1 (known apps only) at nominal 1%, 5% and 10%, both globally
  and per band. TPR and FPR are reported on E, and the realized exceedance is reported on C2 (calibration
  stability).
- **Confidence intervals:** app-cluster bootstrap over the pooled folds (1,000 resamples; an app keeps its
  fold), with a day-block bootstrap over the 7 E days as a sensitivity. The wider interval is reported.
- **Exactness:** appmax d1 must equal the NumPy oracle (`cesnet_tls22_knn_bench.distance_histogram`) on a fixed
  subset of every fold (250 C1 and 250 E queries). Any mismatch aborts the run.

### 6.4 Batch track (PSI, kNN, combined, baselines; at matched false-alarm rates)

- **Batches** are 500 flows. **Natural ID batches** are consecutive known-app E flows within one day.
  **Contaminated batches** are the same batches with a share s ∈ {.02, .05, .10, .25} replaced by same-day U_f
  flows (paired design).
- **Detectors:**
  - PSI: the deployed `drift_psi.calibrate(alpha=.05, q_feat=.99)` rule; statistic K.
  - kNN: share of flows above band τ.95.
  - S_NB-batch: mean S_NB.
  - Length-only: share above length-rarity τ.95.
  - **Combined:** PSI (K ≥ m_c) or kNN (share > t_c), each calibrated at half the target. The budget is halved
    until the joint rate on C1 null batches is ≤ PSI's realized C1 rate r.
- **Calibration:** every threshold comes from 1,000 C1 null batches at rate r.
- **Reported:** C2 false-alarm rate, natural-E alarm rate (week shift), detection on contaminated batches with
  Wilson intervals, and threshold-free paired batch AUROC (contaminated vs its clean twin) per statistic.
  **More alarms are never an improvement on their own**: a gain must hold at the matched C2 false-alarm rate.

### 6.5 Experiment B: controlled synthetic joint shifts (labelled synthetic throughout; never primary evidence)

- **Column shuffle:** a narrow sanity check only. PSI and batch-mean S_NB must be bit-identical, and the share of
  physically inconsistent rows (padding pattern contradicting PPI_LEN) is reported.
- **Length-conditioned PPI-block shuffle:** the main synthetic case. PPI blocks move only among rows with equal
  PPI_LEN. It preserves length/padding consistency but **not** byte, duration and round-trip consistency, so it is
  still not physical traffic.

### 6.6 Experiment C: temporal replay (descriptive)

Natural known-app E batches per day: PSI, kNN, quadrant counts. All W-41 apps of the staged sample exist in W-40,
so **this is not an unseen-application evaluation**.

## 7. Stop gate v2 (replaces the absolute 0.60 rule; frozen before any OOD outcome)

**Approved 2026-11-28, with one added requirement, before any OOD outcome existed.** The familiarity signal must
carry useful information beyond **both** the flow-length-only baseline **and** marginal surprise S_NB; beating
chance alone is never sufficient. Criterion (i) is the beyond-length test: under within-exact-length AUROC, the
length-only baseline is exactly 0.5. Criterion (ii) is the beyond-S_NB test. PASS needs both. The implemented
rule (`scripts/run_pilot.py`, `GATE`, `cmd_gate`) uses the app-cluster bootstrap for both intervals; the
day-block bootstrap is reported as a sensitivity.

**Why 0.60 was dropped:** it was not baseline-relative. With 8–15 effective app clusters per fold, a per-band
AUROC has a wide sampling error, so a 5-band majority vote is fragile. FS-B on the pooled folds decides:

| Outcome | Condition | Consequence |
| --- | --- | --- |
| **PASS** | (i) WL-AUROC(d1) − 0.5 ≥ 0.05 with 95% CI lower bound > 0.5 (beyond length); **and** (ii) WL-AUROC(d1) − WL-AUROC(S_NB) ≥ 0.02 with CI lower bound > 0 (beyond marginal surprise); **and** (ii)'s sign holds in ≥ 4 of 5 folds; **and** zero oracle mismatches | Batch track, secondary folds, then the 1M run |
| **FAIL** | The CI upper bound of (i) is below 0.55, **or** the CI upper bound of (ii) is below 0.02 | Stop: document the negative result. No PSI-integration claims, no 1M run. Column-shuffle sanity results may still be reported |
| **INCONCLUSIVE** | Otherwise | No 1M run. Report the CI widths; any enlargement (E rows, folds) must be decided before re-running |

The effect sizes 0.05 and 0.02 are judgment calls fixed now as the smallest effects worth integrating. If (i)
passes but (ii) fails, the batch track still runs at 100K, labelled exploratory, because PSI is a different
(batch) statistic from S_NB. Calibration stability (C2 τ.95 exceedance within [2.5%, 10%]) is a validity
check: when it fails, threshold-based results are flagged.

## 8. Implementation status and minimal changes

[IMPLEMENTATION.md](IMPLEMENTATION.md) holds the details. The verified building blocks are:

- the `appmax` d1 path, with `rust/flow_index/tests/familiarity_d1.rs` (3/3 passing);
- the PSI bridge, scenarios and metrics (`fam/`), with 23/23 tests passing.

Before any pilot run, the code must change to v2: day roles, 5 folds, S_NB, mean top-10, the WL-AUROC gate,
paired batches and E = 70K. No Rust change, no RRR, no new classifier, no RF, validation-gate or AWS change.

## 9. Resources

The FS-B index at 100K is about 8 MB. Queries per fold: about 70K E + 40K C plus oracle subsets, so about
550K appmax queries over 5 folds. In the 23-test run, appmax on small references took well under a second; at
100K the cost is unmeasured and will be recorded. The diagnostics ran in 15 s with 0.56 GB peak RSS (30K
reference × 1,000 queries × 3 metrics, NumPy). The 1M run happens only after PASS.

**E-A1 evidence (Copilot, commit `b2bdc4a` on `experiment/e-a1-fixed-memory`; read-only here):** at 1M FS-B rows
with batch 8, plain bitmaps are the fastest exact arm, at about 408 q/s in heap mode (≈ 76 MiB query VmHWM) and
about 407 q/s with mmap. Bitmap mmap still completes under a 48 MiB cap (≈ 112 q/s). Class-grouped RRR is about
12 q/s. This supports the plain-bitmap choice and keeps RRR out of the familiarity path. E-A1 timed k-stop vote
queries, not appmax's full scan, so d1 throughput at 100K and 1M will be measured in the pilot. At about 400 q/s,
the 1M follow-up (≈ 550K queries over 5 folds) would take about 25 minutes single-threaded.

## 10. External datasets (assessment only; nothing downloaded)

- **MTA:** **the paper does not use MTA.** The earlier "about 29,800 flows from seven families" came from the
  project brief and is not in the preprint. As a possible future probe of our own: PCAPs need a flow exporter
  matching CESNET's fields (CESNET uses ipfixprobe), restricted to TLS flows, then binned with W-40 edges. That is
  mechanically possible. **Scientifically, it would mostly measure domain shift:** endpoint sandbox versus ISP
  backbone, different years and different client stacks. A high OOD rate would not show malware novelty unless a
  **benign control from the same capture domain** shows a lower rate. MTA offers no systematic benign control.
  Defer.
- **MIRAGE-2019:** not used by the paper either. Benign Android apps only. It is a possible within-dataset replication of the app-holdout
  protocol, and conceivably a benign endpoint-domain control, but on a different platform than MTA's Windows
  hosts. Defer until CESNET results exist.

## 10b. Pilot outcome and the decision before scaling (2026-11-28)

The 100K pilot passed the frozen gate (RESULTS.md §0):
- within-length AUROC 0.803 (app CI 0.761–0.844);
- +0.292 over S_NB (CI 0.255–0.327);
- 5 of 5 folds;
- 0 oracle mismatches;
- calibration stable.

Two findings had to be resolved before the larger run (decisions in §10c):

1. **There is no "1M" under protocol v2.** The history days (Mon/Tue/Wed/Sat) hold 635,030 of the 1M ranked
   W-40 rows. After removing each fold's held-out apps, at most **447,716–554,420** rows per fold are eligible. The
   larger run is therefore "maximum eligible history" (≈ 0.45–0.55M), unless the W-40 sample is re-drawn
   (the M2 sample keeps 1.4M rows; the population is 5.18M).
2. **Batch thresholds calibrated on C1 did not hold on C2.** kNN reached 6.0% against PSI's 1.2%, with fold
   variation from 2.4% to 14.0%. The cause is the discrete, tie-heavy d1: the share of C1 flows above their own
   band τ sits below nominal. Any thresholded batch comparison at the larger size needs a **pre-specified** fix
   first, for example calibrating batch thresholds on the pooled C1 ∪ C2 null with cross-day validation, or a
   randomized tie-break at τ. The threshold-free paired batch AUROC is unaffected and remains the primary batch
   result.

## 10c. Scale-up evaluation (decisions of 2026-11-28; frozen before any scale-up scoring)

**Decision 1 (reference size).** The sample is not re-drawn, and this is **not** a 1M evaluation. Temporal and
application separation stay exactly as in §6.

- **Primary (common cap):** H = the first **447,000** eligible W-40 ranks per fold (days Mon/Tue/Wed/Sat, fold apps
  excluded). Hash-rank order is a fixed pseudo-random order, so the sample is deterministic. It is **nested**: it
  contains the pilot's 100K H. The smallest fold has 447,716 eligible rows, so it uses 99.8% of them. Day and app
  composition of each capped H is reported against its eligible pool.
- **Secondary (scaling sensitivity):** H = all eligible rows per fold (447,716–554,420).
- **Unchanged:** folds, per-fold edge refit (the edge-fit rows do not depend on H, so the bins are identical
  across sizes), C1, C2, E and seeds. τ is recalibrated on C1 independently for each fold and each size.

**Analyses** (descriptive; the stop gate applied to the 100K pilot only):

- the per-flow metrics of §6.3 for d1, mean top-10, S_NB and length rarity;
- app-cluster CIs and fold consistency;
- per band and per exact length;
- rules at controlled FPR and C2 calibration stability;
- d1 versus mean top-10 (paired, app-cluster CI).

**Stability as the index grows:** paired differences WL-AUROC(size) − WL-AUROC(100K) on the same E flows with
shared app-cluster bootstrap draws. The signal is called **stable** if, at 447K, both gate criteria still hold
(beyond length ≥ 0.05 with CI > 0.5; beyond S_NB ≥ 0.02 with CI > 0). The direction and size of the change
are reported either way.

**Resources:** appmax and k-stop throughput, index file and heap bytes, load time and peak RSS at each size.

**Decision 2 (batch thresholds).** No threshold is changed post hoc, and random tie-breaking is not used as the
operational fix. The threshold-free paired batch AUROC remains the batch evidence; it is also reported at 447K.
**Thresholded PSI + kNN batch detection stays exploratory** until a separately pre-registered calibration
protocol is validated on independent days. The independent-day false-alarm failure stands as documented
(RESULTS §0.3).

## 11. Limitations

d1 is discrete, tie-heavy and intrinsically length-dependent. The XS sampling is undocumented, and per-service
collection sampling distorts frequencies. Apps are few in effective terms. OOD here means unseen service, not
attack. Weekly change is included in every E result. Calibration and history are interleaved within W-40.
Synthetic shifts are not physical traffic. The paper was read as a preprint; the published version may differ.
Only a summary of the external review was available.

## 12. Superseded: protocol v1 (commit `9bc3fc2`, never run)

v1 used H on 4–8 Oct, C1 = Sat 9, C2 = Sun 10, a single 20% holdout, 35K E rows, and the gate "d1 AUROC ≥ 0.60
in a majority of length bands and residualized − length-only ≥ 0.05". It was superseded because:

- calibration was weekend-only;
- the absolute threshold had no marginal-surprise baseline;
- a single fold gives 8–15 effective app clusters.

Code written for v1 (`scripts/run_pilot.py`) refuses to run until updated.
