# Response to the external (Gemini) review

**Scope:** this responds to the seven issues as summarized by the project lead on 2026-11-28. **The full review
text was not available**, so any claim it makes beyond these seven points is unassessed. Every claim below was
checked against the code, the data or a measurement; the evidence is cited.

| Classification | Meaning |
| --- | --- |
| Confirmed | The evidence supports the claim |
| Partially confirmed | Part holds and part does not |
| Incorrect | The evidence contradicts the claim |
| Requires further investigation | Cannot be settled with what is available |

Diagnostics referred to as "audit" and "distances" are `scripts/padding_diagnostic.py` (outputs in
`~/data/cesnet-tls22/familiarity/diagnostics_20261128/`; summarized in [RESULTS.md](RESULTS.md)). They use only
W-2021-40 rows and no labels, so they cannot tune the OOD evaluation.

## 1. Zero-padding and flow-length confounding

| Claim | Class | Evidence | Action |
| --- | --- | --- | --- |
| Padding is encoded as an ordinary categorical value | **Confirmed** | `experiments/cesnet_tls22_prepare.py` `stage()` bins raw PPI cells with `drift_psi.bin_indices`. [DATASET.md](../cesnet-tls22/DATASET.md): positions ≥ PPI_LEN are 0 in all channels. Audit: every padding cell is 0 and receives a regular bin | Documented (PLAN §3, row 6) |
| Padding can match real zero-valued features | **Confirmed for IPT; partially for DIR/SIZE** | Audit (200K W-40 rows): IPT padding never has its own bin (0/29 positions). Real IPT values are exactly 0 for 45–78% of cells at positions 3–30, which is indistinguishable from padding. DIR and SIZE padding has a padding-only bin at 24/30 and 23/30 positions. At positions 4–7, where padding is rare (under 10%, below the decile resolution), it shares a bin with real values: DIR 21–47%, SIZE ≤ 9%. Positions 1–3 are never padding (PPI_LEN ≥ 3) | Documented |
| Padding matches cause the d1–length correlation | **Partially confirmed** | Distances (30K reference, 1,000 day-disjoint queries): query-side padding masking leaves Spearman(d1, PPI_LEN) at 0.665 (vs 0.660), and mean d1 for 3–5-packet flows moves only from 1.89 to 1.80. The confound is mainly **intrinsic**: short flows have few real degrees of freedom (38% have an exact twin) | Primary estimand made within exact length (PLAN §6.3) |
| Length-stratified thresholds alone are insufficient | **Confirmed** | Stratified τ equalizes the false-positive rate per band, but within a band (e.g., 10–19 packets) d1 still varies with length, and stratification never shows information beyond length | WL-AUROC estimand; length-rarity baseline; per-band and per-length reporting |
| Compare original Hamming, padding-masked Hamming and masked ordinal | Done | Distances: Spearman 0.660 / 0.665 / 0.622; distinct d1 values 41 / 42 / 76; ordinal d1 equals Hamming over a thermometer encoding (verified on a subset), so the existing kernel could compute it | Raw Hamming stays primary (paper-faithful); masking is not adopted because it does not help; ordinal is a possible secondary metric |

## 2. Familiarity metrics

| Claim | Class | Evidence | Action |
| --- | --- | --- | --- |
| Keep exact global d1 as the paper-faithful baseline | **Confirmed** | Preprint §3.3, Eq. 1 and Fig. 1: OOD = L2 distance to the nearest indexed vector above one global τ ([PAPER-REVIEW.md](PAPER-REVIEW.md)) | d1 is primary (PLAN §5) |
| Add mean top-10 distance as robustness | **Confirmed (adopted)** | Computable exactly, with no Rust change, from k-stop cells (`IndexView::histogram_kstop_batched`, config (10, F); cells up to the 10th-neighbour level are exact). Distances: ρ(d1, top-10) = 0.95, and top-10 is more length-correlated (0.73) | Secondary score |
| Verify appmax semantics against brute force | **Confirmed need; now verified** | `IndexView::app_max_batched` returns per-app maximum match counts; with bounds `[0, rows]` that is the global maximum, so d1 = valid − max. New test `rust/flow_index/tests/familiarity_d1.rs` passes 3/3: brute-force d1 plus agreement with the full histogram and with k-stop (1, r) at every r in 0..F+1, on plain file (heap and mmap) and in-memory bitmap paths. It covers missing values, duplicates, ties, OOV and unused-token bins, all-missing queries, batches 1/3/8/64 and 2 chunks + 333 rows. The Python wrapper equals the NumPy oracle (`test_appmax_d1_equals_oracle`, `test_multi_chunk_reference`) | Per-fold oracle subset in the pilot |
| The search radius may censor distances | **Incorrect for the chosen path; correct in general** | `app_max_batched` has no radius; every row is evaluated. k-stop paths clamp r to the feature count (`r.clamp(-1, features)`), and d ≤ valid ≤ F, so r = F never censors. Radius-limited M4-Q configurations *would* censor, but they are not used | `NO_NEIGHBOR` status kept for completeness; never produced in full-scan runs |

## 3. Additional baselines

| Claim | Class | Evidence | Action |
| --- | --- | --- | --- |
| Marginal surprise S_NB from PSI reference histograms | **Confirmed (adopted)** | Computable from `psi_bridge.psi_reference` expected proportions of H. It is the natural per-flow counterpart of marginal PSI. Its batch mean is invariant under within-batch column permutations, exactly like PSI | Gate (ii): kNN must beat S_NB within length |
| Flow-length-only baseline | **Confirmed (adopted)** | Length rarity from H. In the WL-AUROC estimand it equals 0.5 by construction; globally it is compared directly | PLAN §5, §6.3 |
| RF uncertainty only if a compatible CESNET classifier exists | **Confirmed as conditional; not applicable** | No CESNET classifier exists in the repository (no RF/classifier code in `experiments/cesnet_tls22_*.py`). The Android RF (`pipeline/classifier.py`) uses different data, features and labels | Not included; training one is out of scope |

## 4. Evaluation granularity

| Claim | Class | Evidence | Action |
| --- | --- | --- | --- |
| Separate per-flow OOD from batch-level PSI evaluation | **Confirmed** | PSI (`drift_psi.psi_from_bins`) is defined only on a window. v1 mixed per-flow τ with batch alarms in one section | Two tracks (PLAN §6.3, §6.4) |
| Natural ID batches and OOD-contaminated batches | **Partially confirmed (v1 resampled)** | v1 drew ID batches by resampling with replacement and injected U flows from any day | v2: consecutive same-day known-app batches; paired same-day contamination; threshold-free paired batch AUROC |
| Compare PSI, kNN and combination at matched false-alarm rates | **Confirmed (already required)** | v1 calibrated the combined OR rule to PSI's realized C1 rate (`Detectors` in `scripts/run_pilot.py`) | Kept; C2 false-alarm rate and natural-E alarm rate reported side by side |

## 5. Temporal and application separation

| Claim | Class | Evidence | Action |
| --- | --- | --- | --- |
| Avoid weekend-only calibration when evaluating weekdays | **Confirmed: a real flaw in v1** | v1 used C1 = 9 Oct and C2 = 10 Oct 2021 = **Saturday and Sunday**; E = 11–17 Oct = Mon–Sun | v2: H = Mon/Tue/Wed/Sat; C1 = Thu/Sun; C2 = Fri |
| Day-disjoint reference and calibration | **Partially confirmed** | v1 was already day-disjoint (H 4–8, C 9–10) but weekend-skewed | Kept day-disjoint in v2 |
| Multiple holdout folds | **Confirmed** | Label-count estimate: one 20% fold has only 8–15 effective app clusters (Kish), so a single draw is fragile | 5 folds; every app held out once; pooled inference |
| Category-disjoint evaluation | **Partially confirmed** | Feasible with the CATEGORY labels (21 categories), but it answers a different question (novel service type) | Secondary, after PASS |
| Vendor-disjoint evaluation | **Requires further investigation** | Staged data has numeric APP IDs only; `runs/m1_inspect/inspect.json` has no app names. A name mapping (e.g., from the datazoo) is not local | Not planned until a mapping is verified |
| Application/day-clustered confidence intervals | **Partially confirmed** | Apps are the binding units (above). E spans only 7 days, so a day-clustered interval is coarse | App-cluster bootstrap primary; day-block bootstrap sensitivity; report the wider |

## 6. Synthetic joint-distribution experiments

| Claim | Class | Evidence | Action |
| --- | --- | --- | --- |
| Independent column shuffling only as a PSI-invariance sanity test | **Confirmed** | Independently permuted columns produce rows whose PPI_LEN contradicts their padding pattern, which is physically impossible. Detecting them says little about real traffic | Sanity check only; the inconsistent-row share is reported |
| Length-conditioned block shuffling preserving physical constraints | **Partially confirmed** | `scenarios.ppi_block_shuffle` permutes PPI blocks only among equal-PPI_LEN rows, so length and padding stay consistent. **But** BYTES, DURATION, PPI_DURATION and PPI_ROUNDTRIPS are derived from the sequence and become inconsistent. Fully physical shuffles would need statistics recomputed from raw sequences | Main synthetic case, labelled as only partially physical |
| Synthetic traffic should not be primary evidence | **Confirmed** | — | Primary evidence is the real unseen-app holdout |

## 7. Stop criteria

| Claim | Class | Evidence | Action |
| --- | --- | --- | --- |
| Replace the arbitrary AUROC 0.60 rule with baseline-relative criteria | **Confirmed** | v1's G1 had no baseline, and its G2 compared only against length rarity, not marginal surprise | v2 gate: WL-AUROC beyond length, plus beyond S_NB, with CIs and fold consistency |
| Evaluate improvement over flow length and marginal surprise | **Confirmed** | — | Gate (i) and (ii) |
| Keep the pilot at 100K until metric and confounds are understood | **Confirmed** | — | 1M only after PASS |
| Do not scale to 1M without added information | **Confirmed** | — | FAIL and INCONCLUSIVE both block 1M |

## Not assessed

Any claim in the full review beyond these seven points. Please share the full text to complete this response.
