# Results: protocol-v2 100K pilot (§0) and the earlier label-free diagnostics (§1–4)

Sections 1–4 were computed before any holdout outcome existed and could not have tuned the gate. Section 0 is the
pre-registered pilot (gate frozen in PLAN §7; code committed in `1eddfa2` before scoring). Machine: macOS ARM64,
Python 3.12, numpy 1.26.4, Rust release build. Every run used `nice`.

## 0. The 100K pilot (2026-11-28): **gate PASS**; batch thresholds did not transfer

**Setup.** Protocol v2 (PLAN §6):
- **Roles:** H = 100,000 W-40 rows on Mon/Tue/Wed/Sat; C1 = 20,000 on Thu/Sun; C2 = 20,000 on Fri;
  E = 70,000 W-41 rows (Mon–Sun).
- **Folds:** 5 category-stratified application folds over 191 apps. Every app is held out exactly once, and its
  rows are removed from the edge fit, H, C1 and C2 (0 leaked rows, checked).
- **Evaluation flows:** 70,000 positive and 279,996 negative flow evaluations from 187 apps; 4 "other" flows excluded.
- **Encoding:** the W-41 restage reproduces the staged M2 queries bit for bit, and the binning reproduces the
  staged M2 reference rows.

Evidence: `evidence/pilot_100k_20261128/` (summaries plus SHA-256 hashes of the raw outputs, which are in
`~/data/cesnet-tls22/familiarity/`).

### 0.1 Exactness and cost

| Check | Result |
| --- | --- |
| appmax d1 vs NumPy oracle | 0 mismatches (5 folds × 500 queries, FS-B and FS-A) |
| Mean top-10 from k-stop cells vs oracle | 0 mismatches (5 × 100) |
| First non-empty top-10 level vs appmax d1 | Equal on all 350,000 E queries |
| FS-B index at 100K rows | 7.9 MB file; build 53–103 ms; load about 1.7 ms; 13 MB process RSS |
| Throughput (single thread, batch 8) | appmax 4,227–5,412 q/s; k-stop top-10 1,765–2,129 q/s |
| Batch overhead per 500 flows | PSI 1.9 ms (median); kNN about 0.1 s of appmax queries (≈ 5,000 q/s), excluding index load |
| Wall time | Restage 13 s; prepare 24 s; score 599 s (mostly oracle checks and process starts); gate 105 s; batches 43 s. Peak RSS ≤ 0.92 GB |

### 0.2 Per-flow unseen-application OOD (the gate; pooled over folds; app-cluster bootstrap, 1,000 resamples)

| Score | Within-length AUROC (95% CI) | Global AUROC | App-weighted within-length |
| --- | --- | --- | --- |
| **d1 (FS-B)** | **0.803 (0.761–0.844)** | 0.745 | 0.760 |
| Mean top-10 (FS-B) | 0.769 (0.726–0.814) | 0.702 | 0.717 |
| S_NB marginal surprise (FS-B) | 0.512 (0.505–0.519) | 0.507 | 0.506 |
| Flow-length rarity | 0.500 (by construction) | 0.511 | 0.500 |
| d1 (FS-A, 22 features) | 0.672 (0.630–0.716) | 0.692 | 0.637 |
| S_NB (FS-A) | 0.518 | 0.517 | 0.505 |

**Gate (PLAN §7): PASS.**
- **Beyond length:** 0.803 − 0.5 = 0.303 (CI lower bound 0.761 > 0.5).
- **Beyond S_NB:** +0.292 (CI 0.255–0.327).
- **Folds:** positive in 5 of 5 (+0.245 to +0.321).
- **Exactness:** 0 oracle mismatches.
- **Calibration stability:** C2 exceedance at nominal 5% is 4.6% (global) and 4.8% (band).

The day-block bootstrap gives narrower intervals (d1 0.793–0.820). By E day, d1 is 0.787–0.809 on weekdays and
0.848–0.851 on Sat/Sun.

Within-length AUROC of d1 by band (positives / negatives):

| 3–5 (3,968 / 15,872) | 6–9 (12,663 / 50,652) | 10–19 (34,858 / 139,428) | 20–29 (7,701 / 30,804) | 30 (10,810 / 43,240) |
| --- | --- | --- | --- | --- |
| 0.722 | 0.839 | 0.889 | 0.818 | 0.687 |

S_NB is 0.504–0.519 in every band. By exact length, d1 ranges from 0.687 (30 packets) to 0.925 (13 packets).

**At controlled false-positive rates** (τ from C1 only; FPR measured on E known-app flows, a week later):

| Rule | q = 0.90: TPR / FPR | q = 0.95: TPR / FPR | q = 0.99: TPR / FPR |
| --- | --- | --- | --- |
| d1, global τ (paper-faithful) | 0.236 / 0.105 | 0.118 / 0.047 | 0.032 / 0.009 |
| d1, band τ | 0.395 / 0.106 | 0.213 / 0.052 | 0.043 / 0.009 |
| S_NB, band τ | 0.107 / 0.103 | 0.055 / 0.051 | 0.012 / 0.011 |
| Length rarity, global τ | 0.091 / 0.087 | 0.046 / 0.044 | 0.006 / 0.006 |

Reading:
- Historical familiarity **ranks** unseen-application flows well beyond flow length and marginal surprise, and
  its calibrated false-positive rates transfer to the following week.
- At low FPR it catches only a minority of unseen-app flows. d1 is discrete and tie-heavy, and many unseen-app
  flows have an exact or near twin from another application.
- Band-stratified τ nearly doubles TPR over the paper-faithful global τ at equal FPR.

### 0.3 Batch track (500-flow batches; 5 folds; confirmatory because the gate passed)

**Threshold-free, paired** (each contaminated batch against its own clean natural twin; same-day unknown-app flows
replace a share s of positions). Mean over folds, with fold range:

| Share s | kNN (share above band τ) | PSI (K, deployed statistic) | PSI (mean) | S_NB batch | Length |
| --- | --- | --- | --- | --- | --- |
| 2% | **0.569** (0.563–0.580) | 0.499 | 0.503 | 0.498 | 0.503 |
| 5% | **0.678** (0.659–0.700) | 0.515 | 0.511 | 0.499 | 0.506 |
| 10% | **0.818** (0.794–0.855) | 0.548 | 0.555 | 0.503 | 0.511 |
| 25% | **0.981** (0.967–0.991) | 0.762 | 0.770 | 0.494 | 0.504 |

**Thresholded detectors** (calibrated on 1,000 C1 batches at PSI's realized C1 rate r = 1.1–1.6%; pooled alarms
over 540 natural E batches):

| | PSI | kNN | Combined (PSI or kNN) | S_NB | Length |
| --- | --- | --- | --- | --- | --- |
| **C2 null (independent day)** | **1.2%** | **6.0%** | **3.2%** | 3.1% | 1.1% |
| E natural known-app batches (no contamination) | 15.2% | 16.9% | 21.7% | 2.6% | 0.6% |
| E + 2% unknown apps | 15.6% | 25.7% | 28.3% | 2.8% | 0.7% |
| E + 5% | 15.6% | 39.6% | 38.0% | 3.0% | 0.9% |
| E + 10% | 15.0% | 64.6% | 63.7% | 5.2% | 1.1% |
| E + 25% | 38.9% | 97.0% | 98.0% | 6.7% | 1.7% |

**The false-alarm rates are NOT matched on held-out null data.** The kNN and combined thresholds, matched to PSI on
C1 by construction, give 6.0% and 3.2% on C2 against PSI's 1.2%, with fold-to-fold variation from 2.4% to 14.0%
for kNN. The discrete, tie-heavy d1 makes the C1 exceedance share sit below its nominal level, and the batch
threshold inherits that. Per the reporting rule, **no detection gain is claimed from these thresholded counts**.
The threshold-free paired AUROC above is the valid comparison. On uncontaminated week-41 traffic, PSI and kNN
both alarm on about 15–17% of batches (week shift).

**Real replay (Experiment C; descriptive; fold 0; no ground truth):**
- PSI alarms concentrate on **Sat/Sun 16–17 Oct** (86% and 71% of batches).
- kNN alarms concentrate on **Mon–Thu 11–14 Oct** (37–71%); no kNN alarm on Fri–Sun.
- Quadrants: 54 stable and familiar, 33 low-drift and unfamiliar, 12 drift and familiar, 0 drift and
  unfamiliar. The two signals fire on different days. This is complementary, but it is not evidence of usefulness.

**Status of the batch-threshold result (decision of 2026-11-28):**
- The thresholds are **not** adjusted post hoc, and random tie-breaking is not adopted as the operational fix.
- The paired batch AUROC above stands as threshold-free evidence.
- Thresholded PSI + kNN batch detection is **exploratory** until a separately pre-registered calibration protocol
  is validated on independent days.

### 0.4 Controlled synthetic checks (fold 0; 40 batches each; NOT realistic traffic)

| Manipulation | PSI bit-identical | Batch S_NB bit-identical | Rows length-consistent | Unfamiliar share of shuffled rows (before → after) | Batch alarms: PSI / kNN / combined |
| --- | --- | --- | --- | --- | --- |
| Column shuffle, p = .25 | 40/40 | 40/40 | 0% | 0.048 → 0.867 | 0% / 100% / 100% |
| Column shuffle, p = 1 | 40/40 | 40/40 | 0% | 0.051 → 0.872 | 0% / 100% / 100% |
| Equal-length PPI-block shuffle, p = .25 | 40/40 | 40/40 | 100% | 0.049 → 0.117 | 0% / 75% / 52.5% |
| Equal-length PPI-block shuffle, p = 1 | 40/40 | 40/40 | 100% | 0.048 → 0.128 | 0% / 100% / 100% |

Column-shuffled rows are physically impossible (0% length-consistent), so that case is only the PSI-invariance
sanity check. The length-consistent block shuffle is invisible to PSI and S_NB by construction, yet it raises the
kNN statistic. Per row the effect is modest (11.7–12.8% unfamiliar; 142 and 329 shuffled rows still have an exact
historical twin).

### 0.5 What this does and does not show

- **Shows:** with exact categorical retrieval, the paper's nearest-neighbour OOD rule carries per-flow information
  about unseen services beyond flow length and marginal surprise. The signal holds across five app folds, a week
  boundary and app-clustered uncertainty. In threshold-free batch comparisons, small unknown-app contamination
  moves the kNN statistic long before PSI's.
- **Does not show:** malicious-traffic detection (CESNET has no malware); a usable low-FPR per-flow detector (TPR
  21% at 5% FPR); thresholded batch gains at a matched false-alarm rate (calibration did not transfer); results
  at 1M; comparability with the paper's numbers.

## 1. Exactness of the d1 path

| Check | Result |
| --- | --- |
| `cargo test --release --test familiarity_d1` (`rust/flow_index/tests/familiarity_d1.rs`) | **3/3 passed.** `appmax` with bounds `[0, rows]` gives the brute-force global d1. It agrees with the first non-empty level of the full histogram and of k-stop (1, r) for every r in 0..F+1 (plain file in heap and mmap modes, and in-memory bitmap). Covers missing values, duplicates, ties, OOV and unused-token bins, all-missing queries, batches 1/3/8/64, and 2 × 64,512 + 333 rows |
| `python -m unittest discover -s experiments/psi-historical-familiarity/tests`, with `FAM_RUST_BIN` | **23/23 passed**, including both `mantis_bench` end-to-end tests against the NumPy oracle |

## 2. Re-verified oracle probe (1M W-40 reference × 2,000 W-41 queries; `scripts/oracle_d1_probe.py`)

| | FS-A | FS-B |
| --- | --- | --- |
| P(d1 = 0) | 0.76 | 0.20 |
| d1 median / p90 / max | 0 / 1 / 4 | 4 / 19 / 38 |
| Spearman(d1, PPI_LEN) | 0.04 | 0.66 |
| W-41 apps absent from W-40 | 0 | 0 |

## 3. Padding audit (200,000 W-40 rows, M2 edges; `padding_diagnostic.py audit`)

| Channel | Positions with a padding-only bin | Largest share of real values in the padding bin | Note |
| --- | --- | --- | --- |
| IPT (29 cells) | 0 | 0.78 | Real zero gaps are common (45–78% at positions 3–30), so padding is indistinguishable |
| DIR (30) | 24 | 0.21–0.47 at positions 4–6, where padding exists (0.7–6% of cells) | Positions 1–3 can never be padding (PPI_LEN ≥ 3), so their collisions are irrelevant |
| SIZE (30) | 23 | ≤ 0.09 at positions 4–7 | Same; no collision from position 8 on |

## 4. Distance-metric diagnostic (30K W-40 reference on Mon/Tue/Wed/Sat; 1,000 W-40 queries on Thu/Fri/Sun; FS-B; brute force; `padding_diagnostic.py distances`)

| Metric | Distinct d1 | Spearman(d1, L) | Spearman(d1/valid, L) | Spearman(top-10, L) | ρ(d1, top-10) |
| --- | --- | --- | --- | --- | --- |
| Hamming (current) | 41 | 0.660 | 0.660 | 0.726 | 0.946 |
| Padding-masked Hamming (query side) | 42 | 0.665 | 0.428 | 0.735 | 0.947 |
| Padding-masked ordinal | 76 | 0.622 | 0.411 | 0.682 | 0.938 |

Mean d1 by PPI_LEN band (Hamming → masked Hamming):

| Band | 3–5 | 6–9 | 10–19 | 20–29 | 30 |
| --- | --- | --- | --- | --- | --- |
| Rows | 45 | 204 | 464 | 127 | 160 |
| Mean d1 (Hamming → masked) | 1.89 → 1.80 | 4.03 → 3.92 | 9.23 → 8.71 | 19.5 → 18.2 | 20.7 → 20.7 |
| Exact historical twin (d1 = 0) | 38% | 21% | 3% | 0% | 0% |

The ordinal-equals-thermometer-Hamming identity held on the checked subset. Run time was 15.2 s, with 0.56 GB
peak RSS.

**Reading:** masking the padding does not remove the length dependence. It is intrinsic: short flows have few real
degrees of freedom and are often exact repeats. Hence the within-length primary estimand and the S_NB and
length baselines in PLAN v2. Absolute d1 values depend on the reference size (30K here); the pilot uses 100K.
