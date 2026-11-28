# Results so far: exactness and label-free diagnostics (no OOD outcome yet)

**No unseen-application OOD result exists yet.** Everything here was computed without week-41 OOD labels, and
none of it involves a holdout outcome, so it cannot have tuned the protocol-v2 gate. Machine: macOS ARM64,
Python 3.12, numpy 1.26.4, Rust release build. Every run used `nice`.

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
