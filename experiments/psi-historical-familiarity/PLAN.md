# Historical kNN familiarity versus PSI on CESNET-TLS22: compatibility analysis and protocol

**Status (2026-11-28): design plus one read-only feasibility probe. Nothing is implemented, no kNN was run, no
detector was changed.** Implementation waits for approval and for Copilot's E-A1 benchmark to finish, because
it shares this machine. Branch `experiment/psi-historical-familiarity-bitmap`, based on `dc438cd`.

The question: does adapting nearest-neighbour-distance out-of-distribution (OOD) scoring to our **exact
categorical bitmap kNN** give information that our **marginal PSI** drift detector does not? CESNET-TLS22 is the
primary dataset. External datasets are assessed in §8 but are not proposed yet.

## 1. Prior work and what is not claimed

- **Paper under study.** Zion et al. (2026), *Ultra Fast Encrypted Network Traffic Classification Based on
  Classification by Retrieval Powered by Out-of-Distribution*. The paper is not in the repository, and a web
  search (2026-11-28) did not locate it. The methodology below follows the project brief: packet-sequence
  representations, learned embeddings, HNSW retrieval with L2 distance, nearest-neighbour label as the class,
  and nearest-neighbour distance above a threshold as OOD. Per the brief, it is also evaluated on CESNET-TLS22.
  **None of this is verified against the PDF.** The same group's precursor is Lukach, Dubin, Dvir and Hajaj,
  *CBR: Adaptive Classification By Retrieval of Encrypted Network Traffic with Out-of-distribution*
  (arXiv:2403.11206, 2024).
- Nearest-neighbour-distance OOD detection is established, both in the paper above and in the wider OOD
  literature. **We claim no novelty for the concept.** No literature review was done, so no novelty claim of any
  kind is made.
- **In-repository negative precedent.** [Feature-overlap versus PSI](../../docs/developer/feature-overlap-feasibility.md)
  (Android, 1,000 reference flows, mean `1 − max similarity` per 200-flow window) found **no useful signal**. Its
  novelty alarms fired on 30–70% of control windows. This plan differs in four ways: a 1M-row reference, a labelled
  unknown-service holdout, marginal-preserving controls that hold PSI fixed by construction, and length
  stratification. Its failure mode (unfamiliar-but-benign traffic) is still the main risk here (§7).

## 2. CESNET feature compatibility (inspected, not assumed)

| Item | What the code and data show | Consequence |
| --- | --- | --- |
| Source | `~/data/cesnet-tls22/raw/CESNET-TLS22-XS.h5`, 10M rows, day tables `D20211004`–`D20211017` ([DATASET.md](../cesnet-tls22/DATASET.md)) | Already local; no download |
| Sample | `runs/m2_sample`: 1.4M W-2021-40 rows (hash-ranked) and 2,000 W-2021-41 rows; `*_labels.parquet` keeps `rank`, `day`, `row` | Day-level splits possible without re-reading the HDF5 |
| Bin edges | `cesnet_tls22_prepare.edges` = `drift_psi.fit_reference` (deciles, merged duplicates, constants dropped) on W-40 ranks 1.0M–1.1M only | **PSI and kNN use the same bins**, fit on historical data only |
| Encoding | `cesnet_tls22_prepare.stage` = `drift_psi.bin_indices` with those edges; int8 matrices in hash-rank order | The kNN matrix is exactly PSI's binned input. PSI is `psi_from_bins(ref, B)` on the same rows, with no second encoding |
| Schema / order | FS-B: 111 features (8 stats, 14 flag columns, 89 PPI cells), order from `stage.json`; FS-A: the 22 non-PPI columns; 5 constant features dropped (`FLAG_URG`, `FLAG_URG_REV`, `FLAG_ACK`, `FLAG_PSH`, `PPI_IPT_1`) | One feature list for both detectors; PSI's `ref` dict must be built in `stage.json` order |
| Bins per feature | 2–10 | Within the bitmap kNN limit of 15 |
| Missing values | The dataset has 0 non-finite values; staged matrices are complete; the kNN skips negative query values | No missing cells in practice. Padding is **not** missing (next row) |
| PPI padding | Positions ≥ `PPI_LEN` are 0 in all channels and are binned as ordinary values | Padding cells match trivially, so **d1 depends strongly on flow length** (§6 probe) |
| PSI "expected" | `fit_reference` takes proportions from its fit rows; staging keeps only edges | Recompute expected as `_smooth(bincount)` over the kNN reference rows, so both detectors share one reference population (documented deviation) |
| Labels | `APP` (191) and `CATEGORY` (21) in separate files; never features | Used for evaluation and holdout construction only |
| Certified oracle | `cesnet_tls22_knn_bench.distance_histogram` (NumPy, shares no code with Rust), cross-checked against `rust_native_stage.knn_oracle`; saved for 2,000 W-41 queries × 1M reference | d1 is directly verifiable; it gave the probe in §6 |

**Conclusion: compatible.** PSI and kNN can consume literally the same int8 batch. The one real incompatibility
is semantic: padding makes raw d1 partly a flow-length score.

## 3. Mapping the paper's methodology to ours

| Step | Paper (per brief, unverified) | Ours | Comparable? |
| --- | --- | --- | --- |
| Input | Packet sequences | FS-B includes the first 30 packets' IPT, direction and size (the same CESNET PPI field), plus flow statistics and flags | Same raw source, different representation |
| Representation | Learned embedding | Historical decile bins, no learning | **No** |
| Index | HNSW (approximate) | Exact bit-sliced plain bitmaps (`mantis` `Layout::Plain`, `Grouping::Tokens`) | **No**; ours has no recall loss |
| Distance | L2 in embedding space | Mismatches over the query's valid features (integer 0..111) | **No**; discrete, with heavy ties |
| Step 4: class = nearest label | Yes | Not used. Labels are evaluation-only (per-app maxima could provide it later) | Out of scope |
| Step 5: OOD = d1 > τ | Yes | d1 > τ, with τ from historical calibration data only | **Yes**: same decision rule |
| Unknown classes | Per brief, held-out classes | Proposed held-out APP set (§4.3) | Protocol-level only |
| Numbers | — | — | **Do not compare AUROC or speed numerically across the two works** |

## 4. Proposed temporal evaluation protocol

### 4.1 Roles (row-disjoint, day-ordered)

| Role | Rows | Days | Use |
| --- | --- | --- | --- |
| Edge fit | W-40 ranks 1.0M–1.1M (existing edges) | 4–10 Oct | Bins only (already fixed) |
| Reference **H** | W-40 ranks 0–1M with day ≤ 8 Oct (≈820K rows) | 4–8 Oct | kNN index and PSI expected proportions |
| Calibration **C** | W-40 draw ranks 1.1M–1.4M with day ∈ {9, 10} (≈54K rows) | 9–10 Oct | PSI thresholds, τ, and batch-alarm thresholds |
| Evaluation **E** | W-41, restaged per day (proposal: 5,000 rows/day = 35K; today only 2,000 exist) | 11–17 Oct | All reported results |

Ranks are disjoint row positions within day tables, so H, C and E share no records. Identical feature vectors
across roles are genuine familiarity and are kept (duplicates are retained, as everywhere in this project).
Caveat: edge-fit rows include days 9–10, which overlap C's days but not its rows. Edges are historical relative
to E. A dev run uses H truncated to 100K rows; the final run uses the full H.

### 4.2 Scores (independent; no trained fusion)

- **kNN familiarity, per flow:** exact d1(q) over H. With the full-scan path (§5) there is always a neighbour.
  With a radius-limited path a query reports `no_neighbor_within_radius`; it is never imputed. Secondary score:
  d10 (tie-inclusive 10th-neighbour distance).
- **Flow threshold τ:** the 0.95 and 0.99 quantiles of d1 on C (method `higher`, rule `d1 > τ`). Also
  **length-stratified τ** per `PPI_LEN` band (3–5, 6–9, 10–19, 20–29, 30), because of §6. Report the tie mass at τ.
- **Batch statistics:** mean, median, p90 and max d1; count and fraction with d1 > τ; no-neighbour count.
- **Batch alarms:** PSI uses the existing `drift_psi.calibrate(..., alpha=.05, q_feat=.99)` PSI-only rule, as
  the feature-overlap screen did. kNN alarms when the fraction above τ exceeds its (1 − α) quantile over null
  batches drawn from C. **C (combined)** = either alarm, each at α/2 (Bonferroni), plus the four-quadrant table.
  Quadrants are investigation categories, not security decisions.

### 4.3 Experiments

1. **Real temporal replay (descriptive).** E per day in batches of 500 against H. Report PSI, familiarity and
   quadrants. No ground truth for "drift", so this is description only.
2. **Unknown-service holdout (labelled OOD, closest to the paper).** Before any scoring, a seeded draw of 20% of
   APPs, stratified by CATEGORY, is removed from H and C. Their E flows are positives; known-APP E flows are
   negatives. Per-flow: AUROC, FPR at 95% TPR, TPR at τ, **overall and within each PPI_LEN band**. Batch-level:
   detection rate versus injected unknown share (0, 2, 5, 10, 25%) at matched null alarm rate for A, B and C.
   Needed because the probe shows no W-41 query APP is absent from W-40.
3. **Controlled shifts built from held-out real C rows** (to replace synthetic-only cases):
   1. stable replay: resampled C;
   2. familiar composition shift: CATEGORY-reweighted resampling of C (marginals move, rows stay real);
   3. **novel joint combinations**: within a batch, independently permute each feature column (or only the PPI
      block against the stats block, for a milder dose). **Every marginal histogram of the batch, and therefore
      every PSI value, is exactly unchanged.** This is checkable bit for bit, so any PSI difference is a bug.
      Dose-response over the permuted-row fraction p ∈ {0, .1, .25, .5, 1};
   4. combined: composition shift plus permutation, and unknown-APP injection.
4. **Synthetic unit cases** (small, in tests) for the same four scenarios with known ground truth.

**Labels and leakage rules:** APP/CATEGORY only select holdouts and score results. τ, PSI thresholds and the
holdout draw never see E. Every role's row hash is recorded.

## 5. Minimal implementation changes

| Change | Size | Notes |
| --- | --- | --- |
| **Rust: none required for d1.** `mantis_bench build --layout plain --grouping tokens`, then `mantis_bench appmax` with bounds `[0, N]` returns the exact maximum match count and valid count per query: d1 = valid − max. Full scan, no radius, no k-stop, plain layout, no RRR | 0 lines | Already tested against brute force (`tests/appmax.rs`: plain/RRR, heap/mmap, batches 1–64, multi-chunk) and wrapped by `hsim.similarity.RustBackend` |
| Optional Rust helper: `nearest_distance(&Histogram, q)` in a **new** `familiarity.rs`, for k-stop with config (1, r) (faster; gives `no_neighbor_within_radius` and d_k) | ~40 lines + tests | Only if appmax throughput is insufficient. Adds one `pub mod` line to `lib.rs`; `knn.rs` and `mantis_bench.rs` (which Copilot is editing) stay untouched |
| `cesnet_tls22_prepare.sample`: optional `--query-rows` (default 2000) for per-day W-41 restaging | ~5 lines | Default behaviour unchanged; new output directory |
| `experiments/psi-historical-familiarity/`: roles, PSI-reference builder (reusing `drift_psi`), familiarity wrapper, scenario generators, report | ~400 lines Python | Reuse `drift_psi.psi_from_bins` / `calibrate` / `alarms` unchanged. Validation gate untouched |
| Tests | ~25 cases | d1 vs `distance_histogram`, identical/one/multi mismatch, missing query values, unseen categories, duplicates, ties, radius, multi-chunk (>64,512 rows), batch invariance, day disjointness, τ boundary, aggregation, column permutation leaves PSI bit-identical, PSI/kNN on one batch |

## 6. Feasibility probe (read-only, existing oracle files)

`python -I experiments/psi-historical-familiarity/scripts/oracle_d1_probe.py` reads the saved oracle histograms
(1M W-40 reference × 2,000 W-41 queries). No kNN was run. Results (2026-11-28):

| | FS-A (22 features) | FS-B (111 features) |
| --- | --- | --- |
| P(d1 = 0): an identical historical flow exists | 0.76 | 0.20 |
| d1 median / p90 / p99 / max | 0 / 1 / 2 / 4 | 4 / 19 / 31 / 38 |
| τ = q.95 of the first 500 queries; share of the other 1,500 above it | τ = 1; 4.5% | τ = 24; 4.1% |
| W-41 queries whose APP is absent from W-40 | 0 | 0 |
| Spearman(d1, log APP reference support) | −0.05 | −0.03 |
| Spearman(d1, PPI_LEN) | 0.04 | **0.66** |

Reading:

- FS-A d1 takes only five values and is mostly 0, so it is too coarse to be a primary score. Use FS-B.
- FS-B d1 is driven by flow length: mean 0.85 for 3–5 packets versus 14.7 for 30 packets, so a single global τ
  mostly flags long flows. Stratified τ and stratified AUROC are therefore mandatory, not optional.
- Within this probe, d1 barely tracks how rare an app is in history, and a temporal split alone gives no
  unknown-service positives. That is why the app holdout (§4.3.2) is required.
- These 2,000 queries are all W-41 (the M4-Q "cal"/"eval" names are query halves, not historical calibration),
  so the τ split here is illustrative, not the protocol.

## 7. Resource requirements (estimates, except where measured)

| Item | Estimate | Basis |
| --- | --- | --- |
| Index | FS-B plain-tokens payload ≈ 63 MB at 1M rows (≈ 51 MB at 820K: 13 of 16 row chunks); ≈ 8 MB at 100K (2 chunks) | M4-M1 measured 62,834,688 B at 1M |
| d1 queries (appmax, full scan) | Hundreds of queries/s at 1M FS-B, single thread (not measured on CESNET) | M4-Q full-scan arms: B 147–305 q/s at 1M FS-B |
| Query volume | ≈ 35K E + ≈ 50K C null-batch queries + ≈ 20K controlled-shift queries | §4 |
| Wall time | ≈ 5–15 min per full 1M pass; ≈ 10× less at the 100K dev size | Above |
| Oracle checks | NumPy oracle on a fixed 500-query subset at 1M and all queries at 100K | 84 s for 2,000 FS-A queries at 1M (measured) |
| PSI | < 1 s per scenario (bincounts) | — |
| Memory | Index heap ≈ 63 MB (or mmap); Python < 1 GB | — |
| Restaging W-41 | One bounded HDF5 pass; minutes | M2 `sample` |

No Docker, no AWS, no RRR. Everything runs single-process after E-A1 finishes.

## 8. External datasets (assessment only; nothing downloaded)

From general knowledge of these datasets; **verify before any use**.

| | MIRAGE-2019 | MTA (malware-traffic-analysis.net) |
| --- | --- | --- |
| Content | Labelled mobile-app traffic from instrumented Android devices; benign apps only | Incident PCAPs from infected Windows hosts; mixed protocols |
| Features | Per-packet size, direction and IAT for leading packets: PPI-like features can be built; TLS-only filtering needed | Raw PCAP. Needs a flow exporter that reproduces CESNET's PPI, statistics and flags exactly; preprocessing is substantial |
| Categorical representation | Rebuildable, but edges must be refit on MIRAGE's own historical split; CESNET edges do not transfer | Same, and the benign population is undefined |
| Benign / malicious controls | Benign only | Malicious, without a matched benign control at the same vantage point |
| Cross-dataset with a CESNET reference | **Not meaningful.** Device-side versus ISP-backbone vantage, different era and apps make everything unfamiliar | **Not meaningful**, for the same reason; unfamiliar ≠ malicious |
| Possible value | Within-dataset replication of the app-holdout protocol | Low; incident-level labels and no controls |

Recommendation: no external dataset until the CESNET results exist. MIRAGE-2019 can be considered afterwards as a
within-dataset replication. MTA is not recommended for this question.

## 9. Possible contributions and limitations

**If results are positive, the possible contributions are:** exact (recall-1) nearest-neighbour familiarity at
1M-row scale in bounded memory, so ANN recall is not a confound; a controlled demonstration, with PSI invariance
by construction, of whether exact joint familiarity sees shifts marginal PSI cannot; measured overhead of adding
the familiarity layer to batch monitoring.

**Limitations known now:** d1 is discrete and tie-heavy; it is confounded with flow length; the XS sampling
procedure is undocumented, and per-service collection sampling (1:15) distorts reference frequencies; there are
no malicious labels, so OOD means *unseen service*, not attack; calibration (days 9–10) and evaluation (W-41) are
in different weeks, so normal weekly change is included in every E result; PSI is batch-level and kNN is
flow-level, so they are compared only at batch level at matched null alarm rates; there is a prior negative
Android result; and the paper's own CESNET protocol is unverified.

## 10. Pre-registered 100K pilot (frozen 2026-11-28, before any pilot data was scored)

Approved with these requirements: FS-B is primary and FS-A secondary; flow length is a major confound with
its own baseline; the holdout is excluded from history **and** calibration; the combined alarm is matched to
PSI's false-alarm rate; and the shuffle experiment is a controlled synthetic test with a PSI bit-identity check.

**Roles.** Every role excludes the held-out APP set U (§4.3.2):

| Role | Rows | Purpose |
| --- | --- | --- |
| Edge fit | W-40 ranks 1.0M–1.1M, day ≤ 8 Oct | `drift_psi.fit_reference` refit (strict: no U, no later days); the bins for both detectors |
| H | The first 100,000 W-40 ranks in 0–1M with day ≤ 8 Oct | kNN index and PSI expected proportions |
| C1 | W-40 draw ranks 1.1M–1.4M, day 9 Oct | τ, length statistics, all batch thresholds |
| C2 | W-40 draw ranks 1.1M–1.4M, day 10 Oct | Independent null: false-alarm rates and S0–S3 source rows |
| E | 35,000 W-41 rows (hash ranks 0–34,999, seed 20261128; ranks 0–1,999 must reproduce the staged queries) | Evaluation. U flows are positives; flows of apps present in H are negatives; other apps are reported and excluded |

**U.** Apps of the 1.4M sampled W-40 rows, grouped by majority CATEGORY. In each category, order apps by
`mix64(20261128 ^ APP)` and take the first `floor(0.2·n + 0.5)`. Labels select U and score results only.

**Per-flow scores.** d1 = valid − max from `mantis_bench appmax`, bounds [0, |H|], plain layout, heap mode.
Length-residualized d1: `(d1 − μ_C1(L)) / max(σ_C1(L), 1)` per exact PPI_LEN L; a length with fewer than 30
C1 rows uses its band instead. **Length-only baseline:** `−log((n_H(L) + 1) / (|H| + 28))`, the rarity of
the flow's length in history. Bands: 3–5, 6–9, 10–19, 20–29, 30. AUROC uses mid-ranks for ties; confidence
intervals use an app-cluster bootstrap (1,000 resamples).

**Stop gate (FS-B).** Both must hold, or the pilot stops: no PSI-integration claims and no 1M run.

- **G1:** d1 AUROC ≥ 0.60 in a majority of the eligible length bands (≥ 30 positive and ≥ 30 negative flows).
- **G2:** global AUROC(residualized d1) − AUROC(length-only) ≥ 0.05, with the bootstrap 95% CI lower bound > 0.

**Batch layer** (batch size 500; resampled with replacement unless stated):

- **PSI alone:** `drift_psi.calibrate(alpha=.05, q_feat=.99)` on 1,000 C1 batches; alarm = `alarms(...)['psi']`,
  the PSI signal exactly as deployed. Its realized C1 false-alarm rate r is the common target.
- **kNN alone:** s = share of flows with d1 above their band's τ (the C1 0.95 quantile, method `higher`);
  alarm when s exceeds the smallest t with P_C1(s > t) ≤ r.
- **Length-only:** the same construction on the length-rarity score.
- **Combined:** PSI (K ≥ m_c) or kNN (s > t_c), each calibrated at r/2 on C1. The budget is halved again until
  the joint C1 rate is ≤ r. False-alarm rates are reported on 500 C2 batches.
- **Reporting rule:** a higher alarm count alone is not an improvement. Detection is reported only with the C2
  false-alarm rate beside it, with Wilson intervals.

**Scenarios:**

| | Scenario | Type |
| --- | --- | --- |
| S0 | C2 stable (null) | Real |
| S1 | C2 rows resampled with CATEGORY weight ∝ share^−0.5 | Real rows, synthetic mix |
| S2a | Controlled synthetic: in a fraction p ∈ {.1, .25, .5, 1} of a batch's rows, every column is permuted independently | Synthetic. PSI must be bit-identical to the unshuffled batch |
| S2b | Controlled synthetic: the 89-cell PPI block is permuted among rows **with equal PPI_LEN**, p ∈ {.25, 1} | Synthetic. Length stays consistent; PSI bit-identical |
| S3 | S1 plus S2b at p = .25 | Synthetic |
| S4 | E known-app batches with U flows injected at shares {0, .02, .05, .10, .25} | Real; 0% is the week-41 baseline |
| S5 | Real replay: consecutive 500-flow batches of known-app E flows per day | Real; descriptive quadrants |

S0, S1 and S4 use 200 batches each; S2 and S3 use 40 batches per dose (they need new queries).

## 11. Recommendation

**Proceed, staged and gated, after E-A1 finishes:**

1. Build the roles, the PSI-reference builder and the appmax d1 wrapper (no Rust change). Verify d1 against the
   oracle, and verify that column permutation leaves PSI bit-identical.
2. Run the unknown-service holdout at 100K. **Pre-registered gate:** if FS-B length-stratified per-flow AUROC is
   below 0.60 in a majority of PPI_LEN bands, report a negative result and stop before the PSI-combination work.
3. Otherwise run the controlled shifts, the real W-41 replay and the 1M final pass, then write README,
   ARCHITECTURE, RESULTS and limitations.

Do not start with the external datasets.
