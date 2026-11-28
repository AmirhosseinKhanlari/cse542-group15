# Zion et al. (2026): paper review

**Source read in full: the SSRN preprint** (47 pages, labelled "This preprint research paper has not been peer
reviewed"; abstract_id 7004147). The local copy is
`references/ssrn-7004147.pdf` (SHA-256 `408ef24c…99eed3`). It is Git-ignored and not committed.

- **Text extraction:** `pypdf`. Equations and figure text come from the extracted text layer, so figure *values*
  are cited only where they also appear in captions or prose.
- **Published version:** Y. Zion, A. Dvir, C. Hajaj, R. Dubin, N. Filber, *Computer Networks* 289 (2026)
  112739, doi:10.1016/j.comnet.2026.112739. **Not read:** the publisher blocks automated access (HTTP 403).
  Differences between preprint and published version are therefore unknown, except one: the authors' lab page
  quotes "184 application classes" and "up to 0.92 AUROC", while the preprint abstract says 187 classes and 0.90.
- **Correction to earlier notes:** the claims marked "brief, unverified" in earlier versions of this file and
  PLAN.md are now checked below. Two were wrong: the preprint evaluates **no MTA and no MIRAGE-2019 data**, and its
  threshold τ is **not calibrated**.

## 1. Verified methodology

| Item | What the preprint says | Where |
| --- | --- | --- |
| Handcrafted (HC) vector | 17 statistics + N signed packet sizes (positive = client→server). The 17 are: 4 size statistics (min, max, mean, std), 2 size-delta statistics, 2 packets-per-second, and 9 inter-arrival statistics (min, max and mean for bidirectional, forward and backward). Dimension 17 + N | §3, Table 1 |
| HC variants | ANN-raw: raw values indexed directly. ANN-norm: a learned per-feature weight ("LearnableScaler", the W-vector) trained with batch-hard triplet loss; it reweights but does not reduce dimension. RF is trained on raw values | §3 |
| Learned embeddings | CNN (4 dilated residual 1-D blocks, 3→32→64→128→128) or MLP (128-64-32). Input is a 3 × N matrix (IAT, direction, size) with per-channel batch normalization. Output is a d-dimensional, L2-normalized embedding; d ∈ {16, 32, 64, 128}, only d = 128 reported | §3 |
| Backbone training | Cosine head plus cross-entropy and SupCon loss; balanced batches of 32 classes × 4; AdamW. The head is discarded and the backbone frozen permanently; one backbone per packet budget N | §3, §4.3 |
| CBR | Elasticsearch `dense_vector` with HNSW, **m = 16, ef_construction = 100, `l2_norm` similarity**. "Its nearest indexed neighbor determines the predicted label", so classification is **single-nearest-neighbour** | §3.1, §4.2 |
| Query parameters | **num_candidates = 10 for classification, 100 for OOD** ("trading retrieval accuracy against latency"). k is not stated separately. Score = 1/(1 + d²), so d = √(1/score − 1) | §4.2 |
| Few-shot adaptation | Insert K vectors per unseen class into the live index (no parameter update). RF is retrained from scratch on base plus K | §3.2 |
| CBR OOD rule | OOD(x) = 1[min_c d(z(x), r_c) > τ], with r_c the nearest indexed vector of class c and d the L2 distance. Minimizing over classes of class-nearest neighbours equals the **global nearest-neighbour distance**. **A single global τ**, with no per-class statistics | §3.3 Eq. 1; Fig. 1 ("L2 dist to NN > τ") |
| Threshold procedure | **τ is not calibrated.** "Rather than calibrating a single threshold value", OOD is evaluated over a fixed 17-point grid of Elasticsearch scores (1.0 … 10⁻⁵). **AUROC (threshold-free) is the primary metric.** Table 3 operating points are **Youden-optimal points on the evaluation data** at N = 15 | §4.2, §5.4, Table 3 |
| OOD evaluation sets | In-distribution = the base test set; OOD = test flows of the **unseen few-shot classes**. On CESNET these are the 9 classes of Table 2a, **2,096 flows in total**, several with fewer than 100 flows | §5.4, Table 2a |
| Datasets | **CESNET-TLS22: a single day** (15,200,175 flows; 187 classes after dropping classes with fewer than 100 samples; 21 categories) and **proprietary Radcom** (35 classes, 13,893 flows; 16-class base index). No MTA, no MIRAGE | §4.1 |
| Packet budget | N ∈ {5, 10, 15, 20, 25, 30} | §4.2 |
| "Temporal dynamics" | §5.2 is about the **packet budget N**, not calendar time. The paper has no temporal train/test separation | §5.2 |
| Hardware | 2 × Xeon Silver 4410Y, 251 GB RAM, 3 × RTX A4500; Elasticsearch 9.1.0, scikit-learn 1.7.1 | §4.4 |

## 2. Verified results (CESNET unless stated)

| Result | Value | Where |
| --- | --- | --- |
| Macro F1 (mean over N) | CNN-CBR 0.923 vs CNN-RF 0.925; MLP-CBR 0.871 vs MLP-RF 0.876; HC-RF beats HC-CBR by 0.133 | §5.1 |
| Representation ranking | CBR: CNN > MLP > HC. RF: HC most competitive; RF is ahead of CBR for every backbone | §5.1 |
| Training time (CBR vs RF) | 133 s vs 1,270 s (CNN); 146 s vs 7,400 s (MLP); 44 s vs 1,926 s (HC) | §5.1, Fig. 5a |
| Few-shot adaptation (K = 5) | CBR 1–4 s vs RF 1,605–7,428 s; CNN-CBR few-shot F1 0.725 vs RF 0.572; **HC-RF 0.723 vs HC-CBR 0.570** | §5.3, Fig. 5b |
| CBR OOD AUROC (mean over N) | **CNN 0.904, MLP 0.889, HC 0.791** | §5.4 |
| Range over N | CNN-CBR 0.844–0.941 (0.932 at N = 5) vs CNN-RF 0.896–0.907. **HC-RF 0.893–0.931 vs HC-CBR 0.758–0.861**: handcrafted features are better served by the RF baseline | §5.4 |
| ROC at N = 15 | CNN 0.9069, MLP 0.8915, HC 0.7995 | Fig. 9a |
| Youden points at N = 15 | CNN-CBR τ = 0.198, sensitivity 93.6% / specificity 79.1%. MLP-CBR τ = 0.072, 85.1% / 81.9%. **HC-CBR τ = 146.1, 91.5% / 63.2%**, called "degenerate" (in- and out-of-distribution scores overlap heavily) | Table 3a |
| Radcom CBR OOD | 0.730 / 0.682 / 0.628 (CNN / MLP / HC); Youden specificity about 46–48% | §5.4, Table 3b |

## 3. Internal inconsistencies

1. **RF OOD baseline:** Fig. 1, §3.3 and Experiment 2 (§4.3) say **Isolation Forest** ("contamination set to
   auto"). §5.4 says "RF uses **one minus the maximum class probability** as a proxy anomaly score". The text does
   not say which one produced the RF OOD curves in Fig. 8. The HC-RF versus HC-CBR comparison cannot be interpreted
   until this is resolved.
2. **Class counts:** 187 (abstract, §1.1, §4.1, Fig. 3) versus 184 (Fig. 4, 5 and 8 captions, §5.1). The lab page
   uses 184.
3. **Dataset count:** §4.1 says "We conduct independent experiments on **four** datasets"; only two are described
   and used.
4. **Headline AUROC:** the abstract and conclusion say "up to 0.90", while §5.4 reports CNN-CBR up to 0.941 at
   individual N. The published-version abstract (lab page) says 0.92.
5. **Specificity definition:** Table 3's "Spec." is described both as "base-class precision" and as "base-class
   retention rate". These are different quantities; retention (true-negative rate) is the one that fits Youden's J.
6. **Equation 1 notation:** the minimum is written over classes of the class-nearest vector r_c, which equals the
   global nearest-neighbour distance. The text and Fig. 1 describe it as the distance to *the* nearest neighbour.
   Consistent in effect, but with num_candidates = 100 the retrieved neighbour is approximate.

## 4. Paper versus this project

| Aspect | Zion et al. 2026 (verified) | Ours | Provenance |
| --- | --- | --- | --- |
| Flow representation | HC 17 + N continuous values, or a learned 128-dimensional L2-normalized embedding of 3 × N | FS-B: 111 decile-binned categorical features (8 statistics, 14 flags, 89 PPI cells = 30 packets × IPT/DIR/SIZE minus a constant); FS-A: the 22 non-PPI features | Existing engineering |
| Feature extraction | Backbone trained on base classes, then frozen | `drift_psi.fit_reference` edges per fold, refit without the held-out apps; no learning | Existing, plus a proposed strict per-fold refit |
| Retrieval | HNSW (approximate), num_candidates 10 / 100 | Exact full scan over plain bit-sliced bitmaps (`appmax`, bounds [0, N]); recall 1 | Existing engineering |
| Distance | L2 | Mismatch count over valid features (tie-heavy integer) | Existing engineering |
| OOD score | Distance to the nearest indexed vector | d1 = exact global nearest-neighbour distance | **Borrowed methodology**, adapted to categorical distance |
| Threshold | One global τ; evaluated over a fixed grid, AUROC primary, Youden points chosen on the evaluation data | Global τ (paper-faithful) **and** band-stratified τ, both fixed on held-out *historical* calibration days (C1) before evaluation; realized rates on an independent null day (C2) | Borrowed global-τ idea; calibration protocol is **our own** |
| OOD positives | Test flows of 9 unseen few-shot classes (2,096 flows, one day) | Week-41 flows of held-out apps; 5 category-stratified folds covering all 191 apps | **Our own** design |
| Temporal separation | None (single day) | History and calibration in W-40 (day-disjoint, weekday + weekend), evaluation in W-41 | **Our own** |
| Baselines | RF + Isolation Forest (or 1 − max probability; inconsistent) | Flow-length rarity, marginal surprise S_NB, mean top-10; no RF (no CESNET classifier exists) | **Our own** |
| Class adaptation | Few-shot insertion into HNSW | Not evaluated | Out of scope |
| Memory | Not reported in the preprint (the lab page quotes 171 MB vs 1,350 MB) | 7.9 MB plain-bitmap index at 100K rows; 63 MB at 1M (E-A1) | Existing engineering |
| PSI integration | None | Same int8 batch feeds PSI and kNN; matched false-alarm comparison | **Our own** extension |

**What to expect from the paper:** its closest analogue to our representation is handcrafted features, which are
its **weakest** retrieval-OOD representation (mean AUROC 0.791, below its RF baseline, with heavily overlapping
score distributions). The paper gives no reason to expect categorical retrieval to reach CNN-like OOD performance.
Our protocol also asks a harder and different question: information beyond flow length and marginal surprise,
across a week boundary.

## 5. What we did not change because of the paper

Protocol v2 was **not** changed to imitate the paper. The paper tunes no τ on held-out data and has no temporal
split. Adopting its Youden-on-evaluation operating points would leak evaluation labels into the threshold.
AUROC as the primary threshold-free metric is shared with the paper; our within-length variant, the S_NB and
length baselines, and the PSI comparison answer different research questions.
