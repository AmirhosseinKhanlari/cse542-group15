# Design review: categorical coordinate sampling

**Design question:** which hash collision corresponds to the equality events counted by the [score contract](README.md)? A bin is a category, not a numerical coordinate. On complete rows each feature contributes either one match or none. Sampling feature positions and comparing their bins therefore targets the same notion of similarity; it approximates *which references to examine*, not how to score a reference once found.

## Uniform sampling: the pairwise result

Let $D=57$, and let two complete vectors match on $M$ features. One table samples $k$ **distinct** feature positions uniformly without replacement. Both rows use the same ordered positions to build their key. A collision requires every sampled position to be one of the $M$ matches:

$$
p_k(M)=\frac{\binom{M}{k}}{\binom{D}{k}},\qquad
P(\text{pair retrieved in at least one of } L \text{ tables})=1-(1-p_k(M))^L.
$$

The first probability is zero for $M<k$; the second expression assumes independent table draws. $(M/D)^k$ applies to independent draws **with replacement**, not this exact sampling scheme. Larger $k$ makes a key more selective; more tables $L$ increase opportunities to retrieve the pair, postings to read and storage. Here $k$ denotes **coordinates per table**; $K$ below denotes neighbor rank.

This is theory about one pair on complete data. It does not specify bucket sizes, dependence among neighbors, non-exact best-score recall, or response time. Identical vectors collide in every table even if the identities that produced them are independent. For missing features the general denominator is pair-specific; do not apply this derivation to sentinel-coded partial rows.

## Alternatives and weights

| Family | Relationship to the current scorer |
|---|---|
| Euclidean/p-stable | Numerical distances between bin IDs assign different costs to equally wrong categories. This is the wrong metric. |
| Cosine/random hyperplane | With one active token per feature, complete one-hot rows have cosine $M/D$. Thus it is aligned on complete data, but requires another encoding and projection. An exploratory probe found larger candidate sets at comparable coverage; no native timing established an advantage. |
| MinHash | On complete `(feature, bin)` token sets, Jaccard is $M/(2D-M)$. It preserves ordering for fixed $D$, but its collision law differs. With varying valid counts it need not rank by jointly valid agreement. |
| Entropy/Gini coordinate sampling | Changes the probability of sampling a coordinate, not the exact metric used for reranking. May reduce large buckets at the cost of missing neighbors. Reserve for a separate controlled comparison. |

For sequential weighted draws without replacement, let $A$ be the matching coordinates, $w_i$ the nonnegative reference-derived weights, and $W=\sum_i w_i$. Assuming at least $k$ positive weights and draw probabilities proportional to remaining weight, the one-table probability is

$$
p(A)=\sum_{\substack{(i_1,\ldots,i_k)\in A^k\\\text{all distinct}}}
\prod_{j=1}^k \frac{w_{i_j}}{W-\sum_{\ell<j}w_{i_\ell}}.
$$

It depends on **which** features match. Verify the implemented sampler before invoking this law. If a future study compares raw Shannon entropy, Gini impurity and $H_f/\log B_f$ (entropy relative to the maximum for $B_f$ bins), specify how constant features and zero weights are treated. Compute entropy only on positive frequencies; masking after evaluating `log(0)` still emits warnings. Fit weights on references only. Keep the first pilot uniform.

## What the Python probe measured

The handoff's temporary `lsh_probe_weight.py` uses the same **first 500 archived query appearances** for each configuration at 30K. One-hot dot products give exhaustive match counts for this complete dataset. The probe uses a stable distance sort for the exact top ten and unions bucket hits by original row position. The following are **reported exploratory Python results**, not reproduced Rust measurements:

| Strategy, $k=8,\ L=16$ | Mean distinct candidate rows | Reduction vs 30K rows | Tie-aware coverage@10 |
|---|---:|---:|---:|
| Uniform | 2,363 | 92.12% | 99.06% |
| Raw entropy | 977 | 96.74% | 97.28% |
| Raw Gini | 1,242 | 95.86% | 98.46% |

Strict coverage is the fraction of the stable top ten present. Tie-aware coverage is $\min(K,\#\{i\in C:d_i\le d_K\})/K$, where $d_K$ is the exhaustive K-th distance. A query can get full credit while losing its **only best neighbor**. The script also counts best-distance hits; its variable `build` includes **both** table construction and query bucket collection. It advances one RNG across settings rather than using paired, nested table draws. Do not use these times for amortization or these coverage figures as novelty accuracy.

For a limited reanalysis preserve the original probe and seed schedule, check the prefix's actual hit rate, and stratify by class and exact best score. The first 500 are not a random sample of all 80 windows. Compare strategies on a recall-versus-candidate-count frontier at matched accuracy or matched work, not by fewer candidates at equal $k,L$.

## Gemini review: changes to the original handoff

| Concern | Consequence for the evaluation |
|---|---|
| A 30K packed scan may already be cache-friendly. | Charge LSH for bucket lookup, duplicate IDs and nonsequential exact scoring. Compare measured tails and full build-plus-query cost at the same scale. |
| Duplicate flows inflate aggregate recall. | Report appearance- and distinct-weighted results and non-exact strata. Exact hits need only equality lookup on **either** arm. Do not confuse vector coincidence with source leakage. |
| Recall@10 misses novelty errors. | Use best-score recall, underestimation and false-novelty threshold flips. Evaluate window alerts and class voting separately if claimed. |
| The exact Rust comparator could improve. | Retain the unmodified control; compare with the strongest certified exact arm using matched deduplication, shortcut, compiler flags and public interface. |
| An additional index may not be necessary. | Require an owner-defined performance need, accuracy budget and refresh cadence before authorizing a pilot. Distinguish authorization to measure from acceptance to integrate. |

The [diagnostic plan](diagnostic-plan.md) defines the evidence for each correction. No head-to-head Rust result for this LSH proposal is available.
