# Zion et al. (2026): paper review — PENDING THE FULL TEXT

**Status (2026-11-28): the full text has NOT been read.** Automated access to the publisher failed: the
ScienceDirect PDF (`/science/article/pii/S1389128626007516/pdf`) returned HTTP 403, and the DOI redirects to the
same Elsevier host. An arXiv title/author query returned no preprint. The only primary-adjacent source available
was the abstract on the authors' lab page (https://chenhajaj.github.io/projects/encrypted_traffic/). This file
separates what that abstract states from the detailed claims in the project brief, which remain **unverified**.
It will be completed when the PDF is supplied.

**Citation:** Yehonatan Zion, Amit Dvir, Chen Hajaj, Ran Dubin, Neriya Filber. *Ultra Fast Encrypted Network
Traffic Classification Based on Classification by Retrieval Powered by Out-of-Distribution.* Computer Networks
289 (2026) 112739. doi:10.1016/j.comnet.2026.112739. The precursor is arXiv:2403.11206 (2024), which this review
does not use as a substitute.

## A. Stated in the abstract (lab page; paraphrased)

| Item | Abstract-level statement |
| --- | --- |
| Representation | A fixed-length vector per flow from only the first few packets; handcrafted statistical features and learned CNN and MLP embeddings are both evaluated |
| Retrieval | HNSW approximate nearest-neighbour index; class = the nearest labelled neighbour |
| Adaptation | New classes are added by inserting a few labelled vectors, without retraining; "seconds versus thousands of seconds" |
| OOD | Detected in the same retrieval step with **a single global distance threshold** |
| Data | Public CESNET-TLS22 (184 application classes) and a proprietary cellular dataset (RADCOM) |
| Accuracy | With CNN embeddings, macro F1 0.923 (CBR) versus 0.925 (Random Forest) on CESNET |
| OOD result | "Up to 0.92 AUROC" |
| Footprint | An index of 1.2 million CESNET flows takes 171 MB, against 1,350 MB for the serialized forest; training is about 10× faster. RF classifies a flow faster |

## B. Claims from the project brief: to verify against the PDF

| # | Claim | Section | Verified? |
| --- | --- | --- | --- |
| 1 | Handcrafted representation: N signed packet sizes plus 17 statistics (dimension 17 + N), including size statistics, size deltas, packets per second and IATs | 3 | No |
| 2 | An optional learned per-feature weight vector W reweights the handcrafted features | 3 | No |
| 3 | CNN/MLP input is a 3 × N matrix (IAT, direction, size); the backbone is frozen before retrieval | 3 | No |
| 4 | Elasticsearch HNSW with m = 16 and ef_construction = 100; query-time parameters to be checked | 4.2 | No |
| 5 | The label comes from the single nearest neighbour (no voting) | 3.1 | No (consistent with the abstract) |
| 6 | OOD score ρ(x) = min over r of ‖z(x) − r‖₂; OOD iff ρ(x) > τ; τ global, not per class | 3.3 | Global threshold: yes (abstract). Formula: no |
| 7 | How τ is chosen (which data and criterion) | 3.3 / 4.2 | No |
| 8 | Handcrafted CBR is not uniformly better than RF; OOD quality depends strongly on the representation | 5 | No |
| 9 | The RF OOD baseline: definition differs between Section 3.3, Fig. 2 and Section 5.5? | 3.3, 5.5 | No |
| 10 | The MTA experiment: about 29,800 malware flows from seven families, an OOD-only probe against a CESNET reference (not a classification experiment) | 5.5 | No |
| 11 | CESNET split, how ID and OOD classes are chosen, temporal dynamics | 4, 5.3 | No |
| 12 | Limitations | 6 | No |
| 13 | Internal inconsistencies | — | No |

## C. What our plan uses from the paper

Only items established at abstract level are used: single-nearest-neighbour distance as the OOD score, and a
global threshold. Everything else in PLAN.md is our own design. When the PDF is read, items 6, 7, 9 and 11
determine whether our threshold calibration and unseen-application holdout are close to the paper's protocol, and
item 10 informs PLAN §10.
