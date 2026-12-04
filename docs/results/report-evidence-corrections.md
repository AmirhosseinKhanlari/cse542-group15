# Report-evidence correction ledger

This is the current report-facing supplement to the preserved
[Astra numerical ledger](../reviews/2026-12-04-numerical-reference-ledger.md) and
[Opus independent review](../reviews/2026-12-04-independent-numerical-review.md). The historical
reviews, input hashes, protocols and source tables remain unchanged. Where historical text differs,
the independent review and this ledger control report wording.

| Topic | Current report claim | Evidence and boundary |
|---|---|---|
| E1 ingestion | 1.4–1.7 replays across three campaigns | Matched stream read times and each campaign's E1 build, recomputable from `pipeline_per_run.csv` by the [offline checker](report-figures/README.md#offline-verification). The old `e1_break_even.csv` mixes strategies and uses another cell's build. |
| Feature counts | Final standalone retrieval A/B: 22/110; final pipeline A/B: 21/109; earlier M4-Q A/B: 22/111 | Original final retrieval records and independent review P1-2. Different edge fits; do not transfer radii or feature counts between studies. |
| S1 familiarity AUROC | +0.007 [−0.0002, +0.015], fold bootstrap; not demonstrated | `tables/psi_knn_contrast.csv`. The MSE extension has a distinct day-bootstrap interval; neither establishes independent-week generalization. Two folds contribute most of the gain. |
| S1 additive OLS MSE | About 5% pooled gain exists with all batches; its interval includes zero and only 3/5 folds favor it. Removing partial batches improves consistency. | Frozen OOF results in the MSE evidence. The filtered refit outcomes are attributed to Opus's follow-up review and were not preserved as raw refit outputs. |
| RRR slowdown | Final R12 fastest/RRR 44–77×; R4 matched-query 48× (B) and 84× (A). | `tables/retrieval_scaling.csv`. R12 used 200 RRR queries and 1,000 for other arms; R4 used 800 matched queries. The historical 140× upper bound is unverified. |
| MSE decision | 0/18 workload × estimator cases met the full practical-effect rule, although 4/18 achieved at least a 5% reduction. | `docs/research/mse-evaluation/evidence/decision_rules.csv`: the full rule includes interval, consistency and baseline gates. Not proof of zero information. |
| P2 clarifications | S1 fold-3 B3−B0 is +0.023; every **completed** retrieval arm was exact; memory grows with rows; FS-B color gate failure does not apply to FS-A; 0.1% is a **median** memory deviation. | See independent review P2. S3 publication is complete; the adaptive and MSE follow-ups are completed studies, not pending proposals. |

The projected 9M-row retrieval crossover and the earlier preflight-cost estimate were not independently
verified; they should not be used as measured findings. The current report figures and offline checker
are documented in [report-figures](report-figures/README.md).
