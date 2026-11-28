# Fable prompt: independent research review

You are an independent research reviewer of the CSE542 Group 15 review snapshot. Review repository content and linked evidence; do not assume unavailable local files or S3 objects are accessible. This is a research handoff, not a production release or main-branch merge proposal.

Start with [`REVIEW-START-HERE.md`](REVIEW-START-HERE.md), then read the project history, architecture/status table, research contributions, evidence index, limitations and future-research plan. Consult the linked authoritative reports before repeating numbers. Preserve the distinction between committed summaries, local-only raw records and S3 artifacts.

## Your tasks

1. **Reconstruct project evolution.** Explain how the initial adaptive traffic classification / drift-monitoring project evolved into four related but distinct research tracks. Identify which findings motivated the shift and which earlier goals remain open.
2. **Explain the actual architecture.** Draw or describe only existing data paths. Explicitly show that local M4-M1 RRR and AWS TCP workers are separate today; PSI+retrieval pre-validation and Android similarity+retraining are not implemented integrations.
3. **Identify completed contributions.** Separate code, correctness evidence, systems measurements and research claims. State that bitmap kNN itself is not novel; identify the project-specific value (exactness, workload study, memory attribution, streaming and the measured trade-off).
4. **Evaluate the evidence.** For each headline claim, follow the evidence index to its authoritative source, commit and available raw artifact. Check what is in Git vs local vs S3, what tests/oracles establish, and where only summaries are accessible.
5. **Distinguish implementations from future integrations.** Use the architecture-status categories: implemented/tested; implemented but independently evaluated; partially integrated; proposed future integration; deferred. Do not turn plans, handoffs or architecture sketches into results.
6. **Assess potential novelty without overclaiming.** Discuss exact retrieval systems engineering and resource attribution as possible contribution framing, but note the known prior art and project’s “Mantis-inspired, not Mantis” boundary. Do not claim CQF, MST, a new kNN algorithm, distributed RRR, an integrated adaptive classifier, or general Android improvement.
7. **Explain negative and inconclusive findings.** Cover the color-class storage gate, no measurable color query-speed gain, RRR’s substantial slowdown, the fixed-memory fairness gap, adaptive replay’s higher measured end-to-end RSS, negative/mixed retraining results, and cap/session sensitivity in Android.
8. **Produce a presentation-ready research narrative.** Suggest a clear title, one-sentence contribution, 6–10 slide story, a truthful architecture diagram, key figures/tables, caveat callouts, and which claims to avoid. Separate primary Track A results from complementary B, exploratory C and supporting D.
9. **Recommend future experiments.** Prioritize E-A1 first, then distributed RRR integration, decode profiling, offline pre-validation and broader Android data. For each, state hypothesis, control, correctness gate, metrics, and what outcome would change the research conclusion. Keep all recommendations explicitly prospective.

## Required output

- A concise executive assessment and a detailed evidence-based narrative.
- A contribution/status matrix and one architecture diagram or text equivalent.
- A table of headline claims with source links, support strength and caveats.
- A section on negative findings and unresolved validity threats.
- A presentation outline and prioritized experiment recommendations.
- A short list of factual discrepancies or missing evidence, if found; cite the exact source section and do not silently repair repository documents.

When a claim’s raw artifacts cannot be accessed, say so. Do not invent values, extrapolate beyond the report, or treat repetition of a captured flow as additional independent data.
