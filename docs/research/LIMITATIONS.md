# Limitations and claim boundaries

These track notes predate the final campaigns. For the evaluated system see the [campaign limitations](../results/07-execution-cost-audit.md#remaining-limitations-and-missing-evidence)
and [retraining endpoints and controls](../results/04-retraining.md).

## Track A — exact retrieval systems

- The evidence is for **offline exact batch retrieval**, not real-time network classification or a new kNN algorithm. M4-Q verifies tie-inclusive vote counts and selected per-distance cells; it does not return or compare ordered neighbor identities.
- Results are data/workload dependent. M4-Q uses two CESNET-TLS22 feature sets, one aarch64 VM, and a finite grid. The FS-B crossover is bracketed near r≈65/111; do not generalize it as a universal threshold.
- Color classes have limited and workload-dependent size effects. On FS-B they missed the packed-size gate; on FS-A they were smaller, but the benefit was small. The M4-Q query implementation adds a shared bitmap per matching token, so color did not reduce additions.
- RRR has a material space/time trade-off: roughly 70–140× slower in the measured M4-M1 comparison. Mmap refault behavior is platform/filesystem dependent; tested virtiofs page-cache behavior is not representative of a slow SD card, HDD or network disk.
- Streaming is the largest memory contributor in the measured comparison. The ≈79% attribution is for that comparison, not a universal constant. Construction memory at 1M does not prove memory invariance at arbitrary N.
- The 1.75–1.8× fixed-budget capacity is a linear extrapolation from 1M; 10M was not run. RRR class grouping saves an additional 1–7% over RRR token grouping, depending on feature set. CQF and MST are not implemented.
- E-A1 (equivalent streaming loaders for packed, plain bitmap and RRR under the same budgets) remains the key fairness gap. Existing comparisons do not yet answer which representation minimizes batch time at a fixed memory budget.

## Track B — adaptive retraining

- The pipeline is not fully out of core. Original replay-plan construction, cumulative label materialization, RF fit and validation can remain in memory. The disk-backed experiment’s measured end-to-end peak was higher, not lower.
- Distributed PSI is a PSI-only benchmark. It does not show distributed model inference, coordinated RF training or an integrated adaptive classifier.
- Validation-gate evidence precheck saves candidate fits in one measured comparison but is not a non-inferiority proof. The gate can remain frozen; no quality-preserving update policy has been established.
- The reference-set recall guard covers 25 detector-calibration adware captures from known families and has prior use in detector calibration. It cannot certify unseen-family recall or independent external confirmation.
- E2 results are exploratory and campaign-specific: Part A concerns one Selfmite recording stream/two captures; Part C concerns a previously examined Benign2017 campaign. Preserve that dependence and negative findings.

## Track C — Android similarity

- Only 32 training adware apps from nine families; held-out flows are sampled (10K outer, 20K inner), not full OOF.
- The RF recalibration effect is substantially larger than the auxiliary similarity effects. Lift calibration gain depends on the cap; the PR-AUC lift interval includes zero. Permutation p=.010 tests sensitivity to true reference labels with held-out apps fixed, not generalization across packages/families.
- Capture clocks are 12-hour ambiguous and there are no device/session identifiers. 28/32 held-out adware apps share a calendar date with a same-family reference. Time-window masking does not isolate a recording stream and cannot remove the RF training confound.
- The external detector-calibration evaluation is **deferred**; no freeze manifest or external result exists. No predictive improvement should be presented as confirmed, session-independent or applicable to unseen families.

## Track D — AWS distributed execution

- The benchmark uses a specific EC2 family (m7i-flex.large), region, AMI, compiler and build target. The x86-64-v3 run’s gains over the baseline build show ISA/build sensitivity; ratios are not hardware independent.
- Above 30K, many scale points are replicated data. Report them as systems scaling, not additional independent network histories. The local 60K follow-up has separate role/isolation concerns and is not an AWS result.
- Rust TCP workers implement the pre-M4-M1 A–D backends. M4-M1 RRR is not integrated into AWS workers. The Spark baseline and Rust TCP system are separate implementations.
- VmHWM is process peak and can include decode/input copies; it is not a pure index-memory measure. Fault tolerance, multi-region deployment, security hardening and production service objectives are outside the evidence.
- AWS raw runs require S3 access and may not be available to every reviewer. The repository has compact summaries, code and environment/provenance information; do not imply raw artifact access was independently rechecked in this review.

## Cross-cutting

- Datasets are research captures with label and source structure; repeated flows, packages, captures and devices are not independent units.
- A test passing establishes tested code behavior, not a research hypothesis, deployment property or statistical generalization.
- This branch is a consolidated review snapshot with a merge of separate lines. It is not a production release, and should not be merged into main without a separate integration/review decision.
