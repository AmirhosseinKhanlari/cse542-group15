# Final numerical verification audit — 2026-12-04

## Verdict

**The repository is a defensible foundation for writing the report, with the reporting corrections and
access qualifications below. It is not a self-contained raw-evidence archive for a GitHub-only grader.**
The central retrieval, retraining, familiarity and research-closure conclusions survive this audit.
Do not copy every number or status sentence from the tagged prose unchanged.

Audit target: `research-closure-20261203`, commit
`f7b6f0e1a245ba001c722eb277b13fe15460e348`. This audit is on a separate review branch;
it does not change that release, its implementation, result files, protocols or tags.
It reads preserved measurements and recomputes statistics. No model was fitted, campaign rerun, EC2
instance launched, acceptance criterion changed or S3 object written.

Deliverables:

- [Report-ready numerical reference ledger](2026-12-04-numerical-reference-ledger.md).
- [External-grader evidence access and minimum additions](2026-12-04-evidence-access.md).
- [Figure-generation and value-provenance plan](2026-12-04-figure-generation-plan.md).
- [Machine-readable calculations and exact raw-source SHA-256 map](numerical-audit-20261204/calculations.json).
- [Read-only recomputation script](numerical-audit-20261204/recompute.py).

### Independent Mythos review handoff

Review branch: `review/numerical-audit-20261204`. Start with D1–D6 below, then use the
ledger IDs and saved calculations to inspect each disputed selector or formula. In particular,
check the 110-feature final FS-B records, the five matched ingestion pairs, the exact S1 AUROC
lower endpoint, and the historical RRR comparator limits. Keep R/P arithmetic, aggregate
verification and historical reviewer claims distinct. The figure plan is a proposal for producing
report graphics from existing evidence, not generated output or new experimental work.

The recomputation script and calculation file are preserved from the completed audit;
finishing this handoff did not repeat the raw-record computation. The audit bundle's
`SHA256SUMS` protects its saved files. No original results or tagged prose were corrected in place.
From the repository root, verify with
`shasum -a 256 -c docs/reviews/numerical-audit-20261204/SHA256SUMS`.
`FIGURE_INPUT_SHA256SUMS` in the same directory records the frozen plotting input files
using repository-relative paths and can be checked with the same command.

## What was actually checked

The headline audit covers `README.md`, all numbered final-results guides and their curated tables,
the results closure summary, the adaptive PSI and MSE reports, and the historical research evidence
index/contribution summaries. Historical Android, earlier Rust/Spark campaigns, and every incidental
number in older planning documents are **not** independently revalidated here; their status is explicitly
limited in the ledger. There is no final manuscript source to compare against.

| Check performed in this audit | Result |
|---|---|
| Fresh download of final-v2 and reproducibility-comparison packages; SHA-256 verification | 53 + 76 files, all matched |
| Local Run-1 files used, checked against attempt manifests; each manifest checked against its collection record | **917 distinct source files** matched; exact S3 keys and file hashes in `verified_raw_sources` |
| Successful pipeline run records and evaluation-only confusion matrices | **175** records: macro-F1, accuracy and evaluation denominators recomputed; no mismatch |
| Pipeline steady-state throughput | Recomputed from each of those 175 event traces; no mismatch with per-run table |
| Final standalone retrieval records and per-job summaries | **215** arm records; qps and peak fields reconciled with per-run tables |
| Selected E5 paired macro-F1 statistics | **12** point estimates and 95% intervals recomputed from preserved predictions and labels; maximum absolute difference `9.72e-17` |
| E4b capacity means and seed-level t intervals | Three completed capacities, three seeds each, reproduced |
| MSE raw/clipped metrics | All **156** rows × five metrics reproduced from **156,247** OOF prediction rows; zero floating-point difference in this environment |
| MSE full-vs-PSI conditional intervals | 18 workload/estimator MSE intervals reproduced, maximum absolute endpoint difference `7.11e-15`; S1 equal-fold intervals also reproduced |
| Six passive Rk workloads | Per-flow IDs align with workload labels; per-batch evaluation counts/correct counts and all-flow d1 means agree exactly |
| Flow-level d1 and uncertainty AUROC | Recomputed for all six workloads from preserved arrays and evaluation labels |
| Original AUROC headline intervals | S0 from preserved additive OLS OOF predictions; S1 fold bootstrap from the five published contrasts; both agree |
| Adaptive attribution | S0 passive B1 and five passive S1 Rk alarm counts independently recounted from original events |
| Adaptive shortlist | Selected request/occupancy rows checked in checksummed replay output; no new policy replay or refit |
| Original research evidence bundles | Both Git `SHA256SUMS` files passed; MSE gzip decompresses to the original prediction hash |
| Closure test result | Existing full log read and hashed: **653 counted, 32 skipped, 621 non-skipped successes, zero failures/errors** |

The 12 paired checks comprise five S1 B2−B0, four admitted S1 B3−B0, and three S0
B3−B2r comparisons in `e5-trigger-s0`. They do **not** constitute recomputation of all 96
paired claims or every historical confidence interval.

Hashing an attempt against its manifest checks preservation, not the scientific truth of the measurement.
The local attempt-manifest anchors were compared with preserved collection records; this audit did not
redownload all 917 raw objects. The two aggregate packages were freshly downloaded from private S3.

### Package and log anchors

| Artifact | SHA-256 |
|---|---|
| Final-v2 `manifests/SHA256SUMS` | `42a8a23e052238d04e930343c6e3e614a3d77ece43f4354fd9eb40d886cbd76d` |
| Comparison `manifests/SHA256SUMS` | `87420e0a50ef225cb16b771bc71957eca83dec9f1eafa6c53cb146db49302d96` |
| Original decompressed MSE predictions | `c72f884943f073043f558382c593678d72f73ba1adb260fd6e27d83225525913` |
| Historical closure full-suite log | `63f5d300b33edc3c8b54df3b03eaeb5bce1e535ced235578d050db89ae83a60d` |

The log says `Ran 653 tests in 332.725s` and `OK (skipped=32)`. It was not rerun for this audit.
“653 passed” would incorrectly include skips. The prior 633- and 647-test snapshots describe older
code/host configurations and are not the final closure count.

## Discrepancies and report-writing corrections

### D1 — Final FS-B retrieval has 110 features, not 111

`docs/results/03-retrieval-and-mantis.md` labels the final 5M FS-B columns “111 feat.”
All **135 FS-B final retrieval arm records** inspected have `features: 110`; the 80 FS-A
records have 22. For example:

`final-retrieval-202611300321/attempts/R12-5000000-B-rep1.c163a9f49d/1/files/results/out/ck-stream/record.json`

Both top-level `features` and query metric `features` are 110. The historical M4-Q FS-B
study is explicitly 111 features; do not silently equate its configuration with final R12/R3/R4.
This is a configuration-label discrepancy, not a changed qps or memory measurement.

**Report use:** label final FS-B as 110 recorded features; retain 111 for the earlier M4-Q study.
The audit does not infer which feature was omitted without a separate schema comparison.

### D2 — The 1.3–1.5 ingestion break-even range mixes strategies

The final `e1_break_even.csv` has five rows, but only repeats 1 and 3 compare
`materialized_stream` with `raw_stream`. Repeat 4 compares `materialized_memory` with
`raw_stream` and yields 1.3316. Repeats 0 and 2 compare memory strategies.

Matching each of the five repeats on the two **streaming** strategies in
`tables/per-run/pipeline_runs.csv`, and applying the same recorded 56.271629166-second
build cost, gives:

| Repeat | Build seconds / (raw-stream read seconds − materialized-stream read seconds) |
|---|---:|
| 0 | 1.574132 |
| 1 | 1.418887 |
| 2 | 1.497242 |
| 3 | 1.489327 |
| 4 | 1.583070 |

**Report use:** approximately **1.4–1.6 replays**, under the published read-time-only
amortization definition, rather than 1.3–1.5. The 3.54× streaming throughput ratio is
unaffected. The historical CSV and implementation are unchanged.

### D3 — Two small rounding inaccuracies

- The original S1 primary AUROC lower CI is **−0.0001767993074047**, not −0.0001 when
  rounded to four decimal places. Use **−0.0002**, or −0.00018 at five decimals.
  This appears as −0.0001 in the executive summary, PSI+kNN report and MSE report.
  The interval still crosses zero; the conclusion is unchanged.
- S1 fold 3 B3−B0 macro-F1 is **+0.0234548860506408**. The table in
  `04-retraining.md` says +0.024; nearest three-decimal rounding is **+0.023**.
  The recomputed interval is `[+0.01938264, +0.02758366]`.

Use full-precision source values for calculations; round only the final displayed number.

### D4 — Closure status is not propagated to every historical paragraph

At the audited tag, `docs/research/mse-evaluation.md` still says “No result was uploaded
to S3” in its artifacts section, while its ending and publication manifest correctly record
the upload. Its older “issues for Opus” bullets remain below a newer section that closes them.
The writing guide's proposed structure still calls the adaptive/MSE follow-ups proposals.
The older research snapshot and correction ledger also retain pre-follow-up language.

**Report use:** the closure section in `docs/results/README.md`, the final publication
manifests and Opus's follow-up review control current status. These are stale-status
discrepancies, not missing experimental results.

### D5 — Historical RRR slowdown needs a comparator and provenance qualifier

The 70–140× range is a **historical report claim**, not the final AWS R12 ratio.
The M4-M1 report explicitly combines run-2 compressed timing with run-1 plain timing
under different host load. Direct arithmetic on its committed summary means gives
plain-token/`rrr_classes` ratios **66.8–68.1× on A** and **66.8–77.2× on B** for
heap, batch-1 tight/broad settings. The historical table uses a broader B baseline
range of 296–613 q/s; the summary's tight Ck baseline is also about 613 q/s.
This audit has **not** established the 140× upper endpoint from original per-trial logs.
It should not be presented as a freshly verified matched-mean range.

**Report use:** prefer the final independently reconciled **44.04–76.53× R12** or
**47.63–83.97× R4** ratios with query-count qualifications. If retaining 70–140×,
attribute it to the historical study and its mixed-run timing caveat.

### D6 — Scope and inference cautions in otherwise numerically correct prose

- README's broad “Mantis colour classes did not compress binned flow tokens” should be
  narrowed to the **FS-B packed-size gate**. At 1M, FS-B color/packed is 1.024606;
  the earlier FS-A color/packed ratio is 0.781290. This is not a universal failure
  of all color layouts on all feature sets.
- `06-distributed-spark.md` compares approximately 0.6-second Spark batches of **5,000**
  flows with roughly 15–18-ms in-process batches of **500**. That is not a controlled
  sequential speedup or a measured break-even batch size. The 2.16268× gang scaling
  comparison itself is valid; 72.09% efficiency is relative to **executor count**,
  not total-node count.
- MSE's opening “unstable” should be read as **poor generalization/extrapolation**,
  not numerical instability; Opus's QR/conditioning checks explicitly reject the latter
  explanation. Those QR checks are prior-review evidence, not repeated here.
- Use **621 non-skipped successes out of 653 counted tests** for the final suite.
  The final log is local; older test sections alone do not establish the closure result.

No silent fixes were applied to any of these source documents.

## Interpretation checks against the prior reviews

| Boundary | Audit disposition |
|---|---|
| Gate fitted decisions versus early insufficient-evidence checks | Preserved: seven E5 B4 runs each fitted 13 candidates and deployed 1–2; do not say all later rejections lacked data |
| Timing versus suspension | Preserved: S0 cooldown constrains schedules; S1 B3 suspended on folds 0/3/4, twice before onset; no isolated suspension-quality effect |
| Oracle versus schedule | Preserved: B-orc is one onset+72 fit, not a full future-label oracle upper bound |
| Accuracy versus macro-F1 safety | Preserved: zero of 608 matched tenures below −0.01 accuracy does not erase fold-4 whole-stream macro-F1 harm |
| Construction versus serving memory | Preserved: ck and ck-stream have equal persistent indexes; their 3.17–3.50× peak ratio is not a 3× steady-state serving saving |
| Standalone versus integrated retrieval | Preserved: native standalone throughput cannot be substituted for FAISS's measured pipeline overhead |
| Distributed versus sequential scaling | Preserved with D6 qualification: 1+1 to 1+3 is a gang comparison; no final sequential baseline |
| Reproducibility versus new traffic samples | Preserved: identical workloads on three hosts do not create three independent weeks |
| Strict identity versus post-hoc exception | Preserved: 1,255/1,256 equal, one nested arm flip; 250/250 job outcomes is a different denominator |
| Extrapolation | FS-B ~9M crossover, 1.75–1.8× RRR capacity and size-independent construction claims are not new measured workload sizes |
| Statistical versus practical benefit | S0 +0.02331 AUROC is statistically positive but small; MSE's 5% and consistency rules are distinct |
| Adaptive PSI | S0 simulated requests 6/5/4; S1 14/12/12/12, versus six actual B2 fits; no active retraining improvement established |
| Familiarity closure | Frozen 0/18 and 0/12 stand; post-hoc additive sensitivity does not establish nonlinear or online value |

Approved closure wording remains:

> Familiarity gave no practical increment beyond PSI and uncertainty in the tested configurations.
> A borderline 5% gain for additive OLS on S1 appears only when partial batches are excluded,
> and disappears with nonlinear models.

This does not mean familiarity carries no information relative to uncertainty alone.
Opus's filtered-model sensitivity values, 36 additional parity checks and QR checks are
**attributed review results**, not newly refitted or independently repeated here. The audit
does independently confirm their batch-exclusion counts (6/17/41) and the six workload alignments.

## Reproduce this audit without experiments

Use Python with NumPy, SciPy, scikit-learn and PyYAML as pinned in the repository. The script
uses the existing workload label reader only; it performs no model fits or benchmark runs.
Use fresh local directories for package downloads:

```sh
aws s3 sync s3://cse542-g15/results/final-evaluation/v2/ /chosen/audit/final-v2/ --profile cse542
aws s3 sync s3://cse542-g15/results/reproducibility/comparison/ /chosen/audit/comparison/ --profile cse542
python docs/reviews/numerical-audit-20261204/recompute.py \
  --packages /chosen/audit \
  --collection /existing/final-evaluation/collected \
  --workloads /existing/final-evaluation/workloads \
  --test-log /existing/research-closure-main-suite.log \
  --out /chosen/audit/calculations.json
```

The last three inputs are existing historical evidence; the script does not generate them.
Source attempts can be located using the exact keys in the calculation file and final-v2's
per-run tables. Rebuilding missing workloads or rerunning the test suite is outside this
audit command and was not done here. An external reader without private evidence can inspect
the ledger, compute ratios from committed tables and recompute MSE metrics from committed OOF
predictions, but cannot independently regenerate every raw-level check above.
