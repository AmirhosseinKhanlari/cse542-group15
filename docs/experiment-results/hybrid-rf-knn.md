# Hybrid RF + selective kNN on CESNET-TLS22: negative feasibility result

**Question.** Can a continuously updated kNN reference store correct low-confidence Random Forest (RF)
predictions between scheduled retraining events, using the existing delayed-label budget?

**Answer.** No, not on this workload. All 27 selective-kNN configurations (C, D and E at thresholds
0.6/0.8/0.9 and k = 1/5/10) reduced accuracy and macro-F1 relative to their base RF. Daily retraining
(B, 0.6908 accuracy / 0.6403 macro-F1) remained the best policy. The least-bad hybrid was C at threshold
0.6 and k = 1 (0.6461 / 0.6019), still 2.96 accuracy points below the frozen RF and 4.47 points below B.
A confidence-band diagnostic shows that kNN is worse than the RF in *every* RF-confidence band, including
the lowest-confidence rows that the selective rule targets. We therefore reject the hypothesis for this
protocol and do not recommend extending it to other scenarios without changing the design.

This page records the protocol, the leakage rules, the full result matrix, the diagnostic and the cost, then
explains why the result is negative and what it does and does not rule out.

## Protocol

| Item | Value |
| --- | --- |
| Workload | `results/hybrid-rf-knn/workloads/s1f0-100k`, S1 fold 0, CESNET-TLS22 XS, 100K-row workload (40k STREAM, 40k TRAIN, 10k CAL, 10k HOLD) |
| Workload ids | `workload_id` `ca30e7914b4e8c6a59192f9e0a79353195ee19bb521e076a7e8f51358e22113c`; `content_id` `cc16e4a1e25095b738ae97f07a8adcad2766e4c36718dab93428ed27ec60fb8c` |
| STREAM | 40,000 rows, 83 batches, 500 rows per batch (the last batch has 435); days `D20211011`–`D20211017`; injected onset day `D20211013` |
| Label plan | 25 rows per batch, delay 10 batches, seed 20261128; 2,075 planned labels; at most 1,800 released by the last prediction batch |
| Evaluation rows | 20,006 STREAM rows that are never label-eligible; label-plan rows are always eligible and are excluded from every metric |
| Model | `results/hybrid-rf-knn/artifacts/models/19ea553efa1004aea71571af1bca5f6f46bf35c49c26bab6494521552a2f96ff`; CATEGORY, feature set B (109 features), 20 trees, `max_leaf_nodes=2048`, seed 42, 40,000 TRAIN rows, 20 trained classes |
| Model ids | `model_key` `19ea553efa1004aea71571af1bca5f6f46bf35c49c26bab6494521552a2f96ff`; `sha256` `81da456dbe0530bb64bffe9c5f8e187de037ad78f33d9237abc2b52e34d73158` |
| Base A | Frozen RF, saved run `results/hybrid-rf-knn/runs/A-frozen-v2` |
| Base B | Daily full refit after batches `[11, 24, 37, 53, 68, 75]`, trained on TRAIN plus every released label, no validation gate; saved run `results/hybrid-rf-knn/runs/B-daily-d0` |
| Hybrid C | A + selective kNN over the first 20,000 TRAIN rows by workload rank (the workload's `reference.rows = 20000`; there is no separate REF role) |
| Hybrid D | A + selective kNN over all labels released so far; at most 1,800 rows by the final batch |
| Hybrid E | B + selective kNN over all labels released so far |
| Retrieval | Exact brute-force categorical mismatch distance over valid binned features, using the repository's packed scanner and tie-inclusive class-distance histogram; one scan per threshold pass derives k = 1, 5 and 10; no approximate index, no new compression |
| Selective rule | Invoke kNN only when the RF maximum class probability is strictly below the threshold; replace the RF label with the kNN plurality label only when at least one neighbour votes; otherwise keep the RF label |
| Tie-breaking | Tie-inclusive kth-distance votes; `np.argmax` resolves a vote tie toward the first class in the workload label space |
| Metrics | Accuracy, macro-F1, known-class accuracy/macro-F1, per-day accuracy, correction/harm counts, invocation rate, post-onset recovery, retrieval throughput and whole-process peak RSS |

The saved A and B runs were reproduced from the same artifact and workload with
`experiments.hybrid_rf_knn base`: predictions, `max_probability` arrays and quality metrics were byte-identical
(`results/hybrid-rf-knn/repro/A-full` and `results/hybrid-rf-knn/repro/B-full`). B's six refits are visible in
`results/hybrid-rf-knn/runs/B-daily-d0/run.json` (`opportunities=6`, `updates_deployed=6`).

## Leakage and evaluation rules

D/E never use a label before its release. A label planned for batch `o` is released at the end of batch
`o + delay`; the predictor at batch `t` may use it only when `o + delay < t`. The analyzer implements this as a
strict prefix of the label plan sorted by origin batch and additionally checks, on every scanned batch, that the
last included origin satisfies `origin < t - delay` and that the corresponding row arrived before the current
batch. The three threshold passes perform 249 batch-level checks for D and for E (83 batches × 3 thresholds,
including batches before any label is released). C uses only TRAIN days (`D20211004`–`D20211006`, `D20211009`),
which
precede the STREAM, so it has no delayed labels to mask. Features for D/E are the binned features captured when
the row arrived; only the label is attached after release.

Evaluation labels are used only after the hybrid prediction is fixed, and every metric is restricted to
`~EvaluationLabels.eligible`. Label-plan rows are never used for evaluation. The workload's only novel CATEGORY
class is 15; it appears in 3 evaluation-only rows and is absent from TRAIN, so the closed-set RF cannot predict it.
Known-class metrics exclude those 3 rows.

## Base results

| Policy | Accuracy | Macro-F1 | Known-class accuracy | Known-class macro-F1 | Post-onset accuracy Δ vs A |
| --- | --- | --- | --- | --- | --- |
| A frozen RF | 0.6757 | 0.6325 | 0.6758 | 0.6641 | 0.0000 |
| B daily RF | 0.6908 | 0.6403 | 0.6909 | 0.6723 | +0.0206 |

B changes 3,379 predictions relative to A: 1,007 become correct and 706 become wrong. Its accuracy gain is
+0.0150 and its macro-F1 gain is +0.0078. The remaining 1,666 changed predictions are wrong under both models.

Per-day accuracy:

| Day | A | B | C (Δ vs A) | D (Δ vs A) | E (Δ vs B) |
| --- | --- | --- | --- | --- | --- |
| D20211011 | 0.8178 | 0.8178 | 0.7808 (−0.0369) | 0.7957 (−0.0220) | 0.7957 (−0.0220) |
| D20211012 | 0.8018 | 0.8063 | 0.7717 (−0.0301) | 0.6049 (−0.1969) | 0.6068 (−0.1995) |
| D20211013 | 0.5922 | 0.5869 | 0.5545 (−0.0377) | 0.4446 (−0.1476) | 0.4508 (−0.1362) |
| D20211014 | 0.6424 | 0.6338 | 0.6056 (−0.0367) | 0.5428 (−0.0996) | 0.5464 (−0.0874) |
| D20211015 | 0.6258 | 0.6536 | 0.6021 (−0.0238) | 0.5953 (−0.0305) | 0.5950 (−0.0585) |
| D20211016 | 0.6199 | 0.6928 | 0.6007 (−0.0192) | 0.6428 (+0.0229) | 0.6452 (−0.0476) |
| D20211017 | 0.5876 | 0.6603 | 0.5810 (−0.0066) | 0.6363 (+0.0486) | 0.6435 (−0.0168) |

C/D/E rows use the least-bad configuration (threshold 0.6, k = 1). D is positive only on the last two days, when
its reference store has grown to roughly 1,450–1,800 rows; E is negative on every day. The post-onset aggregates
(D20211013 onward) are −0.0280 for C, −0.0613 for D and −0.0783 for E.

## Selective-kNN results

All 27 configurations are in `results/hybrid-rf-knn/summary.csv` and `summary.md`. The complete accuracy and
macro-F1 matrix is:

| Threshold | k | C accuracy | C macro-F1 | D accuracy | D macro-F1 | E accuracy | E macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.6 | 1 | 0.6461 | 0.6019 | 0.5991 | 0.5466 | 0.6018 | 0.5489 |
| 0.6 | 5 | 0.6201 | 0.5621 | 0.5823 | 0.5128 | 0.5855 | 0.5160 |
| 0.6 | 10 | 0.6046 | 0.5399 | 0.5753 | 0.5068 | 0.5790 | 0.5114 |
| 0.8 | 1 | 0.6388 | 0.5966 | 0.5497 | 0.5046 | 0.5505 | 0.5060 |
| 0.8 | 5 | 0.6118 | 0.5557 | 0.5204 | 0.4577 | 0.5225 | 0.4602 |
| 0.8 | 10 | 0.5943 | 0.5317 | 0.5076 | 0.4466 | 0.5101 | 0.4498 |
| 0.9 | 1 | 0.6378 | 0.5956 | 0.5251 | 0.4820 | 0.5254 | 0.4820 |
| 0.9 | 5 | 0.6112 | 0.5553 | 0.4856 | 0.4245 | 0.4869 | 0.4254 |
| 0.9 | 10 | 0.5930 | 0.5305 | 0.4681 | 0.4090 | 0.4700 | 0.4104 |

Every cell is below its base. Within each policy, k = 1 is best and k = 10 is worst; within each k, threshold
0.6 is least harmful. The invocation rate at threshold 0.6 is 0.5714 for C and D and 0.5652 for E; at 0.8 it is
0.7119 / 0.7073 and at 0.9 it is 0.8022 / 0.7970. Lower thresholds help only by changing fewer predictions, not
by making the changed predictions better.

Correction accounting for the least-bad configuration (0.6, k = 1):

| Policy | Overridden | Corrected | Harmed | Override precision | Incorrect overrides | Net accuracy gain |
| --- | --- | --- | --- | --- | --- | --- |
| C | 6,262 | 1,234 | 1,827 | 0.1971 | 0.2918 | −0.0296 |
| D | 7,788 | 1,439 | 2,973 | 0.1848 | 0.3817 | −0.0767 |
| E | 7,372 | 1,156 | 2,936 | 0.1568 | 0.3983 | −0.0890 |

The remaining overridden rows are wrong under both the RF and kNN. McNemar tests for the paired correctness
changes are decisive for every cell (p ≤ 1.1 × 10⁻²⁶ for C; much smaller for D/E), in the direction of harm.

## Why the hypothesis fails here

**The threshold selects the rows where kNN is weakest.** RF confidence is informative: in the frozen base,
rows with confidence below 0.4 are still 32.6% correct, and rows in [0.4, 0.6) are 70.1% correct. kNN is worse
than the RF in every band, with the largest gap in [0.4, 0.6) for C and in [0.6, 0.8) for D/E:

| RF confidence band | C base / kNN | D base / kNN | E base / kNN |
| --- | --- | --- | --- |
| [0.0, 0.4) | 0.326 / 0.304 (−0.021) | 0.312 / 0.264 (−0.048) | 0.336 / 0.244 (−0.093) |
| [0.4, 0.6) | 0.701 / 0.588 (−0.113) | 0.673 / 0.305 (−0.368) | 0.693 / 0.333 (−0.359) |
| [0.6, 0.8) | 0.934 / 0.882 (−0.052) | 0.925 / 0.498 (−0.427) | 0.931 / 0.494 (−0.437) |
| [0.8, 0.9) | 0.988 / 0.977 (−0.012) | 0.986 / 0.653 (−0.334) | 0.990 / 0.646 (−0.343) |
| [0.9, 1.0] | 0.9995 / 0.9992 (−0.0003) | 1.000 / 0.843 (−0.157) | 1.000 / 0.846 (−0.154) |

D/E rows are restricted to the 86.4% of evaluation rows with at least one released neighbour; C has a vote for
every row. The table is the always-on kNN diagnostic from `results/hybrid-rf-knn/diagnostics/`, not a selective
policy. It shows that no confidence threshold could have made selective correction work on this data: the
kNN vote is never better than the RF in any band.

**The released reference is sparse and imbalanced.** The label plan releases 25 rows per batch. D/E therefore
start with a handful of examples and reach only ~1,800 rows by the end; the most common released classes dominate
the plurality vote. D's collapse on `D20211012` (−19.7 points) occurs while the reference has only 25–325
rows. D improves only after ~1,450–1,800 rows have accumulated, but that is too late to offset the earlier harm.
C avoids the sparsity problem with 20,000 TRAIN rows, but those rows are frozen before the drift onset; its kNN
is already worse than the RF before the onset and degrades after it.

**Retraining and released-label kNN are largely redundant.** E's base B already refits on the released labels
available at each day boundary. kNN over that store adds little information that B does not already use, and its
hard overrides are worse than B's predictions. E is the worst policy in the main comparison.

**A hard override is a strong intervention.** The rule replaces the RF label whenever any neighbour votes,
without using the neighbour distance, the vote margin or a calibrated kNN confidence. The results do not show
that a *better* selective rule is impossible; they show that this rule, under this label budget, is harmful.

## Cost

Cost at threshold 0.6 and k = 1. Retrieval seconds are one exact packed scan shared by k = 1, 5 and 10. Base
online seconds are from the saved A or B pipeline run. C/D/E peak RSS was measured in a separate analysis process
that loads the binned STREAM, the saved predictions and the reference; it does **not** include the base RF or B's
refit memory and is not additive with the base run peak.

| Policy | Base | Reference rows | Max released rows | Retrieval s | Queries/s | Base online s | Amortized flows/s | Observed peak RSS MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A frozen RF | A | 0 | 0 | 0.00 | — | 0.61 | 78,929.6 | 223.7 |
| B daily RF | A | 0 | 0 | 0.00 | — | 14.89 | 2,730.2 | 520.4 |
| C | A | 20,000 | 20,000 | 25.94 | 878.0 | 0.61 | 1,507.0 | 286.8 |
| D | A | 2,075 planned | 1,800 | 1.50 | 15,219.1 | 0.61 | 19,018.5 | 263.9 |
| E | B | 2,075 planned | 1,800 | 1.51 | 14,965.6 | 14.89 | 2,439.1 | 263.8 |

The hybrid process peaks are dominated by loading the workload, model and binned STREAM, not by the retrieval
arrays: C's reference is 4.4 MB and its histogram/scanner buffers are at most ~7.9 MB / 1.1 MB; D/E's reference
is 396 KB. B's own full-refit run peaks at 520.4 MiB because candidate models coexist with the deployed model;
that cost is not present in the post-hoc C/D/E analysis process. The retrieval cost is therefore modest next to
B's refits (E adds ~1.5 s to a ~14.9 s run), but it dominates A's sub-second inference (C adds ~25 s to a ~0.6 s
run; C's retrieval alone is ~42× A's base wall time). The exact kNN is single-threaded Python/NumPy; these are
unoptimized feasibility numbers.

## Limitations

- One scenario (S1 fold 0), one 100K XS workload, one model seed and one label-plan seed; no repeated runs or
  confidence intervals for accuracy beyond the paired McNemar tests.
- C/D/E are post-hoc layers over saved A/B predictions, not an integrated coordinator run. They do not exercise
  drift-monitor interaction, joint retraining/retrieval scheduling or end-to-end memory coexistence.
- C's 20,000-row reference is a prefix of TRAIN, not a dedicated historical pool; there is no reference-size
  sweep. D/E's “recently released” set is the entire released store, not a sliding window or a recency cap.
- The label budget is sparse (25 per batch). D's late per-day improvement is consistent with a density effect but
  is not evidence that a denser store would reverse the aggregate result.
- The override rule uses only max probability and a plurality vote: no distance gate, class weighting, vote
  margin, calibration, abstention or ensemble. Those variants are untested.
- Closed-set evaluation; the single novel CATEGORY class appears in 3 evaluation rows and is excluded from
  known-class metrics. Macro-F1 is computed over all 21 classes in truth.
- Cost is one run per policy on one macOS host; peak RSS is whole-process and not directly comparable across the
  base and hybrid processes.
- No AWS resources were used.

## Reproduction

The workload and model artifacts are local and hash-pinned by the ids above. The commands below assume the
repository root and the local analysis environment used for the experiment
(`~/data/pipeline-runner/venv-mac/bin/python3`).

```bash
PY=~/data/pipeline-runner/venv-mac/bin/python3
WORKLOAD=results/hybrid-rf-knn/workloads/s1f0-100k
MODEL=results/hybrid-rf-knn/artifacts/models/19ea553efa1004aea71571af1bca5f6f46bf35c49c26bab6494521552a2f96ff

# Reproduce the base runs (separate output paths; A and B are deterministic).
$PY -m experiments.hybrid_rf_knn base --workload "$WORKLOAD" --model-dir "$MODEL" \
    --policy A --out results/hybrid-rf-knn/repro/A-full
$PY -m experiments.hybrid_rf_knn base --workload "$WORKLOAD" --model-dir "$MODEL" \
    --policy B --out results/hybrid-rf-knn/repro/B-full

# Selective policies: 3 thresholds x 3 k in one process per policy.
$PY -m experiments.hybrid_rf_knn analyze --workload "$WORKLOAD" --model-dir "$MODEL" \
    --policy C --out results/hybrid-rf-knn/hybrid/C.json
$PY -m experiments.hybrid_rf_knn analyze --workload "$WORKLOAD" --model-dir "$MODEL" \
    --policy D --out results/hybrid-rf-knn/hybrid/D.json
$PY -m experiments.hybrid_rf_knn analyze --workload "$WORKLOAD" --model-dir "$MODEL" \
    --policy E --out results/hybrid-rf-knn/hybrid/E.json

# Always-on kNN confidence-band diagnostic (not a selective policy).
for policy in C D E; do
  $PY -m experiments.hybrid_rf_knn diagnose --workload "$WORKLOAD" --model-dir "$MODEL" \
      --policy "$policy" --out "results/hybrid-rf-knn/diagnostics/$policy.json"
done

# Assemble the A/B/C/D/E tables.
$PY -m experiments.hybrid_rf_knn report \
    --runs-dir results/hybrid-rf-knn/runs \
    --hybrid-dir results/hybrid-rf-knn/hybrid \
    --out results/hybrid-rf-knn/summary
```

`tests/test_hybrid_rf_knn.py` covers the release boundary (`origin + delay < t`), exact tie-inclusive counts
against an exhaustive oracle, selective invocation, empty-reference parity, correction accounting and recovery
summaries. `drift_detection/test_drift_psi.py` passes 20/20. The full `unittest` discovery run (646 tests) also
reports 2 failures and 76 errors in unrelated tests: the Rust retrieval tests use a checked-in
`flow_distributed` binary that is older than the source while `cargo` is unavailable on this host, and an AWS
contract test flags `scripts/ec2/runner-guest.sh` as committed with mode 100644 instead of 100755. Neither
failure imports the new module.
