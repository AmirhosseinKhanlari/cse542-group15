# Correction ledger and independent verification handoff

**Review target:** report text on `main` at `734c85c`; [complete Mythos audit](2026-12-03-mythos-audit.md)
preserved at `95fbef5`. This review changes the report interpretation, not the measurements. Use the
[executive summary](../results/00-executive-summary.md) for the abstract and the [writing guide](../results/09-report-writing-guide.md)
for figures and discussion. The repository does not contain the external manuscript source.

## P0: what changed and how to verify it

All five corrections affect the executive summary, [E5 results](../results/04-retraining.md) and writing guide.
`run.json` below means the final attempt for the specified matrix/arm. In each of three collections the review
hashed the 57 successful E5 run records against their attempt manifests and compared decision reason counts,
fitted batch positions, suspension records and alarm summaries by cell ID. These fields agreed across campaigns;
repeated timing-seed jobs are not new traffic samples.

| Audit item / previous claim | Corrected claim | Evidence to inspect | Other affected text |
|---|---|---|---|
| 1. Gate “mostly lacked evidence”; thresholds never met | Early alarms failed the pre-fit evidence check. After it passed, each of seven S0/S1 B4 runs fitted 13 candidates and deployed 1–2. On S1 the 47 nondeployments comprised 28 regressions (25 exceeded recall loss limit; three lost macro-F1 alone), 18 negligible improvements and one unconfirmed gain. | Filter `e5-gate-s1` / `e5-retraining-s0` B4 `adaptation.update_log` by `action`, `after_batch`, fit costs and `gate.counts`; distinguish `gate.worst_class_recall_loss > 0.05` from `gate.macro_f1_gain < 0`. All too-few checks were in batches 72–209. First fitted candidate in each run: 1,002–1,033 validation flows. The v2 summary's `insufficient` prefix alone cannot distinguish a precheck from a fitted bootstrap rejection. | README, artifact index |
| 2. No value in drift timing | S0 B3 and B2r were nearly periodic. B3 − B2r was non-inferior, never superior; little timing freedom was available. | `e5-trigger-s0` B3 `published_models[].after_batch`; B2r `policy.random_matched` in both timing matrices. Seed 42: 14 B3 fits, gaps 143–151. Valid B2r interval [72,2001], minimum gap 143: slack **70**, not the audit's approximate 85. Compare three recorded schedules, not the number of RNG seeds. | README, methodology |
| 3. Fixed scheduling is the best trigger; “mistimed” alarm refits | The post-update HOLD rule suspended B3 permanently on folds 0/3/4 at 507/941/216, before onset on 0/4. Fold 1 never suspended and B3 beat B2 there. Suspension directly prevented opportunities; its quality effect alone is unknown. | B3 `adaptation.policy.suspension`, `recalibrations`, `drift_evaluation.injected`, refit batches. Compare `B3-cf18c06626fd`, `B3-cd081dc3f959`, `B3-78ed2c6f9987`, `B3-583d05164c3e`. Fold 2 was refused initially. B4u used `continue` but also withheld validation labels. | README, architecture, limitations |
| 4. Accumulating labels matters more than detecting onset | B2's gain over frozen was about 3–10× the single oracle's gain. The oracle knew onset but had no labels from **later** batches. Neither timing, label exposure nor fit count was isolated. | All five B-orc `policy.oracle` / `update_log`: `after_batch = onset_batch + 72`, `newest_labelled_batch = onset_batch`. Fold 4: at most 25 onset labels of 16,925 released at 748. Compare `e5_claims_vs_frozen.csv` by fold. | Methodology, limitations |
| 5. No harmful deployment in any arm | Zero of 608 matched version tenures breached the −0.01 accuracy criterion vs frozen. B3 vs B0 over the entire fold-4 stream: Δ macro-F1 −0.0123 [−0.0172, −0.0077], classified inferior. No per-version macro-F1 claim follows. | Sum `with_frozen_match` / `harmful_vs_frozen` in `e5_deployments_summary.csv`; minimum tenure Δ accuracy −0.0052. Filter `e5_claims_vs_frozen.csv` to `be1e9c…`, B3, `d_macro_f1`. | README, limitations |

## P1: reporting and provenance

Numbers below are Run 1 unless stated. Tables are in [`docs/results/tables/`](../results/tables/); full per-run
rows and attempt pointers are in the private packages. Page numbers refer to [family reports](../results/README.md).

| Original wording or omission | Corrected reading | Evidence | Affected pages |
|---|---|---|---|
| HOLD admission quoted without STREAM rate | B3 S0 alarms: 749/2,003, 757/2,003 and 798/2,003 (37.4–39.8%; ≈38% on average). S1 pre-onset 28.7–45.3% vs 1–7% initial HOLD on admitted folds. These are **combined** alarms; PSI reference is fixed, uncertainty recalibrates. Alarm persistence is a hypothesis, not an inevitability. | `adaptation.drift_evaluation`, `drift_admission`, `events.jsonl` signal flags; `pipeline/kernel/recalibrate.py` | 00, 04, 09 |
| RRR 30–75× slower, 1,000 queries per arm | Run 1 fastest mean qps / RRR mean qps per size × feature set: 44–77× R12 (RRR 200 queries, others 1,000); 48–84× R4 (800 each). Prior 70–140× is a different study. | `retrieval_scaling.csv`: group by `experiment,reference_rows,feature_set`; inspect `queries,qps_mean` | 00, 01, 03, 08, 09 |
| 349 cells presented as 350 jobs; all negatives expected | 349 unique pipeline inventory cells plus a second job for `B0-ccde1fa5abea` (192 MiB regular, 128 MiB probe); 44 retrieval rows, 394 total. 218 ok, 32 observed negative, 108 deferred, 36 not run. B3 OOMs above the pilot estimate were not predicted. | v2 `manifests/matrix_audit.csv`, `label=oom-probe-ec2`; `final_audit.py` groups OOM/refused/blocked by type | 00, 07, 09, final results handoff |
| 1,256/1,256 strict passes; preregistered nested exception | **1,255 equal**, 1,256 classified pass by published code. Nested packed/2M/FS-B/128 MiB killed/killed/completed; 214/215 nested statuses equal. Tier C's job exemption was extended after Run 3 (`86a756c`); job classes 250/250, digests 175/175 and paired categories 96/96 unchanged. | comparison `tables/comparison/tier_a_identity.csv`: count `equal` separately from `pass`; frozen protocol tier A.5 vs C | 00, 09, 10 |
| Flat throughput implied bounded stream memory; ck-stream “uses a third of the memory” | B0 process peak RSS 281.8/445.5/1,101.8 MiB at 250K/1M/4M, distinct from cgroup peak. At 5M ck/ck-stream construction peak = 3.2–3.5×; smaller sizes ≈2.3–3.4×. Persistent index sizes equal; no 3× serving saving. | `e6_scalability.csv` process vs job peak columns; `retrieval_scaling.csv` peak vs persistent columns | README, 00, 02, 03, 08, 09 |
| Mock decision engine; integrated retraining and AWS planned | Historical Android demo used mocks. Final CESNET kernel ran delayed-label refits, gate, swaps, recalibration and optional suspension on EC2. | `pipeline/kernel/{coordinator,adapt,recalibrate}.py`, `run.json` model versions and verdicts | architecture overview, research snapshot, index |
| Git summaries treated as sufficient evidence | Git contains selected tables and configs. Private S3 is the source for attempt-level numbers, intervals and cross-campaign comparisons. Terra's file index maps aliases by content, not by run provenance. | [artifact index](../results/08-artifact-index.md), [Terra manifest](../results/cse542-s3-artifact-manifest.md) from `0d51eb8` | results index, this ledger |
| One Mac test result generalized to other platforms | Pre-fix Linux: 633 counted / 36 skips / one mode failure; historical Mac: 31 skips and three unsuccessful (599 passes implied). Fresh post-fix Mac: 633 counted / 37 skips / zero failures. PSI 20/20. No fresh Linux result claimed. | audit part 3, `tests/test_aws_contract.py`, mode-only `d68dd93`; see [test environments](../results/07-execution-cost-audit.md#test-suite-status) | 07, ledger |

## Independent check (read-only)

1. Diff `734c85c..research/review`. The original audit, comparison code, frozen register, CSVs, figures and launch
   tags are historical evidence. The guest script should have identical blob ID and mode 100755.
2. With profile `cse542` in `us-east-2`, fetch `s3://cse542-g15/results/final-evaluation/v2/` and
   `s3://cse542-g15/results/reproducibility/comparison/` into **separate new directories**. In each run
   `shasum -a 256 -c manifests/SHA256SUMS`: 53 and 76 entries respectively verified in this review. Compare
   `tables/per-run/pipeline_runs.csv`, not just rounded group means. The original tags and execution commits per
   family are in [08](../results/08-artifact-index.md); Runs 2/3 ran at `dc335cc`.
3. For any raw claim select `run_id,job_id,attempt,cell_id` via the v2 inventory and per-run table. Read
   `<s3_attempt_prefix>/SHA256SUMS` and check its SHA-256 against `attempt_manifest_sha256`, then check
   `files/results/<cell_id>/run.json` against its `results/<cell_id>/run.json` digest. Example for fold 4:
   inspect `.adaptation | {policy,drift_evaluation,published_models}` in `B3-78ed2c6f9987`. Use the
   corresponding reproduction `collection.json` for Runs 2/3; don't guess a job from a checkout hash.
4. Separately, verify Terra's compressed index as instructed in the manifest. Its digest was rechecked here;
   the 12,426 object verifications are Terra's. Earlier M4-Q per-trial `~/data/cesnet-tls22/m4q/runs/*/trials.jsonl`
   files exist on the Mac but their digests were not found in Terra's index. Cite Git's compact M4-Q evidence
   as prior work. No verified S3 location for the original Mac suite log or missing Android fold arrays is
   claimed. No need to re-run a campaign to check this ledger.
5. For Opus's independent review, return one disposition per row: **confirmed**, **discrepant** (cell, field, observed value), or
   **not verifiable** (missing object/permission). In particular, do not upgrade observational contrasts to
   causal claims. Review the two proposed matrices, practical-effect thresholds, safety/admission rules and
   resource ceilings separately; record any amendment before Copilot implements or scores either plan.
   Approval of the text is not approval of a cloud run. Review and merge are separate decisions.

## Future work and publication boundary

The audit's P2 windowed reference and lagged oracle are proposed controls in the
[adaptive handoff](../plans/adaptive-psi-handoff.md); a stream-length memory cap remains a separate systems
question. Seven-day uncertainty is stated in the campaign limitations and [MSE handoff](../plans/mse-evaluation-handoff.md).
Neither follow-up has run here. Start each independently from **reviewed, corrected `main`**. Compare their
findings before considering a combined Phase 4 or any further kNN optimization.

For either future branch, freeze the execution commit, config and seeds, data/split/reference/threshold hashes,
model identity, hardware, OS and software lock. Preserve raw predictions/signals, targets (evaluation side
only), timings and memory, per-run validation, failure/skip reasons and summary lineage. Publish **explicitly
after validation** to a new versioned S3 prefix, create-only; verify SHA-256 on readback, record each URI and
manifest digest in Git. Corrections point to a superseding version. A Git push is not an artifact publication trigger.
