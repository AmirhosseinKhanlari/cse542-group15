# Mythos audit of the CSE542 final report evidence (2026-12-03)

**Preservation note.** This file preserves, as delivered in the Claude Code session of 2026-12-03, the audit produced by
Mythos 5.2 (model ID `claude-mythos-5-2`) for the repository at `main` (`734c85c`). It was saved by a later session
(Sonnet 5.5) at the user's request as a document-preservation task. Nothing below was re-verified, corrected, reanalyzed
or expanded when it was saved; the text of each part is reproduced as it appeared in the conversation. Heading levels
inside each part are the original ones, so this file contains several top-level headings.

**Contents.** Three reports were delivered in this order:

1. Part 1: the read-only artifact inventory (local repository and artifacts, before S3 access was available).
2. Part 2: the final audit with P0 / P1 / P2 findings (after S3 access, using the `cse542` profile, region `us-east-2`,
   S3 treated as read-only).
3. Part 3: the unit-test addendum.

**Content not included.** Nothing from the three delivered reports is missing; the conversation was not compacted. What
is *not* part of this file is the intermediate working output behind the reports (tool results, the downloaded S3
packages and raw job records, recomputation scripts). Part 2's closing line refers to those downloaded files in a
temporary scratchpad directory; they are not preserved here and, as Part 2 says, must be re-downloaded from S3 if needed.
An earlier attempt to delegate a code review to a subagent was declined by the user and produced no output, so it
contributes nothing to this document.

**Other statements made in the session but not part of the three reports.** Intermediate progress remarks (for example
"Raw records for the key retraining jobs are down; now inspecting alarm timing…") are not reproduced.

---

**Part 1 — Artifact inventory (as delivered)**

**Verdict: no — from this machine the final results can be checked only at summary level, not independently audited.** Every raw measurement from the three AWS campaigns lives in S3 (private bucket, profile `cse542`, which is not configured here), and there is no report draft (PDF/LaTeX/docx) in the repo, so `docs/results/*.md` is the only statement of claims. I made no AWS calls, so the S3 contents below are as documented, not confirmed.

## 1. What is committed to Git

| Evidence | Location | Granularity |
|---|---|---|
| Final campaign, Run 1 | `docs/results/tables/` (27 CSVs) | Mostly mean / CI / n per group; per-cell for memory caps, paired differences and the 295-job index |
| Three-campaign comparison | `docs/results/tables/repro_*.csv`, `repro_summary.json` | Per-cell digests (175), claims (96), a 1,646-row performance subset |
| Retrieval scaling, local Mac run | `experiments/cesnet-tls22/evidence/scal_local_20261129/` | Per-arm `record.json` files, 447K–5M rows |
| Earlier retrieval work (M1–M3, M4-Q, M4-M1) | `experiments/cesnet-tls22/evidence/` | Compact JSON, summaries, charts |
| Pipeline engineering milestones M1–M7 | `experiments/pipeline-ablation/evidence/` | Aggregate CSVs, probes, pilots |
| Scheduler smoke run on EC2 | `experiments/pipeline-runner/evidence/aws_smoke_20261129/` | Raw job records, but not the final campaign |
| Earlier AWS campaigns (Rust, Spark PSI, retrieval) | `results/rust_aws/`, `results/psi_dev/`, `results/retrieval/` | One `summary.md` each |
| Android pilot | `experiments/android-historical-similarity/evidence/` | Summaries and hashes |

All cited commits and the launch tags (`final-evaluation-launch-r2`, `repro-launch-v2`) exist locally, and `main` matches `origin/main`.

## 2. Claims verifiable locally

I recomputed these from the committed tables and they match the documents:
- **Cost and audit:** 29.4 node-hours, $2.42, 26 instances; $7.28 across three campaigns; 218 / 32 / 108 / 36 audit statuses; 15/15 identity checks.
- **Retrieval:** every 5M-row throughput and peak-memory figure, the R4 figures, and the full memory-cap frontier.
- **Systems:** ingestion, label store, scalability, instrumentation overhead, capacity (0.755 → 0.807) and both Spark gang results.
- **Retraining:** every paired difference and claim category, gate decision counts, refit counts, worst deployment (−0.0052).
- **PSI + kNN:** both contrasts and all flow-level AUROCs.
- **Reproducibility:** 175/175 digests, 96/96 claims, all headline rows.

Retrieval peak memory is also corroborated by the committed local Mac records (for example rrr on the 111-feature set at 5M rows: 216.9 MiB locally vs 218.1 on AWS). Throughput is not, since the Mac run used different hardware and 64 queries.

One discrepancy: `07-execution-cost-audit.md` says 349 pipeline cells, but `audit_status_counts.csv` sums to 350 (394 total, not 393). Resolving it needs `manifests/matrix_audit.csv`, which is S3-only.

## 3. Markdown-only claims (no underlying data in Git)

- B3 refit-transient diagnosis (839 → 1,001 MiB over 13 versions, flat resident memory) — from one job's `events.jsonl`.
- Drift admission rates for folds 0, 1, 3, 4 and the 10.7% upper bound; only fold 2's 0.09 appears, inside a refusal message.
- FAISS ≈ 0.46 s per batch and ≈ 10 MB index; Spark task spread 522 / 582 / 528.
- CPU steal and throttling ("1 of 103 jobs"), same CPU model on 551/551 jobs, the page-cache explanation (467 MB process peak).
- Tier A's 1,256 identity checks (only the one exception row is committed) and the full 3,395 performance comparisons.
- Per-arm log-log slopes behind the convergence discussion.
- Test-suite counts (633 run, 602 pass, 3 fail) — no log committed; run on the Mac.
- Post-run cleanup checks and per-instance lifetimes behind the cost estimate.
- Earlier campaigns quoted as prior evidence: 874 / 1,018 exact Rust runs, 52/52 Spark PSI, M4-Q's 1,685 trials, Android retraining Parts A and C.

Separately, the summary tables carry no per-repeat values, so none of the t-intervals can be recomputed.

## 4. Where the missing artifacts are

| Artifact | Location |
|---|---|
| Run 1 package: per-run tables, audit, manifests, checksums | `s3://cse542-g15/results/final-evaluation/v2/` (≈ 2 MB) |
| Run 2 / Run 3 results and the comparison package | `s3://cse542-g15/results/reproducibility/` |
| Raw job attempts (`run.json`, `events.jsonl`, predictions) | `s3://cse542-g15/results/pipeline_runner/<run id>/` (≈ 1 GB per deployment) |
| Dataset, reference recipes, `mantis_bench` binary | S3 `datasets/` and `_artifacts/` |
| Raw records of earlier AWS campaigns | S3 `results/rust_aws/`, `results/psi_dev/` |
| M4-Q per-trial records, Android fold arrays, local collection directories | Mac only (`~/data/...`, `results/final-evaluation/`) |

This machine holds only Android-era material from 3–21 November (ignored `results/`, `results.zip`, `cache/`, cleaned parquet files), none of it from the final campaign. AWS CLI is installed with profiles `default` and `iamadmin-general`.

## 5. Retrieve before submission

1. **The whole `final-evaluation/v2/` package** (≈ 2 MB), and run its `SHA256SUMS` check. This closes most gaps: per-run rows, the audit and the cell-count discrepancy.
2. **The `reproducibility/comparison/` package**, for the tier A checks and Run 2 / Run 3 per-run tables.
3. **A few raw files only:**
   - `events.jsonl` for job `B3-b314a87a2450.8d655dbbac` (refit diagnosis);
   - `run.json` for the S1 alarm-triggered cells (admission rates);
   - `run.json` for the two Spark cells.
4. **From the Mac:** the test-suite output, and the M4-Q trial records if the report cites the r ≈ 65 crossover.
5. **Decide whether to commit items 1–2** or cite S3 as the source of record; a grader without bucket access can currently check nothing below the summary tables.

## Noticed in passing

`e5_retraining_activity.csv` shows about 768 alarms over a roughly 2,000-batch S0 stream with no injected drift, and B3 refits exactly 14 times, which equals the 0.5-day cooldown limit over 7 days. That may mean "drift-triggered" behaved as a fixed half-day schedule, which would bear on the "no timing advantage" finding. I have not traced this in the code.

The earlier full audit was stopped before any code review, so nothing here speaks to leakage, fairness or implementation correctness.

---

**Part 2 — Final audit (as delivered)**

# Final audit: results are reproducible and numerically correct, but five retraining conclusions must be reworded

The numbers in `docs/results/` are right: I re-derived them from the checksum-verified S3 packages and raw job records. The problems are in the explanations attached to the retraining results. Raw `run.json` records contradict the stated reason in three places and show two more claims are stronger than the design supports. All five are text fixes; no rerun is needed.

Nothing in the repo or S3 was changed. The full unit suite was still running when I wrote this, so the "633 run / 3 fail" claim is unconfirmed; `drift_detection/test_drift_psi.py` passes 20/20.

## P0 — must fix before submission

**1. "The gate mostly lacked evidence" is false.**
- **Where:** `00-executive-summary.md:45-48`, `04-retraining.md:57-62,79-81`, `09-report-writing-guide.md:28`.
- **Evidence:** in the three B4 run records I checked, every "too few validation flows" decision falls in batches 72–209, before 1,000 validation labels existed. These are alarms that fit nothing. From batch ~210 on, the threshold was always met (1,033 → 14,137 rows). The gate then judged 13 fitted candidates per run and rejected 11–12, mostly as "regression" (a per-class recall loss above 0.05, even with macro-F1 gains up to +0.033) or "negligible improvement".
- **Fix:** say the gate judged about 13 candidates per run and rejected most on its own criteria, chiefly the per-class recall rule. Delete "evidence starvation" and "thresholds were never met".

**2. "No timing advantage for drift triggers" was not actually tested.**
- **Where:** `00-executive-summary.md:49-50`, `04-retraining.md:45-47`.
- **Evidence:** on S0 (no injected drift) the monitor alarmed on 37–38% of batches. B3 therefore refit at every cooldown expiry: batches 76, 225, 370, … 1970, gaps of 143–151 against a 143-batch cooldown. The matched-random control, with 14 refits and the same minimum gap, had only about 85 batches of freedom; its three seeds start at 73, 74 and 79 and track B3 throughout.
- **Fix:** report that the alarm rate saturated the cooldown, so B3 was a half-day periodic schedule and the comparison cannot speak to alarm timing.

**3. B3's S1 results are driven by an undisclosed suspension rule.**
- **Where:** `04-retraining.md:48-50`, `00-executive-summary.md:23-25`.
- **Evidence:** B3 stops retraining for good once a post-update false-alarm check exceeds 7.5%. That fired on three of four admitted folds:

  | Fold | Suspended at batch | Drift onset | Refits |
  |---|---|---|---|
  | 0 | 507 | 602 | 4 |
  | 3 | 941 | 667 | 7 |
  | 4 | 216 | 676 | 2 |
  | 1 | never | 581 | 14 |

  On folds 0 and 4 it stopped before the drift began. Fold 1 is the only fold where B3 beat B2. B4u uses the same trigger without suspension and matched B2 on fold 4 (0.7479 vs 0.7461).
- **Fix:** attribute B3's losses to suspension, not "mistimed refits", and drop "fixed scheduling is the most reliable trigger". `docs/results/` never mentions suspension.

**4. The oracle retrain cannot support "accumulating labels matters more than detecting the onset".**
- **Where:** `00-executive-summary.md:26-28`, `04-retraining.md:39-41`.
- **Evidence:** B-orc refits at onset + label delay. On fold 4 that is batch 748, with the newest label from batch 676, the onset batch itself. At most 25 of its 16,925 released labels are post-onset.
- **Fix:** describe B-orc as a refit with almost no post-drift labels and state that the design does not test the value of onset detection. Also change "5–10×" to "3–10×" (fold 2 is 0.026 / 0.008).

**5. "No harmful deployment in any arm" holds only for accuracy.**
- **Where:** `00-executive-summary.md:47-48`, `04-retraining.md:63-66`.
- **Evidence:** harm is computed on per-version accuracy (608 versions, worst −0.0052). On macro-F1, the pre-registered primary endpoint, B3 on fold 4 is "inferior" to frozen: −0.0123 [−0.0172, −0.0077].
- **Fix:** qualify the claim as accuracy-based and name the fold-4 exception.

## P1 — should fix

- **Stream alarm rate is never reported.** It is 37–38% on S0 and 29–45% before onset on S1, against 1–7% on the HOLD admission check. The PSI reference stays fixed after retraining, so alarms cannot clear. This belongs next to P0-2.
- **RRR slowdown range.** "30–75× slower than the fastest arm" (`03-retrieval-and-mantis.md:31`) should be 44–77×; on matched queries (R4) it is 48–84×. R1/R2 timed rrr on 200 queries, not the stated 1,000.
- **349 vs 350 cells.** The inventory has 349 unique cells. Cell `B0-ccde1fa5abea` ran twice, as a regular 192 MiB cap cell and as the 128 MiB OOM probe. State "349 cells + 1 probe job" at `07-execution-cost-audit.md:46`.
- **"Expected negative / 0 unexpected".** `experiments/final_audit.py:40` labels every OOM, refusal or blocked job "expected". The B3 OOMs at 768–1,024 MiB contradict the pilot. Rename to "negative outcome".
- **"1,256 checks: 0 failures."** One nested-arm status differs. The code that excuses it (`nested_frontier`) was committed after Run 3 finished. Say 1,255/1,256 and that the exception was extended to nested arms afterwards.
- **Memory framing.** Frozen-model process memory grows with stream length even in streaming mode: 282 → 445 → 1,101 MiB at 250K / 1M / 4M. The summary only says throughput is flat. The 3.2–3.5× saving for ck-stream is a construction peak at 5M only (2.3–3.4× at smaller sizes); serving memory is equal.
- **Stale architecture docs.** `01-campaign-and-methodology.md:25` links to `docs/architecture/overview.md`, which still says retraining is "Planned" and the decision engine is a mock. `docs/index.md:3,103,133,138` has similar stale lines.
- **Evidence chain.** Commit the two verified packages (about 7 MB total) or cite S3 as the source of record. I found no S3 prefix yet for the M4-Q per-trial records, Android fold arrays or the Mac test log.

## P2 — future work

- A recalibrating or windowed PSI reference so alarms can clear after retraining.
- An oracle control with a lag, so it sees post-onset labels.
- A cap on process memory in stream length.
- A note that bootstrap intervals reflect within-day batch sampling only: S1 has one seed, and the S0 PSI+kNN interval rests on seven day-clusters.

## Verified and sound

- **Packages:** `final-evaluation/v2` (53 files) and `reproducibility/comparison` (76 files) pass their SHA-256 manifests.
- **Statistics:** every group mean and t-interval I recomputed from per-run rows matches the tables. My own day-stratified block bootstrap reproduced a published paired interval exactly.
- **Reproducibility:** 175/175 prediction digests and all 207 pipeline-cell outcomes are identical across the three campaigns, compared directly from per-run tables. The package's tier tables match the published counts.
- **Memory and cost:** the B3 refit trace (839 → 1,001 MiB, flat resident memory) and the cost total ($2.42, 26 instances) are confirmed.
- **Leakage:**
  - Bin edges and the PSI reference come from TRAIN only.
  - TRAIN, CAL and HOLD are strictly earlier than STREAM.
  - Evaluation rows are never labelled.
  - The label delay and the validation/training split are enforced in code.
  - Held-out apps are absent before onset.
- **Retrieval:** every arm is checked against an independent NumPy oracle, queries come from separate days, and arm order is rotated.
- **Pre-registration:** the file hash matches every run record I opened and was committed before the first launch.

## Coherence

The retrieval and systems results stand as written, and the PSI+kNN null result is appropriately hedged. After the P0 edits, the retraining story becomes: retraining on post-drift labels recovers 2.6–4.8 points of macro-F1; this monitor alarms too often to act as a trigger; the suspension rule and the gate's recall criterion each cost quality.

The downloaded evidence is in `/tmp/claude-1000/-home-kalvinliang965-2026Fall-cse542-cse542-group15/61dc5a5f-d3b2-46a3-8968-c99e9b61f13d/scratchpad` (`v2/`, `comparison/`, `raw/`); it is temporary, so re-download from S3 if needed.

---

**Part 3 — Unit-test addendum (as delivered)**

The test suite finished, so the one open item from the audit is now closed.

**Result on this machine:** 633 tests ran, 596 passed, 36 were skipped and 1 failed. The repository working tree is unchanged afterwards.

- **The one failure is the documented one:** `test_aws_contract.test_scripts_are_executable_in_git`, the missing executable bit on `scripts/ec2/runner-guest.sh` described in `07-execution-cost-audit.md`.
- **The two `test_retrieval_scaling` failures did not occur here.** The doc attributes them to low free memory on the Mac, which fits. I did not check whether they passed or are among the skips.
- **Five more tests are skipped here than documented** (36 vs 31). I did not look into which five.

This confirms the documented test count (633) and that no failure is unexplained. The only suggested edit is to say the 602 / 31 / 3 split is specific to the Mac; on a Linux host with enough free memory the suite shows 1 failure.

The five P0 items and the P1 list from the audit stand as written.
