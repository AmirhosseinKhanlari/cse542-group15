# E2 Stage 0 results

Results of [E2 Stage 0](../developer/retraining-stage0.md). Add a new dated section for each run; do not overwrite earlier ones. **All results are exploratory:** v3 replay has been examined many times, and Selfmite is one recording session (2 replay captures).

## 2026-11-21: reproduction check and matched-FPR comparison

### Reproduction

**Data-machine reruns reproduce the recorded runs exactly.**

The runs in `results/cache_check_20261121/` were made on the data machine (Linux x86_64; Python 3.10, numpy 1.26.4, scikit-learn 1.7.2). [V] Every pipeline, experiment and detector source file recorded in their `snapshot.json` is byte-identical to HEAD (`b02c0f8`). At run time the code was uncommitted on top of `fc55744` (`dirty: true`).

`python3 -m experiments.retraining_stage0 verify` against the recorded runs:

| Recorded run | Rerun | Cache state | Batch files / batches | Result |
| --- | --- | --- | --- | --- |
| `update_comparison_20261120_final` (step 1, placeholder) | `step1_cold` | empty at start (`base miss`, 7 fit misses) | 4 / 520 | **identical** (plan identical too) |
| same | `step1_off` | cache **off** | 4 / 520 | **identical** |
| `update_comparison_20261120_final_generous` | `generous_cold` | generous fits not cached (26 fit misses) | 4 / 520 | **identical** |
| `alarm_policy_20261120_final` (step 2) | `step2` | reused the session's step-1 fits; alarm-policy refits fitted fresh (8 misses) | 8 / 1,040 | **identical**; no plan in the recorded run to compare |

"Identical" covers every batch's:

- confusion matrix and per-app counts;
- threshold, trees, flows and phase;
- unseen and benign-shift counts;
- detector alarm (step 2).

So the frozen forest, scheduled and alarm-triggered full retraining, and generous-label retraining all reproduce. The step-1 cold-cache and cache-off runs being identical is the cache test that commit `2ff9ea7` left unrecorded.

**Not covered.** Step 2 and the generous configuration were never rerun with the cache off.

**Independent local rerun (macOS arm64, libraries pinned to the data machine's): not bitwise reproducible, because forest fitting is platform-dependent.** See [Local reproduction](#local-reproduction-macos-arm64).

### Matched-FPR comparison

Source: `results/stage0_20261121_local/matched_fpr_datamachine_runs/` (analysis of the three data-machine reruns above).

- **FPR\*** is the frozen forest's realized benign FPR at 0.20 on the same batches.
- Each model's recall at FPR\* is read off its ROC, interpolated.
- The matched threshold uses evaluation labels, so it is a diagnostic, not a deployable cutoff.
- All alignment checks passed:
  - the plan's captures equal the local dataset's;
  - every per-batch confusion matrix recomputed from saved probabilities equals the batch file;
  - the frozen read-off equals its fixed recall.
- E1 was not preregistered; the run records `accept_e1_exposure: true`.

**Primary comparison:** Selfmite recall on the batches after Selfmite labels (retrained minus frozen, percentage points).

| Run | Retrained arm | Batches | Selfmite flows | FPR* | Recall at 0.20: frozen / retrained (diff) | Recall at FPR*: frozen / retrained (diff) | Gap | Doc correction (gap ≥ 2) | Premise changed (≥ +3) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Step 1, placeholder | scheduled full retrain | 80–89 | 1,819 | 35.0% | 62.5 / 62.8 (+0.4) | 62.5 / 63.8 (+1.3) | +0.9 | no | no |
| Step 1, generous | scheduled full retrain | 65–89 | 4,493 | 34.4% | 64.4 / 64.2 (−0.2) | 64.4 / 65.6 (+1.2) | +1.4 | no | no |
| Step 2 | scheduled full retrain | 80–89 | 1,819 | 35.0% | 62.5 / 62.8 (+0.4) | 62.5 / 63.8 (+1.3) | +0.9 | no | no |
| Step 2 | alarm-triggered full retrain | **89 only** | **120** | 45.2% | 70.0 / 70.8 (+0.8) | 70.0 / 72.1 (+2.1) | +1.2 | no | no |

**The alarm arm's primary segment is a single batch.** Its first update with Selfmite labels came after batch 88. Over the whole Selfmite phase (batches 60–89, 5,664 flows), alarm-triggered full retrain is 64.2 / 64.1 at 0.20 and 64.2 / 64.6 (+0.4) at FPR\*.

**Selfmite per capture** (batches after Selfmite labels; no CI with 2 captures). Values are frozen / retrained, in %.

| Run | Capture | Flows | At 0.20 | At FPR* |
| --- | --- | --- | --- | --- |
| Placeholder (= step 2, scheduled) | b3a694ab | 880 | 64.8 / 65.3 | 64.8 / 66.4 |
| Placeholder (= step 2, scheduled) | c124947a | 939 | 60.3 / 60.5 | 60.3 / 61.3 |
| Generous | b3a694ab | 1,979 | 64.2 / 63.3 | 64.2 / 64.8 |
| Generous | c124947a | 2,514 | 64.6 / 64.9 | 64.6 / 66.2 |

**Secondary measurements** (not covered by the decision rules; known families pooled):

- **Retrained models flag slightly fewer benign flows at 0.20,** so the fixed-threshold comparison understates retraining by about 1 point.
  - Their realized benign FPR is 0.3–1.5 points below the frozen forest's, for example 34.4% vs 35.0% (placeholder, Selfmite segment) and 32.9% vs 34.4% (generous).
  - This is why every matched difference exceeds its fixed-threshold difference by 0.9–1.4 points.
- **Selfmite at FPR 0.10:** retrained minus frozen is +0.8 (placeholder), +1.7 (generous) and +0.0 (alarm, whole phase).
- **Known families gain more than Selfmite, mostly with generous labels.** Labels come from the same replay apps that are scored later, so these gains are partly transductive.

  | Phase, segment | Labels | Frozen AUC | Retrained AUC | Recall at FPR* (diff) | Recall at FPR 0.10 (diff) |
  | --- | --- | --- | --- | --- | --- |
  | Benign shift, after Benign2017 labels | placeholder | 0.683 | 0.704 | +1.7 | +5.6 |
  | Benign shift, after Benign2017 labels | generous | 0.689 | 0.728 | +3.5 | +8.6 |
  | Normal, after labels | placeholder | 0.734 | 0.747 | +1.3 | +1.5 |
  | Normal, after labels | generous | 0.741 | 0.767 | +3.1 | +6.9 |

### What changes

- **Neither decision rule fires.**
  - Matched-FPR results differ from the fixed-threshold results by 0.9–1.4 points, below the 2-point documentation-correction rule.
  - No retrained arm reaches +3 points of Selfmite recall at matched FPR. The largest is +2.1, on the alarm arm's single 120-flow batch.
- **The original conclusion stands, slightly refined:** "Retraining did not meaningfully improve Selfmite detection (+1.2 to +1.3 points at matched benign FPR; about +0.4 at 0.20)."
- **Add to the record:**
  - The fixed-threshold figures understate retraining by about 1 point, because retrained models flag fewer benign flows at 0.20.
  - Full retraining does improve known-family detection modestly at matched FPR (+1 to +3.5 points; up to +8.6 at FPR 0.10 with generous labels).
  - So "retraining did not help" is specific to the unseen family. It is not a statement that retraining never helps.

### Local reproduction (macOS arm64)

**Setup.** Step 1 (placeholder) was rerun from an empty cache on a MacBook (macOS 15, arm64, 8 cores) at HEAD (`b02c0f8` plus the new Stage 0 files, so `dirty: true`).
- Libraries were pinned to the data machine's: numpy 1.26.4, scikit-learn 1.7.2, scipy 1.15.2, pandas 2.3.3, pyarrow 23.0.1, joblib 1.5.2. Python was 3.12 rather than 3.10.
- Outputs: `results/stage0_20261121_local/step1_placeholder/` and `verify_step1_placeholder.txt`.

**Result: `NOT REPRODUCED`** (390 differing fields).

**Identical:** the replay plan, every keep and threshold-only batch, and the frozen forest's per-flow probabilities (bitwise).

**Different:** every freshly fitted forest.
- Full retrain differs from the first batch after its first refit (batch 20). It disagrees with the data machine on 69% of flows; the largest probability difference is 0.28.
- Incremental differs after its second update.
- The training rows of every refit are identical in size.

**Diagnosis:**
- Refitting the training-only forest twice locally (`clone` of the saved forest, all cores) gave **bitwise-identical** forests: local fitting is deterministic.
- Neither shares a single tree with the saved forest fitted on Linux (0 of 100 identical; 15,518,618 vs 15,504,786 nodes), and they differ in probability on 82% of flows.
- So with these versions, **random-forest fitting is deterministic within a platform but not reproducible across Linux x86_64 and macOS arm64**, while prediction from a saved forest is.
- The root cause is not verified. Compiled floating-point differences in the tree builder are a plausible explanation.

**Sensitivity: same conclusion on a different-but-equivalent refit.** The matched-FPR analysis of the macOS run (`results/stage0_20261121_local/matched_fpr_macos_step1/`) gives:
- Selfmite after Selfmite labels: +0.3 at 0.20 and **+1.3 at FPR\***, against +0.4 and +1.3 on the data machine. Both rules: no.
- Known families: +2.9 in the normal phase after labels (data machine +1.3), and +1.6 in the benign shift (data machine +1.7) at FPR\*.

The known-family differences between two equally valid refits (up to about 1.6 points) indicate the size of refit noise. E2's noise band (refits with several seeds) should be at least this wide.

**Consequences:**
- **Which reproduction counts.** The data-machine reruns above are the valid reproduction. The macOS mismatch is a platform property, not a code or data change.
- **Platform for E2.** Every arm of an E2 comparison must be fitted on one platform, preferably the data machine, with the cache built there. Cache entries record the machine, and fits from different platforms must not be mixed in one comparison.
- **AWS (interface note for the teammate, no change made).** An EC2 instance with a different architecture (e.g. Graviton arm64 vs x86_64) or library build will fit different forests from the same inputs. Comparisons of predictive results across machines need a tolerance or a single fitting platform; timing comparisons are unaffected.
