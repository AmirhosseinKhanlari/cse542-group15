# E2 Stage 0: reproduce the retraining runs and compare at matched benign FPR

Stage 0 of the retraining ladder ([final research assessment](../plans/research-assessment-final.md), Section 5.1). Before testing weighted retraining, it establishes two things:

1. **The recorded retraining results can be reproduced exactly.** This covers the frozen forest (`keep`), scheduled full retraining, alarm-triggered full retraining, and generous-label full retraining.
2. **The conclusion "retraining did not help" still holds** when the frozen and retrained models are compared at the same realized benign false-positive rate, not only at the fixed 0.20 threshold.

Stage 0 fits no new model. It reruns the existing experiments ([update-strategy comparison](update-comparison.md), [alarm policy](alarm-policy.md)) and adds `experiments/retraining_stage0.py`. Results are in [Stage 0 results](../experiment-results/retraining-stage0.md).

## What `experiments/retraining_stage0.py` does

### `verify REFERENCE NEW`: exact reproduction

It compares every `batches_*.json` of a recorded run with a fresh run, batch by batch. The fields compared are:

- the confusion matrix;
- per-app counts;
- threshold, trees, flows and phase;
- unseen and benign-shift flow counts;
- the drift detector's alarm (step 2).

It also compares the saved replay plan (`replay_plan.npz`: rows, offsets, labelled rows, release schedule, phases, captures) when both runs have one.

Any difference exits with status 1 and prints `NOT REPRODUCED`. **Stop there and investigate before reading any other result.**

### `analyze`: matched-FPR comparison

It reads fresh runs that saved `predictions.npz`. Runs made before commit `2ff9ea7` (including the recorded `_final` runs) did not save it, and are refused with a clear error. It also reads the replay labels through `AppGroups`; the reserve guard means the final test is never read.

**Alignment checks.** Results are produced only if all of these pass:

- the plan's capture per row equals the loaded replay group's;
- `predictions.npz` rows equal the plan;
- every per-batch confusion matrix recomputed from the saved probabilities equals the batch file.

**Comparison per phase and segment.** It compares each retrained arm with the frozen arm on the same batches, over two segments:

- all batches of the phase;
- the batches after the retrained arm's own first update that used labels from that phase (`with_phase_labels`, via `pipeline.update_strategies.phase_segments`).

**Measures:**

- **Fixed threshold**, as originally reported.
- **Recall at FPR\***, where FPR\* is the frozen forest's realized benign FPR at its fixed threshold on the benign flows of those batches.
  - Each model's recall is read off its ROC for the strict rule `p > t`, linearly interpolated between neighbouring thresholds. Where several thresholds give exactly FPR\*, the highest recall is used.
  - The frozen forest's read-off equals its fixed-threshold recall, and the run checks this.
- **Secondary:** recall at FPR 0.10, and AUC.
- **Selfmite:** recall per capture, and benign FPR per benign set at the arm's matched point.

**Decision rules (Section 5.1)**, applied to the primary comparison: Selfmite recall on the batches after Selfmite labels.

- If |matched difference − fixed-threshold difference| ≥ 2 percentage points, flag a documentation correction.
- If the matched difference (retrained minus frozen) ≥ +3 points, flag that E2's premise has changed.

**Limits:**

- The matched-FPR threshold is chosen with evaluation labels: it is a diagnostic read-off, not a deployable cutoff.
- A retrained run scores different batches with different refits; one pooled threshold is applied across a segment.
- The primary segment of alarm-triggered retraining can be very short: its first update with Selfmite labels may come late in the phase. The report gives each segment's batches and flows.

## E1 isolation

Fresh runs save frozen-forest scores of replay flows, which could reveal E1's replay evaluation units (final assessment, Section 5.7). Therefore:

- `scripts/stage0.sh` refuses to run unless `E1_PREREG` names a committed E1 preregistration, or `ACCEPT_E1_EXPOSURE=1` records that it was not preregistered. `analyze --accept-e1-exposure` stores that choice in its summary.
- The report gives known-family results pooled only. Only the two Selfmite captures, which E1 excludes, are shown per capture.

## Run

The full Stage 0, from an empty cache, into a new dated folder. It takes about 25 minutes on a 24-core machine.

```sh
ACCEPT_E1_EXPOSURE=1 scripts/stage0.sh          # or E1_PREREG=<committed file> scripts/stage0.sh
```

The script:

1. Reruns step 1 (placeholder labels), step 2 and step 1 (generous labels), with a new cache directory `<output>_cache`.
2. Runs `verify` against `results/update_comparison_20261120_final`, `results/alarm_policy_20261120_final` and `results/update_comparison_20261120_final_generous`, stopping on the first mismatch. Override the references with `REF_PLACEHOLDER`, `REF_ALARM` and `REF_GENEROUS`.
3. Checks that a warm-cache rerun of step 1 is identical to the cold one.
4. Runs `analyze`.

The pieces separately:

```sh
python3 -m experiments.retraining_stage0 verify results/update_comparison_20261120_final results/<new step-1 run>
python3 -m experiments.retraining_stage0 analyze --accept-e1-exposure --output results/<new dir> \
    --step1 step1_placeholder=results/<step-1 run> --step1 step1_generous=results/<generous run> \
    --step2 step2=results/<step-2 run>
python3 -m unittest tests.test_retraining_stage0
```

`analyze` takes about a minute; most of it is hashing the dataset and reading replay labels. It writes an atomic snapshot (`summary.json`, `report.md`, `snapshot.json`) and exits with status 1 if any alignment check fails.

**Exact reproduction depends on library versions.** The recorded runs used Linux x86_64 with Python 3.10, numpy 1.26.4, scikit-learn 1.7.2, scipy 1.15.2, pandas 2.3.3, pyarrow 23.0.1 and joblib 1.5.2 (`results/cache_check_20261121/*/snapshot.json`). Forest fitting is also platform-dependent. On macOS arm64 with exactly these library versions, refits were deterministic but differed from the Linux fits ([results](../experiment-results/retraining-stage0.md#local-reproduction-macos-arm64)), while predictions from the saved forest were bitwise identical. So run Stage 0, and every arm of later E2 comparisons, on one platform: the data machine. A `verify` mismatch on another platform or version reflects the environment, not the code. Record it rather than ignore it.
