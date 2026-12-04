# Retraining and the validation gate on the shared coordinator (M4)

**Status: implemented (M4, 2026-11-29): engineering runs only.** Arms B2, B2r, B3, B4u, B4 and B-orc run on CESNET-TLS22 through the [experiment framework](experiment-framework.md), with placeholder settings (`purpose: engineering`). Final comparisons wait for the reviewed settings in [M4 experimental settings](../plans/m4-experimental-settings.md) and a frozen pre-registration; the runner refuses `purpose: final` until then.

- **Code:** `pipeline/kernel/adapt.py` (policies, retrainable model, refit updater), `pipeline/kernel/gate.py` (multi-class gate), `pipeline/kernel/recalibrate.py` (uncertainty recalibration). Integration is in `pipeline/kernel/frozen.py` (`online`, `evaluate`) and `pipeline/bench/{registry,runner,phases}.py`.
- **Tests:** `tests/test_retraining.py`, `tests/test_multiclass_gate.py`.
- **Evidence:** `experiments/pipeline-ablation/evidence/m4_20261129/`.

Every component plugs into the M2 coordinator through the existing slots (policy, updater, history, monitor). The coordinator is unchanged.

## What "retraining" means here

**Incremental data collection, followed by full model refitting.**
- Released labels accumulate in the label store.
- At an opportunity, a new `MulticlassForest` is fitted from scratch on:
  - the base training data: the initial artifact's TRAIN rows, read again through `HistoricalReference`, in the same order;
  - plus the selected released labels.
- The fit uses the initial model's hyperparameters and seed.

**Incremental model training** (adding trees, warm start, online learners) is not implemented for CESNET. `retraining.kind` accepts only `full_refit`.

A differential test shows that a refit with no released labels reproduces the deployed artifact's probabilities bitwise. The refit is therefore exactly the initial training procedure, applied to more rows.

## Arms

| Arm | Monitor | Trigger (policy) | Training labels | Gate | Notes |
| --- | --- | --- | --- | --- | --- |
| B2 | passive PSI | after the last batch of each STREAM day (`BatchSetPolicy`), or `schedule.interval_batches` (the existing `ScheduledPolicy`) | all released | — | operational default |
| B2r | passive PSI | B3's realized number of attempted updates, at seeded uniform positions with gaps ≥ cooldown | all released | — | timing control; the runner reads the count from the B3 cell with the same axes (list B3 first) |
| B3 | active PSI | existing `AlarmPolicy` (alarm, and ≥ `cooldown_batches` since the last effective update) | all released | — | |
| B4u | active PSI | as B3 | released **minus the validation share** | — | withheld-label control for B4 |
| B4 | active PSI | as B3 | as B4u | multi-class gate | |
| B-orc | — | once, at the first batch where labels of the injected onset are released (onset batch + delay + `oracle.lag_batches`) | all released | — | **experimental upper-bound control, not deployable**: it reads the onset from workload metadata. Refused on natural drift |
| B5 | — | — | — | — | blocked: needs retrieval integration and its pre-registered calibration |

**Fairness.**
- All arms share:
  - the workload (content id), and the initial artifact (adopted by SHA-256);
  - the label plan (budget, delay, eligible rows);
  - the validation partition: a hash of the row identity, `labels.validation_fraction` = 0.3, the same in every arm, whether or not the arm uses it;
  - the evaluation rows: STREAM evaluation-only, never released to any arm.
- Run records carry the workload id and model SHA-256. The runner test checks that they are equal across arms.
- B2, B2r, B3 and B-orc have no gate, so they train on every released label, validation share included. This follows architecture section 6.1. B4u is the arm that isolates the withheld-label effect.

## One update, step by step (`RefitUpdater`)

The structure is that of `pipeline.validation_gate.GatedRetrain`.

1. **Evidence precheck** (B4 only), before any fitting. It reads `store.validation()` and requires at least `min_validation_flows` flows, `min_clusters` clusters and two classes. Otherwise the decision is "insufficient evidence", nothing is fitted, and the opportunity is consumed.
2. **Selection and leakage checks.**
   - Selection: `store.training()` (B4u, B4) or `store.available()` (the other arms). `selection.max_released_rows` optionally keeps only the most recent labels.
   - It checks that every label originates no later than *t − delay*. Gated arms record each label's origin batch as its group.
   - With withholding, it checks that no validation row is in the training view. A breach raises `LeakageError`.
3. **Materialization.** Base data and released labels are concatenated into one matrix. Time and bytes are recorded.
4. **Candidate fit.** A new `MulticlassForest` over the global label space. A candidate can therefore learn a class absent from the base data: this is class-incremental retraining.
   - The matrix is released after fitting.
   - Unless `retraining.cache_base`, the base data is dropped again, so steady-state memory stays bounded.
5. **Budget.** A candidate whose pickled size exceeds `model.max_model_bytes` is rejected and never deployed.
6. **Gate (B4).** Both models predict the same validation flows, and `gate.evaluate` decides (next section).
7. **Publication and safe replacement** (accepted, or any ungated candidate):
   - the candidate is written to `<run>/models/v<k>/model.joblib`, with its SHA-256 and a `model.json` (parent model key, digest of the released row IDs, settings);
   - then the adapter's active forest is swapped between batches, so batch *t* + 1 onward uses it;
   - the coordinator appends model version *k* (`from_batch` = *t* + 1), and every batch event records the version that predicted it.

   Published files are deleted after the run unless `retraining.keep_published`; their size is recorded.
8. **Rejected candidates** are dropped. The active model, its version, the cooldown and the monitor thresholds are unchanged. A test checks that a run where every candidate is rejected gives predictions bitwise equal to B0.

**Consumption semantics are the existing ones:**
- an opportunity with no new labels is skipped;
- every decision consumes the opportunity;
- only an effective (deployed) update restarts the cooldown and triggers recalibration.

`retraining.cooldown_after: attempt` (default `deployed`) also restarts the cooldown after a fitted but rejected candidate. It is a fairness option between B4 and B4u fit counts, and a team decision.

## Multi-class gate (`pipeline/kernel/gate.py`)

The binary gate's criteria (adware recall, benign FPR, package clusters) do not apply to 21 or 191 classes. The architecture asked for multi-class criteria with the same structure.

| Step | Rule (placeholders in `validation.criteria`) |
| --- | --- |
| Evidence | ≥ `min_validation_flows` validation labels, ≥ `min_clusters` clusters, ≥ 2 classes |
| Gain | candidate − deployed macro-F1 over the classes present in the validation labels (sklearn `f1_score(labels=…, average='macro', zero_division=0)`; tested equal) ≥ `min_macro_f1_gain` |
| Non-inferiority | on every class with ≥ `min_class_support` validation flows, recall loss (deployed − candidate) ≤ `max_class_recall_loss` |
| Confirmation | the (1 − `confidence`) quantile of the cluster-bootstrap macro-F1 gain > 0. Resampling is that of `validation_gate._bootstrap`; a test checks it equals brute-force resampling with sklearn |
| Clusters | `origin_batch` (labels from one replay batch are drawn together; CESNET has no client or package identity) or `none` |

Decision reasons:
- `insufficient evidence: …`
- `rejected: regression` (gain < 0 or a recall loss over the margin)
- `rejected: negligible improvement`
- `insufficient evidence: improvement not confirmed by the cluster bootstrap`
- `accepted: …`
- `rejected: candidate model is … over the budget`

## Monitor after an update

`AdaptivePsiMonitor` (`pipeline/kernel/recalibrate.py`) is the B1 monitor plus `model_changed`. B1 itself is unchanged and still raises if asked.

- **On every deployed update** (all monitored retraining arms, identical settings), `drift_psi.calibrate` is rerun with the new model's scores on the **same CAL null windows** (same rule, count and seed).
- **PSI stays fixed:** PSI does not depend on the model, so the per-feature thresholds and the joint count *m* are unchanged. This is asserted every time (decision 6: fixed PSI reference). Only the uncertainty threshold moves.
- **Data:** CAL only (eligible calibration data, day-disjoint from TRAIN and STREAM), features only. CAL features are reloaded per recalibration; the null PSI is computed once.
- **Check:** a test requires the recalibrated threshold to equal a direct `drift_psi.calibrate` with the new model.
- **Optional HOLD-null check for the new model** (`retraining.recalibration_holdout_check`): it is repeated and recorded per recalibration. It is reported, never used to tune.

## Calibration admission (M3 limitation)

The M3 injected-drift (S1) calibration failed its HOLD-null check: 15% false alarms against 5% nominal. That stays a negative result. M3's zero-batch "detection delay" on S1 is **not** evidence of detection.

- **Proposed admission rule:** the realized HOLD-null alarm rate must be ≤ `retraining.admission.holdout_null_max_factor` × α. With 1.5 × α, as for retrieval in architecture section 6.4, S0 passes (4.5%) and S1 fails.
- **Who it applies to:**
  - alarm-triggered arms (B3, B4u, B4) with `purpose: final` are **refused** when the check fails;
  - engineering runs record the verdict in `adaptation.drift_admission` (`enforced: false`);
  - scheduled, random and oracle arms never depend on it, so they stay executable when the PSI calibration fails.
- **Open after an update:** the engineering runs show the recalibrated uncertainty threshold can fail the HOLD-null check after an update. Admission after an update is a team decision; see the settings document.

## Costs and memory

Retraining is **synchronous**: no flow is classified while a candidate is fitted, validated or published, and asynchronous retraining is not implemented. The run record separates the cost types.

| Cost | Where (run record) |
| --- | --- |
| Offline: workload build, initial training, monitor calibration | `offline.*` |
| Ordinary online inference | `online.critical_path_seconds` (`read`, `infer`, `sink`, `monitor`, `labels`), and `adaptation.throughput_during_retraining.steady_flows_per_second_excluding_update_stalls` |
| Retraining | per update in `adaptation.update_log[*].costs`: `materialize_seconds`, `fit_seconds`, `budget_check_seconds`, `validation_seconds`, `publish_seconds`, `swap_seconds`, training-matrix bytes and candidate model size; totals in `adaptation.retraining_seconds`; the stall is the `update` span (`online.critical_path_seconds.update`) and the batch latency maximum |
| Recalibration | `adaptation.recalibrations[*].seconds` (and the HOLD-null check seconds) |
| Memory during an update (old and candidate models coexist) | `update_log[*].memory`: RSS sampled every 10 ms during the update, VmHWM before and after (Linux) |
| Label store | `memory.label_store` |
| Lowest successful memory cap | `m4-memory-cap` matrix (OOM cells are kept and reported) |

## M5 additions

- **Delay and cooldown in synthetic days** (`labels.delay_days`, `retraining.cooldown_days`): converted at run time as days × mean batches per STREAM day. 0.25 day is 3 batches at 100K (500-flow batches) and about 344 at full XS. Within-day order is synthetic, so a "day" is a share of the replay, not wall-clock time. The resolved batch counts are recorded (`coordinator.label_store.delay_batches`, `adaptation.delay_batches`, `adaptation.cooldown_batches`).
- **Suspension after a failed recalibration** (`retraining.admission.on_recalibration_failure: suspend`, alarm-triggered arms only): once a post-update HOLD-null rate exceeds `holdout_null_max_factor` × α, later alarms open no opportunity. They are still recorded, and `adaptation.policy.suspension` records the failing check and the number of alarms not acted on. It requires `recalibration_holdout_check`. For final B3, this happened on three admitted S1 folds; final B4u used `continue` ([E5 results](../results/04-retraining.md)).

## Engineering-run results (S0 / S1 100K, S0 10K; details in [the experiment framework](experiment-framework.md#m4-measurements))

- **Correctness on real data:**
  - B0 and B1 are byte-identical to M3;
  - decisions, PSI and predictions are deterministic across repeats and memory caps;
  - all arms share one workload and one artifact;
  - B2r matched B3's count;
  - the in-update leakage and validation-isolation checks never fired.
- **Cost per update** (100K): materialization 0.07 s, fit 2.2 s, publication 0.06 s, recalibration 0.57 s (first) or 0.06 s (later), gate validation 9 ms.
- **Stalls:** updates are synchronous and take 92% of steady-state wall time (batch latency maximum 3.4 s). Outside updates, throughput equals B1's.
- **Memory:**
  - process peak 381 MiB, against B1's 229 MiB; anonymous peak about 286 MiB;
  - lowest successful cap 288 MiB, against B1's 160 MiB;
  - no growth with the number of updates once the allocator plateaus (12-cycle diagnostic).
- **B4 refits at almost every later alarm:** 18 fits for 1 deployment on S0, 28 for 1 on S1, because rejections do not restart the cooldown. See `cooldown_after`.
- **Gate evidence:** at 10K the gate never had evidence.
- **Admission:**
  - S0 passes (4.5%) and S1 fails (15%);
  - recalibrated thresholds fail the HOLD-null check after some updates (S0 B4: 13%; S1: up to 23.5%).
- **Scale limit:** at 100K, B2r's positions nearly coincide with B3's (only 12 slack batches), so the timing control needs the full-scale stream.

## Configuration

```yaml
purpose: engineering                     # final: needs a frozen pre-registration (and admission for alarm arms)
retraining:
  kind: full_refit
  cooldown_batches: 20                   # placeholder: 2 x delay
  cooldown_after: deployed               # or attempt
  schedule: {interval_batches: null}     # null = day boundary (B2)
  random_matched: {match_arm: B3, count: null, seed: 0, min_gap: null}   # min_gap null = cooldown
  oracle: {lag_batches: 0}
  selection: {kind: base_plus_released, max_released_rows: null}
  cache_base: false
  keep_published: false
  recalibration_holdout_check: true
  admission: {holdout_null_max_factor: 1.5}     # + on_recalibration_failure: suspend (M5; default continue)
  # M5 optional (no default, so existing identities are unchanged): cooldown_days: 0.5 replaces cooldown_batches,
  # converted per workload as days x mean batches per STREAM day (pipeline.kernel.labels.days_to_batches)
labels:
  delay_days: 0.25        # M5 optional: overrides the workload's labels.delay_batches at run time (the label plan,
                          # i.e. which rows are labelled, is unchanged, so the workload identity is unchanged)
validation:
  criteria: {min_validation_flows: 200, min_clusters: 10, min_macro_f1_gain: 0.01, max_class_recall_loss: 0.05,
             min_class_support: 30, confidence: 0.9, n_boot: 1000, seed: 0, cluster: origin_batch}
```

```sh
python -m pipeline.bench matrix configs/bench/matrices/m4-trigger-s0-100k.yaml   # B0, B1, B3, B2r, B2 (container)
python -m pipeline.bench matrix configs/bench/matrices/m4-gate-s0-100k.yaml      # B3, B4u, B4
python -m pipeline.bench matrix configs/bench/matrices/m4-memory-cap.yaml        # caps for B3, B4
```

A disabled retraining component is never imported, and its configuration sections are not part of the cell identity. B0, B0L and B1 cell ids and outputs are unchanged by M4.
