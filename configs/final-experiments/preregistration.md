# Pre-registration: what must be decided before final runs

Status: `configs/bench/preregistration.yaml` is **draft** (every `value` is null). While it is draft the pipeline
refuses `purpose: final` for retraining arms, so `submissions/p0-pipeline-final.yaml` records refusals only. This
note does not freeze anything; it lists the proposals of the pipeline workstream
(`docs/plans/m4-experimental-settings.md`, the `proposed` fields of the register) and the evidence the engineering
runs will add.

| Setting | Proposed (pipeline workstream) | Used by the engineering runs here |
| --- | --- | --- |
| label budget / delay | 5% of STREAM flows; delay 0.25 stream day | workload placeholders; `labels.delay_days: 0.25` |
| cooldown | 2 × delay, restarted after every attempt | `retraining.cooldown_days: 0.5`, `cooldown_after: attempt` |
| gate | macro-F1 gain ≥ 0.01 with cluster-bootstrap 90% lower bound > 0; class recall loss ≤ 0.05 (≥ 30 flows); ≥ 200 validation flows, 10 clusters; cluster = origin batch | defaults (same values) |
| drift admission | HOLD-null alarm rate ≤ 1.5 × α at calibration and after every recalibration; suspend alarm arms on failure | `admission.holdout_null_max_factor: 1.5`, `on_recalibration_failure: suspend` |
| classifier budget | 64 MiB per model version; process cap = lowest successful cap + 25% at final scale | `model.max_model_bytes: 64 MiB`; whole-job limit 4 GiB |
| drift α, q_feat, confidence, calibration windows | not proposed (M3 defaults 0.05 / 0.99 / 0.8, 200 windows) | M3 defaults |
| random matched (B2r) | B3's realized attempts, uniform positions with gap ≥ cooldown, 3 seeds | 1 seed (engineering) |

Known admission issue: the S1 initial calibration's HOLD-null rate is 15% against the proposed 7.5% limit, so
final alarm-triggered S1 cells would be refused unless the calibration rule changes (the register lists one
pre-registered alternative evaluated on HOLD-null only).

To freeze: fill every `value`, set `status: frozen` and `frozen_on`, commit, then rebuild the final plan
(`python -m scheduler plan configs/final-experiments/submissions/p0-pipeline-final.yaml --out ...`): the plan hash
changes because the pipeline's dispositions change, and the cells become runnable. Every run record stores the
register's SHA-256.
