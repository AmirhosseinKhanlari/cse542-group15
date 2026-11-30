# Pre-registration (final evaluation)

**Frozen on 2026-11-30 (UTC).** The authoritative register is `configs/bench/preregistration.yaml` (`status:
frozen`). Every run record stores its SHA-256 in `reproducibility.preregistration_sha256`. The decisions and their
rationale are in [`docs/plans/final-experiment-review.md`](../../docs/plans/final-experiment-review.md) §5, and the
summary is in [`final/README.md`](final/README.md) §3.

The earlier draft of this note listed a 200-flow gate evidence minimum. The frozen value is **1,000 validation flows
and 10 clusters**.

Admission rules are unchanged:
- S1 fold 0 fails the initial HOLD-null check (15% > 7.5%), so its alarm-triggered arms are refused at run time.
- `retrieval_calibration` is `not_run`, so B1k and B5 are not run.

Changing a frozen value requires a new dated entry and a new commit.
