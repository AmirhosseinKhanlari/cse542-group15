# B1: PSI drift monitor on the shared coordinator (M3)

**Status: implemented (M3, 2026-11-29). Passive monitoring only:** alarms are recorded and exposed and never change the model; retraining is M4.
- **Code:** `pipeline/kernel/monitor.py`, with the online integration in `pipeline/kernel/frozen.py` and the `calibrate` phase in `pipeline/bench/phases.py`.
- **Tests:** `tests/test_psi_monitor.py`.
- **Evidence:** `experiments/pipeline-ablation/evidence/m3_20261129/`.

## What it reuses, and the only deviations

B1 is built from the existing standalone detector `drift_detection/drift_psi.py`, unchanged; no new detection algorithm is introduced.

| Step | Implementation | Semantics |
| --- | --- | --- |
| Feature selection | Final pipeline FS-B uses 109 features; constants are dropped by `fit_reference` on EDGE rows. Final standalone retrieval uses 110; earlier M4-Q used 111. | Same as the detector's `select_features` / `fit_reference` |
| Binning | `bin_indices` with the workload schema's decile edges | Unchanged |
| Reference distribution | Expected proportions of the REF rows (TRAIN ranks < `reference.rows`), `_smooth(bincount)` | Identical to `_proportions` (tested exactly); the rule of the familiarity bridge's `psi_reference` |
| PSI per feature | `psi_from_bins` | Equals `score_window`: on real data the difference was exactly 0.0 |
| Thresholds | `calibrate(reference, null windows, alpha, q_feat)` | Per-feature quantile T_f, joint count m, each signal α/3 |
| Alarm rule | `alarms(WindowStats, Thresholds)` | PSI (≥ m features over T_f) or flag rate or uncertainty |

The multi-class adaptation of the architecture (section 4.3) brings two deviations, both documented:
- **Uncertainty** is the share of flows whose **max class probability** is below `drift.confidence` (0.8). This is the detector's `max(p, 1 − p) < 0.8` generalized to many classes.
- **Flag rate** (the share of flows called adware) has no multi-class meaning. It is held at 0.0 in null and stream windows, so its calibrated band is [0, 0] and it never fires. Its α/3 share of the false-alarm budget is unused.

Predicted-class PSI (a "prediction drift" column) is **not implemented**. It would be an addition to the detector and needs a team decision.

**Null windows:**
- Each window is drawn without replacement from one day of the CAL role (Thu 7, Sun 10 Oct), with the stream's batch size; `drift.calibration.windows` sets the number (200) and `seed` the draw.
- The original two-stage app-piece bootstrap needs client identity, which CESNET lacks. This configurable choice is recorded in the calibration provenance.

## Data isolation

Monitoring never reads a label value:
- features come from feature shards;
- the REF selection reads only the sidecar's `rank` column;
- the HOLD-null check reads only `is_null`;
- `features_only` refuses any other sidecar column.

Tests prove it twice. Calibration on a workload whose sidecars have no APP or CATEGORY column gives identical reference and threshold hashes. The online B1 phase runs with the `labels/` directory deleted.

## Lifecycle and outputs

1. **Offline `calibrate` phase (P3)**, run only for arms with the drift component; B0 and B0L run no such process.
   - It writes `<artifacts>/monitors/<monitor_key>/{reference,thresholds,calibration}.json`.
   - `monitor_key` hashes the workload content, schema, model SHA-256, drift configuration and monitor code, so repeats and arms share one calibration.
   - It also reports the **HOLD-null check**: the realized alarm rate of the calibrated rule on HOLD-null windows (a different day), with a Clopper–Pearson bound (`drift_psi.cp_upper`). It is reported only, never used to tune.
2. **Online (P5–P7):**
   - The coordinator calls `PsiMonitor.observe(batch, output)` after inference.
   - Signals go into each batch event (`alarm`, `alarm_psi`, `alarm_flag`, `alarm_uncertain`, `psi_k`, `uncertain`, `psi_mean`, `psi_max`, `features_over`).
   - Per-batch, per-feature PSI goes to `psi.npy` (batches × features, float64, on disk).
   - Alarm events go to `drift_events.jsonl`.
   - The monitor is imported only when enabled (checked in a subprocess).
3. **Post-hoc (P9):** alarms by day and by signal. For injected drift: alarms before onset with a Clopper–Pearson bound, and the first alarm at or after onset. Within-day order is synthetic, so delays are counted in synthetic-order batches.

**Reference provenance** (in the run record, `adaptation.drift.calibration`): the monitor key, reference and threshold file hashes, the workload content id, the schema id, the model SHA-256, and descriptions of the reference and null selection.

## Configuration and commands

```yaml
arm: B1                     # family component_ablation (or memory_budget)
drift:                      # placeholders: configs/bench/preregistration.yaml (status: draft)
  alpha: 0.05               # drift_psi.calibrate default
  q_feat: 0.99              # drift_psi.calibrate default
  confidence: 0.8           # uncertainty cut-off (detector default)
  calibration: {windows: 200, seed: 0}
```

```sh
python -m pipeline.bench matrix configs/bench/matrices/m3-b1-100k.yaml        # B0 vs B1, Linux container
python -m experiments.psi_monitor_crosscheck --run <B1 cell> --workload <workload> --monitor <monitor dir> --out X.json
```

## Correctness

| Check | Result |
| --- | --- |
| Reference vs `_proportions` on REF rows | Equal (fixture and the three real workloads) |
| Thresholds vs `drift_psi.calibrate` on `score_window` null windows | Equal (T_f within 1e-9 relative; m, flag band, uncertainty quantile exactly) |
| Per-batch PSI vs `score_window`, decisions vs `alarms` | Real data: maximum absolute PSI difference 0.0; 84 / 83 / 42 batches (S0 100K, S1 100K, S0 10K), all decisions compared, 0 mismatches (`psi_crosscheck_*.json`) |
| B1 predictions = B0 predictions | Same prediction digests on all three workloads |
| Alarms never change the model | One model version per run; `model_changed` raises |
| Disabled monitor | B0 does not import the monitor module, runs no `calibrate` process, writes no `psi.npy`, and records `n/a` drift fields |

## M3 measurements (Linux container, one thread; same workload and model artifact for B0 and B1)

| | B0 | B1 |
| --- | --- | --- |
| S0 100K throughput (flows/s, 3 repeats) | 151.9K ± 1.2K | 62.9K ± 1.7K |
| Latency p50 / p95 per 500-flow batch | 3.11 / 3.32 ms | 7.48 / 8.33 ms |
| Steady-state critical path (75 batches) | read 111, infer 127, monitor 0 ms | read 117, infer 135, **monitor 360 ms** (58% of steady wall) |
| PSI cost | — | 4.6 ms per 500-flow batch; 3.3 ms per 100-flow batch (10K), so mostly per batch |
| Anonymous peak memory | 138.3 MiB | 138.6 MiB (+0.3) |
| Steady RSS / process peak | 228.1 / 228.4 MiB | 228.6 / 229.0 MiB |
| Offline calibration | — | 0.7 s (100K: REF 20K rows, CAL 10K rows, 200 + 200 windows) |
| S0 10K throughput | 53.0K | 18.0K |

The PSI cost is dominated by the detector's existing `bin_indices` (a pandas conversion and `searchsorted` per feature). It is preserved as is. A semantics-preserving faster binning, or pre-binned shards (an `ingestion` variant), would be later optimizations, measured as such.

**Memory caps for B1** (online phase, hard cgroup limit, no swap; `memory_cap_sweep_b1.json`):

| Cap | Outcome |
| --- | --- |
| 128 MiB | OOM-killed |
| 144 MiB | Completes, but thrashes: 227 flows/s (vs 64K), 1.09M `memory.max` events, 56M file refaults, 2.1M major faults |
| 160 MiB | **Lowest cap that runs at full speed**: 62K flows/s, 973 reclaim events, 249 refaults |
| 192, 256 MiB | 64K flows/s |

The anonymous peak is 138 MiB at every cap, so monitoring does not change the memory requirement measured for B0 in M2.

**Alarms (descriptive; thresholds from CAL only, not tuned on these results):**

| Workload | Alarms | Pattern | HOLD-null check (independent day, nominal 5%) |
| --- | --- | --- | --- |
| S0 100K (natural) | 38 / 84 batches (21 PSI, 18 uncertainty, 0 flag) | 2/15 on Mon 11 Oct rising to 10/15 on Thu 14; 6/6 and 6/7 on the weekend | 4.5% (9/200), upper bound 7.7%: the calibration transfers |
| S0 10K (natural) | 5 / 42 | — | 3.0%, upper bound 5.8% |
| S1 100K (injected unseen apps, onset Wed 13) | 74 / 83; 16/25 before onset, 58/58 after; all 74 involve uncertainty | — | **15%** (30/200, all uncertainty), upper bound 19.8%: the S1 model's uncertainty threshold **does not transfer** from CAL days to the HOLD day |

**Interpretation limits:**
- On S0, alarms measure W-41 against a W-40 reference. They are natural change, not false alarms by definition.
- On S1, the monitor alarms in 64% of batches before onset, so the zero-batch "delay" after onset is not evidence of detection.
- The S1 null check shows the uncertainty signal is miscalibrated across days for that model. Fixing it (for example a different calibration window rule, or day-stratified thresholds) is a pre-registration decision, not a tuning step.

## How M4 consumes drift events (implemented; [retraining guide](retraining.md))

- **Policy input:** `AlarmPolicy.opportunity(t, signals)` already reads `signals['alarm']`.
- **Active monitoring:** `drift.mode: active` with a retraining trigger (B3, B4, B4u, B5) attaches that policy and an updater to the coordinator. No coordinator change is needed; B1 is a monitor without a policy.
- **After an effective update:** the coordinator calls `monitor.model_changed(model)`. M4's `AdaptivePsiMonitor` (`pipeline/kernel/recalibrate.py`) reruns `drift_psi.calibrate` with the new model on the same CAL windows. PSI thresholds are asserted unchanged (fixed reference, decision 6); only the uncertainty threshold moves. B1 itself still raises there by design.
- **Admission:** alarm-triggered final runs require the HOLD-null check to pass (proposed: rate ≤ 1.5 × α). Engineering runs record the verdict.
- **Mergeable / parallel PSI:** B1 stays the sequential baseline. The audit and integration plan are in [PSI aggregation](../plans/psi-aggregation-integration.md).
- **Drift events:** `drift_events.jsonl` and `adaptation.drift.alarm_batches` hold the triggering batches and fired signals; `features_over` in each event lists the monitored features over T_f.

## Decisions for the team (not taken here)

1. **Calibration window rule:** the per-day draw without replacement versus alternatives. The S1 HOLD-null result says this matters.
2. **α, q_feat and confidence:** keep the detector defaults or pre-register others.
3. **Flag rate:** leave it neutral (α/3 unused) or re-split α between the two remaining signals.
4. **Prediction drift:** add predicted-class PSI or not.
5. **Warm-up re-centering:** the detector's existing `recenter`, not used in M3.
