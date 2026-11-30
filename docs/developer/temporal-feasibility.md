# Temporal feasibility: does window order add information? (preregistration)

**Status: preregistration, committed before any real-data fit.** Commit this page together with `configs/temporal_feasibility.yaml`, `splits/temporal_populations.json`, `experiments/temporal_feasibility.py` and `tests/test_temporal_feasibility.py`. `experiments.temporal_feasibility run` refuses to start unless the config, this page and the populations file are committed and unchanged, and the populations rebuild identically from the data.

**This is an independent, exploratory feasibility check.** It touches no replay, detector, retraining strategy or validation gate, and nothing goes into the production pipeline.

## Question

E2 Part A found that heavily weighted Selfmite labels barely change flow-level recall. One untested explanation is that single flows carry too little information, while **sequences of activity** might carry more. So:

> Does the **order** of time windows within a capture distinguish adware from benign captures **beyond order-independent aggregation** of the same frozen-forest flow scores?

**An HMM must beat both aggregation and its own shuffled control.** Beating the flow-level baseline is not enough.

## Temporal data quality (canonical v1 data; inspected before this design)

These were measured on the non-final groups only, read through the guarded loader:

| Property | Finding | Consequence |
| --- | --- | --- |
| Timestamp resolution | 1 s; no sub-second part | Order within a second is unrecoverable |
| Same-second ties | median 89% (benign) and 92% (adware) of a capture's flows share their second with another flow | Flow-by-flow sequences are not meaningful |
| Concurrency | median 98–99% of flows start before the previous flow has ended | Flows are concurrent sockets, not a sequence; use **time windows** |
| Clock | 38 captures have internal gaps > 1 h on v1 (12-hour clock); identical to the unmerged v2 branch's `timestamps_reordered` list | Exclude them. **v1 stays the canonical dataset.** |
| Duration | median 48 min (adware) vs 12 min (benign) | Compare a **common window** from the capture start |
| Reboot | every adware capture (v2 metadata), median minute about 24; 1 adware and 2 benign before minute 8 | Exclude reboots inside the window |
| Recording-protocol artifact | Benign flows per minute drop sharply after minute 5 (medians 85, 63, 79, 82, 82, **31, 14, 11**); adware stays at 84–105. Over minutes 0–5 the two profiles are similar. | An ordered model on longer windows could learn the recording script. **The window is the first 5 minutes.** |

**Verdict:** meaningful temporal evaluation is possible only at window granularity within the first 5 minutes. That is short, but enough for a minimal test.

## Populations (prelisted in `splits/temporal_populations.json`)

- **Eligible:** development captures the frozen forest never trained on: v3 validation (minus its 3 training-shared packages), detector calibration and replay. Training and the reserved final test are never read.
- **Excluded:**
  - captures shorter than 10 minutes (48);
  - clock-reordered captures (23);
  - captures whose v2 reboot falls before minute 5 (2).

  The v2 per-capture metadata is read-only; no data are taken from that branch.
- **Result:** **46 adware captures in 10 families** (Selfmite 2) and **769 benign captures** (Benign2015 214, Benign2016 270, Benign2017 285).
- **Folds (5):** each adware **family** is entirely in one fold (2 families per fold). Family is the proxy for a recording session; the four Selfmite captures, for example, are one session. Each benign **package** is entirely in one fold. HMMs and symbol cut points are fitted on four folds and applied to the fifth.

## Methods (same captures, same windows, same flow scores)

**Inputs, shared by all three methods:**

- **Flow scores:** the saved frozen forest's P(adware) per flow. It never trained on these captures, so nothing is refitted. Its predictions are platform-independent.
- **Windows:** 10 windows of 30 s over [0, 300) s from the capture's first flow. Window statistic: mean P of the window's flows (empty windows: 0.4% of benign, 0% of adware).
- **Symbols:** 0 = empty window; 1–3 = tertile of the window mean. Cut points are tertiles of non-empty **training-fold** window means.

**Methods:**

| Method | Capture score |
| --- | --- |
| **A**: aggregation (order-independent, nothing fitted) | Mean of the window means |
| **B**: ordered HMM | log P(sequence \| adware HMM) − log P(sequence \| benign HMM) |
| **C**: shuffled HMM (negative control) | As B, but the 10 symbols of every capture are permuted (seed 20261128, per capture), in both training and test sequences. Window contents and symbol counts are unchanged; only order differs. |

**HMM settings** (`hmmlearn` 0.3.3 `CategoricalHMM`): 2 states, 4 symbols, 200 iterations, tol 1e-4. Five fixed restarts (seeds 42–46) keep the best training log-likelihood; this is not a hyperparameter search. Emission probabilities are floored at 0.001.

## Metrics and uncertainty

**Unit:** capture-level, on pooled cross-fitted scores. Flows are never treated as independent units.

| Metric | Definition |
| --- | --- |
| ROC-AUC | per method |
| Recall at matched benign FPR | capture-level recall at 5% and 10% benign FPR (ROC read-off) |
| Precision and F1 | at the threshold flagging ≤ 10% of benign captures |
| Order differences | AUC differences **B − C** (does order matter?) and **B − A** (does the HMM beat aggregation?) |
| Aggregation reference | **A − flow**: A's capture AUC against the flow-level AUC of the same flows (different units, reported as a reference) |
| Counts | captures, families and packages behind every number |

**Uncertainty: a two-level bootstrap.** Resample adware families and benign packages (2,000 resamples, 90% intervals).

**Robustness:**

- **Leave-one-family-out:** B − C and B − A with each adware family removed.
- **Benign2017-only negatives:** the campaign closest in time to the adware recordings.

**Overhead:** RF scoring time, HMM fit and score time, runtime, peak memory.

## Outcome rules (preregistered)

| Outcome | Conditions |
| --- | --- |
| **1: temporal order adds value** | B − C ≥ +0.03 AUC and B − A ≥ +0.03, each with a 90% lower bound > 0; both positive in **every** leave-one-family-out; both positive with Benign2017-only negatives |
| **2: aggregation helps, ordering does not** | Not Outcome 1; A − flow ≥ +0.05 with a 90% lower bound > 0, and positive with Benign2017-only negatives |
| **3: neither helps reliably** | Otherwise |

**Stopping rule:**

- **Outcome 2 or 3:** stop HMM work.
- **Outcome 1:** permits only a written proposal for further temporal investigation. It does not permit integration.
- **No reruns** with other windows, states or symbols after results.

## Known limitations

- **Short sequences:** 10 symbols per capture, so an HMM can only show coarse order effects.
- **Few sessions:** 46 adware captures in 10 families (sessions), so intervals will be wide.
- **Confounds A can absorb:** "aggregation helps" can reflect recording-campaign or date differences, because all adware was recorded on 13–16 June (see the [E1 caveats](../plans/research-assessment-final.md)). Benign2017-only negatives are the check. The order contrast B − C is protected against level confounds by construction, but not against residual order artifacts of the recording protocol inside the 5 minutes.
- **Reused data:** replay and detector-calibration captures have been examined before. Exploratory.

## Run

```sh
python3 -m experiments.temporal_feasibility check
python3 -m experiments.temporal_feasibility run --output results/temporal_feasibility_<date>_mac
python3 -m experiments.temporal_feasibility report results/temporal_feasibility_<date>_mac
python3 -m unittest tests.test_temporal_feasibility
```

**Dependency:** `hmmlearn` 0.3.3, needed only for this experiment. It is installed in the local environment and **not** added to the uv lock (`pyproject.toml`), so the pipeline and the AWS bundle are unaffected.
