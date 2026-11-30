# Drift detection module (`drift_psi.py`)

This module watches a stream of network flows and raises an alarm when the
traffic, or the classifier's behaviour on it, no longer looks like normal,
**without using labels**. It also runs the full Part 1 experiment: train on
some adware families, replay traffic, add families the model has never seen,
and measure whether the alarm fires, how quickly, and how much accuracy drops.

## Quick start

From the repository root:

```bash
uv sync --frozen      # from the repository root
python3 drift_detection/test_drift_psi.py  # no data needed
python3 drift_detection/drift_psi.py       # teammate standalone synthetic experiment
```

For the separate pipeline integration demo, see [the integration guide](../docs/developer/drift-detection.md).

On the cleaned data from `clean_data.py`:

```bash
python3 drift_detection/drift_psi.py --flows data-cleaning/output/flows_clean.parquet \
    --splits balanced --seeds 0,1,2 --warmup 5 \
    --replay 0:15,0.05:10,0.10:10 --out-dir part1_clean
```

That runs 5 family splits x 3 seeds = 15 experiments (about 6–7 minutes on a
laptop). Add `--drop-routine` to remove routine traffic (DNS, router,
multicast) flagged by `clean_data.py`.

With the shared split and frozen model (one manifest and one model per split):

```bash
python3 drift_detection/drift_psi.py --flows data-cleaning/output/flows_clean.parquet \
    --manifest split1.csv,split2.csv,split3.csv,split4.csv,split5.csv \
    --model split1.joblib,split2.joblib,split3.joblib,split4.joblib,split5.joblib \
    --seeds 0,1,2 --warmup 5 --replay 0:15,0.05:10,0.10:10
```

The standalone `--model` interface expects a scikit-learn model with `predict_proba`; the pipeline's `BaselineClassifier` wrapper uses a different interface. See the integration guide before reusing a saved pipeline model here.

Until the frozen models exist, the script trains a **placeholder Random Forest**
(100 trees, depth 20, balanced class weights, untuned) on each split's train apps.

## Inputs

| Input | Required | Format |
|---|---|---|
| `--flows` | yes (omit for the synthetic demo) | CSV or Parquet, one row per flow: an app column (`app_id`), a family column (`family`), a label (`y` = 1 for adware, or a text `Label` where "BENIGN" means benign) and numeric features. `flows_clean.parquet` works as-is. |
| `--manifest` | no | CSV, one row per app: `app`, `family`, `part` (`train` / `cal` / `stream` / `unseen`). Comma-separate several files for several splits. Without it, the split is made by `--splits` / `--seen` / `--unseen` and written to `manifest.csv`. |
| `--model` | no | joblib file of a scikit-learn classifier with `predict_proba`, trained **only on that manifest's `train` apps**, on the same features. One file per split. |

Label and metadata columns (`y`, `app_id`, `family`, `is_routine`, `timestamp`, …)
are never used as features. A unit test guards this.

Main options:

| Option | Default | Meaning |
|---|---|---|
| `--window` | 10000 | flows per window |
| `--adware-share` | 0.10 | share of adware in every window |
| `--shares` | 0,0.01,0.03,0.05,0.10 | unseen-family shares to test |
| `--warmup` | 0 (use 5) | drift-free windows at the start of each stream used to re-center the thresholds |
| `--splits` / `--seeds` | — | `balanced` = 5 size-balanced family splits; seeds to repeat each split |
| `--alpha` | 0.05 | target false-alarm rate per window |
| `--n-boot` | 1000 | no-change windows used for calibration (keep ≥ 600) |
| `--drop-routine` | off | drop flows flagged `is_routine` |

## Outputs

Per run (one split, one seed), in its own folder:

| File | Contents | Used by |
|---|---|---|
| `replay.csv` | One continuous stream, window by window: phase (warm-up / monitor), unseen share, the three signals, which alarms fired, F1, recall | alarm times trigger retraining, accuracy-over-time chart (D4) |
| `detection_curve.csv` | Detection rate and mean F1 at each unseen share | slides |
| `delta_f1.csv` | Accuracy drop vs. no-change windows, 95% CI, significant or not | slides, report |
| `far_windows.csv` | Alarms on no-change windows (false-alarm rate) | detector validation |
| `per_family.csv` | Detection rate and model recall per unseen family | analysis |
| `thresholds.json` | Calibrated alarm thresholds | Glue port |
| `reference.json` | PSI bin edges and expected shares per feature | the Spark job must use the same bins |
| `manifest.csv` | The split that was used | train the matching model |

With several splits/seeds, the top folder also gets `summary_runs.csv` (one row
per run), `summary_by_share.csv` and `summary_by_split.csv`.

## How it works

**Split by app.** Every app goes to exactly one part, so the model, the
calibration and the stream never share an app. Seen families and benign apps are
split into `train` (model + PSI reference), `cal` (alarm thresholds) and `stream`
(monitoring). Unseen families appear only in the stream.

**Windows.** Each window has 10,000 flows, 10% of them adware. Unseen-family flows
*replace* seen-adware flows, so only the family mix changes. Windows are built
from 200-flow pieces of different apps' traffic, so several apps interleave, as
on a network with many phones.

**Three label-free signals per window.**

1. **PSI** per feature against the training distribution (decile bins fitted on
   training apps only). Alarm if at least *m* features exceed their own threshold.
2. **Flag rate**: share of flows the model calls adware. Two-sided: it can rise
   (new traffic looks like adware) or fall (the model misses a new family).
3. **Uncertainty**: share of flows the model is unsure about (confidence < 0.8).

**Thresholds.** Set on many resampled no-change windows (benign + seen adware
from `cal` apps), so that all three signals together give at most 5% false
alarms. Each signal gets a third of that budget.

**Warm-up** (`--warmup 5`). Different apps have different "normal" levels, so
global thresholds over-alarm on some streams. Each stream's first drift-free
windows set its own center; the calibration windows still set the spread.

**Validation.** The false-alarm rate is measured with app-grouped
cross-validation on non-overlapping no-change windows, with a 95% upper bound.
Detection rate, accuracy drop (dF1, using labels, for evaluation only) and
detection delay are measured on the stream.

## Results so far (placeholder model, cleaned data, warm-up 5, 15 runs)

| Measure | Result |
|---|---|
| False alarms, cross-validated | 1.5% of no-change windows on average |
| False alarms on the stream before unseen families arrive | 5 / 150 windows (3%) |
| Detection rate, unseen share 5% | 3% (no-change control: 2.5%) |
| Accuracy drop (dF1), unseen share 5% | −0.030 on average, significant in 10/15 runs |
| Accuracy drop (dF1), unseen share 10% | −0.059 on average, significant in 11/15 runs |

- New families **do** reduce accuracy in 3 of 5 splits (dF1 ≈ −0.05 when Dowgin,
  Ewind, Feiwo or Kemoge are unseen; ≈ 0 when Gooligan, Youmi and Selfmite are).
  This holds on raw, cleaned and routine-filtered data.
- False alarms are under control, but the label-free signals **barely detect**
  the drop. The placeholder model is weak (seen-adware recall 0.46–0.61), so its
  outputs hardly change when new families arrive.
- Removing routine traffic did not make the model stronger.

These numbers will be rerun with the frozen baseline model.

## Reusable functions

| Function | Purpose |
|---|---|
| `fit_reference(train_df, features)` | PSI bins from training data (→ `reference.json`) |
| `score_window(reference, window_df)` | PSI per feature for one window |
| `calibrate(reference, null_windows)` | alarm thresholds (→ `thresholds.json`) |
| `recenter(thresholds, warmup_windows)` | adjust thresholds to one stream (also usable after a retrain) |
| `alarms(window_stats, thresholds)` | which signals fired for one window |

## Tests

`python3 drift_detection/test_drift_psi.py` runs 20 tests from the repository root, no data needed. They cover the PSI maths,
inf/NaN handling, the fast vs. simple PSI agreeing to 1e-12, label columns never
becoming features, no app shared between parts, no flow reused across windows,
calibration hitting the target false-alarm rate, the two-sided flag alarm,
dF1, detection delay and warm-up re-centering.

Same seed + same data + same library versions = identical outputs.

## Limitations and next steps

- Results use the placeholder model; rerun with the frozen models and manifests.
- Per-flow classification is weak on this data; classifying aggregated
  per-app windows may make the drift signals informative.
- If label-free alarms stay quiet, Part 2 needs another trigger, such as a small
  labeled spot check per window (dF1).
- Each stream has only ~5–8 seen-adware apps, so false-alarm estimates per run
  are noisy; report results over all runs.
- To do: an online `check_window()` interface for the retraining loop, KS test
  with Bonferroni correction, and the Glue/Spark port of PSI.
