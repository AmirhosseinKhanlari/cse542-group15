# Caching, snapshots and test tiers

The update experiments ([step 1](update-comparison.md), [step 2](alarm-policy.md) and the checkpoint check) took 3.5 to 25 minutes per run. This guide explains:

- what makes reruns fast without changing any result;
- how a completed run is recorded as a snapshot;
- which tests to run when.

## Where the time went

Measured on the `_final` runs of 2026-11-20 (24 cores, 7 GB RAM, WSL):

| Cost | Share of a run | Notes |
| --- | --- | --- |
| Full-retrain fits | 58% (step 2) to 88% (generous step 1) | 22-23 s per refit. The checkpoint check refits the continuing run's models again before every checkpoint: 55 refits in the generous configuration. |
| Loading the 1.2 GB base forest | 33-60 s per run | 6.7 s per load, 5-9 loads per run |
| Scoring flows | 34-55 s per run | One thread: 156 ms per 1,000-flow batch |
| Detector calibration (step 2) | 96 s | Includes rescoring 410,000 calibration flows after every update |
| Reading app groups from Parquet | about 7 s per run | Too small to be worth caching |

## What is cached

`pipeline/run_cache.py` stores three kinds of entries under `cache/` (Git-ignored; safe to delete at any time):

| Entry | Key covers | Saves |
| --- | --- | --- |
| **Predictions** (`proba/`): P(adware) of a model on exact rows | the model's fingerprint, the scored rows' bytes, library versions, the prediction code | scoring, and therefore loading or fitting the model |
| **Fit records** (`fit/`): tree count, node count and fitting seconds of a fitted forest | the forest's fingerprint | repeating a fit whose predictions are cached |
| **Base description** (`base/`): feature names, training-app signature, hyperparameters, tree and node counts | the base model file's SHA-256 | loading 1.2 GB just to check it |

Fitted forests are **not** stored. One forest takes 1.2 GB on disk and about 8 s to load, against 22 s to refit. A prediction entry takes 8 KB per batch and makes the model unnecessary.

## Fingerprints and invalidation

Every model state has a fingerprint, a SHA-256 over everything that determines it:

| Model | Fingerprint covers |
| --- | --- |
| Base forest (keep, threshold-only, and every strategy before its first update) | the SHA-256 of `results/app_disjoint.joblib` |
| Full retrain after an update | estimator class and every hyperparameter except `n_jobs` and `verbose` (these do not change a scikit-learn forest); the bytes, dtype and shape of the training and released-label arrays, in row order; numpy, scikit-learn, scipy and Python versions and the machine type; the source of `FullRetrain._fit` |
| Incremental after an update | the previous fingerprint, the new labels' arrays, `new_trees`, library versions, and the source of `Incremental._add_trees` |

Invalidation rules:

- **Lookups are by content only, never by name, date or run.** An entry can only be found by a computation whose inputs are identical, so a cached value is exactly what the computation would return.
- **Upstream changes invalidate automatically.** A change to the data, app groups, plan, label budget, delay, schedule or policy changes the arrays a model is fitted on or scores, and with them every key downstream.
- **Code changes invalidate their own entries.** Editing the fitting or prediction code changes its source digest, so older entries become unreachable.
- **Threshold-only** never changes the model, so it shares the base forest's predictions. Its threshold is re-chosen live at every update from those predictions.
- **Unseeded forests are never reused.** A forest with `random_state=None` differs on every fit, so it gets no fingerprint.
- **Rebuilt forests are checked.** A forest rebuilt on demand must have its record's tree and node counts; otherwise the run stops with an error.
- **Bad entries count as misses.** An entry that cannot be read, or has the wrong length, is a miss and is rewritten.

## Lazy models

Strategies built from a `BaseForest` load or fit a forest only when a prediction they need is not cached:

- **Full retrain:** an update whose fit has a record releases the old forest and keeps the fit's inputs. The forest is refitted only if a later prediction is missing, for example when a checkpoint model scores batches it never scored before.
- **Incremental:** keeps the labels of every update. A missing prediction rebuilds the forest by loading the base forest and replaying the warm-start fits in order.
- **Run reports:** they take tree and node counts from the records when the forest is not in memory.

## Deterministic parallel prediction

scikit-learn's `predict_proba` with `n_jobs > 1` adds the trees' probabilities in whatever order the threads finish. The last bit of a probability can then differ between runs. One calibration flow at exactly P = 0.20 landed on either side of the threshold in 5 of 12 repeated step-2 calibrations.

`forest_probability` scores the trees on all cores but adds them in tree order, which is bit for bit the single-threaded result (tested). Scoring is about 10 times faster than the single-threaded prediction used before, and step 2's detector calibration is now deterministic.

## Reproducibility across machines (2026-11-21)

**Cached results and exact reproduction hold within one platform, not across platforms.** Stage 0 found two things ([results](../experiment-results/retraining-stage0.md#local-reproduction-macos-arm64)):

- **Prediction from a saved forest is bitwise identical** on Linux x86_64 and macOS ARM64.
- **Fitting a new forest is not.** The fits were deterministic on each machine. But with the same training rows, seed and library versions (scikit-learn 1.7.2, numpy 1.26.4), the Mac and Linux fits shared 0 of 100 trees and gave different probabilities on most flows. The cause is not verified; compiled floating-point differences in the tree builder are plausible.

Consequences:

- **Fit every arm of a comparison on one machine, in one environment.** Compare a refit only with baselines refitted there. E2 Part A does this: every arm against its seed-matched baseline refit from the same run ([guide](retraining-part-a.md)).
- **Platform differences are not experimental effects.** A difference between a Mac-trained model and the Linux-trained frozen forest (`results/app_disjoint.joblib`) mixes the change under test with the platform, so treat the frozen forest as a historical reference for Mac-trained models.
- **Platform is part of a run's identity.** Cache keys and snapshots record the machine and library versions. Do not mix fits from different platforms in one comparison, and expect `verify` to fail across platforms.
- **Moving work to other machines** (for example AWS, which a teammate handles separately) changes fitted models whenever the CPU architecture or library build changes. Re-establish baselines on the new machine before comparing predictive results. Timing measurements are unaffected.

## Using it

The cache is on by default (`use`).

```sh
python3 -m experiments.update_comparison --output results/step1_rerun            # reuses whatever matches
python3 -m experiments.update_comparison --cache off --output results/step1_nocache   # from scratch, no cache
python3 -m experiments.update_comparison --cache refresh --output results/step1_fresh # recompute, overwrite entries
python3 -m pipeline.run_cache            # size of the cache
python3 -m pipeline.run_cache --clear    # delete it
```

- `CSE542_CACHE=off|use|refresh` sets the default mode, and `CSE542_CACHE_DIR` moves the cache.
- The same commands, with dated output folders, are in [`scripts/`](../../scripts/index.md): `step1.sh`, `step2.sh`, `checkpoint.sh`, `compare.sh`, `report.sh`, `cache.sh` and `cost_benchmark.sh`.
- With cached predictions, **inference seconds** measure cache reads, and **peak memory** excludes fits that did not happen. The **training seconds** of a reused fit are those recorded when it was fitted. For cost measurements, use `--cache off`.
- Entries are written to a temporary file and renamed into place, so an interrupted run never leaves a partial entry. After a power failure, delete `cache/` if in doubt.
- Cache entries hold numbers and JSON only, never pickles.

## Snapshots of completed runs

Each experiment writes into `.NAME.partial-*` next to its output directory, and renames it to the output directory only when the run has finished. An output directory therefore always holds a complete run.

A snapshot is a record, not a checkpoint: an interrupted run is never resumed, and its partial directory can be deleted. Besides the existing outputs, a snapshot holds:

- `snapshot.json`:
  - the experiment, command and creation time;
  - the config files' paths and SHA-256, the resolved configuration and the seeds;
  - the dataset, app-group and base-model SHA-256;
  - the Git commit and dirty flag, and the SHA-256 of every source file under `pipeline/`, `experiments/` and `drift_detection/`;
  - library versions, and the cache mode and counts;
  - the SHA-256 and size of every file in the snapshot;
  - an `experiment_key` over the experiment, resolved configuration, inputs, source files and libraries. Two snapshots with the same key ran the same code on the same inputs, so everything except timings must be identical.
- `predictions.npz`: P(adware) of every flow, per strategy (and policy or checkpoint), in plan order.
- `replay_plan.npz`: the ordered plan, now also in step 2 and the checkpoint check. It includes the label-release schedule (`released_after_batch` for every labelled row).

Reuse a snapshot without rerunning anything:

```sh
python3 -m experiments.update_comparison --report-from results/update_comparison_20261120_final   # reprint the report
python3 -m pipeline.snapshots compare results/A results/B   # same results? (ignores timings, cache use, provenance)
```

`compare` checks per-batch outputs, summaries and saved arrays, and exits with status 1 on any difference. It also works on results directories written before snapshots existed.

**After a code change, rerun the experiment instead of patching an old snapshot.** The cache reuses every fit and prediction whose inputs and code are unchanged and recomputes the rest, so only the affected strategy and policy pairs cost time. Nobody has to decide by hand which pairs a change affects.

A **reference run** should be made from a clean commit, so its `snapshot.json` shows `dirty: false`.

## Test tiers

| Tier | Command | Time | What it checks |
| --- | --- | --- | --- |
| Fast (default) | `python3 -m unittest discover -s tests` | about 25 s | Synthetic data; units, cache, snapshots, and `tests/test_replay_regression.py` |
| Integration (opt-in) | `CSE542_INTEGRATION=1 python3 -m unittest tests.test_real_data_cache` | about 1 min | Real base forest and app groups, a 12-batch plan, training sliced to every 20th flow. Uncached, cold-cache and warm-cache runs must be identical, the warm run must load and fit nothing, and the final-test guard must still hold. |
| Full scale | the experiment commands above, then `python3 -m pipeline.snapshots compare` | minutes | Complete experiments against a reference snapshot |

**The regression fixture** (`tests/test_replay_regression.py`) replays a small deterministic plan with every strategy under both policies, with the real detector monitor:

- The plan includes a delayed label release (delay 2), alarms in every run, and effective and non-effective updates.
- Its expected event order, update counts, confusion matrices, thresholds and tree counts are stored in `tests/expected/replay_regression.json`.
- Each test run recomputes them without a cache and compares; timings are never compared.

After an intended behavior change, regenerate the file and review its diff:

```sh
CSE542_UPDATE_EXPECTED=1 python3 -m unittest tests.test_replay_regression
git diff tests/expected/replay_regression.json
```

## Validation (2026-11-21)

Every run below used the new code. Each was compared with `python3 -m pipeline.snapshots compare` against the `_final` run of 2026-11-20, made with the old code and no cache. Outputs are in `results/cache_check_20261121/` (local).

| Run (cache state) | Old code | New code | Results against the old run |
| --- | --- | --- | --- |
| Step 1, placeholder labels (empty cache) | 212 s | 174 s | identical |
| Step 1, placeholder labels (rerun) | 212 s | **12 s** | identical |
| Checkpoint check (after step 1) | 408 s | **74 s** | identical; only the config path is spelled differently (absolute against relative) |
| Step 2 (after step 1) | 521 s | 446 s | identical per batch (alarms, updates, confusion matrices); the initial thresholds now equal the v3 baseline (`True`, was `False`), and the "not bitwise deterministic" limitation is gone |
| Step 2 (rerun) | 521 s | **50 s** | same as the line above |
| Step 1, generous labels (empty cache) | 656 s | 660 s | identical; this run is almost all first-time fitting |
| Checkpoint check, generous labels (after step 1) | 1,474 s | **100 s** | identical |
| Step 1, placeholder labels, `--cache off` | 212 s | 208 s | identical |

The cache held 93 MB after these runs.

The tests also pass:
- the fast suite: 151 tests (2 skipped: the integration tests) and the detector tests, 20/20;
- the real-data integration test: in 48 s, cold and warm cached runs equal the uncached run for all four strategies.

Not yet done at the time of writing: applying the findings of a code review of these changes.
