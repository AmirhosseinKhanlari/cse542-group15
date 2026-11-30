# App coverage experiment

> **Reproducing these results (since 2026-11-20).** The real-data experiments in this guide read v1 replay, which contains captures now reserved as the final test, so the pipeline refuses to run them by default. Prefix a command with `CSE542_ALLOW_FINAL_TEST=1` to reproduce the historical results; do not use them for new tuning. See [app groups](../data/app-groups.md#final-test-guard).

This classifier-only experiment tests whether adding training apps changes Random Forest performance while replay apps remain fixed. The implementation is `experiments/app_coverage_check.py`.

## Design

The experiment uses the existing seed-42 app assignments and the saved default Random Forest baseline. It compares three **nested** training sets:

1. The original 579 training apps.
2. Those apps plus the 121 apps previously used for classifier validation: 700 apps.
3. Those apps plus the 122 apps previously reserved for detector calibration: 822 apps.

All stages evaluate on the same 982 replay apps. Selfmite remains absent from every training stage. The two new models use the original Random Forest settings: 100 trees, no class weighting, seed 42, one worker, and the fixed 0.50 cutoff. The original model's recorded replay result is reused rather than retraining it. New models are fit sequentially and not saved; the experiment writes results and app assignments to a new directory.

The added apps are mostly benign, so class balance changes along with app coverage. The experiment can show how these particular nested sets perform, but cannot isolate the effects of app count, class mix, family diversity, or flow volume. It uses one seed and unseen family, and the replay was examined in previous experiments. Apps remain disjoint from replay, but the timestamps do not enforce a causal training-before-replay cutoff.

This is **not** a drift-detector experiment. The final stage includes the previously reserved calibration apps in model training; those apps can no longer serve as independent calibration for that model. Create a new disjoint calibration set before running the detector with it.

## Run

Install the core dependencies (`uv sync --frozen`), obtain the sorted Parquet file and the local `results/model_sweep_20261103/` assignments and summary, then choose a new output directory:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 -m experiments.app_coverage_check --output results/app_coverage_repeat
```

The CLI does not enforce an 8 GB budget; monitor memory or use a watchdog. The actual run used a watchdog that stops at 6.5 GiB process RSS or under 1 GiB system memory available. Results are written to Git-ignored `results/`; the earlier baseline and models are not overwritten. Partial results are saved after each completed new stage.

## Results (2026-11-04)

All three configurations were evaluated on the same **982 apps / 917,953 flows**, with Selfmite held out and a fixed 0.50 classification threshold.

| Training apps | Adware training apps | Training flows | Accuracy | Precision | Adware recall | F1 | Selfmite recall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 579 | 32 | 485,936 | 74.80% | 55.28% | 33.90% | 42.03% | 27.40% |
| 700 | 38 | 592,041 | 74.95% | 55.80% | 33.90% | 42.18% | 26.96% |
| 822 | 44 | 700,149 | 75.35% | 56.98% | 34.81% | 43.22% | 26.62% |

The 822-app model improved overall recall and F1 slightly, while Selfmite recall declined slightly. The added 243 apps contained only 12 adware apps; the remaining 231 were benign. This is one fixed, previously examined replay and one unseen family, so it does not establish whether more **diverse adware apps or families** would improve generalization. The added apps also change the training class mix; a controlled learning curve should vary adware app coverage while holding the benign contribution and evaluation apps fixed, then repeat across seeds and held-out families.

The new 700- and 822-app forests took approximately 244 and 307 seconds to fit. The process high-water mark was approximately 2.34 GiB. The original model result was reused; the two new models were not saved. Results and exact app assignments are locally available in the Git-ignored `results/app_coverage_20261104/` directory. All 35 project tests and 20 teammate detector tests passed before the run.

## Controlled adware-app coverage experiment

`experiments/adware_coverage_check.py` compares smaller and larger adware app sets while keeping the benign training apps and sampled benign flows fixed. Every forest trains on 120,000 benign and 40,000 adware flows, sampled uniformly by flow without replacement. The low-coverage set contains roughly half of the available apps from each known adware family; the high-coverage set contains all of them. Each low/high pair uses exactly the same app-disjoint replay set. Two seeds (42 and 7) and two held-out families (Selfmite and Ewind) are used. For Ewind, its training apps are moved to replay and two Selfmite apps move into the training candidate pool; assignment details are saved with the results. The unused low-coverage apps are excluded from that run, not moved to replay.

Models use 100 trees, no class weighting, the specified seed, four workers, and the default 0.5 threshold. The script checks that all selected apps appear in the sample, verifies dataset identity and replay counts, and iterates over Parquet batches. A Linux memory watchdog stops the process if RSS reaches 6.5 GiB or system available memory falls below 1 GiB. The models are trained sequentially and not saved. To repeat with a fresh output directory:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 -m experiments.adware_coverage_check --output results/adware_app_coverage_repeat
```

This controls sampled class counts but does not equalize the number of flows contributed by each app; a few large apps can dominate. Sampled adware rows necessarily change as the app set changes. Replay was examined in previous exploration and is not an independent final test; app-disjoint splitting also does not guarantee training occurs before replay in time. Two families and seeds are insufficient to establish broad generalization, and these results evaluate the classifier, not drift detection.

### Results (2026-11-04)

Each pair shares the same replay apps and 160,000 sampled training flows (120,000 benign and 40,000 adware). Selfmite replay contains 917,953 flows; Ewind replay contains 930,612 (seed 42) or 931,219 (seed 7). Ewind seed-dependent sizes reflect which two Selfmite apps were moved to the training pool. Each pair is app-disjoint.

| Held-out family | Seed | Adware train apps | Accuracy | Precision | Adware recall | F1 | Held-out family recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Selfmite | 42 | 21 | 74.13% | 53.93% | 27.39% | 36.33% | 18.56% |
| Selfmite | 42 | 44 | 74.57% | 54.96% | 31.16% | 39.77% | 23.44% |
| Selfmite | 7 | 21 | 74.57% | 55.50% | 28.38% | 37.56% | 20.45% |
| Selfmite | 7 | 44 | 74.61% | 55.03% | 31.59% | 40.14% | 23.10% |
| Ewind | 42 | 20 | 72.80% | 52.52% | 27.60% | 36.19% | 22.37% |
| Ewind | 42 | 42 | 73.81% | 55.70% | 30.58% | 39.49% | 21.68% |
| Ewind | 7 | 20 | 72.69% | 52.33% | 27.00% | 35.62% | 21.50% |
| Ewind | 7 | 42 | 73.78% | 55.71% | 30.75% | 39.63% | 22.52% |

Higher coverage improved overall F1 in all four pairs, but held-out family recall remained approximately 19–23% and decreased slightly in the Ewind seed-42 pair. This supports testing greater adware-app diversity; it does not establish that more data alone solves unseen-family generalization. These controlled runs use a different training sample from the earlier full-flow runs, so their scores are not a direct model comparison. The forests took 13.5–17.0 seconds to train and 6.3–8.2 seconds of model inference per replay; peak process RSS was 0.925 GiB. Full metrics, confusion matrices, exact app assignments, dataset signature, seeds, counts and timings are in the local Git-ignored `results/adware_app_coverage_20261104/` directory.

## Balanced sampling across apps

The classifier-only experiment `experiments/app_balanced_check.py` holds out Dowgin, Gooligan, and Youmi in turn, each with seeds 42 and 7. For each family and seed, two Random Forest models use identical app-disjoint train/replay assignments and the same 120,000 sampled benign flows and 40,000 adware training flows. Uniform sampling chooses adware flows uniformly; app-balanced sampling aims for equal flow counts per training app, redistributing any unavailable quota to larger apps without replacement. Both use the same 100-tree model configuration, seed, and 0.5 threshold. For each held-out family, its original training apps move to replay, and two Selfmite replay apps join the adware training set. Exact app sets, counts, per-app balanced quotas, and metrics are saved in the output directory.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 -m experiments.app_balanced_check --output results/app_balanced_repeat
```

The source data is read in batches; training samples and each fitted model are held in memory. A Linux watchdog stops at 6.5 GiB process RSS or below 1 GiB system available memory. The output directory must be new; models are not saved. This is an exploratory comparison on previously examined replay apps, not a fresh independent test, and app-disjoint training does not establish a causal time cutoff. Seed-dependent reassignment changes replay across seeds, so comparisons are paired within each seed and family. It assesses classifier performance, not drift-detector calibration.

The first execution encountered unused categorical app IDs when grouping a batch. The sampler was corrected to group only observed app IDs, and a categorical regression test was added. The completed first result was reused in a new output directory after checking matching app assignments:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 -m experiments.app_balanced_check --output results/app_balanced_20261104_retry \
  --resume-from results/app_balanced_20261104
```

A resumed run checks app assignments against the prior checkpoint and validates the current dataset against the original model-sweep signature; it does not independently authenticate the prior checkpoint's source dataset or code. Use only checkpoints created by the same experiment and input data. The recorded peak RSS belongs to the resumed process and excludes the reused run.

### Balanced sampling results (2026-11-04)

| Held-out family | Seed | F1, uniform → balanced | Unseen-family recall, uniform → balanced |
| --- | ---: | ---: | ---: |
| Dowgin | 42 | 39.56% → 39.67% | 20.48% → 22.45% |
| Dowgin | 7 | 39.19% → 39.92% | 20.23% → 23.10% |
| Gooligan | 42 | 39.13% → 38.38% | 37.35% → 34.40% |
| Gooligan | 7 | 38.50% → 39.13% | 35.34% → 37.33% |
| Youmi | 42 | 39.62% → 40.08% | 20.03% → 22.73% |
| Youmi | 7 | 39.36% → 39.88% | 20.24% → 22.40% |

Unseen-family recall improved in five of six paired comparisons, but the effects are modest and one Gooligan pair worsened. Overall accuracy ranged from 72.77% to 74.15%; precision ranged from 54.15% to 55.83%. A held-out family is never represented in training, but training and test assignments vary across families and seeds, so compare the two methods within a pair. The resumed process peaked at 0.900 GiB RSS and trained each forest in approximately 15–19 seconds; the reused first model was run in a separate process, whose peak was not recorded. Full confusion matrices, times, exact assignments, and app quotas are in Git-ignored `results/app_balanced_20261104_retry/`.

### Additional app-count comparisons (2026-11-04)

To extend the earlier coverage test to the three additional families, the high-coverage **uniform** runs above are paired with new low-coverage runs. Low coverage selects approximately half the apps within each known adware family, preserving every known family; each pair has the same benign sample, training-flow counts, model seed and replay apps. The low adware app set is a subset of the high set. To reproduce the low runs in a new directory:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 -m experiments.app_balanced_check --coverage low --method uniform \
  --output results/additional_low_coverage_repeat
```

| Held-out family | Seed | Adware apps, low → high | F1, low → high | Unseen-family recall, low → high |
| --- | ---: | ---: | ---: | ---: |
| Dowgin | 42 | 20 → 42 | 36.04% → 39.56% | 20.99% → 20.48% |
| Dowgin | 7 | 20 → 42 | 35.68% → 39.19% | 21.11% → 20.23% |
| Gooligan | 42 | 20 → 41 | 35.28% → 39.13% | 28.72% → 37.35% |
| Gooligan | 7 | 20 → 41 | 36.35% → 38.50% | 31.47% → 35.34% |
| Youmi | 42 | 20 → 42 | 36.27% → 39.62% | 19.33% → 20.03% |
| Youmi | 7 | 20 → 42 | 37.04% → 39.36% | 17.60% → 20.24% |

More apps improved F1 in all six pairs, but unseen-family recall declined slightly in both Dowgin pairs. The low-coverage process peaked at 0.884 GiB RSS. Results and exact assignments are in Git-ignored `results/additional_low_coverage_20261104/`. These are exploratory, flow-weighted metrics on previously inspected replay, and increasing app diversity also changes which adware flows are sampled. Select and report a fresh untouched app/family test set before final model selection.
