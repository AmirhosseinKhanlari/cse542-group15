# App coverage experiment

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

Install `requirements.txt`, obtain the sorted Parquet file and the local `results/model_sweep_20261103/` assignments and summary, then choose a new output directory:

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
