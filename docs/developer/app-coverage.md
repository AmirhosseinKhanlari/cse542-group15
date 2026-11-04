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
