# CSE 542 Group 15 documentation

This is the starting point for contributors working on the local drift-aware malware detection pipeline. The project aims to move to AWS after a local demonstration works.

| Guide | What it covers |
| --- | --- |
| [Getting started](getting-started/local-demo.md) | Install dependencies, run the synthetic demo, and run tests |
| [Architecture](architecture/overview.md) | Pipeline stages, ownership boundaries, and implementation status |
| [Data and partitioning](data/partitioning.md) | Cleaned dataset, chronological split, and evaluation limitations |
| [App groups](data/app-groups.md) | Shared app groups (v1–v3), package identity, and the reserved final test |
| [Random Forest baseline](developer/classifier.md) | Training, model persistence, evaluation and memory |
| [Model comparison](developer/model-comparison.md) | Matched Random Forest and LightGBM evaluation |
| [App coverage experiment](developer/app-coverage.md) | Nested training-app coverage with fixed replay |
| [Classifier search](developer/model-search.md) | Validation-based model and threshold comparison |
| [Drift detector](developer/drift-detection.md) | Calibration, signals, adapter, and integration demo |
| [Mixed-batch replay](developer/mixed-replay.md) | YAML config, false-alarm check, scheduled replay with mixed batches |
| [Placeholder sweep results](experiment-results/placeholder-sweep.md) | Results for different batch sizes, adware share ranges and Selfmite shares |
| [Developer interfaces](developer/interfaces.md) | Batch and component contracts, with an AI handoff |
| [Plans and decisions](plans/next-steps.md) | Integration work and decisions still open |
| [Local pipeline reference](local-pipeline.md) | Existing detailed partitioning instructions and work log |
| [Data cleaning README](../data-cleaning/README.md) | Cleaning process and the original dataset |

The synthetic demo uses mocks. A standalone Random Forest baseline is implemented. A calibrated drift detector adapter and synthetic integration demo are available; a preliminary real-data replay has also been checked, but validated real-data calibration, retraining, strategy comparison, and AWS integration remain to be implemented.

The final-test captures of `splits/app_groups_v3.json` are reserved for the final evaluation, and the pipeline's row readers refuse to read them. Experiments written before 2026-11-20 read v1 replay, which contains those captures; to reproduce their historical results, run them with `CSE542_ALLOW_FINAL_TEST=1`. See [app groups](data/app-groups.md#final-test-guard).
