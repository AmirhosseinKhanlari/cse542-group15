# CSE 542 Group 15: validation-gated, drift-aware Android adware detection

We are building a drift-aware Android adware detection system that can be deployed in the cloud. It classifies network flows from Android apps, monitors the traffic for drift, and retrains when needed. It should replace its model **only when a retrained candidate is validated as better** on independent labeled data.

## Why validation-gated retraining?

Our experiments on CICAndMal2017 traffic show that retraining after drift does not automatically help. For an adware family unseen in training (Selfmite), frozen, scheduled-retraining and alarm-triggered-retraining models reached nearly the same recall. So the system should:

- check that a candidate model actually improves malware recall;
- keep benign false positives limited and avoid harmful updates;
- keep the current model otherwise, which also limits retraining cost.

```text
Network traffic -> batch processing -> ML classification -> drift detection
                -> candidate retraining -> model validation -> accept / reject update
```

An offline validation gate exists but is **experimental and opt-in**, and selective deployment in the live pipeline is not implemented. See the [project goal and roadmap](docs/project-roadmap.md). **Current status and next steps:** [docs/plans/next-steps.md](docs/plans/next-steps.md).

## Status

| Status | What |
| --- | --- |
| **Implemented** (local, dataset v1) | Data cleaning and global sort; app-disjoint groups with a reserved, guarded final test; batch replay; Random Forest classifier; the teammate's drift detector integrated through a calibrated adapter; offline retraining experiments (keep, incremental, full retrain, threshold only; scheduled vs alarm-triggered) with caching and reproducible run snapshots; E2 Stage 0, Part A and Part C; HMM feasibility check (stopped: no order advantage) |
| **In progress** | Dataset v2: cleaning code merged as opt-in, full artifact not yet validated; AWS integration (owned by a teammate, separate branch) |
| **Experimental, opt-in** | Candidate validation gate with an evidence-first precheck ([guide](docs/developer/validation-gate.md)). The precheck cut candidate fits from 6 to 2 and wall time by 56.8% on one v1 replay, with identical decisions: a compute saving, not a detection improvement |
| **Planned** | Dataset v2 verification; growing-data retraining experiment; E1 aggregation validation; final systems evaluation with AWS ([priorities](docs/plans/next-steps.md#recommended-next-steps)) |

## Quick start

From the repository root:

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests
python3 drift_detection/test_drift_psi.py
python3 -m experiments.drift_demo --output /tmp/cse542-drift-demo.json   # synthetic end-to-end demo
```

**Real-data experiments** need the cleaned, globally sorted dataset and the saved frozen forest. Both are ignored by Git; obtain them from a teammate or regenerate them as described in [data cleaning](data-cleaning/README.md) and [partitioning](docs/data/partitioning.md). [Scripts](scripts/index.md) has one-line commands for the main experiments.

## Reproducibility

- **Environments.** macOS ARM64 is the primary development environment; earlier experiments ran on Linux x86_64.
- **Fits differ across architectures.** Random Forest refits can differ between architectures even with pinned libraries, so compare models within one controlled environment.
- **Snapshots.** Every experiment run records seeds, library versions, dataset and split hashes, and the Git commit.
- **Final test.** The final-test captures are reserved, and the pipeline refuses to read them.

See [reproducibility across machines](docs/developer/caching.md#reproducibility-across-machines-2026-11-21).

## Documentation

Start at the [documentation index](docs/index.md). The [architecture overview](docs/architecture/overview.md) shows component status.
