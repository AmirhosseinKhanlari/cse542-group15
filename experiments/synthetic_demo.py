"""Run with: python3 -m experiments.synthetic_demo"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from pipeline.mocks import MockClassifier, MockDecisionEngine, MockDriftDetector
from pipeline.orchestrator import run
from pipeline.replay import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/synthetic_demo.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    # The latter half simulates a distribution shift; these are not real family labels.
    signal = np.concatenate([rng.uniform(0, 0.6, 50), rng.uniform(0.4, 1, 50)])
    features = pd.DataFrame({"signal": signal})
    labels = pd.Series((signal >= 0.6).astype(int))
    results = run(replay(features, labels, 10), MockClassifier(), MockDriftDetector(5), MockDecisionEngine())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"Wrote {len(results)} batches to {args.output}")


if __name__ == "__main__":
    main()
