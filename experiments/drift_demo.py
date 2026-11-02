"""Synthetic, explicitly calibrated drift integration demo; not a real evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from drift_detection.drift_psi import calibrate, fit_reference
from pipeline.classifier import BaselineClassifier
from pipeline.drift_adapter import CalibratedDriftAdapter, measure_window
from pipeline.interfaces import Batch
from pipeline.mocks import MockDecisionEngine
from pipeline.orchestrator import run
from pipeline.replay import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/drift_demo.json'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rng = np.random.default_rng(args.seed)
    train = pd.DataFrame({'signal': rng.normal(size=2000), 'rate': rng.normal(size=2000)})
    labels = pd.Series((train.signal > 0).astype(int))
    model = BaselineClassifier(random_state=args.seed, n_estimators=20).fit_batches(
        [Batch(0, train, labels)], len(train))
    reference = fit_reference(train, list(train.columns))
    # Separate synthetic calibration windows; replay labels do not reach the detector.
    calibration = []
    for _ in range(60):
        window = pd.DataFrame({'signal': rng.normal(size=100), 'rate': rng.normal(size=100)})
        calibration.append(measure_window(reference, window, model.predict(window),
                                          model.predict_adware_probability(window)))
    thresholds = calibrate(reference, calibration)
    detector = CalibratedDriftAdapter(reference, thresholds, model.predict_adware_probability)
    values = np.concatenate([rng.normal(size=300), rng.normal(loc=3, size=300)])
    features = pd.DataFrame({'signal': values, 'rate': rng.normal(size=600)})
    truth = pd.Series((features.signal > 0).astype(int))
    results = run(replay(features, truth, 100), model, detector, MockDecisionEngine())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump({'note': 'Synthetic integration demo; 60 calibration windows are not a validated threshold.',
                   'results': results.to_dict(orient='records'), 'drift': detector.history}, f, indent=2, allow_nan=False)
        f.write('\n')
    print(f'Wrote {len(results)} synthetic batches to {args.output}')


if __name__ == '__main__':
    main()
