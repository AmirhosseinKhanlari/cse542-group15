"""Offline statistical check of the proposed multi-class gate (no STREAM data, no M4/M5 outcomes).

A candidate that differs from the deployed model only by its random seed (same TRAIN rows, same hyperparameters) is
no better in expectation. On HOLD-sel (the in-week model-selection split, labelled offline), draw validation samples
of n flows many times and apply `pipeline.kernel.gate.evaluate` with the proposed criteria. Reports, per n:
- the false-acceptance rate (accepting an equally good candidate), and the share of each decision;
- the spread (sd, 5th / 95th percentiles) of the observed macro-F1 gain, i.e. the noise floor the 0.01 margin and
  the bootstrap confirmation must exceed.
Clusters: HOLD-sel has no replay batches, so consecutive groups of `cluster_size` flows (the expected number of
validation labels per batch: 5% x 30% x batch flows) stand in for origin batches.

    python -m experiments.gate_null_probe --workload W --model M --out X.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.kernel import gate, training
from pipeline.kernel.model import MulticlassForest
from pipeline.workload.reader import Workload

PROPOSED = {'min_validation_flows': 200, 'min_clusters': 10, 'min_macro_f1_gain': 0.01, 'max_class_recall_loss': 0.05,
            'min_class_support': 30, 'confidence': 0.9, 'n_boot': 1000, 'seed': 0, 'cluster': 'origin_batch'}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workload', required=True), p.add_argument('--model', required=True)
    p.add_argument('--sizes', default='200,500,1000,2000'), p.add_argument('--draws', type=int, default=200)
    p.add_argument('--cluster-size', type=int, default=8), p.add_argument('--candidate-seeds', default='1,2,3')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    w = Workload(a.workload, verify=False)
    deployed, record = training.load(a.model, w)
    s = record['settings']
    names = w.feature_columns(s['feature_set'])
    _, X, y = w.offline_role('TRAIN', names, s['task'], max_rank=s['train_rows'])
    _, Xh, yh = w.offline_role('HOLD', names, s['task'], where=('is_null', False))
    frame_h = pd.DataFrame(Xh, columns=names)
    pred_d, _ = deployed.predict_global(frame_h)
    criteria = gate.MulticlassGateCriteria(**PROPOSED)
    rng = np.random.default_rng(20261129)
    report = {'workload': w.workload_id, 'model_sha256': record['sha256'], 'hold_sel_rows': int(len(yh)),
              'criteria': PROPOSED, 'cluster_size': a.cluster_size, 'draws_per_size': a.draws, 'candidates': []}
    for seed in map(int, a.candidate_seeds.split(',')):
        cand = MulticlassForest(w.label_space(s['task']), random_state=s['seed'] + seed, n_estimators=s['n_estimators'],
                                n_jobs=1, **s['params'])
        cand.fit_frame(pd.DataFrame(X, columns=names), y)
        pred_c, _ = cand.predict_global(frame_h)
        full = gate.evaluate(pred_c, pred_d, yh, np.arange(len(yh)) // a.cluster_size,
                             gate.MulticlassGateCriteria(**{**PROPOSED, 'confidence': None}))
        entry = {'candidate_seed': s['seed'] + seed, 'full_hold_sel_macro_f1_gain': full.get('macro_f1_gain'),
                 'agreement_with_deployed': float((pred_c == pred_d).mean()), 'by_size': {}}
        for n in map(int, a.sizes.split(',')):
            if n > len(yh):
                continue
            gains, decisions, accepted = [], Counter(), 0
            for _ in range(a.draws):
                start = int(rng.integers(0, len(yh) - n + 1))         # contiguous, like a validation history
                rows = np.arange(start, start + n)
                out = gate.evaluate(pred_c[rows], pred_d[rows], yh[rows], rows // a.cluster_size, criteria)
                decisions[out['reason']] += 1
                accepted += bool(out['accepted'])
                if 'macro_f1_gain' in out:
                    gains.append(out['macro_f1_gain'])
            g = np.asarray(gains)
            entry['by_size'][n] = {'false_acceptance_rate': accepted / a.draws, 'decisions': dict(decisions),
                'gain_sd': float(g.std()) if len(g) else None,
                'gain_p05_p95': [float(np.percentile(g, 5)), float(np.percentile(g, 95))] if len(g) else None}
        report['candidates'].append(entry)
        print(json.dumps(entry))
    Path(a.out).write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
