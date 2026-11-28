"""Read-only feasibility probe: exact nearest-neighbour distance d1 from the existing M4-Q oracle histograms.

No kNN is run and nothing is written. The M4-Q stage (``experiments.cesnet_tls22_knn_bench stage``) saved, for
2,000 W-2021-41 queries, the NumPy oracle ``hist[q, d]`` = number of rows of the 1M-row W-2021-40 reference at
categorical mismatch distance ``d``. d1 is the first non-empty level (references are complete, so every query has
a neighbour at distance <= its valid-feature count). Labels (APP, CATEGORY) and PPI_LEN are read only to
describe the scores; they are never features.

    python -I experiments/psi-historical-familiarity/scripts/oracle_d1_probe.py [--data ~/data/cesnet-tls22]
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def d1_of(hist):
    return (hist > 0).argmax(axis=1)


def kth_of(hist, k):
    return (np.cumsum(hist, axis=1) >= k).argmax(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(Path.home() / 'data/cesnet-tls22'))
    root = Path(ap.parse_args().data)
    stage = root / 'runs/m2_stage'
    lab_q = np.load(stage / 'labels_queries.i16.npy')              # [APP, CATEGORY]; queries 0..499 = M4-Q "cal"
    ppi_len = np.load(stage / 'ppi_len_queries.u8.npy').astype(int)
    support = np.bincount(np.load(stage / 'labels_reference.i16.npy')[:1_000_000, 0].astype(np.int64),
                          minlength=1024)[lab_q[:, 0].astype(np.int64)]
    for fs in ('A', 'B'):
        d = root / 'm4q/stage_1m' / fs
        cal, ev = np.load(d / '1000000_oracle_cal.npy'), np.load(d / '1000000_oracle_eval.npy')
        assert (cal.sum(1) == 1_000_000).all() and (ev.sum(1) == 1_000_000).all()
        hist = np.concatenate([cal, ev])
        d1 = d1_of(hist)
        print(f'FS-{fs}: {hist.shape[1] - 1} features, 2,000 W-41 queries vs 1M W-40 reference rows')
        for name, h in (('first 500', cal), ('last 1500', ev)):
            x = d1_of(h)
            print(f'  {name}: P(d1=0) {np.mean(x == 0):.3f}  mean {x.mean():.2f}  p50/p90/p99 '
                  f'{np.percentile(x, [50, 90, 99]).tolist()}  max {x.max()}  mean d10 {kth_of(h, 10).mean():.2f}')
        tau95 = np.quantile(d1_of(cal), 0.95, method='higher')
        print(f'  tau = q.95(first 500) = {tau95}; last 1500 above tau: {np.mean(d1_of(ev) > tau95):.3f}')
        print(f'  queries whose APP is absent from the reference: {(support == 0).sum()}')
        print(f'  Spearman(d1, log1p APP reference rows) = {spearmanr(d1, np.log1p(support)).statistic:.3f}')
        print(f'  Spearman(d1, PPI_LEN) = {spearmanr(d1, ppi_len).statistic:.3f}')
        for lo, hi in ((3, 6), (6, 10), (10, 20), (20, 30), (30, 31)):
            s = (ppi_len >= lo) & (ppi_len < hi)
            print(f'    PPI_LEN [{lo},{hi}): n {s.sum():4d}  mean d1 {d1[s].mean():5.2f}  P(d1=0) {np.mean(d1[s] == 0):.3f}')


if __name__ == '__main__':
    main()
