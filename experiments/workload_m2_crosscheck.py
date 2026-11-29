"""Real-data differential check of a CESNET workload against the existing M2 artifacts (read-only).

Checks, on the real XS file:
1. TRAIN rows (hash ranks) equal the M2 reference sample restricted to the TRAIN days, in rank order, with identical
   IDs, row positions, labels and raw projected values (same keyed hash, `row_keys`, `project`).
2. The first 2,000 STREAM ranks of a natural workload equal the 2,000 M2 queries (same values and labels).
3. Binning those rows with the M2 edges reproduces the M2 staged int8 matrices `B_reference` / `B_queries`.
4. Optional: the generator's application folds equal the familiarity pilot's rule applied to the M2 sample
   (`--familiarity-data PATH` to the branch's `fam/data.py`, extracted with `git show`).

    python -m experiments.workload_m2_crosscheck WORKLOAD --m2-root ~/data/cesnet-tls22/runs --out REPORT.json
"""
import argparse
import importlib.util
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from drift_detection.drift_psi import bin_indices
from experiments import cesnet_tls22_prepare as prep
from pipeline.workload import folds
from pipeline.workload.reader import Workload


def _m2_rows(sample_dir, role, keep, columns, limit):
    """The first `limit` M2 sample rows (by rank) of one role passing `keep`, with raw features. Labels are read
    first (small columns), then only the wanted ranks' features, in bounded batches."""
    labels = pq.read_table(sample_dir / f'{role}_labels.parquet').to_pandas().sort_values('rank', kind='stable')
    labels = labels[keep(labels).to_numpy()].iloc[:limit].reset_index(drop=True)
    wanted = labels['rank'].to_numpy()
    parts = []
    for fb in pq.ParquetFile(sample_dir / f'{role}_features.parquet').iter_batches(batch_size=65536,
                                                                                   columns=['rank'] + columns):
        rank = fb.column('rank').to_numpy()
        sel = np.isin(rank, wanted)
        if sel.any():
            parts.append(fb.to_pandas()[sel])
    feats = pd.concat(parts).sort_values('rank', kind='stable').reset_index(drop=True)
    return labels, feats


def _workload_role(w, role):
    parts_l, parts_f = [], []
    for day in w.days(role):
        parts_l.append(pq.read_table(w.path / 'labels' / role / f'{day}.parquet').to_pandas())
        parts_f.append(pq.read_table(w.path / 'features' / role / f'{day}.parquet').to_pandas())
    lab, feat = pd.concat(parts_l, ignore_index=True), pd.concat(parts_f, ignore_index=True)
    order = np.argsort(lab['rank'].to_numpy(), kind='stable')
    return lab.iloc[order].reset_index(drop=True), feat.iloc[order].reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('workload'), p.add_argument('--m2-root', required=True), p.add_argument('--out', required=True)
    p.add_argument('--familiarity-data')
    a = p.parse_args()
    w = Workload(a.workload)
    root = Path(a.m2_root).expanduser()
    sample, stage_dir = root / 'm2_sample', root / 'm2_stage'
    stage = json.loads((stage_dir / 'stage.json').read_text())
    edges_dir = root / Path(stage['edges']).name               # the edges the staged matrices were binned with
    m2_ref = json.loads((edges_dir / 'edges.json').read_text())['reference']
    names = [n for n, *_ in prep.feature_columns()]
    names_b = [n for n in prep.FEATURE_SETS['B'] if n in m2_ref]
    report = {'workload_id': w.workload_id, 'content_id': w.manifest['content_id'], 'checks': {}}
    # 1 + 3: TRAIN versus the M2 reference sample restricted to the TRAIN days.
    lab, feat = _workload_role(w, 'TRAIN')
    days = set(w.days('TRAIN'))
    holdout = w.manifest['scenario'].get('holdout_apps', [])          # S1: TRAIN excludes the held-out apps
    m2l, m2f = _m2_rows(sample, 'reference', lambda l: l['day'].isin(days) & ~l['APP'].isin(holdout), names, len(lab))
    report['train_rows'] = len(lab)
    report['m2_rank_of_last_train_row'] = int(m2l['rank'].iloc[-1])
    report['checks']['train_ids_positions_labels_equal_m2'] = bool(
        (lab['row_uid'].to_numpy() == m2l['ID'].to_numpy()).all()
        and (lab['source_position'].to_numpy() == m2l['row'].to_numpy()).all()
        and all((lab[t].to_numpy() == m2l[t].to_numpy()).all() for t in ('APP', 'CATEGORY')))
    report['checks']['train_raw_values_equal_m2'] = all(
        np.array_equal(feat[n].to_numpy(), m2f[n].to_numpy()) for n in names)
    staged = np.load(stage_dir / stage['files']['B_reference'], mmap_mode='r')
    in_staged = m2l['rank'].to_numpy() < staged.shape[0]
    bins = bin_indices({n: m2_ref[n] for n in names_b}, feat.loc[in_staged, names_b].reset_index(drop=True))
    report['checks']['train_bins_with_m2_edges_equal_staged'] = bool(
        np.array_equal(bins.astype(np.int8), np.asarray(staged[m2l['rank'].to_numpy()[in_staged]])))
    report['train_rows_compared_with_staged_bins'] = int(in_staged.sum())
    # 2 + 3: STREAM ranks 0..1999 versus the M2 queries (natural workloads with the full W-41 population only).
    if w.manifest['scenario']['kind'] == 'natural' and w.days('STREAM') == list(prep.TEST_DAYS):
        lab, feat = _workload_role(w, 'STREAM')
        m2l, m2f = _m2_rows(sample, 'queries', lambda l: l['rank'] >= 0, names, 10**9)
        n = len(m2l)
        report['checks']['stream_first_ranks_equal_m2_queries'] = bool(
            (lab['row_uid'].to_numpy()[:n] == m2l['ID'].to_numpy()).all()
            and all(np.array_equal(feat[c].to_numpy()[:n], m2f[c].to_numpy()) for c in names))
        qbins = bin_indices({c: m2_ref[c] for c in names_b}, feat.loc[:n - 1, names_b].reset_index(drop=True))
        report['checks']['stream_bins_with_m2_edges_equal_staged_queries'] = bool(
            np.array_equal(qbins.astype(np.int8), np.load(stage_dir / stage['files']['B_queries'])))
    # 4: folds versus the familiarity rule applied to its own input (the M2 sample labels).
    if a.familiarity_data:
        spec = importlib.util.spec_from_file_location('fam_data', a.familiarity_data)
        fam = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fam)
        labels = pq.read_table(sample / 'reference_labels.parquet', columns=['APP', 'CATEGORY'])
        theirs, _ = fam.holdout_folds(labels['APP'].to_numpy(), labels['CATEGORY'].to_numpy())
        scen = w.manifest['scenario']
        if scen['kind'] == 'app_holdout':
            mine = sorted(a_ for a_, f in theirs.items() if f == scen['fold'])
            report['checks']['holdout_apps_equal_familiarity_fold'] = mine == scen['holdout_apps']
            report['familiarity_fold_sizes'] = [sum(1 for f in theirs.values() if f == k) for k in range(5)]
            report['checks']['ported_function_source_identical'] = (
                inspect.getsource(fam.holdout_folds) == inspect.getsource(folds.holdout_folds))
    report['all_passed'] = all(report['checks'].values())
    Path(a.out).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))
    return 0 if report['all_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
