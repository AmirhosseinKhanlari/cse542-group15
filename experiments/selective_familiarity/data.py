"""Dataset loading and caching for the selective-familiarity study.

The final Rk cells contain STREAM predictions, max probabilities, row ids and recorded ``d_1``.  The labels and
application ids are rebuilt from the pinned workload, and the CAL familiarity scores and CAL model outputs are the
only new arrays.  Everything is cached under a caller-supplied root so an interrupted analysis can resume without
re-running retrieval or the forest fit.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.selective_familiarity import retrieval as retrieval_lib
from pipeline.kernel import training
from pipeline.workload.reader import StreamReader, Workload

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO / 'configs' / 'research' / 'selective_familiarity.json'
DAY_DTYPE = 'U10'


@dataclass
class Dataset:
    name: str
    cfg: dict
    workload: Workload
    columns: list[str]
    predictions: np.ndarray
    max_probability: np.ndarray
    row_uid: np.ndarray
    d1: np.ndarray
    y: np.ndarray
    eligible: np.ndarray
    day: np.ndarray
    app: np.ndarray
    cal_uid: np.ndarray
    cal_y: np.ndarray
    cal_app: np.ndarray
    cal_day: np.ndarray
    cal_d1: np.ndarray
    cal_pred: np.ndarray
    cal_maxprob: np.ndarray
    root: Path
    meta: dict

    @property
    def error(self) -> np.ndarray:
        return self.predictions != self.y

    @property
    def uncertainty(self) -> np.ndarray:
        return 1.0 - self.max_probability

    @property
    def cal_error(self) -> np.ndarray:
        return self.cal_pred != self.cal_y

    @property
    def cal_uncertainty(self) -> np.ndarray:
        return 1.0 - self.cal_maxprob

    @cached_property
    def batch(self) -> np.ndarray:
        """Replay batch id of every STREAM row, in stream order."""
        return np.repeat(np.arange(len(self.workload.schedule)), self.workload.schedule[:, 3])

    def masks(self) -> dict[str, np.ndarray]:
        """Evaluation masks; every mask is evaluation-only and excludes label-eligible rows."""
        out = {'all_eval': self.eligible}
        scenario = self.cfg.get('scenario', '')
        if scenario == 'S1' and self.cfg.get('onset_day'):
            onset = np.asarray(self.day >= self.cfg['onset_day'])
            out['pre_onset'] = self.eligible & ~onset
            out['post_onset_all_apps'] = self.eligible & onset
            holdout = np.asarray(self.workload.manifest['scenario'].get('holdout_apps', []), dtype=np.int64)
            if len(holdout):
                holdout_mask = np.isin(self.app, holdout)
                out['post_onset_holdout'] = out['post_onset_all_apps'] & holdout_mask
                out['pre_onset_holdout'] = out['pre_onset'] & holdout_mask
            else:
                out['post_onset_holdout'] = out['post_onset_all_apps']
                out['pre_onset_holdout'] = out['pre_onset']
        else:
            out['all_days'] = self.eligible
        return out


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    return json.loads(Path(path).read_text())


def _day_array(values) -> np.ndarray:
    return np.asarray(values, dtype=DAY_DTYPE)


def _read_role_labels(workload: Workload, role: str, task: str, *, eligible: bool = False) -> dict[str, np.ndarray]:
    fields = ['row_uid', task, 'APP'] + (['eligible'] if eligible else [])
    parts = {k: [] for k in fields}
    for day in workload.days(role):
        table = pq.read_table(workload.path / 'labels' / role / f'{day}.parquet', columns=fields)
        for k in fields:
            parts[k].append(table[k].to_numpy())
    return {k: np.concatenate(v) for k, v in parts.items()}


def _stream_days(workload: Workload) -> np.ndarray:
    days = workload.days('STREAM')
    return _day_array(np.repeat(np.asarray(days, dtype=object)[workload.schedule[:, 1]], workload.schedule[:, 3]))


def _model_config(cfg: dict) -> dict:
    model = dict(cfg['model'])
    return {
        'task': model['task'],
        'feature_set': model['feature_set'],
        'train_rows': model.get('train_rows'),
        'seed': model['seed'],
        'n_estimators': model['n_estimators'],
        'n_jobs': model.get('n_jobs', 1),
        'params': {'max_leaf_nodes': model['max_leaf_nodes']},
        'max_model_bytes': model.get('max_model_bytes', 67108864),
    }


def _dataset_from_arrays(name: str, cfg: dict, workload: Workload, columns: list[str], cell: dict,
                         arrays: dict, root: Path, meta: dict) -> Dataset:
    return Dataset(
        name=name, cfg=cfg, workload=workload, columns=columns,
        predictions=cell['predictions'], max_probability=cell['max_probability'], row_uid=cell['row_uid'],
        d1=cell['familiarity_d1'], y=arrays['y'], eligible=arrays['eligible'], day=arrays['day'],
        app=arrays['app'], cal_uid=arrays['cal_uid'], cal_y=arrays['cal_y'], cal_app=arrays['cal_app'],
        cal_day=arrays['cal_day'], cal_d1=arrays['cal_d1'], cal_pred=arrays['cal_pred'],
        cal_maxprob=arrays['cal_maxprob'], root=Path(root), meta=meta,
    )


def prepare(name: str, cfg: dict, root: str | Path, *, threads: int = 2, train_model: bool = True,
            force: bool = False) -> Dataset:
    """Load or build one dataset cache.  Returns arrays and metadata; no evaluation metric is computed here."""
    root = Path(root)
    cache_dir = root / 'cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f'{name}.npz'
    meta_path = cache_dir / f'{name}.json'
    workload_path = root / cfg['workload_dir']
    workload = Workload(workload_path)
    if workload.workload_id != cfg['workload_id']:
        raise ValueError(f'{name}: workload id {workload.workload_id} != expected {cfg["workload_id"]}')
    columns = workload.feature_columns(cfg['model']['feature_set'])
    cell_dir = root / 'artifacts' / cfg['artifact_dir']
    cell = {k: np.load(cell_dir / f'{k}.npy') for k in
            ('predictions', 'max_probability', 'row_uid', 'familiarity_d1')}
    labels = _read_role_labels(workload, 'STREAM', cfg['model']['task'], eligible=True)
    if not (len(cell['predictions']) == len(labels['row_uid']) == len(cell['familiarity_d1'])):
        raise ValueError(f'{name}: cell and STREAM label lengths differ')
    if not np.array_equal(cell['row_uid'], labels['row_uid']):
        raise ValueError(f'{name}: cell row_uid does not match the workload STREAM order')

    if cache.exists() and meta_path.exists() and not force:
        with np.load(cache, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        meta = json.loads(meta_path.read_text())
        return _dataset_from_arrays(name, cfg, workload, columns, cell, arrays, root, meta)

    if not train_model:
        raise FileNotFoundError(f'{name}: cached CAL data missing; refusing to recompute retrieval or refit the RF')

    # CAL rows, in day/row-group order, with labels and application ids aligned to the feature read.
    cal_uid, cal_X, cal_y = workload.offline_role('CAL', columns, cfg['model']['task'])
    cal_labels = _read_role_labels(workload, 'CAL', cfg['model']['task'])
    if not np.array_equal(cal_labels['row_uid'], cal_uid):
        raise ValueError(f'{name}: CAL labels do not match the feature order')
    cal_app = cal_labels['APP']
    cal_day_parts = []
    for day in workload.days('CAL'):
        n = pq.ParquetFile(workload.path / 'labels' / 'CAL' / f'{day}.parquet').metadata.num_rows
        cal_day_parts.append(np.full(n, day, dtype=DAY_DTYPE))
    cal_day = np.concatenate(cal_day_parts)
    if not (len(cal_day) == len(cal_y) == len(cal_app) == len(cal_uid)):
        raise ValueError(f'{name}: CAL arrays are not aligned')

    ref_rows = int(cfg['reference_rows'])
    reference = retrieval_lib.reference_matrix(workload, columns, ref_rows)
    counts = retrieval_lib.bin_counts_for(workload, columns)
    cal_bins = retrieval_lib.bin_matrix(workload, columns, cal_X)
    cal_d1 = retrieval_lib.faiss_d1(reference, counts, cal_bins, threads=threads)
    del cal_bins, reference

    if train_model:
        model_cfg = _model_config(cfg)
        model_record = training.train(workload.path, model_cfg, root / 'models')
        model, _ = training.load(model_record['path'], workload)
        cal_pred, cal_maxprob = model.predict_global(pd.DataFrame(cal_X, columns=columns),
                                                     n_jobs=model_cfg.get('n_jobs', 1))
        del model
    else:
        model_record = None
        cal_pred = np.full(len(cal_y), -1, dtype=np.int16)
        cal_maxprob = np.full(len(cal_y), np.nan, dtype=np.float64)
    del cal_X

    arrays = dict(
        cal_uid=cal_uid.astype(np.uint32), cal_y=cal_y.astype(np.int16), cal_app=cal_app.astype(np.int64),
        cal_day=_day_array(cal_day), cal_d1=cal_d1.astype(np.int16), cal_pred=cal_pred.astype(np.int16),
        cal_maxprob=cal_maxprob.astype(np.float64), y=labels[cfg['model']['task']].astype(np.int16),
        app=labels['APP'].astype(np.int64), eligible=labels['eligible'].astype(bool), day=_stream_days(workload),
    )
    np.savez(cache, **arrays)
    meta = {
        'name': name,
        'workload_id': workload.workload_id,
        'cell_id': cfg['cell_id'],
        'reference_rows': ref_rows,
        'n_stream': int(len(cell['predictions'])),
        'n_eval': int(labels['eligible'].sum()),
        'n_cal': int(len(cal_y)),
        'cal_d1_valid': int((cal_d1 >= 0).sum()),
        'model_record': model_record,
        'columns': len(columns),
        'threads': threads,
        'base_accuracy_eval': float((cell['predictions'][labels['eligible']] ==
                                     labels[cfg['model']['task']][labels['eligible']]).mean()),
    }
    meta_path.write_text(json.dumps(meta, indent=1) + '\n')
    return _dataset_from_arrays(name, cfg, workload, columns, cell, arrays, root, meta)


def local_stream_predictions(ds: Dataset, *, n_jobs: int = 4, force: bool = False) -> dict[str, np.ndarray]:
    """Refit-equivalent STREAM predictions, cached for reconciliation and sensitivity analyses.

    The final cells' predictions come from a Linux model artifact that is not redistributed; the local model has the
    same settings and workload content but is not bitwise identical across platforms.  This function evaluates the
    local artifact on STREAM so that the agreement with the recorded predictions can be quantified and the analysis
    can be repeated with a self-consistent local model.
    """
    path = ds.root / 'cache' / f'local_stream_{ds.name}.npz'
    if path.exists() and not force:
        with np.load(path) as z:
            return {'predictions': z['predictions'], 'max_probability': z['max_probability']}
    record = ds.meta.get('model_record')
    if not record or not record.get('path'):
        raise ValueError(f'{ds.name}: no local model artifact; rebuild the cache with train_model=True')
    model, _ = training.load(record['path'], ds.workload)
    preds, probs = [], []
    for batch in StreamReader(ds.workload, ds.columns):
        p, mp = model.predict_global(pd.DataFrame(batch.X, columns=ds.columns), n_jobs=n_jobs)
        preds.append(p.astype(np.int16))
        probs.append(mp.astype(np.float32))
    out = {'predictions': np.concatenate(preds), 'max_probability': np.concatenate(probs)}
    np.savez(path, **out)
    return out
