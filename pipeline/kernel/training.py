"""Offline model artifacts: train a capacity-bounded forest, or adopt an existing artifact unchanged.

Moved from `pipeline/kernel/frozen.py` (M1) without behaviour change, so that changes to the online path no longer
change model keys. An artifact is content-addressed (`<artifacts>/models/<model_key>`) and verified by SHA-256.
Adoption (`model.artifact` + `model.artifact_sha256`) reuses a model trained elsewhere, for example on another
platform: forests are not bitwise reproducible across macOS and Linux, so cross-platform comparisons must share one
artifact instead of refitting.
"""
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import pandas as pd

from pipeline.bench.measure import PhaseMeter
from pipeline.kernel.model import ModelBudgetError, MulticlassForest
from pipeline.provenance import REPO, file_sha256
from pipeline.workload.reader import Workload
from pipeline.workload.spec import sha256_json

MODEL_FILE, MODEL_RECORD = 'model.joblib', 'model.json'
MODEL_CODE = ('pipeline/kernel/model.py', 'pipeline/kernel/training.py', 'pipeline/classifier.py',
              'pipeline/update_strategies.py')
SETTINGS = ('task', 'feature_set', 'train_rows', 'seed', 'n_estimators', 'params')


def model_key(workload, model_cfg):
    """Identity of a trained model: workload content, schema, model settings and the training code."""
    code = {name: file_sha256(REPO / name) for name in MODEL_CODE}
    return sha256_json({'content_id': workload.manifest['content_id'], 'schema_id': workload.schema_id,
                        'model': {k: model_cfg[k] for k in SETTINGS}, 'code': code})


def _check_budget(record, model_cfg):
    budget = model_cfg.get('max_model_bytes')          # the budget is a property of the run, not of the artifact
    if budget is not None and record['memory']['pickle_bytes'] > budget:
        raise ModelBudgetError(f"model is {record['memory']['pickle_bytes']} bytes, budget {budget}")


def load(model_dir, workload):
    """(MulticlassForest, record) after verifying the artifact hash, the workload content and the schema."""
    record = json.loads((Path(model_dir) / MODEL_RECORD).read_text())
    if file_sha256(Path(model_dir) / MODEL_FILE) != record['sha256']:
        raise ValueError('model artifact hash mismatch')
    if record['schema_id'] != workload.schema_id or record['content_id'] != workload.manifest['content_id']:
        raise ValueError('model was trained on a different workload or feature schema')
    return MulticlassForest.load(Path(model_dir) / MODEL_FILE), record


def adopt(workload_path, model_cfg):
    """Use an existing artifact unchanged (no fitting). Verifies hash, workload, schema, settings and budget."""
    w = Workload(workload_path)
    directory = Path(os.path.expanduser(model_cfg['artifact']))
    directory = (REPO / directory if not directory.is_absolute() else directory).resolve()
    record = json.loads((directory / MODEL_RECORD).read_text())
    if record['sha256'] != model_cfg['artifact_sha256'] or file_sha256(directory / MODEL_FILE) != record['sha256']:
        raise ValueError('adopted model artifact does not match model.artifact_sha256')
    if record['schema_id'] != w.schema_id or record['content_id'] != w.manifest['content_id']:
        raise ValueError('adopted model was trained on a different workload or feature schema')
    for key in ('task', 'feature_set'):
        if record['settings'][key] != model_cfg[key]:
            raise ValueError(f'adopted model has {key}={record["settings"][key]!r}, configuration says {model_cfg[key]!r}')
    _check_budget(record, model_cfg)
    return {**record, 'reused': True, 'adopted': True, 'path': str(directory)}


def train(workload_path, model_cfg, artifacts_root):
    """Returns the model record; reuses an existing artifact with the same key."""
    if model_cfg.get('artifact'):
        return adopt(workload_path, model_cfg)
    w = Workload(workload_path)
    key = model_key(w, model_cfg)
    final = Path(artifacts_root) / 'models' / key
    if (final / MODEL_RECORD).exists():
        record = json.loads((final / MODEL_RECORD).read_text())
        if file_sha256(final / MODEL_FILE) != record['sha256']:
            raise ValueError(f'model artifact {final} is corrupt')
        _check_budget(record, model_cfg)
        return {**record, 'reused': True, 'path': str(final)}
    columns = w.feature_columns(model_cfg['feature_set'])
    classes = w.label_space(model_cfg['task'])
    with PhaseMeter('P2_train') as phase:
        t = time.perf_counter()
        _, X, y = w.offline_role('TRAIN', columns, model_cfg['task'], max_rank=model_cfg['train_rows'])
        read_seconds = time.perf_counter() - t
        model = MulticlassForest(classes, random_state=model_cfg['seed'], n_estimators=model_cfg['n_estimators'],
                                 n_jobs=model_cfg.get('n_jobs', 1), **model_cfg['params'])
        model.fit_frame(pd.DataFrame(X, columns=columns), y)
        fit_rows = len(y)
        del X, y
        memory = model.check_budget(model_cfg.get('max_model_bytes'))
    final.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'.{key}.partial-', dir=final.parent))
    model.save(work / MODEL_FILE)
    record = {'record_kind': 'model', 'schema_version': 1, 'model_key': key, 'sha256': file_sha256(work / MODEL_FILE),
              'workload_id': w.workload_id, 'content_id': w.manifest['content_id'], 'schema_id': w.schema_id,
              'settings': model_cfg, 'train_rows': fit_rows, 'trained_classes': list(model.trained_classes),
              'memory': memory, 'read_seconds': read_seconds, 'fit_seconds': model.training_seconds,
              'phase': phase.record}
    (work / MODEL_RECORD).write_text(json.dumps(record, indent=1, allow_nan=False) + '\n')
    os.chmod(work, 0o755)
    if final.exists():                       # another run finished it first: keep theirs, drop ours
        shutil.rmtree(work)
        return train(workload_path, model_cfg, artifacts_root)
    os.rename(work, final)
    return {**record, 'reused': False, 'path': str(final)}
