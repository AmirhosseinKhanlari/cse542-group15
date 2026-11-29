"""Measured phase entry points. Each phase runs in its own process (local subprocess or container), so its memory
high-water mark belongs to that phase only. The runner passes a JSON cell description and collects one JSON
result per phase:

    python -m pipeline.bench phase {workload|train|online|evaluate} --cell CELL.json --out RESULT.json
"""
import json
import traceback
from pathlib import Path

from pipeline.bench.measure import host_info, software_info


def _workload(cell):
    from pipeline.workload import generate, manifest as mf, spec as spec_mod
    from pipeline.workload.source import open_source
    target = Path(cell['paths']['workload'])
    if (target / mf.MANIFEST).exists():
        manifest = mf.verify(target)
        build = json.loads((target / mf.BUILD_RECORD).read_text()) if (target / mf.BUILD_RECORD).exists() else None
        return {'reused': True, 'workload_id': manifest['workload_id'], 'content_id': manifest['content_id'],
                'build_record': build}
    spec = spec_mod.load(cell['paths'].get('spec') or cell['workload']['spec'])
    with open_source(cell['paths'].get('source') or cell['workload']['source'], spec['dataset'].get('source_sha256')) as source:
        manifest = generate.build(spec, source, target)
    build = json.loads((target / mf.BUILD_RECORD).read_text())
    if manifest['workload_id'] != cell['paths']['workload_id']:
        raise RuntimeError('built workload_id differs from the planned id')
    return {'reused': False, 'workload_id': manifest['workload_id'], 'content_id': manifest['content_id'],
            'build_record': build}


def _train(cell):
    from pipeline.kernel import frozen
    return frozen.train(cell['paths']['workload'], cell['model'], cell['paths']['artifacts'])


def _calibrate(cell):
    from pipeline.kernel import monitor, training
    from pipeline.workload.reader import Workload
    w = Workload(cell['paths']['workload'])
    forest, record = training.load(cell['paths']['model'], w)
    return monitor.calibrate(w, forest, record, cell['drift'], cell['paths']['artifacts'])


def _prepare(cell):
    from pipeline.kernel import aggregation, training
    from pipeline.workload.reader import Workload
    w = Workload(cell['paths']['workload'])
    _, record = training.load(cell['paths']['model'], w)
    return aggregation.prepare(w, w.feature_columns(record['settings']['feature_set']), cell['paths']['monitor'],
                               cell['psi_aggregation'], cell['paths']['artifacts'])


def _online(cell):
    from pipeline.kernel import frozen
    return frozen.online(cell['paths']['workload'], cell['paths']['model'], Path(cell['paths']['work']), cell['run'],
                         source=cell['paths'].get('source'), components=cell['components'], labels_cfg=cell['labels'],
                         monitor_dir=cell['paths'].get('monitor'), drift_cfg=cell['drift'],
                         retraining_cfg=cell.get('retraining'), validation_cfg=cell.get('validation'),
                         runtime=cell.get('runtime'), aggregation_cfg=cell.get('psi_aggregation'),
                         prepared_dir=cell['paths'].get('prepared'), retrieval_cfg=cell.get('retrieval'))


def _evaluate(cell):
    from pipeline.kernel import frozen
    return frozen.evaluate(cell['paths']['workload'], Path(cell['paths']['work']), cell['paths']['model'],
                           drift=cell['components']['drift']['enabled'],
                           adaptive=cell['components']['retraining']['enabled'])


PHASES = {'workload': _workload, 'train': _train, 'calibrate': _calibrate, 'prepare': _prepare, 'online': _online,
          'evaluate': _evaluate}


def remap(obj, pairs):
    """Replace path prefixes in every string of a JSON-like object (container path translation)."""
    if isinstance(obj, str):
        scheme, sep, rest = obj.partition(':')                 # 'h5:/path' source strings keep their scheme
        if sep and scheme.isalnum() and rest.startswith('/'):
            return scheme + ':' + remap(rest, pairs)
        for src, dst in sorted(pairs, key=lambda pair: -len(pair[0])):     # longest prefix first
            if obj == src or obj.startswith(src.rstrip('/') + '/'):
                return dst + obj[len(src):]
        return obj
    if isinstance(obj, dict):
        return {k: remap(v, pairs) for k, v in obj.items()}
    if isinstance(obj, list):
        return [remap(v, pairs) for v in obj]
    return obj


def main(name, cell_path, out_path):
    cell = json.loads(Path(cell_path).read_text())
    pairs = [tuple(p) for p in cell.get('path_map', [])]          # [(host prefix, container prefix)]
    cell = remap(cell, pairs)
    result = {'phase': name, 'host': host_info(), 'software': software_info()}
    try:
        result.update(ok=True, result=remap(PHASES[name](cell), [(b, a) for a, b in pairs]))
        code = 0
    except Exception as exc:                      # recorded and reported; the runner marks the cell failed
        result.update(ok=False, error=repr(exc), traceback=traceback.format_exc(),
                      refused=type(exc).__name__ == 'ModelBudgetError')
        code = 3 if result['refused'] else 2
    Path(out_path).write_text(json.dumps(result, indent=1, allow_nan=False, default=str) + '\n')
    return code
