"""Repartition the already-verified development-only bounded-replay shards; never scan raw flows."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.bounded_replay import PLAN_HASH
from pipeline.app_groups import AppGroups
from pipeline.parallel_replay import row_digest, sha
from pipeline.partitioning import FEATURE_COLUMNS
from pipeline.reserve import check_not_reserved


def prepare(source, out):
    start = time.perf_counter()
    if os.environ.get('CSE542_ALLOW_FINAL_TEST'):
        raise ValueError('reserve override is not allowed')
    source, out = Path(source), Path(out)
    manifest = json.loads((source / 'manifest.json').read_text())
    groups = AppGroups.load('splits/app_groups_v3.json')
    if manifest['plan'] != PLAN_HASH or manifest['data'] != groups.dataset_sha256 or manifest['features'] != list(FEATURE_COLUMNS):
        raise ValueError('input provenance mismatch')
    out.mkdir(parents=True, exist_ok=False)
    batches = []
    for batch in range(manifest['batches']):
        path = source / f'{batch}.parquet'
        if sha(path) != manifest['shards'][batch]:
            raise ValueError('input shard digest mismatch')
        data = pq.ParquetFile(path).read(use_threads=False)
        caps = data['cap'].to_pylist()
        check_not_reserved(caps)
        if not set(caps) <= groups.replay or data.num_rows != 1000:
            raise ValueError('not an original development replay shard')
        parts = []
        worker_path = out / f'{batch}.parquet'
        pq.write_table(data.select(['id', 'x']), worker_path, row_group_size=125)
        for part in range(8):
            ids = data['id'].slice(part * 125, 125).to_numpy()
            parts.append({'part': part, 'offset': part * 125, 'rows': len(ids), 'row_hash': row_digest(ids)})
        sidecar = out / f'{batch}.labels.parquet'
        pq.write_table(data.select(['id', 'cap', 'rank', 'phase', 'y']), sidecar)
        batches.append({'batch_id': batch, 'worker_file': worker_path.name, 'worker_sha256': sha(worker_path),
                        'sidecar_file': sidecar.name, 'sidecar_sha256': sha(sidecar), 'parts': parts})
    metadata = {'source_manifest_sha256': sha(source / 'manifest.json'), 'data_sha256': manifest['data'],
                'plan_sha256': manifest['plan'], 'schema': list(FEATURE_COLUMNS), 'batches': batches,
                'bytes': sum(p.stat().st_size for p in out.glob('*.parquet')),
                'preparation_seconds': time.perf_counter() - start,
                'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == 'darwin' else 1024)}
    (out / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    result = prepare(args.source, args.output)
    print(json.dumps({k: v for k, v in result.items() if k not in ('batches', 'schema')}, indent=2))
