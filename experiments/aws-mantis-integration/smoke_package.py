"""Derive the smoke workload from the pinned full FS-A package without recomputing an oracle."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.aws_mantis_integration_lib import load_config, sha256_file, verify_package


def derive(source, dest):
    config = load_config(ROOT / 'configs/mantis-aws-ab.yaml')
    lock = verify_package(source, config['packages']['A_sha256'], 'A', config)['package']
    shutil.copytree(source, dest)
    for relative in ('stage/queries.npy', 'oracle.npy'):
        path = dest / relative
        np.save(path, np.load(path)[:16])
    manifest = dest / 'stage/manifest.txt'
    manifest.write_text('\n'.join(
        'query_sha256 ' + sha256_file(dest / 'stage/queries.npy') if s.startswith('query_sha256 ') else s
        for s in manifest.read_text().splitlines()) + '\n')
    lock.update(queries=16, oracle_sha256=sha256_file(dest / 'oracle.npy'),
                manifest_sha256=sha256_file(manifest))
    (dest / 'package.json').write_text(json.dumps(lock, indent=2) + '\n')
    return sha256_file(dest / 'package.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('new_output', type=Path)
    args = parser.parse_args()
    print(derive(args.source, args.new_output))
