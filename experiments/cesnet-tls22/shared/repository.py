"""Publish/restore immutable, checksum-verified recipes in the private CESNET repository."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

import boto3
from botocore.exceptions import ClientError

BUCKET = 'cse542-g15'
ROOT = 'datasets/cesnet-tls22/v1'
OLD = 'results/rust_aws/mantis-single/mantis-full-20261129T045124Z/inputs'
REUSED = {
    'ref-A-0000000.npy': OLD + '/pkg-A/stage/worker-0000/reference.npy',
    'queries-A.npy': OLD + '/pkg-A/stage/queries.npy',
    'ref-B-0000000.npy': OLD + '/pkg-B/stage/worker-0000/reference.npy',
    'queries-B.npy': OLD + '/pkg-B/stage/queries.npy',
}
LICENSE = {'license': 'https://creativecommons.org/licenses/by/4.0/',
           'source': 'https://doi.org/10.5281/zenodo.10610895',
           'attribution': 'CESNET-TLS22, Jan Luxemburk and Tomas Cejka. Selected, projected and staged flows.'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + '\n').encode()


def check_object(s3, key, digest, size):
    head = s3.head_object(Bucket=BUCKET, Key=key, ChecksumMode='ENABLED')
    checksum = base64.b64encode(bytes.fromhex(digest)).decode()
    if head['ContentLength'] != size:
        raise ValueError(f'wrong size: {key}')
    if head.get('ChecksumSHA256') == checksum and head.get('ChecksumType') != 'COMPOSITE':
        return
    with s3.get_object(Bucket=BUCKET, Key=key)['Body'] as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise ValueError(f'wrong content: {key}')


def put(s3, key, stream, digest, size):
    try:
        s3.put_object(Bucket=BUCKET, Key=key, Body=stream, IfNoneMatch='*',
                      ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode())
    except ClientError as exc:
        if exc.response['ResponseMetadata']['HTTPStatusCode'] != 412:
            raise
    check_object(s3, key, digest, size)


def publish(s3, source, kind):
    blocks = s3.get_public_access_block(Bucket=BUCKET)['PublicAccessBlockConfiguration']
    if not all(blocks.values()) or len(blocks) != 4:
        raise ValueError('bucket public access blocks must all be enabled')
    m = json.loads((source / 'manifest.json').read_bytes())
    if kind == 'pipeline':
        if source.name != m['workload_id'] or not all(m['checks'].values()):
            raise ValueError('invalid workload directory or failed pipeline checks')
        files = {k: v['sha256'] for k, v in m['files'].items()}
        names = [(f'pipeline/{source.name}', set(files))]
    else:
        files = m['files'].copy()
        names = []
        for size in m['rows']:
            shards = [s for s in m['shards'] if s['stop'] <= size]
            names.append((f'familiarity/fold0/{size}', set(m['queries'].values())
                          | set(m['counts'].values()) | {m['query_keys'], 'schema.json'}
                          | {s[k] for s in shards for k in ('bins_A', 'bins_B', 'keys', 'labels') if k in s}))
    files['manifest.json'] = sha(source / 'manifest.json')
    objects = {}
    for name, digest in sorted(files.items()):
        path = source / name
        if sha(path) != digest:
            raise ValueError(f'local file differs from manifest: {name}')
        size = path.stat().st_size
        key = REUSED.get(name) if kind == 'retrieval' else None
        if key:
            check_object(s3, key, digest, size)
        else:
            key = f'{ROOT}/sha256/{digest}'
            with path.open('rb') as stream:
                put(s3, key, stream, digest, size)
        objects[name] = dict(key=key, sha256=digest, bytes=size)
    for name, nameset in names:
        recipe = dict(version=1, kind=kind, **LICENSE,
                      dataset={'rows': int(name.rsplit('/', 1)[1])} if kind == 'retrieval' else None,
                      files={n: objects[n] for n in nameset | {'manifest.json'}})
        key = f'{ROOT}/{name}/recipe.json'
        data = canonical(recipe)
        digest = hashlib.sha256(data).hexdigest()
        put(s3, key, io.BytesIO(data), digest, len(data))
        print(digest, key, flush=True)


def fetch(s3, recipe, digest, dest):
    data = s3.get_object(Bucket=BUCKET, Key=f'{ROOT}/{recipe}/recipe.json')['Body'].read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('recipe SHA-256 mismatch')
    dest.mkdir(parents=True, exist_ok=True)
    recipe_obj = json.loads(data)
    recipe_path = (dest / 'repository-recipe.json' if recipe_obj['kind'] == 'retrieval'
                   else dest.parent / f'{dest.name}.repository-recipe.json')
    if recipe_path.exists() and recipe_path.read_bytes() != data:
        raise ValueError('conflicting local repository recipe')
    if not recipe_path.exists():
        recipe_path.write_bytes(data)
    for name, obj in recipe_obj['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('invalid recipe path')
        target = dest / name
        if target.exists():
            if sha(target) != obj['sha256']:
                raise ValueError(f'conflicting local file: {target}')
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            with tmp.open('wb') as stream:
                s3.download_fileobj(BUCKET, obj['key'], stream)
            if tmp.stat().st_size != obj['bytes'] or sha(tmp) != obj['sha256']:
                raise ValueError(f'failed download verification: {name}')
            os.link(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    pub = sub.add_parser('publish')
    pub.add_argument('kind', choices=['retrieval', 'pipeline'])
    pub.add_argument('source', type=Path)
    get = sub.add_parser('fetch')
    get.add_argument('recipe')
    get.add_argument('digest')
    get.add_argument('dest', type=Path)
    a = p.parse_args()
    s3 = boto3.client('s3', region_name='us-east-2')
    if a.cmd == 'publish':
        publish(s3, a.source, a.kind)
    else:
        fetch(s3, a.recipe, a.digest, a.dest)
