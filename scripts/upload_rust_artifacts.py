#!/usr/bin/env python3
"""Package approved files, list a new destination, optionally upload and restore-verify.

inputs: root is a completed 30K distributed package. results: root is a campaign
directory with trial subdirectories. Never include binaries, raw reference rows
in results, or replicated reference populations. No inferred bucket/prefix.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def select(root, kind):
    if kind == 'inputs':
        meta = json.loads((root/'package.json').read_text())
        if meta['population'] != 30000 or meta['copies'] != 1:
            raise ValueError('only the certified unreplicated package may be published')
        files = [root/name for name in ('package.json','expected-grid.npy','base-cells.npy')]
        for w in (1,2,4):
            stage = root/f'w{w}'
            files.extend([stage/'manifest.txt',stage/'queries.npy'])
            files.extend(stage/f'worker-{i:04d}'/f'{key}.npy' for i in range(w)
                         for key in ('reference','labels','positions','counts'))
    else:
        files = []
        for ledger in sorted(root.glob('*/trials.jsonl')):
            files.extend([ledger, ledger.parent/'environment.json'])
            files.extend(ledger.parent.glob('*/rss.json'))
            if kind == 'ec2-results':
                files.extend(ledger.parent.glob('*/worker-*.log'))
                files.extend(ledger.parent.glob('*/client.log'))
                files.extend(ledger.parent.glob('*/metrics.txt'))
        if not files:
            raise ValueError('no trial records')
        files.extend(sorted(root.glob('summary*.csv')))
        evidence = ('campaign.md', 'check.log', 'debug.log', 'release.log', 'psi.log',
                    'python.log', 'regression.log', 'final-regression.log', 'final-psi.log',
                    'final-debug.log', 'final-release.log', 'final-cert.log', 'audit.log',
                    'linux-smoke.log', 'input-dry.log', 'input-verified.log')
        files.extend(root/name for name in evidence if (root/name).is_file())
    if any(not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root.resolve()) for p in files):
        raise ValueError('missing or linked package file')
    return sorted(files)


def package(args):
    files = select(args.source, args.kind)
    args.out.mkdir()
    manifest = args.out/'SHA256SUMS'
    with manifest.open('x') as f:
        for path in files:
            print(f'{digest(path)}  {path.relative_to(args.source).as_posix()}',file=f)
    archive = args.out/f'{args.kind}.tar.gz'
    with tarfile.open(archive,'x:gz') as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(args.source)),recursive=False)
        tar.add(manifest,arcname=manifest.name)
    checksum = args.out/'ARCHIVE.sha256'
    checksum.write_text(f'{digest(archive)}  {archive.name}\n')


def publish(args):
    roots = {'inputs':'inputs/rust-distributed/', 'results':'results/kalvin_local/',
             'ec2-results':'results/rust-distributed/'}
    prefix = roots[args.kind]+args.version+'/'
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{5,100}',args.version):
        raise ValueError('expected a unique version component')
    cli = ['aws']
    if args.profile != '-':  # "-" uses the normal EC2 instance role credential chain
        cli += ['--profile',args.profile]
    cli += ['--no-cli-pager','s3api']
    bucket = 'cse542-g15'
    listing = subprocess.check_output(cli+['list-objects-v2','--bucket',bucket,'--prefix',prefix,
                                          '--max-keys','1','--output','json'])
    if json.loads(listing)['KeyCount'] != 0:
        raise FileExistsError(prefix)
    archive = args.out/f'{args.kind}.tar.gz'
    checksum = args.out/'ARCHIVE.sha256'
    if checksum.read_text() != f'{digest(archive)}  {archive.name}\n':
        raise ValueError('archive changed since packaging')
    for path in [archive,checksum]:
        print(f'{path.stat().st_size} bytes sha256={digest(path)} -> s3://{bucket}/{prefix}{path.name}',flush=True)
    if not args.apply:
        print('Dry run only. No objects written.')
        return
    restored = args.out/'restored'
    restored.mkdir()
    for path in [archive,checksum]:  # completion marker last, after archive readback
        key = prefix+path.name
        expected = digest(path)
        subprocess.run(cli+['put-object','--bucket',bucket,'--key',key,'--body',str(path),
            '--if-none-match','*','--checksum-sha256',base64.b64encode(bytes.fromhex(expected)).decode()],check=True)
        copy = restored/path.name
        subprocess.run(cli+['get-object','--bucket',bucket,'--key',key,str(copy)],check=True)
        if digest(copy) != expected:
            raise ValueError(f'restore mismatch: {key}')
        print(f'RESTORE VERIFIED {key} {expected}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['package','publish'])
    p.add_argument('kind',choices=['inputs','results','ec2-results'])
    p.add_argument('--source',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--version')
    p.add_argument('--apply',action='store_true')
    p.add_argument('--profile',default='cse542')
    a=p.parse_args()
    if a.action=='package' and not a.source or a.action=='publish' and not a.version:
        p.error('package needs --source; publish needs --version')
    (package if a.action=='package' else publish)(a)
