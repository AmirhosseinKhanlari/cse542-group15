"""Workload CLI.

    python -m pipeline.workload build SPEC --source h5:PATH --out DIR
    python -m pipeline.workload verify DIR [--content]
    python -m pipeline.workload id SPEC --source h5:PATH          # planned workload_id, no build
    python -m pipeline.workload compare DIR_A DIR_B               # same content_id and per-file content digests?
"""
import argparse
import json
import sys

from pipeline.workload import generate, manifest as mf, spec as spec_mod
from pipeline.workload.source import open_source


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m pipeline.workload', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build')
    b.add_argument('spec'), b.add_argument('--source', required=True), b.add_argument('--out', required=True)
    v = sub.add_parser('verify')
    v.add_argument('workload'), v.add_argument('--content', action='store_true')
    i = sub.add_parser('id')
    i.add_argument('spec'), i.add_argument('--source', required=True)
    c = sub.add_parser('compare')
    c.add_argument('a'), c.add_argument('b')
    args = p.parse_args(argv)
    if args.command == 'build':
        spec = spec_mod.load(args.spec)
        with open_source(args.source, spec['dataset'].get('source_sha256')) as source:
            manifest = generate.build(spec, source, args.out)
        print(json.dumps({k: manifest[k] for k in ('workload_id', 'content_id', 'checks')}, indent=1))
    elif args.command == 'verify':
        manifest = mf.verify(args.workload, content=args.content)
        print(json.dumps({'workload_id': manifest['workload_id'], 'content_id': manifest['content_id'],
                          'files': len(manifest['files']), 'verified': True}))
    elif args.command == 'id':
        spec = spec_mod.load(args.spec)
        with open_source(args.source, spec['dataset'].get('source_sha256')) as source:
            print(generate.planned_workload_id(spec, source))
    elif args.command == 'compare':
        a, b = mf.load(args.a), mf.load(args.b)
        differing = sorted(n for n in set(a['files']) | set(b['files'])
                           if a['files'].get(n, {}).get('content_sha256') != b['files'].get(n, {}).get('content_sha256'))
        same_bytes = all(a['files'][n]['sha256'] == b['files'].get(n, {}).get('sha256') for n in a['files'])
        report = {'same_workload_id': a['workload_id'] == b['workload_id'], 'same_content_id': a['content_id'] == b['content_id'],
                  'same_file_bytes': same_bytes, 'differing_content': differing}
        print(json.dumps(report, indent=1))
        return 0 if report['same_content_id'] and not differing else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
