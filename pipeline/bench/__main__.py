"""Unified experiment entry point.

    python -m pipeline.bench list                                    # families, arms and their status
    python -m pipeline.bench run CONFIG.yaml [--results DIR] [--dry-run] [--retry-failed] [--executor local|container]
    python -m pipeline.bench matrix MATRIX.yaml [--dry-run] [--retry-failed] [--only CELL ...] [--export-jobs DIR]
    python -m pipeline.bench aggregate RESULTS_DIR ... --out DIR
    python -m pipeline.bench verify CELL_DIR
    python -m pipeline.bench phase NAME --cell CELL.json --out RESULT.json   # internal: one measured phase

Guide: docs/developer/experiment-framework.md.
"""
import argparse
import json
import sys
from pathlib import Path

from pipeline.provenance import REPO


def _print_plan(planned):
    print(f"{'cell':<20} {'status':<11} action / reasons")
    for cell, status, action in planned:
        reasons = '' if cell['disposition']['runnable'] else '  [' + '; '.join(cell['disposition']['reasons']) + ']'
        axes = ', '.join(f'{k}={v}' for k, v in cell.get('axes', {}).items() if k != 'arm')
        print(f"{cell['cell_id']:<20} {status:<11} {action}{reasons}  {axes}")


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m pipeline.bench', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('list')
    for name in ('run', 'matrix'):
        s = sub.add_parser(name)
        s.add_argument('config')
        s.add_argument('--results', help='results root (default: from the matrix, or results/bench/<name>)')
        s.add_argument('--dry-run', action='store_true')
        s.add_argument('--retry-failed', action='store_true')
        s.add_argument('--executor', choices=['local', 'container'])
        s.add_argument('--only', nargs='*')
        s.add_argument('--export-jobs')
    a = sub.add_parser('aggregate')
    a.add_argument('roots', nargs='+'), a.add_argument('--out', required=True)
    v = sub.add_parser('verify')
    v.add_argument('cell_dir')
    ph = sub.add_parser('phase')
    ph.add_argument('name'), ph.add_argument('--cell', required=True), ph.add_argument('--out', required=True)
    args = p.parse_args(argv)

    if args.command == 'phase':
        from pipeline.bench.phases import main as phase_main
        return phase_main(args.name, args.cell, args.out)
    if args.command == 'list':
        from pipeline.bench.registry import registry
        reg = registry()
        for name, fam in reg['families'].items():
            print(f"{name:<22} {fam['status']:<11} arms={','.join(fam['arms'])}  {fam['question']}")
        print()
        for name, arm in reg['arms'].items():
            cond = f" (conditional: {arm['conditional']})" if arm.get('conditional') else ''
            print(f"{name:<6} {arm['status']:<11} {arm['description']}{cond}")
        return 0
    if args.command == 'aggregate':
        from pipeline.bench.aggregate import aggregate
        print(json.dumps(aggregate(args.roots, args.out), indent=1))
        return 0
    if args.command == 'verify':
        from pipeline.bench.runner import verify_cell_files
        from pipeline.bench import record as rec
        cell_dir = Path(args.cell_dir)
        run = json.loads((cell_dir / rec.RUN_RECORD).read_text())
        report = {'schema_problems': rec.validate(run), 'files_verified': verify_cell_files(cell_dir),
                  'state': run['status']['state'], 'verified': run['status']['verified']}
        print(json.dumps(report, indent=1))
        return 0 if not report['schema_problems'] and report['files_verified'] else 1

    from pipeline.bench import runner
    from pipeline.bench.registry import expand, load_yaml
    if args.command == 'run':
        cells = [runner.single(args.config)]
        results = args.results or str(REPO / 'results' / 'bench' / Path(args.config).stem)
    else:
        matrix, cells = expand(args.config)
        results = args.results or str(REPO / matrix.get('results', f"results/bench/{matrix['name']}"))
    all_cells = cells                  # B2r resolves its matched sibling among all cells, even under --only
    if args.only:
        cells = [c for c in cells if c['cell_id'] in args.only]
    if args.export_jobs:
        print(json.dumps({'exported': runner.export_jobs(cells, results, args.export_jobs)}, indent=1))
        return 0
    planned = runner.plan(cells, results, args.retry_failed)
    if args.dry_run:
        print(f'results: {results}')
        _print_plan(planned)
        return 0
    summary = runner.run_matrix(all_cells, results, retry_failed=args.retry_failed, executor_override=args.executor,
                                only=args.only, config_path=args.config)
    failed = [c for c, outcome in summary if not (outcome.startswith('complete verified') or outcome.startswith('skip'))]
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
