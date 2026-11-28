"""Cross-check M3's computed layouts against the existing, unmodified Rust ``flow-index`` binary.

    python -m experiments.cesnet_tls22_rust_check FLOW_INDEX_BIN STAGE_DIR STATS_DIR OUT [--rows 30000]

For each feature set, on the first ``--rows`` staged reference rows and the 2,000 staged queries:

* ``flow-index score --method bitmap-opt --arrays-dir``: the bytes of the arrays the existing ordinary
  bitmap index persists must equal M3's computed ``bitmap`` bytes;
* ``flow-index score --method bounded``: scores must be bit-identical to ``bitmap-opt`` (two existing exact
  implementations of the same score contract);
* ``flow-index partition --strategy word``: the number of distinct nonempty Rust color classes must equal
  M3's ``colors``.

This builds only existing index arms on a small prefix. It is a check of M3's numbers, not a benchmark.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from experiments.cesnet_tls22_stats import read_rows


def _payload(path):
    with open(path, 'rb') as f:
        version = np.lib.format.read_magic(f)
        np.lib.format._read_array_header(f, version)
        return Path(path).stat().st_size - f.tell()


def check(binary, stage, stats_dir, out, rows):
    stage, out = Path(stage), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((stage / 'stage.json').read_text())
    report = json.loads((Path(stats_dir) / 'stats.json').read_text())
    results = []
    for fs in ('A', 'B'):
        snap = next(s for s in report['results']
                    if s['feature_set'] == fs and s['population'] == 'main' and s['rows'] == rows)
        work = out / fs
        work.mkdir()
        np.save(work / 'reference.npy', read_rows(stage / manifest['files'][f'{fs}_reference'], 0, rows))
        np.save(work / 'queries.npy', read_rows(stage / manifest['files'][f'{fs}_queries'], 0, 10**9))
        np.save(work / 'counts.npy', np.asarray(manifest['feature_sets'][fs]['bin_counts'], dtype=np.int64))
        common = ['--reference', str(work / 'reference.npy'), '--counts', str(work / 'counts.npy'),
                  '--queries', str(work / 'queries.npy')]
        for method in ('bounded', 'bitmap-opt'):
            args = [str(binary), 'score', '--method', method] + common + ['--out', str(work / f'{method}.npy')]
            if method == 'bitmap-opt':
                args += ['--arrays-dir', str(work / 'bitmap_arrays')]
            subprocess.run(args, check=True, capture_output=True)
        subprocess.run([str(binary), 'partition', '--strategy', 'word', '--reference', str(work / 'reference.npy'),
                        '--counts', str(work / 'counts.npy'), '--out-dir', str(work / 'partition')],
                       check=True, capture_output=True)
        arrays = {p.name: _payload(p) for p in sorted((work / 'bitmap_arrays').glob('*.npy'))}
        token_class = np.load(next((work / 'partition').glob('*class*.npy')))
        rust_colors = int(len(np.unique(token_class[token_class != np.iinfo(np.uint32).max])))
        scores = {m: np.load(work / f'{m}.npy') for m in ('bounded', 'bitmap-opt')}
        results.append({
            'feature_set': fs, 'rows': rows, 'queries': int(len(scores['bounded'])),
            'bitmap_arrays_bytes_actual': int(sum(arrays.values())), 'bitmap_arrays': arrays,
            'bitmap_bytes_computed_m3': snap['bytes']['bitmap'],
            'bitmap_bytes_match': int(sum(arrays.values())) == snap['bytes']['bitmap'],
            'rust_partition_colors': rust_colors, 'm3_colors': snap['colors'],
            'colors_match': rust_colors == snap['colors'],
            'bounded_equals_bitmap_scores': bool(np.array_equal(scores['bounded'].view(np.uint64),
                                                                scores['bitmap-opt'].view(np.uint64))),
            'nan_scores': int(np.isnan(scores['bounded']).sum()),
        })
    with (out / 'rust_check.json').open('x') as f:
        json.dump({'binary': str(binary), 'results': results}, f, indent=2)
        f.write('\n')
    print(json.dumps(results, indent=2))
    if not all(r['bitmap_bytes_match'] and r['colors_match'] and r['bounded_equals_bitmap_scores'] for r in results):
        raise SystemExit('Rust cross-check failed')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('binary'), p.add_argument('stage'), p.add_argument('stats'), p.add_argument('out')
    p.add_argument('--rows', type=int, default=30_000)
    a = p.parse_args()
    check(a.binary, a.stage, a.stats, a.out, a.rows)


if __name__ == '__main__':
    main()
