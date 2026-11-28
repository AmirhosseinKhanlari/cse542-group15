"""Phase 1 pilot: 25 cross-fitting folds (5 outer x 4 inner + 5 outer) over the 579 training captures, exact
per-app maxima with the Rust plain backend, the compressed (class-grouped RRR) backend on one outer fold.

    python experiments/android-historical-similarity/scripts/run_pilot.py --data .../flows_sorted.parquet \
        --rust-bin .../mantis_bench --out ~/data/android-hsim/pilot_YYYYMMDD [--outer-queries 2000] [--inner-queries 1000]

Writes OUT/folds/<fold>.npz (per-query arrays keyed by flow ID) and OUT/folds/<fold>.json (fold info, timings,
memory). Rerunning with the same OUT resumes at the first missing fold. `--outer-queries 0` means every flow.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsim import SEED, guard  # noqa: E402
from hsim.data import load_group  # noqa: E402
from hsim.pipeline import fold_specs, maxrss, run_fold  # noqa: E402
from hsim.similarity import RustBackend  # noqa: E402


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--groups', default=str(Path(__file__).resolve().parents[3] / 'splits/app_groups_v3.json'))
    ap.add_argument('--rust-bin', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--outer-queries', type=int, default=2000)
    ap.add_argument('--inner-queries', type=int, default=1000)
    ap.add_argument('--n-jobs', type=int, default=4)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--compressed-fold', default='o0')
    ap.add_argument('--oracle-check', type=int, default=200, help='queries per fold also scored by the NumPy oracle')
    ap.add_argument('--only', nargs='*', help='run only these folds (e.g. o0i0 o0)')
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    (out / 'folds').mkdir(parents=True, exist_ok=True)
    guard(0.5)
    t = time.perf_counter()
    flows, _ = load_group(a.data, a.groups, 'training')
    load_s = time.perf_counter() - t
    nq = lambda n: None if n == 0 else n
    specs, outer, inner = fold_specs(flows, nq(a.outer_queries), nq(a.inner_queries))
    manifest = out / 'manifest.json'
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True).stdout.strip() != ''
    import sklearn
    meta = {'seed': SEED, 'outer_queries_per_fold': a.outer_queries, 'inner_queries_per_fold': a.inner_queries,
            'git_head': head, 'git_dirty': dirty, 'rust_bin_sha256': sha256(a.rust_bin), 'groups_sha256': sha256(a.groups),
            'python': platform.python_version(), 'sklearn': sklearn.__version__, 'numpy': np.__version__,
            'platform': platform.platform(), 'training_flows': len(flows), 'training_apps': len(flows.app_ids),
            'load_seconds': load_s, 'batch': a.batch, 'n_jobs': a.n_jobs, 'compressed_fold': a.compressed_fold,
            'app_ids': flows.app_ids, 'app_label': flows.app_label.tolist(), 'app_family': flows.app_family,
            'outer_fold_of_app': outer.tolist(), 'inner_fold_of_app': {str(o): v.tolist() for o, v in inner.items()},
            'folds': [{'name': s.name, 'train_apps': len(s.train_apps), 'query_apps': len(s.query_apps),
                       'queries': len(s.query_rows)} for s in specs]}
    if manifest.exists():
        old = json.loads(manifest.read_text())
        for k in ('seed', 'outer_queries_per_fold', 'inner_queries_per_fold', 'rust_bin_sha256', 'folds', 'app_ids'):
            if old[k] != meta[k]:
                raise SystemExit(f'resume mismatch in {k}; use a new --out')
    else:
        manifest.write_text(json.dumps(meta, indent=1))
    plain = RustBackend(a.rust_bin, out / 'work', 'plain', 'tokens', 'heap', a.batch)
    rrr = RustBackend(a.rust_bin, out / 'work', 'rrr', 'classes', 'heap', a.batch)
    for s in specs:
        if a.only and s.name not in a.only:
            continue
        npz, js = out / 'folds' / f'{s.name}.npz', out / 'folds' / f'{s.name}.json'
        if npz.exists() and js.exists():
            continue
        comp = s.name == a.compressed_fold
        arrays, info = run_fold(flows, s, plain, weighted_control=s.inner < 0, n_jobs=a.n_jobs,
                                compressed=rrr if comp else None, oracle_check=a.oracle_check, keep_files=comp)
        np.savez_compressed(npz, **arrays)
        info['npz_bytes'] = npz.stat().st_size
        js.write_text(json.dumps(info, indent=1, default=str))
        print(f"{time.strftime('%H:%M:%S')} {s.name}: {info['seconds']:.0f}s, rf {info.get('rf', {}).get('fit_seconds', 0):.0f}s, "
              f"cap {info['capped']['cap']}, maxrss {maxrss() / 2**30:.2f} GiB", flush=True)


if __name__ == '__main__':
    main()
