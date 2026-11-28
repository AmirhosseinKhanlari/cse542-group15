"""Stage an independent real reference (no replication) for the exact kNN benchmarks.

    python -m experiments.stage_real_reference stage --workload WORKLOAD_DIR --out NEW_DIR [--size 60000]
    python -m experiments.stage_real_reference audit --input DIR --workload WORKLOAD_DIR [--rebuild]

The certified 30K reference (`results/flow_retrieval_workload_extended_20261125`) is drawn from the bounded
130K-row development store, which caps it at about 30K rows; larger EC2 populations were whole copies of it.
This script draws a larger **real** reference instead:

* Rows: Benign2015/16 ("bold") and adware flows of replay-group captures whose package identity has the frozen
  role `reference` or `calibration` in `splits/feature_overlap_feasibility.json`. The 2,000 benchmark queries come
  from `evaluation`-role packages (and the excluded `unknown` role holds Selfmite), so the reference is
  package-disjoint from every query by construction; the script asserts it.
* Reads go only through `pipeline.app_partitioning.app_batches`, which refuses reserved final-test captures, and
  the reserve override (`CSE542_ALLOW_FINAL_TEST`) is refused outright. No final-test capture is selected.
* Bins: the frozen PSI edges (`results/mixed_replay_20261120_v3_clean/reference.json`, SHA-256 pinned by the
  feature-overlap config), as for the certified workload. Rows with a non-finite value (bin -1) are excluded,
  because the kNN arms require complete references (there are none after cleaning; the count is recorded).
* Sampling: a seeded fixed-priority reservoir per class over the ordered stream (deterministic for a given
  dataset, split and seed), 90% benign then 10% adware, in source order within each class. Labels are the
  true classes (0 benign, 1 adware), laid out like the certified reference.
* Queries: the first 2,000 certified queries, unchanged, so votes are comparable with the 30K campaigns.

Outputs (never overwritten): reference.npy (int16), labels.npy (uint8), counts.npy (int64), queries.npy (int16),
sources.npz (capture index and per-capture ordinal of every row), captures.json and manifest.json (hashes,
provenance and duplicate statistics). Large arrays stay out of Git (results/ is ignored).
"""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

from drift_detection.drift_psi import bin_indices
from experiments.benchmark_flow_retrieval import guard, load, sha
from pipeline.app_groups import AppGroups
from pipeline.app_partitioning import app_batches
from pipeline.partitioning import FEATURE_COLUMNS
from pipeline.reserve import check_not_reserved, reserved_captures

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / 'splits/feature_overlap_feasibility.json'
GROUPS = ROOT / 'splits/app_groups_v3.json'
CONFIG = ROOT / 'configs/feature_overlap_feasibility.json'
STAGE_CERT = ROOT / 'results/rust_eval_stage_20261126_a1/stage.json'
PSI_REFERENCE = Path('results/mixed_replay_20261120_v3_clean/reference.json')
DATASET = Path('data-cleaning/output/flows_sorted.parquet')
QUERY_ROLES = frozenset({'evaluation', 'unknown'})
FORMAT = 'real-reference-v1'
KNN_QUERIES = 2000


def select_captures(groups, split, roles, benign_types):
    """Replay captures of the requested roles and types; checks disjointness from the query roles."""
    allowed = set(benign_types) | {'adware'}
    chosen, query_identities = {}, set()
    for cap in sorted(groups.replay):
        identity = groups.identity(cap)
        role, typ = split['roles'].get(identity), split['types'].get(cap)
        if role in QUERY_ROLES:
            query_identities.add(identity)
        if role in roles and typ in allowed:
            chosen[cap] = typ
    if not chosen:
        raise ValueError('no captures selected')
    if QUERY_ROLES & set(roles):
        raise ValueError('query roles may not be used as reference')
    if {groups.identity(c) for c in chosen} & query_identities:
        raise AssertionError('a selected package identity also serves queries')
    if set(chosen) & reserved_captures():
        raise AssertionError('a reserved final-test capture was selected')
    check_not_reserved(chosen, context='stage_real_reference')
    return chosen


class Reservoir:
    """Fixed-capacity sample with seeded random priorities; keeps (key, row, source) for the smallest keys."""

    def __init__(self, capacity, seed):
        self.capacity, self.rng = capacity, np.random.default_rng(seed)
        self.keys = np.empty(0)
        self.rows = np.empty((0, len(FEATURE_COLUMNS)), np.int16)
        self.src = np.empty((0, 2), np.int64)

    def add(self, rows, src):
        if not len(rows):
            return
        keys = np.r_[self.keys, self.rng.random(len(rows))]
        take = np.argsort(keys, kind='stable')[:self.capacity]
        self.keys = keys[take]
        self.rows = np.concatenate([self.rows, rows])[take]
        self.src = np.concatenate([self.src, src])[take]

    def ordered(self):
        """The sample in stream order (capture index, ordinal)."""
        order = np.lexsort((self.src[:, 1], self.src[:, 0]))
        return self.rows[order], self.src[order]


def duplicate_stats(ref, labels):
    rows = np.ascontiguousarray(ref).view(np.dtype((np.void, ref.dtype.itemsize * ref.shape[1]))).ravel()
    _, inverse, multiplicity = np.unique(rows, return_inverse=True, return_counts=True)
    pairs = np.unique(np.c_[inverse, labels], axis=0)
    per_vector = np.bincount(pairs[:, 0], minlength=len(multiplicity))
    return {'distinct_vectors': int(len(multiplicity)), 'distinct_vector_label_pairs': int(len(pairs)),
            'vectors_with_both_labels': int((per_vector > 1).sum()), 'max_multiplicity': int(multiplicity.max())}


def revision():
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip())
        return {'commit': commit, 'dirty': dirty}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'dirty': None}


def build(args, out):
    """Select, stream, bin and sample; write every output into the new directory `out`."""
    guard()
    started = time.perf_counter()
    cfg = json.loads(CONFIG.read_text())
    split = json.loads(SPLIT.read_text())
    groups = AppGroups.load(GROUPS)
    if sha(GROUPS) != split['groups_sha256']:
        raise ValueError('app groups differ from the frozen split')
    if sha(args.psi_reference) != cfg['reference_bins_sha256']:
        raise ValueError('PSI reference bins differ from the pinned edges')
    if not args.skip_dataset_hash and sha(args.parquet) != groups.dataset_sha256:
        raise ValueError('dataset differs from the app-group manifest')
    stage = json.loads(STAGE_CERT.read_text())
    if sha(args.workload / 'workload.npz') != stage['workload_sha256']:
        raise ValueError('certified workload hash mismatch')
    _, certified_queries, counts = load(args.workload, 30000)
    queries = np.ascontiguousarray(certified_queries[:KNN_QUERIES])
    edges = json.loads(args.psi_reference.read_text())
    if list(edges) != list(FEATURE_COLUMNS) or [len(v['expected']) for v in edges.values()] != list(counts):
        raise ValueError('PSI reference does not match the certified feature order and bin counts')

    roles = sorted(args.roles)
    captures = select_captures(groups, split, roles, args.benign_types)
    index = {cap: i for i, cap in enumerate(sorted(captures))}
    n_adware = int(round(args.size * args.adware_fraction))
    pools = {'benign': Reservoir(args.size - n_adware, args.seed), 'adware': Reservoir(n_adware, args.seed + 1)}
    seen = {'benign': 0, 'adware': 0}
    ordinal = dict.fromkeys(captures, 0)
    excluded_missing = 0
    for batch in app_batches(args.parquet, captures, batch_size=args.batch_size):
        apps = batch.metadata['app_id'].astype(str).to_numpy()
        if set(apps) - set(captures):
            raise AssertionError('reader returned an unselected capture')
        bins = bin_indices(edges, batch.X)
        y = batch.y.to_numpy()
        src = np.empty((len(apps), 2), np.int64)
        for i, app in enumerate(apps):
            src[i] = (index[app], ordinal[app])
            ordinal[app] += 1
        kind = np.array([captures[a] for a in apps])
        if np.any((kind == 'adware') != (y == 1)):
            raise AssertionError('row label disagrees with its capture type')
        complete = (bins >= 0).all(axis=1)
        excluded_missing += int((~complete).sum())
        for name, mask in (('benign', kind != 'adware'), ('adware', kind == 'adware')):
            mask &= complete
            seen[name] += int(mask.sum())
            pools[name].add(bins[mask], src[mask])
    for name, pool in pools.items():
        if len(pool.rows) != pool.capacity:
            raise ValueError(f'only {seen[name]} eligible {name} rows for {pool.capacity} requested')
    (benign, bsrc), (adware, asrc) = pools['benign'].ordered(), pools['adware'].ordered()
    reference = np.ascontiguousarray(np.concatenate([benign, adware]).astype(np.int16))
    labels = np.repeat(np.array([0, 1], np.uint8), [len(benign), len(adware)])
    if reference.min() < 0 or np.any(reference >= np.asarray(counts)):
        raise AssertionError('reference bins out of range')

    out.mkdir(parents=True)
    arrays = {'reference': reference, 'labels': labels, 'counts': np.asarray(counts, np.int64), 'queries': queries}
    for name, value in arrays.items():
        np.save(out / f'{name}.npy', value)
    np.savez(out / 'sources.npz', capture=np.r_[bsrc[:, 0], asrc[:, 0]], ordinal=np.r_[bsrc[:, 1], asrc[:, 1]])
    names = sorted(captures)
    (out / 'captures.json').write_text(json.dumps(names, indent=1) + '\n')
    used = sorted({names[i] for i in np.r_[bsrc[:, 0], asrc[:, 0]]})
    import numpy, pyarrow  # versions for provenance
    manifest = {
        'format': FORMAT, 'replicated': False, 'copies': 1, 'size': int(len(reference)),
        'classes': ['benign', 'adware'], 'class_rows': [int(len(benign)), int(len(adware))],
        'seed': args.seed, 'roles': roles, 'benign_types': sorted(args.benign_types),
        'adware_fraction': args.adware_fraction, 'eligible_rows': seen, 'excluded_missing_rows': excluded_missing,
        'selected_captures': len(captures), 'captures_with_sampled_rows': len(used),
        'reserved_captures_selected': 0, 'query_roles_excluded': sorted(QUERY_ROLES),
        'queries': {'source': 'first 2000 certified queries', 'workload_sha256': stage['workload_sha256']},
        'duplicates': duplicate_stats(reference, labels),
        'inputs': {'dataset': str(args.parquet), 'dataset_sha256': None if args.skip_dataset_hash else groups.dataset_sha256,
                   'groups_sha256': split['groups_sha256'], 'split_sha256': sha(SPLIT),
                   'psi_reference_sha256': cfg['reference_bins_sha256'], 'stage_certificate_sha256': sha(STAGE_CERT)},
        'files': {p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in ('.npy', '.npz', '.json')},
        'code': revision(), 'python': platform.python_version(), 'numpy': numpy.__version__,
        'pyarrow': pyarrow.__version__, 'platform': platform.platform(),
        'seconds': round(time.perf_counter() - started, 3),
    }
    with (out / 'manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write('\n')
    return manifest


def stage(args):
    if args.out.exists():
        raise ValueError(f'{args.out} exists; refusing to overwrite')
    manifest = build(args, args.out)
    print(json.dumps({k: manifest[k] for k in ('size', 'class_rows', 'eligible_rows', 'duplicates', 'files')}, indent=2))


def audit(args):
    """Re-check hashes, the reserve, roles, labels and shapes; optionally rebuild and compare byte for byte."""
    guard()
    root = args.input
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest.get('format') != FORMAT or manifest['replicated'] or manifest['copies'] != 1:
        raise ValueError('not a real-reference staging directory')
    for name, digest in manifest['files'].items():
        if name != 'manifest.json' and sha(root / name) != digest:
            raise ValueError(f'{name} changed')
    ref, labels, counts, queries = (np.load(root / f'{n}.npy') for n in ('reference', 'labels', 'counts', 'queries'))
    if ref.shape != (manifest['size'], len(FEATURE_COLUMNS)) or ref.dtype != np.int16 or ref.min() < 0:
        raise ValueError('reference shape, dtype or completeness')
    if np.any(ref >= counts) or list(np.bincount(labels, minlength=2)) != manifest['class_rows']:
        raise ValueError('bins out of range or class counts differ')
    if np.any(np.diff(labels.astype(int)) < 0):
        raise ValueError('labels are not benign rows followed by adware rows')
    _, certified, certified_counts = load(args.workload, 30000)
    np.testing.assert_array_equal(queries, certified[:KNN_QUERIES])
    np.testing.assert_array_equal(counts, certified_counts)
    names = json.loads((root / 'captures.json').read_text())
    groups, split = AppGroups.load(GROUPS), json.loads(SPLIT.read_text())
    sources = np.load(root / 'sources.npz')
    caps = [names[i] for i in sources['capture']]
    check_not_reserved(set(caps), context='audit')
    for cap, label in zip(caps, labels):
        role, typ = split['roles'][groups.identity(cap)], split['types'][cap]
        if role not in manifest['roles'] or (typ == 'adware') != bool(label) or cap not in groups.replay:
            raise AssertionError(f'row from {cap} violates the selection rule')
    keys = sources['capture'] * (1 << 32) + sources['ordinal']
    if len(np.unique(keys)) != len(keys):
        raise AssertionError('a source row was sampled twice')
    print(f"PASS {manifest['size']} real rows: hashes, reserve, roles, labels, completeness, queries")
    if args.rebuild:
        ns = argparse.Namespace(**{**manifest_args(manifest), 'workload': args.workload, 'parquet': args.parquet,
                                   'psi_reference': args.psi_reference, 'skip_dataset_hash': False, 'batch_size': args.batch_size})
        with tempfile.TemporaryDirectory() as tmp:
            again = build(ns, Path(tmp) / 'rebuild')
        for name in ('reference.npy', 'labels.npy', 'sources.npz', 'queries.npy', 'counts.npy'):
            if again['files'][name] != manifest['files'][name]:
                raise AssertionError(f'rebuild differs: {name}')
        print('PASS rebuild: identical arrays from the dataset, split and seed')


def manifest_args(m):
    return {'size': m['size'], 'seed': m['seed'], 'roles': m['roles'], 'benign_types': m['benign_types'],
            'adware_fraction': m['adware_fraction']}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='action', required=True)
    s = sub.add_parser('stage')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--size', type=int, default=60000)
    s.add_argument('--seed', type=int, default=20261128)
    s.add_argument('--roles', nargs='+', default=['reference', 'calibration'], choices=['reference', 'calibration'])
    s.add_argument('--benign-types', nargs='+', default=['bold'], choices=['bold', 'b17'])
    s.add_argument('--adware-fraction', type=float, default=0.1)
    s.add_argument('--skip-dataset-hash', action='store_true', help='tests only: skip hashing the parquet file')
    a = sub.add_parser('audit')
    a.add_argument('--input', type=Path, required=True)
    a.add_argument('--rebuild', action='store_true', help='re-stream the dataset and compare every array')
    for cmd in (s, a):
        cmd.add_argument('--workload', type=Path, required=True, help='certified workload (workload.npz)')
        cmd.add_argument('--parquet', type=Path, default=DATASET)
        cmd.add_argument('--psi-reference', type=Path, default=PSI_REFERENCE)
        cmd.add_argument('--batch-size', type=int, default=20000)
    args = p.parse_args()
    if args.action == 'stage' and not (0 < args.adware_fraction < 1 and args.size > 1):
        p.error('size must exceed 1 and adware fraction must be in (0, 1)')
    {'stage': stage, 'audit': audit}[args.action](args)


if __name__ == '__main__':
    if os.environ.get('CSE542_ALLOW_FINAL_TEST'):
        sys.exit('reserve override is not allowed for reference staging')
    main()
