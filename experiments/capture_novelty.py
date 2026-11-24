"""Exploratory APK-disjoint family novelty screen. See docs/developer/capture-novelty-feasibility.md."""
import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from pipeline.app_groups import AppGroups
from pipeline.app_partitioning import app_batches
from pipeline.reserve import check_not_reserved

CONFIG = Path('configs/capture_novelty_feasibility.json')
DATA = Path('data-cleaning/output/flows_sorted.parquet')
GROUPS = Path('splits/app_groups_v3.json')
SUMMARY = Path('data-cleaning/output/per_app_summary.csv')
V2_REF = 'f86f66c:data-cleaning/output/per_app_summary.csv'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def split_families(items, holdout, seed, nc=2, nt=2):
    rng = np.random.default_rng(seed)
    train, cal, known, unknown, excluded = [], [], [], [], []
    for family in sorted({v['family'] for v in items.values()}):
        ids = sorted(k for k, v in items.items() if v['family'] == family)
        if family == holdout:
            unknown.extend(ids)
        elif len(ids) < nc + nt + 1:
            excluded.extend(ids)
        else:
            ids = list(rng.permutation(ids))
            cal.extend(ids[:nc]); known.extend(ids[nc:nc + nt]); train.extend(ids[nc + nt:])
    return dict(train=sorted(train), calibration=sorted(cal), known_test=sorted(known),
                unknown_test=sorted(unknown), excluded_known=sorted(excluded))


def prepare(output):
    if os.environ.get('CSE542_ALLOW_FINAL_TEST'):
        raise ValueError('reserve override is not allowed')
    if Path(output).exists():
        raise FileExistsError(output)
    cfg = json.loads(CONFIG.read_text())
    groups = AppGroups.load(GROUPS)
    groups.check_dataset(DATA)
    dev = set().union(*(groups.group(x) for x in ('training', 'validation', 'detector_calibration', 'replay')))
    check_not_reserved(dev)
    v2_text = subprocess.check_output(['git', 'show', V2_REF], text=True)
    v2 = {r['app_id']: r for r in csv.DictReader(io.StringIO(v2_text)) if r['app_id'] in dev}
    items, excluded = {}, {}
    with SUMMARY.open() as f:
        for row in csv.DictReader(f):
            cap = row['app_id']
            if cap not in dev or row['category'] != 'Adware':
                continue
            v = v2[cap]
            start = pd.Timestamp(row['first_time'])
            duration = (pd.Timestamp(row['last_time']) - start).total_seconds()
            reboot = (pd.Timestamp(v['first_time']) - start).total_seconds() + 60 * float(v['reboot_minute']) if v['reboot_minute'] else None
            reason = ('short' if duration < cfg['min_capture_seconds'] else
                      'clock_reordered' if int(v['timestamps_reordered']) else
                      'early_reboot' if reboot is not None and reboot < cfg['window_seconds'] else None)
            if reason:
                excluded[cap] = reason
            else:
                items[cap] = {'family': row['family_or_set'], 'identity': groups.identity(cap),
                              'day': cap[:10], 'source': cap.split('-')[-2], 'start': row['first_time']}
    if len(items) != 74 or len({v['identity'] for v in items.values()}) != len(items):
        raise ValueError(f'expected 74 distinct APKs, found {len(items)}')
    folds = {f: split_families(items, f, cfg['seed'], cfg['calibration_per_family'], cfg['test_per_family'])
             for f in sorted({v['family'] for v in items.values()})}
    manifest = {'config_sha256': sha(CONFIG), 'dataset_sha256': sha(DATA), 'groups_sha256': sha(GROUPS),
                'summary_sha256': sha(SUMMARY), 'v2_metadata_sha256': hashlib.sha256(v2_text.encode()).hexdigest(),
                'items': items, 'excluded': excluded, 'folds': folds}
    Path(output).write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print('frozen APKs:', len(items), 'excluded:', len(excluded), 'manifest SHA-256:', sha(output))


def profiles(x, cfg):
    a = np.asarray(x, dtype=np.float64)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError('profile requires nonempty finite completed flows')
    n = len(a)
    totals = a[:, [2, 3, 4, 5]].sum(axis=0)
    base = np.r_[n, totals, a.mean(axis=0), a.var(axis=0), a.min(axis=0), a.max(axis=0)]
    q = np.quantile(a, cfg['quantiles'], axis=0)
    return base, np.r_[base, q.ravel(), q[3] - q[1]]


def cutoff(scores, fpr):
    s = np.sort(scores)
    allowed = int(np.floor(len(s) * fpr))
    return float(s[len(s) - allowed - 1])


def run(manifest_path, output):
    if os.environ.get('CSE542_ALLOW_FINAL_TEST'):
        raise ValueError('reserve override is not allowed')
    out = Path(output)
    if out.exists():
        raise FileExistsError(output)
    cfg, man = json.loads(CONFIG.read_text()), json.loads(Path(manifest_path).read_text())
    v2_text = subprocess.check_output(['git', 'show', V2_REF], text=True)
    if (man['config_sha256'] != sha(CONFIG) or man['dataset_sha256'] != sha(DATA) or man['groups_sha256'] != sha(GROUPS)
            or man['summary_sha256'] != sha(SUMMARY) or man['v2_metadata_sha256'] != hashlib.sha256(v2_text.encode()).hexdigest()):
        raise ValueError('frozen input digest mismatch')
    items = man['items']
    check_not_reserved(items)
    arrays = {c: [] for c in items}
    for batch in app_batches(DATA, items, 50000):
        ids = batch.metadata.app_id.astype(str).to_numpy()
        t = pd.to_datetime(batch.metadata.timestamp)
        for cap in np.unique(ids):
            mask = ids == cap
            elapsed = (t[mask] - pd.Timestamp(items[cap]['start'])).dt.total_seconds().to_numpy()
            duration = batch.features.loc[mask, 'Flow Duration'].to_numpy(dtype=float) / 1e6
            keep = (elapsed >= 0) & (elapsed < cfg['window_seconds']) & (elapsed + duration <= cfg['window_seconds'])
            arrays[cap].append(batch.features.loc[mask, cfg['features']].to_numpy(dtype=np.float64)[keep])
    arrays = {c: np.concatenate(parts) for c, parts in arrays.items()}
    empty = sorted(c for c, x in arrays.items() if not len(x))
    if empty:
        raise ValueError(f'zero completed flows; revise frozen manifest before fit: {empty}')
    b, c = {}, {}
    for cap, a in arrays.items():
        b[cap], c[cap] = profiles(a, cfg)
    results, rows, controls = {}, [], {}
    for family, fold in man['folds'].items():
        tr, ca, kt, ut = (fold[k] for k in ('train', 'calibration', 'known_test', 'unknown_test'))
        assert not (set(tr) & set(ca) or set(tr) & set(kt) or set(tr) & set(ut) or set(ca) & set(kt))
        rng = np.random.default_rng(cfg['seed'])
        sample = [arrays[k][rng.choice(len(arrays[k]), min(len(arrays[k]), cfg['flow_sample_per_apk']), replace=False)] for k in tr]
        ytrain = [items[k]['family'] for k in tr]
        kw = dict(n_estimators=cfg['trees'], min_samples_leaf=cfg['min_samples_leaf'], random_state=cfg['seed'], n_jobs=-1)
        flow = RandomForestClassifier(**kw).fit(np.concatenate(sample), np.repeat(ytrain, [len(s) for s in sample]))
        models = {'B': RandomForestClassifier(**kw).fit(np.array([b[k] for k in tr]), ytrain),
                  'C': RandomForestClassifier(**kw).fit(np.array([c[k] for k in tr]), ytrain)}
        scores = {}
        dates = np.array([np.datetime64(pd.to_datetime(items[k]['day'], format='%m_%d_%Y').date()) for k in tr])
        sources = {items[k]['source'] for k in tr}
        for cap in ca + kt + ut:
            date = np.datetime64(pd.to_datetime(items[cap]['day'], format='%m_%d_%Y').date())
            scores[cap] = {'A': float((1 - flow.predict_proba(arrays[cap]).max(axis=1)).mean()),
                           'B': float(1 - models['B'].predict_proba([b[cap]])[0].max()),
                           'C': float(1 - models['C'].predict_proba([c[cap]])[0].max()),
                           'volume': float(len(arrays[cap])),
                           'metadata': float(min(abs((dates - date).astype('timedelta64[D]').astype(int))) + 10 * (items[cap]['source'] not in sources))}
        y = np.r_[np.zeros(len(kt)), np.ones(len(ut))]
        result = {'train': len(tr), 'calibration': len(ca), 'known_test': len(kt), 'unknown_test': len(ut),
                  'train_flow_count': int(sum(map(len, sample))), 'feature_dimensions': {'A': len(cfg['features']), 'B': len(b[tr[0]]), 'C': len(c[tr[0]])}, 'methods': {}}
        for method in ('A', 'B', 'C', 'volume', 'metadata'):
            val = np.array([scores[k][method] for k in kt + ut])
            threshold = cutoff([scores[k][method] for k in ca], cfg['target_calibration_fpr'])
            matched = [(u, k) for u in ut for k in kt if items[u]['source'] == items[k]['source'] and items[u]['day'] == items[k]['day']]
            result['methods'][method] = {'auc': float(roc_auc_score(y, val)), 'threshold': threshold,
                'false_positives': int(sum(scores[k][method] > threshold for k in kt)),
                'detections': int(sum(scores[k][method] > threshold for k in ut)),
                'matched_pairs': len(matched), 'matched_auc': float(np.mean([(scores[u][method] > scores[k][method]) + 0.5 * (scores[u][method] == scores[k][method]) for u, k in matched])) if matched else None}
        # Paired pseudo-label permutations within each held-out known family.
        controls[family] = {}
        for fam in sorted({items[k]['family'] for k in kt}):
            ids = [k for k in kt if items[k]['family'] == fam]
            if len(ids) < 2:
                continue
            vals = {m: [] for m in ('A', 'B', 'C')}
            for _ in range(cfg['negative_control_repetitions']):
                perm = rng.permutation(len(ids)); labels = np.zeros(len(ids)); labels[perm[:len(ids)//2]] = 1
                for method in vals:
                    vals[method].append(float(roc_auc_score(labels, [scores[k][method] for k in ids])))
            controls[family][fam] = {m: {'min': min(v), 'median': float(np.median(v)), 'max': max(v), 'draws': v} for m, v in vals.items()}
        for role, ids in [('calibration', ca), ('known_test', kt), ('unknown_test', ut)]:
            for cap in ids:
                rows.append({'holdout': family, 'role': role, 'capture': cap, 'family': items[cap]['family'],
                             'source': items[cap]['source'], 'day': items[cap]['day'], 'flows': len(arrays[cap]), **scores[cap]})
        results[family] = result
        print(family, {m: round(result['methods'][m]['auc'], 3) for m in ('A', 'B', 'C', 'volume', 'metadata')}, flush=True)
    output = {'families': results, 'negative_controls': controls, 'empty_captures': empty,
              'macro_auc': {m: float(np.mean([r['methods'][m]['auc'] for r in results.values()])) for m in ('A', 'B', 'C', 'volume', 'metadata')},
              'manifest_sha256': sha(manifest_path), 'config_sha256': sha(CONFIG)}
    out.mkdir(parents=True, exist_ok=False)
    (out / 'summary.json').write_text(json.dumps(output, indent=2) + '\n')
    pd.DataFrame(rows).to_csv(out / 'scores.csv', index=False)
    print('macro:', output['macro_auc'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--output', required=True)
    r = sub.add_parser('run'); r.add_argument('--manifest', required=True); r.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare(args.output) if args.action == 'prepare' else run(args.manifest, args.output)
