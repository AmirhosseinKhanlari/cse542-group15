"""Freeze P18–P28 from the training group and verified pilot arrays. See README.md for invocation."""
import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from analyze_pilot import load
from hsim import ROOT, SEED, guard
from hsim.analysis import analyze
from hsim.combine import KNOTS, P_CLIP, Combiner, extras_for, select_tau
from hsim.data import load_group
from hsim.external import build_reference_min_cap, inject_variants, lift_by_tau, pooled_outer, sha256_file
from hsim.lift import permute_labels
from hsim.metrics import matched_threshold, rate, threshold_for_fpr
from hsim.reference import Quantizer, build_reference
from hsim.sessions import TIMES_REF, capture_times, exclusion_matrix
from hsim.similarity import RustBackend
from pipeline.app_groups import AppGroups
from pipeline.classifier import BaselineClassifier
from pipeline.partitioning import FEATURE_COLUMNS

PILOT = EXP / 'evidence/pilot_20261128'
GROUPS = ROOT / 'splits/app_groups_v3.json'
PRIMARY = 'capped_ii'
MASKED = 'capped_ii_w120'


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=1, allow_nan=False) + '\n')


def verified_folds(run, manifest, labels):
    hashes = {name: digest for digest, name in
              (line.split() for line in (PILOT / 'fold_arrays.sha256').read_text().splitlines())}
    expected = {f"{fold['name']}.npz" for fold in manifest['folds']}
    actual = {p.name: sha256_file(p) for p in (run / 'folds').glob('*.npz')}
    if len(expected) != 25 or actual != hashes or set(hashes) != expected:
        raise ValueError('pilot fold inventory or checksum mismatch')
    if sha256_file(run / 'manifest.json') != sha256_file(PILOT / 'manifest.json'):
        raise ValueError('pilot app codebook or settings changed')
    folds, _ = load(run)
    outer = np.array(manifest['outer_fold_of_app'])
    for spec in manifest['folds']:
        name = spec['name']
        o = int(name[1])
        train = outer != o
        query = ~train
        if 'i' in name:
            inner = np.array(manifest['inner_fold_of_app'][str(o)])
            query = train & (inner == int(name[3]))
            train = train & ~query
        arr = folds[name]
        if not (len(arr['app']) == spec['queries']
                and np.array_equal(np.unique(arr['app']), np.flatnonzero(query))
                and np.array_equal(labels[arr['app']], arr['y'])):
            raise ValueError(f'{name}: unexpected held-out training apps or labels')
        for variant in ('capped', 'uncapped'):
            refs = arr[f'{variant}_ref_apps']
            if not (np.array_equal(refs, np.flatnonzero(train))
                    and np.array_equal(labels[refs], arr[f'{variant}_ref_labels'])):
                raise ValueError(f'{name}: unexpected training reference or labels')
    return folds, hashes


def freeze_models(rows):
    p, y, w = rows['p'], rows['y'], rows['w']
    tau, _ = select_tau(p, y, w, rows['g'], rows['L'])
    models, params, scores = {}, {}, {'RF': p}
    for k in range(3):
        name = f'M{k}'
        extras = extras_for(k, rows['Sg'], rows['L'][tau])
        model = Combiner().fit(p, extras, y, w)
        models[name] = model
        params[name] = {'coef': model.model.coef_.tolist(), 'intercept': model.model.intercept_.tolist(),
                        'mean': model.mu.tolist() if k else [], 'sd': model.sd.tolist() if k else []}
        scores[name] = model.predict(p, extras)
    target = rate(y, p > .5, w, 0)
    return models, {'tau': tau, 'parameters': params, 't_prime': matched_threshold(y, w, p, scores['M2'])[0],
                    'target_fpr': target, 'matched_fpr': {k: threshold_for_fpr(y, s, w, target)
                                                          for k, s in scores.items()}}


def freeze_permutation(rows, full_labels, index):
    rng = np.random.default_rng([SEED, index])
    folds = rows['per_fold']
    shuffled = [permute_labels(f['lab'], f['el'], rng) for f in folds]
    labels = permute_labels(full_labels, np.ones(len(full_labels), bool), rng)
    L = lift_by_tau(folds, shuffled)
    p, y, w = rows['p'], rows['y'], rows['w']
    tau, _ = select_tau(p, y, w, rows['g'], L)
    model = Combiner().fit(p, extras_for(2, L=L[tau]), y, w)
    return {'tau': tau, 'model': model, 'ref_labels': labels}


def pilot_stage(run, out, m, labels, mask):
    # Both float64 variant matrices total ~180 MiB; analyze adds 11 hit matrices per fold.
    guard(.6)
    folds, hashes = verified_folds(run, m, labels)
    inject_variants(folds, mask)
    reports = json.loads((PILOT / 'analysis_summary.json').read_text())
    variants = {}
    for variant in (PRIMARY, MASKED, 'uncapped'):
        if variant != 'uncapped':
            print(f'Nested pilot: {variant}', flush=True)
            report = analyze(folds, variant, permutations=100, bootstrap=1000)
            # The complete pilot report can include undefined rescue ratios (as in the original).
            joblib.dump(report, out / f'nested_{variant}.joblib')
            reports[variant] = report
        rows = pooled_outer(folds, variant)
        if len(rows['p']) != 10000:
            raise ValueError('expected exactly 10,000 cross-fitted outer rows')
        models, variants[variant] = freeze_models(rows)
        joblib.dump(models, out / f'models_{variant}.joblib')
        if variant == PRIMARY:
            perms = [freeze_permutation(rows, labels, i) for i in range(100)]
            joblib.dump(perms, out / 'permutations.joblib')
            taus = [v['tau'] for v in perms]
        del rows
    summary = {}
    for v in ('capped', 'uncapped', PRIMARY, MASKED):
        r = reports[v]
        summary[v] = {k: {'delta': r['observed_deltas'][k], 'ci95': r['bootstrap_ci95'][k]}
                      for k in ('M1-M0:pr_auc', 'M2-M0:log_loss', 'M2-M0:pr_auc')}
        summary[v]['nested_tau'] = r['tau']
        if 'permutation' in r:
            summary[v]['permutation'] = r['permutation']
    write_json(out / 'pilot_recompute.json', summary)
    return variants, taus, hashes


def references(data, binary, out, ids, labels):
    guard(1.0)
    flows, groups = load_group(data, GROUPS, 'training')
    if not (len(flows) == 485936 and flows.app_ids == ids and set(ids) == groups.training
            and np.array_equal(np.unique(flows.app), np.arange(len(ids)))
            and np.array_equal(flows.app_label, labels) and flows.X.dtype == np.float32):
        raise ValueError('unexpected training flow population, labels or features')
    q = Quantizer.fit(flows.X)
    joblib.dump(q, out / 'quantizer.joblib')
    bins = q.transform(flows.X)
    backend = RustBackend(binary, out / 'indices', 'plain', 'tokens')
    sizes = {}
    for v in (PRIMARY, 'uncapped'):
        args = (bins, flows.app, labels, ids)
        ref = build_reference_min_cap(*args) if v == PRIMARY else build_reference(*args, capped=False)
        if not (np.array_equal(ref.apps, np.arange(len(ids))) and (np.diff(ref.bounds) > 0).all()
                and np.array_equal(ref.labels, labels)):
            raise ValueError(f'{v}: index does not represent exactly the 579 training apps')
        backend.build(ref, q.counts, v)
        sizes[v] = {'rows': ref.n_rows, 'cap': ref.cap}
    return sizes


def verify_rf(path, groups):
    guard(1.5)
    saved = joblib.load(path)
    groups.check_model(saved)
    if not (type(saved) is BaselineClassifier and type(saved.model) is RandomForestClassifier
            and saved.model.n_estimators == len(saved.model.estimators_) == 100 and saved.model.random_state == 42
            and saved.training_rows == 485936 and list(saved.feature_names) == list(FEATURE_COLUMNS)
            and saved.model.n_features_in_ == len(FEATURE_COLUMNS) == 57):
        raise ValueError('saved RF does not match P20')
    probe = pd.DataFrame([np.arange(57) + .25], columns=FEATURE_COLUMNS)
    raw = saved._features(probe.iloc[:, ::-1])
    if raw.dtype != np.float32 or not np.array_equal(raw, probe.to_numpy(np.float32)):
        raise ValueError('saved RF preprocessing is not raw float32 in feature order')
    return {'sha256': sha256_file(path), 'class': type(saved).__name__, 'estimator': type(saved.model).__name__,
            'params': saved.model.get_params(), 'feature_names': list(saved.feature_names),
            'preprocessing': 'raw float32, ordered by feature_names', 'training_rows': saved.training_rows,
            'app_partition_signature': saved.app_partition_signature}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('data', 'rf', 'rust-bin', 'pilot', 'out'):
        parser.add_argument('--' + flag, required=True, type=Path)
    a = parser.parse_args()
    guard(.5)
    m = json.loads((PILOT / 'manifest.json').read_text())
    ids, labels = m['app_ids'], np.array(m['app_label'], dtype=np.int8)
    groups = AppGroups.load(GROUPS)
    if not (ids == sorted(groups.training) and len(ids) == 579
            and np.array_equal(labels, [groups.apps[i][1] for i in ids])):
        raise ValueError('pilot codebook differs from the training group')
    if (sklearn.__version__ != '1.7.2' or sha256_file(a.rust_bin) != m['rust_bin_sha256']
            or sha256_file(GROUPS) != m['groups_sha256']):
        raise ValueError('sklearn, Rust binary or app groups differ from the pilot')
    groups.check_dataset(a.data)
    times, times_sha = capture_times()
    session = a.out / 'session'
    session_json = json.loads((session / 'session_overlap.json').read_text())
    if times_sha != session_json['times_sha256']:
        raise ValueError('session tables use different capture metadata')
    mask = exclusion_matrix(ids, ids, times, 120)
    # Exclusive directory creation prevents concurrent writers and reuse of partial results.
    out = a.out / 'artifacts'
    if (a.out / 'freeze_manifest.json').exists():
        raise FileExistsError('already frozen; use a new output directory')
    out.mkdir()
    np.save(out / 'excluded_w120.npy', mask)
    write_json(out / 'reference_apps.json', {'app_ids': ids, 'labels': labels.tolist()})
    code = [*sorted((EXP / 'hsim').glob('*.py')), Path(__file__).resolve(), EXP / 'scripts/session_overlap.py',
            EXP / 'scripts/analyze_pilot.py', ROOT / 'drift_detection/drift_psi.py',
            *(ROOT / 'pipeline' / f for f in ('app_groups.py', 'classifier.py', 'partitioning.py', 'reserve.py'))]
    git = lambda *args: subprocess.check_output(['git', *args], cwd=ROOT, text=True).rstrip()
    status = git('status', '--porcelain')
    manifest = {'git_head': git('rev-parse', 'HEAD'), 'git_dirty': bool(status), 'git_status': status,
                'code_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in code},
                'python': platform.python_version(), 'sklearn': sklearn.__version__, 'numpy': np.__version__,
                'data_sha256': groups.dataset_sha256, 'groups_sha256': m['groups_sha256'],
                'rust_bin_sha256': m['rust_bin_sha256'], 'seed': SEED, 'alpha': 1, 'decision_threshold': .5,
                'spline': {'degree': 3, 'knots': KNOTS.ravel().tolist(), 'p_clip': P_CLIP,
                           'extrapolation': 'constant', 'include_bias': True},
                'logistic': {'C': 1., 'solver': 'lbfgs', 'max_iter': 5000},
                'session_mask': {'minutes': 120, 'rule': session_json['rule'], 'prior': 'all fold reference apps',
                                 'source': TIMES_REF, 'source_sha256': times_sha},
                'endpoints': {'sequence': ['M1-M0:pr_auc', 'M2-M0:log_loss'], 'alpha': .05,
                              'SESOI': [.005, -.002], 'SESOI_selected_after_pilot': True,
                              'bootstrap': '1000 within-class package-cluster draws, percentile 95% CI'},
                'pilot_evidence_sha256': {p: sha256_file(PILOT / p) for p in
                                          ('manifest.json', 'fold_arrays.sha256', 'analysis_summary.json')}}
    with threadpool_limits(limits=1):
        variants, taus, hashes = pilot_stage(a.pilot, out, m, labels, mask)
    manifest.update(variants=variants, permutation_taus=taus, pilot_fold_sha256=hashes)
    print('Building training-only references', flush=True)
    manifest['references'] = references(a.data, a.rust_bin, out, ids, labels)
    print('Verifying saved RF', flush=True)
    manifest['rf'] = verify_rf(a.rf, groups)
    files = [*sorted(out.rglob('*')), session / 'session_overlap.json', session / 'session_overlap.md']
    manifest['file_sha256'] = {str(p.relative_to(a.out)): sha256_file(p) for p in files if p.is_file()}
    tmp = a.out / 'freeze_manifest.json.tmp'
    write_json(tmp, manifest)
    tmp.rename(a.out / 'freeze_manifest.json')
    print(f"Frozen: {sha256_file(a.out / 'freeze_manifest.json')}")


if __name__ == '__main__':
    main()
