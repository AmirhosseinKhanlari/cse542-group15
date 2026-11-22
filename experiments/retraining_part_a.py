"""E2 Part A: why did full retraining barely improve Selfmite detection? (Selfmite retraining ladder)

Design: docs/plans/research-assessment-final.md, Sections 5.2-5.7. Preregistration and commands:
docs/developer/retraining-part-a.md. Settings: configs/retraining_part_a.yaml; preregistered populations:
splits/e2_part_a_populations.json (written by `prepare`).

Subcommands:
- `prepare --output POPULATIONS`: builds the preregistered populations from the data and the v2
  per-capture metadata, without fitting anything: the reserve benign captures (N0), the Benign2017 half H1
  kept for Part C, the benign evaluation set E_b, the known-family side-effect captures, the mass-matched
  control weights, the within-capture blocks and the CL benign sample. Writes a new JSON file.
- `run --output DIR`: refuses unless the config and populations files are committed and unchanged (the
  preregistration lock; `--allow-unlocked` only for dry runs, recorded as unlocked). Re-derives the
  populations and checks they equal the file, fits every preregistered arm once on this machine, scores every
  replay flow with each arm, and writes an atomic snapshot: predictions.npz (P(adware) per arm per replay
  flow), masks.npz (every evaluation and twin mask), arms.json, summary.json and report.md.
- `report DIR`: recomputes every readout and decision from a run's saved files.

All RF arms are full-data refits with the frozen forest's hyperparameters (100 trees, scikit-learn defaults)
and `sample_weight` on the added rows. Forest fits are deterministic per platform but differ between
platforms (Stage 0), so every arm is compared with its **seed-matched baseline refit (R0r) fitted on the same
machine in the same run**; the saved Linux-trained forest (R0) is reported only as a historical reference.
Recall is read off each model's ROC at FPR*, the first-seed baseline's realized false-positive rate at 0.20 on
E_b. The matched threshold uses evaluation labels: a diagnostic read-off, not a deployable cutoff. Everything is exploratory: replay has been examined before,
and Selfmite is one recording session, so flows are never treated as independent units (no flow-level CIs).
The final test is never read.
"""
import argparse
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from experiments.retraining_stage0 import auc, operating_point, rate_at

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO / 'configs' / 'retraining_part_a.yaml'
V2_SUMMARY_REF = 'origin/data-cleaning-v2:data-cleaning/output/per_app_summary.csv'


# ----- data --------------------------------------------------------------------------

@dataclass
class Replay:
    X: np.ndarray
    y: np.ndarray
    family: np.ndarray
    capture: np.ndarray
    identity: np.ndarray
    benign_set: np.ndarray
    t: np.ndarray              # flow start, seconds since the epoch (1-second resolution in the data)
    duration: np.ndarray       # seconds

    def __len__(self):
        return len(self.y)


def load_replay(groups, data, feature_names, batch_size=50000):
    """Replay flows with features, labels, metadata and timestamps, in `load_group`'s order."""
    import pandas as pd
    parts = {k: [] for k in ('X', 'y', 'family', 'capture', 'benign_set', 't')}
    for batch in groups.batches(data, 'replay', batch_size):
        parts['X'].append(batch.features.loc[:, list(feature_names)].to_numpy(dtype=np.float32))
        parts['y'].append(batch.labels.to_numpy(dtype=np.int8))
        meta = batch.metadata
        parts['family'].append(meta['family'].astype(str).to_numpy(object))
        parts['capture'].append(meta['app_id'].astype(str).to_numpy(object))
        parts['benign_set'].append(meta['benign_set'].astype(str).to_numpy(object))
        parts['t'].append(pd.to_datetime(meta['timestamp']).astype('int64').to_numpy() / 1e9)
    j = {k: np.concatenate(v) for k, v in parts.items()}
    duration = j['X'][:, list(feature_names).index('Flow Duration')].astype(np.float64) / 1e6
    identity = np.array([groups.identity(c) for c in j['capture']], dtype=object)
    return Replay(np.ascontiguousarray(j['X']), j['y'], j['family'], j['capture'], identity, j['benign_set'],
                  j['t'], duration)


def read_v2_summary(ref=V2_SUMMARY_REF):
    """{app_id: row} of the clock-fixed v2 per-capture summary (unmerged branch, read-only)."""
    import csv
    text = subprocess.run(['git', 'show', ref], cwd=REPO, capture_output=True, text=True, check=True).stdout
    return {row['app_id']: row for row in csv.DictReader(io.StringIO(text))}


def clock_seconds(text):
    from datetime import datetime, timezone
    return datetime.strptime(text, '%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()


# ----- populations (no fitting) ------------------------------------------------------

def assign_blocks(t, duration, start, reboot, *, block, guard, burst):
    """Within-capture blocks: a train / guard / test / guard cycle, restarted in each reboot phase.

    Phases: pre = [start, reboot), post = [reboot, ...). Returns (phase, train_ok, test_ok):
    - a train flow lies in a train block and its extent [t, t + duration] stays at least `guard` seconds
      away from every test block, on both sides (this also covers phase boundaries);
    - a test flow starts in a test block, excluding the first `burst` seconds after the reboot.
    """
    t, duration = np.asarray(t, float), np.asarray(duration, float)
    cycle = 2 * block + 2 * guard
    post = t >= reboot
    phase_start = np.where(post, reboot, start)
    pos = np.mod(t - phase_start, cycle)
    in_train, in_test = pos < block, (pos >= block + guard) & (pos < 2 * block + guard)
    end = max(float(t.max()), reboot) + cycle
    tests = []
    for ps, pe in ((start, reboot), (reboot, end)):
        k = 0
        while ps + k * cycle + block + guard < pe:
            lo = ps + k * cycle + block + guard
            tests.append((lo, min(lo + block, pe)))
            k += 1
    tests = np.array(tests)
    s, e = t, t + duration
    clear = np.ones(len(t), bool)
    for lo, hi in tests:
        clear &= (e <= lo - guard) | (s >= hi + guard)
    train_ok = in_train & clear
    test_ok = in_test & ~(post & (t < reboot + burst))
    return post.astype(np.int8), train_ok, test_ok


def prepare_populations(replay, train_y, groups, cfg, v2):
    """The preregistered populations, as plain JSON. Deterministic: same data and config, same output."""
    caps, ctl = cfg['captures'], cfg['controls']
    p = {'dataset_sha256': groups.dataset_sha256, 'app_groups': cfg['inputs']['app_groups'],
         'config_settings_sha256': settings_digest(cfg)}
    count = {c: int((replay.capture == c).sum()) for c in [*caps.values(), *ctl.values()]}
    benign = replay.y == 0
    # Part C half H1: replay Benign2017 packages, split in half by a seeded shuffle (kept out of E_b).
    b17_packages = sorted(set(replay.identity[benign & (replay.benign_set == 'Benign2017')]))
    order = np.random.default_rng(cfg['populations']['h1_seed']).permutation(len(b17_packages))
    h1_packages = sorted(b17_packages[i] for i in order[:len(b17_packages) // 2])
    h1_captures = sorted(set(replay.capture[benign & np.isin(replay.identity, h1_packages)]))
    # N0 reserve: benign captures outside H1, stratified by benign set, total flows within the range.
    spec = cfg['populations']['reserve']
    pools = {s: sorted(set(replay.capture[benign & (replay.benign_set == s) & ~np.isin(replay.capture, h1_captures)]))
             for s in spec['per_set']}
    flows = {c: int((replay.capture == c).sum()) for pool in pools.values() for c in pool}
    rng = np.random.default_rng(spec['seed'])
    for attempt in range(1, spec['max_attempts'] + 1):
        chosen = sorted(c for s, n in spec['per_set'].items() for c in rng.choice(pools[s], n, replace=False))
        total = sum(flows[c] for c in chosen)
        if spec['min_flows'] <= total <= spec['max_flows']:
            break
    else:
        raise ValueError('no reserve selection within the flow range')
    e_b = benign & ~np.isin(replay.capture, chosen) & ~np.isin(replay.capture, h1_captures)
    adware_caps = sorted(set(replay.capture[replay.y == 1]))
    unseen = set(groups.unseen_families)
    known = [c for c in adware_caps if replay.family[replay.capture == c][0] not in unseen and c not in ctl.values()]
    mass = count[caps['A']] * cfg['weights']['mass_reference_weight']
    blocks = {}
    for label, cap in caps.items():
        row = v2[cap]
        if int(row['timestamps_reordered']) != 0:
            raise ValueError(f'{cap}: clock-reordered capture; not allowed in within-capture arms')
        m = replay.capture == cap
        if replay.duration[m].max() > cfg['blocks']['guard_seconds']:
            raise ValueError(f'{cap}: a flow lasts longer than the guard band')
        reboot = clock_seconds(row['first_time']) + 60 * float(row['reboot_minute'])
        phase, train_ok, test_ok = assign_blocks(replay.t[m], replay.duration[m], float(replay.t[m].min()), reboot,
                                                 block=cfg['blocks']['block_seconds'],
                                                 guard=cfg['blocks']['guard_seconds'],
                                                 burst=cfg['blocks']['boot_burst_seconds'])
        blocks[label] = {'capture': cap, 'first_flow_v1': float(replay.t[m].min()), 'reboot_clock': reboot,
                         'reboot_source': {'v2_first_time': row['first_time'], 'reboot_minute': row['reboot_minute']},
                         'flows': int(m.sum()),
                         'pre': {'train': int((train_ok & (phase == 0)).sum()), 'test': int((test_ok & (phase == 0)).sum())},
                         'post': {'train': int((train_ok & (phase == 1)).sum()), 'test': int((test_ok & (phase == 1)).sum())}}
    benign_train = np.flatnonzero(train_y == 0)
    sample = np.sort(np.random.default_rng(cfg['cl']['sample_seed']).choice(
        benign_train, cfg['cl']['benign_training_sample'], replace=False))
    p.update({
        'captures': {k: {'id': v, 'flows': count[v]} for k, v in caps.items()},
        'controls': {k: {'id': v, 'flows': count[v], 'weight': mass / count[v]} for k, v in ctl.items()},
        'mass_reference': {'capture': 'A', 'weight': cfg['weights']['mass_reference_weight'], 'effective_rows': mass},
        'h1': {'packages': h1_packages, 'captures': h1_captures,
               'flows': int((benign & np.isin(replay.capture, h1_captures)).sum())},
        'n0_reserve': {'captures': chosen, 'flows': {c: flows[c] for c in chosen}, 'total_flows': total,
                       'attempt': attempt},
        'e_b': {'captures': int(len(set(replay.capture[e_b]))), 'flows': int(e_b.sum()),
                'by_set': {s: int((e_b & (replay.benign_set == s)).sum()) for s in sorted(set(replay.benign_set[e_b]))},
                'rows_sha256': rows_digest(np.flatnonzero(e_b))},
        'known_side_effect': {'captures': known, 'flows': int(np.isin(replay.capture, known).sum())},
        'blocks': blocks,
        'cl_benign_sample': {'rows': int(len(sample)), 'training_rows_sha256': rows_digest(sample)},
    })
    return p


def rows_digest(rows):
    return hashlib.sha256(np.asarray(rows, dtype=np.int64).tobytes()).hexdigest()


def settings_digest(cfg):
    keep = {k: cfg[k] for k in ('captures', 'controls', 'weights', 'blocks', 'populations', 'cl', 'seeds')}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()


# ----- masks and arms ----------------------------------------------------------------

def masks_from(replay, pop, cfg):
    """Every evaluation mask over replay rows, rebuilt from the populations file."""
    m = {}
    benign = replay.y == 0
    m['E_b'] = benign & ~np.isin(replay.capture, pop['n0_reserve']['captures']) & ~np.isin(replay.capture, pop['h1']['captures'])
    m['B17'] = m['E_b'] & (replay.benign_set == 'Benign2017')
    m['known16'] = np.isin(replay.capture, pop['known_side_effect']['captures']) & (replay.y == 1)
    m['N0'] = np.isin(replay.capture, pop['n0_reserve']['captures'])
    for k, ctl in pop['controls'].items():
        m[k] = replay.capture == ctl['id']
    for label, b in pop['blocks'].items():
        cap = replay.capture == b['capture']
        m[f'sel_{label}'] = cap
        phase, train_ok, test_ok = np.zeros(len(replay), np.int8), np.zeros(len(replay), bool), np.zeros(len(replay), bool)
        ph, tr, te = assign_blocks(replay.t[cap], replay.duration[cap], b['first_flow_v1'], b['reboot_clock'],
                                   block=cfg['blocks']['block_seconds'], guard=cfg['blocks']['guard_seconds'],
                                   burst=cfg['blocks']['boot_burst_seconds'])
        phase[cap], train_ok[cap], test_ok[cap] = ph, tr, te
        m[f'r4a_train_{label}'] = train_ok
        m[f'r4a_train_{label}_pre'] = train_ok & (phase == 0)
        m[f'r4a_test_{label}_pre'] = test_ok & (phase == 0)
        m[f'r4a_test_{label}_post'] = test_ok & (phase == 1)
        m[f'r4a_test_{label}'] = test_ok
        m[f'sel_{label}_pre'] = cap & (phase == 0)
        m[f'sel_{label}_post'] = cap & (phase == 1)
        rows = np.flatnonzero(cap)
        half = np.random.default_rng([cfg['seeds'][0], cfg['blocks']['leaky_split_salt'], ord(label)]).permutation(len(rows))
        train_half = np.zeros(len(replay), bool)
        train_half[rows[half[:len(rows) // 2]]] = True
        m[f'r4c_train_{label}'] = train_half
        m[f'r4c_test_{label}'] = cap & ~train_half
    return m


def plan_arms(cfg):
    """The preregistered arms. Each: name, family, kind, seed, additions [(mask, weight)], test sets."""
    seeds = cfg['seeds']
    w_cross, w_within, w_leaky = cfg['weights']['cross_capture'], cfg['weights']['within_capture'], cfg['weights']['leaky']
    arms = [{'name': 'R0', 'family': 'R0', 'kind': 'frozen', 'seed': None, 'additions': []}]
    for s in seeds:
        arms.append({'name': f'R0r_s{s}', 'family': 'R0r', 'kind': 'rf', 'seed': s, 'additions': []})
    for s in seeds:
        arms.append({'name': f'N0_s{s}', 'family': 'N0', 'kind': 'rf', 'seed': s, 'additions': [('N0', 1.0)]})
    for src, dst in (('A', 'B'), ('B', 'A')):
        for w in w_cross:
            for s in (seeds if w == max(w_cross) else seeds[:1]):
                arms.append({'name': f'R3_{src}to{dst}_w{w:g}_s{s}', 'family': f'R3_{src}to{dst}_w{w:g}', 'kind': 'rf',
                             'seed': s, 'additions': [(f'sel_{src}', float(w))], 'tests': [f'sel_{dst}']})
    for key in ('R5', 'R5p'):
        for s in seeds:
            arms.append({'name': f'{key}_s{s}', 'family': key, 'kind': 'rf', 'seed': s,
                         'additions': [(key, 'control')], 'tests': ['sel_A', 'sel_B']})
    for label in ('A', 'B'):
        for s in seeds:
            arms.append({'name': f'R4a_{label}_s{s}', 'family': f'R4a_{label}', 'kind': 'rf', 'seed': s,
                         'additions': [(f'r4a_train_{label}', float(w_within))],
                         'tests': [f'r4a_test_{label}_pre', f'r4a_test_{label}_post']})
        arms.append({'name': f'R4b_{label}_s{seeds[0]}', 'family': f'R4b_{label}', 'kind': 'rf', 'seed': seeds[0],
                     'additions': [(f'r4a_train_{label}_pre', float(w_within))], 'tests': [f'r4a_test_{label}_pre']})
        arms.append({'name': f'R4c_{label}_s{seeds[0]}', 'family': f'R4c_{label}', 'kind': 'rf', 'seed': seeds[0],
                     'additions': [(f'r4c_train_{label}', float(w_leaky))], 'tests': [f'r4c_test_{label}']})
    for learner in cfg['cl']['learners']:
        for label in ('A', 'B'):
            arms.append({'name': f'CL_{learner}_{label}', 'family': f'CL_{learner}_{label}', 'kind': f'cl_{learner}',
                         'seed': seeds[0], 'positives': f'r4a_train_{label}', 'tests': [f'r4a_test_{label}']})
        for src, dst in (('A', 'B'), ('B', 'A')):
            arms.append({'name': f'CL_{learner}_{src}to{dst}', 'family': f'CL_{learner}_{src}to{dst}',
                         'kind': f'cl_{learner}', 'seed': seeds[0], 'positives': f'sel_{src}', 'tests': [f'sel_{dst}']})
    return arms


def reference_tests():
    """Test sets every reference arm (R0, R0r, N0) is scored on."""
    out = []
    for label in ('A', 'B'):
        out += [f'sel_{label}', f'r4a_test_{label}_pre', f'r4a_test_{label}_post', f'r4a_test_{label}',
                f'r4c_test_{label}']
    return out


def addition_rows(arm, masks, pop):
    """[(row indices, weight)] of an RF arm's added replay rows."""
    out = []
    for mask, weight in arm['additions']:
        w = pop['controls'][mask]['weight'] if weight == 'control' else float(weight)
        out.append((np.flatnonzero(masks[mask]), w))
    return out


def twin_mask(X, test_mask, added_rows):
    """Test rows whose exact 57-feature vector occurs among the added rows."""
    if not len(added_rows):
        return np.zeros(len(test_mask), bool)
    added = {X[i].tobytes() for i in added_rows}
    out = np.zeros(len(test_mask), bool)
    for i in np.flatnonzero(test_mask):
        out[i] = X[i].tobytes() in added
    return out


# ----- fitting -----------------------------------------------------------------------

def fit_rf(template, train_X, train_y, extra, seed, n_jobs):
    from sklearn.base import clone
    model = clone(template).set_params(random_state=seed, n_jobs=n_jobs)
    if extra:
        X = np.concatenate([train_X] + [x for x, _, _ in extra])
        y = np.concatenate([train_y] + [y for _, y, _ in extra])
        w = np.concatenate([np.ones(len(train_y))] + [np.full(len(y), wt) for _, y, wt in extra])
        model.fit(X, y, sample_weight=w)
    else:
        model.fit(train_X, train_y)
    return model


def fit_cl(kind, pos_X, neg_X, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    X = np.concatenate([pos_X, neg_X])
    y = np.concatenate([np.ones(len(pos_X), np.int8), np.zeros(len(neg_X), np.int8)])
    if kind == 'cl_hgb':
        model = HistGradientBoostingClassifier(class_weight='balanced', random_state=seed)
    elif kind == 'cl_rf_msl5':
        model = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, class_weight='balanced',
                                       random_state=seed, n_jobs=-1)
    else:
        raise ValueError(f'unknown learner {kind}')
    return model.fit(X, y)


def score(model, X, n_jobs):
    from pipeline.update_strategies import forest_probability
    from sklearn.ensemble import RandomForestClassifier
    if isinstance(model, RandomForestClassifier):
        return forest_probability(model, X, n_jobs=n_jobs)[:, 1]           # float64, as in the update experiments
    return model.predict_proba(X)[:, 1].astype(np.float64)


# ----- analysis (from saved files only) ----------------------------------------------

def pauc(pos, neg, max_fpr):
    from sklearn.metrics import roc_auc_score
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    return float(roc_auc_score(y, np.concatenate([pos, neg]), max_fpr=max_fpr))


BASELINE = 'R0r'              # primary comparator: fresh refits on this machine, matched by seed
HISTORICAL = 'R0'             # the saved frozen forest (fitted on Linux x86_64): historical reference only


def baseline_for(arm, seeds):
    """The seed-matched baseline refit of an arm (single-seed and seedless arms use the first seed)."""
    seed = arm.get('seed')
    return f"{BASELINE}_s{seed if seed in seeds else seeds[0]}"


def readout(p, ref, hist, masks, test, twins, fpr_star, rules):
    """One arm (scores p) against its seed-matched baseline (ref) on one test set; positives are the test flows.

    `hist` is the historical Linux forest: its difference is reported, never used for a decision.
    """
    pos = masks[test]
    neg = masks['E_b']
    pt_arm = operating_point(p[pos], p[neg], fpr_star)
    pt_ref = operating_point(ref[pos], ref[neg], fpr_star)
    pt_hist = operating_point(hist[pos], hist[neg], fpr_star)
    out = {'flows': int(pos.sum()), 'recall_arm': pt_arm['recall'], 'recall_ref': pt_ref['recall'],
           'delta': pt_arm['recall'] - pt_ref['recall'],
           'delta_vs_historical_linux_r0': pt_arm['recall'] - pt_hist['recall']}
    nontwin = pos & ~twins
    out['twin_flows'] = int((pos & twins).sum())
    out['delta_nontwin'] = (rate_at(pt_arm, p, nontwin) - rate_at(pt_ref, ref, nontwin)) if nontwin.any() else None
    at10_arm = operating_point(p[pos], p[neg], rules['secondary_fpr'])
    at10_ref = operating_point(ref[pos], ref[neg], rules['secondary_fpr'])
    out['delta_at_secondary_fpr'] = at10_arm['recall'] - at10_ref['recall']
    out['recall_at_secondary_fpr'] = [at10_ref['recall'], at10_arm['recall']]
    out['pauc'] = [pauc(ref[pos], ref[neg], rules['pauc_max_fpr']), pauc(p[pos], p[neg], rules['pauc_max_fpr'])]
    out['auc'] = [auc(ref[pos], ref[neg]), auc(p[pos], p[neg])]
    out['b17_fpr'] = [rate_at(pt_ref, ref, masks['B17']), rate_at(pt_arm, p, masks['B17'])]
    out['b17_rise'] = out['b17_fpr'][1] - out['b17_fpr'][0]
    out['known_recall'] = [rate_at(pt_ref, ref, masks['known16']), rate_at(pt_arm, p, masks['known16'])]
    return out


def analyze(predictions, masks, arms, rules):
    """Readouts per arm and test set, noise bands, per-family summaries, decisions and outcomes.

    Every difference is against the seed-matched baseline refit fitted on the same machine. FPR* is the
    first-seed baseline's realized FPR on E_b at the decision threshold.
    """
    seeds = rules['seeds']
    first = f'{BASELINE}_s{seeds[0]}'
    hist = predictions[HISTORICAL]
    fpr_star = float(np.mean(predictions[first][masks['E_b']] > rules['decision_threshold']))
    per_arm = {}
    for arm in arms:
        if arm['family'] in ('R0', 'R0r', 'N0'):
            tests = reference_tests()
        else:
            tests = arm.get('tests') or reference_tests()
        # The baseline family is compared with the first-seed baseline (its seed spread); R0 likewise
        # (a cross-platform difference, descriptive only).
        ref_name = first if arm['family'] in ('R0', 'R0r') else baseline_for(arm, seeds)
        per_arm[arm['name']] = {test: readout(predictions[arm['name']], predictions[ref_name], hist, masks, test,
                                              masks.get(f"twin|{arm['name']}|{test}", np.zeros(len(hist), bool)),
                                              fpr_star, rules)
                                for test in tests}
        for r in per_arm[arm['name']].values():
            r['reference'] = ref_name
    noise = {}
    for test in reference_tests():
        deltas = [per_arm[a['name']][test]['delta'] for a in arms if a['family'] in ('R0r', 'N0')]
        noise[test] = {'deltas': deltas, 'range': max(deltas) - min(deltas)}
    families = {}
    for arm in arms:
        families.setdefault(arm['family'], {'arms': [], 'tests': {}})['arms'].append(arm['name'])
    for name, fam in families.items():
        for test in per_arm[fam['arms'][0]]:
            rows = [per_arm[a][test] for a in fam['arms']]

            def mean(key):
                vals = [r[key] for r in rows]
                return float(np.mean(vals)) if all(v is not None for v in vals) else None
            fam['tests'][test] = {
                'seeds': len(rows), 'delta': mean('delta'), 'delta_nontwin': mean('delta_nontwin'),
                'delta_at_secondary_fpr': mean('delta_at_secondary_fpr'), 'b17_rise': mean('b17_rise'),
                'known_delta': float(np.mean([r['known_recall'][1] - r['known_recall'][0] for r in rows])),
                'pauc': [float(np.mean([r['pauc'][0] for r in rows])), float(np.mean([r['pauc'][1] for r in rows]))],
                'delta_vs_historical_linux_r0': mean('delta_vs_historical_linux_r0'),
                'per_seed_delta': [r['delta'] for r in rows], 'flows': rows[0]['flows'],
                'twin_flows': rows[0]['twin_flows'], 'recall_ref': mean('recall_ref'), 'recall_arm': mean('recall_arm')}
    decisions = decide(families, noise, rules)
    return {'fpr_star': fpr_star, 'fpr_star_source': first, 'per_arm': per_arm, 'noise': noise,
            'families': families, 'decisions': decisions}


def effect_on(fam_test, noise, test, rules):
    """The four Part A effect conditions on one test set (seed-averaged, against seed-matched baselines)."""
    d, dn, rise = fam_test['delta'], fam_test['delta_nontwin'], fam_test['b17_rise']
    band = noise[test]['range']
    checks = {'delta_at_least_effect': d >= rules['effect_points'],
              'nontwin_at_least_effect': dn is not None and dn >= rules['effect_points'],
              'beyond_noise': d > rules['noise_multiple'] * band,
              'benign2017_guard': rise <= rules['benign2017_guard_points']}
    return {'effect': all(checks.values()), 'checks': checks, 'delta': d, 'noise_range': band}


def classify(r3_effect, r3_null, r5_gain, r5p_gain, r3_gain, r4a_effect, rf_null, cl_status, half):
    """The Part A outcome partition: at most one primary outcome, otherwise an explicit inconclusive reason.

    - R3 effect: exactly one of G (R5 >= half R3), S (R5 < half, R5' >= half), D (both < half).
    - R3 null: K if R4a has an effect; otherwise, if every RF arm is null, A (CL fails) or L (CL passes);
      anything else is inconclusive.
    - R3 neither effect nor null: inconclusive.
    """
    if r3_effect:
        if r5_gain >= half * r3_gain:
            return 'G: generic mass / leaf flip'
        if r5p_gain >= half * r3_gain:
            return 'S: session/environment lift'
        return 'D: dilution'
    if not r3_null:
        return 'inconclusive: R3 is neither an effect nor null'
    if r4a_effect:
        return 'K: capture-specific signal'
    if not rf_null:
        return 'inconclusive: R3 null but another RF arm (R5, R5p or R4a) is not null'
    if cl_status == 'fail':
        return 'A: flow-level ambiguity'
    if cl_status == 'pass':
        return 'L: learner limit (exploratory; another learner separates these flows)'
    return 'inconclusive: RF arms null, CL inconclusive'


def decide(families, noise, rules):
    def fam(name):
        return families.get(name, {'tests': {}})['tests']

    def both(name, tests):
        results = {t: effect_on(fam(name)[t], noise, t, rules) for t in tests if t in fam(name)}
        return {'effect': len(results) == len(tests) and all(r['effect'] for r in results.values()), 'tests': results}

    def gain(name, tests):
        vals = [fam(name)[t]['delta'] for t in tests if t in fam(name)]
        return float(np.mean(vals)) if vals else None

    def null(name, tests):
        vals = [fam(name)[t]['delta'] for t in tests if t in fam(name)]
        return bool(vals) and max(vals) < rules['null_points']

    w = f"w{max(rules['cross_capture_weights']):g}"
    r3 = {'AtoB': both(f'R3_AtoB_{w}', ['sel_B']), 'BtoA': both(f'R3_BtoA_{w}', ['sel_A'])}
    r3_effect = r3['AtoB']['effect'] and r3['BtoA']['effect']
    r3_gain = float(np.mean([gain(f'R3_AtoB_{w}', ['sel_B']), gain(f'R3_BtoA_{w}', ['sel_A'])]))
    r3_null = null(f'R3_AtoB_{w}', ['sel_B']) and null(f'R3_BtoA_{w}', ['sel_A'])
    r5, r5p = both('R5', ['sel_A', 'sel_B']), both('R5p', ['sel_A', 'sel_B'])
    r5_gain, r5p_gain = gain('R5', ['sel_A', 'sel_B']), gain('R5p', ['sel_A', 'sel_B'])
    r4a_tests = {l: [f'r4a_test_{l}_pre', f'r4a_test_{l}_post'] for l in ('A', 'B')}
    r4a = {l: both(f'R4a_{l}', t) for l, t in r4a_tests.items()}
    r4a_effect = all(v['effect'] for v in r4a.values())
    post_only = all(fam(f'R4a_{l}')[f'r4a_test_{l}_post']['delta'] >= rules['effect_points']
                    and fam(f'R4a_{l}')[f'r4a_test_{l}_pre']['delta'] < rules['effect_points'] for l in ('A', 'B'))
    r4c_gain = all(fam(f'R4c_{l}')[f'r4c_test_{l}']['delta'] >= rules['effect_points'] for l in ('A', 'B'))
    rf_null = (r3_null and null('R5', ['sel_A', 'sel_B']) and null('R5p', ['sel_A', 'sel_B'])
               and all(null(f'R4a_{l}', t) for l, t in r4a_tests.items()))
    cl = {}
    for learner in rules['cl_learners']:
        diffs = {l: fam(f'CL_{learner}_{l}')[f'r4a_test_{l}']['pauc'] for l in ('A', 'B')}
        gaps = {l: v[1] - v[0] for l, v in diffs.items()}
        status = ('pass' if all(g >= rules['cl_pass_points'] for g in gaps.values()) else
                  'fail' if all(g < rules['cl_fail_points'] for g in gaps.values()) else 'inconclusive')
        cl[learner] = {'pauc_gap_vs_baseline': gaps, 'status': status}
    statuses = [v['status'] for v in cl.values()]
    cl_status = 'pass' if 'pass' in statuses else 'fail' if all(s == 'fail' for s in statuses) else 'inconclusive'
    verdict = classify(r3_effect, r3_null, r5_gain, r5p_gain, r3_gain, r4a_effect, rf_null, cl_status,
                       rules['comparable_fraction'])
    flags = []
    if post_only:
        flags.append('boot-burst artifact: R4a gains only after the reboot')
    if r4c_gain and verdict.startswith('A'):
        flags.append('only the leaky R4c split gains')
    if r5p['effect'] and not r3_effect:
        flags.append("same-session control R5p has an effect although R3 does not")
    return {'R3': r3, 'R3_effect': r3_effect, 'R3_gain': r3_gain, 'R3_null': r3_null,
            'R5': r5, 'R5_gain': r5_gain, 'R5p': r5p, 'R5p_gain': r5p_gain,
            'R4a': r4a, 'R4a_effect': r4a_effect, 'R4a_post_only': post_only, 'R4c_gain_both': r4c_gain,
            'rf_arms_null': rf_null, 'CL': cl, 'CL_status': cl_status, 'verdict': verdict, 'flags': flags}


def _json_default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(f'not JSON serializable: {type(o)}')


def _p(x):
    return '–' if x is None else f'{100 * x:+.1f}'


def _r(x):
    return '–' if x is None else f'{100 * x:.1f}'


def report(summary):
    a = summary['analysis']
    d = a['decisions']
    lines = ['# E2 Part A: Selfmite retraining ladder', '',
             f"Locked preregistration: **{summary['locked']}**. Machine: {summary.get('machine', {}).get('platform', '?')}. "
             f"FPR* ({a['fpr_star_source']} on E_b at 0.20): {_r(a['fpr_star'])}%. Differences are arm minus its "
             'seed-matched baseline refit fitted on the same machine, in percentage points of recall at FPR*, averaged '
             'over seeds. The saved Linux forest (R0) is a historical reference only. Exploratory: one Selfmite '
             'session; no flow-level CIs.', '',
             f"**Verdict: {d['verdict']}**" + (f" (flags: {'; '.join(d['flags'])})" if d['flags'] else ''), '',
             '## Arm families', '',
             '| Family | Test set | Seeds | Flows (twins) | Recall at FPR*: baseline / arm | Δ | Δ non-twin | '
             'Noise range | Δ at FPR 0.10 | pAUC baseline / arm | Benign2017 FPR rise | Known-family Δ | '
             'Δ vs Linux R0 (historical) |', '|' + ' --- |' * 13]
    for name, fam in a['families'].items():
        for test, t in fam['tests'].items():
            band = a['noise'].get(test, {}).get('range')
            lines.append(f"| {name} | {test} | {t['seeds']} | {t['flows']:,} ({t['twin_flows']:,}) | "
                         f"{_r(t['recall_ref'])} / {_r(t['recall_arm'])} | {_p(t['delta'])} | {_p(t['delta_nontwin'])} | "
                         f"{_r(band) if band is not None else '–'} | {_p(t['delta_at_secondary_fpr'])} | "
                         f"{t['pauc'][0]:.3f} / {t['pauc'][1]:.3f} | {_p(t['b17_rise'])} | {_p(t['known_delta'])} | "
                         f"{_p(t['delta_vs_historical_linux_r0'])} |")
    rules = summary['rules']
    lines += ['', '## Decisions', '',
              f"- R3 (w={max(rules['cross_capture_weights']):g}): effect in both directions {d['R3_effect']}, "
              f"null {d['R3_null']}, mean gain {_p(d['R3_gain'])}",
              f"- R5 (Kemoge, different day): gain {_p(d['R5_gain'])}; effect on both captures {d['R5']['effect']}",
              f"- R5p (Shuanet, same morning): gain {_p(d['R5p_gain'])}; effect on both captures {d['R5p']['effect']}",
              f"- R4a: effect (both phases, both captures) {d['R4a_effect']}; post-reboot only {d['R4a_post_only']}",
              f"- R4c (leaky ceiling) gains >= effect size on both captures: {d['R4c_gain_both']}",
              f"- All RF arms null (every Δ < {_r(rules['null_points'])} pts): {d['rf_arms_null']}",
              f"- CL (exploratory ceiling): {d['CL_status']}; " + ', '.join(
                  f"{k}: {v['status']} (pAUC gap A {v['pauc_gap_vs_baseline']['A']:+.3f}, "
                  f"B {v['pauc_gap_vs_baseline']['B']:+.3f})" for k, v in d['CL'].items()),
              '', 'N0 is a benign perturbation (null) control, not a mass-matched malware control. R5 and R5p are '
              'mass-matched to A x 20 (69,000 effective rows): exact for A->B, 6.1% lighter than R3 B->A (73,500).']
    return '\n'.join(lines) + '\n'


# ----- lock and run ------------------------------------------------------------------

def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    base = yaml.safe_load((REPO / cfg['base']).read_text())
    cfg['inputs'] = base['inputs']
    cfg['decision_threshold'] = base['classifier']['decision_threshold']
    return cfg


def rules_from(cfg):
    return {**cfg['rules'], 'decision_threshold': cfg['decision_threshold'], 'seeds': cfg['seeds'],
            'cross_capture_weights': cfg['weights']['cross_capture'], 'cl_learners': cfg['cl']['learners']}


def lock_status(paths):
    """(locked, problems): every path tracked by Git and unchanged from HEAD."""
    problems = []
    for p in paths:
        rel = os.path.relpath(Path(p).resolve(), REPO)
        tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', rel], cwd=REPO, capture_output=True).returncode == 0
        if not tracked:
            problems.append(f'{rel} is not committed')
        elif subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', rel], cwd=REPO).returncode != 0:
            problems.append(f'{rel} has uncommitted changes')
    return not problems, problems


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def execute_arms(arms, train_X, train_y, replay, masks, pop, template, load_frozen, benign_sample, n_jobs,
                 log=print):
    """Fit and score every arm, one model in memory at a time. Adds twin masks to `masks`.

    Returns (predictions {arm: P(adware) for every replay row}, records [per-arm metadata])."""
    predictions, records = {}, []
    for arm in arms:
        t0 = time.perf_counter()
        record = {k: v for k, v in arm.items() if k != 'additions'}
        if arm['kind'] == 'frozen':
            model = load_frozen()
        elif arm['kind'] == 'rf':
            added = addition_rows(arm, masks, pop)
            extra = [(replay.X[rows], replay.y[rows], w) for rows, w in added]
            record['additions'] = [{'mask': m, 'rows': int(len(r)), 'weight': w}
                                   for (m, _), (r, w) in zip(arm['additions'], added)]
            model = fit_rf(template, train_X, train_y, extra, arm['seed'], n_jobs)
            rows = np.concatenate([r for r, _ in added]) if added else np.empty(0, int)
            for test in (arm.get('tests') or reference_tests()):
                masks[f"twin|{arm['name']}|{test}"] = twin_mask(replay.X, masks[test], rows)
        else:
            pos = np.flatnonzero(masks[arm['positives']])
            model = fit_cl(arm['kind'], replay.X[pos], train_X[benign_sample], arm['seed'])
            record['positives_rows'] = int(len(pos))
        fit_seconds = time.perf_counter() - t0
        predictions[arm['name']] = score(model, replay.X, n_jobs)
        record.update({'fit_seconds': fit_seconds,
                       'nodes': int(sum(e.tree_.node_count for e in getattr(model, 'estimators_', [])))})
        records.append(record)
        log(f"{arm['name']}: {fit_seconds:.1f}s")
        del model
    return predictions, records


def run(config_path, output, *, allow_unlocked=False, n_jobs=-1, check_only=False):
    from pipeline import snapshots
    from pipeline.app_groups import AppGroups
    from pipeline.update_strategies import BaseForest, load_group
    if os.environ.get('CSE542_ALLOW_FINAL_TEST'):
        raise SystemExit('refusing to run with CSE542_ALLOW_FINAL_TEST set')
    cfg = load_config(config_path)
    pop_path = REPO / cfg['populations_file']
    locked, problems = lock_status([config_path, pop_path])
    if not locked and not allow_unlocked:
        raise SystemExit('preregistration not locked: ' + '; '.join(problems))
    if cfg.get('populations_sha256') != file_sha(pop_path):
        raise SystemExit('populations file hash differs from configs populations_sha256')
    pop = json.loads(pop_path.read_text())
    if pop['config_settings_sha256'] != settings_digest(cfg):
        raise SystemExit('the config settings changed after the populations were prepared')
    started = time.perf_counter()
    output = Path(output) if output else None
    if output is not None and output.exists():
        raise SystemExit(f'{output} exists; choose a new output directory')
    groups = AppGroups.load(cfg['inputs']['app_groups'])
    groups.check_dataset(cfg['inputs']['data'])
    base = BaseForest(cfg['inputs']['model'])
    groups.check_model(base)
    names = base.feature_names
    train = load_group(groups, cfg['inputs']['data'], 'training', names)
    replay = load_replay(groups, cfg['inputs']['data'], names)
    rebuilt = prepare_populations(replay, train.y, groups, cfg, read_v2_summary())
    if json.dumps(rebuilt, sort_keys=True) != json.dumps(pop, sort_keys=True):
        raise SystemExit('populations rebuilt from the data differ from the preregistered file')
    masks = masks_from(replay, pop, cfg)
    if check_only:
        arms = plan_arms(cfg)
        print(f"check passed: locked={locked} {problems or ''}; populations rebuilt identically; "
              f"{len(arms)} arms ({sum(a['kind'] == 'rf' for a in arms)} full RF refits); "
              f"E_b {int(masks['E_b'].sum()):,} flows; machine {platform.machine()} ({os.cpu_count()} CPUs)")
        return None
    work = snapshots.begin(output)
    benign_sample = np.sort(np.random.default_rng(cfg['cl']['sample_seed']).choice(
        np.flatnonzero(train.y == 0), cfg['cl']['benign_training_sample'], replace=False))
    arms = plan_arms(cfg)
    predictions, records = execute_arms(arms, train.X, train.y, replay, masks, pop, base.template(), base.load,
                                        benign_sample, n_jobs)
    rules = rules_from(cfg)
    analysis = analyze(predictions, masks, arms, rules)
    np.savez_compressed(work / 'predictions.npz', **predictions)
    np.savez_compressed(work / 'masks.npz', **{k.replace('|', '__'): v for k, v in masks.items()})
    (work / 'arms.json').write_text(json.dumps(records, indent=1) + '\n')
    (work / 'populations.json').write_text(pop_path.read_text())
    (work / 'config.yaml').write_text(Path(config_path).read_text())
    summary = {'kind': 'E2 Part A (Selfmite retraining ladder); exploratory', 'locked': locked,
               'lock_problems': problems, 'rules': rules, 'analysis': analysis,
               'first_seed_baseline_equals_historical_linux_r0': bool(np.array_equal(predictions['R0'], predictions.get('R0r_s42'))),
               'machine': {'platform': platform.platform(), 'machine': platform.machine(), 'cpus': os.cpu_count()},
               'e1': 'exploratory: replay scores of every flow are saved',
               'runtime_seconds': time.perf_counter() - started}
    (work / 'summary.json').write_text(json.dumps(summary, indent=1, default=_json_default) + '\n')
    (work / 'report.md').write_text(report(summary))
    snapshots.finish(work, output, experiment='experiments.retraining_part_a',
                     configs={'config': config_path, 'populations': pop_path, 'base': REPO / cfg['base']},
                     resolved={'config': cfg}, seeds={'arms': cfg['seeds']},
                     inputs={'dataset': {'path': cfg['inputs']['data'], 'sha256': groups.dataset_sha256},
                             'model': {'path': cfg['inputs']['model'], 'sha256': base.sha256},
                             'populations': {'path': str(pop_path), 'sha256': file_sha(pop_path)}})
    print(report(summary), flush=True)
    return summary


def report_from(directory):
    directory = Path(directory)
    cfg = yaml.safe_load((directory / 'config.yaml').read_text())
    base = yaml.safe_load((REPO / cfg['base']).read_text())
    cfg['decision_threshold'] = base['classifier']['decision_threshold']
    with np.load(directory / 'predictions.npz') as p:
        predictions = {k: p[k] for k in p.files}
    with np.load(directory / 'masks.npz') as m:
        masks = {k.replace('__', '|'): m[k] for k in m.files}
    rules = rules_from(cfg)
    summary = json.loads((directory / 'summary.json').read_text())
    summary['analysis'] = analyze(predictions, masks, plan_arms(cfg), rules)
    return report(summary)


def prepare(config_path, output):
    from pipeline.app_groups import AppGroups
    from pipeline.update_strategies import BaseForest, load_group
    cfg = load_config(config_path)
    output = Path(output)
    if output.exists():
        raise SystemExit(f'{output} exists; populations are written once')
    groups = AppGroups.load(cfg['inputs']['app_groups'])
    groups.check_dataset(cfg['inputs']['data'])
    names = BaseForest(cfg['inputs']['model']).feature_names
    train_y = load_group(groups, cfg['inputs']['data'], 'training', names).y
    replay = load_replay(groups, cfg['inputs']['data'], names)
    pop = prepare_populations(replay, train_y, groups, cfg, read_v2_summary())
    output.write_text(json.dumps(pop, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in pop.items() if k not in ('h1',)}, indent=1, default=str))
    print(f'wrote {output}; sha256 {file_sha(output)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='write the preregistered populations (no fitting)')
    p.add_argument('--config', default=str(DEFAULT_CONFIG))
    p.add_argument('--output', required=True)
    r = sub.add_parser('run', help='fit and score every preregistered arm')
    r.add_argument('--config', default=str(DEFAULT_CONFIG))
    r.add_argument('--output', required=True)
    r.add_argument('--allow-unlocked', action='store_true', help='dry run without a committed preregistration')
    r.add_argument('--n-jobs', type=int, default=-1)
    c = sub.add_parser('check', help='lock, data and population checks only; fits nothing')
    c.add_argument('--config', default=str(DEFAULT_CONFIG))
    c.add_argument('--allow-unlocked', action='store_true')
    rep = sub.add_parser('report', help="recompute a run's readouts from its saved files")
    rep.add_argument('directory')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.config, args.output)
    elif args.command == 'run':
        run(args.config, args.output, allow_unlocked=args.allow_unlocked, n_jobs=args.n_jobs)
    elif args.command == 'check':
        run(args.config, None, allow_unlocked=args.allow_unlocked, check_only=True)
    else:
        print(report_from(args.directory), end='')


if __name__ == '__main__':
    main()
