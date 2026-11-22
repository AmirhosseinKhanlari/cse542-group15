"""Paired local timing on the original placeholder-label replay; no fit or score cache."""
import argparse
import gc
import json
import os
import runpy
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from experiments.update_comparison import save_plan
from pipeline import snapshots
from pipeline.app_groups import AppGroups
from pipeline.experiment_config import DEFAULT_UPDATE_CONFIG, load_update_config
from pipeline.mixed_windows import WindowSettings
from pipeline.provenance import REPO, file_sha256
from pipeline.update_strategies import BaseForest, build_plan, load_group, run_strategy
from pipeline.validation_gate import GatedRetrain


REFERENCE = '52c4f240455c8df5597f9f14cdb08b275cd8999a'
PLAN = Path('results/update_comparison_20261120_final/replay_plan.npz')
PLAN_HASH = '94eaae926fb196bd76c608b4c36272655e3c52a0357ee9ad82ba0204ddb775ab'


def fit_first_gate():
    """Load the exact historical gate in isolation, leaving the working tree untouched."""
    source = subprocess.check_output(['git', 'show', REFERENCE + ':pipeline/validation_gate.py'], cwd=REPO)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'fit_first.py'
        path.write_bytes(source)
        return runpy.run_path(str(path))['GatedRetrain']


def arm(gate, base, cfg, work, name):
    started = time.perf_counter()
    inputs = base['inputs']
    groups = AppGroups.load(inputs['app_groups'])
    groups.check_dataset(inputs['data'])
    forest = BaseForest(inputs['model'])
    groups.check_model(forest)
    train, replay = (load_group(groups, inputs['data'], key, forest.feature_names) for key in ('training', 'replay'))
    plan = build_plan(replay, WindowSettings.from_config(base), cfg['plan']['phases'],
                      unseen_families=sorted(groups.unseen_families), shifted_benign_sets=cfg['plan']['shifted_benign_sets'],
                      labels_per_batch=cfg['labels']['per_batch'], delay=cfg['labels']['delay_batches'], seed=base['seed'] + 6)
    saved = work / (name + '_plan.npz')
    save_plan(plan, replay, saved)
    with np.load(PLAN, allow_pickle=False) as expected, np.load(saved, allow_pickle=False) as actual:
        # The historical archive stores the batch offsets and delay, but not the derived release column.
        if (set(actual.files) != set(expected.files) | {'released_after_batch'}
                or any(not np.array_equal(expected[k], actual[k]) for k in expected)
                or not np.array_equal(actual['released_after_batch'], np.repeat(
                    np.arange(len(expected['phases'])) + int(expected['delay']), np.diff(expected['labelled_offsets'])))):
            raise ValueError('reconstructed replay plan differs from archived placeholder plan')
    strategy = gate(forest, n_jobs=cfg['strategies']['n_jobs'])
    probabilities = []
    rows, log, timing = run_strategy(strategy, plan, replay, train.X, train.y, threshold=base['classifier']['decision_threshold'],
                                     interval=cfg['schedule']['interval_batches'], probabilities=probabilities)
    wall = time.perf_counter() - started
    fits = sum(u['training_rows'] > 0 for u in log)
    return ({'opportunities': len(log), 'fits': fits, 'skips': len(log) - fits, 'training_seconds': timing['training_seconds'],
             'wall_seconds': wall, 'updates': log}, rows, np.concatenate(probabilities),
            {'model': forest.sha256, 'data': groups.dataset_sha256, 'app_groups': file_sha256(inputs['app_groups'])})


def run(output):
    if os.environ.get('CSE542_ALLOW_FINAL_TEST') or file_sha256(PLAN) != PLAN_HASH:
        raise ValueError('require the reserve guard and the original placeholder plan')
    base, cfg = load_update_config(DEFAULT_UPDATE_CONFIG)
    work = snapshots.begin(output)
    a, rows_a, pa, hashes = arm(fit_first_gate(), base, cfg, work, 'fit_first')
    gc.collect()
    b, rows_b, pb, hashes_b = arm(GatedRetrain, base, cfg, work, 'evidence_first')
    def decisions(result):
        return [(u['after_batch'], u['new_labels'], u['newest_labelled_batch'], u['consumed'], u['changed'],
                 {k: v for k, v in u['gate'].items() if k != 'candidate_training_rows'}) for u in result['updates']]
    if hashes != hashes_b or rows_a != rows_b or decisions(a) != decisions(b) or pa.tobytes() != pb.tobytes():
        raise AssertionError('inputs, decisions, batch records or probabilities differ')
    summary = {'fit_first': a, 'evidence_first': b, 'identical_decisions_and_batch_records': True,
               'identical_probabilities': len(pa), 'fit_first_commit': REFERENCE}
    (work / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    np.savez_compressed(work / 'predictions.npz', fit_first=pa, evidence_first=pb)
    inputs = {k: {'path': base['inputs'][k], 'sha256': v} for k, v in hashes.items()}
    inputs['placeholder_plan'] = {'path': str(PLAN), 'sha256': PLAN_HASH}
    snapshots.finish(work, output, experiment='experiments.evidence_precheck',
                     configs={'update': DEFAULT_UPDATE_CONFIG, 'base': cfg['base']}, resolved={'update': cfg, 'base': base},
                     seeds={'base': base['seed'], 'plan': base['seed'] + 6}, inputs=inputs)
    for label, result in [('fit-first', a), ('evidence-first', b)]:
        print(label, {k: v for k, v in result.items() if k != 'updates'}, flush=True)
    print(f'{len(pa)} identical probabilities; {len(rows_a)} identical batch records')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
