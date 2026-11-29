"""Summarize M4 engineering runs (retraining arms) for the evidence folder: correctness checks across cells and the
retraining costs. Reads run records and cell files only; changes nothing.

Checks:
- every cell verified, one workload and one initial model per (matrix, workload);
- determinism: repeats of the same arm (differing only in run.repeat) have identical update decisions, model-version
  sequences and prediction digests;
- B2r used exactly the realized attempted-update count of the matched B3 cell;
- B0 / B1 cells reproduce reference M3 cells byte for byte (--reference-b0 / --reference-b1, optional).

    python -m experiments.m4_engineering_summary --results results/bench/m4-* --out SUMMARY.json
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

FILES = ('predictions.npy', 'max_probability.npy', 'row_uid.npy')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decisions(run):
    return [(e['after_batch'], e['action'], e['training_rows'], bool(e.get('deployed')), e.get('model_version_after'))
            for e in run['adaptation']['update_log']]


def same_files(a, b, names):
    return {n: (Path(a, n).exists() and Path(b, n).exists() and sha(Path(a, n)) == sha(Path(b, n))) for n in names}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', nargs='+', required=True)
    p.add_argument('--reference-b0'), p.add_argument('--reference-b1'), p.add_argument('--out', required=True)
    a = p.parse_args()
    runs = {}
    for root in a.results:
        for path in sorted(Path(root).glob('*/run.json')):
            runs[path.parent] = json.loads(path.read_text())
    out = {'cells': len(runs), 'not_verified': [str(d) for d, r in runs.items() if not r['status']['verified']],
           'states': defaultdict(int)}
    for r in runs.values():
        out['states'][f"{r['status']['state']}{'' if r['status']['verified'] else ' (unverified)'}"] += 1
    groups = defaultdict(list)
    for d, r in runs.items():
        axes = {k: v for k, v in r['cell']['axes'].items() if k != 'run.repeat'}
        groups[(r['cell']['matrix'], json.dumps(axes, sort_keys=True))].append((d, r))
    out['determinism'] = []
    for (matrix, axes), members in sorted(groups.items()):
        done = [(d, r) for d, r in members if r['status']['verified']]
        if len(done) < 2:
            continue
        digests = {r['correctness']['trace']['prediction_digest'] for _, r in done}
        entry = {'matrix': matrix, 'axes': json.loads(axes), 'repeats': len(done),
                 'prediction_digest_identical': len(digests) == 1}
        if done[0][1]['cell']['components']['retraining']['enabled']:
            entry['decisions_identical'] = len({json.dumps(decisions(r)) for _, r in done}) == 1
            entry['psi_identical'] = len({(r['adaptation']['drift'] or {}).get('psi_sha256')
                                          if isinstance(r['adaptation']['drift'], dict) else None for _, r in done}) == 1
        out['determinism'].append(entry)
    out['inputs_shared'] = {}
    by_workload = defaultdict(set)
    for r in runs.values():
        if r['status']['verified']:
            w = r['reproducibility']['workload']['workload_id']
            by_workload[(r['cell']['matrix'], w)].add(r['reproducibility']['model']['sha256'])
    out['inputs_shared'] = {f'{m} {w[:12]}': len(models) == 1 for (m, w), models in by_workload.items()}
    out['b2r_matched'] = []
    for d, r in runs.items():
        if r['cell']['arm'] != 'B2r' or not r['status']['verified']:
            continue
        policy = r['adaptation']['policy']['random_matched']
        source = d.parent / policy['matched_from']['cell_id'] / 'run.json'
        b3 = json.loads(source.read_text())
        out['b2r_matched'].append({'cell': d.name, 'count': policy['count'],
                                   'b3_attempted': b3['adaptation']['update_opportunities']['updates_attempted'],
                                   'equal': policy['count'] == b3['adaptation']['update_opportunities']['updates_attempted'],
                                   'positions': policy['batches']})
    out['reference_equivalence'] = []
    for arm, ref in (('B0', a.reference_b0), ('B1', a.reference_b1)):
        if not ref:
            continue
        names = FILES + (('psi.npy', 'drift_events.jsonl') if arm == 'B1' else ())
        for d, r in runs.items():
            if r['cell']['arm'] == arm and r['status']['verified'] and \
                    r['reproducibility']['workload']['workload_id'] == json.loads(Path(ref, 'run.json').read_text())[
                        'reproducibility']['workload']['workload_id']:
                files = same_files(d, ref, names)
                trace = [json.loads(x) for x in Path(d, 'events.jsonl').read_text().splitlines()]
                ref_trace = [json.loads(x) for x in Path(ref, 'events.jsonl').read_text().splitlines()]
                key = lambda e: [e['t'], e['segment'], e['rows'], e['phase'], e['prediction_sha256'], e.get('signals')]
                out['reference_equivalence'].append({'cell': str(d), 'reference': ref, 'files_equal': files,
                                                     'trace_equal': [key(e) for e in trace] == [key(e) for e in ref_trace]})
    out['arms'] = []
    for d, r in sorted(runs.items(), key=lambda x: (x[1]['cell']['matrix'], x[1]['cell']['arm'], str(x[0]))):
        if not r['status']['verified'] and r['status']['state'] == 'complete':
            continue
        row = {'matrix': r['cell']['matrix'], 'cell': d.name, 'arm': r['cell']['arm'], 'state': r['status']['state'],
               'axes': r['cell']['axes'], 'error': r['status']['error']}
        if r['status']['state'] == 'complete':
            online = r['online']
            row.update(throughput=online['throughput_flows_per_second'], latency_ms=online['latency_ms'],
                       critical_path_seconds=online['critical_path_seconds'],
                       peak_rss_mib=r['memory']['total_pipeline_peak_bytes'] / 2**20
                       if isinstance(r['memory']['total_pipeline_peak_bytes'], (int, float)) else None,
                       accuracy=r['quality']['evaluation_only']['accuracy'],
                       macro_f1=r['quality']['evaluation_only']['macro_f1'])
            ad = r['adaptation']
            if r['cell']['components']['retraining']['enabled']:
                row.update(summary=ad['update_opportunities'], decisions=decisions(r),
                           retraining_seconds=ad['retraining_seconds'], throughput_during=ad['throughput_during_retraining'],
                           memory=r['memory'].get('retraining'), label_store=r['memory']['label_store'],
                           labels_consumed=ad['labels_consumed'], admission=ad['drift_admission'],
                           recalibrations=[{k: x.get(k) for k in ('seconds', 'unc_hi_before', 'unc_hi')}
                                           | {'holdout_rate': (x.get('holdout_null_check') or {}).get('rate')}
                                           for x in ad['recalibrations']] if isinstance(ad['recalibrations'], list) else None,
                           vs_frozen={k: ad['quality']['vs_frozen'][k] for k in
                                      ('accuracy_difference', 'macro_f1_difference', 'flows_with_changed_prediction')}
                           if isinstance(ad.get('quality'), dict) and 'vs_frozen' in ad['quality'] else None,
                           update_costs=[{k: (e.get('costs') or {}).get(k) for k in
                                          ('materialize_seconds', 'validation_seconds', 'publish_seconds', 'swap_seconds',
                                           'budget_check_seconds', 'training_matrix_bytes')}
                                         | {'fit_seconds': e.get('seconds'), 'wall_seconds': e.get('wall_seconds'),
                                            'peak_rss_mib': (e.get('memory') or {}).get('sampled_peak_rss_bytes', 0) / 2**20,
                                            'rss_before_mib': (e.get('memory') or {}).get('rss_before_bytes', 0) / 2**20,
                                            'after_batch': e['after_batch'], 'action': e['action']}
                                         for e in ad['update_log'] if e.get('training_rows')])
        else:
            row['oom_killed'] = any(v.get('oom_killed') for v in r['status']['phases'].values())
            row['budget'] = r['cell']['axes'].get('execution.memory_budget_mib')
        out['arms'].append(row)
    out['states'] = dict(out['states'])
    Path(a.out).write_text(json.dumps(out, indent=1, default=str) + '\n')
    print(json.dumps({k: out[k] for k in ('cells', 'states', 'not_verified', 'determinism', 'inputs_shared',
                                          'b2r_matched', 'reference_equivalence')}, indent=1, default=str)[:6000])


if __name__ == '__main__':
    main()
