"""Validate and aggregate one single-instance C/Ck/Mt run, or audit the legacy two-host rehearsal.

New mode (one directory)::

    python3 experiments/aws-mantis-integration/compare.py results/aws-mantis-single-<run>

It requires every expected epoch, checks the pins and execution order, verifies that all arms produced the
same votes and that Ck/Mt produced byte-identical cells, then writes ``comparison.json`` and ``comparison.md``
with measured-only statistics. Warm-ups are kept in the evidence but excluded from the reported medians.

Legacy mode (two directories, for the preserved local rehearsal)::

    python3 experiments/aws-mantis-integration/compare.py --local-rehearsal A B
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.aws_mantis_integration_lib import (  # noqa: E402
    ConfigError, expected_epoch_path, expected_epochs, load_config, benchmark_settings,
    parse_metrics, parse_usage, sha256_file, read_json, stats, write_json_atomic,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _ratio(treatment, baseline):
    if treatment is None or baseline in (None, 0):
        return None
    return treatment / baseline


def _group(epochs, key):
    groups = {}
    for epoch in epochs:
        groups.setdefault(key(epoch), []).append(epoch)
    return groups


def _metric(epoch, path, default=None):
    value = epoch
    for part in path:
        try:
            value = value[part]
        except (KeyError, IndexError, TypeError):
            return default
    return value


def _summarise_arm(epochs):
    qps = [_metric(epoch, ('throughput_qps',)) for epoch in epochs]
    p50 = [_metric(epoch, ('batch_ms_p50_p95_p99', 0)) for epoch in epochs]
    p95 = [_metric(epoch, ('batch_ms_p50_p95_p99', 1)) for epoch in epochs]
    p99 = [_metric(epoch, ('batch_ms_p50_p95_p99', 2)) for epoch in epochs]
    rss = [_metric(epoch, ('worker_usage', 'peak_rss_kib')) for epoch in epochs]
    cpu = [_metric(epoch, ('worker_usage', 'cpu_percent')) for epoch in epochs]
    build = [_metric(epoch, ('index_build_ns',)) for epoch in epochs]
    start = [_metric(epoch, ('worker_start_to_port_s',)) for epoch in epochs]
    end = [_metric(epoch, ('end_to_end_ms',)) for epoch in epochs]
    request = [_metric(epoch, ('request_bytes',)) for epoch in epochs]
    response = [_metric(epoch, ('response_bytes',)) for epoch in epochs]
    index = [_metric(epoch, ('index_bytes',)) for epoch in epochs]
    return {
        'epochs': len(epochs),
        'index_open_ms': stats([e['index_open_ns']/1e6 for e in epochs if e['index_open_ns'] is not None]),
        'ready_worker_rss_mib': stats(e['worker_ready_rss_bytes']/2**20 for e in epochs),
        'coordinator_peak_rss_kib': stats(e['coordinator_usage']['peak_rss_kib'] for e in epochs),
        'coordinator_cpu_percent': stats(e['coordinator_usage']['cpu_percent'] for e in epochs),
        'throughput_qps': stats(qps),
        'batch_ms_p50': stats(p50),
        'batch_ms_p95': stats(p95),
        'batch_ms_p99': stats(p99),
        'peak_rss_kib': stats(rss),
        'cpu_percent': stats(cpu),
        'index_build_ms': stats([value / 1e6 if value is not None else None for value in build]),
        'worker_start_to_port_s': stats(start),
        'end_to_end_ms': stats(end),
        'request_bytes': stats(request),
        'response_bytes': stats(response),
        'index_bytes': stats(index),
        'epoch_wall_s': stats(e.get('epoch_wall_s') for e in epochs),
        'worker_cpu_seconds': stats(e['worker_usage']['user_s'] + e['worker_usage']['system_s'] for e in epochs),
        'coordinator_cpu_seconds': stats(e['coordinator_usage']['user_s'] + e['coordinator_usage']['system_s'] for e in epochs),
        'coordinator_codec_ms': stats((e['serialize_ns'] + e['deserialize_ns']) / 1e6 for e in epochs),
    }


def _order_summary(epochs):
    # check_run has already verified each slot against the regenerated, pinned schedule.
    cells = _group(epochs, lambda e: (e['feature_set'], e['k'], e['batch']))
    summary = {}
    for (fs, k, batch), cell in sorted(cells.items()):
        first = sorted((e for e in cell if e['order_position'] == 0), key=lambda e: e['rep'])
        summary[f'{fs}/k{k}-b{batch}'] = {'orders': [e['order'] for e in first]}
    return summary


def check_run(run_dir: Path, *, allow_incomplete: bool = False) -> dict:
    run_dir = run_dir.resolve()
    run = read_json(run_dir / 'run.json')
    require(run.get('schema_version') == 1, 'unsupported run schema')
    if run.get('status') != 'completed' and not allow_incomplete:
        raise ValueError(f'run status is {run.get("status")!r}, not completed; pass --allow-incomplete to audit partial evidence')
    config_file = run_dir / 'config.yaml'
    config = load_config(config_file)
    require(sha256_file(config_file) == run['config_sha256'], 'config file pin mismatch')
    require(sha256_file(run_dir / 'artifacts/flow_distributed') == run['binary_sha256'], 'binary artifact pin mismatch')
    require(run['settings'] == benchmark_settings(config), 'settings differ from approved matrix')
    require(run['packages'] == {fs: config['packages'][fs+'_sha256'] for fs in config['benchmark']['feature_sets']}, 'package pins differ from configuration')
    expected = expected_epochs(config)
    for epoch in expected:
        epoch['run_id'] = run['run_id']
    require(expected == run['expected_epochs'], 'incomplete or incorrect matrix/order')
    require(expected, 'run has no expected epochs')
    require(run.get('binary_sha256'), 'run has no binary pin')
    require(run.get('config_sha256'), 'run has no config pin')
    packages = run.get('packages') or {}
    verified = []
    for epoch in expected:
        path = expected_epoch_path(run_dir, epoch)
        result_path = path / 'verified.json'
        if allow_incomplete and run['status'] != 'completed' and not result_path.is_file():
            continue
        require(result_path.is_file(), f'missing verified epoch: {path}')
        result = read_json(result_path)
        require(result.get('status') == 'verified', f'{path}: not verified')
        require(result.get('epoch_id') == epoch['epoch_id'], f'{path}: epoch id mismatch')
        for key in ('feature_set', 'arm', 'k', 'batch', 'phase', 'rep', 'order', 'order_position', 'run_id', 'workers', 'mode'):
            require(result.get(key) == epoch[key], f'{path}: {key} mismatch')
        require(result['source_commit'] == run['source_commit'], 'source commit mismatch')
        require(result['queries'] == config['benchmark']['query_rows'], 'query count mismatch')
        require(result.get('oracle_mismatches') == 0, f'{path}: oracle mismatch')
        require(result.get('package_sha256') == packages.get(epoch['feature_set']), f'{path}: package pin mismatch')
        require(result.get('binary_sha256') == run['binary_sha256'], f'{path}: binary pin mismatch')
        require(result.get('config_sha256') == run['config_sha256'], f'{path}: config pin mismatch')
        for name in ('metrics.txt', 'worker.usage', 'coordinator.usage'):
            require((path / name).is_file(), f'{path}: missing {name}')
        raw = parse_metrics(path / 'metrics.txt')
        require(raw == result['metrics'] and raw['backend'] == epoch['arm'] and
                raw['queries'] == result['queries'] and raw['throughput_qps'] == result['throughput_qps'],
                f'{path}: raw metrics mismatch')
        for role in ('worker', 'coordinator'):
            require(parse_usage(path / f'{role}.usage') == result[f'{role}_usage'], f'{path}: usage mismatch')
        require(all(len(result[key]) == 64 for key in ('vote_sha256', 'cells_sha256')), 'missing output digest')
        require(result['worker_cpu'] == run['cpu_affinity']['worker'] and
                result['coordinator_cpu'] == run['cpu_affinity']['coordinator'], 'CPU pin mismatch')
        require(result['throughput_qps'] > 0 and len(result['batch_ms_p50_p95_p99']) == 3, 'invalid timing')
        verified.append(result)

    # No unexpected epoch directories: the run record and the evidence must describe the same matrix.
    epoch_root = run_dir / 'epochs'
    on_disk = {path.relative_to(run_dir).as_posix() for path in epoch_root.rglob('verified.json')}
    expected_paths = {(expected_epoch_path(run_dir, epoch).relative_to(run_dir) / 'verified.json').as_posix()
                      for epoch in expected}
    extra = on_disk - expected_paths
    require(not extra, f'unexpected epoch evidence: {sorted(extra)}')

    if run['status'] != 'completed':
        raise ValueError(f"{run['status']}: {len(verified)}/{len(expected)} verified; incomplete runs cannot be compared")

    measured = [result for result in verified if result['phase'] == 'measured']
    warmups = [result for result in verified if result['phase'] == 'warmup']
    require(measured, 'run has no measured epochs')
    order_summary = _order_summary(measured)

    expected_arms = set((run.get('settings') or {}).get('arms') or ('C', 'Ck', 'Mt'))
    require(expected_arms <= {'C', 'Ck', 'Mt'}, f'unsupported arm set {sorted(expected_arms)}')
    # Same workload, same answers. Ck and Mt must also export byte-identical cells.
    cells = _group(verified, lambda e: (e['feature_set'], e['k'], e['batch'], e['phase'], e['rep']))
    for key, group in sorted(cells.items()):
        by_arm = {epoch['arm']: epoch for epoch in group}
        require(set(by_arm) == expected_arms, f'{key}: expected {sorted(expected_arms)}')
        votes = {epoch['vote_sha256'] for epoch in group}
        require(len(votes) == 1, f'{key}: arms disagree on votes')
        if {'Ck', 'Mt'} <= expected_arms:
            require(by_arm['Ck']['cells_sha256'] == by_arm['Mt']['cells_sha256'],
                    f'{key}: Ck and Mt cells differ')
    require(len({epoch['queries'] for epoch in verified}) == 1, 'query count varied across epochs')
    require(len({epoch['workers'] for epoch in verified}) == 1, 'worker count varied across epochs')
    require(len({epoch['worker_cpu'] for epoch in measured}) == 1, 'worker CPU allocation varied')
    require(len({epoch['coordinator_cpu'] for epoch in measured}) == 1, 'coordinator CPU allocation varied')

    by_feature = {}
    for (feature_set, k, batch), cell in sorted(_group(measured, lambda e: (e['feature_set'], e['k'], e['batch'])).items()):
        by_arm = {}
        for arm in sorted(expected_arms):
            arm_epochs = [epoch for epoch in cell if epoch['arm'] == arm]
            require(arm_epochs, f'{feature_set}: no measured epochs for {arm}')
            by_arm[arm] = _summarise_arm(arm_epochs)
        comparisons = {}
        for name, treatment, baseline in (('Mt_vs_Ck', 'Mt', 'Ck'), ('Mt_vs_C', 'Mt', 'C'),
                                          ('Ck_vs_C', 'Ck', 'C')):
            if treatment not in by_arm or baseline not in by_arm:
                continue
            treat = by_arm[treatment]
            base = by_arm[baseline]
            comparisons[name] = {
                'throughput_qps_ratio': _ratio(treat['throughput_qps']['median'],
                                               base['throughput_qps']['median']),
                'batch_ms_p50_ratio': _ratio(treat['batch_ms_p50']['median'],
                                             base['batch_ms_p50']['median']),
                'end_to_end_ms_ratio': _ratio(treat['end_to_end_ms']['median'],
                                              base['end_to_end_ms']['median']),
                'index_build_ms_ratio': _ratio(treat['index_build_ms']['median'],
                                               base['index_build_ms']['median']),
                'peak_rss_kib_ratio': _ratio(treat['peak_rss_kib']['median'],
                                             base['peak_rss_kib']['median']),
            }
        by_feature[f'{feature_set}/k{k}-b{batch}'] = {'arms': by_arm, 'comparisons': comparisons}
    warmup_summary = {}
    for feature_set in sorted({epoch['feature_set'] for epoch in warmups}):
        warmup_summary[feature_set] = {
            arm: _summarise_arm([epoch for epoch in warmups
                                 if epoch['feature_set'] == feature_set and epoch['arm'] == arm])
            for arm in sorted(expected_arms)
            if any(epoch['feature_set'] == feature_set and epoch['arm'] == arm for epoch in warmups)
        }
    return {
        'schema_version': 1,
        'run_id': run.get('run_id'),
        'status': run.get('status'),
        'source_commit': run.get('source_commit'),
        'binary_sha256': run.get('binary_sha256'),
        'config_sha256': run.get('config_sha256'),
        'packages': packages,
        'host': run.get('host'),
        'settings': run.get('settings'),
        'cgroup_peak_bytes': run.get('cgroup_peak_bytes'),
        'benchmark_wall_s': run.get('benchmark_wall_s'),
        'cost_envelope': run.get('estimate'),
        'epochs': {
            'total': len(verified),
            'warmup': len(warmups),
            'measured': len(measured),
            'expected': len(expected),
        },
        'by_cell': by_feature,
        'warmups': warmup_summary,
        'order': order_summary,
        'checks': {
            'all_expected_epochs': True,
            'pins_consistent': True,
            'oracle_exact': True,
            'votes_equal': True,
            'ck_mt_cells_equal': True,
            'order_balanced': True,
        },
    }


def _fmt(value, digits=3):
    if value is None:
        return '–'
    return f'{value:.{digits}f}'


def render_markdown(report: dict) -> str:
    host = report.get('host') or {}
    instance = host.get('instance') or {}
    lines = [
        f"# Mantis single-instance benchmark: {report.get('run_id')}",
        '',
        f"- Source commit: `{report.get('source_commit')}`",
        f"- Binary SHA-256: `{report.get('binary_sha256')}`",
        f"- Config SHA-256: `{report.get('config_sha256')}`",
        f"- Packages: " + ', '.join(f'{key} `{value}`' for key, value in sorted((report.get('packages') or {}).items())),
        f"- Instance: `{instance.get('instanceId', 'local')}` / `{instance.get('instanceType', 'local')}`",
        f"- Epochs: {report['epochs']['measured']} measured + {report['epochs']['warmup']} warm-up "
        f"({report['epochs']['total']}/{report['epochs']['expected']} verified)",
        '',
        '## Measured throughput and latency (warm-ups excluded)',
        '',
        '| Feature set | Arm | n | QPS median | QPS min–max | P50 ms | P95 ms | P99 ms | Peak RSS MiB | CPU % | Index build ms | Start to port s |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for feature_set, data in sorted(report['by_cell'].items()):
        for arm, arm_data in sorted(data['arms'].items()):
            qps = arm_data['throughput_qps']
            p50 = arm_data['batch_ms_p50']
            p95 = arm_data['batch_ms_p95']
            p99 = arm_data['batch_ms_p99']
            rss = arm_data['peak_rss_kib']
            cpu = arm_data['cpu_percent']
            build = arm_data['index_build_ms']
            start = arm_data['worker_start_to_port_s']
            lines.append(
                f"| {feature_set} | {arm} | {arm_data['epochs']} | {_fmt(qps['median'])} | "
                f"{_fmt(qps['min'])}–{_fmt(qps['max'])} | {_fmt(p50['median'])} | {_fmt(p95['median'])} | "
                f"{_fmt(p99['median'])} | {_fmt((rss['median'] or 0) / 1024, 1) if rss['median'] is not None else '–'} | "
                f"{_fmt(cpu['median'], 1)} | {_fmt(build['median'])} | {_fmt(start['median'], 3)} |")
    lines += ['', '## Memory, index loading and loopback traffic (measured medians)', '',
              '| Cell | Arm | Index bytes | Open ms | Ready worker MiB | Coordinator peak KiB | Request bytes | Response bytes |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for cell, data in sorted(report['by_cell'].items()):
        for arm, metrics in sorted(data['arms'].items()):
            row = [_fmt(metrics[field]['median']) for field in ('index_bytes', 'index_open_ms',
                   'ready_worker_rss_mib', 'coordinator_peak_rss_kib', 'request_bytes', 'response_bytes')]
            lines.append('| ' + ' | '.join([cell, arm, *row]) + ' |')
    lines += ['', f"Benchmark elapsed: {_fmt(report['benchmark_wall_s'])} s. "
              f"Benchmark cgroup peak: {report['cgroup_peak_bytes']} bytes. "
              f"Estimated infrastructure at runtime ceiling: ${report['cost_envelope']['total_usd']:.3f}.",
              '', '## Within-cell comparisons (ratios of medians; >1 QPS is better, <1 latency is better)', '',
              '| Feature set | Comparison | QPS ratio | P50 ratio | End-to-end ratio | Build ratio | RSS ratio |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for feature_set, data in sorted(report['by_cell'].items()):
        for name, comparison in sorted(data['comparisons'].items()):
            lines.append(
                f"| {feature_set} | {name} | {_fmt(comparison['throughput_qps_ratio'])} | "
                f"{_fmt(comparison['batch_ms_p50_ratio'])} | {_fmt(comparison['end_to_end_ms_ratio'])} | "
                f"{_fmt(comparison['index_build_ms_ratio'])} | {_fmt(comparison['peak_rss_kib_ratio'])} |")
    lines += ['', '## Execution order', '',
              'The configured rotation advances one position per repetition.',
              '', '| Cell | Measured orders |', '| --- | --- |']
    for cell, order in sorted(report['order'].items()):
        lines.append(f"| {cell} | {'; '.join(order['orders'])} |")
    lines += ['', '## Checks', '']
    for name, passed in report['checks'].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'}: {name}")
    lines += ['', 'Warm-up epochs are retained in the evidence but excluded from every statistic above. '
              'The measurement is a single-instance, single-worker loopback experiment; it does not establish '
              'multi-worker scaling or a cross-instance performance claim.', '']
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Legacy two-host rehearsal audit. Kept so the preserved local evidence remains
# checkable; new runs use the single-instance path above.
# ---------------------------------------------------------------------------


def read(path):
    return json.loads(path.read_text())


def check_ec2_pair(a, b):
    ids = [read(host / 'instance.json') for host in (a, b)]
    require(ids[0]['instanceId'] != ids[1]['instanceId'], 'expected two distinct hosts')
    for key in ('instanceType', 'architecture', 'imageId', 'availabilityZone'):
        require(ids[0][key] == ids[1][key], f'host mismatch: {key}')
    for name in ('commit', 'kernel'):
        require((a / name).read_text() == (b / name).read_text(), f'host mismatch: {name}')
    cpu = [dict(line.split(':', 1) for line in (h / 'lscpu.txt').read_text().splitlines() if ':' in line)
           for h in (a, b)]
    for key in ('Architecture', 'CPU(s)', 'Model name', 'Flags'):
        require(cpu[0][key].strip() == cpu[1][key].strip(), f'CPU mismatch: {key}')
    require((a / 'affinity.txt').read_text().split(':')[-1] == (b / 'affinity.txt').read_text().split(':')[-1],
            'CPU affinity mismatch')


def check_epochs(a, b):
    pins = set()
    for k in (1, 10):
        for batch in (200, 1):
            for rep in ('warmup', 1, 2, 3):
                results = []
                for host, arm in ((a, 'C'), (a, 'Ck'), (b, 'Mt')):
                    r = read(host / f'{arm}-{k}-{batch}-{rep}' / 'verified.json')
                    require((r['arm'], r['k'], r['batch'], r['mode'], r['oracle_mismatches']) ==
                            (arm, k, batch, 'heap', 0), 'wrong or unverified epoch')
                    pins.add((r['package_sha256'], r['binary_sha256']))
                    results.append(r)
                require(len({r['vote_sha256'] for r in results}) == 1, 'vote disagreement')
                require(results[1]['cells_sha256'] == results[2]['cells_sha256'], 'Ck/Mt cell disagreement')
    require(len(pins) == 1, 'package or executable varied across epochs')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths', nargs='+', type=Path, help='one new run directory, or two legacy host directories')
    p.add_argument('--local-rehearsal', action='store_true', help='legacy mode: check epoch evidence only')
    p.add_argument('--legacy-pair', action='store_true', help='explicitly select the old two-host audit')
    p.add_argument('--allow-incomplete', action='store_true', help='audit a partial single-instance run')
    p.add_argument('--json', type=Path, help='comparison JSON output (default: RUN_DIR/comparison.json)')
    p.add_argument('--markdown', type=Path, help='comparison Markdown output (default: RUN_DIR/comparison.md)')
    args = p.parse_args()
    if len(args.paths) == 1:
        report = check_run(args.paths[0], allow_incomplete=args.allow_incomplete)
        json_path = args.json or args.paths[0] / 'comparison.json'
        markdown_path = args.markdown or args.paths[0] / 'comparison.md'
        write_json_atomic(json_path, report)
        markdown_path.write_text(render_markdown(report))
        for feature_set, data in sorted(report['by_cell'].items()):
            print(f'Feature set {feature_set}:')
            for arm, arm_data in sorted(data['arms'].items()):
                qps = arm_data['throughput_qps']['median']
                print(f'  {arm:>2}: {arm_data["epochs"]} measured epochs, median {qps:.3f} q/s')
            for name, comparison in sorted(data['comparisons'].items()):
                print(f'  {name}: QPS ratio {comparison["throughput_qps_ratio"]:.3f}')
        print(f'Verified {report["epochs"]["total"]} epochs ({report["epochs"]["measured"]} measured, '
              f'{report["epochs"]["warmup"]} warm-up).')
        print(f'Wrote {json_path} and {markdown_path}.')
        return
    if len(args.paths) == 2 and (args.local_rehearsal or args.legacy_pair):
        a, b = args.paths
        if not args.local_rehearsal:
            check_ec2_pair(a, b)
        check_epochs(a, b)
        print('Verified 48 epochs; exclude warmups.')
        if args.local_rehearsal:
            print('Local rehearsal only; host equivalence not evaluated.')
        else:
            print('Confirm EBS configuration against the owner inventory.')
        return
    p.error('give one new run directory, or two directories with --local-rehearsal/--legacy-pair')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, ConfigError, OSError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        sys.exit(2)
