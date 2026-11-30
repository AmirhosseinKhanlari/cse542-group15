"""AWS cost table for the final evaluation (estimate from instance lifetimes and the launch-record prices).

Lifetimes come from CloudTrail (`RunInstances` / `TerminateInstances`, us-east-2, 90-day history). If an instance has no
terminate event (instance-initiated shutdown), the coordinator's deployment `finished_at` + 2 min is used and flagged.
Hourly prices are each launch record's `estimate.instances[].hourly_usd`: on-demand compute + root gp3 volume + public
IPv4 (AWS Pricing API, us-east-2, read 2026-11-29). S3 staging/request costs of the Spark rerun come from run.json
`store_input`. Billing is under the Free plan credits; this is an estimate, not an invoice.

    python -m experiments.final_costs --collection results/final-evaluation/collected --out results/final-evaluation/tables
"""
import argparse
import csv
import datetime as dt
import json
import subprocess
from collections import defaultdict
from pathlib import Path


def cloudtrail(event, start):
    out, token = [], None
    while True:
        cmd = ['aws', 'cloudtrail', 'lookup-events', '--lookup-attributes', f'AttributeKey=EventName,AttributeValue={event}',
               '--start-time', start, '--max-results', '50', '--output', 'json']
        if token:
            cmd += ['--next-token', token]
        page = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
        out += page.get('Events', [])
        token = page.get('NextToken')
        if not token:
            return out


def parse(ts):
    return dt.datetime.fromisoformat(str(ts).replace('Z', '+00:00'))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--collection', default='results/final-evaluation/collected')
    ap.add_argument('--records', default='results/aws-runner')
    ap.add_argument('--start', default='2026-11-30T02:30:00Z')
    ap.add_argument('--runs', default='final-*', help='glob of run ids under --records (reproductions: run002-*)')
    ap.add_argument('--out', default='results/final-evaluation/tables')
    ap.add_argument('--ended', action='append', default=[], metavar='RUN_ID=ISO_TIME',
                    help='end time for a deployment that was never collected (no finished_at) and whose instances shut '
                         'down from inside; use an upper bound from evidence (console log) and record it in the progress log')
    a = ap.parse_args(argv)
    ended = {k: parse(v) for k, _, v in (spec.partition('=') for spec in a.ended)}
    launched, terminated = {}, {}
    for e in cloudtrail('RunInstances', a.start):
        ev = json.loads(e['CloudTrailEvent'])
        for item in ((ev.get('responseElements') or {}).get('instancesSet') or {}).get('items', []):
            tags = {t['key']: t['value'] for t in (item.get('tagSet') or {}).get('items', [])}
            launched[item['instanceId']] = {'time': parse(ev['eventTime']), 'type': item.get('instanceType'),
                                            'run': tags.get('RunId'), 'role': tags.get('Role')}
    for e in cloudtrail('TerminateInstances', a.start):
        ev = json.loads(e['CloudTrailEvent'])
        for item in ((ev.get('responseElements') or {}).get('instancesSet') or {}).get('items', []):
            t = parse(ev['eventTime'])
            terminated[item['instanceId']] = min(t, terminated.get(item['instanceId'], t))
    rows, per_run = [], defaultdict(lambda: {'instances': 0, 'node_hours': 0.0, 'usd': 0.0, 'flagged': 0})
    for rec_dir in sorted(Path(a.records).glob(f'{a.runs}/launch.json')):
        launch = json.loads(rec_dir.read_text())
        run = launch['run_id']
        prices = {}
        for i in launch['estimate']['instances']:
            prices[(i['role'], i.get('worker_id'))] = i['hourly_usd']
        col = Path(a.collection) / run / 'collection.json'
        finished = (json.loads(col.read_text()).get('deployment_terminal') or {}).get('finished_at') if col.exists() else None
        ids = [(i.get('instance_id'), i) for i in launch.get('instances_launched', launch.get('instances', []))]
        cands = [(iid, info) for iid, info in launched.items() if info['run'] == run]
        for iid, info in cands:
            end = terminated.get(iid)
            flag = None
            if end is None and run in ended:
                end, flag = ended[run], 'no terminate event, never collected: --ended upper bound (console evidence)'
            if end is None:
                end = parse(finished) + dt.timedelta(minutes=2) if finished else dt.datetime.now(dt.timezone.utc)
                flag = 'no terminate event: deployment finished_at + 2 min' if finished else 'still running at build time'
            hours = (end - info['time']).total_seconds() / 3600
            hourly = next((v for (role, wid), v in prices.items() if role == info['role']), None)
            usd = hours * hourly if hourly else None
            rows.append({'run_id': run, 'instance_id': iid, 'role': info['role'], 'instance_type': info['type'],
                         'launched_utc': info['time'].isoformat(), 'terminated_utc': end.isoformat(),
                         'hours': round(hours, 4), 'hourly_usd': hourly, 'usd_estimate': round(usd, 4) if usd else None,
                         'note': flag})
            agg = per_run[run]
            agg['instances'] += 1
            agg['node_hours'] += hours
            agg['usd'] += usd or 0
            agg['flagged'] += bool(flag)
            agg['max_cost_usd'] = launch['estimate']['max_cost_usd']
    summary = [{'run_id': r, 'instances': v['instances'], 'node_hours': round(v['node_hours'], 3),
                'usd_estimate': round(v['usd'], 3), 'max_cost_usd': v.get('max_cost_usd'),
                'instances_without_terminate_event': v['flagged']} for r, v in sorted(per_run.items())]
    s3 = []
    for rj in Path(a.collection).glob(f'{a.runs}/attempts/B1d-*/*/results/*/run.json'):
        si = ((json.loads(rj.read_text()).get('adaptation') or {}).get('drift') or {}).get('aggregation', {}).get('store_input') or {}
        if si.get('staging'):
            s3.append({'run_id': rj.parts[-7], 'cell': rj.parent.name, 'staged_files': si['staging']['files'],
                       'staged_bytes': si['staging']['bytes'], 'staging_s': si['staging']['seconds'],
                       'put_cost_usd_estimate': si['staging']['put_cost_usd_estimate'],
                       'get_cost_usd_estimate': si.get('get_cost_usd_estimate')})
    total = {'run_id': 'TOTAL', 'instances': sum(x['instances'] for x in summary),
             'node_hours': round(sum(x['node_hours'] for x in summary), 3),
             'usd_estimate': round(sum(x['usd_estimate'] for x in summary) + sum(x['put_cost_usd_estimate'] +
                                                                                  (x['get_cost_usd_estimate'] or 0) for x in s3), 3),
             'max_cost_usd': 35.0, 'instances_without_terminate_event': sum(x['instances_without_terminate_event'] for x in summary)}
    out = Path(a.out) / 'summary'
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (('aws_costs_instances.csv', rows), ('aws_costs.csv', summary + [total]), ('aws_costs_s3.csv', s3)):
        keys = list(data[0]) if data else ['run_id']
        with open(out / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, restval='NA')
            w.writeheader()
            for r in data:
                w.writerow({k: 'NA' if r.get(k) is None else r[k] for k in keys})
    print(json.dumps({'instances': len(rows), 'total': total}, indent=1, default=str))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
