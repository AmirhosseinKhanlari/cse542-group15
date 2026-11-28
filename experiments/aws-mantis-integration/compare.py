"""Audit the two collected EC2 result directories before admitting a paired result."""
import argparse
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def check_ec2_pair(a, b):
    ids = [read(host/'instance.json') for host in (a, b)]
    require(ids[0]['instanceId'] != ids[1]['instanceId'], 'expected two distinct hosts')
    for key in ('instanceType', 'architecture', 'imageId', 'availabilityZone'):
        require(ids[0][key] == ids[1][key], f'host mismatch: {key}')
    for name in ('commit', 'kernel'):
        require((a/name).read_text() == (b/name).read_text(), f'host mismatch: {name}')
    # lscpu includes dynamic frequencies; compare only fixed CPU properties.
    cpu = [dict(line.split(':', 1) for line in (h/'lscpu.txt').read_text().splitlines() if ':' in line)
           for h in (a, b)]
    for key in ('Architecture', 'CPU(s)', 'Model name', 'Flags'):
        require(cpu[0][key].strip() == cpu[1][key].strip(), f'CPU mismatch: {key}')
    require((a/'affinity.txt').read_text().split(':')[-1] == (b/'affinity.txt').read_text().split(':')[-1],
            'CPU affinity mismatch')


def check_epochs(a, b):
    pins = set()
    for k in (1, 10):
        for batch in (200, 1):
            for rep in ('warmup', 1, 2, 3):
                results = []
                for host, arm in ((a, 'C'), (a, 'Ck'), (b, 'Mt')):
                    r = read(host/f'{arm}-{k}-{batch}-{rep}'/'verified.json')
                    require((r['arm'], r['k'], r['batch'], r['mode'], r['oracle_mismatches']) ==
                            (arm, k, batch, 'heap', 0), 'wrong or unverified epoch')
                    pins.add((r['package_sha256'], r['binary_sha256']))
                    results.append(r)
                require(len({r['vote_sha256'] for r in results}) == 1, 'vote disagreement')
                require(results[1]['cells_sha256'] == results[2]['cells_sha256'], 'Ck/Mt cell disagreement')
    require(len(pins) == 1, 'package or executable varied across epochs')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('machine_a', type=Path)
    p.add_argument('machine_b', type=Path)
    p.add_argument('--local-rehearsal', action='store_true', help='check epoch evidence only, without EC2 metadata')
    args = p.parse_args()
    if not args.local_rehearsal:
        check_ec2_pair(args.machine_a, args.machine_b)
    check_epochs(args.machine_a, args.machine_b)
    print('Verified 48 epochs; exclude warmups.')
    if args.local_rehearsal:
        print('Local rehearsal only; host equivalence not evaluated.')
    else:
        print('Confirm EBS configuration against the owner inventory.')


if __name__ == '__main__':
    main()
