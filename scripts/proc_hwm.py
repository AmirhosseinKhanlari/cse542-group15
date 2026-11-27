#!/usr/bin/env python3
"""Record the kernel memory high-water mark of every process with a given executable name (Linux only).

Polls /proc every INTERVAL seconds and keeps, per PID, the largest VmHWM (the kernel's own peak resident set,
exact up to the last poll before the process exits) and VmRSS seen, with its command line. Writes JSON to OUT on
SIGTERM/SIGINT or when --until-pid exits. Measurement only: it does not touch the measured processes.

    scripts/proc_hwm.py --name flow_distributed --out hwm.json &   ...   kill %1
"""
import argparse
import json
import os
import signal
import sys
import time


def status_kib(pid):
    values = {}
    with open(f'/proc/{pid}/status') as f:
        for line in f:
            key, _, rest = line.partition(':')
            if key in ('VmHWM', 'VmRSS'):
                values[key] = int(rest.split()[0])
    return values


def scan(names, seen):
    for entry in os.listdir('/proc'):
        if not entry.isdigit():
            continue
        try:
            exe = os.path.basename(os.readlink(f'/proc/{entry}/exe'))
            if exe not in names:
                continue
            values = status_kib(entry)
            rec = seen.get(entry)
            if rec is None:
                with open(f'/proc/{entry}/cmdline', 'rb') as f:
                    cmd = f.read().split(b'\0')
                rec = seen[entry] = {'pid': int(entry), 'exe': exe, 'cmdline': [c.decode(errors='replace') for c in cmd if c],
                                     'first_seen_ns': time.time_ns(), 'vm_hwm_kib': 0, 'vm_rss_max_kib': 0}
            rec['last_seen_ns'] = time.time_ns()
            rec['vm_hwm_kib'] = max(rec['vm_hwm_kib'], values.get('VmHWM', 0))
            rec['vm_rss_max_kib'] = max(rec['vm_rss_max_kib'], values.get('VmRSS', 0))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True, nargs='+', help='executable basenames, e.g. flow_distributed')
    p.add_argument('--out', required=True)
    p.add_argument('--interval', type=float, default=0.02)
    p.add_argument('--until-pid', type=int, help='stop when this PID exits')
    a = p.parse_args()
    seen, done = {}, []
    stop = lambda *_: done.append(1)  # noqa: E731
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while not done:
        scan(set(a.name), seen)
        if a.until_pid and not os.path.exists(f'/proc/{a.until_pid}'):
            break
        time.sleep(a.interval)
    scan(set(a.name), seen)
    tmp = a.out + '.tmp'
    with open(tmp, 'w') as f:
        json.dump({'name': ' '.join(a.name), 'interval_s': a.interval, 'processes': list(seen.values())}, f, indent=1)
    os.replace(tmp, a.out)


if __name__ == '__main__':
    sys.exit(main())
