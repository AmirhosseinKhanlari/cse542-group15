"""Wrapper that runs one job command inside its resource envelope and records what the envelope saw.

    python -m scheduler.jobexec --sidecar OUT.json [--cgroup] [--protect] [--interval S] -- COMMAND...

Outputs (next to ``--sidecar``):

* ``OUT.json``: boundary snapshots (``start``, ``end``) of every counter, their deltas (``summary``), the command's
  exit status, monotonic and UTC times. Rewritten every few seconds, so a killed wrapper leaves its last state.
* ``OUT.samples.jsonl``: one line per interval (default 1 s; ``CSE542_RUNNER_SAMPLE_SECONDS``): cgroup memory
  (current, anon, file, shmem), CPU usage and throttling, I/O bytes, pressure, host steal and network bytes.

Sources and their meaning:

* ``--cgroup`` (systemd backend): the job unit's cgroup v2 files. **Primary measure.** ``memory.peak`` is the
  kernel's exact job-level peak; ``memory.stat``, ``cpu.stat`` (usage/user/system, throttling), ``io.stat``
  (physical block I/O), ``memory.events`` (OOM kills), PSI ``*.pressure``. The wrapper and its sampler run inside
  this cgroup, so their (small) cost is included in the job's figures.
* otherwise (macOS, tests): RSS of the process tree sampled by psutil: an approximate, sampled figure; cgroup
  fields are recorded as unavailable.
* Host-wide (Linux): ``/proc/stat`` steal and context switches, ``/proc/net/dev`` bytes and packets (shared by
  everything on the host), ENA ``*_allowance_exceeded`` counters via ``ethtool -S`` and the chrony offset at the
  boundaries when those tools exist.
* Per process (Linux): VmHWM, page faults, context switches at the boundaries; PSS (``smaps_rollup``) every
  ``--pss-every`` samples. Process figures are never summed into a cluster-wide memory value.

No page-cache eviction is ever performed: ``cache_condition`` records that the job ran with a warm, shared cache.
``--protect`` (Linux, root): make this wrapper the last OOM victim so it survives to write the record.
The wrapper exits with the command's exit status (128 + signal for a signal).
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

UNAVAILABLE = {'na': 'unavailable'}


def cgroup_dir():
    envelope = os.environ.get('CSE542_RUNNER_CGROUP')          # the job's slice: includes nested scopes
    if envelope and (Path(envelope) / 'memory.current').exists():
        return Path(envelope)
    try:
        for line in Path('/proc/self/cgroup').read_text().splitlines():
            if line.startswith('0::'):
                path = Path('/sys/fs/cgroup') / line[3:].strip().lstrip('/')
                return path if (path / 'memory.current').exists() else None
    except OSError:
        return None
    return None


def _read(path):
    try:
        return Path(path).read_text()
    except OSError:
        return None


def _kv(text):
    if text is None:
        return None
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                pass
    return out


def _int(text):
    try:
        return int(text.split()[0])
    except (AttributeError, ValueError, IndexError):
        return None


def _pressure(text):
    """{'some': {'avg10', 'avg60', 'avg300', 'total'}, 'full': ...} from a PSI file."""
    if text is None:
        return None
    out = {}
    for line in text.splitlines():
        kind, *fields = line.split()
        out[kind] = {k: float(v) for k, v in (f.split('=') for f in fields)}
    return out


def _io(text):
    if text is None:
        return None
    total = {}
    for line in text.splitlines():
        for field in line.split()[1:]:
            key, _, value = field.partition('=')
            if value.isdigit():
                total[key] = total.get(key, 0) + int(value)
    return total


def cgroup_snapshot(cg):
    return {'memory_current_bytes': _int(_read(cg / 'memory.current')),
            'memory_peak_bytes': _int(_read(cg / 'memory.peak')),
            'memory_max': (_read(cg / 'memory.max') or '').strip() or None,
            'memory_swap_current_bytes': _int(_read(cg / 'memory.swap.current')),
            'memory_swap_max': (_read(cg / 'memory.swap.max') or '').strip() or None,
            'memory_stat': _kv(_read(cg / 'memory.stat')), 'memory_events': _kv(_read(cg / 'memory.events')),
            'memory_events_local': _kv(_read(cg / 'memory.events.local')),
            'memory_pressure': _pressure(_read(cg / 'memory.pressure')),
            'cpu_stat': _kv(_read(cg / 'cpu.stat')), 'cpu_max': (_read(cg / 'cpu.max') or '').strip() or None,
            'cpu_pressure': _pressure(_read(cg / 'cpu.pressure')),
            'cpuset_effective': (_read(cg / 'cpuset.cpus.effective') or '').strip() or None,
            'io_stat': _io(_read(cg / 'io.stat')), 'io_pressure': _pressure(_read(cg / 'io.pressure')),
            'pids_current': _int(_read(cg / 'pids.current')), 'pids_peak': _int(_read(cg / 'pids.peak')),
            'path': str(cg)}


def host_snapshot():
    if not sys.platform.startswith('linux'):
        try:
            import psutil
            cpu = psutil.cpu_times()._asdict()
            net = {k: v._asdict() for k, v in psutil.net_io_counters(pernic=True).items()}
            return {'source': 'psutil', 'cpu_times_seconds': cpu, 'net': net, 'steal_available': False}
        except Exception:                             # noqa: BLE001
            return {'source': 'unavailable'}
    out = {'source': 'procfs'}
    stat = _read('/proc/stat') or ''
    for line in stat.splitlines():
        parts = line.split()
        if parts and parts[0] == 'cpu':
            names = ('user', 'nice', 'system', 'idle', 'iowait', 'irq', 'softirq', 'steal', 'guest', 'guest_nice')
            out['cpu_jiffies'] = dict(zip(names, map(int, parts[1:])))
        elif parts and parts[0] == 'ctxt':
            out['context_switches'] = int(parts[1])
    out['clock_ticks_per_second'] = os.sysconf('SC_CLK_TCK')
    net = {}
    for line in (_read('/proc/net/dev') or '').splitlines()[2:]:
        name, _, rest = line.partition(':')
        values = rest.split()
        if name.strip() != 'lo' and len(values) >= 16:
            net[name.strip()] = {'rx_bytes': int(values[0]), 'rx_packets': int(values[1]),
                                 'tx_bytes': int(values[8]), 'tx_packets': int(values[9])}
    out['net'] = net
    meminfo = _kv('\n'.join(line.replace(':', '').replace(' kB', '') for line in
                            (_read('/proc/meminfo') or '').splitlines()))
    if meminfo:
        out['meminfo_kib'] = {k: meminfo.get(k) for k in ('MemTotal', 'MemAvailable', 'Cached', 'SwapTotal',
                                                           'SwapFree', 'Dirty', 'Shmem')}
    out['pressure'] = {k: _pressure(_read(f'/proc/pressure/{k}')) for k in ('cpu', 'memory', 'io')}
    return out


def host_tools():
    """Slow boundary-only probes: ENA allowance counters and the chrony clock offset."""
    out = {}
    if shutil.which('ethtool'):
        ena = {}
        for iface in os.listdir('/sys/class/net') if os.path.isdir('/sys/class/net') else []:
            if iface == 'lo':
                continue
            res = subprocess.run(['ethtool', '-S', iface], capture_output=True, text=True)
            fields = {k.strip(): int(v) for k, _, v in (line.partition(':') for line in res.stdout.splitlines())
                      if 'allowance' in k and v.strip().isdigit()}
            if fields:
                ena[iface] = fields
        out['ena_allowance'] = ena or {'na': 'unavailable', 'reason': 'no ENA allowance counters on this host'}
    else:
        out['ena_allowance'] = {'na': 'unavailable', 'reason': 'ethtool not installed'}
    if shutil.which('chronyc'):
        res = subprocess.run(['chronyc', '-c', 'tracking'], capture_output=True, text=True)
        fields = res.stdout.strip().split(',')
        try:
            out['clock'] = {'source': 'chronyc tracking', 'reference': fields[1], 'stratum': int(fields[2]),
                            'system_time_offset_seconds': float(fields[4]), 'last_offset_seconds': float(fields[5]),
                            'rms_offset_seconds': float(fields[6])}
        except (IndexError, ValueError):
            out['clock'] = {'na': 'unavailable', 'reason': res.stderr.strip()[:200] or 'unparseable chronyc output'}
    else:
        out['clock'] = {'na': 'unavailable', 'reason': 'chronyc not installed'}
    return out


def _pids(cg, root_pid):
    if cg is not None:
        text = _read(cg / 'cgroup.procs')
        if text is not None:
            return [int(x) for x in text.split()]
    try:
        import psutil
        root = psutil.Process(root_pid)
        return [root_pid] + [c.pid for c in root.children(recursive=True)]
    except Exception:                                 # noqa: BLE001
        return [root_pid]


def process_snapshot(pid, pss=False):
    if not sys.platform.startswith('linux'):
        try:
            import psutil
            proc = psutil.Process(pid)
            mem = proc.memory_info()
            ctx = proc.num_ctx_switches()
            return {'pid': pid, 'name': proc.name(), 'rss_bytes': mem.rss, 'voluntary_ctxt': ctx.voluntary,
                    'involuntary_ctxt': ctx.involuntary, 'source': 'psutil'}
        except Exception:                             # noqa: BLE001
            return None
    status = _read(f'/proc/{pid}/status')
    stat = _read(f'/proc/{pid}/stat')
    if status is None or stat is None:
        return None
    fields = dict(line.split(':', 1) for line in status.splitlines() if ':' in line)
    after = stat.rsplit(')', 1)[1].split()
    out = {'pid': pid, 'name': fields.get('Name', '').strip(),
           'vmhwm_kib': _int(fields.get('VmHWM')), 'vmrss_kib': _int(fields.get('VmRSS')),
           'voluntary_ctxt': _int(fields.get('voluntary_ctxt_switches')),
           'involuntary_ctxt': _int(fields.get('nonvoluntary_ctxt_switches')),
           'minflt': int(after[7]), 'majflt': int(after[9]), 'utime_ticks': int(after[11]),
           'stime_ticks': int(after[12])}
    if pss:
        rollup = _read(f'/proc/{pid}/smaps_rollup')
        if rollup:
            for line in rollup.splitlines():
                if line.startswith(('Pss:', 'Pss_Anon:', 'Pss_File:', 'Pss_Shmem:')):
                    key, value = line.split(':', 1)
                    out[key.lower() + '_kib'] = _int(value)
    return out


def _delta(a, b, keys):
    """Deltas of cumulative counters; a counter absent at the start (io.stat lists a device only after its first
    I/O) counts from zero. None when the end snapshot itself is unavailable."""
    if b is None:
        return None
    a = a or {}
    return {k: b[k] - a.get(k, 0) for k in keys if isinstance(b.get(k), (int, float))
            and isinstance(a.get(k, 0), (int, float))}


def summarize(start, end, peak_rss):
    """Deltas of cumulative counters between the boundary snapshots; peaks; unavailable markers."""
    cg0, cg1 = start.get('cgroup'), end.get('cgroup')
    out = {'cache_condition': 'warm: no page-cache eviction was performed (shared host cache)'}
    if cg1:
        stat = cg1.get('memory_stat') or {}
        out['memory'] = {'peak_bytes': cg1.get('memory_peak_bytes'), 'peak_source': 'cgroup memory.peak (exact)',
                         'current_bytes_at_end': cg1.get('memory_current_bytes'), 'limit': cg1.get('memory_max'),
                         'swap_limit': cg1.get('memory_swap_max'), 'swap_current_bytes': cg1.get('memory_swap_current_bytes'),
                         'anon_bytes_at_end': stat.get('anon'), 'file_bytes_at_end': stat.get('file'),
                         'shmem_bytes_at_end': stat.get('shmem'), 'file_mapped_bytes_at_end': stat.get('file_mapped'),
                         'faults': _delta(cg0.get('memory_stat'), stat, ('pgfault', 'pgmajfault')),
                         'events': cg1.get('memory_events'), 'events_local': cg1.get('memory_events_local'),
                         'pressure_at_end': cg1.get('memory_pressure'),
                         'pressure_stall_usec': _delta((cg0.get('memory_pressure') or {}).get('some'),
                                                       (cg1.get('memory_pressure') or {}).get('some'), ('total',))}
        out['cpu'] = {**(_delta(cg0.get('cpu_stat'), cg1.get('cpu_stat'),
                                ('usage_usec', 'user_usec', 'system_usec', 'nr_periods', 'nr_throttled',
                                 'throttled_usec')) or {}),
                      'limit': cg1.get('cpu_max'), 'cpuset_effective': cg1.get('cpuset_effective'),
                      'pressure_stall_usec': _delta((cg0.get('cpu_pressure') or {}).get('some'),
                                                    (cg1.get('cpu_pressure') or {}).get('some'), ('total',))}
        out['io'] = {**(_delta(cg0.get('io_stat'), cg1.get('io_stat'), ('rbytes', 'wbytes', 'rios', 'wios',
                                                                          'dbytes', 'dios')) or {}),
                     'source': 'cgroup io.stat (physical block I/O of the job)',
                     'pressure_stall_usec': _delta((cg0.get('io_pressure') or {}).get('some'),
                                                   (cg1.get('io_pressure') or {}).get('some'), ('total',))}
    else:
        reason = {'na': 'unavailable', 'reason': 'no dedicated cgroup (watchdog backend)'}
        out['memory'] = {'peak_bytes': peak_rss, 'peak_source': 'sampled process-tree RSS (approximate)',
                         'anon_bytes_at_end': reason, 'file_bytes_at_end': reason, 'faults': reason,
                         'events': reason, 'pressure_stall_usec': reason}
        out['cpu'] = {'usage_usec': reason, 'throttled_usec': reason}
        out['io'] = reason
    h0, h1 = start.get('host') or {}, end.get('host') or {}
    if h0.get('source') == 'procfs':
        jiffies = _delta(h0.get('cpu_jiffies'), h1.get('cpu_jiffies'), ('user', 'system', 'idle', 'iowait', 'steal'))
        tick = h1.get('clock_ticks_per_second') or 100
        out['host'] = {'cpu_seconds': {k: v / tick for k, v in (jiffies or {}).items()},
                       'steal_seconds': (jiffies or {}).get('steal', 0) / tick if jiffies else None,
                       'context_switches': _delta(h0, h1, ('context_switches',)),
                       'net': {i: _delta(h0['net'].get(i), h1['net'][i], ('rx_bytes', 'rx_packets', 'tx_bytes',
                                                                          'tx_packets'))
                               for i in h1.get('net', {}) if i in h0.get('net', {})},
                       'note': 'host-wide counters: include everything else on the host'}
    else:
        out['host'] = {'steal_seconds': {'na': 'unavailable', 'reason': 'not Linux'}}
    t0, t1 = start.get('tools') or {}, end.get('tools') or {}
    ena0, ena1 = t0.get('ena_allowance') or {}, t1.get('ena_allowance') or {}
    out['ena_allowance_exceeded'] = ({i: _delta(ena0.get(i), ena1[i], list(ena1[i])) for i in ena1 if i in ena0}
                                     if 'na' not in ena1 else ena1)
    out['clock'] = {'start': t0.get('clock'), 'end': t1.get('clock')}
    return out


def _write(path, record):
    tmp = Path(f'{path}.tmp')
    tmp.write_text(json.dumps(record, indent=1, sort_keys=True, default=str) + '\n')
    os.replace(tmp, path)


def _reset_oom_score():
    try:
        Path('/proc/self/oom_score_adj').write_text('0')
    except OSError:
        pass


def snapshot(cg, root_pid, *, full, pss):
    snap = {'utc': time.time(), 'monotonic': time.monotonic(), 'cgroup': cgroup_snapshot(cg) if cg else None,
            'host': host_snapshot()}
    if full:
        snap['tools'] = host_tools()
        snap['processes'] = [s for s in (process_snapshot(pid, pss=pss) for pid in _pids(cg, root_pid)) if s]
    return snap


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--sidecar', required=True)
    parser.add_argument('--cgroup', action='store_true')
    parser.add_argument('--protect', action='store_true')
    parser.add_argument('--interval', type=float, default=float(os.environ.get('CSE542_RUNNER_SAMPLE_SECONDS', 1.0)))
    parser.add_argument('--pss-every', type=int, default=int(os.environ.get('CSE542_RUNNER_PSS_EVERY', 10)))
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('missing command')
    protected = False
    if args.protect and sys.platform.startswith('linux'):
        try:
            Path('/proc/self/oom_score_adj').write_text('-1000')
            protected = True
        except OSError:
            pass
    cg = cgroup_dir() if args.cgroup else None
    samples_path = Path(f'{args.sidecar}.samples.jsonl')
    start = snapshot(cg, os.getpid(), full=True, pss=True)
    record = {'command': command, 'pid': os.getpid(), 'protected': protected, 'interval_seconds': args.interval,
              'started_utc': start['utc'], 'started_monotonic': start['monotonic'],
              'memory_source': 'cgroup v2 (exact job-level peak)' if cg else
              'sampled RSS of the process tree (psutil; approximate)',
              'sampled_peak_rss_bytes': 0, 'samples': 0, 'final': False, 'start': start}
    child = subprocess.Popen(command, preexec_fn=_reset_oom_score if protected else None)
    record['child_pid'] = child.pid
    stop = threading.Event()

    def terminate(signum, _frame):
        record['terminated_by_signal'] = signum
        try:
            child.send_signal(signum)
        except OSError:
            pass
    signal.signal(signal.SIGTERM, terminate)

    def sample():
        if args.interval <= 0:                      # L0: boundary snapshots only
            return
        try:
            import psutil
        except ImportError:                           # cgroup figures do not need it; tree RSS becomes unavailable
            psutil = None
        last_write = time.monotonic()
        with samples_path.open('a') as out:
            while not stop.wait(args.interval):
                record['samples'] += 1
                rss = 0
                if psutil is not None:
                    try:
                        root = psutil.Process(child.pid)
                        for proc in [root] + root.children(recursive=True):
                            try:
                                rss += proc.memory_info().rss
                            except psutil.Error:
                                pass
                    except psutil.Error:
                        pass
                record['sampled_peak_rss_bytes'] = max(record['sampled_peak_rss_bytes'], rss)
                line = {'t': round(time.monotonic() - start['monotonic'], 3), 'utc': round(time.time(), 3),
                        'tree_rss_bytes': rss}
                if cg:
                    stat = _kv(_read(cg / 'memory.stat')) or {}
                    cpu = _kv(_read(cg / 'cpu.stat')) or {}
                    io = _io(_read(cg / 'io.stat')) or {}
                    line.update(memory_current=_int(_read(cg / 'memory.current')), anon=stat.get('anon'),
                                file=stat.get('file'), shmem=stat.get('shmem'), pgmajfault=stat.get('pgmajfault'),
                                cpu_usage_usec=cpu.get('usage_usec'), throttled_usec=cpu.get('throttled_usec'),
                                io_rbytes=io.get('rbytes'), io_wbytes=io.get('wbytes'),
                                memory_some_avg10=((_pressure(_read(cg / 'memory.pressure')) or {}).get('some') or {})
                                .get('avg10'))
                if sys.platform.startswith('linux'):
                    host = host_snapshot()
                    line.update(host_steal=host.get('cpu_jiffies', {}).get('steal'),
                                net_rx=sum(v['rx_bytes'] for v in host['net'].values()),
                                net_tx=sum(v['tx_bytes'] for v in host['net'].values()))
                if args.pss_every and record['samples'] % max(args.pss_every, 1) == 0 and sys.platform.startswith('linux'):
                    line['pss_kib'] = sum((process_snapshot(pid, pss=True) or {}).get('pss_kib') or 0
                                          for pid in _pids(cg, child.pid))
                out.write(json.dumps(line) + '\n')
                out.flush()
                if time.monotonic() - last_write >= 5:
                    _write(args.sidecar, record)
                    last_write = time.monotonic()
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    _write(args.sidecar, record)
    while True:
        try:
            _, status, usage = os.wait4(child.pid, 0)
            break
        except InterruptedError:
            continue
    stop.set()
    thread.join(timeout=5)
    end = snapshot(cg, os.getpid(), full=True, pss=False)
    code = os.waitstatus_to_exitcode(status)
    record.update(final=True, end=end, wall_seconds=end['monotonic'] - start['monotonic'],
                  finished_utc=end['utc'], exit_code=code if code >= 0 else None, signal=-code if code < 0 else None,
                  child_rusage={'cpu_seconds': usage.ru_utime + usage.ru_stime, 'user_seconds': usage.ru_utime,
                                'system_seconds': usage.ru_stime, 'minflt': usage.ru_minflt,
                                'majflt': usage.ru_majflt, 'voluntary_ctxt': usage.ru_nvcsw,
                                'involuntary_ctxt': usage.ru_nivcsw,
                                'maxrss_bytes': usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
                                'note': 'rusage of the direct child and its waited-for descendants'},
                  summary=summarize(start, end, record['sampled_peak_rss_bytes']))
    _write(args.sidecar, record)
    return code if code >= 0 else 128 - code


if __name__ == '__main__':
    sys.exit(main())
