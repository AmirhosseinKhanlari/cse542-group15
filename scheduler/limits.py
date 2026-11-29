"""Per-job CPU, memory and runtime limits, and the classification of how a job ended.

Backends:

* ``systemd`` (EC2, Linux as root): a transient unit per job via ``systemd-run --wait`` with ``MemoryMax``,
  ``MemorySwapMax=0``, ``CPUQuota``, optional ``AllowedCPUs`` and ``RuntimeMaxSec``. ``OOMPolicy=continue``: the
  kernel kills the process that exceeded the cgroup limit (the bench phase), so the bench runner survives and
  records the failed phase in its own ``run.json``; the cgroup's ``memory.events oom_kill`` count marks the job
  as OOM. Hard limits; authoritative cgroup peak memory and CPU time.
* ``watchdog`` (macOS, tests, Linux without systemd): the worker samples the RSS of the job's process tree every
  100 ms and kills the largest process when the sum exceeds the limit (mimicking the kernel), and kills the process
  group when the runtime expires. CPU affinity on Linux only. **Sampled, not hard limits**; recorded as such.
* ``none``: no enforcement (recorded).

``run_limited`` returns the same outcome record for every backend.
"""
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

BACKENDS = ('systemd', 'watchdog', 'none')
TERMINATIONS = ('exited', 'oom', 'timeout', 'killed', 'stopped')


def detect_backend():
    if (sys.platform.startswith('linux') and os.geteuid() == 0 and shutil.which('systemd-run')
            and Path('/run/systemd/system').exists()):
        return 'systemd'
    return 'watchdog'


def validate_limits(limits):
    for key in ('memory_mib', 'runtime_seconds'):
        value = limits.get(key)
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f'limits.{key} must be a positive integer')
    cpus = limits.get('cpus', 1)
    if not isinstance(cpus, (int, float)) or cpus <= 0:
        raise ValueError('limits.cpus must be positive')
    allowed = limits.get('allowed_cpus')
    if allowed is not None and not re.fullmatch(r'[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*', str(allowed)):
        raise ValueError('limits.allowed_cpus must be a CPU list such as "1" or "0-1"')
    return limits


def parse_systemd_summary(text):
    """Fields of the summary `systemd-run --wait` prints on stderr (systemd 255)."""
    out = {}
    patterns = {'result': r'Finished with result: (\S+)',
                'main_code': r'Main processes terminated with: code=([a-z]+)/status=(\S+)',
                'runtime': r'Service runtime: (.+)', 'cpu': r'CPU time consumed: (.+)',
                'memory_peak': r'Memory peak: (.+)', 'unit': r'Running as unit: ([^;\s]+)'}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if not match:
            continue
        if key == 'main_code':
            out['main_code'], out['main_status'] = match.group(1), match.group(2)
        else:
            out[key] = match.group(1).strip()
    return out


def _read_sidecar(path):
    import json
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _wrapper(python, sidecar, argv, *, cgroup):
    return [python, '-m', 'scheduler.jobexec', '--sidecar', str(sidecar)] + (['--cgroup', '--protect'] if cgroup
                                                                             else []) + ['--', *argv]


SLICE_DIR = Path('/run/systemd/system')


def slice_for(unit):
    """Transient slice of a job unit. Dashes denote slice hierarchy in systemd, so the name has none."""
    return unit.replace('-', '') + '.slice'


def slice_file(limits):
    """The job envelope: limits live on the slice, so everything placed in it (the job service and any
    `systemd-run --scope --slice=<slice>` phases the job starts) shares one accounting and one set of limits."""
    cpus = limits.get('cpus', 1)
    lines = ['[Unit]', 'Description=cse542 runner job envelope', '[Slice]', 'MemoryAccounting=yes',
             f"MemoryMax={limits['memory_mib']}M", 'MemorySwapMax=0', 'CPUAccounting=yes',
             f'CPUQuota={int(round(cpus * 100))}%', 'IOAccounting=yes', 'TasksAccounting=yes']
    if limits.get('allowed_cpus') is not None:
        lines.append(f"AllowedCPUs={limits['allowed_cpus']}")
    return '\n'.join(lines) + '\n'


def systemd_command(argv, *, unit, cwd, env, log_path, sidecar_path, limits, python):
    slice_name = slice_for(unit)
    command = ['systemd-run', '--wait', '--collect', f'--unit={unit}', f'--slice={slice_name}',
               '--service-type=exec', f'--working-directory={cwd}',
               '-p', 'OOMPolicy=continue', '-p', f"RuntimeMaxSec={limits['runtime_seconds']}",
               '-p', 'TimeoutStopSec=30',
               '-p', f'StandardOutput=append:{log_path}', '-p', f'StandardError=append:{log_path}']
    env = {**env, 'CSE542_RUNNER_SLICE': slice_name, 'CSE542_RUNNER_CGROUP': f'/sys/fs/cgroup/{slice_name}'}
    for key, value in sorted(env.items()):
        command.append(f'--setenv={key}={value}')
    return command + ['--', *_wrapper(python, sidecar_path, argv, cgroup=True)]


def _slice_pids(slice_name):
    root = Path('/sys/fs/cgroup') / slice_name
    pids = []
    for procs in root.rglob('cgroup.procs') if root.exists() else []:
        try:
            pids += [int(x) for x in procs.read_text().split()]
        except OSError:
            pass
    return pids


def create_slice(unit, limits):
    path = SLICE_DIR / slice_for(unit)
    path.write_text(slice_file(limits))
    subprocess.run(['systemctl', 'daemon-reload'], check=True, capture_output=True)
    return path


def remove_slice(unit):
    """Stop the slice (kills anything the job left behind, e.g. an escaped daemon) and remove its definition."""
    slice_name = slice_for(unit)
    leftover = _slice_pids(slice_name)
    subprocess.run(['systemctl', 'stop', slice_name], capture_output=True)
    (SLICE_DIR / slice_name).unlink(missing_ok=True)
    subprocess.run(['systemctl', 'daemon-reload'], capture_output=True)
    return leftover


def _outcome(backend, limits, enforced, *, exit_code, signal_number, timed_out, oom_kills, wall, cpu, peak,
             peak_source, extra, stopped=False):
    if stopped:
        termination = 'stopped'          # ended on purpose (gang member released after its primary finished)
    elif timed_out:
        termination = 'timeout'
    elif oom_kills:
        termination = 'oom'
    elif signal_number is not None:
        termination = 'killed'
    else:
        termination = 'exited'
    return {'backend': backend, 'limits': limits, 'enforced': enforced, 'termination': termination,
            'exit_code': exit_code, 'signal': signal_number, 'timed_out': bool(timed_out), 'oom_kills': int(oom_kills),
            'stopped': bool(stopped), 'wall_seconds': wall, 'cpu_seconds': cpu, 'peak_memory_bytes': peak,
            'peak_memory_source': peak_source, **extra}


def envelope_oom_kills(events, events_local, result):
    """(OOM kills charged to the job envelope, OOM kills of nested phases under their own lower caps).

    The slice's ``memory.events`` is hierarchical: it also counts a process killed because a nested
    ``systemd-run --scope --slice={slice} -p MemoryMax=...`` phase hit *its own* cap (what the retrieval R3 cells
    measure: a recorded per-arm outcome, not a job failure). ``memory.events.local`` ``oom`` counts only OOM events
    triggered by the slice's own ``MemoryMax``, so a job is ``oom`` iff its envelope limit fired (or systemd reports
    the job service itself ``oom-kill``). Without ``memory.events.local`` (kernels before 5.2) every kill counts as
    an envelope kill, as before."""
    events = events or {}
    kills = int(events.get('oom_kill', 0))
    if result == 'oom-kill':
        return max(kills, 1), 0
    if events_local is None:
        return kills, 0
    if int(events_local.get('oom', 0)) > 0:
        return max(kills, 1), 0
    return 0, kills


def run_systemd(argv, *, unit, cwd, env, log_path, sidecar_path, limits, python, stop_event=None):
    command = systemd_command(argv, unit=unit, cwd=cwd, env=env, log_path=log_path, sidecar_path=sidecar_path,
                              limits=limits, python=python)
    create_slice(unit, limits)
    started = time.perf_counter()
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stopped = False
    if stop_event is not None:
        import threading
        def watch():
            nonlocal stopped
            while proc.poll() is None:
                if stop_event.wait(1.0):
                    stopped = True
                    subprocess.run(['systemctl', 'stop', slice_for(unit)], capture_output=True)
                    return
        threading.Thread(target=watch, daemon=True).start()
    _, stderr = proc.communicate()
    wall = time.perf_counter() - started
    leftover = remove_slice(unit)
    summary = parse_systemd_summary(stderr)
    side = _read_sidecar(sidecar_path) or {}
    cg = (side.get('end') or {}).get('cgroup') or {}
    events = cg.get('memory_events') or {}
    job_summary = side.get('summary') or {}
    result = summary.get('result')
    oom_kills, nested_oom_kills = envelope_oom_kills(events, cg.get('memory_events_local'), result)
    exit_code = side.get('exit_code') if side.get('final') else None
    signal_number = side.get('signal') if side.get('final') else None
    if exit_code is None and signal_number is None and summary.get('main_code') == 'exited':
        exit_code = int(summary['main_status']) if summary['main_status'].isdigit() else proc.returncode
    elif exit_code is None and signal_number is None and summary.get('main_code') == 'killed':
        signal_number = getattr(signal, f"SIG{summary['main_status']}", None)
        signal_number = int(signal_number) if signal_number is not None else -1
    enforced = {'memory': f"cgroup v2 slice {slice_for(unit)}: MemoryMax={limits['memory_mib']}M, MemorySwapMax=0; "
                          'service OOMPolicy=continue',
                'cpu': f"CPUQuota={int(round(limits.get('cpus', 1) * 100))}%"
                       + (f", AllowedCPUs={limits['allowed_cpus']}" if limits.get('allowed_cpus') is not None else ''),
                'runtime': f"RuntimeMaxSec={limits['runtime_seconds']}", 'hard': True}
    return _outcome('systemd', limits, enforced, exit_code=exit_code, signal_number=signal_number,
                    timed_out=result == 'timeout', oom_kills=oom_kills, wall=wall, stopped=stopped,
                    cpu=((job_summary.get('cpu') or {}).get('usage_usec') or 0) / 1e6 if (job_summary.get('cpu') or {})
                    .get('usage_usec') is not None else (side.get('child_rusage') or {}).get('cpu_seconds'),
                    peak=cg.get('memory_peak_bytes') or side.get('sampled_peak_rss_bytes'),
                    peak_source='cgroup memory.peak (exact, job slice)' if cg.get('memory_peak_bytes') else
                    'sampled process-tree RSS (wrapper did not finish)',
                    extra={'systemd': {**summary, 'returncode': proc.returncode,
                                       'command': command, 'stderr_tail': stderr[-2000:]},
                           'memory_events': events, 'memory_events_local': cg.get('memory_events_local'),
                           'nested_oom_kills': nested_oom_kills, 'cpu': job_summary.get('cpu'), 'memory': job_summary.get('memory'),
                           'io': job_summary.get('io'), 'host': job_summary.get('host'),
                           'ena_allowance_exceeded': job_summary.get('ena_allowance_exceeded'),
                           'clock': job_summary.get('clock'), 'cache_condition': job_summary.get('cache_condition'),
                           'child_rusage': side.get('child_rusage'), 'sampler_final': bool(side.get('final')),
                           'slice': slice_for(unit), 'leftover_pids_killed_at_end': leftover})


def _set_affinity(cpus):
    def apply():
        os.setsid()
        if cpus and hasattr(os, 'sched_setaffinity'):
            os.sched_setaffinity(0, cpus)
    return apply


def _cpu_list(text):
    out = set()
    for part in str(text).split(','):
        lo, _, hi = part.partition('-')
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def run_watchdog(argv, *, cwd, env, log_path, sidecar_path, limits, python, enforce=True, poll=0.1, grace=10.0,
                 stop_event=None):
    import psutil
    limit_bytes = limits['memory_mib'] * 2**20
    affinity = _cpu_list(limits['allowed_cpus']) if limits.get('allowed_cpus') is not None else None
    command = _wrapper(python, sidecar_path, argv, cgroup=False)
    started = time.perf_counter()
    with open(log_path, 'ab') as log:
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                preexec_fn=_set_affinity(affinity if sys.platform.startswith('linux') else None))
    peak, oom_kills, timed_out, killed_pids, status, usage = 0, 0, False, [], None, None
    term_sent, stopped = None, False
    while True:
        pid, st, ru = os.wait4(proc.pid, os.WNOHANG)
        if pid:
            status, usage = st, ru
            break
        try:
            root = psutil.Process(proc.pid)
            members = [root] + root.children(recursive=True)
        except psutil.Error:
            members = []
        sizes = []
        for member in members:
            try:
                sizes.append((member.memory_info().rss, member))
            except psutil.Error:
                pass
        total = sum(size for size, _ in sizes)
        peak = max(peak, total)
        elapsed = time.perf_counter() - started
        if enforce and total > limit_bytes and len(sizes) > 1:
            size, victim = max(sizes[1:], key=lambda item: item[0])     # never the wrapper (index 0)
            try:
                victim.kill()
                oom_kills += 1
                killed_pids.append({'pid': victim.pid, 'rss_bytes': size, 'tree_rss_bytes': total,
                                    'at_seconds': round(elapsed, 3)})
            except psutil.Error:
                pass
        if stop_event is not None and stop_event.is_set() and not timed_out:
            stopped = True
        if stopped or (enforce and elapsed > limits['runtime_seconds']):
            timed_out = timed_out or not stopped
            if term_sent is None:
                os.killpg(proc.pid, signal.SIGTERM)
                term_sent = time.perf_counter()
            elif time.perf_counter() - term_sent > grace:
                os.killpg(proc.pid, signal.SIGKILL)
        time.sleep(poll)
    wall = time.perf_counter() - started
    code = os.waitstatus_to_exitcode(status)
    side = _read_sidecar(sidecar_path) or {}
    if code > 128 and side.get('final') and side.get('signal'):
        code = -side['signal']                     # the wrapper re-encodes the command's signal as 128 + n
    enforced = ({'memory': f"sampled process-tree RSS <= {limits['memory_mib']} MiB (100 ms; not a hard cap)",
                 'cpu': (f'sched_setaffinity {sorted(affinity)}' if affinity and sys.platform.startswith('linux')
                         else 'not enforced on this platform'),
                 'runtime': f"process-group SIGTERM after {limits['runtime_seconds']} s, SIGKILL {grace:.0f} s later",
                 'hard': False} if enforce else {'memory': 'not enforced', 'cpu': 'not enforced',
                                                 'runtime': 'not enforced', 'hard': False})
    return _outcome('watchdog' if enforce else 'none', limits, enforced,
                    exit_code=code if code >= 0 else None, signal_number=-code if code < 0 else None,
                    timed_out=timed_out, oom_kills=oom_kills, wall=wall,
                    cpu=usage.ru_utime + usage.ru_stime if usage else None, peak=peak or None,
                    peak_source='sampled RSS of the process tree (100 ms)',
                    extra={'killed': killed_pids, 'cpu': (side.get('summary') or {}).get('cpu'),
                           'memory': (side.get('summary') or {}).get('memory'), 'io': (side.get('summary') or {}).get('io'),
                           'host': (side.get('summary') or {}).get('host'),
                           'cache_condition': (side.get('summary') or {}).get('cache_condition'),
                           'child_rusage': side.get('child_rusage'), 'sampler_final': bool(side.get('final'))},
                    stopped=stopped)


def run_limited(argv, *, backend, unit, cwd, env, log_path, sidecar_path, limits, python, stop_event=None):
    validate_limits(limits)
    if backend == 'systemd':
        return run_systemd(argv, unit=unit, cwd=cwd, env=env, log_path=log_path, sidecar_path=sidecar_path,
                           limits=limits, python=python, stop_event=stop_event)
    if backend in ('watchdog', 'none'):
        return run_watchdog(argv, cwd=cwd, env=env, log_path=log_path, sidecar_path=sidecar_path, limits=limits,
                            python=python, enforce=backend == 'watchdog', stop_event=stop_event)
    raise ValueError(f'unknown limits backend {backend!r}')
