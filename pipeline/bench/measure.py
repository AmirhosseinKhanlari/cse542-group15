"""Phase measurement and environment identity.

Reuses the measurement definitions of `experiments.cesnet_tls22_memory` (Linux VmHWM, cgroup v2 memory.peak /
memory.current / memory.stat, environment), without its admission guard or file format, so the same quantities are
recorded in the unified run record:

- process view: wall and CPU seconds, RSS sampled by a thread (max and median, i.e. peak and steady state), final
  RSS, `ru_maxrss` of this process and of waited-for children, Linux VmHWM;
- container view (Linux, cgroup v2 only): `memory.peak` (anonymous + page cache, container-wide and monotone over the
  container's life), `memory.current` at entry and exit, `memory.stat` anon/file.

Not available on macOS: VmHWM and cgroup values are recorded as `None` with the platform, never as zero. Memory claims
use Linux numbers only (docs/plans/pipeline-ablation-architecture.md section 7.4).
"""
import os
import platform
import resource
import subprocess
import sys
import threading
import time

import psutil

from experiments.cesnet_tls22_memory import _cgroup, _cgroup_int, _cgroup_stat, _status_kib, environment
from pipeline.provenance import code_version
from pipeline.run_cache import library_versions


def linux_rss():
    """Current resident memory split (Linux /proc/self/status: VmRSS, RssAnon, RssFile, RssShmem, VmHWM), or the
    psutil RSS elsewhere. Cheap enough to call once per batch."""
    try:
        out = {}
        with open('/proc/self/status') as f:
            for line in f:
                key, _, rest = line.partition(':')
                if key in ('VmRSS', 'RssAnon', 'RssFile', 'RssShmem', 'VmHWM'):
                    out[key] = int(rest.split()[0]) * 1024
        return out
    except OSError:
        return {'VmRSS': psutil.Process().memory_info().rss}


def _cgroup_events():
    text = _cgroup('memory.events')
    return {k: int(v) for k, v in (line.split() for line in text.splitlines())} if text else None


def _cgroup_counters():
    """Reclaim and refault counters from memory.stat (None outside cgroup v2)."""
    stat = _cgroup('memory.stat')
    if not stat:
        return None
    keep = ('anon', 'file', 'file_mapped', 'workingset_refault_file', 'workingset_refault_anon', 'pgmajfault',
            'pgscan', 'pgsteal', 'pgfault')
    return {k: int(v) for k, v in (line.split() for line in stat.splitlines()) if k in keep}


def _cgroup_cpu_usec():
    """cgroup v2 cpu.stat usage_usec: CPU time of every process in the container (coordinator and workers), or None
    outside cgroup v2."""
    stat = _cgroup('cpu.stat')
    if not stat:
        return None
    for line in stat.splitlines():
        key, _, value = line.partition(' ')
        if key == 'usage_usec':
            return int(value)
    return None


def _maxrss(who):
    value = resource.getrusage(who).ru_maxrss
    return int(value * (1 if sys.platform == 'darwin' else 1024))


def cores_allotted():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:                                  # macOS
        return os.cpu_count()


class PhaseMeter:
    """`with PhaseMeter('P7_online') as m: ...; m.record` -> measurement dict. `m.extra` is merged in."""

    def __init__(self, name, *, interval=0.02, children=True):
        self.name, self.interval, self.children = name, interval, children
        self.extra = {}
        self.samples = []
        self.split_peak = {}
        self._stop = threading.Event()
        self.record = None

    def _rss(self, proc):
        total = proc.memory_info().rss
        if self.children:
            for child in proc.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except psutil.Error:
                    pass
        return total

    def _sample(self):
        proc = psutil.Process()
        while not self._stop.is_set():
            self.samples.append(self._rss(proc))
            split = linux_rss()
            for key in ('RssAnon', 'RssFile'):
                if key in split:
                    self.split_peak[key] = max(self.split_peak.get(key, 0), split[key])
            self._stop.wait(self.interval)

    def __enter__(self):
        self.baseline_rss = psutil.Process().memory_info().rss
        self.hwm_at_entry = _status_kib('VmHWM')
        self.cgroup_at_entry = _cgroup_int('memory.current')
        self.events_at_entry, self.counters_at_entry = _cgroup_events(), _cgroup_counters()
        self.cgroup_cpu_at_entry = _cgroup_cpu_usec()
        self.t0, self.c0 = time.perf_counter(), time.process_time()
        self.times0 = os.times()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        wall = time.perf_counter() - self.t0
        cpu = time.process_time() - self.c0
        times = os.times()
        self._stop.set()
        self._thread.join()
        samples = sorted(self.samples) or [psutil.Process().memory_info().rss]
        self.record = {
            'name': self.name, 'ok': exc_type is None, 'error': None if exc is None else repr(exc),
            'wall_seconds': wall, 'cpu_seconds': cpu,
            'children_cpu_seconds': (times.children_user + times.children_system)
                                    - (self.times0.children_user + self.times0.children_system),
            'rss': {'baseline_bytes': self.baseline_rss, 'sampled_peak_bytes': samples[-1],
                    'sampled_median_bytes': samples[len(samples) // 2], 'samples': len(self.samples),
                    'sample_interval_seconds': self.interval, 'includes_children': self.children,
                    'final_bytes': psutil.Process().memory_info().rss,
                    'vmhwm_bytes': _status_kib('VmHWM'), 'vmhwm_at_entry_bytes': self.hwm_at_entry,
                    'ru_maxrss_self_bytes': _maxrss(resource.RUSAGE_SELF),
                    'ru_maxrss_children_bytes': _maxrss(resource.RUSAGE_CHILDREN),
                    'sampled_peak_anon_bytes': self.split_peak.get('RssAnon'),
                    'sampled_peak_file_bytes': self.split_peak.get('RssFile'),
                    'split_note': 'Linux RssAnon / RssFile sampled peaks (file-backed pages, e.g. mapped libraries '
                                  'and files, are reclaimable under a cgroup limit); None elsewhere'},
            'cgroup': {'memory_peak_bytes': _cgroup_int('memory.peak'),
                       'memory_current_at_entry_bytes': self.cgroup_at_entry,
                       'memory_current_at_exit_bytes': _cgroup_int('memory.current'),
                       'memory_stat_at_exit': _cgroup_stat(),
                       'memory_max': (_cgroup('memory.max') or '').strip() or None,
                       'events_at_entry': self.events_at_entry, 'events_at_exit': _cgroup_events(),
                       'counters_at_entry': self.counters_at_entry, 'counters_at_exit': _cgroup_counters(),
                       'cpu_seconds': ((_cgroup_cpu_usec() - self.cgroup_cpu_at_entry) / 1e6
                                       if self.cgroup_cpu_at_entry is not None else None),
                       'cpu_note': 'cgroup cpu.stat usage_usec delta over the phase: every process in the container '
                                   '(coordinator, pool workers, JVM); None outside cgroup v2',
                       'note': 'container-wide and monotone over the container life; None outside cgroup v2'},
            'cores_allotted': cores_allotted(), **self.extra,
        }
        return False


def cpu_model():
    try:
        if sys.platform == 'darwin':
            return subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True,
                                  check=True).stdout.strip()
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.lower().startswith(('model name', 'cpu model')):
                    return line.split(':', 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return None


def host_info():
    env = environment()
    return {**env, 'cpu_model': cpu_model(), 'cores_allotted': cores_allotted(), 'system': platform.system(),
            'in_container': os.path.exists('/.dockerenv'), 'hostname_hash': None}


def software_info():
    try:
        versions = dict(library_versions())
    except ImportError:                                     # e.g. a generator-only environment without sklearn
        versions = {'python': platform.python_version()}
    for module in ('pandas', 'pyarrow', 'joblib', 'psutil', 'tables', 'yaml'):
        try:
            versions[module] = __import__(module).__version__
        except Exception:                                   # optional dependency absent
            versions[module] = None
    return {'git': code_version(), 'python': sys.version.split()[0], 'executable': sys.executable,
            'libraries': versions}
