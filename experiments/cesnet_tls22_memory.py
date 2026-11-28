"""Per-stage memory and time measurement for the CESNET-TLS22 preprocessing stages.

Two separate kinds of measurement, never substituted for one another:

* **Process RSS** (operating-system view): Linux ``VmHWM`` (kernel high-water mark of this process),
  ``ru_maxrss``, a sampled RSS maximum, and, when the process runs alone in a container, the cgroup v2
  ``memory.peak`` (anonymous *and* page-cache memory charged to the container) plus ``memory.stat``.
* **Heap** (allocator view): ``tracemalloc`` peak and final traced bytes. tracemalloc sees Python and
  NumPy buffer allocations, not the interpreter's static footprint, Arrow's own pool or HDF5/blosc
  buffers. Arrow's pool is reported separately (``pyarrow.total_allocated_bytes``). Tracing inflates RSS,
  so a stage is run once without tracing for RSS and once with tracing for heap.

Use one fresh process per stage. Each stage records its baseline RSS at entry so the stage-attributable
increment (``VmHWM - baseline``) can be separated from the interpreter and import footprint.
"""
import json
import os
import platform
import resource
import sys
import threading
import time
import tracemalloc
from pathlib import Path

import psutil

GIB = 2**30


def _status_kib(key):
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith(key + ':'):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _cgroup(name):
    path = Path('/sys/fs/cgroup') / name
    try:
        return path.read_text()
    except OSError:
        return None


def _cgroup_int(name):
    text = _cgroup(name)
    return int(text) if text and text.strip().isdigit() else None


def _cgroup_stat():
    text = _cgroup('memory.stat')
    if not text:
        return None
    keep = ('anon', 'file', 'kernel', 'shmem', 'file_mapped')
    return {k: int(v) for k, v in (line.split() for line in text.splitlines()) if k in keep}


def environment():
    vm = psutil.virtual_memory()
    thp = Path('/sys/kernel/mm/transparent_hugepage/enabled')
    return {
        'python': sys.version.split()[0], 'platform': platform.platform(), 'machine': platform.machine(),
        'cpu_count': os.cpu_count(), 'total_memory_bytes': vm.total, 'available_memory_bytes_at_start': vm.available,
        'page_size': os.sysconf('SC_PAGE_SIZE'), 'thp': thp.read_text().strip() if thp.exists() else None,
        'cgroup_memory_max': (_cgroup('memory.max') or '').strip() or None,
        'thread_env': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                                                      'NUMEXPR_NUM_THREADS', 'BLOSC_NTHREADS')},
    }


class StageMeter:
    """Context manager writing ``memory.json`` for one stage. ``trace=True`` adds tracemalloc (heap run)."""

    def __init__(self, stage, out_dir, *, trace=False, interval=0.01):
        self.stage, self.out_dir, self.trace, self.interval = stage, Path(out_dir), trace, interval
        self.extra = {}
        self._max = 0
        self._stop = threading.Event()

    def _sample(self):
        proc = psutil.Process()
        while not self._stop.is_set():
            self._max = max(self._max, proc.memory_info().rss)
            self._stop.wait(self.interval)

    def __enter__(self):
        from experiments.benchmark_flow_retrieval import guard  # the repository's 4.50 GiB admission guard
        self.admitted_available = guard()
        self.baseline_rss = psutil.Process().memory_info().rss
        self.baseline_hwm = _status_kib('VmHWM')
        self.cgroup_baseline = _cgroup_int('memory.current')
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        if self.trace:
            tracemalloc.start()
        self.t0 = time.perf_counter()
        self.c0 = time.process_time()
        return self

    def __exit__(self, exc_type, exc, tb):
        wall = time.perf_counter() - self.t0
        cpu = time.process_time() - self.c0
        heap = None
        if self.trace:
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            heap = {'tracemalloc_peak_bytes': peak, 'tracemalloc_final_bytes': current}
        self._stop.set()
        self._thread.join()
        try:
            import pyarrow
            arrow = pyarrow.total_allocated_bytes()
        except Exception:  # pragma: no cover - pyarrow is a pinned dependency
            arrow = None
        report = {
            'stage': self.stage, 'ok': exc_type is None, 'error': None if exc is None else repr(exc),
            'mode': 'heap' if self.trace else 'rss', 'wall_seconds': wall, 'cpu_seconds': cpu,
            'admission_available_bytes': self.admitted_available,
            'rss': {
                'baseline_bytes': self.baseline_rss,
                'vmhwm_bytes': _status_kib('VmHWM'),
                'vmhwm_at_entry_bytes': self.baseline_hwm,
                'ru_maxrss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
                'sampled_max_bytes': self._max,
                'final_bytes': psutil.Process().memory_info().rss,
                'sample_interval_seconds': self.interval,
            },
            'cgroup': {
                'memory_peak_bytes': _cgroup_int('memory.peak'),
                'memory_current_at_entry_bytes': self.cgroup_baseline,
                'memory_stat_at_exit': _cgroup_stat(),
                'note': 'container-wide; includes page cache of files read (e.g. the HDF5 input)',
            },
            'heap': heap, 'arrow_pool_final_bytes': arrow, 'extra': self.extra, 'environment': environment(),
        }
        hwm = report['rss']['vmhwm_bytes']
        report['rss']['stage_increment_bytes'] = None if hwm is None else hwm - self.baseline_rss
        self.out_dir.mkdir(parents=True, exist_ok=True)
        name = f'memory_{self.stage}_{report["mode"]}.json'
        with (self.out_dir / name).open('x') as f:
            json.dump(report, f, indent=2)
            f.write('\n')
        return False
