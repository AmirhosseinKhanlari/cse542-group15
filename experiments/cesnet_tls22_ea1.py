#!/usr/bin/env python3
"""Run the fair E-A1 streamed packed / plain bitmap / class-grouped RRR comparison.

This orchestrator uses only the Python standard library. Inputs are hash-checked and mounted read-only;
all measured commands run as the only benchmark process in a pinned ARM64 Docker image.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / 'rust/flow_index/Dockerfile.e-a1'
DOCKER_CONTEXT = ROOT / 'rust/flow_index'
IMAGE = 'cse542-e-a1:2026-11-28'
ARMS = ('packed', 'bitmap', 'rrr')
MODES = {'packed': ('heap',), 'bitmap': ('heap', 'mmap'), 'rrr': ('heap', 'mmap')}
LAYOUTS = {'packed': 'packed-row', 'bitmap': 'plain token bitmap', 'rrr': 'class-grouped RRR-63'}
DEFAULT_BUDGETS = {'A': ('12m', '16m', '24m'), 'B': ('48m', '64m', '80m')}
SOURCE_FILES = (
    'experiments/cesnet_tls22_ea1.py',
    'rust/flow_index/Dockerfile.e-a1',
    'rust/flow_index/src/packed_stream.rs',
    'rust/flow_index/src/bin/mantis_bench.rs',
    'rust/flow_index/src/brute.rs',
    'rust/flow_index/src/knn.rs',
    'rust/flow_index/src/lib.rs',
    'tests/test_cesnet_tls22_ea1.py',
)
GIB = 1 << 30


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def parse_metrics(text: str) -> dict:
    result = {}
    for line in text.splitlines():
        if ' ' not in line:
            continue
        key, value = line.split(' ', 1)
        try:
            result[key] = int(value)
        except ValueError:
            try:
                result[key] = float(value)
            except ValueError:
                result[key] = value
    return result


def read_npy_i64(path: Path) -> tuple[tuple[int, ...], list[int]]:
    with path.open('rb') as f:
        magic = f.read(8)
        if magic[:6] != b'\x93NUMPY':
            raise ValueError(f'{path}: not a NumPy .npy file')
        version = magic[6]
        if version == 1:
            header_len = struct.unpack('<H', f.read(2))[0]
        elif version in (2, 3):
            header_len = struct.unpack('<I', f.read(4))[0]
        else:
            raise ValueError(f'{path}: unsupported NPY version {version}')
        header = ast.literal_eval(f.read(header_len).decode('latin1').strip())
        if header.get('descr') not in ('<i8', '|i8', '=i8') or header.get('fortran_order'):
            raise ValueError(f'{path}: expected C-order little-endian int64, got {header}')
        shape = tuple(int(x) for x in header['shape'])
        count = 1
        for dim in shape:
            count *= dim
        payload = f.read()
        if len(payload) != count * 8:
            raise ValueError(f'{path}: payload length does not match shape')
        values = [x[0] for x in struct.iter_unpack('<q', payload)]
        return shape, values


def docker_info() -> dict:
    text = subprocess.check_output(['docker', 'info', '--format', '{{json .}}'], text=True)
    info = json.loads(text)
    return {k: info.get(k) for k in ('ServerVersion', 'Architecture', 'NCPU', 'MemTotal', 'CgroupVersion', 'OperatingSystem', 'KernelVersion')}


def colima_available_bytes() -> int:
    proc = subprocess.run(['colima', 'ssh', '--', 'sh', '-c', "awk '/MemAvailable:/ {print $2 * 1024}' /proc/meminfo"],
                          capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f'cannot read Colima available memory: {proc.stderr.strip()}')
    return int(proc.stdout.strip())


def check_cgroup(image: str) -> dict:
    cmd = ['docker', 'run', '--rm', '--platform', 'linux/arm64', '--memory', '48m', '--memory-swap', '48m',
           '--entrypoint', '/bin/sh', image, '-c',
           'printf "arch="; uname -m; printf "controllers="; cat /sys/fs/cgroup/cgroup.controllers; '
           'printf "memory.max="; cat /sys/fs/cgroup/memory.max; printf "memory.swap.max="; cat /sys/fs/cgroup/memory.swap.max; '
           'printf "kernel="; uname -r; printf "cpu_online="; getconf _NPROCESSORS_ONLN; '
           'printf "cpu_model="; awk -F ": " "/model name|Hardware|Processor/ {print $2; exit}" /proc/cpuinfo']
    text = subprocess.check_output(cmd, text=True)
    result = dict(line.split('=', 1) for line in text.splitlines() if '=' in line)
    if result.get('arch') != 'aarch64' or 'memory' not in result.get('controllers', '').split():
        raise RuntimeError(f'Docker did not provide the expected ARM64+cgroup-v2 environment: {result}')
    if int(result.get('memory.max', '0')) != 48 * 1024 * 1024 or result.get('memory.swap.max') != '0':
        raise RuntimeError(f'Docker did not enforce the requested 48 MiB/no-swap control: {result}')
    return result


def input_manifest(data: Path) -> dict:
    stage = data / 'm4q/stage_1m'
    manifest = json.loads((stage / 'knn_stage.json').read_text())
    out = {'stage_manifest_sha256': sha256(stage / 'knn_stage.json'), 'feature_sets': {}}
    for fs in ('A', 'B'):
        d = stage / fs
        expected = manifest['feature_sets'][fs]['sizes']['1000000']['files_sha256']
        names = ('1000000_reference.npy', '1000000_counts.npy', '1000000_labels.npy',
                 '1000000_knn_queries.npy', '1000000_oracle_eval.npy')
        hashes = {name: sha256(d / name) for name in names}
        for name, actual in hashes.items():
            if expected.get(name) != actual:
                raise RuntimeError(f'{fs}/{name}: SHA-256 disagrees with certified stage metadata')
        grid = d / '1000000_grid.json'
        hashes[grid.name] = sha256(grid)
        out['feature_sets'][fs] = {'hashes': hashes, 'configs': json.loads(grid.read_text())['configs'],
                                   'rows': 1_000_000, 'features': manifest['feature_sets'][fs]['features'],
                                   'queries': manifest['feature_sets'][fs]['evaluation_queries']}
    return out


def tree_bytes(path: Path) -> int:
    total = 0
    try:
        for p in path.rglob('*'):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except FileNotFoundError:
                    pass
    except FileNotFoundError:
        pass
    return total


class Runner:
    def __init__(self, data: Path, out: Path, image: str, guard_gib: float):
        self.data, self.out, self.image, self.guard_gib = data, out, image, guard_gib
        self.log = (out / 'trials.jsonl').open('a', buffering=1)
        self.serial = 0

    def run(self, record: dict, args: list[str], cap: str | None, monitor: Path) -> dict:
        available = colima_available_bytes()
        if available < self.guard_gib * GIB:
            raise RuntimeError(f'not admitted: Colima has {available/GIB:.2f} GiB available; need {self.guard_gib:.2f} GiB')
        self.serial += 1
        name = f'e-a1-{os.getpid()}-{self.serial}'
        cmd = ['docker', 'run', '--name', name, '--platform', 'linux/arm64']
        if cap:
            cmd += ['--memory', cap, '--memory-swap', cap]
        cmd += ['--mount', f'type=bind,src={self.data},dst=/data,readonly',
                '--mount', f'type=bind,src={self.out},dst=/out', self.image, *args]
        start = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        peak_temp = 0
        while proc.poll() is None:
            peak_temp = max(peak_temp, tree_bytes(monitor))
            time.sleep(0.025)
        stdout, stderr = proc.communicate()
        peak_temp = max(peak_temp, tree_bytes(monitor))
        wall = time.perf_counter() - start
        inspect = subprocess.run(['docker', 'inspect', '--format', '{{json .State}} {{json .HostConfig}}', name],
                                 capture_output=True, text=True)
        state, host_config = ({}, {})
        if inspect.returncode == 0:
            raw = inspect.stdout.strip()
            state_text, host_text = raw.split(' ', 1)
            state, host_config = json.loads(state_text), json.loads(host_text)
        subprocess.run(['docker', 'rm', name], capture_output=True, text=True)
        metrics = parse_metrics(stdout)
        rec = dict(record, cap=cap or 'uncapped', wall_seconds=wall, available_bytes_at_admission=available,
                   requested_memory_bytes=int(cap[:-1]) * (1 << (20 if cap and cap.endswith('m') else 30)) if cap else None,
                   docker_memory_bytes=host_config.get('Memory'), docker_memory_swap_bytes=host_config.get('MemorySwap'),
                   exit_code=state.get('ExitCode', proc.returncode), oom_killed=state.get('OOMKilled'),
                   error=state.get('Error'), temporary_disk_peak_bytes=peak_temp, metrics=metrics,
                   stderr=stderr.strip()[-3000:])
        applied = not cap or (
            rec['docker_memory_bytes'] == rec['requested_memory_bytes']
            and rec['docker_memory_swap_bytes'] == rec['requested_memory_bytes']
        )
        if cap and rec['exit_code'] == 0:
            applied = applied and metrics.get('cgroup_memory_max') == rec['requested_memory_bytes'] and metrics.get('cgroup_memory_swap_max') == 0
        rec['limits_applied'] = applied
        rec['ok'] = rec['exit_code'] == 0 and metrics.get('outcome') == 'completed' and applied
        self.log.write(json.dumps(rec, sort_keys=True) + '\n')
        print(json.dumps({k: rec[k] for k in ('phase', 'fs', 'arm', 'rep', 'cap', 'ok', 'oom_killed') if k in rec}, sort_keys=True), flush=True)
        return rec


def votes_and_cells_exact(out: Path, hist: list[int], qcount: int, width: int,
                          configs: list[dict], cells_required: bool) -> tuple[bool, bool | None]:
    shape, actual = read_npy_i64(out / 'votes.npy')
    expected_shape = (len(configs), qcount, 1)
    if shape != expected_shape:
        return False, False if cells_required else None
    exact = True
    for ci, cfg in enumerate(configs):
        k, radius = int(cfg['k']), min(int(cfg['r']), width)
        for qi in range(qcount):
            base = qi * (width + 1)
            total = 0
            vote = 0
            limit = max(radius, 0)
            for d in range(limit + 1):
                total += hist[base + d]
                if total >= k:
                    vote = total
                    break
            else:
                vote = total
            exact &= actual[(ci * qcount + qi)] == vote
    cells_ok = None
    if cells_required:
        cell_shape, cells = read_npy_i64(out / 'cells.npy')
        if len(cell_shape) != 3 or cell_shape[0] != qcount or cell_shape[1] != 1:
            return False, False
        cells_ok = True
        for qi in range(qcount):
            hbase = qi * (width + 1)
            for cfg in configs:
                k, radius = int(cfg['k']), min(int(cfg['r']), width)
                total = 0
                cutoff = max(radius, 0)
                for d in range(cutoff + 1):
                    total += hist[hbase + d]
                    if total >= k:
                        cutoff = d
                        break
                for d in range(cutoff + 1):
                    if d >= cell_shape[2] or cells[qi * cell_shape[2] + d] != hist[hbase + d]:
                        cells_ok = False
                        break
    return bool(exact), cells_ok


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def median(values: list[float]) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def fmt(value: float | int | None, digits: int = 2) -> str:
    if value is None:
        return '—'
    return f'{value:.{digits}f}'


def summarize(out: Path, meta: dict) -> str:
    trials = [json.loads(line) for line in (out / 'trials.jsonl').read_text().splitlines() if line.strip()]
    artifacts = {(t.get('fs'), t.get('arm'), t.get('rep')): t for t in trials if t.get('phase') == 'build-artifact'}
    exactness = {(t.get('fs'), t.get('arm'), t.get('mode', 'heap'), t.get('rep'), t.get('cap')): t for t in trials if t.get('phase') == 'exactness'}
    measured = [t for t in trials if t.get('phase') in ('build', 'cap-build', 'query')]
    lines = ['# E-A1: fair fixed-memory comparison — packed rows vs bitmap vs RRR', '',
             f"**Status:** {'completed trials reported below; see failures and omissions' if any(not t.get('ok') for t in measured) else 'benchmark campaign completed'}.",
             '**Scope:** exact offline batch kNN, CESNET-TLS22 1M reference, batch 8. This does not evaluate AWS, online inference, or classifier accuracy.', '',
             '## Research question and method', '',
             'Compare the original 4-bit packed-row histogram, plain token bitmaps, and class-grouped RRR-63 under common cgroup budgets. Every arm consumes the same staged int8 rows in bounded chunks during construction. The reference matrix is not retained. All query trials use the same M4-Q evaluation-query order, per-feature-set grid, tie-inclusive oracle, and batch/window size 8.', '',
             '## Environment and inputs', '',
             f"- Branch/base: `{meta['branch']}` from `{meta['base_commit']}`.",
             f"- Docker: `{meta['docker']}`; Colima: {meta['colima']}.",
             f"- CPU: host `{meta['host_cpu_model']}`; guest `{meta['cgroup_control_check'].get('cpu_model') or 'model string not exposed'}`, {meta['cgroup_control_check'].get('cpu_online')} CPUs; kernel `{meta['cgroup_control_check'].get('kernel')}`.",
              f"- Image ID: `{meta['image_id']}`; base image digest: `{meta['base_image_digest']}`.",
             f"- Experiment source SHA-256: `{meta['experiment_source_sha256']}`.",
              f"- Rust: `{meta['rustc']}`; compiler flags: `{meta['rustflags']}` (none; release profile from Cargo.toml).",
             '- Architecture: ARM64/aarch64; cgroup v2; swap disabled for every capped trial. Docker memory and memory-swap settings are recorded per trial.',
             '- The staged dataset is mounted read-only; outputs/indexes are in the external run directory.', '',
             '| Feature set | Rows | Features | Reference SHA-256 | Queries SHA-256 | Oracle SHA-256 |',
             '|---|---:|---:|---|---|---|']
    for fs in ('A', 'B'):
        item = meta['inputs']['feature_sets'][fs]
        h = item['hashes']
        lines.append(f"| FS-{fs} | {item['rows']:,} | {item['features']} | `{h['1000000_reference.npy']}` | `{h['1000000_knn_queries.npy']}` | `{h['1000000_oracle_eval.npy']}` |")
    lines += ['', '## Representations', '',
              '| Arm | Representation | Streaming construction and load |', '|---|---|---|',
              '| Packed | Original 4-bit codes, 16 features per u64 word; word-major `words × rows` layout; row labels stored separately | Fixed row chunks, a bounded packed chunk, per-word temporary files, then assembly; heap load |',
              '| Bitmap | Existing plain token bitmaps and bit-sliced exact query kernel | Existing M4-M1 two-pass streaming builder; heap and mmap query loading |',
              '| RRR | Existing class-grouped RRR-63; exact class mapping | Existing M4-M1 streaming builder; heap and mmap query loading |', '',
              'All three use the same staged bins, label metadata, reference/query/oracle files, and query grid. Packed references must be complete and use at most 15 bins per feature, as in the original baseline. The primary three-way comparison uses heap mode. The existing mmap modes for bitmap and RRR are measured as a labeled supplement under the same budgets; packed has no existing mmap loader, so no new loader architecture is added.', '',

              '## Construction', '',
              'Median [min–max] of three builds per cell. `VmHWM` and heap peak are process measurements; temporary disk is sampled externally and can miss sub-25-ms peaks.', '',
              '| FS | Arm | Build ms | Process VmHWM MiB | Heap peak above start MiB | Build anon/file RSS MiB | Persistent file MB | Build-directory peak MB | Deterministic index bytes |',
              '|---|---|---:|---:|---:|---|---:|---:|---|']
    build_rows = [t for t in trials if t.get('phase') == 'build' and t.get('ok')]
    for fs in ('A', 'B'):
        for arm in ARMS:
            rs = [t for t in build_rows if t['fs'] == fs and t['arm'] == arm]
            ms = [t['metrics'].get('build_ns', 0) / 1e6 for t in rs]
            rss = [t['metrics'].get('build_vmhwm_bytes', -1) / 2**20 for t in rs if t['metrics'].get('build_vmhwm_bytes', -1) >= 0]
            heap = [t['metrics'].get('build_heap_peak_above_start_bytes', -1) / 2**20 for t in rs if t['metrics'].get('build_heap_peak_above_start_bytes', -1) >= 0]
            anon = [t['metrics'].get('build_rssanon_bytes', -1) / 2**20 for t in rs if t['metrics'].get('build_rssanon_bytes', -1) >= 0]
            file_rss = [t['metrics'].get('build_rssfile_bytes', -1) / 2**20 for t in rs if t['metrics'].get('build_rssfile_bytes', -1) >= 0]
            size = [t['metrics'].get('index_bytes', t['metrics'].get('file_bytes', 0)) / 1e6 for t in rs]
            disk = [t['metrics'].get('temporary_disk_peak_bytes', t.get('temporary_disk_peak_bytes', 0)) / 1e6 for t in rs]
            hashes = {artifacts.get((fs, arm, t.get('rep')), {}).get('index_sha256') for t in rs}
            fmt_range = lambda xs, d=2: (f'{fmt(median(xs), d)} [{fmt(min(xs), d)}–{fmt(max(xs), d)}]' if xs else '—')
            reproducible = len(hashes) == 1 and None not in hashes and len(rs) == meta['build_repetitions']
            lines.append(f'| FS-{fs} | {arm} | {fmt_range(ms)} | {fmt_range(rss)} | {fmt_range(heap)} | {fmt_range(anon)} / {fmt_range(file_rss)} | {fmt_range(size)} | {fmt_range(disk)} | {"identical" if reproducible else "CHECK"} |')
    cap_build_rows = [t for t in trials if t.get('phase') == 'cap-build']
    lines += ['', '## Construction under common memory budgets', '',
              'Each arm was rebuilt three times per common cap. Successful index hashes were checked against the uncapped deterministic build; Docker HostConfig and cgroup limits are retained per trial.', '',
              '| FS | Budget MiB | Arm | Completed / 3 | Median build VmHWM MiB | Median cgroup peak MiB | OOM / other failures |',
              '|---|---:|---|---:|---:|---:|---|']
    for fs in ('A', 'B'):
        for cap in DEFAULT_BUDGETS[fs]:
            for arm in ARMS:
                rs = [t for t in cap_build_rows if t.get('fs') == fs and t.get('arm') == arm and t.get('cap') == cap]
                ok = [t for t in rs if t.get('ok')]
                build_rss = median([t['metrics'].get('build_vmhwm_bytes', -1)/2**20 for t in ok if t['metrics'].get('build_vmhwm_bytes', -1) >= 0])
                cg = median([t['metrics'].get('cgroup_memory_peak', -1)/2**20 for t in ok if isinstance(t['metrics'].get('cgroup_memory_peak'), (int, float)) and t['metrics'].get('cgroup_memory_peak', -1) >= 0])
                failures = f"{sum(bool(t.get('oom_killed')) for t in rs)} OOM / {sum(not t.get('ok') and not t.get('oom_killed') for t in rs)} other"
                lines.append(f'| FS-{fs} | {int(cap[:-1])} | {arm} | {len(ok)}/{len(rs)} | {fmt(build_rss)} | {fmt(cg)} | {failures} |')
    lines += ['', '## Uncapped query and end-to-end results', '',
              'Median [min–max] of three repetitions, all 1,500 evaluation queries, batch/window 8. Per-query latency percentiles are the worker’s batch-of-8 windows. End-to-end = median streaming build + median load + median timed query window total; container startup and output verification are excluded.', '',
              '| FS | Arm/mode | Index MB | Load ms | Load heap MiB | Load VmHWM MiB | Load anon/file MiB | Load minor/major faults | Query q/s | Batch p50/p95 ms | Query VmHWM MiB | Query anon/file MiB | Query minor/major faults | Cgroup peak MiB | Build+load+query s | Exact votes/cells |',
              '|---|---|---:|---:|---:|---:|---|---|---:|---|---:|---|---|---:|---:|---|']
    query_rows = [t for t in trials if t.get('phase') == 'query' and t.get('cap') == 'uncapped' and t.get('ok')]
    for fs in ('A', 'B'):
        for arm in ARMS:
            for mode in MODES[arm]:
                rs = [t for t in query_rows if t['fs'] == fs and t['arm'] == arm and t.get('mode', 'heap') == mode]
                mm = lambda key: median([t['metrics'].get(key, -1) for t in rs if t['metrics'].get(key, -1) >= 0])
                build_ms = median([t['metrics'].get('build_ns', 0) / 1e6 for t in build_rows if t['fs'] == fs and t['arm'] == arm]) or 0
                load_ms = (mm('load_ns') or 0) / 1e6
                query_s = (mm('window_total_ns') or 0) / 1e9
                qps = mm('qps')
                checks = [exactness.get((fs, arm, mode, t.get('rep'), 'uncapped'), {}) for t in rs]
                exact = f"{sum(t.get('votes_exact') is True for t in checks)}/{len(rs)} votes; {sum(t.get('cells_exact') is True for t in checks)}/{sum(t.get('cells_checked') is True for t in checks)} cells checked"
                filebytes = mm('file_bytes') or mm('persistent_bytes') or 0
                anon = mm('query_rssanon_bytes')
                file = mm('query_rssfile_bytes')
                lines.append(
                    f"| FS-{fs} | {arm}/{mode} | {fmt(filebytes/1e6)} | {fmt(load_ms)} | "
                    f"{fmt((mm('load_heap_bytes') or 0)/2**20)} | "
                    f"{fmt(mm('load_vmhwm_bytes')/2**20 if mm('load_vmhwm_bytes') is not None else None)} | "
                    f"{fmt((mm('load_rssanon_bytes') or 0)/2**20)} / {fmt((mm('load_rssfile_bytes') or 0)/2**20)} | "
                    f"{fmt(mm('load_minor_faults'),0)} / {fmt(mm('load_major_faults'),0)} | {fmt(qps)} | "
                    f"{fmt(mm('window_p50_ms'))} / {fmt(mm('window_p95_ms'))} | "
                    f"{fmt(mm('query_vmhwm_bytes')/2**20 if mm('query_vmhwm_bytes') is not None else None)} | "
                    f"{fmt(anon/2**20 if anon is not None else None)} / {fmt(file/2**20 if file is not None else None)} | "
                    f"{fmt(mm('query_minor_faults'),0)} / {fmt(mm('query_major_faults'),0)} | "
                    f"{fmt(mm('cgroup_memory_peak')/2**20 if mm('cgroup_memory_peak') is not None else None)} | "
                    f"{fmt(build_ms/1000+load_ms/1000+query_s,2)} | {exact} |"
                )
    lines += ['', '## Fixed-memory query outcomes', '',
              'Every arm receives the same budget within a feature set. `OOM` means Docker reported OOMKilled; other nonzero exits remain visible in the raw log. Query trial votes are checked against the existing independent distance-histogram oracle whenever the worker completes.', '',
              '| FS | Budget MiB | Arm/mode | Completed / 3 | Median q/s | Query VmHWM MiB | Cgroup peak MiB | OOM / non-OOM failures |',
              '|---|---:|---|---:|---:|---:|---:|---|']
    capped = [t for t in trials if t.get('phase') == 'query' and t.get('cap') != 'uncapped']
    for fs in ('A', 'B'):
        for cap in DEFAULT_BUDGETS[fs]:
            for arm in ARMS:
                for mode in MODES[arm]:
                    rs = [t for t in capped if t['fs'] == fs and t['arm'] == arm and t.get('mode', 'heap') == mode and t['cap'] == cap]
                    oks = [t for t in rs if t.get('ok')]
                    qps = median([t['metrics'].get('qps', -1) for t in oks if t['metrics'].get('qps', -1) >= 0])
                    rss = median([t['metrics'].get('query_vmhwm_bytes', -1)/2**20 for t in oks if t['metrics'].get('query_vmhwm_bytes', -1) >= 0])
                    cg = median([t['metrics'].get('cgroup_memory_peak', -1)/2**20 for t in oks if isinstance(t['metrics'].get('cgroup_memory_peak'), (int, float)) and t['metrics'].get('cgroup_memory_peak', -1) >= 0])
                    failures = f"{sum(bool(t.get('oom_killed')) for t in rs)} OOM / {sum(not t.get('ok') and not t.get('oom_killed') for t in rs)} other"
                    lines.append(f'| FS-{fs} | {int(cap[:-1])} | {arm}/{mode} | {len(oks)}/{len(rs)} | {fmt(qps)} | {fmt(rss)} | {fmt(cg)} | {failures} |')
    lines += ['', '## Direct answers to the research questions', '']
    exact_lookup = {(t.get('fs'), t.get('arm'), t.get('mode', 'heap'), t.get('rep'), t.get('cap')): t for t in trials if t.get('phase') == 'exactness'}
    for fs in ('A', 'B'):
        sizes = {}
        rss = {}
        rates = {}
        totals = {}
        for arm in ARMS:
            builds = [t for t in build_rows if t['fs'] == fs and t['arm'] == arm]
            sizes[arm] = median([t['metrics'].get('index_bytes', t['metrics'].get('file_bytes', 0)) for t in builds])
            qs = [t for t in query_rows if t['fs'] == fs and t['arm'] == arm and t.get('mode', 'heap') == 'heap']
            exact_qs = [t for t in qs if exact_lookup.get((fs, arm, 'heap', t.get('rep'), 'uncapped'), {}).get('votes_exact') is True]
            if len(exact_qs) == meta['repetitions']:
                rss[arm] = median([t['metrics'].get('query_vmhwm_bytes', -1) for t in exact_qs if t['metrics'].get('query_vmhwm_bytes', -1) >= 0])
                rates[arm] = median([t['metrics'].get('qps', -1) for t in exact_qs if t['metrics'].get('qps', -1) >= 0])
                build_ns = median([t['metrics'].get('build_ns', 0) for t in builds]) or 0
                load_ns = median([t['metrics'].get('load_ns', 0) for t in exact_qs]) or 0
                query_ns = median([t['metrics'].get('window_total_ns', 0) for t in exact_qs]) or 0
                totals[arm] = (build_ns + load_ns + query_ns) / 1e9
        smallest = min((a for a in ARMS if sizes.get(a)), key=lambda a: sizes[a], default=None)
        least_rss = min(rss, key=rss.get, default=None)
        fastest = max(rates, key=rates.get, default=None)
        lines.append(f'### FS-{fs}')
        lines.append(f"- Smallest measured persistent file: **{smallest}** ({fmt(sizes[smallest]/1e6)} MB)." if smallest else '- Smallest persistent file: not determined (build evidence incomplete).')
        lines.append(f"- Lowest measured query VmHWM: **{least_rss}** ({fmt(rss[least_rss]/2**20)} MiB)." if least_rss else '- Lowest resident-memory arm: not determined (complete exact query repetitions unavailable).')
        lines.append(f"- Fastest uncapped batch-8 heap query arm: **{fastest}** ({fmt(rates[fastest])} q/s)." if fastest else '- Fastest heap arm: not determined (complete exact query repetitions unavailable).')
        if 'packed' in totals and 'rrr' in totals:
            lines.append(f"- RRR vs packed end-to-end: **{fmt(totals['rrr'])} s vs {fmt(totals['packed'])} s** (median heap-mode build + load + query); RRR {'wins' if totals['rrr'] < totals['packed'] else 'does not win'} on this uncapped heap workload.")
        else:
            lines.append('- RRR-vs-packed end-to-end advantage: not determined from complete exact repetitions.')
        for cap in DEFAULT_BUDGETS[fs]:
            feasible = []
            for arm in ARMS:
                for mode in MODES[arm]:
                    rs = [t for t in capped if t['fs'] == fs and t['arm'] == arm and t.get('mode', 'heap') == mode and t['cap'] == cap]
                    good = [t for t in rs if t.get('ok') and exact_lookup.get((fs, arm, mode, t.get('rep'), cap), {}).get('votes_exact') is True]
                    builds = [t for t in cap_build_rows if t.get('fs') == fs and t.get('arm') == arm and t.get('cap') == cap and t.get('ok')]
                    if len(good) == meta['repetitions'] and len(builds) == meta['build_repetitions']:
                        build_s = (median([t['metrics'].get('build_ns', 0) for t in builds]) or 0) / 1e9
                        load_query_s = median([(t['metrics'].get('load_ns', 0) + t['metrics'].get('window_total_ns', 0)) / 1e9 for t in good]) or 0
                        feasible.append((f'{arm}/{mode}', build_s + load_query_s))
            winner = min(feasible, key=lambda x: x[1], default=None)
            if winner:
                lines.append(f"- At {int(cap[:-1])} MiB, fastest exact arm/mode completing all repetitions: **{winner[0]}** ({fmt(winner[1])} s capped build + load + query).")
            else:
                lines.append(f'- At {int(cap[:-1])} MiB, no arm completed all exact repetitions (or the cap trials are incomplete).')
    lines += ['', '## Exactness and reproducibility', '',
              f"- Successful query trials with exact votes: {sum(t.get('votes_exact') is True for t in exactness.values())}/{sum(t.get('phase') == 'query' and t.get('ok') for t in trials)}.",
              f"- Trials with cell-oracle checks: {sum(t.get('cells_checked') is True for t in exactness.values())}; exact cells: {sum(t.get('cells_exact') is True for t in exactness.values())}.",
              '- Exactness is per-class count output and per-distance histogram cells through each configured query cutoff. No arm returns or verifies ordered neighbor IDs.',
              '- The host verifies staged-input SHA-256 against the saved `knn_stage.json` before the run and after it; hashes and per-trial logs are stored in the external run directory.',
              '- Docker trial stdout records `memory.max`, `memory.swap.max`, cgroup `memory.peak/events`, process `VmHWM`, `RssAnon`, `RssFile`, and process/page-cache fault counters. OOM state and Docker HostConfig memory values are preserved in `trials.jsonl`.', '',
              '## Interpretation and claim boundaries', '',
              '- **Smallest persistent index / least resident memory / fastest:** read from the measured tables above; only claim a winner if all three uncapped query repetitions completed and passed exactness.',
              '- **Best under a fixed budget:** a representation is feasible only if it completes the exact query at that cap. Among feasible arms, compare the median end-to-end time, not q/s alone.',
              '- **Does RRR beat properly streamed packed rows?** This campaign directly answers it only at the measured 1M, 1,500-query, batch-8 workloads and budgets. RRR’s bytes alone do not establish superiority; include build + load + query time and any OOMs.',
              '- **Streaming vs representation:** all three E-A1 arms stream, so their within-campaign differences isolate representation/kernel and format costs after a common input path; E-A1 itself does not include a non-streaming control. In the prior M4-M1 query-RSS comparison, old Ck→streamed plain fell 36.1→15.4 MiB (−57.3%, FS-A) and 167→63.9 MiB (−61.7%, FS-B); streamed plain→class-grouped RRR fell 15.4→9.8 MiB (−36.4%) and 63.9→37.3 MiB (−41.6%). Streaming accounts for roughly 79% of the combined old-Ck→RRR RSS reduction. That historical contrast changes both loader and index path, so it is context, not a new controlled streaming ablation.',
              '- **Limitations:** one aarch64 Colima VM; local filesystem/virtiofs cache; 1M rows only; finite evaluation set and grid; no packed mmap implementation; sampled temporary-disk peaks are approximate; compressed/plain/packed heap mode only for the fair head-to-head.', '',
              '## Reproduction', '',
              '```sh', 'docker build --platform linux/arm64 -f rust/flow_index/Dockerfile.e-a1 -t cse542-e-a1:2026-11-28 rust/flow_index',
              'python3 experiments/cesnet_tls22_ea1.py run ~/data/cesnet-tls22-e-a1/REPRO --data ~/data/cesnet-tls22',
              '```', '', 'Raw logs, exact vote outputs, cells, indexes, input manifests, and container metadata are retained in the specified external run directory, not in Git.', '']
    return '\n'.join(lines)


def run_campaign(args: argparse.Namespace) -> None:
    data, out = Path(args.data).expanduser().resolve(), Path(args.out).expanduser().resolve()
    if out.exists():
        raise SystemExit(f'refusing to overwrite existing output directory: {out}')
    stage = data / 'm4q/stage_1m'
    if not stage.is_dir():
        raise SystemExit(f'missing staged 1M M4-Q inputs: {stage}')
    out.mkdir(parents=True)
    for name in ('indexes', 'tmp', 'trials'):
        (out / name).mkdir()
    input_meta = input_manifest(data)
    source_hashes = {name: sha256(ROOT / name) for name in SOURCE_FILES}
    d_info = docker_info()
    # Build a native ARM64 image pinned by rust image digest in the Dockerfile.
    subprocess.run(['docker', 'build', '--platform', 'linux/arm64', '-f', str(DOCKERFILE), '-t', IMAGE, str(DOCKER_CONTEXT)], check=True)
    image_id = subprocess.check_output(['docker', 'image', 'inspect', IMAGE, '--format', '{{.Id}}'], text=True).strip()
    base_digest = subprocess.check_output(['docker', 'image', 'inspect', 'rust:1.100.0-bookworm', '--format', '{{index .RepoDigests 0}}'], text=True).strip()
    cgroup_check = check_cgroup(IMAGE)
    vm_available = colima_available_bytes()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip()
    base_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    rustc = subprocess.check_output(['docker', 'run', '--rm', '--entrypoint', 'rustc', IMAGE, '--version'], text=True).strip()
    host_cpu_model = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
    meta = {'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'branch': branch, 'base_commit': base_commit,
            'host_cpu_model': host_cpu_model,
            'data_root': str(data), 'inputs': input_meta, 'experiment_source_sha256': source_hashes,
            'docker': d_info, 'colima': {'profile': 'default', 'cpus': 6, 'memory_bytes': 8*2**30, 'available_bytes_at_start': vm_available},
            'image': IMAGE, 'image_id': image_id, 'base_image_digest': base_digest, 'rustc': rustc, 'rustflags': 'unset/empty',
            'cgroup_control_check': cgroup_check, 'chunk_rows': args.chunk_rows, 'batch': 8, 'window': 8,
            'warmup_queries': 20, 'repetitions': args.reps, 'build_repetitions': args.build_reps, 'query_modes': MODES,
            'budgets_mib': {fs: [int(x[:-1]) for x in caps] for fs, caps in DEFAULT_BUDGETS.items()}}
    write_json(out / 'meta.json', meta)
    runner = Runner(data, out, IMAGE, args.guard_gib)
    index_paths = {}
    build_good = set()
    rng = random.Random(20261128)
    failure = None
    try:
        for fs in ('A', 'B'):
            d = stage / fs
            base = ['/data/m4q/stage_1m', fs]
            paths = {'reference': f'{base[0]}/{fs}/1000000_reference.npy',
                     'counts': f'{base[0]}/{fs}/1000000_counts.npy',
                     'labels': f'{base[0]}/{fs}/1000000_labels.npy'}
            for rep in range(args.build_reps):
                order = list(ARMS)
                rng.shuffle(order)
                for arm in order:
                    tid = f'build_{fs}_{arm}_{rep}'
                    trial_tmp = out / 'tmp' / tid
                    trial_tmp.mkdir()
                    index_container = f'/out/tmp/{tid}/index.idx'
                    if arm == 'packed':
                        command = ['packed-build', '--reference', paths['reference'], '--counts', paths['counts'],
                                   '--labels', paths['labels'], '--classes', '1', '--chunk-rows', str(args.chunk_rows), '--out', index_container]
                    else:
                        command = ['build', '--reference', paths['reference'], '--counts', paths['counts'], '--labels', paths['labels'],
                                   '--classes', '1', '--layout', 'plain' if arm == 'bitmap' else 'rrr',
                                   '--grouping', 'tokens' if arm == 'bitmap' else 'classes', '--chunk-rows', str(args.chunk_rows), '--out', index_container]
                    rec = runner.run({'phase': 'build', 'fs': fs, 'arm': arm, 'rep': rep}, command, None, trial_tmp)
                    rec['index_sha256'] = sha256(trial_tmp / 'index.idx') if rec['ok'] and (trial_tmp / 'index.idx').exists() else None
                    # The runner has already logged the command result; append the hash event as a separate record.
                    runner.log.write(json.dumps({'phase': 'build-artifact', 'fs': fs, 'arm': arm, 'rep': rep,
                                                 'ok': rec['ok'], 'index_sha256': rec['index_sha256']}) + '\n')
                    if rec['ok']:
                        digest = rec['index_sha256']
                        if (fs, arm) not in index_paths:
                            primary = out / 'indexes' / f'{fs}_{arm}.idx'
                            os.replace(trial_tmp / 'index.idx', primary)
                            index_paths[(fs, arm)] = primary
                        elif sha256(index_paths[(fs, arm)]) != digest:
                            raise RuntimeError(f'{fs}/{arm}: nondeterministic build across repetitions')
                        build_good.add((fs, arm))
                        shutil.rmtree(trial_tmp, ignore_errors=True)
            # record SHA of frozen primary index
            for arm in ARMS:
                path = index_paths.get((fs, arm))
                if path and path.exists():
                    meta.setdefault('index_sha256', {}).setdefault(fs, {})[arm] = sha256(path)
            # Repeat construction under every common budget; failures and their work directories are preserved.
            for cap in DEFAULT_BUDGETS[fs]:
                for rep in range(args.build_reps):
                    order = list(ARMS)
                    rng.shuffle(order)
                    for arm in order:
                        tid = f'capbuild_{fs}_{arm}_{cap}_{rep}'
                        trial_tmp = out / 'tmp' / tid
                        trial_tmp.mkdir()
                        index_container = f'/out/tmp/{tid}/index.idx'
                        if arm == 'packed':
                            command = ['packed-build', '--reference', paths['reference'], '--counts', paths['counts'],
                                       '--labels', paths['labels'], '--classes', '1', '--chunk-rows', str(args.chunk_rows), '--out', index_container]
                        else:
                            command = ['build', '--reference', paths['reference'], '--counts', paths['counts'], '--labels', paths['labels'],
                                       '--classes', '1', '--layout', 'plain' if arm == 'bitmap' else 'rrr',
                                       '--grouping', 'tokens' if arm == 'bitmap' else 'classes', '--chunk-rows', str(args.chunk_rows), '--out', index_container]
                        rec = runner.run({'phase': 'cap-build', 'fs': fs, 'arm': arm, 'rep': rep}, command, cap, trial_tmp)
                        digest = sha256(trial_tmp / 'index.idx') if rec['ok'] and (trial_tmp / 'index.idx').exists() else None
                        runner.log.write(json.dumps({'phase': 'cap-build-artifact', 'fs': fs, 'arm': arm, 'rep': rep,
                                                     'cap': cap, 'ok': rec['ok'], 'index_sha256': digest,
                                                     'matches_uncapped': digest == meta.get('index_sha256', {}).get(fs, {}).get(arm)}) + '\n')
                        if rec['ok']:
                            if digest != meta.get('index_sha256', {}).get(fs, {}).get(arm):
                                raise RuntimeError(f'{fs}/{arm}/{cap}: capped build differs from the certified bytes')
                            shutil.rmtree(trial_tmp, ignore_errors=True)
        write_json(out / 'meta.json', meta)

        for fs in ('A', 'B'):
            d = stage / fs
            feature = input_meta['feature_sets'][fs]
            hist_shape, hist = read_npy_i64(d / '1000000_oracle_eval.npy')
            qcount, hist_width = hist_shape
            width = hist_width - 1
            configs = feature['configs']
            q_container = f'/data/m4q/stage_1m/{fs}/1000000_knn_queries.npy'
            for cap in [None, *DEFAULT_BUDGETS[fs]]:
                for rep in range(args.reps):
                    order = list(ARMS)
                    rng.shuffle(order)
                    for arm in order:
                        mode_order = list(MODES[arm])
                        rng.shuffle(mode_order)
                        for mode in mode_order:
                            if (fs, arm) not in build_good:
                                runner.log.write(json.dumps({'phase': 'query', 'fs': fs, 'arm': arm, 'mode': mode, 'rep': rep,
                                                             'cap': cap or 'uncapped', 'ok': False,
                                                             'skip_reason': 'build failed or missing'}) + '\n')
                                continue
                            tid = f'query_{fs}_{arm}_{mode}_{cap or "uncapped"}_{rep}'
                            result_dir = out / 'trials' / tid
                            result_dir.mkdir()
                            out_container = f'/out/trials/{tid}'
                            index_container = f'/out/indexes/{fs}_{arm}.idx'
                            cfg_text = '/'.join(f"{int(c['k'])}:{int(c['r'])}" for c in configs)
                            common = ['--queries', q_container, '--configs', cfg_text, '--limit', str(qcount),
                                      '--window', '8', '--warmup', '20', '--singles', '0', '--votes', f'{out_container}/votes.npy']
                            want_cells = rep == 0 and cap is None
                            if want_cells:
                                common += ['--cells', f'{out_container}/cells.npy']
                            if arm == 'packed':
                                command = ['packed-query', '--index', index_container, *common]
                            else:
                                command = ['query', '--index', index_container, '--mode', mode, '--batch', '8', *common]
                            rec = runner.run({'phase': 'query', 'fs': fs, 'arm': arm, 'mode': mode, 'rep': rep,
                                              'batch': 8, 'configs': configs}, command, cap, result_dir)
                            if rec.get('ok'):
                                votes_ok, cells_ok = votes_and_cells_exact(result_dir, hist, qcount, width, configs, want_cells)
                                rec['votes_exact'] = votes_ok
                                rec['cells_checked'] = want_cells
                                rec['cells_exact'] = cells_ok
                                runner.log.write(json.dumps({'phase': 'exactness', 'fs': fs, 'arm': arm, 'mode': mode, 'rep': rep,
                                                             'cap': cap or 'uncapped', 'votes_exact': votes_ok,
                                                             'cells_checked': want_cells, 'cells_exact': cells_ok}) + '\n')
                                if not votes_ok or (want_cells and not cells_ok):
                                    raise RuntimeError(f'exactness failure: {fs}/{arm}/{mode}, rep {rep}, cap {cap}')
        if input_manifest(data) != input_meta:
            raise RuntimeError('staged inputs or metadata changed during E-A1')
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'
        meta['aborted_error'] = failure
        write_json(out / 'meta.json', meta)
    finally:
        runner.log.close()
    report = summarize(out, meta)
    (out / 'E-A1-RESULTS.md').write_text(report)
    print(f'Wrote external results: {out / "E-A1-RESULTS.md"}')
    if failure:
        raise SystemExit(f'campaign stopped with a preserved partial report: {failure}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run')
    run.add_argument('out', help='new, unique output directory outside Git')
    run.add_argument('--data', default='~/data/cesnet-tls22')
    run.add_argument('--reps', type=int, default=3)
    run.add_argument('--build-reps', type=int, default=3)
    run.add_argument('--chunk-rows', type=int, default=64_512)
    run.add_argument('--guard-gib', type=float, default=4.5)
    args = parser.parse_args()
    if args.reps < 3 or args.build_reps < 3:
        parser.error('E-A1 requires at least three query and build repetitions')
    run_campaign(args)


if __name__ == '__main__':
    main()
